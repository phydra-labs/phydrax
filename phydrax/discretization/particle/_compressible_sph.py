#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Compressible gas-dynamic SPH flavors and shock/thermal dissipation switches."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...typing import parse
from ._adaptive_smoothing import AdaptiveSmoothingLengthState, variable_h_number_density
from ._core import ParticleDiscretization
from ._moment_regularization import invert_regularized_moment_matrix
from ._pairwise import (
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy
from ._smoothing import AbstractSPHSmoothingKernel


ConductivitySignalMode: TypeAlias = Literal[
    "price-pressure-jump", "wadsley-velocity-jump"
]
CompatibleEnergyWeightMode: TypeAlias = Literal[
    "owen-entropy", "pressure-weighted", "equal"
]


# ---------------------------------------------------------------------------
# Shared result & state containers
# ---------------------------------------------------------------------------


@final
class CompressibleSPHResult(StrictModule):
    """Conservative forces, energy/density rates, and exact balance ledger."""

    force: Array
    acceleration: Array
    internal_energy_rate: Array
    density_rate: Array
    pressure: Array
    conductivity_rate: Array
    viscous_heating_rate: Array
    net_force: Array
    total_energy_rate: Array
    successful: Array


@final
class CompSPHStepResult(StrictModule):
    """Explicit RK-consistent compatible-energy step with discrete energy ledger."""

    position: Array
    velocity: Array
    internal_energy: Array
    initial_total_energy: Array
    final_total_energy: Array
    total_energy_drift: Array
    net_force: Array
    successful: Array


@final
class ShockSwitchState(StrictModule):
    """Per-particle artificial viscosity switch state and kinematic diagnostics."""

    alpha: Array
    indicator: Array
    divergence: Array
    shear_limiter: Array


@final
class SPHENIXConductivityResult(StrictModule):
    """Shock-gated thermal conductivity rate and thermodynamic balance ledger."""

    rate: Array
    pair_signal_speed: Array
    effective_alpha_u: Array
    total_energy_rate: Array
    entropy_production_rate: Array


@final
class ReproducingKernelGradientState(StrictModule):
    """First-order reproducing kernel moment matrices and antisymmetric pair gradients."""

    centroid_offset: Array
    moment_matrix: Array
    inverse_moment_matrix: Array
    left_gradient: Array
    right_gradient: Array
    antisymmetric_gradient: Array
    successful: Array


# ---------------------------------------------------------------------------
# Shared validation, smoothing, and exact-linear gradient helpers
# ---------------------------------------------------------------------------


def _safe_sqrt(value: Array, /) -> Array:
    """AD-safe square root via double-where avoiding infinite gradient at zero."""
    dtype = value.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    positive = value > zero
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, one)), zero)


def _ideal_gas_sound_speed(
    gamma: float,
    internal_energy: Array,
    active: Array,
    /,
) -> Array:
    """Compute AD-safe ideal-gas sound speed sqrt(gamma * (gamma - 1) * u)."""
    dtype = internal_energy.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    arg = jnp.asarray(gamma * (gamma - 1.0), dtype=dtype) * internal_energy
    positive = active & (arg > zero)
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, arg, one)), zero)


def _resolve_per_particle_h(
    smoothing_length: ArrayLike,
    capacity: int,
    dtype: jnp.dtype,
    /,
) -> Array:
    h_raw = jnp.asarray(smoothing_length, dtype=dtype)
    if h_raw.ndim == 0:
        return jnp.full((capacity,), h_raw, dtype=dtype)
    if h_raw.shape == (capacity,):
        return h_raw
    raise ValueError("smoothing_length must be scalar or shape (particles,).")


def _active_pair_mask(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    h: Array,
    /,
) -> Array:
    left = pairs.left_indices
    right = pairs.right_indices
    active = particles.active_mask
    support = jnp.asarray(kernel.support_factor, dtype=h.dtype) * jnp.maximum(
        h[left], h[right]
    )
    return (
        pairs.valid
        & geometry.valid
        & active[left]
        & active[right]
        & (geometry.distance < support)
    )


def _resolve_alpha_array(
    shock_alpha: ArrayLike | None,
    default_alpha: float,
    capacity: int,
    dtype: jnp.dtype,
    /,
) -> Array:
    if shock_alpha is None:
        return jnp.full((capacity,), default_alpha, dtype=dtype)
    alpha = jnp.asarray(shock_alpha, dtype=dtype)
    if alpha.ndim == 0:
        return jnp.full((capacity,), alpha, dtype=dtype)
    if alpha.shape == (capacity,):
        return alpha
    raise ValueError("shock_alpha must be scalar or shape (particles,).")


def _validate_positive_gamma(gamma: float, name: str, /) -> float:
    val = float(gamma)
    if not isfinite(val) or val <= 1.0:
        raise ValueError(f"{name} requires finite gamma > 1.0.")
    return val


def _validate_non_negative_finite(value: float, name: str, /) -> float:
    val = float(value)
    if not isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return val


def _validate_positive_finite(value: float, name: str, /) -> float:
    val = float(value)
    if not isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return val


def _validate_quality_target(quality_target: float, /) -> float:
    val = float(quality_target)
    if not isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError("quality_target must be finite and in (0, 1).")
    return val


def _corrected_gradient_matrix(
    particles: ParticleDiscretization,
    volume: Array,
    h: Array,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    quality_target: float,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Compute cubic-ridge inverted 1st-order gradient moment matrix M_i^-1."""
    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pair_mask(particles, pairs, geometry, kernel, h)
    grad_left = kernel.gradient(geometry.displacement, geometry.distance, h[left])
    grad_right = kernel.gradient(geometry.displacement, geometry.distance, h[right])
    # x_ji = r_j - r_i = -displacement; for right particle, x_ij = +displacement,
    # and grad_j W_ji(h_j) = -grad_right, so outer products share identical sign.
    x_ji = -geometry.displacement
    outer_left = volume[right, None, None] * (x_ji[:, :, None] * grad_left[:, None, :])
    outer_right = volume[left, None, None] * (x_ji[:, :, None] * grad_right[:, None, :])
    moment = scatter_pair_sum(
        pairs,
        outer_left,
        outer_right,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    inv_res = invert_regularized_moment_matrix(moment, quality_target=quality_target)
    return inv_res.inverse, grad_left, grad_right, valid


def _corrected_vector_gradient(
    particles: ParticleDiscretization,
    field: Array,
    volume: Array,
    inv_moment: Array,
    grad_left: Array,
    grad_right: Array,
    valid: Array,
    pairs: ParticlePairRelation,
    execution: ParticleExecutionPolicy,
    /,
) -> Array:
    """Evaluate exact-linear vector gradient J_{i,ab} = d(field_a)/d(x_b)."""
    left = pairs.left_indices
    right = pairs.right_indices
    diff_ji = field[right] - field[left]
    raw_left = volume[right, None, None] * (diff_ji[:, :, None] * grad_left[:, None, :])
    raw_right = volume[left, None, None] * (diff_ji[:, :, None] * grad_right[:, None, :])
    raw = scatter_pair_sum(
        pairs,
        raw_left,
        raw_right,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    grad = contract("nab,nbc->nac", raw, inv_moment)
    return jnp.where(
        particles.active_mask[:, None, None], grad, jnp.asarray(0.0, dtype=field.dtype)
    )


def _corrected_scalar_gradient(
    particles: ParticleDiscretization,
    scalar: Array,
    volume: Array,
    inv_moment: Array,
    grad_left: Array,
    grad_right: Array,
    valid: Array,
    pairs: ParticlePairRelation,
    execution: ParticleExecutionPolicy,
    /,
) -> Array:
    """Evaluate exact-linear scalar gradient g_{i,a} = d(scalar)/d(x_a)."""
    left = pairs.left_indices
    right = pairs.right_indices
    diff_ji = scalar[right] - scalar[left]
    raw_left = (volume[right] * diff_ji)[:, None] * grad_left
    raw_right = (volume[left] * diff_ji)[:, None] * grad_right
    raw = scatter_pair_sum(
        pairs,
        raw_left,
        raw_right,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    grad = contract("nb,nba->na", raw, inv_moment)
    return jnp.where(
        particles.active_mask[:, None], grad, jnp.asarray(0.0, dtype=scalar.dtype)
    )


def _balsara_shear_limiter(
    velocity_gradient: Array,
    sound_speed: Array,
    h: Array,
    active: Array,
    /,
) -> tuple[Array, Array]:
    """Compute divergence div(v) and Balsara shear-limiting factor xi_i in [0, 1]."""
    dtype = velocity_gradient.dtype
    dim = velocity_gradient.shape[-1]
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    div_v = jnp.trace(velocity_gradient, axis1=-2, axis2=-1)
    sym = half * (velocity_gradient + jnp.swapaxes(velocity_gradient, -1, -2))
    eye = jnp.eye(dim, dtype=dtype)[None, :, :]
    shear = sym - (div_v / jnp.asarray(dim, dtype=dtype))[:, None, None] * eye
    spin = half * (velocity_gradient - jnp.swapaxes(velocity_gradient, -1, -2))
    shear_norm = _safe_sqrt(jnp.sum(shear * shear, axis=(-2, -1)))
    spin_norm = _safe_sqrt(jnp.sum(spin * spin, axis=(-2, -1)))
    abs_div = jnp.abs(div_v)
    floor = (
        jnp.asarray(1e-4, dtype=dtype)
        * sound_speed
        / jnp.maximum(h, jnp.finfo(dtype).tiny)
    )
    denom = abs_div + shear_norm + spin_norm + floor
    xi = jnp.where(active, abs_div / jnp.maximum(denom, jnp.finfo(dtype).tiny), zero)
    return jnp.where(active, div_v, zero), xi


def _update_switch_alpha(
    alpha_target: Array,
    alpha_min: float,
    alpha_max: float,
    decay_length: float,
    h: Array,
    v_sig: Array,
    previous_alpha: ArrayLike | None,
    dt: ArrayLike | None,
    active: Array,
    /,
) -> Array:
    """Instantaneous shock rise and exponential post-shock decay for alpha_i."""
    dtype = alpha_target.dtype
    min_a = jnp.asarray(alpha_min, dtype=dtype)
    max_a = jnp.asarray(alpha_max, dtype=dtype)
    clipped = jnp.clip(alpha_target, min_a, max_a)
    if previous_alpha is None or dt is None:
        return jnp.where(active, clipped, min_a)
    prev = jnp.asarray(previous_alpha, dtype=dtype)
    dt_val = jnp.asarray(dt, dtype=dtype)
    tau = h / jnp.maximum(
        jnp.asarray(2.0 * decay_length, dtype=dtype) * v_sig,
        jnp.finfo(dtype).tiny,
    )
    decay = jnp.exp(-jnp.maximum(dt_val, jnp.asarray(0.0, dtype=dtype)) / tau)
    decayed = clipped + (prev - clipped) * decay
    updated = jnp.where(clipped >= prev, clipped, decayed)
    return jnp.where(active, jnp.clip(updated, min_a, max_a), min_a)


def _monaghan_artificial_viscosity_pair(
    masses: Array,
    density: Array,
    sound_speed: Array,
    velocity: Array,
    alpha: Array,
    beta: float,
    h: Array,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    avg_grad: Array,
    valid: Array,
    /,
) -> tuple[Array, Array]:
    """Compute pairwise Monaghan signal-velocity artificial viscosity force and heating."""
    dtype = density.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    v_ij = velocity[left] - velocity[right]
    v_dot_r = jnp.sum(v_ij * geometry.displacement, axis=-1)
    h_bar = half * (h[left] + h[right])
    eps_r = jnp.asarray(0.01, dtype=dtype) * h_bar
    approaching = valid & (v_dot_r < zero)
    mu_ij = jnp.where(
        approaching,
        v_dot_r / jnp.sqrt(geometry.distance * geometry.distance + eps_r * eps_r),
        zero,
    )
    v_sig = (
        sound_speed[left] + sound_speed[right] - jnp.asarray(beta, dtype=dtype) * mu_ij
    )
    alpha_bar = half * (alpha[left] + alpha[right])
    rho_bar = half * (density[left] + density[right])
    safe_rho_bar = jnp.where(rho_bar > zero, rho_bar, jnp.asarray(1.0, dtype=dtype))
    pi_ij = jnp.where(
        approaching,
        -half * alpha_bar * v_sig * mu_ij / safe_rho_bar,
        zero,
    )
    pair_force = -(masses[left] * masses[right] * pi_ij)[:, None] * avg_grad
    pair_force = jnp.where(valid[:, None], pair_force, zero)
    # Exact pairwise kinetic energy dissipated into heat: -(v_i - v_j) . F_ij >= 0.
    pair_heat = jnp.where(valid, -jnp.sum(v_ij * pair_force, axis=-1), zero)
    return pair_force, pair_heat


def _build_conservation_ledger(
    particles: ParticleDiscretization,
    velocity: Array,
    force: Array,
    internal_energy_rate: Array,
    density_rate: Array,
    pressure: Array,
    conductivity_rate: Array,
    viscous_heating_rate: Array,
    /,
    *,
    extra_ok: Array | None = None,
) -> CompressibleSPHResult:
    """Assemble acceleration and compensated momentum/total-energy conservation ledger."""
    dtype = force.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    active = particles.active_mask
    masses = particles.safe_masses.astype(dtype)
    force_active = jnp.where(active[:, None], force, zero)
    accel = jnp.where(active[:, None], force_active / masses[:, None], zero)
    du_dt = jnp.where(active, internal_energy_rate, zero)
    drho_dt = jnp.where(active, density_rate, zero)
    cond = jnp.where(active, conductivity_rate, zero)
    p_out = jnp.where(active, pressure, zero)

    net_force = compensated_sum(force_active, axis=0)
    particle_energy_rate = jnp.where(
        active,
        jnp.sum(velocity * force_active, axis=-1) + masses * du_dt,
        zero,
    )
    total_energy_rate = compensated_sum(particle_energy_rate, axis=0)
    finite = (
        jnp.all(jnp.isfinite(force_active))
        & jnp.all(jnp.isfinite(du_dt))
        & jnp.all(jnp.isfinite(drho_dt))
        & jnp.all(jnp.isfinite(p_out))
    )
    successful = finite if extra_ok is None else (finite & jnp.all(extra_ok))
    return CompressibleSPHResult(
        force=force_active,
        acceleration=accel,
        internal_energy_rate=du_dt,
        density_rate=drho_dt,
        pressure=p_out,
        conductivity_rate=cond,
        viscous_heating_rate=viscous_heating_rate,
        net_force=net_force,
        total_energy_rate=total_energy_rate,
        successful=successful,
    )


# ---------------------------------------------------------------------------
# Shock & thermal dissipation switches
# ---------------------------------------------------------------------------


@final
class CullenDehnenSwitch(StrictModule, NonTrainableState):
    """Cullen & Dehnen (2010) exact-linear velocity/acceleration divergence switch."""

    alpha_min: float = eqx.field(static=True)
    alpha_max: float = eqx.field(static=True)
    decay_length: float = eqx.field(static=True)
    quality_target: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        alpha_min: float = 0.0,
        alpha_max: float = 2.0,
        decay_length: float = 0.1,
        quality_target: float = 0.1,
    ) -> None:
        a_min = _validate_non_negative_finite(alpha_min, "alpha_min")
        a_max = _validate_non_negative_finite(alpha_max, "alpha_max")
        if a_max < a_min:
            raise ValueError("alpha_max must be >= alpha_min.")
        decay = _validate_positive_finite(decay_length, "decay_length")
        target = _validate_quality_target(quality_target)
        self.alpha_min = a_min
        self.alpha_max = a_max
        self.decay_length = decay
        self.quality_target = target
        self.plan_id = canonical_fingerprint(
            {
                "kind": "cullen-dehnen-switch",
                "alpha_min": a_min,
                "alpha_max": a_max,
                "decay_length": decay,
                "quality_target": target,
            }
        )


def evaluate_cullen_dehnen_switch(
    plan: CullenDehnenSwitch,
    particles: ParticleDiscretization,
    density: ArrayLike,
    velocity: ArrayLike,
    acceleration: ArrayLike,
    sound_speed: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    previous_alpha: ArrayLike | None = None,
    dt: ArrayLike | None = None,
) -> ShockSwitchState:
    """Evaluate Cullen-Dehnen switch A_i = xi_i * max(-d(div v_i)/dt, 0)."""
    if not isinstance(plan, CullenDehnenSwitch):
        raise TypeError("plan must be a CullenDehnenSwitch.")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    acc = jnp.asarray(acceleration, dtype=dtype)
    cs = jnp.asarray(sound_speed, dtype=dtype)
    h = _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    volume = jnp.where(
        active & (rho > zero),
        particles.safe_masses.astype(dtype) / jnp.where(rho > zero, rho, one),
        zero,
    )
    inv_m, grad_l, grad_r, valid = _corrected_gradient_matrix(
        particles, volume, h, pairs, geometry, kernel, execution, plan.quality_target
    )
    grad_v = _corrected_vector_gradient(
        particles, vel, volume, inv_m, grad_l, grad_r, valid, pairs, execution
    )
    grad_a = _corrected_vector_gradient(
        particles, acc, volume, inv_m, grad_l, grad_r, valid, pairs, execution
    )
    div_v, xi = _balsara_shear_limiter(grad_v, cs, h, active)
    div_a = jnp.trace(grad_a, axis1=-2, axis2=-1)
    tr_gv_sq = contract("nab,nba->n", grad_v, grad_v)
    d_div_v_dt = div_a - tr_gv_sq
    indicator = jnp.where(active, xi * jnp.maximum(-d_div_v_dt, zero), zero)
    v_sig = jnp.asarray(2.0, dtype=dtype) * cs + jnp.maximum(-h * div_v, zero)
    h2_a = (h * h) * indicator
    denom = v_sig * v_sig + h2_a + jnp.finfo(dtype).tiny
    alpha_loc = jnp.asarray(plan.alpha_max, dtype=dtype) * (h2_a / denom)
    alpha = _update_switch_alpha(
        alpha_loc,
        plan.alpha_min,
        plan.alpha_max,
        plan.decay_length,
        h,
        v_sig,
        previous_alpha,
        dt,
        active,
    )
    return ShockSwitchState(
        alpha=alpha,
        indicator=indicator,
        divergence=div_v,
        shear_limiter=xi,
    )


@final
class ReadHayfieldSwitch(StrictModule, NonTrainableState):
    """Read & Hayfield (2012) |grad(div v_i)| shock viscosity trigger."""

    alpha_min: float = eqx.field(static=True)
    alpha_max: float = eqx.field(static=True)
    decay_length: float = eqx.field(static=True)
    sound_floor_factor: float = eqx.field(static=True)
    quality_target: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        alpha_min: float = 0.0,
        alpha_max: float = 2.0,
        decay_length: float = 0.05,
        sound_floor_factor: float = 0.05,
        quality_target: float = 0.1,
    ) -> None:
        a_min = _validate_non_negative_finite(alpha_min, "alpha_min")
        a_max = _validate_non_negative_finite(alpha_max, "alpha_max")
        if a_max < a_min:
            raise ValueError("alpha_max must be >= alpha_min.")
        decay = _validate_positive_finite(decay_length, "decay_length")
        floor = _validate_positive_finite(sound_floor_factor, "sound_floor_factor")
        target = _validate_quality_target(quality_target)
        self.alpha_min = a_min
        self.alpha_max = a_max
        self.decay_length = decay
        self.sound_floor_factor = floor
        self.quality_target = target
        self.plan_id = canonical_fingerprint(
            {
                "kind": "read-hayfield-switch",
                "alpha_min": a_min,
                "alpha_max": a_max,
                "decay_length": decay,
                "sound_floor_factor": floor,
                "quality_target": target,
            }
        )


def evaluate_read_hayfield_switch(
    plan: ReadHayfieldSwitch,
    particles: ParticleDiscretization,
    density: ArrayLike,
    velocity: ArrayLike,
    sound_speed: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    previous_alpha: ArrayLike | None = None,
    dt: ArrayLike | None = None,
) -> ShockSwitchState:
    """Evaluate Read-Hayfield |grad(div v_i)| shock viscosity switch."""
    if not isinstance(plan, ReadHayfieldSwitch):
        raise TypeError("plan must be a ReadHayfieldSwitch.")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    cs = jnp.asarray(sound_speed, dtype=dtype)
    h = _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    volume = jnp.where(
        active & (rho > zero),
        particles.safe_masses.astype(dtype) / jnp.where(rho > zero, rho, one),
        zero,
    )
    inv_m, grad_l, grad_r, valid = _corrected_gradient_matrix(
        particles, volume, h, pairs, geometry, kernel, execution, plan.quality_target
    )
    grad_v = _corrected_vector_gradient(
        particles, vel, volume, inv_m, grad_l, grad_r, valid, pairs, execution
    )
    div_v, xi = _balsara_shear_limiter(grad_v, cs, h, active)
    grad_div_v = _corrected_scalar_gradient(
        particles, div_v, volume, inv_m, grad_l, grad_r, valid, pairs, execution
    )
    grad_div_mag = _safe_sqrt(jnp.sum(grad_div_v * grad_div_v, axis=-1))
    converging = active & (div_v < zero)
    numer = jnp.where(converging, xi * (h * h) * grad_div_mag, zero)
    denom = (
        numer
        + h * jnp.abs(div_v)
        + jnp.asarray(plan.sound_floor_factor, dtype=dtype) * cs
        + jnp.finfo(dtype).tiny
    )
    alpha_loc = jnp.asarray(plan.alpha_max, dtype=dtype) * (numer / denom)
    v_sig = jnp.asarray(2.0, dtype=dtype) * cs + jnp.maximum(-h * div_v, zero)
    alpha = _update_switch_alpha(
        alpha_loc,
        plan.alpha_min,
        plan.alpha_max,
        plan.decay_length,
        h,
        v_sig,
        previous_alpha,
        dt,
        active,
    )
    return ShockSwitchState(
        alpha=alpha,
        indicator=jnp.where(converging, xi * grad_div_mag, zero),
        divergence=div_v,
        shear_limiter=xi,
    )


@final
class MAGMA2EntropyTrigger(StrictModule, NonTrainableState):
    """Rosswog (2020) MAGMA2 relative entropy-rate and Mach-number shock trigger."""

    alpha_min: float = eqx.field(static=True)
    alpha_max: float = eqx.field(static=True)
    mach_threshold: float = eqx.field(static=True)
    entropy_sensitivity: float = eqx.field(static=True)
    decay_length: float = eqx.field(static=True)
    quality_target: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        alpha_min: float = 0.0,
        alpha_max: float = 2.0,
        mach_threshold: float = 0.05,
        entropy_sensitivity: float = 1.0,
        decay_length: float = 0.1,
        quality_target: float = 0.1,
    ) -> None:
        a_min = _validate_non_negative_finite(alpha_min, "alpha_min")
        a_max = _validate_non_negative_finite(alpha_max, "alpha_max")
        if a_max < a_min:
            raise ValueError("alpha_max must be >= alpha_min.")
        mach = _validate_non_negative_finite(mach_threshold, "mach_threshold")
        sens = _validate_non_negative_finite(entropy_sensitivity, "entropy_sensitivity")
        decay = _validate_positive_finite(decay_length, "decay_length")
        target = _validate_quality_target(quality_target)
        self.alpha_min = a_min
        self.alpha_max = a_max
        self.mach_threshold = mach
        self.entropy_sensitivity = sens
        self.decay_length = decay
        self.quality_target = target
        self.plan_id = canonical_fingerprint(
            {
                "kind": "magma2-entropy-trigger",
                "alpha_min": a_min,
                "alpha_max": a_max,
                "mach_threshold": mach,
                "entropy_sensitivity": sens,
                "decay_length": decay,
                "quality_target": target,
            }
        )


def evaluate_magma2_entropy_trigger(
    plan: MAGMA2EntropyTrigger,
    particles: ParticleDiscretization,
    density: ArrayLike,
    velocity: ArrayLike,
    pressure: ArrayLike,
    sound_speed: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    entropy_rate: ArrayLike | None = None,
    gamma: float = 5.0 / 3.0,
    previous_alpha: ArrayLike | None = None,
    dt: ArrayLike | None = None,
) -> ShockSwitchState:
    """Evaluate Rosswog (2020) relative entropy-rate + converging Mach shock trigger."""
    if not isinstance(plan, MAGMA2EntropyTrigger):
        raise TypeError("plan must be a MAGMA2EntropyTrigger.")
    gamma_ = _validate_positive_gamma(gamma, "evaluate_magma2_entropy_trigger")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    pres = jnp.asarray(pressure, dtype=dtype)
    cs = jnp.asarray(sound_speed, dtype=dtype)
    h = _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    volume = jnp.where(
        active & (rho > zero),
        particles.safe_masses.astype(dtype) / jnp.where(rho > zero, rho, one),
        zero,
    )
    inv_m, grad_l, grad_r, valid = _corrected_gradient_matrix(
        particles, volume, h, pairs, geometry, kernel, execution, plan.quality_target
    )
    grad_v = _corrected_vector_gradient(
        particles, vel, volume, inv_m, grad_l, grad_r, valid, pairs, execution
    )
    div_v, xi = _balsara_shear_limiter(grad_v, cs, h, active)
    safe_cs = jnp.maximum(cs, jnp.finfo(dtype).tiny)
    mach_conv = h * jnp.maximum(-div_v, zero) / safe_cs

    if entropy_rate is not None:
        ent_term = h * jnp.maximum(jnp.asarray(entropy_rate, dtype=dtype), zero) / safe_cs
    else:
        safe_rho = jnp.maximum(rho, jnp.finfo(dtype).tiny)
        safe_p = jnp.maximum(pres, jnp.finfo(dtype).tiny)
        log_ent = jnp.log(safe_p) - jnp.asarray(gamma_, dtype=dtype) * jnp.log(safe_rho)
        grad_ent = _corrected_scalar_gradient(
            particles, log_ent, volume, inv_m, grad_l, grad_r, valid, pairs, execution
        )
        grad_ent_mag = _safe_sqrt(jnp.sum(grad_ent * grad_ent, axis=-1))
        ent_term = jnp.where(div_v < zero, h * grad_ent_mag * mach_conv, zero)

    trigger = jnp.where(
        active,
        xi
        * (
            jnp.maximum(mach_conv - jnp.asarray(plan.mach_threshold, dtype=dtype), zero)
            + jnp.asarray(plan.entropy_sensitivity, dtype=dtype) * ent_term
        ),
        zero,
    )
    alpha_loc = jnp.asarray(plan.alpha_min, dtype=dtype) + jnp.asarray(
        plan.alpha_max - plan.alpha_min, dtype=dtype
    ) * (trigger / (one + trigger))
    v_sig = jnp.asarray(2.0, dtype=dtype) * cs + jnp.maximum(-h * div_v, zero)
    alpha = _update_switch_alpha(
        alpha_loc,
        plan.alpha_min,
        plan.alpha_max,
        plan.decay_length,
        h,
        v_sig,
        previous_alpha,
        dt,
        active,
    )
    return ShockSwitchState(
        alpha=alpha,
        indicator=trigger,
        divergence=div_v,
        shear_limiter=xi,
    )


@final
class SPHENIXShockGatedConductivity(StrictModule, NonTrainableState):
    """Price (2008) / Borrow et al. (2022) SPHENIX shock-gated thermal conductivity."""

    alpha_u_max: float = eqx.field(static=True)
    beta_limiter: float = eqx.field(static=True)
    signal_mode: ConductivitySignalMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        alpha_u_max: float = 1.0,
        beta_limiter: float = 0.25,
        signal_mode: ConductivitySignalMode = "price-pressure-jump",
    ) -> None:
        alpha = _validate_non_negative_finite(alpha_u_max, "alpha_u_max")
        beta = _validate_positive_finite(beta_limiter, "beta_limiter")
        mode = parse(signal_mode, ConductivitySignalMode, "signal_mode")
        self.alpha_u_max = alpha
        self.beta_limiter = beta
        self.signal_mode = mode
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sphenix-shock-gated-conductivity",
                "alpha_u_max": alpha,
                "beta_limiter": beta,
                "signal_mode": mode,
            }
        )


def evaluate_sphenix_conductivity(
    plan: SPHENIXShockGatedConductivity,
    particles: ParticleDiscretization,
    density: ArrayLike,
    pressure: ArrayLike,
    internal_energy: ArrayLike,
    velocity: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    shock_alpha: ArrayLike | None = None,
    gravity: ArrayLike | None = None,
    pair_gate: ArrayLike | None = None,
) -> SPHENIXConductivityResult:
    """Evaluate shock- and hydrostatic-gated artificial thermal conductivity.

    Conserves total thermal energy identically and guarantees non-negative
    entropy production while vanishing cleanly in self-gravitating hydrostatic
    equilibrium (either via ``gravity`` pressure-balance subtraction or via
    ``shock_alpha`` gating).
    """
    if not isinstance(plan, SPHENIXShockGatedConductivity):
        raise TypeError("plan must be an SPHENIXShockGatedConductivity.")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    pres = jnp.asarray(pressure, dtype=dtype)
    u = jnp.asarray(internal_energy, dtype=dtype)
    vel = jnp.asarray(velocity, dtype=dtype)
    h = _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pair_mask(particles, pairs, geometry, kernel, h)
    if pair_gate is not None:
        gate_arr = jnp.asarray(pair_gate, dtype=dtype)
    else:
        gate_arr = jnp.ones((pairs.capacity,), dtype=dtype)

    rho_bar = half * (rho[left] + rho[right])
    safe_rho_bar = jnp.where(rho_bar > zero, rho_bar, one)
    match plan.signal_mode:
        case "price-pressure-jump":
            delta_p = pres[left] - pres[right]
            if gravity is not None:
                grav = jnp.asarray(gravity, dtype=dtype)
                g_bar = half * (grav[left] + grav[right])
                delta_p = delta_p - rho_bar * jnp.sum(
                    g_bar * geometry.displacement, axis=-1
                )
            abs_dp = jnp.abs(delta_p)
            p_scale = jnp.maximum(jnp.abs(pres[left]) + jnp.abs(pres[right]), one)
            dp_floor = (
                jnp.asarray(32.0, dtype=dtype)
                * jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
                * p_scale
            )
            significant = abs_dp > dp_floor
            v_sig_u = jnp.where(
                significant,
                jnp.sqrt(jnp.where(significant, abs_dp / safe_rho_bar, one)),
                zero,
            )
        case "wadsley-velocity-jump":
            v_ij = vel[left] - vel[right]
            v_sig_u = jnp.abs(jnp.sum(v_ij * geometry.direction, axis=-1))
        case unknown:
            assert_never(unknown)

    if shock_alpha is not None:
        sa = _resolve_alpha_array(shock_alpha, 0.0, particles.capacity, dtype)
        particle_gate = jnp.clip(
            sa / jnp.asarray(plan.beta_limiter, dtype=dtype), zero, one
        )
        alpha_u = (
            jnp.asarray(plan.alpha_u_max, dtype=dtype)
            * half
            * (particle_gate[left] + particle_gate[right])
        )
    else:
        alpha_u = jnp.full((pairs.capacity,), plan.alpha_u_max, dtype=dtype)
    alpha_u = alpha_u * gate_arr

    grad_left = kernel.gradient(geometry.displacement, geometry.distance, h[left])
    grad_right = kernel.gradient(geometry.displacement, geometry.distance, h[right])
    avg_grad = half * (grad_left + grad_right)
    # Positive scalar radial slope F_ij = -r_hat . grad_i W_ij >= 0.
    f_bar = jnp.maximum(-jnp.sum(geometry.direction * avg_grad, axis=-1), zero)
    masses = particles.safe_masses.astype(dtype)
    u_diff = u[left] - u[right]
    # Exact antisymmetric thermal energy flux Q_ij = m_i m_j alpha_u v_sig_u F_bar / rho_bar * (u_i - u_j).
    pair_heat_exchange = jnp.where(
        valid,
        masses[left] * masses[right] * alpha_u * v_sig_u * f_bar * u_diff / safe_rho_bar,
        zero,
    )
    thermal_power = scatter_pair_exchange(
        pairs,
        -pair_heat_exchange,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    rate = jnp.where(active, thermal_power / masses, zero)
    total_energy_rate = compensated_sum(jnp.where(active, masses * rate, zero), axis=0)
    safe_u = jnp.maximum(u, jnp.finfo(dtype).tiny)
    entropy_rate = compensated_sum(
        jnp.where(active, masses * rate / safe_u, zero), axis=0
    )
    return SPHENIXConductivityResult(
        rate=rate,
        pair_signal_speed=jnp.where(valid, v_sig_u, zero),
        effective_alpha_u=jnp.where(valid, alpha_u, zero),
        total_energy_rate=total_energy_rate,
        entropy_production_rate=entropy_rate,
    )


# ---------------------------------------------------------------------------
# Reproducing kernel gradients (shared by CRKSPH and REMIX)
# ---------------------------------------------------------------------------


def crk_reproducing_gradient_state(
    particles: ParticleDiscretization,
    volume: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    quality_target: float = 0.1,
) -> ReproducingKernelGradientState:
    """Build 1st-order reproducing kernel gradients with cubic-ridge moment inversion."""
    target = _validate_quality_target(quality_target)
    vol = jnp.asarray(volume)
    dtype = vol.dtype
    h = _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pair_mask(particles, pairs, geometry, kernel, h)

    w_left = kernel.value(geometry.distance, h[left])
    w_right = kernel.value(geometry.distance, h[right])
    w_self = kernel.value(jnp.zeros_like(h), h)
    # Zeroth moment m0_i = sum_j V_j W_ij (self-inclusive for boundary stability).
    m0 = vol * w_self + scatter_pair_sum(
        pairs,
        vol[right] * w_left,
        vol[left] * w_right,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    safe_m0 = jnp.where(active & (m0 > zero), m0, one)
    # First moment m1_i = sum_j V_j (r_j - r_i) W_ij; x_ji = -displacement.
    x_ji = -geometry.displacement
    m1 = scatter_pair_sum(
        pairs,
        (vol[right] * w_left)[:, None] * x_ji,
        -(vol[left] * w_right)[:, None] * x_ji,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    centroid = jnp.where(active[:, None], m1 / safe_m0[:, None], zero)

    # Centered second moment C_i = sum_j V_j (x_ji - rbar_i) (x_ji - rbar_i)^T W_ij.
    dx_left = x_ji - centroid[left]
    dx_right = -x_ji - centroid[right]
    self_outer = (vol * w_self)[:, None, None] * (
        centroid[:, :, None] * centroid[:, None, :]
    )
    moment = self_outer + scatter_pair_sum(
        pairs,
        (vol[right] * w_left)[:, None, None]
        * (dx_left[:, :, None] * dx_left[:, None, :]),
        (vol[left] * w_right)[:, None, None]
        * (dx_right[:, :, None] * dx_right[:, None, :]),
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    inv_res = invert_regularized_moment_matrix(moment, quality_target=target)
    inv_moment = inv_res.inverse

    # Single-sided 1st-order reproducing gradients G_i(r_ij) and G_j(r_ji).
    left_grad = jnp.where(
        valid[:, None],
        w_left[:, None] * contract("pab,pb->pa", inv_moment[left], dx_left),
        zero,
    )
    right_grad = jnp.where(
        valid[:, None],
        w_right[:, None] * contract("pab,pb->pa", inv_moment[right], dx_right),
        zero,
    )
    antisym_grad = half * (left_grad - right_grad)
    return ReproducingKernelGradientState(
        centroid_offset=centroid,
        moment_matrix=moment,
        inverse_moment_matrix=inv_moment,
        left_gradient=left_grad,
        right_gradient=right_grad,
        antisymmetric_gradient=antisym_grad,
        successful=jnp.where(
            active, inv_res.successful, jnp.asarray(True, dtype=jnp.bool_)
        ),
    )


def crk_reproducing_gradient(
    particles: ParticleDiscretization,
    field: ArrayLike,
    volume: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    quality_target: float = 0.1,
) -> Array:
    """Evaluate exact 1st-order reproducing kernel gradient of a scalar or vector field."""
    values = jnp.asarray(field)
    dtype = values.dtype
    vol = jnp.asarray(volume, dtype=dtype)
    rk = crk_reproducing_gradient_state(
        particles,
        vol,
        smoothing_length,
        pairs,
        geometry,
        kernel,
        execution,
        quality_target=quality_target,
    )
    h = _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
    valid = _active_pair_mask(particles, pairs, geometry, kernel, h)
    left = pairs.left_indices
    right = pairs.right_indices
    diff_ji = values[right] - values[left]
    if values.ndim == 1:
        grad = scatter_pair_sum(
            pairs,
            (vol[right] * diff_ji)[:, None] * rk.left_gradient,
            -(vol[left] * diff_ji)[:, None] * rk.right_gradient,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=valid,
        )
        return jnp.where(
            particles.active_mask[:, None], grad, jnp.asarray(0.0, dtype=dtype)
        )
    if values.ndim == 2:
        grad = scatter_pair_sum(
            pairs,
            vol[right, None, None] * (diff_ji[:, :, None] * rk.left_gradient[:, None, :]),
            -vol[left, None, None]
            * (diff_ji[:, :, None] * rk.right_gradient[:, None, :]),
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=valid,
        )
        return jnp.where(
            particles.active_mask[:, None, None], grad, jnp.asarray(0.0, dtype=dtype)
        )
    raise ValueError("field must have shape (particles,) or (particles, components).")


# ---------------------------------------------------------------------------
# Flavor 1: Density-Energy SPH (SWIFT SPHENIX)
# ---------------------------------------------------------------------------


@final
class DensityEnergySPHPlan(StrictModule, NonTrainableState):
    """Variational density-energy (SPHENIX) compressible SPH formulation."""

    gamma: float = eqx.field(static=True)
    alpha_viscosity: float = eqx.field(static=True)
    beta_viscosity: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        gamma: float = 5.0 / 3.0,
        alpha_viscosity: float = 1.0,
        beta_viscosity: float = 2.0,
    ) -> None:
        g = _validate_positive_gamma(gamma, "DensityEnergySPHPlan")
        alpha = _validate_non_negative_finite(alpha_viscosity, "alpha_viscosity")
        beta = _validate_non_negative_finite(beta_viscosity, "beta_viscosity")
        self.gamma = g
        self.alpha_viscosity = alpha
        self.beta_viscosity = beta
        self.plan_id = canonical_fingerprint(
            {
                "kind": "density-energy-sph-plan",
                "gamma": g,
                "alpha_viscosity": alpha,
                "beta_viscosity": beta,
            }
        )


def _inviscid_density_energy_pairs(
    masses: Array,
    rho: Array,
    pressure: Array,
    velocity: Array,
    grad_left: Array,
    grad_right: Array,
    pairs: ParticlePairRelation,
    valid: Array,
    adaptive: AdaptiveSmoothingLengthState | None,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Compute inviscid pair force, thermal work, and continuity rates."""
    dtype = rho.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    safe_rho = jnp.where(rho > zero, rho, one)
    p_over_rho2 = pressure / (safe_rho * safe_rho)
    v_ij = velocity[left] - velocity[right]

    if adaptive is not None and adaptive.weight_mode == "number-density-unequal-mass":
        ot = adaptive.omega_tilde.astype(dtype)
        safe_ot = jnp.where(jnp.abs(ot) > 1e-14, ot, one)
        zeta = adaptive.zeta.astype(dtype)
        w_left = masses[right] + zeta[left] / safe_ot[left]
        w_right = masses[left] + zeta[right] / safe_ot[right]
        term_left = (masses[left] * p_over_rho2[left] * w_left)[:, None] * grad_left
        term_right = (masses[right] * p_over_rho2[right] * w_right)[:, None] * grad_right
        drho_left = w_left * jnp.sum(v_ij * grad_left, axis=-1)
        drho_right = w_right * jnp.sum(v_ij * grad_right, axis=-1)
    else:
        omega = one if adaptive is None else adaptive.omega.astype(dtype)
        safe_omega = jnp.where(jnp.abs(omega) > 1e-14, omega, one)
        if omega.ndim == 0:
            om_l = safe_omega
            om_r = safe_omega
        else:
            om_l = safe_omega[left]
            om_r = safe_omega[right]
        mm = masses[left] * masses[right]
        term_left = (mm * p_over_rho2[left] / om_l)[:, None] * grad_left
        term_right = (mm * p_over_rho2[right] / om_r)[:, None] * grad_right
        drho_left = (masses[right] / om_l) * jnp.sum(v_ij * grad_left, axis=-1)
        drho_right = (masses[left] / om_r) * jnp.sum(v_ij * grad_right, axis=-1)

    pair_force = jnp.where(valid[:, None], -(term_left + term_right), zero)
    du_left = jnp.where(valid, jnp.sum(v_ij * term_left, axis=-1), zero)
    du_right = jnp.where(valid, jnp.sum(v_ij * term_right, axis=-1), zero)
    return (
        pair_force,
        du_left,
        du_right,
        jnp.where(valid, drho_left, zero),
        jnp.where(valid, drho_right, zero),
    )


def evaluate_density_energy_sph(
    plan: DensityEnergySPHPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    velocity: ArrayLike,
    internal_energy: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    adaptive: AdaptiveSmoothingLengthState | None = None,
    shock_alpha: ArrayLike | None = None,
    conductivity: SPHENIXShockGatedConductivity | None = None,
    gravity: ArrayLike | None = None,
) -> CompressibleSPHResult:
    """Evaluate variational density-energy SPH with exact momentum/energy conservation."""
    if not isinstance(plan, DensityEnergySPHPlan):
        raise TypeError("plan must be a DensityEnergySPHPlan.")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    u = jnp.asarray(internal_energy, dtype=dtype)
    h = (
        _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
        if adaptive is None
        else adaptive.smoothing_length.astype(dtype)
    )
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    gm1 = jnp.asarray(plan.gamma - 1.0, dtype=dtype)
    pressure = jnp.where(active, gm1 * rho * u, zero)
    cs = _ideal_gas_sound_speed(plan.gamma, u, active)
    valid = _active_pair_mask(particles, pairs, geometry, kernel, h)
    left = pairs.left_indices
    right = pairs.right_indices
    grad_l = kernel.gradient(geometry.displacement, geometry.distance, h[left])
    grad_r = kernel.gradient(geometry.displacement, geometry.distance, h[right])
    masses = particles.safe_masses.astype(dtype)

    f_inv, du_inv_l, du_inv_r, drho_l, drho_r = _inviscid_density_energy_pairs(
        masses, rho, pressure, vel, grad_l, grad_r, pairs, valid, adaptive
    )
    alpha = _resolve_alpha_array(
        shock_alpha, plan.alpha_viscosity, particles.capacity, dtype
    )
    f_visc, pair_heat = _monaghan_artificial_viscosity_pair(
        masses,
        rho,
        cs,
        vel,
        alpha,
        plan.beta_viscosity,
        h,
        pairs,
        geometry,
        half * (grad_l + grad_r),
        valid,
    )
    force = scatter_pair_exchange(
        pairs,
        f_inv + f_visc,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    thermal_power = scatter_pair_sum(
        pairs,
        du_inv_l + half * pair_heat,
        du_inv_r + half * pair_heat,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    drho_dt = scatter_pair_sum(
        pairs,
        drho_l,
        drho_r,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    cond_rate = jnp.zeros((particles.capacity,), dtype=dtype)
    if conductivity is not None:
        cond_res = evaluate_sphenix_conductivity(
            conductivity,
            particles,
            rho,
            pressure,
            u,
            vel,
            h,
            pairs,
            geometry,
            kernel,
            execution,
            shock_alpha=shock_alpha,
            gravity=gravity,
        )
        cond_rate = cond_res.rate
    du_dt = thermal_power / masses + cond_rate
    visc_heat_total = compensated_sum(pair_heat, axis=0)
    return _build_conservation_ledger(
        particles, vel, force, du_dt, drho_dt, pressure, cond_rate, visc_heat_total
    )


# ---------------------------------------------------------------------------
# Flavor 2: Pressure-Energy SPH (SWIFT AnarchyPU / Hopkins 2013)
# ---------------------------------------------------------------------------


@final
class PressureEnergySPHPlan(StrictModule, NonTrainableState):
    """Hopkins (2013) / AnarchyPU smoothed pressure-energy SPH formulation."""

    gamma: float = eqx.field(static=True)
    alpha_viscosity: float = eqx.field(static=True)
    beta_viscosity: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        gamma: float = 5.0 / 3.0,
        alpha_viscosity: float = 1.0,
        beta_viscosity: float = 2.0,
    ) -> None:
        g = _validate_positive_gamma(gamma, "PressureEnergySPHPlan")
        alpha = _validate_non_negative_finite(alpha_viscosity, "alpha_viscosity")
        beta = _validate_non_negative_finite(beta_viscosity, "beta_viscosity")
        self.gamma = g
        self.alpha_viscosity = alpha
        self.beta_viscosity = beta
        self.plan_id = canonical_fingerprint(
            {
                "kind": "pressure-energy-sph-plan",
                "gamma": g,
                "alpha_viscosity": alpha,
                "beta_viscosity": beta,
            }
        )


def evaluate_pressure_energy_sph(
    plan: PressureEnergySPHPlan,
    particles: ParticleDiscretization,
    velocity: ArrayLike,
    internal_energy: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    adaptive: AdaptiveSmoothingLengthState | None = None,
    shock_alpha: ArrayLike | None = None,
    conductivity: SPHENIXShockGatedConductivity | None = None,
    gravity: ArrayLike | None = None,
) -> CompressibleSPHResult:
    """Evaluate smoothed pressure-energy SPH eliminating contact pressure blips."""
    if not isinstance(plan, PressureEnergySPHPlan):
        raise TypeError("plan must be a PressureEnergySPHPlan.")
    u = jnp.asarray(internal_energy)
    dtype = u.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    h = (
        _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
        if adaptive is None
        else adaptive.smoothing_length.astype(dtype)
    )
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    gm1 = jnp.asarray(plan.gamma - 1.0, dtype=dtype)
    masses = particles.safe_masses.astype(dtype)
    valid = _active_pair_mask(particles, pairs, geometry, kernel, h)
    left = pairs.left_indices
    right = pairs.right_indices

    # Smoothed pressure P_bar_i = (gamma - 1) sum_j m_j u_j W(r_ij, h_i).
    w_l = kernel.value(geometry.distance, h[left])
    w_r = kernel.value(geometry.distance, h[right])
    w_self = kernel.value(jnp.zeros_like(h), h)
    mu_energy = masses * u
    p_bar = gm1 * (
        mu_energy * w_self
        + scatter_pair_sum(
            pairs,
            mu_energy[right] * w_l,
            mu_energy[left] * w_r,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=valid,
        )
    )
    p_bar = jnp.where(active, p_bar, zero)
    safe_u = jnp.where(active & (u > zero), u, one)
    safe_p_bar = jnp.where(active & (p_bar > zero), p_bar, one)
    rho_eff = jnp.where(active, p_bar / (gm1 * safe_u), zero)
    cs = _ideal_gas_sound_speed(plan.gamma, u, active)

    grad_l = kernel.gradient(geometry.displacement, geometry.distance, h[left])
    grad_r = kernel.gradient(geometry.displacement, geometry.distance, h[right])

    # Optional variable-h pressure-energy coupling honoring adaptive.weight_mode.
    if adaptive is not None:
        dw_l = kernel.smoothing_length_derivative(geometry.distance, h[left])
        dw_r = kernel.smoothing_length_derivative(geometry.distance, h[right])
        dw_self = kernel.smoothing_length_derivative(jnp.zeros_like(h), h)
        dsum_dh = mu_energy * dw_self + scatter_pair_sum(
            pairs,
            mu_energy[right] * dw_l,
            mu_energy[left] * dw_r,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=valid,
        )
        dim = jnp.asarray(particles.ambient_dimension, dtype=dtype)
        eps_om = jnp.asarray(1e-14, dtype=dtype)
        match adaptive.weight_mode:
            case "number-density-unequal-mass":
                n_i = adaptive.number_density.astype(dtype)
                safe_n = jnp.where(active & (n_i > zero), n_i, one)
                ot = adaptive.omega_tilde.astype(dtype)
                safe_ot = jnp.where(jnp.abs(ot) > eps_om, ot, one)
                zeta_p = -(h / (dim * safe_n)) * dsum_dh
                weight_l = mu_energy[right] + zeta_p[left] / safe_ot[left]
                weight_r = mu_energy[left] + zeta_p[right] / safe_ot[right]
            case "mass-density":
                rho_mass = adaptive.density.astype(dtype)
                safe_rho_mass = jnp.where(active & (rho_mass > zero), rho_mass, one)
                om = adaptive.omega.astype(dtype)
                safe_om = jnp.where(jnp.abs(om) > eps_om, om, one)
                zeta_p = -(h / (dim * safe_rho_mass)) * dsum_dh
                weight_l = mu_energy[right] + masses[right] * zeta_p[left] / safe_om[left]
                weight_r = mu_energy[left] + masses[left] * zeta_p[right] / safe_om[right]
            case unknown:
                assert_never(unknown)
    else:
        weight_l = mu_energy[right]
        weight_r = mu_energy[left]

    gm1_sq = gm1 * gm1
    term_l = (gm1_sq * mu_energy[left] * weight_l / safe_p_bar[left])[:, None] * grad_l
    term_r = (gm1_sq * mu_energy[right] * weight_r / safe_p_bar[right])[:, None] * grad_r
    f_inv = jnp.where(valid[:, None], -(term_l + term_r), zero)
    v_ij = vel[left] - vel[right]
    du_inv_l = jnp.where(valid, jnp.sum(v_ij * term_l, axis=-1), zero)
    du_inv_r = jnp.where(valid, jnp.sum(v_ij * term_r, axis=-1), zero)

    alpha = _resolve_alpha_array(
        shock_alpha, plan.alpha_viscosity, particles.capacity, dtype
    )
    f_visc, pair_heat = _monaghan_artificial_viscosity_pair(
        masses,
        rho_eff,
        cs,
        vel,
        alpha,
        plan.beta_viscosity,
        h,
        pairs,
        geometry,
        half * (grad_l + grad_r),
        valid,
    )
    force = scatter_pair_exchange(
        pairs,
        f_inv + f_visc,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    thermal_power = scatter_pair_sum(
        pairs,
        du_inv_l + half * pair_heat,
        du_inv_r + half * pair_heat,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    drho_dt = scatter_pair_sum(
        pairs,
        masses[right] * jnp.sum(v_ij * grad_l, axis=-1),
        masses[left] * jnp.sum(v_ij * grad_r, axis=-1),
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    cond_rate = jnp.zeros((particles.capacity,), dtype=dtype)
    if conductivity is not None:
        cond_res = evaluate_sphenix_conductivity(
            conductivity,
            particles,
            rho_eff,
            p_bar,
            u,
            vel,
            h,
            pairs,
            geometry,
            kernel,
            execution,
            shock_alpha=shock_alpha,
            gravity=gravity,
        )
        cond_rate = cond_res.rate
    du_dt = thermal_power / masses + cond_rate
    return _build_conservation_ledger(
        particles,
        vel,
        force,
        du_dt,
        drho_dt,
        p_bar,
        cond_rate,
        compensated_sum(pair_heat, axis=0),
    )


# ---------------------------------------------------------------------------
# Flavor 3: REMIX Generalized Density-Free Reproducing-Kernel SPH
# ---------------------------------------------------------------------------


@final
class REMIXGDFRSPHPlan(StrictModule, NonTrainableState):
    """Sandnes et al. (2025) REMIX material-ID-gated density-free RK SPH."""

    gamma: float = eqx.field(static=True)
    alpha_viscosity: float = eqx.field(static=True)
    beta_viscosity: float = eqx.field(static=True)
    quality_target: float = eqx.field(static=True)
    cross_material_conductivity: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        gamma: float = 5.0 / 3.0,
        alpha_viscosity: float = 1.0,
        beta_viscosity: float = 2.0,
        quality_target: float = 0.1,
        cross_material_conductivity: float = 0.0,
    ) -> None:
        g = _validate_positive_gamma(gamma, "REMIXGDFRSPHPlan")
        alpha = _validate_non_negative_finite(alpha_viscosity, "alpha_viscosity")
        beta = _validate_non_negative_finite(beta_viscosity, "beta_viscosity")
        target = _validate_quality_target(quality_target)
        cross = float(cross_material_conductivity)
        if not isfinite(cross) or not (0.0 <= cross <= 1.0):
            raise ValueError("cross_material_conductivity must be in [0, 1].")
        self.gamma = g
        self.alpha_viscosity = alpha
        self.beta_viscosity = beta
        self.quality_target = target
        self.cross_material_conductivity = cross
        self.plan_id = canonical_fingerprint(
            {
                "kind": "remix-gdfr-sph-plan",
                "gamma": g,
                "alpha_viscosity": alpha,
                "beta_viscosity": beta,
                "quality_target": target,
                "cross_material_conductivity": cross,
            }
        )


def evaluate_remix_gdfr_sph(
    plan: REMIXGDFRSPHPlan,
    particles: ParticleDiscretization,
    velocity: ArrayLike,
    internal_energy: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    material_ids: ArrayLike | None = None,
    shock_alpha: ArrayLike | None = None,
    conductivity: SPHENIXShockGatedConductivity | None = None,
    gravity: ArrayLike | None = None,
) -> CompressibleSPHResult:
    """Evaluate REMIX density-free reproducing-kernel SPH across multi-material jumps."""
    if not isinstance(plan, REMIXGDFRSPHPlan):
        raise TypeError("plan must be a REMIXGDFRSPHPlan.")
    u = jnp.asarray(internal_energy)
    dtype = u.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    h = _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    gm1 = jnp.asarray(plan.gamma - 1.0, dtype=dtype)
    masses = particles.safe_masses.astype(dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pair_mask(particles, pairs, geometry, kernel, h)

    # Generalized density-free volume V_i = 1 / n_i avoids mass mixing across material jumps.
    num_density = variable_h_number_density(
        particles, pairs, geometry, kernel, h, execution
    )
    safe_n = jnp.where(active & (num_density > zero), num_density, one)
    volume = jnp.where(active, one / safe_n, zero)
    rho_df = jnp.where(active, masses * num_density, zero)
    pressure = jnp.where(active, gm1 * rho_df * u, zero)
    cs = _ideal_gas_sound_speed(plan.gamma, u, active)

    rk = crk_reproducing_gradient_state(
        particles,
        volume,
        h,
        pairs,
        geometry,
        kernel,
        execution,
        quality_target=plan.quality_target,
    )
    vv = volume[left] * volume[right]
    d_ij = rk.antisymmetric_gradient
    f_inv = jnp.where(
        valid[:, None],
        -(vv * (pressure[left] + pressure[right]))[:, None] * d_ij,
        zero,
    )
    v_ij = vel[left] - vel[right]
    v_dot_d = jnp.sum(v_ij * d_ij, axis=-1)
    du_inv_l = jnp.where(valid, vv * pressure[left] * v_dot_d, zero)
    du_inv_r = jnp.where(valid, vv * pressure[right] * v_dot_d, zero)

    alpha = _resolve_alpha_array(
        shock_alpha, plan.alpha_viscosity, particles.capacity, dtype
    )
    grad_l = kernel.gradient(geometry.displacement, geometry.distance, h[left])
    grad_r = kernel.gradient(geometry.displacement, geometry.distance, h[right])
    f_visc, pair_heat = _monaghan_artificial_viscosity_pair(
        masses,
        rho_df,
        cs,
        vel,
        alpha,
        plan.beta_viscosity,
        h,
        pairs,
        geometry,
        half * (grad_l + grad_r),
        valid,
    )
    force = scatter_pair_exchange(
        pairs,
        f_inv + f_visc,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    thermal_power = scatter_pair_sum(
        pairs,
        du_inv_l + half * pair_heat,
        du_inv_r + half * pair_heat,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    # Volume-consistent density rate drho_i/dt = -rho_i * div(v)_i.
    div_v_rk = scatter_pair_sum(
        pairs,
        -volume[right] * v_dot_d,
        -volume[left] * v_dot_d,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    drho_dt = jnp.where(active, -rho_df * div_v_rk, zero)

    cond_rate = jnp.zeros((particles.capacity,), dtype=dtype)
    if conductivity is not None:
        pair_gate = None
        if material_ids is not None:
            mat = jnp.asarray(material_ids)
            if mat.shape != (particles.capacity,):
                raise ValueError("material_ids must have shape (particles,).")
            same_mat = mat[left] == mat[right]
            pair_gate = jnp.where(
                same_mat,
                one,
                jnp.asarray(plan.cross_material_conductivity, dtype=dtype),
            )
        cond_res = evaluate_sphenix_conductivity(
            conductivity,
            particles,
            rho_df,
            pressure,
            u,
            vel,
            h,
            pairs,
            geometry,
            kernel,
            execution,
            shock_alpha=shock_alpha,
            gravity=gravity,
            pair_gate=pair_gate,
        )
        cond_rate = cond_res.rate
    du_dt = thermal_power / masses + cond_rate
    return _build_conservation_ledger(
        particles,
        vel,
        force,
        du_dt,
        drho_dt,
        pressure,
        cond_rate,
        compensated_sum(pair_heat, axis=0),
        extra_ok=rk.successful,
    )


# ---------------------------------------------------------------------------
# Flavor 4: CompSPH (Owen 2014 Compatible-Energy SPH)
# ---------------------------------------------------------------------------


@final
class CompSPHPlan(StrictModule, NonTrainableState):
    """Owen (2014) RK-consistent compatible-energy SPH formulation."""

    gamma: float = eqx.field(static=True)
    alpha_viscosity: float = eqx.field(static=True)
    beta_viscosity: float = eqx.field(static=True)
    weight_mode: CompatibleEnergyWeightMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        gamma: float = 5.0 / 3.0,
        alpha_viscosity: float = 1.0,
        beta_viscosity: float = 2.0,
        weight_mode: CompatibleEnergyWeightMode = "owen-entropy",
    ) -> None:
        g = _validate_positive_gamma(gamma, "CompSPHPlan")
        alpha = _validate_non_negative_finite(alpha_viscosity, "alpha_viscosity")
        beta = _validate_non_negative_finite(beta_viscosity, "beta_viscosity")
        mode = parse(weight_mode, CompatibleEnergyWeightMode, "weight_mode")
        self.gamma = g
        self.alpha_viscosity = alpha
        self.beta_viscosity = beta
        self.weight_mode = mode
        self.plan_id = canonical_fingerprint(
            {
                "kind": "compsph-plan",
                "gamma": g,
                "alpha_viscosity": alpha,
                "beta_viscosity": beta,
                "weight_mode": mode,
            }
        )


def _compatible_partition_weight(
    mode: CompatibleEnergyWeightMode,
    pressure: Array,
    rho: Array,
    gamma: float,
    pair_work: Array,
    left: Array,
    right: Array,
    /,
) -> Array:
    """Compute bounded compatible-energy pairwise weight f_ij in [0, 1]."""
    dtype = rho.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    eps = jnp.finfo(dtype).tiny
    safe_rho = jnp.maximum(rho, eps)
    safe_p = jnp.maximum(pressure, eps)

    match mode:
        case "owen-entropy":
            entropy = safe_p / (safe_rho ** jnp.asarray(gamma, dtype=dtype))
            s_i = entropy[left]
            s_j = entropy[right]
            denom = jnp.maximum(s_i + s_j, eps)
            return jnp.where(pair_work >= zero, s_j / denom, s_i / denom)
        case "pressure-weighted":
            w_i = safe_p[left] / (safe_rho[left] * safe_rho[left])
            w_j = safe_p[right] / (safe_rho[right] * safe_rho[right])
            denom = jnp.maximum(w_i + w_j, eps)
            return w_i / denom
        case "equal":
            return jnp.full(pair_work.shape, half, dtype=dtype)
        case unknown:
            assert_never(unknown)


def evaluate_compsph(
    plan: CompSPHPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    velocity: ArrayLike,
    internal_energy: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    adaptive: AdaptiveSmoothingLengthState | None = None,
    shock_alpha: ArrayLike | None = None,
    conductivity: SPHENIXShockGatedConductivity | None = None,
    gravity: ArrayLike | None = None,
    step_size: ArrayLike = 0.0,
) -> CompressibleSPHResult:
    """Evaluate Owen (2014) compatible-energy SPH with exact discrete energy balance."""
    if not isinstance(plan, CompSPHPlan):
        raise TypeError("plan must be a CompSPHPlan.")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    u = jnp.asarray(internal_energy, dtype=dtype)
    dt_val = jnp.asarray(step_size, dtype=dtype)
    h = (
        _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
        if adaptive is None
        else adaptive.smoothing_length.astype(dtype)
    )
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    gm1 = jnp.asarray(plan.gamma - 1.0, dtype=dtype)
    pressure = jnp.where(active, gm1 * rho * u, zero)
    cs = _ideal_gas_sound_speed(plan.gamma, u, active)
    valid = _active_pair_mask(particles, pairs, geometry, kernel, h)
    left = pairs.left_indices
    right = pairs.right_indices
    grad_l = kernel.gradient(geometry.displacement, geometry.distance, h[left])
    grad_r = kernel.gradient(geometry.displacement, geometry.distance, h[right])
    masses = particles.safe_masses.astype(dtype)

    f_inv, _, _, drho_l, drho_r = _inviscid_density_energy_pairs(
        masses, rho, pressure, vel, grad_l, grad_r, pairs, valid, adaptive
    )
    alpha = _resolve_alpha_array(
        shock_alpha, plan.alpha_viscosity, particles.capacity, dtype
    )
    f_visc, pair_heat = _monaghan_artificial_viscosity_pair(
        masses,
        rho,
        cs,
        vel,
        alpha,
        plan.beta_viscosity,
        h,
        pairs,
        geometry,
        half * (grad_l + grad_r),
        valid,
    )
    pair_force = f_inv + f_visc
    force = scatter_pair_exchange(
        pairs,
        pair_force,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    accel = jnp.where(active[:, None], force / masses[:, None], zero)
    # Midpoint velocity v_mid = v + 0.5 * dt * a gives exact finite-step conservation.
    v_mid = vel + half * dt_val * accel
    v_mid_ij = v_mid[left] - v_mid[right]
    pair_work = jnp.where(valid, -jnp.sum(v_mid_ij * pair_force, axis=-1), zero)
    f_ij = _compatible_partition_weight(
        plan.weight_mode, pressure, rho, plan.gamma, pair_work, left, right
    )
    f_ji = one - f_ij
    thermal_power = scatter_pair_sum(
        pairs,
        f_ij * pair_work,
        f_ji * pair_work,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    drho_dt = scatter_pair_sum(
        pairs,
        drho_l,
        drho_r,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    cond_rate = jnp.zeros((particles.capacity,), dtype=dtype)
    if conductivity is not None:
        cond_res = evaluate_sphenix_conductivity(
            conductivity,
            particles,
            rho,
            pressure,
            u,
            vel,
            h,
            pairs,
            geometry,
            kernel,
            execution,
            shock_alpha=shock_alpha,
            gravity=gravity,
        )
        cond_rate = cond_res.rate
    du_dt = thermal_power / masses + cond_rate
    return _build_conservation_ledger(
        particles,
        v_mid,
        force,
        du_dt,
        drho_dt,
        pressure,
        cond_rate,
        compensated_sum(pair_heat, axis=0),
    )


def step_compsph(
    plan: CompSPHPlan,
    particles: ParticleDiscretization,
    position: ArrayLike,
    density: ArrayLike,
    velocity: ArrayLike,
    internal_energy: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    dt: ArrayLike,
    /,
    *,
    adaptive: AdaptiveSmoothingLengthState | None = None,
    shock_alpha: ArrayLike | None = None,
    conductivity: SPHENIXShockGatedConductivity | None = None,
    gravity: ArrayLike | None = None,
) -> CompSPHStepResult:
    """Advance one compatible-energy step conserving discrete total energy exactly."""
    pos = jnp.asarray(position)
    dtype = pos.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    u = jnp.asarray(internal_energy, dtype=dtype)
    dt_val = jnp.asarray(dt, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    active = particles.active_mask
    masses = particles.safe_masses.astype(dtype)

    res = evaluate_compsph(
        plan,
        particles,
        density,
        vel,
        u,
        smoothing_length,
        pairs,
        geometry,
        kernel,
        execution,
        adaptive=adaptive,
        shock_alpha=shock_alpha,
        conductivity=conductivity,
        gravity=gravity,
        step_size=dt_val,
    )
    vel_next = jnp.where(active[:, None], vel + dt_val * res.acceleration, zero)
    u_next = jnp.where(active, u + dt_val * res.internal_energy_rate, zero)
    pos_next = jnp.where(active[:, None], pos + half * dt_val * (vel + vel_next), pos)
    e_init = compensated_sum(
        jnp.where(active, masses * (half * jnp.sum(vel * vel, axis=-1) + u), zero),
        axis=0,
    )
    e_final = compensated_sum(
        jnp.where(
            active, masses * (half * jnp.sum(vel_next * vel_next, axis=-1) + u_next), zero
        ),
        axis=0,
    )
    drift = e_final - e_init
    ok = (
        res.successful
        & jnp.all(jnp.isfinite(pos_next))
        & jnp.all(jnp.isfinite(vel_next))
        & jnp.all(jnp.isfinite(u_next))
    )
    return CompSPHStepResult(
        position=pos_next,
        velocity=vel_next,
        internal_energy=u_next,
        initial_total_energy=e_init,
        final_total_energy=e_final,
        total_energy_drift=drift,
        net_force=res.net_force,
        successful=ok,
    )


# ---------------------------------------------------------------------------
# Flavor 5: CRKSPH (Frontiere et al. 2017 Conservative Reproducing Kernel SPH)
# ---------------------------------------------------------------------------


@final
class CRKSPHPlan(StrictModule, NonTrainableState):
    """Frontiere et al. (2017) Conservative Reproducing Kernel SPH."""

    gamma: float = eqx.field(static=True)
    alpha_viscosity: float = eqx.field(static=True)
    beta_viscosity: float = eqx.field(static=True)
    quality_target: float = eqx.field(static=True)
    use_van_leer_limiter: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        gamma: float = 5.0 / 3.0,
        alpha_viscosity: float = 1.0,
        beta_viscosity: float = 2.0,
        quality_target: float = 0.1,
        use_van_leer_limiter: bool = True,
    ) -> None:
        g = _validate_positive_gamma(gamma, "CRKSPHPlan")
        alpha = _validate_non_negative_finite(alpha_viscosity, "alpha_viscosity")
        beta = _validate_non_negative_finite(beta_viscosity, "beta_viscosity")
        target = _validate_quality_target(quality_target)
        use_vl = bool(use_van_leer_limiter)
        self.gamma = g
        self.alpha_viscosity = alpha
        self.beta_viscosity = beta
        self.quality_target = target
        self.use_van_leer_limiter = use_vl
        self.plan_id = canonical_fingerprint(
            {
                "kind": "crksph-plan",
                "gamma": g,
                "alpha_viscosity": alpha,
                "beta_viscosity": beta,
                "quality_target": target,
                "use_van_leer_limiter": use_vl,
            }
        )


def _crk_slope_limited_viscosity(
    plan: CRKSPHPlan,
    particles: ParticleDiscretization,
    rho: Array,
    cs: Array,
    vel: Array,
    volume: Array,
    h: Array,
    alpha: Array,
    rk: ReproducingKernelGradientState,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    valid: Array,
    execution: ParticleExecutionPolicy,
    /,
) -> tuple[Array, Array]:
    """Compute van Leer slope-limited CRK artificial viscosity force and heat."""
    dtype = rho.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    x_ij = geometry.displacement
    v_ij = vel[left] - vel[right]

    if plan.use_van_leer_limiter:
        diff_ji = vel[right] - vel[left]
        grad_v = scatter_pair_sum(
            pairs,
            volume[right, None, None]
            * (diff_ji[:, :, None] * rk.left_gradient[:, None, :]),
            -volume[left, None, None]
            * (diff_ji[:, :, None] * rk.right_gradient[:, None, :]),
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=valid,
        )
        gv_i_x = contract("pab,pb->pa", grad_v[left], x_ij)
        gv_j_x = contract("pab,pb->pa", grad_v[right], x_ij)
        slope_i = jnp.sum(gv_i_x * x_ij, axis=-1)
        slope_j = jnp.sum(gv_j_x * x_ij, axis=-1)
        safe_sj = jnp.where(jnp.abs(slope_j) > jnp.finfo(dtype).tiny, slope_j, one)
        ratio = jnp.where(
            jnp.abs(slope_j) > jnp.finfo(dtype).tiny, slope_i / safe_sj, zero
        )
        phi = jnp.where(
            ratio > zero,
            jnp.minimum(one, four * ratio / ((one + ratio) * (one + ratio))),
            zero,
        )
        v_limited = v_ij - half * phi[:, None] * (gv_i_x + gv_j_x)
    else:
        v_limited = v_ij

    v_dot_r = jnp.sum(v_limited * x_ij, axis=-1)
    raw_v_dot_r = jnp.sum(v_ij * x_ij, axis=-1)
    h_bar = half * (h[left] + h[right])
    eps_r = jnp.asarray(0.01, dtype=dtype) * h_bar
    approaching = valid & (v_dot_r < zero) & (raw_v_dot_r < zero)
    mu_ij = jnp.where(
        approaching,
        v_dot_r / jnp.sqrt(geometry.distance * geometry.distance + eps_r * eps_r),
        zero,
    )
    c_bar = half * (cs[left] + cs[right])
    rho_bar = half * (rho[left] + rho[right])
    alpha_bar = half * (alpha[left] + alpha[right])
    q_visc = jnp.where(
        approaching,
        rho_bar
        * (
            -alpha_bar * c_bar * mu_ij
            + jnp.asarray(plan.beta_viscosity, dtype=dtype) * mu_ij * mu_ij
        ),
        zero,
    )
    vv = volume[left] * volume[right]
    # Project dissipative direction along radial pair axis for guaranteed non-negative heat.
    grad_mag = jnp.maximum(
        -jnp.sum(geometry.direction * rk.antisymmetric_gradient, axis=-1), zero
    )
    f_visc = jnp.where(
        valid[:, None],
        (vv * q_visc * grad_mag)[:, None] * geometry.direction,
        zero,
    )
    pair_heat = jnp.where(valid, -jnp.sum(v_ij * f_visc, axis=-1), zero)
    return f_visc, pair_heat


def evaluate_crksph(
    plan: CRKSPHPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    velocity: ArrayLike,
    internal_energy: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    volume: ArrayLike | None = None,
    shock_alpha: ArrayLike | None = None,
    conductivity: SPHENIXShockGatedConductivity | None = None,
    gravity: ArrayLike | None = None,
) -> CompressibleSPHResult:
    """Evaluate Frontiere et al. (2017) Conservative Reproducing Kernel SPH."""
    if not isinstance(plan, CRKSPHPlan):
        raise TypeError("plan must be a CRKSPHPlan.")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    u = jnp.asarray(internal_energy, dtype=dtype)
    h = _resolve_per_particle_h(smoothing_length, particles.capacity, dtype)
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    gm1 = jnp.asarray(plan.gamma - 1.0, dtype=dtype)
    masses = particles.safe_masses.astype(dtype)
    safe_rho = jnp.where(active & (rho > zero), rho, one)
    vol = (
        jnp.where(active, masses / safe_rho, zero)
        if volume is None
        else jnp.asarray(volume, dtype=dtype)
    )
    pressure = jnp.where(active, gm1 * rho * u, zero)
    cs = _ideal_gas_sound_speed(plan.gamma, u, active)
    valid = _active_pair_mask(particles, pairs, geometry, kernel, h)
    left = pairs.left_indices
    right = pairs.right_indices

    rk = crk_reproducing_gradient_state(
        particles,
        vol,
        h,
        pairs,
        geometry,
        kernel,
        execution,
        quality_target=plan.quality_target,
    )
    vv = vol[left] * vol[right]
    d_ij = rk.antisymmetric_gradient
    f_inv = jnp.where(
        valid[:, None],
        -(vv * (pressure[left] + pressure[right]))[:, None] * d_ij,
        zero,
    )
    v_ij = vel[left] - vel[right]
    v_dot_d = jnp.sum(v_ij * d_ij, axis=-1)
    du_inv_l = jnp.where(valid, vv * pressure[left] * v_dot_d, zero)
    du_inv_r = jnp.where(valid, vv * pressure[right] * v_dot_d, zero)

    alpha = _resolve_alpha_array(
        shock_alpha, plan.alpha_viscosity, particles.capacity, dtype
    )
    f_visc, pair_heat = _crk_slope_limited_viscosity(
        plan,
        particles,
        rho,
        cs,
        vel,
        vol,
        h,
        alpha,
        rk,
        pairs,
        geometry,
        valid,
        execution,
    )
    force = scatter_pair_exchange(
        pairs,
        f_inv + f_visc,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    thermal_power = scatter_pair_sum(
        pairs,
        du_inv_l + half * pair_heat,
        du_inv_r + half * pair_heat,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    div_v_rk = scatter_pair_sum(
        pairs,
        -vol[right] * v_dot_d,
        -vol[left] * v_dot_d,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    drho_dt = jnp.where(active, -rho * div_v_rk, zero)
    cond_rate = jnp.zeros((particles.capacity,), dtype=dtype)
    if conductivity is not None:
        cond_res = evaluate_sphenix_conductivity(
            conductivity,
            particles,
            rho,
            pressure,
            u,
            vel,
            h,
            pairs,
            geometry,
            kernel,
            execution,
            shock_alpha=shock_alpha,
            gravity=gravity,
        )
        cond_rate = cond_res.rate
    du_dt = thermal_power / masses + cond_rate
    return _build_conservation_ledger(
        particles,
        vel,
        force,
        du_dt,
        drho_dt,
        pressure,
        cond_rate,
        compensated_sum(pair_heat, axis=0),
        extra_ok=rk.successful,
    )


__all__ = [
    "CRKSPHPlan",
    "CompSPHPlan",
    "CompSPHStepResult",
    "CompatibleEnergyWeightMode",
    "CompressibleSPHResult",
    "ConductivitySignalMode",
    "CullenDehnenSwitch",
    "DensityEnergySPHPlan",
    "MAGMA2EntropyTrigger",
    "PressureEnergySPHPlan",
    "REMIXGDFRSPHPlan",
    "ReadHayfieldSwitch",
    "ReproducingKernelGradientState",
    "SPHENIXConductivityResult",
    "SPHENIXShockGatedConductivity",
    "ShockSwitchState",
    "crk_reproducing_gradient",
    "crk_reproducing_gradient_state",
    "evaluate_compsph",
    "evaluate_crksph",
    "evaluate_cullen_dehnen_switch",
    "evaluate_density_energy_sph",
    "evaluate_magma2_entropy_trigger",
    "evaluate_pressure_energy_sph",
    "evaluate_read_hayfield_switch",
    "evaluate_remix_gdfr_sph",
    "evaluate_sphenix_conductivity",
    "step_compsph",
]
