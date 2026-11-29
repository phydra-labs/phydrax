#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Price et al. (2018) SPMHD, Ballabio multi-grain 1-fluid dust, and semi-implicit 2-fluid drag."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...sparse import EdgeRelation, RelationExecutionPlan
from ...typing import parse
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


# ---------------------------------------------------------------------------
# Shared validation and 3D embedding helpers
# ---------------------------------------------------------------------------


TwoFluidSmoothingScope: TypeAlias = Literal["gas", "pair"]
TwoFluidStoppingScope: TypeAlias = Literal["dust", "pair"]


def _safe_sqrt(value: Array, /) -> Array:
    """AD-safe square root via double-where avoiding infinite gradient at zero."""
    dtype = value.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    positive = value > zero
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, one)), zero)


def _resolve_h(smoothing_length: ArrayLike, capacity: int, dtype: jnp.dtype, /) -> Array:
    h_raw = jnp.asarray(smoothing_length, dtype=dtype)
    if h_raw.ndim == 0:
        return jnp.full((capacity,), h_raw, dtype=dtype)
    if h_raw.shape == (capacity,):
        return h_raw
    raise ValueError("smoothing_length must be scalar or shape (particles,).")


def _resolve_omega(omega: ArrayLike | None, capacity: int, dtype: jnp.dtype, /) -> Array:
    if omega is None:
        return jnp.ones((capacity,), dtype=dtype)
    om = jnp.asarray(omega, dtype=dtype)
    if om.ndim == 0:
        return jnp.full((capacity,), om, dtype=dtype)
    if om.shape == (capacity,):
        return om
    raise ValueError("omega must be scalar or shape (particles,).")


def _resolve_scalar_or_particle(
    value: ArrayLike, capacity: int, dtype: jnp.dtype, name: str, /
) -> Array:
    arr = jnp.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        return jnp.full((capacity,), arr, dtype=dtype)
    if arr.shape == (capacity,):
        return arr
    raise ValueError(f"{name} must be scalar or shape (particles,).")


def _embed_3d(vec: Array, /) -> Array:
    dim = vec.shape[-1]
    if dim == 3:
        return vec
    pad = jnp.zeros(vec.shape[:-1] + (3 - dim,), dtype=vec.dtype)
    return jnp.concatenate((vec, pad), axis=-1)


def _active_pairs(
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


# ---------------------------------------------------------------------------
# 1. Price et al. (2018) Particle SPMHD
# ---------------------------------------------------------------------------


@final
class ParticleSPMHDPlan(StrictModule, NonTrainableState):
    """Price et al. (2018) SPMHD with Tricco-Price cleaning, Borve ramp, and 2-pass non-ideal MHD."""

    mu_0: float = eqx.field(static=True)
    gamma: float = eqx.field(static=True)
    cleaning_damping_ratio: float = eqx.field(static=True)
    alpha_resistivity: float = eqx.field(static=True)
    enable_borve_tensile: bool = eqx.field(static=True)
    current_gradient_correction: bool = eqx.field(static=True)
    quality_target: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        mu_0: float = 1.0,
        gamma: float = 5.0 / 3.0,
        cleaning_damping_ratio: float = 0.5,
        alpha_resistivity: float = 1.0,
        enable_borve_tensile: bool = True,
        current_gradient_correction: bool = False,
        quality_target: float = 0.1,
    ) -> None:
        mu0 = float(mu_0)
        g = float(gamma)
        sigma = float(cleaning_damping_ratio)
        alpha_b = float(alpha_resistivity)
        target = float(quality_target)
        borve = bool(enable_borve_tensile)
        grad_corr = bool(current_gradient_correction)
        if not isfinite(mu0) or mu0 <= 0.0:
            raise ValueError("mu_0 must be finite and positive.")
        if not isfinite(g) or g <= 1.0:
            raise ValueError("gamma must be finite and > 1.0.")
        if not isfinite(sigma) or sigma < 0.0:
            raise ValueError("cleaning_damping_ratio must be finite and non-negative.")
        if not isfinite(alpha_b) or alpha_b < 0.0:
            raise ValueError("alpha_resistivity must be finite and non-negative.")
        if not isfinite(target) or not (0.0 < target < 1.0):
            raise ValueError("quality_target must be finite and in (0, 1).")
        self.mu_0 = mu0
        self.gamma = g
        self.cleaning_damping_ratio = sigma
        self.alpha_resistivity = alpha_b
        self.enable_borve_tensile = borve
        self.current_gradient_correction = grad_corr
        self.quality_target = target
        self.plan_id = canonical_fingerprint(
            {
                "kind": "particle-spmhd-plan",
                "mu_0": mu0,
                "gamma": g,
                "cleaning_damping_ratio": sigma,
                "alpha_resistivity": alpha_b,
                "enable_borve_tensile": borve,
                "current_gradient_correction": grad_corr,
                "quality_target": target,
            }
        )


@final
class TriccoPriceCleaningResult(StrictModule):
    """Conjugate Tricco-Price (2012/2016) psi/c_h cleaning rates and energy ledger."""

    div_b: Array
    magnetic_rate: Array
    psi_tilde_rate: Array
    magnetic_cleaning_energy: Array
    cleaning_energy_rate: Array


@final
class NonIdealMHDResult(StrictModule):
    """2-pass Ohmic, Hall, and Ambipolar current, E-field, induction, and heating."""

    current_density: Array
    electric_field: Array
    magnetic_rate: Array
    joule_heating_rate: Array
    magnetic_energy_rate: Array
    total_energy_rate: Array


@final
class SPMHDResult(StrictModule):
    """Complete SPMHD momentum, induction, cleaning, non-ideal, and balance ledger."""

    force: Array
    conservative_force: Array
    tensile_force: Array
    acceleration: Array
    magnetic_rate: Array
    psi_tilde_rate: Array
    resistive_heating_rate: Array
    joule_heating_rate: Array
    plasma_beta: Array
    borve_chi: Array
    div_b: Array
    current_density: Array
    net_conservative_force: Array
    net_force: Array
    cleaning_energy_rate: Array
    successful: Array


def borve_tensile_ramp(
    pressure: ArrayLike,
    magnetic_field: ArrayLike,
    /,
    *,
    mu_0: float = 1.0,
) -> tuple[Array, Array]:
    """Evaluate Borve tensile instability ramp chi(beta) = clip(2 - beta, 0, 1)."""
    mu0 = float(mu_0)
    if not isfinite(mu0) or mu0 <= 0.0:
        raise ValueError("mu_0 must be finite and positive.")
    p = jnp.asarray(pressure)
    dtype = p.dtype
    b = jnp.asarray(magnetic_field, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    b_sq = jnp.sum(b * b, axis=-1)
    has_b = b_sq > jnp.finfo(dtype).tiny
    safe_b_sq = jnp.where(has_b, b_sq, one)
    beta = jnp.where(
        has_b,
        jnp.asarray(2.0 * mu0, dtype=dtype) * jnp.maximum(p, zero) / safe_b_sq,
        jnp.asarray(jnp.inf, dtype=dtype),
    )
    chi = jnp.where(has_b, jnp.clip(two - beta, zero, one), zero)
    return chi, beta


def evaluate_tricco_price_cleaning(
    plan: ParticleSPMHDPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    magnetic_field: ArrayLike,
    psi_tilde: ArrayLike,
    cleaning_speed: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    velocity_divergence: ArrayLike | None = None,
    omega: ArrayLike | None = None,
) -> TriccoPriceCleaningResult:
    """Evaluate exact conjugate Tricco-Price (2012/2016) psi_tilde = psi / c_h cleaning."""
    if not isinstance(plan, ParticleSPMHDPlan):
        raise TypeError("plan must be a ParticleSPMHDPlan.")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    b = jnp.asarray(magnetic_field, dtype=dtype)
    psi_t = jnp.asarray(psi_tilde, dtype=dtype)
    c_h = _resolve_scalar_or_particle(
        cleaning_speed, particles.capacity, dtype, "cleaning_speed"
    )
    h = _resolve_h(smoothing_length, particles.capacity, dtype)
    om = _resolve_omega(omega, particles.capacity, dtype)
    if b.shape != (particles.capacity, 3) or psi_t.shape != (particles.capacity,):
        raise ValueError(
            "magnetic_field must have shape (particles, 3) and psi_tilde (particles,)."
        )

    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    inv_mu0 = jnp.asarray(1.0 / plan.mu_0, dtype=dtype)
    masses = particles.safe_masses.astype(dtype)
    safe_rho = jnp.where(active & (rho > zero), rho, one)
    safe_om = jnp.where(jnp.abs(om) > 1e-14, om, one)

    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pairs(particles, pairs, geometry, kernel, h)
    grad_l = _embed_3d(kernel.gradient(geometry.displacement, geometry.distance, h[left]))
    grad_r = _embed_3d(
        kernel.gradient(geometry.displacement, geometry.distance, h[right])
    )

    # Difference-form div(B)_i = -(1 / (Omega_i rho_i)) sum_j m_j (B_i - B_j) . grad_i W_ij.
    b_diff = b[left] - b[right]
    div_sum = scatter_pair_sum(
        pairs,
        masses[right] * jnp.sum(b_diff * grad_l, axis=-1),
        masses[left] * jnp.sum(b_diff * grad_r, axis=-1),
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    div_b = jnp.where(active, -div_sum / (safe_om * safe_rho), zero)

    # Conjugate symmetric gradient for dB/dt_clean = -rho_i sum_j m_j (psi_i/(Om_i rho_i^2) grad_i W_i + ...).
    psi = c_h * psi_t
    psi_coeff = psi / (safe_om * safe_rho * safe_rho)
    pair_grad = (
        masses[left, None]
        * masses[right, None]
        * (psi_coeff[left, None] * grad_l + psi_coeff[right, None] * grad_r)
    )
    grad_psi_weighted = scatter_pair_exchange(
        pairs,
        pair_grad,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    db_clean = jnp.where(
        active[:, None], -(safe_rho / masses)[:, None] * grad_psi_weighted, zero
    )

    # Parabolic damping: -sigma_c * c_h / h * psi_tilde.
    sigma_c = jnp.asarray(plan.cleaning_damping_ratio, dtype=dtype)
    safe_h = jnp.maximum(h, jnp.finfo(dtype).tiny)
    damping = sigma_c * c_h / safe_h
    dpsi_dt = -c_h * div_b - damping * psi_t
    if velocity_divergence is not None:
        div_v = jnp.asarray(velocity_divergence, dtype=dtype)
        dpsi_dt = dpsi_dt - half * psi_t * div_v
    dpsi_dt = jnp.where(active, dpsi_dt, zero)

    e_particle = jnp.where(
        active,
        masses * half * inv_mu0 * (jnp.sum(b * b, axis=-1) + psi_t * psi_t) / safe_rho,
        zero,
    )
    de_particle = jnp.where(
        active,
        masses * inv_mu0 * (jnp.sum(b * db_clean, axis=-1) + psi_t * dpsi_dt) / safe_rho,
        zero,
    )
    return TriccoPriceCleaningResult(
        div_b=div_b,
        magnetic_rate=db_clean,
        psi_tilde_rate=dpsi_dt,
        magnetic_cleaning_energy=compensated_sum(e_particle, axis=0),
        cleaning_energy_rate=compensated_sum(de_particle, axis=0),
    )


def _pass1_current_density(
    plan: ParticleSPMHDPlan,
    particles: ParticleDiscretization,
    b: Array,
    masses: Array,
    safe_rho: Array,
    safe_om: Array,
    grad_l_raw: Array,
    grad_r_raw: Array,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    valid: Array,
    execution: ParticleExecutionPolicy,
    /,
) -> Array:
    """Pass 1: compute current density J = (1 / mu_0) curl(B)."""
    dtype = b.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inv_mu0 = jnp.asarray(1.0 / plan.mu_0, dtype=dtype)
    active = particles.active_mask
    left = pairs.left_indices
    right = pairs.right_indices

    if not plan.current_gradient_correction:
        grad_l = _embed_3d(grad_l_raw)
        grad_r = _embed_3d(grad_r_raw)
        b_diff = b[left] - b[right]
        # curl(B)_i = +(1 / (Omega_i rho_i)) sum_j m_j (B_i - B_j) x grad_i W_ij.
        curl_sum = scatter_pair_sum(
            pairs,
            masses[right, None] * jnp.cross(b_diff, grad_l),
            masses[left, None] * jnp.cross(b_diff, grad_r),
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=valid,
        )
        return jnp.where(
            active[:, None], inv_mu0 * curl_sum / (safe_om * safe_rho)[:, None], zero
        )

    vol = jnp.where(active, masses / safe_rho, zero)
    x_ji = -geometry.displacement
    outer_l = vol[right, None, None] * (x_ji[:, :, None] * grad_l_raw[:, None, :])
    outer_r = vol[left, None, None] * (x_ji[:, :, None] * grad_r_raw[:, None, :])
    moment = scatter_pair_sum(
        pairs,
        outer_l,
        outer_r,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    inv_m = invert_regularized_moment_matrix(
        moment, quality_target=plan.quality_target
    ).inverse
    diff_ji = b[right] - b[left]
    raw_grad = scatter_pair_sum(
        pairs,
        vol[right, None, None] * (diff_ji[:, :, None] * grad_l_raw[:, None, :]),
        vol[left, None, None] * (diff_ji[:, :, None] * grad_r_raw[:, None, :]),
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    grad_b_d = contract("nab,nbc->nac", raw_grad, inv_m)
    dim = particles.ambient_dimension
    if dim == 3:
        grad_b = grad_b_d
    else:
        pad = jnp.zeros((particles.capacity, 3, 3 - dim), dtype=dtype)
        grad_b = jnp.concatenate((grad_b_d, pad), axis=-1)
    curl_x = grad_b[:, 2, 1] - grad_b[:, 1, 2]
    curl_y = grad_b[:, 0, 2] - grad_b[:, 2, 0]
    curl_z = grad_b[:, 1, 0] - grad_b[:, 0, 1]
    curl_b = jnp.stack((curl_x, curl_y, curl_z), axis=-1)
    return jnp.where(active[:, None], inv_mu0 * curl_b, zero)


def evaluate_nonideal_mhd_two_pass(
    plan: ParticleSPMHDPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    magnetic_field: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    eta_ohmic: ArrayLike = 0.0,
    eta_hall: ArrayLike = 0.0,
    eta_ambipolar: ArrayLike = 0.0,
    omega: ArrayLike | None = None,
) -> NonIdealMHDResult:
    """Evaluate 2-pass non-ideal MHD: Ohmic, Hall, and Ambipolar induction & heating."""
    if not isinstance(plan, ParticleSPMHDPlan):
        raise TypeError("plan must be a ParticleSPMHDPlan.")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    b = jnp.asarray(magnetic_field, dtype=dtype)
    if b.shape != (particles.capacity, 3):
        raise ValueError("magnetic_field must have shape (particles, 3).")
    h = _resolve_h(smoothing_length, particles.capacity, dtype)
    om = _resolve_omega(omega, particles.capacity, dtype)
    eta_o = _resolve_scalar_or_particle(eta_ohmic, particles.capacity, dtype, "eta_ohmic")
    eta_h = _resolve_scalar_or_particle(eta_hall, particles.capacity, dtype, "eta_hall")
    eta_a = _resolve_scalar_or_particle(
        eta_ambipolar, particles.capacity, dtype, "eta_ambipolar"
    )

    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inv_mu0 = jnp.asarray(1.0 / plan.mu_0, dtype=dtype)
    masses = particles.safe_masses.astype(dtype)
    safe_rho = jnp.where(active & (rho > zero), rho, one)
    safe_om = jnp.where(jnp.abs(om) > 1e-14, om, one)

    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pairs(particles, pairs, geometry, kernel, h)
    grad_l_raw = kernel.gradient(geometry.displacement, geometry.distance, h[left])
    grad_r_raw = kernel.gradient(geometry.displacement, geometry.distance, h[right])

    # Pass 1: J = (1 / mu_0) curl(B).
    current = _pass1_current_density(
        plan,
        particles,
        b,
        masses,
        safe_rho,
        safe_om,
        grad_l_raw,
        grad_r_raw,
        pairs,
        geometry,
        valid,
        execution,
    )

    # Non-ideal electric field E_NI = eta_O J + eta_H (J x b_hat) - eta_A ((J x b_hat) x b_hat).
    b_norm_sq = jnp.sum(b * b, axis=-1)
    has_b = b_norm_sq > jnp.finfo(dtype).tiny
    b_hat = jnp.where(
        has_b[:, None],
        b / jnp.sqrt(jnp.where(has_b, b_norm_sq, one))[:, None],
        zero,
    )
    j_cross_b = jnp.cross(current, b_hat)
    j_cross_b_cross_b = jnp.cross(j_cross_b, b_hat)
    e_nonideal = (
        eta_o[:, None] * current
        + eta_h[:, None] * j_cross_b
        - eta_a[:, None] * j_cross_b_cross_b
    )
    e_nonideal = jnp.where(active[:, None], e_nonideal, zero)

    # Pass 2: conjugate symmetric curl dB/dt = -curl(E_NI).
    grad_l = _embed_3d(grad_l_raw)
    grad_r = _embed_3d(grad_r_raw)
    e_coeff = e_nonideal / (safe_om * safe_rho * safe_rho)[:, None]
    pair_curl = (
        masses[left, None]
        * masses[right, None]
        * (jnp.cross(e_coeff[left], grad_l) + jnp.cross(e_coeff[right], grad_r))
    )
    curl_weighted = scatter_pair_exchange(
        pairs,
        pair_curl,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    db_ni = jnp.where(active[:, None], (safe_rho / masses)[:, None] * curl_weighted, zero)

    # Exact Joule dissipation rate du/dt_NI = (eta_O |J|^2 + eta_A |J x b_hat|^2) / rho >= 0.
    j_sq = jnp.sum(current * current, axis=-1)
    j_perp_sq = jnp.sum(j_cross_b * j_cross_b, axis=-1)
    joule_rate = jnp.where(active, (eta_o * j_sq + eta_a * j_perp_sq) / safe_rho, zero)
    mag_energy_rate = compensated_sum(
        jnp.where(
            active, masses * inv_mu0 * jnp.sum(b * db_ni, axis=-1) / safe_rho, zero
        ),
        axis=0,
    )
    thermal_energy_rate = compensated_sum(
        jnp.where(active, masses * joule_rate, zero), axis=0
    )
    return NonIdealMHDResult(
        current_density=current,
        electric_field=e_nonideal,
        magnetic_rate=db_ni,
        joule_heating_rate=joule_rate,
        magnetic_energy_rate=mag_energy_rate,
        total_energy_rate=mag_energy_rate + thermal_energy_rate,
    )


def _transverse_artificial_resistivity(
    plan: ParticleSPMHDPlan,
    particles: ParticleDiscretization,
    rho: Array,
    vel_3d: Array,
    b: Array,
    h: Array,
    grad_l: Array,
    grad_r: Array,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    valid: Array,
    execution: ParticleExecutionPolicy,
    /,
) -> tuple[Array, Array]:
    """Transverse artificial resistivity acting strictly orthogonal to r_ij."""
    dtype = rho.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    inv_mu0 = jnp.asarray(1.0 / plan.mu_0, dtype=dtype)
    active = particles.active_mask
    masses = particles.safe_masses.astype(dtype)
    left = pairs.left_indices
    right = pairs.right_indices

    dir_3d = _embed_3d(geometry.direction)
    b_diff = b[left] - b[right]
    # Project jump orthogonal to pair unit direction so normal div(B) is untouched.
    b_diff_perp = b_diff - jnp.sum(b_diff * dir_3d, axis=-1)[:, None] * dir_3d
    v_diff = vel_3d[left] - vel_3d[right]
    v_cross_r = jnp.cross(v_diff, dir_3d)
    v_sig_shear = _safe_sqrt(jnp.sum(v_cross_r * v_cross_r, axis=-1))
    safe_rho = jnp.where(active & (rho > zero), rho, one)
    v_alfven = _safe_sqrt(inv_mu0 * jnp.sum(b * b, axis=-1) / safe_rho)
    v_sig_b = jnp.maximum(v_sig_shear, half * (v_alfven[left] + v_alfven[right]))

    avg_grad = half * (grad_l + grad_r)
    f_bar = jnp.maximum(-jnp.sum(dir_3d * avg_grad, axis=-1), zero)
    rho_bar = half * (safe_rho[left] + safe_rho[right])
    alpha_b = jnp.asarray(plan.alpha_resistivity, dtype=dtype)
    coeff = jnp.where(
        valid,
        masses[left] * masses[right] * alpha_b * v_sig_b * f_bar / (rho_bar * rho_bar),
        zero,
    )
    pair_b_exchange = -coeff[:, None] * b_diff_perp
    b_flux = scatter_pair_exchange(
        pairs,
        pair_b_exchange,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    db_res = jnp.where(active[:, None], (safe_rho / masses)[:, None] * b_flux, zero)

    pair_heat = half * inv_mu0 * coeff * jnp.sum(b_diff_perp * b_diff_perp, axis=-1)
    heat_sum = scatter_pair_sum(
        pairs,
        pair_heat,
        pair_heat,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    du_res = jnp.where(active, heat_sum / masses, zero)
    return db_res, du_res


def _spmhd_momentum_and_ideal_induction(
    plan: ParticleSPMHDPlan,
    particles: ParticleDiscretization,
    rho: Array,
    vel: Array,
    pres: Array,
    b: Array,
    safe_rho: Array,
    safe_om: Array,
    grad_l_raw: Array,
    grad_r_raw: Array,
    pairs: ParticlePairRelation,
    valid: Array,
    execution: ParticleExecutionPolicy,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compute conservative Maxwell-stress force, Borve tensile fix, and ideal induction."""
    dtype = rho.dtype
    dim = particles.ambient_dimension
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    inv_mu0 = jnp.asarray(1.0 / plan.mu_0, dtype=dtype)
    active = particles.active_mask
    masses = particles.safe_masses.astype(dtype)
    left = pairs.left_indices
    right = pairs.right_indices

    b_d = b[:, :dim]
    b_sq = jnp.sum(b * b, axis=-1)
    eye = jnp.eye(dim, dtype=dtype)[None, :, :]
    stress = -(pres + half * inv_mu0 * b_sq)[:, None, None] * eye + inv_mu0 * (
        b_d[:, :, None] * b_d[:, None, :]
    )
    stress_coeff = stress / (safe_om * safe_rho * safe_rho)[:, None, None]
    mm = masses[left] * masses[right]
    pair_cons_force = mm[:, None] * (
        contract("pab,pb->pa", stress_coeff[left], grad_l_raw)
        + contract("pab,pb->pa", stress_coeff[right], grad_r_raw)
    )
    cons_force = scatter_pair_exchange(
        pairs,
        pair_cons_force,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    cons_force = jnp.where(active[:, None], cons_force, zero)

    chi, beta = borve_tensile_ramp(pres, b, mu_0=plan.mu_0)
    if plan.enable_borve_tensile:
        b_coeff = b_d / (safe_om * safe_rho * safe_rho)[:, None]
        pair_div_b_sym = mm * (
            jnp.sum(b_coeff[left] * grad_l_raw, axis=-1)
            + jnp.sum(b_coeff[right] * grad_r_raw, axis=-1)
        )
        sym_div_weighted = scatter_pair_exchange(
            pairs,
            pair_div_b_sym,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=valid,
        )
        tensile_force = jnp.where(
            active[:, None],
            -(chi * inv_mu0 * sym_div_weighted)[:, None] * b_d,
            zero,
        )
    else:
        tensile_force = jnp.zeros_like(cons_force)

    vel_3d = _embed_3d(vel)
    grad_l = _embed_3d(grad_l_raw)
    grad_r = _embed_3d(grad_r_raw)
    v_diff = vel_3d[left] - vel_3d[right]
    # Ideal induction: dB/dt = (B . grad) v - B (div v).
    ind_left = masses[right, None] * (
        v_diff * jnp.sum(b[left] * grad_l, axis=-1)[:, None]
        - b[left] * jnp.sum(v_diff * grad_l, axis=-1)[:, None]
    )
    ind_right = masses[left, None] * (
        v_diff * jnp.sum(b[right] * grad_r, axis=-1)[:, None]
        - b[right] * jnp.sum(v_diff * grad_r, axis=-1)[:, None]
    )
    ind_sum = scatter_pair_sum(
        pairs,
        ind_left,
        ind_right,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    db_ideal = jnp.where(active[:, None], -ind_sum / (safe_om * safe_rho)[:, None], zero)

    div_v_sum = scatter_pair_sum(
        pairs,
        masses[right] * jnp.sum(v_diff * grad_l, axis=-1),
        masses[left] * jnp.sum(v_diff * grad_r, axis=-1),
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    div_v = jnp.where(active, -div_v_sum / (safe_om * safe_rho), zero)
    return cons_force, tensile_force, db_ideal, div_v, chi, beta


def evaluate_spmhd(
    plan: ParticleSPMHDPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    velocity: ArrayLike,
    pressure: ArrayLike,
    magnetic_field: ArrayLike,
    psi_tilde: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    cleaning_speed: ArrayLike | None = None,
    eta_ohmic: ArrayLike = 0.0,
    eta_hall: ArrayLike = 0.0,
    eta_ambipolar: ArrayLike = 0.0,
    omega: ArrayLike | None = None,
) -> SPMHDResult:
    """Evaluate full Price et al. (2018) SPMHD forces, induction, cleaning, and non-ideal terms."""
    if not isinstance(plan, ParticleSPMHDPlan):
        raise TypeError("plan must be a ParticleSPMHDPlan.")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    pres = jnp.asarray(pressure, dtype=dtype)
    b = jnp.asarray(magnetic_field, dtype=dtype)
    psi_t = jnp.asarray(psi_tilde, dtype=dtype)
    h = _resolve_h(smoothing_length, particles.capacity, dtype)
    om = _resolve_omega(omega, particles.capacity, dtype)
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inv_mu0 = jnp.asarray(1.0 / plan.mu_0, dtype=dtype)
    masses = particles.safe_masses.astype(dtype)
    safe_rho = jnp.where(active & (rho > zero), rho, one)
    safe_om = jnp.where(jnp.abs(om) > 1e-14, om, one)

    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pairs(particles, pairs, geometry, kernel, h)
    grad_l_raw = kernel.gradient(geometry.displacement, geometry.distance, h[left])
    grad_r_raw = kernel.gradient(geometry.displacement, geometry.distance, h[right])

    cons_force, tensile_force, db_ideal, div_v, chi, beta = (
        _spmhd_momentum_and_ideal_induction(
            plan,
            particles,
            rho,
            vel,
            pres,
            b,
            safe_rho,
            safe_om,
            grad_l_raw,
            grad_r_raw,
            pairs,
            valid,
            execution,
        )
    )
    if cleaning_speed is None:
        cs_sq = jnp.asarray(plan.gamma, dtype=dtype) * jnp.maximum(pres, zero) / safe_rho
        va_sq = inv_mu0 * jnp.sum(b * b, axis=-1) / safe_rho
        c_h = jnp.sqrt(jnp.maximum(cs_sq + va_sq, jnp.finfo(dtype).tiny))
    else:
        c_h = _resolve_scalar_or_particle(
            cleaning_speed, particles.capacity, dtype, "cleaning_speed"
        )

    cleaning = evaluate_tricco_price_cleaning(
        plan,
        particles,
        rho,
        b,
        psi_t,
        c_h,
        h,
        pairs,
        geometry,
        kernel,
        execution,
        velocity_divergence=div_v,
        omega=om,
    )
    db_res, du_res = _transverse_artificial_resistivity(
        plan,
        particles,
        rho,
        _embed_3d(vel),
        b,
        h,
        _embed_3d(grad_l_raw),
        _embed_3d(grad_r_raw),
        pairs,
        geometry,
        valid,
        execution,
    )
    nonideal = evaluate_nonideal_mhd_two_pass(
        plan,
        particles,
        rho,
        b,
        h,
        pairs,
        geometry,
        kernel,
        execution,
        eta_ohmic=eta_ohmic,
        eta_hall=eta_hall,
        eta_ambipolar=eta_ambipolar,
        omega=om,
    )

    total_force = cons_force + tensile_force
    accel = jnp.where(active[:, None], total_force / masses[:, None], zero)
    db_total = db_ideal + cleaning.magnetic_rate + db_res + nonideal.magnetic_rate
    ok = (
        jnp.all(jnp.isfinite(total_force))
        & jnp.all(jnp.isfinite(db_total))
        & jnp.all(jnp.isfinite(cleaning.psi_tilde_rate))
    )
    return SPMHDResult(
        force=total_force,
        conservative_force=cons_force,
        tensile_force=tensile_force,
        acceleration=accel,
        magnetic_rate=db_total,
        psi_tilde_rate=cleaning.psi_tilde_rate,
        resistive_heating_rate=du_res,
        joule_heating_rate=nonideal.joule_heating_rate,
        plasma_beta=beta,
        borve_chi=chi,
        div_b=cleaning.div_b,
        current_density=nonideal.current_density,
        net_conservative_force=compensated_sum(cons_force, axis=0),
        net_force=compensated_sum(total_force, axis=0),
        cleaning_energy_rate=cleaning.cleaning_energy_rate,
        successful=ok,
    )


# ---------------------------------------------------------------------------
# 2. Ballabio (2018) / Hutchison-Price Multi-Grain 1-Fluid Dust
# ---------------------------------------------------------------------------


@final
class MultiGrainOneFluidDustPlan(StrictModule, NonTrainableState):
    """Ballabio et al. (2018) multi-grain 1-fluid dust-gas terminal-velocity plan."""

    species_count: int = eqx.field(static=True)
    distance_softening: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        species_count: int,
        /,
        *,
        distance_softening: float = 0.01,
    ) -> None:
        if isinstance(species_count, bool) or not isinstance(species_count, int):
            raise ValueError("species_count must be a positive integer.")
        if species_count < 1:
            raise ValueError("species_count must be >= 1.")
        soft = float(distance_softening)
        if not isfinite(soft) or soft <= 0.0:
            raise ValueError("distance_softening must be finite and positive.")
        self.species_count = species_count
        self.distance_softening = soft
        self.plan_id = canonical_fingerprint(
            {
                "kind": "multigrain-one-fluid-dust-plan",
                "species_count": species_count,
                "distance_softening": soft,
            }
        )


@final
class MultiGrainOneFluidDustResult(StrictModule):
    """Conservative multi-grain 1-fluid dust rates, drifts, and mass/momentum ledger."""

    dust_fractions: Array
    gas_fraction: Array
    ballabio_s_rate: Array
    dust_fraction_rate: Array
    delta_velocity: Array
    barycentric_drift: Array
    force: Array
    acceleration: Array
    net_dust_mass_rate: Array
    net_gas_mass_rate: Array
    net_force: Array
    successful: Array


def dust_fractions_from_ballabio(ballabio_s: ArrayLike, /) -> tuple[Array, Array]:
    """Exact bijection eps_k = s_k^2 / (1 + sum_m s_m^2) guaranteeing 0 <= eps_k, sum < 1."""
    s = jnp.asarray(ballabio_s)
    if not jnp.issubdtype(s.dtype, jnp.inexact):
        s = s.astype(jnp.float64)
    if s.ndim < 1:
        raise ValueError("ballabio_s must have at least one species trailing axis.")
    one = jnp.asarray(1.0, dtype=s.dtype)
    s_sq = s * s
    denom = one + jnp.sum(s_sq, axis=-1, keepdims=True)
    eps = s_sq / denom
    eps_gas = one / denom[..., 0]
    return eps, eps_gas


def ballabio_from_dust_fractions(dust_fractions: ArrayLike, /) -> Array:
    """Inverse map s_k = sqrt(eps_k / (1 - sum_m eps_m)) for valid dust fractions."""
    eps = jnp.asarray(dust_fractions)
    if not jnp.issubdtype(eps.dtype, jnp.inexact):
        eps = eps.astype(jnp.float64)
    if eps.ndim < 1:
        raise ValueError("dust_fractions must have at least one species trailing axis.")
    one = jnp.asarray(1.0, dtype=eps.dtype)
    zero = jnp.asarray(0.0, dtype=eps.dtype)
    total = jnp.sum(eps, axis=-1, keepdims=True)
    eps_checked = eqx.error_if(
        eps,
        jnp.any((eps < zero) | (total >= one) | ~jnp.isfinite(eps)),
        "dust_fractions must satisfy eps_k >= 0 and sum_k eps_k < 1.",
    )
    eps_gas = jnp.maximum(
        one - jnp.sum(eps_checked, axis=-1, keepdims=True), jnp.finfo(eps.dtype).tiny
    )
    return _safe_sqrt(jnp.maximum(eps_checked, zero) / eps_gas)


def evaluate_multigrain_one_fluid_dust(
    plan: MultiGrainOneFluidDustPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    pressure: ArrayLike,
    ballabio_s: ArrayLike,
    stopping_times: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    omega: ArrayLike | None = None,
) -> MultiGrainOneFluidDustResult:
    """Evaluate Ballabio (2018) / Hutchison-Price multi-grain 1-fluid dust evolution."""
    if not isinstance(plan, MultiGrainOneFluidDustPlan):
        raise TypeError("plan must be a MultiGrainOneFluidDustPlan.")
    rho = jnp.asarray(density)
    dtype = rho.dtype
    pres = jnp.asarray(pressure, dtype=dtype)
    s = jnp.asarray(ballabio_s, dtype=dtype)
    ts = jnp.asarray(stopping_times, dtype=dtype)
    count = particles.capacity
    k_count = plan.species_count
    if s.shape != (count, k_count) or ts.shape != (count, k_count):
        raise ValueError(
            "ballabio_s and stopping_times must have shape (particles, species_count)."
        )

    h = _resolve_h(smoothing_length, count, dtype)
    om = _resolve_omega(omega, count, dtype)
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    masses = particles.safe_masses.astype(dtype)
    safe_rho = jnp.where(active & (rho > zero), rho, one)
    safe_om = jnp.where(jnp.abs(om) > 1e-14, om, one)

    eps, eps_gas = dust_fractions_from_ballabio(s)
    # Effective multi-grain stopping time t_tilde_k = t_{s,k} - sum_m eps_m t_{s,m}.
    mean_ts = jnp.sum(eps * ts, axis=-1, keepdims=True)
    ts_tilde = ts - mean_ts

    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pairs(particles, pairs, geometry, kernel, h)
    grad_l = kernel.gradient(geometry.displacement, geometry.distance, h[left])
    grad_r = kernel.gradient(geometry.displacement, geometry.distance, h[right])
    avg_grad = half * (grad_l + grad_r)

    # Exact antisymmetric mixture pressure force F_i (sum F_i == 0).
    p_coeff = pres / (safe_om * safe_rho * safe_rho)
    mm = masses[left] * masses[right]
    pair_force = -mm[:, None] * (
        p_coeff[left, None] * grad_l + p_coeff[right, None] * grad_r
    )
    force = scatter_pair_exchange(
        pairs,
        pair_force,
        size=count,
        accumulation=execution.accumulation,
        valid=valid,
    )
    force = jnp.where(active[:, None], force, zero)
    accel = jnp.where(active[:, None], force / masses[:, None], zero)

    # Terminal-velocity relative drift delta_v_k = t_{s,k} * grad(P) / (eps_g * rho).
    # Since F_i = -m_i grad(P) / rho_i, grad(P) / rho_i = -accel_i.
    grad_p_over_rho = -accel
    delta_v = (ts / eps_gas[:, None])[:, :, None] * grad_p_over_rho[:, None, :]
    bary_drift = (ts_tilde / eps_gas[:, None])[:, :, None] * grad_p_over_rho[:, None, :]

    # Conservative dust mass diffusion (Ballabio et al. 2018 Eqs. 15-16, singularity-free).
    f_bar = jnp.maximum(-jnp.sum(geometry.direction * avg_grad, axis=-1), zero)
    h_bar = half * (h[left] + h[right])
    soft_r = jnp.asarray(plan.distance_softening, dtype=dtype) * h_bar
    r_eff = jnp.sqrt(geometry.distance * geometry.distance + soft_r * soft_r)
    q_base = jnp.where(
        valid,
        mm
        * (pres[left] - pres[right])
        * f_bar
        / (safe_rho[left] * safe_rho[right] * r_eff),
        zero,
    )
    ts_sum = ts_tilde[left] + ts_tilde[right]
    q_pair = q_base[:, None] * ts_sum
    # m_i * deps_{k,i}/dt = sum_j s_{k,i} s_{k,j} Q_{k,ij} (exact antisymmetry => sum m_i deps/dt == 0).
    pair_eps_mass = (s[left] * s[right]) * q_pair
    m_deps = scatter_pair_exchange(
        pairs,
        pair_eps_mass,
        size=count,
        accumulation=execution.accumulation,
        valid=valid,
    )
    deps_dt = jnp.where(active[:, None], m_deps / masses[:, None], zero)

    # Singularity-free Ballabio ds/dt: (1 / (2 eps_g)) * (sum_j s_{k,j} Q_{k,ij} / m_i + s_{k,i} sum_m deps_{m,i}/dt).
    m_s_flux = scatter_pair_sum(
        pairs,
        s[right] * q_pair,
        -s[left] * q_pair,
        size=count,
        accumulation=execution.accumulation,
        valid=valid,
    )
    sum_deps = jnp.sum(deps_dt, axis=-1, keepdims=True)
    ds_dt = jnp.where(
        active[:, None],
        half * (m_s_flux / masses[:, None] + s * sum_deps) / eps_gas[:, None],
        zero,
    )

    net_dust_mass_rate = compensated_sum(
        jnp.where(active[:, None], masses[:, None] * deps_dt, zero), axis=0
    )
    net_gas_mass_rate = -compensated_sum(net_dust_mass_rate, axis=0)
    net_force = compensated_sum(force, axis=0)
    ok = (
        jnp.all(jnp.isfinite(ds_dt))
        & jnp.all(jnp.isfinite(deps_dt))
        & jnp.all(jnp.isfinite(force))
        & jnp.all(eps >= zero)
        & jnp.all(eps_gas > zero)
    )
    return MultiGrainOneFluidDustResult(
        dust_fractions=jnp.where(active[:, None], eps, zero),
        gas_fraction=jnp.where(active, eps_gas, one),
        ballabio_s_rate=ds_dt,
        dust_fraction_rate=deps_dt,
        delta_velocity=jnp.where(active[:, None, None], delta_v, zero),
        barycentric_drift=jnp.where(active[:, None, None], bary_drift, zero),
        force=force,
        acceleration=accel,
        net_dust_mass_rate=net_dust_mass_rate,
        net_gas_mass_rate=net_gas_mass_rate,
        net_force=net_force,
        successful=ok,
    )


# ---------------------------------------------------------------------------
# 3. Loren-Aguilar & Bate (2014/2015) Semi-Implicit 2-Fluid Drag
# ---------------------------------------------------------------------------


@final
class SemiImplicitTwoFluidDragPlan(StrictModule, NonTrainableState):
    """Loren-Aguilar & Bate (2014/2015) exact exponential semi-implicit 2-fluid drag."""

    minimum_stopping_time: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, *, minimum_stopping_time: float = 1e-30) -> None:
        min_ts = float(minimum_stopping_time)
        if not isfinite(min_ts) or min_ts <= 0.0:
            raise ValueError("minimum_stopping_time must be finite and positive.")
        self.minimum_stopping_time = min_ts
        self.plan_id = canonical_fingerprint(
            {
                "kind": "semi-implicit-two-fluid-drag-plan",
                "minimum_stopping_time": min_ts,
            }
        )


@final
class TwoFluidDragStepResult(StrictModule):
    """Updated gas/dust velocities, exact relative velocity, heating, and momentum ledger."""

    gas_velocity: Array
    dust_velocity: Array
    relative_velocity: Array
    drag_heating: Array
    initial_momentum: Array
    final_momentum: Array
    momentum_error: Array
    successful: Array


@final
class SPHTwoFluidDragStepResult(StrictModule):
    """Pairwise convex mass-partitioned SPH 2-fluid exponential drag step result."""

    gas_velocity: Array
    dust_velocity: Array
    drag_heating: Array
    initial_momentum: Array
    final_momentum: Array
    momentum_error: Array
    successful: Array


def _exact_drag_exponential_factors(
    dt: Array,
    stopping_time: Array,
    minimum_stopping_time: float,
    /,
) -> tuple[Array, Array, Array]:
    """Return (decay = exp(-dt/t_s), one_minus_decay = 1 - exp(-dt/t_s), t_s_safe)."""
    dtype = dt.dtype
    ts_safe = jnp.maximum(stopping_time, jnp.asarray(minimum_stopping_time, dtype=dtype))
    ratio = jnp.maximum(dt, jnp.asarray(0.0, dtype=dtype)) / ts_safe
    decay = jnp.exp(-ratio)
    one_minus_decay = -jnp.expm1(-ratio)
    return decay, one_minus_decay, ts_safe


def step_two_fluid_drag(
    plan: SemiImplicitTwoFluidDragPlan,
    gas_mass: ArrayLike,
    dust_mass: ArrayLike,
    gas_velocity: ArrayLike,
    dust_velocity: ArrayLike,
    stopping_time: ArrayLike,
    dt: ArrayLike,
    /,
    *,
    gas_acceleration: ArrayLike | None = None,
    dust_acceleration: ArrayLike | None = None,
) -> TwoFluidDragStepResult:
    """Exact analytical Loren-Aguilar & Bate (2014) exponential 2-fluid drag step."""
    if not isinstance(plan, SemiImplicitTwoFluidDragPlan):
        raise TypeError("plan must be a SemiImplicitTwoFluidDragPlan.")
    v_g = jnp.asarray(gas_velocity)
    if not jnp.issubdtype(v_g.dtype, jnp.inexact):
        v_g = v_g.astype(jnp.float64)
    dtype = v_g.dtype
    v_d = jnp.asarray(dust_velocity, dtype=dtype)
    if v_d.shape != v_g.shape or v_g.ndim < 1:
        raise ValueError("gas_velocity and dust_velocity must match and have rank >= 1.")
    batch_shape = v_g.shape[:-1]
    m_g = jnp.broadcast_to(jnp.asarray(gas_mass, dtype=dtype), batch_shape)
    m_d = jnp.broadcast_to(jnp.asarray(dust_mass, dtype=dtype), batch_shape)
    ts = jnp.broadcast_to(jnp.asarray(stopping_time, dtype=dtype), batch_shape)
    dt_val = jnp.broadcast_to(jnp.asarray(dt, dtype=dtype), batch_shape)
    a_g = (
        jnp.zeros_like(v_g)
        if gas_acceleration is None
        else jnp.broadcast_to(jnp.asarray(gas_acceleration, dtype=dtype), v_g.shape)
    )
    a_d = (
        jnp.zeros_like(v_d)
        if dust_acceleration is None
        else jnp.broadcast_to(jnp.asarray(dust_acceleration, dtype=dtype), v_d.shape)
    )

    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    m_tot = jnp.maximum(m_g + m_d, jnp.finfo(dtype).tiny)
    eps_g = m_g / m_tot
    eps_d = m_d / m_tot
    mu = (m_g * m_d) / m_tot

    decay, one_minus_decay, ts_safe = _exact_drag_exponential_factors(
        dt_val, ts, plan.minimum_stopping_time
    )
    v_cm = eps_g[..., None] * v_g + eps_d[..., None] * v_d
    a_cm = eps_g[..., None] * a_g + eps_d[..., None] * a_d
    v_cm_next = v_cm + dt_val[..., None] * a_cm

    dv_n = v_d - v_g
    a_diff = a_d - a_g
    v_term = a_diff * ts_safe[..., None]
    dv_next = dv_n * decay[..., None] + v_term * one_minus_decay[..., None]

    v_g_next = v_cm_next - eps_d[..., None] * dv_next
    v_d_next = v_cm_next + eps_g[..., None] * dv_next

    # Exact closed-form analytical drag dissipation integral int_0^dt (mu/t_s) |dv(t)|^2 dt >= 0.
    u0 = dv_n - v_term
    ratio = jnp.maximum(dt_val, zero) / ts_safe
    one_minus_decay2 = -jnp.expm1(-two * ratio)
    drag_heat = mu * (
        ratio * jnp.sum(v_term * v_term, axis=-1)
        + two * jnp.sum(v_term * u0, axis=-1) * one_minus_decay
        + half * jnp.sum(u0 * u0, axis=-1) * one_minus_decay2
    )
    drag_heat = jnp.maximum(drag_heat, zero)

    flat_mg = m_g.reshape((-1, 1))
    flat_md = m_d.reshape((-1, 1))
    dim = v_g.shape[-1]
    p_init = compensated_sum(
        flat_mg * v_g.reshape((-1, dim)) + flat_md * v_d.reshape((-1, dim)), axis=0
    )
    p_expected = compensated_sum(
        flat_mg * (v_g + dt_val[..., None] * a_g).reshape((-1, dim))
        + flat_md * (v_d + dt_val[..., None] * a_d).reshape((-1, dim)),
        axis=0,
    )
    p_final = compensated_sum(
        flat_mg * v_g_next.reshape((-1, dim)) + flat_md * v_d_next.reshape((-1, dim)),
        axis=0,
    )
    mom_err = p_final - p_expected
    ok = (
        jnp.all(jnp.isfinite(v_g_next))
        & jnp.all(jnp.isfinite(v_d_next))
        & jnp.all(jnp.isfinite(drag_heat))
        & jnp.all(m_g > zero)
        & jnp.all(m_d > zero)
    )
    return TwoFluidDragStepResult(
        gas_velocity=v_g_next,
        dust_velocity=v_d_next,
        relative_velocity=dv_next,
        drag_heating=drag_heat,
        initial_momentum=p_init,
        final_momentum=p_final,
        momentum_error=mom_err,
        successful=ok,
    )


def _scatter_indexed(
    target_indices: Array,
    values: Array,
    valid: Array,
    size: int,
    execution: ParticleExecutionPolicy,
    /,
) -> Array:
    """Reduce pair payloads onto one particle set honoring ParticleExecutionPolicy."""
    count = values.shape[0]
    if count == 0:
        return jnp.zeros((int(size),) + values.shape[1:], dtype=values.dtype)
    relation = EdgeRelation(
        jnp.arange(count, dtype=jnp.int32),
        target_indices,
        source_size=count,
        target_size=int(size),
        valid=valid,
    )
    reduced, _ = (
        RelationExecutionPlan()
        .prepare(relation)
        .reduce(
            values,
            accumulation=execution.accumulation,
            output="dense",
        )
    )
    return reduced


def _resolve_two_fluid_pair_inputs(
    smoothing_length: ArrayLike,
    stopping_time: ArrayLike,
    h_scope: TwoFluidSmoothingScope,
    ts_scope: TwoFluidStoppingScope,
    left: Array,
    right: Array,
    gas_capacity: int,
    dust_capacity: int,
    pair_capacity: int,
    dtype: DTypeLike,
    /,
) -> tuple[Array, Array]:
    h_raw = jnp.asarray(smoothing_length, dtype=dtype)
    if h_raw.ndim == 0:
        h_eval = h_raw
    else:
        match h_scope:
            case "gas":
                if h_raw.shape != (gas_capacity,):
                    raise ValueError(
                        "smoothing_length must have shape (gas_particles.capacity,) "
                        "for smoothing_length_scope='gas'."
                    )
                h_eval = h_raw[left]
            case "pair":
                if h_raw.shape != (pair_capacity,):
                    raise ValueError(
                        "smoothing_length must have shape (pairs.capacity,) "
                        "for smoothing_length_scope='pair'."
                    )
                h_eval = h_raw
            case unknown:
                assert_never(unknown)

    ts_raw = jnp.asarray(stopping_time, dtype=dtype)
    if ts_raw.ndim == 0:
        ts_pair = jnp.broadcast_to(ts_raw, (pair_capacity,))
    else:
        match ts_scope:
            case "dust":
                if ts_raw.shape != (dust_capacity,):
                    raise ValueError(
                        "stopping_time must have shape (dust_particles.capacity,) "
                        "for stopping_time_scope='dust'."
                    )
                ts_pair = ts_raw[right]
            case "pair":
                if ts_raw.shape != (pair_capacity,):
                    raise ValueError(
                        "stopping_time must have shape (pairs.capacity,) "
                        "for stopping_time_scope='pair'."
                    )
                ts_pair = ts_raw
            case unknown:
                assert_never(unknown)
    return h_eval, ts_pair


def step_sph_two_fluid_drag(
    plan: SemiImplicitTwoFluidDragPlan,
    gas_particles: ParticleDiscretization,
    dust_particles: ParticleDiscretization,
    gas_velocity: ArrayLike,
    dust_velocity: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    stopping_time: ArrayLike,
    dt: ArrayLike,
    execution: ParticleExecutionPolicy,
    /,
    *,
    gas_acceleration: ArrayLike | None = None,
    dust_acceleration: ArrayLike | None = None,
    smoothing_length_scope: TwoFluidSmoothingScope = "gas",
    stopping_time_scope: TwoFluidStoppingScope = "dust",
) -> SPHTwoFluidDragStepResult:
    """Pairwise convex mass-partitioned SPH 2-fluid exponential drag step.

    ``pairs.left_indices`` index gas particles and ``pairs.right_indices`` index
    dust particles. Strictly conserves total gas+dust momentum and remains
    unconditionally stable for arbitrarily small stopping times ``t_s -> 0``.
    ``smoothing_length_scope`` and ``stopping_time_scope`` explicitly declare
    whether 1D arrays are indexed per-particle (``"gas"``/``"dust"``) or
    per-pair (``"pair"``); scalars broadcast under either scope.
    """
    if not isinstance(plan, SemiImplicitTwoFluidDragPlan):
        raise TypeError("plan must be a SemiImplicitTwoFluidDragPlan.")
    h_scope = parse(
        smoothing_length_scope, TwoFluidSmoothingScope, "smoothing_length_scope"
    )
    ts_scope = parse(stopping_time_scope, TwoFluidStoppingScope, "stopping_time_scope")
    v_g = jnp.asarray(gas_velocity)
    dtype = v_g.dtype
    v_d = jnp.asarray(dust_velocity, dtype=dtype)
    dim = gas_particles.ambient_dimension
    if v_g.shape != (gas_particles.capacity, dim) or v_d.shape != (
        dust_particles.capacity,
        dim,
    ):
        raise ValueError(
            "Gas and dust velocities must match particle capacities/dimension."
        )

    a_g = (
        jnp.zeros_like(v_g)
        if gas_acceleration is None
        else jnp.asarray(gas_acceleration, dtype=dtype)
    )
    a_d = (
        jnp.zeros_like(v_d)
        if dust_acceleration is None
        else jnp.asarray(dust_acceleration, dtype=dtype)
    )
    dt_val = jnp.asarray(dt, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)

    left = pairs.left_indices
    right = pairs.right_indices
    h_eval, ts_pair = _resolve_two_fluid_pair_inputs(
        smoothing_length,
        stopping_time,
        h_scope,
        ts_scope,
        left,
        right,
        gas_particles.capacity,
        dust_particles.capacity,
        pairs.capacity,
        dtype,
    )

    g_active = gas_particles.active_mask
    d_active = dust_particles.active_mask
    valid = (
        pairs.valid
        & geometry.valid
        & g_active[left]
        & d_active[right]
        & (geometry.distance < jnp.asarray(kernel.support_factor, dtype=dtype) * h_eval)
    )
    w_pair = jnp.where(valid, kernel.value(geometry.distance, h_eval), zero)

    # Normalize kernel weights per gas and per dust particle for convex mass partitioning.
    w_gas_sum = _scatter_indexed(left, w_pair, valid, gas_particles.capacity, execution)
    w_dust_sum = _scatter_indexed(
        right, w_pair, valid, dust_particles.capacity, execution
    )
    safe_wg = jnp.where(w_gas_sum > zero, w_gas_sum, one)
    safe_wd = jnp.where(w_dust_sum > zero, w_dust_sum, one)

    m_g = gas_particles.safe_masses.astype(dtype)
    m_d = dust_particles.safe_masses.astype(dtype)
    m_g_ab = jnp.where(valid, m_g[left] * (w_pair / safe_wg[left]), zero)
    m_d_ab = jnp.where(valid, m_d[right] * (w_pair / safe_wd[right]), zero)
    m_sum_ab = m_g_ab + m_d_ab
    mu_ab = jnp.where(
        valid & (m_sum_ab > zero),
        (m_g_ab * m_d_ab) / jnp.where(m_sum_ab > zero, m_sum_ab, one),
        zero,
    )
    decay, one_minus_decay, ts_safe = _exact_drag_exponential_factors(
        jnp.broadcast_to(dt_val, (pairs.capacity,)),
        ts_pair,
        plan.minimum_stopping_time,
    )

    dv_ab = v_d[right] - v_g[left]
    a_diff_ab = a_d[right] - a_g[left]
    v_term_ab = a_diff_ab * ts_safe[:, None]
    dv_next_ab = dv_ab * decay[:, None] + v_term_ab * one_minus_decay[:, None]

    # Exact impulse transferred from dust b to gas a: J_ab = mu_ab * ((dv_ab + dt a_diff) - dv_next).
    impulse_ab = jnp.where(
        valid[:, None],
        mu_ab[:, None] * (dv_ab + dt_val * a_diff_ab - dv_next_ab),
        zero,
    )
    gas_impulse = _scatter_indexed(
        left, impulse_ab, valid, gas_particles.capacity, execution
    )
    dust_impulse = _scatter_indexed(
        right, -impulse_ab, valid, dust_particles.capacity, execution
    )

    v_g_next = jnp.where(
        g_active[:, None],
        v_g + dt_val * a_g + gas_impulse / m_g[:, None],
        zero,
    )
    v_d_next = jnp.where(
        d_active[:, None],
        v_d + dt_val * a_d + dust_impulse / m_d[:, None],
        zero,
    )

    u0 = dv_ab - v_term_ab
    ratio = jnp.maximum(dt_val, zero) / ts_safe
    one_minus_decay2 = -jnp.expm1(-two * ratio)
    pair_heat = jnp.where(
        valid,
        jnp.maximum(
            mu_ab
            * (
                ratio * jnp.sum(v_term_ab * v_term_ab, axis=-1)
                + two * jnp.sum(v_term_ab * u0, axis=-1) * one_minus_decay
                + half * jnp.sum(u0 * u0, axis=-1) * one_minus_decay2
            ),
            zero,
        ),
        zero,
    )
    gas_heat = _scatter_indexed(left, pair_heat, valid, gas_particles.capacity, execution)

    p_init = compensated_sum(
        jnp.where(g_active[:, None], m_g[:, None] * v_g, zero), axis=0
    ) + compensated_sum(jnp.where(d_active[:, None], m_d[:, None] * v_d, zero), axis=0)
    p_expected = compensated_sum(
        jnp.where(g_active[:, None], m_g[:, None] * (v_g + dt_val * a_g), zero), axis=0
    ) + compensated_sum(
        jnp.where(d_active[:, None], m_d[:, None] * (v_d + dt_val * a_d), zero), axis=0
    )
    p_final = compensated_sum(
        jnp.where(g_active[:, None], m_g[:, None] * v_g_next, zero), axis=0
    ) + compensated_sum(
        jnp.where(d_active[:, None], m_d[:, None] * v_d_next, zero), axis=0
    )
    ok = (
        jnp.all(jnp.isfinite(v_g_next))
        & jnp.all(jnp.isfinite(v_d_next))
        & jnp.all(jnp.isfinite(gas_heat))
    )
    return SPHTwoFluidDragStepResult(
        gas_velocity=v_g_next,
        dust_velocity=v_d_next,
        drag_heating=gas_heat,
        initial_momentum=p_init,
        final_momentum=p_final,
        momentum_error=p_final - p_expected,
        successful=ok,
    )


__all__ = [
    "MultiGrainOneFluidDustPlan",
    "MultiGrainOneFluidDustResult",
    "NonIdealMHDResult",
    "ParticleSPMHDPlan",
    "SPMHDResult",
    "SPHTwoFluidDragStepResult",
    "SemiImplicitTwoFluidDragPlan",
    "TriccoPriceCleaningResult",
    "TwoFluidDragStepResult",
    "TwoFluidSmoothingScope",
    "TwoFluidStoppingScope",
    "ballabio_from_dust_fractions",
    "borve_tensile_ramp",
    "dust_fractions_from_ballabio",
    "evaluate_multigrain_one_fluid_dust",
    "evaluate_nonideal_mhd_two_pass",
    "evaluate_spmhd",
    "evaluate_tricco_price_cleaning",
    "step_sph_two_fluid_drag",
    "step_two_fluid_drag",
]
