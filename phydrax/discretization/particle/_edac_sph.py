#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""EDAC-SPH with BQL pressure smoothing, GTVF transport, implicit shifting, and ALE fluxes."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._custom_root import custom_root
from ..._fingerprint import canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...linalg import SmallLinearSolvePlan, solve_small_linear
from ...typing import parse
from ._core import ParticleDiscretization
from ._free_surface import FreeSurfaceState
from ._neighborhood import AbstractPreparedParticleNeighborhood
from ._pairwise import (
    particle_pair_geometry,
    ParticleBox,
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy, ParticlePrecisionPolicy
from ._smoothing import AbstractSPHSmoothingKernel
from ._sph_operators import _resolve_kernel_gradient_and_mask, _validated_active_density
from ._wcsph import _symmetric_min_eigenvalue, MarroneUmbrellaFreeSurfaceState


EDACPressureGradientMode: TypeAlias = Literal["bql", "symmetric"]
FreeSurfaceShiftProjection: TypeAlias = Literal["smooth", "hard"]


# ---------------------------------------------------------------------------
# 1. EDAC-SPH & BQL Average-Pressure Smoothing
# ---------------------------------------------------------------------------


def compute_average_pressure(
    particles: ParticleDiscretization,
    pressure: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    /,
    *,
    execution: ParticleExecutionPolicy | None = None,
    precision: ParticlePrecisionPolicy | None = None,
) -> Array:
    """Compute BQL Shepard-averaged local baseline pressure p_avg_i = sum_j p_j W_ij / sum_j W_ij."""
    if not isinstance(particles, ParticleDiscretization):
        raise TypeError("particles must be a ParticleDiscretization.")
    if not isinstance(kernel, AbstractSPHSmoothingKernel):
        raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
    execution_ = ParticleExecutionPolicy() if execution is None else execution
    precision_ = ParticlePrecisionPolicy() if precision is None else precision
    p = precision_.evaluation(pressure)
    if p.shape != (particles.capacity,):
        raise ValueError("pressure must have shape (particles,).")
    dtype = p.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    active = particles.active_mask
    h = jnp.asarray(smoothing_length, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    valid = (
        pairs.valid
        & geometry.valid
        & jnp.asarray(physical_pairs, dtype=jnp.bool_)
        & active[left]
        & active[right]
    )
    weights = precision_.evaluation(kernel.value(geometry.distance, h))
    self_w = precision_.evaluation(kernel.value(zero, h))
    numerator = p * self_w + scatter_pair_sum(
        pairs,
        precision_.accumulation(p[right] * weights),
        precision_.accumulation(p[left] * weights),
        size=particles.capacity,
        accumulation=execution_.accumulation,
        valid=valid,
    )
    denominator = self_w + scatter_pair_sum(
        pairs,
        precision_.accumulation(weights),
        precision_.accumulation(weights),
        size=particles.capacity,
        accumulation=execution_.accumulation,
        valid=valid,
    )
    positive = active & (denominator > zero)
    safe_denom = jnp.where(positive, denominator, one)
    p_avg = jnp.where(positive, numerator / safe_denom, zero)
    return precision_.output(p_avg)


@final
class EDACEvaluationResult(StrictModule):
    """Force, pressure rate, BQL baseline pressure, and damping diagnostics for EDAC-SPH."""

    force: Array
    acceleration: Array
    pressure_rate: Array
    velocity_divergence: Array
    pressure_laplacian: Array
    average_pressure: Array
    edac_viscosity: Array
    pressure_variance_rate: Array
    net_force: Array


@final
class EDACStepResult(StrictModule):
    """State and pressure-variance evidence for one EDAC-SPH integration step."""

    position: Array
    velocity: Array
    pressure: Array
    pressure_variance_initial: Array
    pressure_variance_final: Array
    net_force: Array
    successful: Array


@final
class EDACSPHPlan(StrictModule, NonTrainableState):
    """Ramachandran & Puri (2019) Entropically Damped Artificial Compressibility SPH."""

    sound_speed: float = eqx.field(static=True)
    reference_density: float = eqx.field(static=True)
    alpha_edac: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    pressure_gradient_mode: EDACPressureGradientMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        reference_density: float,
        sound_speed: float,
        /,
        *,
        alpha_edac: float = 0.5,
        regularization: float = 0.01,
        pressure_gradient_mode: EDACPressureGradientMode = "bql",
        plan_id: str | None = None,
    ) -> None:
        rho0 = float(reference_density)
        cs = float(sound_speed)
        alpha = float(alpha_edac)
        reg = float(regularization)
        mode = parse(
            pressure_gradient_mode, EDACPressureGradientMode, "pressure_gradient_mode"
        )
        if not isfinite(rho0) or rho0 <= 0.0:
            raise ValueError("reference_density must be finite and positive.")
        if not isfinite(cs) or cs <= 0.0:
            raise ValueError("sound_speed must be finite and positive.")
        if not isfinite(alpha) or alpha < 0.0:
            raise ValueError("alpha_edac must be finite and non-negative.")
        if not isfinite(reg) or reg <= 0.0:
            raise ValueError("regularization must be finite and positive.")
        generated = canonical_fingerprint(
            {
                "kind": "edac-sph-plan",
                "reference_density": rho0,
                "sound_speed": cs,
                "alpha_edac": alpha,
                "regularization": reg,
                "pressure_gradient_mode": mode,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.reference_density = rho0
        self.sound_speed = cs
        self.alpha_edac = alpha
        self.regularization = reg
        self.pressure_gradient_mode = mode
        self.plan_id = identifier

    def edac_viscosity(self, smoothing_length: ArrayLike, /) -> Array:
        """Return EDAC pressure diffusivity nu_edac = alpha_edac * h * c_s / 8."""
        h = jnp.asarray(smoothing_length)
        dtype = h.dtype if jnp.issubdtype(h.dtype, jnp.inexact) else jnp.float64
        h = h.astype(dtype)
        return (
            jnp.asarray(self.alpha_edac / 8.0, dtype=dtype)
            * h
            * jnp.asarray(self.sound_speed, dtype=dtype)
        )

    def _pressure_force(
        self,
        volume: Array,
        density: Array,
        pressure: Array,
        average_pressure: Array,
        pairs: ParticlePairRelation,
        grad_w: Array,
        valid: Array,
        count: int,
        execution: ParticleExecutionPolicy,
        precision: ParticlePrecisionPolicy,
        /,
    ) -> Array:
        left = pairs.left_indices
        right = pairs.right_indices
        match self.pressure_gradient_mode:
            case "bql":
                # Basa-Quinlan-Lastiwka (2009) baseline-subtracted pressure gradient.
                two = jnp.asarray(2.0, dtype=pressure.dtype)
                pair_vol = volume[left] * volume[right]
                p_sum = pressure[left] + pressure[right]
                left_force = (-pair_vol * (p_sum - two * average_pressure[left]))[
                    :, None
                ] * grad_w
                right_force = (pair_vol * (p_sum - two * average_pressure[right]))[
                    :, None
                ] * grad_w
                return precision.evaluation(
                    scatter_pair_sum(
                        pairs,
                        precision.accumulation(left_force),
                        precision.accumulation(right_force),
                        size=count,
                        accumulation=execution.accumulation,
                        valid=valid,
                    )
                )
            case "symmetric":
                pair_vol_sq = volume[left] ** 2 + volume[right] ** 2
                p_bar = (
                    density[right] * pressure[left] + density[left] * pressure[right]
                ) / (density[left] + density[right])
                pair_force = (-pair_vol_sq * p_bar)[:, None] * grad_w
                return precision.evaluation(
                    scatter_pair_exchange(
                        pairs,
                        precision.accumulation(pair_force),
                        size=count,
                        accumulation=execution.accumulation,
                        valid=valid,
                    )
                )
            case _:
                assert_never(self.pressure_gradient_mode)

    def evaluate(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        velocity: ArrayLike,
        pressure: ArrayLike,
        /,
        *,
        density: ArrayLike | None = None,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: ArrayLike,
        physical_pairs: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> EDACEvaluationResult:
        """Evaluate EDAC pressure evolution dp/dt and BQL/symmetric pressure force."""
        if not isinstance(particles, ParticleDiscretization):
            raise TypeError("particles must be a ParticleDiscretization.")
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        count = particles.capacity
        dimension = particles.ambient_dimension
        vel = precision_.evaluation(velocity)
        press = precision_.evaluation(pressure)
        if vel.shape != (count, dimension) or press.shape != (count,):
            raise ValueError("velocity and pressure shapes must match particle support.")
        dtype = vel.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        active = particles.active_mask
        rho = (
            jnp.full((count,), self.reference_density, dtype=dtype)
            if density is None
            else precision_.evaluation(density)
        )
        safe_rho = _validated_active_density(rho, active)
        masses = precision_.evaluation(particles.safe_masses)
        volume = jnp.where(active, masses / safe_rho, zero)
        h = jnp.asarray(smoothing_length, dtype=dtype)
        grad_w, valid = _resolve_kernel_gradient_and_mask(
            pairs, geometry, kernel, h, physical_pairs, None, precision_
        )
        left = pairs.left_indices
        right = pairs.right_indices
        valid = valid & active[left] & active[right]

        # 1. Velocity divergence: div(v)_i = sum_j V_j (v_j - v_i) . grad_i W_ij.
        dv = vel[right] - vel[left]
        pair_div = jnp.sum(dv * grad_w, axis=-1)
        div_v = precision_.evaluation(
            scatter_pair_sum(
                pairs,
                precision_.accumulation(volume[right] * pair_div),
                precision_.accumulation(volume[left] * pair_div),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        div_v = jnp.where(active, div_v, zero)

        # 2. Cleary-Monaghan / Morris SPH pressure Laplacian (dissipates checkerboard noise).
        displacement = precision_.evaluation(geometry.displacement)
        distance = precision_.evaluation(geometry.distance)
        radial = jnp.sum(displacement * grad_w, axis=-1)
        denom = (
            distance * distance + jnp.asarray(self.regularization, dtype=dtype) * h * h
        )
        pair_lap = two * (press[left] - press[right]) * radial / denom
        lap_p = precision_.evaluation(
            scatter_pair_sum(
                pairs,
                precision_.accumulation(volume[right] * pair_lap),
                precision_.accumulation(-volume[left] * pair_lap),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        lap_p = jnp.where(active, lap_p, zero)

        nu_edac = self.edac_viscosity(h).astype(dtype)
        cs_sq = jnp.asarray(self.sound_speed**2, dtype=dtype)
        pressure_rate = jnp.where(
            active, -safe_rho * cs_sq * div_v + nu_edac * lap_p, zero
        )

        p_avg = compute_average_pressure(
            particles,
            press,
            pairs,
            geometry,
            valid,
            kernel,
            h,
            execution=execution_,
            precision=precision_,
        )
        force = self._pressure_force(
            volume,
            safe_rho,
            press,
            precision_.evaluation(p_avg),
            pairs,
            grad_w,
            valid,
            count,
            execution_,
            precision_,
        )
        force = jnp.where(active[:, None], force, zero)
        acceleration = jnp.where(active[:, None], force / masses[:, None], zero)

        active_vol = jnp.where(active, precision_.certification(volume), zero)
        total_vol = jnp.maximum(
            compensated_sum(active_vol), jnp.asarray(1e-30, dtype=active_vol.dtype)
        )
        p_cert = precision_.certification(press)
        p_mean = compensated_sum(active_vol * p_cert) / total_vol
        diff_term = precision_.certification(nu_edac * lap_p)
        p_var_rate = two * compensated_sum(active_vol * (p_cert - p_mean) * diff_term)
        del one
        return EDACEvaluationResult(
            force=precision_.output(force),
            acceleration=precision_.output(acceleration),
            pressure_rate=precision_.output(pressure_rate),
            velocity_divergence=precision_.output(div_v),
            pressure_laplacian=precision_.output(lap_p),
            average_pressure=p_avg,
            edac_viscosity=nu_edac,
            pressure_variance_rate=p_var_rate,
            net_force=compensated_sum(precision_.certification(force), axis=0),
        )

    def step(
        self,
        particles: ParticleDiscretization,
        neighborhood: AbstractPreparedParticleNeighborhood,
        position: ArrayLike,
        velocity: ArrayLike,
        pressure: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        density: ArrayLike | None = None,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: ArrayLike,
        external_acceleration: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> EDACStepResult:
        """Advance (position, velocity, pressure) by one 2nd-order predictor-corrector step."""
        execution_ = (
            ParticleExecutionPolicy(realization=neighborhood.backend)
            if execution is None
            else execution
        )
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        pos0 = precision_.evaluation(position)
        vel0 = precision_.evaluation(velocity)
        p0 = precision_.evaluation(pressure)
        dtype = pos0.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        dt = eqx.error_if(
            dt,
            ~jnp.isfinite(dt) | (dt <= zero),
            "step_size must be finite and positive.",
        )
        active = particles.active_mask
        ext_acc = (
            jnp.zeros_like(pos0)
            if external_acceleration is None
            else jnp.where(
                active[:, None], precision_.evaluation(external_acceleration), zero
            )
        )

        def eval_at(
            pos_c: Array, vel_c: Array, p_c: Array
        ) -> tuple[EDACEvaluationResult, Array]:
            nb = neighborhood.build(pos_c)
            pos_ok = nb.require_success(pos_c)
            geom = particle_pair_geometry(pos_ok, nb.pair_relation, box=neighborhood.box)
            phys = geom.valid & (geom.distance < kernel.support_radius(smoothing_length))
            ev = self.evaluate(
                particles,
                nb.pair_relation,
                geom,
                vel_c,
                p_c,
                density=density,
                kernel=kernel,
                smoothing_length=smoothing_length,
                physical_pairs=phys,
                execution=execution_,
                precision=precision_,
            )
            return ev, nb.successful

        def pressure_variance(p_val: Array) -> Array:
            p_cert = precision_.certification(p_val)
            act_f = active.astype(p_cert.dtype)
            cnt = jnp.maximum(jnp.sum(act_f), jnp.asarray(1.0, dtype=p_cert.dtype))
            mean = (
                compensated_sum(
                    jnp.where(active, p_cert, jnp.asarray(0.0, dtype=p_cert.dtype))
                )
                / cnt
            )
            return (
                compensated_sum(
                    jnp.where(
                        active, (p_cert - mean) ** 2, jnp.asarray(0.0, dtype=p_cert.dtype)
                    )
                )
                / cnt
            )

        var0 = pressure_variance(p0)
        ev0, ok0 = eval_at(pos0, vel0, p0)
        pos_mid = jnp.where(active[:, None], pos0 + half * dt * vel0, pos0)
        vel_mid = jnp.where(
            active[:, None], vel0 + half * dt * (ev0.acceleration + ext_acc), zero
        )
        p_mid = jnp.where(active, p0 + half * dt * ev0.pressure_rate, zero)

        ev1, ok1 = eval_at(pos_mid, vel_mid, p_mid)
        pos1 = jnp.where(active[:, None], pos0 + dt * vel_mid, pos0)
        vel1 = jnp.where(active[:, None], vel0 + dt * (ev1.acceleration + ext_acc), zero)
        p1 = jnp.where(active, p0 + dt * ev1.pressure_rate, zero)
        var1 = pressure_variance(p1)
        finite = (
            jnp.all(jnp.isfinite(pos1))
            & jnp.all(jnp.isfinite(vel1))
            & jnp.all(jnp.isfinite(p1))
        )
        return EDACStepResult(
            position=precision_.output(pos1),
            velocity=precision_.output(vel1),
            pressure=precision_.output(p1),
            pressure_variance_initial=var0,
            pressure_variance_final=var1,
            net_force=ev1.net_force,
            successful=ok0 & ok1 & finite,
        )


# ---------------------------------------------------------------------------
# 2. Free-Surface-Safe Generalized Transport Velocity Formulation (GTVF)
# ---------------------------------------------------------------------------


@final
class GTVFResult(StrictModule):
    """Free-surface-safe GTVF transport velocity, artificial stress, and mass flux."""

    transport_velocity: Array
    velocity_shift: Array
    background_acceleration: Array
    stress_tensor: Array
    stress_force: Array
    stress_acceleration: Array
    density_flux_rate: Array
    interior_weight: Array
    net_stress_force: Array


@final
class GTVFTransportPlan(StrictModule, NonTrainableState):
    """Zhang-Hu-Adams (2017) free-surface-safe Generalized Transport Velocity Formulation."""

    background_pressure: float = eqx.field(static=True)
    maximum_shift_speed: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        background_pressure: float,
        *,
        maximum_shift_speed: float | None = None,
        plan_id: str | None = None,
    ) -> None:
        p_bg = float(background_pressure)
        if not isfinite(p_bg) or p_bg <= 0.0:
            raise ValueError("background_pressure must be finite and positive.")
        max_speed: float | None = None
        if maximum_shift_speed is not None:
            max_speed = float(maximum_shift_speed)
            if not isfinite(max_speed) or max_speed <= 0.0:
                raise ValueError("maximum_shift_speed must be finite and positive.")
        generated = canonical_fingerprint(
            {
                "kind": "gtvf-transport-plan",
                "background_pressure": p_bg,
                "maximum_shift_speed": max_speed,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.background_pressure = p_bg
        self.maximum_shift_speed = max_speed
        self.plan_id = identifier

    def evaluate(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        velocity: ArrayLike,
        density: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel | None = None,
        smoothing_length: ArrayLike | None = None,
        physical_pairs: ArrayLike | None = None,
        kernel_gradient: ArrayLike | None = None,
        free_surface_weight: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> GTVFResult:
        """Evaluate interior-only background shift and conservative transport stress."""
        if not isinstance(particles, ParticleDiscretization):
            raise TypeError("particles must be a ParticleDiscretization.")
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        count = particles.capacity
        dimension = particles.ambient_dimension
        vel = precision_.evaluation(velocity)
        rho = precision_.evaluation(density)
        if vel.shape != (count, dimension) or rho.shape != (count,):
            raise ValueError("velocity and density shapes must match particle support.")
        dtype = vel.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        dt = eqx.error_if(
            dt,
            ~jnp.isfinite(dt) | (dt < zero),
            "step_size must be finite and non-negative.",
        )
        active = particles.active_mask
        safe_rho = _validated_active_density(rho, active)
        masses = precision_.evaluation(particles.safe_masses)
        volume = jnp.where(active, masses / safe_rho, zero)
        grad_w, valid = _resolve_kernel_gradient_and_mask(
            pairs,
            geometry,
            kernel,
            smoothing_length,
            physical_pairs,
            kernel_gradient,
            precision_,
        )
        left = pairs.left_indices
        right = pairs.right_indices
        valid = valid & active[left] & active[right]

        if free_surface_weight is None:
            interior_w = active.astype(dtype)
        else:
            fs_w = precision_.evaluation(free_surface_weight)
            if fs_w.shape != (count,):
                raise ValueError("free_surface_weight must have shape (particles,).")
            interior_w = jnp.where(active, jnp.clip(one - fs_w, zero, one), zero)

        # Background tensile-instability pressure gradient applied ONLY to interior particles.
        pair_vol_sq = volume[left] ** 2 + volume[right] ** 2
        p_bg = jnp.asarray(self.background_pressure, dtype=dtype)
        raw_bg_force = precision_.evaluation(
            scatter_pair_exchange(
                pairs,
                precision_.accumulation((-p_bg * pair_vol_sq)[:, None] * grad_w),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        bg_acc = jnp.where(
            active[:, None],
            (interior_w / masses)[:, None] * raw_bg_force,
            zero,
        )
        delta_v = dt * bg_acc
        if self.maximum_shift_speed is not None:
            speed_sq = jnp.sum(delta_v * delta_v, axis=-1)
            moving = speed_sq > zero
            speed = jnp.where(moving, jnp.sqrt(jnp.where(moving, speed_sq, one)), zero)
            max_spd = jnp.asarray(self.maximum_shift_speed, dtype=dtype)
            scale = jnp.minimum(one, max_spd / jnp.where(moving, speed, one))
            delta_v = delta_v * scale[:, None]
        v_adv = jnp.where(active[:, None], vel + delta_v, zero)

        # Conservative transport stress tensor A_i = rho_i * (v_i otimes delta_v_i).
        stress = jnp.where(
            active[:, None, None],
            safe_rho[:, None, None] * contract("ni,nj->nij", vel, delta_v),
            zero,
        )
        pair_stress_vec = contract("eab,eb->ea", stress[left] + stress[right], grad_w)
        pair_stress_force = (half * pair_vol_sq)[:, None] * pair_stress_vec
        stress_force = precision_.evaluation(
            scatter_pair_exchange(
                pairs,
                precision_.accumulation(pair_stress_force),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        stress_force = jnp.where(active[:, None], stress_force, zero)
        stress_acc = jnp.where(active[:, None], stress_force / masses[:, None], zero)

        # Conservative ALE mass flux associated with delta_v.
        mass_flux = (
            safe_rho[left, None] * delta_v[left] + safe_rho[right, None] * delta_v[right]
        )
        pair_mass_dot = jnp.sum(mass_flux * grad_w, axis=-1)
        density_flux = precision_.evaluation(
            scatter_pair_sum(
                pairs,
                precision_.accumulation(volume[right] * pair_mass_dot),
                precision_.accumulation(-volume[left] * pair_mass_dot),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        density_flux = jnp.where(active, density_flux, zero)
        return GTVFResult(
            transport_velocity=precision_.output(v_adv),
            velocity_shift=precision_.output(delta_v),
            background_acceleration=precision_.output(bg_acc),
            stress_tensor=precision_.output(stress),
            stress_force=precision_.output(stress_force),
            stress_acceleration=precision_.output(stress_acc),
            density_flux_rate=precision_.output(density_flux),
            interior_weight=precision_.output(interior_w),
            net_stress_force=compensated_sum(
                precision_.certification(stress_force), axis=0
            ),
        )


# ---------------------------------------------------------------------------
# 3. Differentiable Implicit Particle Shifting (IFT custom_root + solve_small_linear)
# ---------------------------------------------------------------------------


@final
class ImplicitParticleShiftingResult(StrictModule):
    """Implicit particle shift, concentration gradient, regularized Hessian, and solve status."""

    shifted_position: Array
    shift: Array
    concentration_gradient: Array
    hessian: Array
    condition_estimate: Array
    residual_norm: Array
    successful: Array


def _solve_implicit_shift_ift(
    h_reg: Array,
    j_vec: Array,
    dimension: int,
    singular_tolerance: float,
    maximum_condition: float,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Solve H_reg @ delta_x = -J via solve_small_linear with exact IFT custom_root."""
    primal_plan = SmallLinearSolvePlan(
        dimension,
        singular_tolerance=singular_tolerance,
        maximum_condition=maximum_condition,
        refinement_iterations=1,
    )
    tangent_plan = SmallLinearSolvePlan(
        dimension,
        singular_tolerance=singular_tolerance,
        maximum_condition=maximum_condition,
        refinement_iterations=0,
    )
    identity = jnp.broadcast_to(
        jnp.eye(dimension, dtype=h_reg.dtype),
        h_reg.shape,
    )

    def residual(delta_x: Array) -> Array:
        return contract("nij,nj->ni", h_reg, delta_x) + j_vec

    def primal_solve(
        _f: object, _guess: Array
    ) -> tuple[Array, tuple[Array, Array, Array]]:
        solved = solve_small_linear(primal_plan, h_reg, -j_vec)
        return solved.value, (
            solved.condition_estimate,
            solved.residual_norm,
            solved.successful,
        )

    def tangent_solve(_linear_fn: object, rhs: Array) -> Array:
        # Solve for batched H_reg^{-1} on primal matrix so tangent action is purely linear in rhs.
        inv_h = solve_small_linear(tangent_plan, h_reg, identity).value
        return contract("nij,nj->ni", inv_h, rhs)

    delta_x, aux = custom_root(
        residual,
        jnp.zeros_like(j_vec),
        primal_solve,
        tangent_solve,
        has_aux=True,
    )
    cond, res_norm, solved_ok = aux
    return delta_x, cond, res_norm, solved_ok


def _apply_free_surface_shift_projection(
    shift: Array,
    projection_mode: FreeSurfaceShiftProjection,
    free_surface: FreeSurfaceState | MarroneUmbrellaFreeSurfaceState | None,
    free_surface_normal: ArrayLike | None,
    free_surface_weight: ArrayLike | None,
    free_surface_mask: ArrayLike | None,
    /,
) -> Array:
    if (
        free_surface is None
        and free_surface_normal is None
        and free_surface_weight is None
        and free_surface_mask is None
    ):
        return shift
    dtype = shift.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    if free_surface is not None:
        fs = (
            free_surface.free_surface
            if isinstance(free_surface, MarroneUmbrellaFreeSurfaceState)
            else free_surface
        )
        normal = fs.normal.astype(dtype)
        weight = fs.smooth_weight.astype(dtype)
        mask = fs.hard_mask.astype(jnp.bool_)
    else:
        if free_surface_normal is None:
            raise ValueError(
                "free_surface_normal is required when supplying free_surface_weight or free_surface_mask."
            )
        normal = jnp.asarray(free_surface_normal, dtype=dtype)
        weight = (
            jnp.ones((shift.shape[0],), dtype=dtype)
            if free_surface_weight is None
            else jnp.clip(jnp.asarray(free_surface_weight, dtype=dtype), zero, one)
        )
        mask = (
            weight >= jnp.asarray(0.5, dtype=dtype)
            if free_surface_mask is None
            else jnp.asarray(free_surface_mask, dtype=jnp.bool_)
        )
    norm_sq = jnp.sum(normal * normal, axis=-1)
    has_norm = norm_sq > zero
    unit_n = jnp.where(
        has_norm[:, None],
        normal / jnp.sqrt(jnp.where(has_norm, norm_sq, one))[:, None],
        zero,
    )
    normal_comp = jnp.sum(shift * unit_n, axis=-1)[:, None] * unit_n
    match projection_mode:
        case "smooth":
            return shift - jnp.clip(weight, zero, one)[:, None] * normal_comp
        case "hard":
            return jnp.where(mask[:, None], shift - normal_comp, shift)
        case _:
            assert_never(projection_mode)


@final
class ImplicitParticleShiftingPlan(StrictModule, NonTrainableState):
    """Differentiable Newton/Hessian implicit particle shifting (H delta_x = -J)."""

    regularization: float = eqx.field(static=True)
    step_scale: float = eqx.field(static=True)
    maximum_shift_fraction: float | None = eqx.field(static=True)
    free_surface_projection: FreeSurfaceShiftProjection = eqx.field(static=True)
    maximum_condition: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        regularization: float = 0.05,
        step_scale: float = 0.5,
        maximum_shift_fraction: float | None = 0.25,
        free_surface_projection: FreeSurfaceShiftProjection = "smooth",
        maximum_condition: float = 1e10,
        plan_id: str | None = None,
    ) -> None:
        reg = float(regularization)
        scale = float(step_scale)
        max_cond = float(maximum_condition)
        proj = parse(
            free_surface_projection,
            FreeSurfaceShiftProjection,
            "free_surface_projection",
        )
        if not isfinite(reg) or reg <= 0.0:
            raise ValueError("regularization must be finite and positive.")
        if not isfinite(scale) or not (0.0 < scale <= 1.0):
            raise ValueError("step_scale must be finite and in (0, 1].")
        if not isfinite(max_cond) or max_cond <= 1.0:
            raise ValueError("maximum_condition must be finite and > 1.")
        max_frac: float | None = None
        if maximum_shift_fraction is not None:
            max_frac = float(maximum_shift_fraction)
            if not isfinite(max_frac) or max_frac <= 0.0:
                raise ValueError("maximum_shift_fraction must be finite and positive.")
        generated = canonical_fingerprint(
            {
                "kind": "implicit-particle-shifting-plan",
                "regularization": reg,
                "step_scale": scale,
                "maximum_shift_fraction": max_frac,
                "free_surface_projection": proj,
                "maximum_condition": max_cond,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.regularization = reg
        self.step_scale = scale
        self.maximum_shift_fraction = max_frac
        self.free_surface_projection = proj
        self.maximum_condition = max_cond
        self.plan_id = identifier

    def evaluate(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        position: ArrayLike,
        density: ArrayLike,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: ArrayLike,
        box: ParticleBox | None = None,
        physical_pairs: ArrayLike | None = None,
        free_surface: FreeSurfaceState | MarroneUmbrellaFreeSurfaceState | None = None,
        free_surface_normal: ArrayLike | None = None,
        free_surface_weight: ArrayLike | None = None,
        free_surface_mask: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> ImplicitParticleShiftingResult:
        """Solve (H_i + lambda I) delta_x_i = -J_i with exact IFT differentiation."""
        if not isinstance(particles, ParticleDiscretization):
            raise TypeError("particles must be a ParticleDiscretization.")
        if not isinstance(pairs, ParticlePairRelation):
            raise TypeError("pairs must be a ParticlePairRelation.")
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        count = particles.capacity
        dimension = particles.ambient_dimension
        if dimension not in (1, 2, 3):
            raise ValueError(
                "ImplicitParticleShiftingPlan supports dimensions 1, 2, and 3."
            )
        pos = precision_.evaluation(position)
        rho = precision_.evaluation(density)
        if pos.shape != (count, dimension) or rho.shape != (count,):
            raise ValueError("position and density shapes must match particle support.")
        dtype = pos.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        h = jnp.asarray(smoothing_length, dtype=dtype)
        active = particles.active_mask
        safe_rho = _validated_active_density(rho, active)
        masses = precision_.evaluation(particles.safe_masses)
        volume = jnp.where(active, masses / safe_rho, zero)

        geometry = particle_pair_geometry(pos, pairs, box=box)
        left = pairs.left_indices
        right = pairs.right_indices
        if physical_pairs is None:
            valid = (
                pairs.valid
                & geometry.valid
                & (geometry.distance < kernel.support_radius(h))
            )
        else:
            valid = (
                pairs.valid
                & geometry.valid
                & jnp.asarray(physical_pairs, dtype=jnp.bool_)
            )
        valid = valid & active[left] & active[right]

        displacement = precision_.evaluation(geometry.displacement)
        distance = precision_.evaluation(geometry.distance)
        grad_w = precision_.evaluation(kernel.gradient(displacement, distance, h))
        hess_w = precision_.evaluation(kernel.hessian(displacement, h))

        # J_i = sum_j V_j grad_i W_ij (antisymmetric gradient -> opposite sign for right).
        j_vec = precision_.evaluation(
            scatter_pair_sum(
                pairs,
                precision_.accumulation(volume[right, None] * grad_w),
                precision_.accumulation(-volume[left, None] * grad_w),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        j_vec = jnp.where(active[:, None], j_vec, zero)

        # H_i = sum_j V_j hessian(W_ij) (even Hessian -> same sign for left & right).
        h_raw = precision_.evaluation(
            scatter_pair_sum(
                pairs,
                precision_.accumulation(volume[right, None, None] * hess_w),
                precision_.accumulation(volume[left, None, None] * hess_w),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        inv_h2 = one / (h * h)
        lambda_base = jnp.asarray(self.regularization, dtype=dtype) * inv_h2
        min_eig = _symmetric_min_eigenvalue(h_raw, dimension)
        sharpness = jnp.asarray(20.0, dtype=dtype) * (h * h)
        spd_pad = jax.nn.softplus(-min_eig * sharpness) / sharpness
        ridge = lambda_base + spd_pad
        eye = jnp.eye(dimension, dtype=dtype)[None, :, :]
        h_reg = jnp.where(
            active[:, None, None],
            h_raw + ridge[:, None, None] * eye,
            eye,
        )

        raw_shift, cond, res_norm, solved_ok = _solve_implicit_shift_ift(
            h_reg,
            j_vec,
            dimension,
            1e-14,
            self.maximum_condition,
        )
        shift = jnp.asarray(self.step_scale, dtype=dtype) * raw_shift
        shift = _apply_free_surface_shift_projection(
            shift,
            self.free_surface_projection,
            free_surface,
            free_surface_normal,
            free_surface_weight,
            free_surface_mask,
        )
        if self.maximum_shift_fraction is not None:
            max_shift = jnp.asarray(self.maximum_shift_fraction, dtype=dtype) * h
            mag_sq = jnp.sum(shift * shift, axis=-1)
            positive = mag_sq > zero
            mag = jnp.where(positive, jnp.sqrt(jnp.where(positive, mag_sq, one)), zero)
            safe_mag = jnp.where(positive, mag, one)
            factor = jnp.where(mag > max_shift, max_shift / safe_mag, one)
            shift = shift * factor[:, None]
        shift = jnp.where(active[:, None], shift, zero)
        shifted_position = pos + shift
        successful = jnp.all(jnp.where(active, solved_ok, True)) & jnp.all(
            jnp.isfinite(shifted_position)
        )
        return ImplicitParticleShiftingResult(
            shifted_position=precision_.output(shifted_position),
            shift=precision_.output(shift),
            concentration_gradient=precision_.output(j_vec),
            hessian=precision_.output(h_reg),
            condition_estimate=cond,
            residual_norm=res_norm,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# 4. Conservative ALE Convective Shifting Fluxes
# ---------------------------------------------------------------------------


@final
class ALEShiftingFluxResult(StrictModule):
    """Conservative ALE density, momentum, and optional scalar shifting fluxes."""

    density_rate: Array
    momentum_force: Array
    momentum_acceleration: Array
    scalar_rate: Array | None
    net_momentum_force: Array
    volume_weighted_mass_flux: Array


@final
class ALEShiftingFluxPlan(StrictModule, NonTrainableState):
    """Conservative ALE convective flux correction for arbitrary particle shifting."""

    plan_id: str = eqx.field(static=True)

    def __init__(self, *, plan_id: str | None = None) -> None:
        generated = canonical_fingerprint({"kind": "ale-shifting-flux-plan"})
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.plan_id = identifier

    @staticmethod
    def shifting_velocity_from_displacement(
        shift: ArrayLike,
        step_size: ArrayLike,
        /,
    ) -> Array:
        """Convert particle shift displacement delta_x into shifting velocity delta_x / dt."""
        dx = jnp.asarray(shift)
        dtype = dx.dtype if jnp.issubdtype(dx.dtype, jnp.inexact) else jnp.float64
        dx = dx.astype(dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        dt = eqx.error_if(
            dt,
            ~jnp.isfinite(dt) | (dt <= jnp.asarray(0.0, dtype=dtype)),
            "step_size must be finite and positive.",
        )
        return dx / dt

    def evaluate(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        velocity: ArrayLike,
        density: ArrayLike,
        shifting_velocity: ArrayLike,
        /,
        *,
        kernel: AbstractSPHSmoothingKernel | None = None,
        smoothing_length: ArrayLike | None = None,
        physical_pairs: ArrayLike | None = None,
        kernel_gradient: ArrayLike | None = None,
        scalar_field: ArrayLike | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> ALEShiftingFluxResult:
        """Evaluate exact pairwise-conservative ALE mass, momentum, and scalar fluxes."""
        if not isinstance(particles, ParticleDiscretization):
            raise TypeError("particles must be a ParticleDiscretization.")
        execution_ = ParticleExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        count = particles.capacity
        dimension = particles.ambient_dimension
        vel = precision_.evaluation(velocity)
        rho = precision_.evaluation(density)
        dv_shift = precision_.evaluation(shifting_velocity)
        if vel.shape != (count, dimension) or dv_shift.shape != (count, dimension):
            raise ValueError(
                "velocity and shifting_velocity must have shape (particles, dimension)."
            )
        if rho.shape != (count,):
            raise ValueError("density must have shape (particles,).")
        dtype = vel.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        active = particles.active_mask
        safe_rho = _validated_active_density(rho, active)
        masses = precision_.evaluation(particles.safe_masses)
        volume = jnp.where(active, masses / safe_rho, zero)
        dv_shift = jnp.where(active[:, None], dv_shift, zero)
        vel = jnp.where(active[:, None], vel, zero)
        grad_w, valid = _resolve_kernel_gradient_and_mask(
            pairs,
            geometry,
            kernel,
            smoothing_length,
            physical_pairs,
            kernel_gradient,
            precision_,
        )
        left = pairs.left_indices
        right = pairs.right_indices
        valid = valid & active[left] & active[right]

        # 1. Conservative mass flux: sum_j V_j (rho_i delta_v_i + rho_j delta_v_j) . grad_i W_ij.
        mass_flux = (
            safe_rho[left, None] * dv_shift[left]
            + safe_rho[right, None] * dv_shift[right]
        )
        pair_mass_dot = jnp.sum(mass_flux * grad_w, axis=-1)
        density_rate = precision_.evaluation(
            scatter_pair_sum(
                pairs,
                precision_.accumulation(volume[right] * pair_mass_dot),
                precision_.accumulation(-volume[left] * pair_mass_dot),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        density_rate = jnp.where(active, density_rate, zero)

        # 2. Conservative momentum flux: sum_j V_i V_j (rho_i v_i otimes dv_i + rho_j v_j otimes dv_j) @ gradW_ij.
        mom_tensor = safe_rho[:, None, None] * contract("ni,nj->nij", vel, dv_shift)
        pair_mom_vec = contract(
            "eab,eb->ea", mom_tensor[left] + mom_tensor[right], grad_w
        )
        pair_force = (volume[left] * volume[right])[:, None] * pair_mom_vec
        momentum_force = precision_.evaluation(
            scatter_pair_exchange(
                pairs,
                precision_.accumulation(pair_force),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
        )
        momentum_force = jnp.where(active[:, None], momentum_force, zero)
        momentum_acc = jnp.where(active[:, None], momentum_force / masses[:, None], zero)

        # 3. Optional conservative scalar transport flux: sum_j V_j (phi_i dv_i + phi_j dv_j) . gradW_ij.
        scalar_rate: Array | None = None
        if scalar_field is not None:
            phi = precision_.evaluation(scalar_field)
            if phi.shape != (count,):
                raise ValueError("scalar_field must have shape (particles,).")
            phi = jnp.where(active, phi, zero)
            scalar_flux = (
                phi[left, None] * dv_shift[left] + phi[right, None] * dv_shift[right]
            )
            pair_scalar_dot = jnp.sum(scalar_flux * grad_w, axis=-1)
            raw_scalar = precision_.evaluation(
                scatter_pair_sum(
                    pairs,
                    precision_.accumulation(volume[right] * pair_scalar_dot),
                    precision_.accumulation(-volume[left] * pair_scalar_dot),
                    size=count,
                    accumulation=execution_.accumulation,
                    valid=valid,
                )
            )
            scalar_rate = precision_.output(jnp.where(active, raw_scalar, zero))

        vol_weighted_mass = compensated_sum(
            precision_.certification(volume) * precision_.certification(density_rate)
        )
        return ALEShiftingFluxResult(
            density_rate=precision_.output(density_rate),
            momentum_force=precision_.output(momentum_force),
            momentum_acceleration=precision_.output(momentum_acc),
            scalar_rate=scalar_rate,
            net_momentum_force=compensated_sum(
                precision_.certification(momentum_force), axis=0
            ),
            volume_weighted_mass_flux=vol_weighted_mass,
        )


__all__ = [
    "ALEShiftingFluxPlan",
    "ALEShiftingFluxResult",
    "EDACEvaluationResult",
    "EDACPressureGradientMode",
    "EDACSPHPlan",
    "EDACStepResult",
    "FreeSurfaceShiftProjection",
    "GTVFResult",
    "GTVFTransportPlan",
    "ImplicitParticleShiftingPlan",
    "ImplicitParticleShiftingResult",
    "compute_average_pressure",
]
