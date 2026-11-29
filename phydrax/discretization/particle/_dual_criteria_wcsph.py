#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Dual-criteria frozen-neighbor acoustic substepping WCSPH (Zhang et al. 2020)."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...rheology import MuIParameters
from ._core import ParticleDiscretization
from ._neighborhood import AbstractPreparedParticleNeighborhood
from ._pairwise import (
    particle_pair_geometry,
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy, ParticlePrecisionPolicy
from ._smoothing import AbstractSPHSmoothingKernel
from ._sph_viscosity import AbstractSPHViscosityPlan, ImplicitWeilerViscosityPlan
from ._stabilization import (
    AbstractSPHDensityDiffusionPlan,
    AntuonoDeltaSPHDiffusionPlan,
    MolteniColagrossiDensityDiffusionPlan,
    MonaghanArtificialViscosityPlan,
    sph_density_diffusion_rate,
)
from ._wcsph import (
    _evaluate_physical_viscosity,
    _material_reference_density,
    _requires_mu_i_parameters,
    _viscous_step_limit,
    BarotropicMaterialProtocol,
    ExternalParticleAcceleration,
    fourtakas_hydrostatic_density_diffusion,
    FourtakasDensityDiffusionPlan,
    pade11_density_step,
)


@final
class DualCriteriaStepResult(StrictModule):
    """State, step sizing, and complete conservation/energy ledger for one outer step."""

    position: Array
    velocity: Array
    density: Array
    pressure: Array
    time: Array
    advection_step_size: Array
    acoustic_step_size: Array
    acoustic_substeps: Array
    neighborhood_rebuilds: Array
    total_mass: Array
    initial_linear_momentum: Array
    final_linear_momentum: Array
    momentum_drift: Array
    initial_kinetic_energy: Array
    final_kinetic_energy: Array
    initial_internal_energy: Array
    final_internal_energy: Array
    initial_total_energy: Array
    final_total_energy: Array
    energy_drift: Array
    viscous_dissipation_rate: Array
    neighborhood_successful: Array
    admissible: Array
    successful: Array


def _frozen_continuity_density_rate(
    masses: Array,
    velocity: Array,
    pairs: ParticlePairRelation,
    grad_w: Array,
    valid: Array,
    *,
    particle_count: int,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
) -> Array:
    left = pairs.left_indices
    right = pairs.right_indices
    dv = velocity[left] - velocity[right]
    pair_rate = jnp.sum(dv * grad_w, axis=-1)
    return precision.evaluation(
        scatter_pair_sum(
            pairs,
            precision.accumulation(masses[right] * pair_rate),
            precision.accumulation(masses[left] * pair_rate),
            size=particle_count,
            accumulation=execution.accumulation,
            valid=valid,
        )
    )


def _frozen_pressure_force(
    masses: Array,
    density: Array,
    pressure: Array,
    pairs: ParticlePairRelation,
    grad_w: Array,
    valid: Array,
    *,
    particle_count: int,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
) -> Array:
    left = pairs.left_indices
    right = pairs.right_indices
    coeff = pressure[left] / (density[left] ** 2) + pressure[right] / (
        density[right] ** 2
    )
    pair_force = -masses[left, None] * masses[right, None] * coeff[:, None] * grad_w
    return precision.evaluation(
        scatter_pair_exchange(
            pairs,
            precision.accumulation(pair_force),
            size=particle_count,
            accumulation=execution.accumulation,
            valid=valid,
        )
    )


def _frozen_artificial_viscosity_force(
    plan: MonaghanArtificialViscosityPlan | None,
    masses: Array,
    density: Array,
    sound_speed: Array,
    velocity: Array,
    pairs: ParticlePairRelation,
    displacement: Array,
    distance: Array,
    grad_w: Array,
    valid: Array,
    smoothing_length: Array,
    *,
    particle_count: int,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
) -> Array:
    if plan is None:
        return jnp.zeros_like(velocity)
    dtype = velocity.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    dv = velocity[left] - velocity[right]
    radial_vel = jnp.sum(dv * displacement, axis=-1)
    mu = (
        smoothing_length
        * radial_vel
        / (
            distance * distance
            + jnp.asarray(plan.regularization, dtype=dtype) * smoothing_length**2
        )
    )
    alpha = jnp.asarray(plan.alpha, dtype=dtype)
    beta = jnp.asarray(plan.beta, dtype=dtype)
    pi = (
        -alpha * half * (sound_speed[left] + sound_speed[right]) * mu + beta * mu * mu
    ) / (half * (density[left] + density[right]))
    match plan.activation:
        case "approaching-only":
            weight = (radial_vel < zero).astype(dtype)
        case "always":
            weight = jnp.ones_like(pi)
        case "smooth-approach":
            weight = jax.nn.sigmoid(
                -jnp.asarray(plan.smooth_sharpness, dtype=dtype) * radial_vel
            )
        case _:
            assert_never(plan.activation)
    pair_force = -(masses[left] * masses[right] * pi * weight)[:, None] * grad_w
    pair_force = jnp.where(valid[:, None], pair_force, zero)
    return precision.evaluation(
        scatter_pair_exchange(
            pairs,
            precision.accumulation(pair_force),
            size=particle_count,
            accumulation=execution.accumulation,
            valid=valid,
        )
    )


def _frozen_density_diffusion_rate(
    plan: AbstractSPHDensityDiffusionPlan | None,
    particles: ParticleDiscretization,
    density: Array,
    sound_speed: Array,
    material: BarotropicMaterialProtocol,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    grad_w: Array,
    valid: Array,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
    /,
) -> Array:
    if plan is None:
        return jnp.zeros_like(density)
    if isinstance(plan, FourtakasDensityDiffusionPlan):
        return fourtakas_hydrostatic_density_diffusion(
            particles,
            density,
            material,
            plan.gravity,
            pairs,
            geometry,
            valid,
            kernel,
            smoothing_length,
            execution,
            delta=plan.delta,
            regularization=plan.regularization,
            kernel_gradient=grad_w,
            precision=precision,
        ).rate
    if isinstance(plan, MolteniColagrossiDensityDiffusionPlan):
        dtype = density.dtype
        half = jnp.asarray(0.5, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        h = jnp.asarray(smoothing_length, dtype=dtype)
        masses = precision.evaluation(particles.safe_masses)
        volume = jnp.where(
            particles.active_mask, masses / density, jnp.asarray(0.0, dtype=dtype)
        )
        left = pairs.left_indices
        right = pairs.right_indices
        displacement = precision.evaluation(geometry.displacement)
        distance = precision.evaluation(geometry.distance)
        denom = (
            distance * distance + jnp.asarray(plan.regularization, dtype=dtype) * h * h
        )
        psi = (
            two
            * (density[right] - density[left])[:, None]
            * (-displacement)
            / denom[:, None]
        )
        pair_diff = jnp.sum(psi * grad_w, axis=-1)
        scale = (
            jnp.asarray(plan.delta, dtype=dtype)
            * half
            * (sound_speed[left] + sound_speed[right])
            * h
        )
        return precision.evaluation(
            scatter_pair_sum(
                pairs,
                precision.accumulation(scale * volume[right] * pair_diff),
                precision.accumulation(-scale * volume[left] * pair_diff),
                size=particles.capacity,
                accumulation=execution.accumulation,
                valid=valid,
            )
        )
    if isinstance(plan, AntuonoDeltaSPHDiffusionPlan):
        return precision.evaluation(
            sph_density_diffusion_rate(
                plan,
                particles,
                density,
                sound_speed,
                pairs,
                geometry,
                valid,
                kernel,
                smoothing_length,
                execution,
            ).rate
        )
    raise TypeError(f"Unsupported density diffusion plan: {type(plan).__name__}.")


def _energy_and_momentum(
    particles: ParticleDiscretization,
    velocity: Array,
    density: Array,
    material: BarotropicMaterialProtocol,
    precision: ParticlePrecisionPolicy,
    /,
) -> tuple[Array, Array, Array, Array]:
    active = particles.active_mask
    masses = precision.certification(particles.safe_masses)
    vel = precision.certification(velocity)
    rho = precision.certification(density)
    zero = jnp.asarray(0.0, dtype=vel.dtype)
    half = jnp.asarray(0.5, dtype=vel.dtype)
    momentum = compensated_sum(
        jnp.where(active[:, None], masses[:, None] * vel, zero), axis=0
    )
    kinetic = compensated_sum(
        jnp.where(active, half * masses * jnp.sum(vel * vel, axis=-1), zero)
    )
    internal = compensated_sum(
        jnp.where(active, masses * material.specific_internal_energy(rho), zero)
    )
    return momentum, kinetic, internal, kinetic + internal


def _resolve_external_acceleration(
    particles: ParticleDiscretization,
    time: Array,
    position: Array,
    velocity: Array,
    density: Array,
    external_acceleration: ExternalParticleAcceleration | None,
    gravity: ArrayLike | None,
    args: object,
    precision: ParticlePrecisionPolicy,
    /,
) -> Array:
    if external_acceleration is not None and gravity is not None:
        raise ValueError("Supply either external_acceleration or gravity, not both.")
    dtype = position.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    active = particles.active_mask[:, None]
    if gravity is not None:
        g = jnp.asarray(gravity, dtype=dtype)
        if g.shape != (particles.ambient_dimension,):
            raise ValueError("gravity must match particle ambient dimension.")
        return jnp.where(active, jnp.broadcast_to(g[None, :], position.shape), zero)
    if external_acceleration is None:
        return jnp.zeros_like(position)
    if not callable(external_acceleration):
        raise TypeError("external_acceleration must be callable or None.")
    acc = precision.evaluation(
        external_acceleration(time, position, velocity, density, args)
    )
    if acc.shape != position.shape:
        raise ValueError("external_acceleration must match particle position shape.")
    acc = eqx.error_if(
        acc,
        jnp.any(jnp.where(active, ~jnp.isfinite(acc), False)),
        "Active external particle accelerations must be finite.",
    )
    return jnp.where(active, acc, zero)


@final
class DualCriteriaWCSPHPlan(StrictModule, NonTrainableState):
    """Dual-criteria frozen-neighbor acoustic substepping WCSPH plan."""

    kernel: AbstractSPHSmoothingKernel
    physical_viscosity: AbstractSPHViscosityPlan | None
    artificial_viscosity: MonaghanArtificialViscosityPlan | None
    density_diffusion: AbstractSPHDensityDiffusionPlan | None
    smoothing_length: float = eqx.field(static=True)
    advection_cfl: float = eqx.field(static=True)
    acoustic_cfl: float = eqx.field(static=True)
    viscous_cfl: float = eqx.field(static=True)
    acoustic_substeps: int | None = eqx.field(static=True)
    maximum_acoustic_substeps: int = eqx.field(static=True)
    use_pade11_density: bool = eqx.field(static=True)
    velocity_floor: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    mu_i_parameters: MuIParameters | None

    def __init__(
        self,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: float,
        /,
        *,
        physical_viscosity: AbstractSPHViscosityPlan | None = None,
        artificial_viscosity: MonaghanArtificialViscosityPlan | None = None,
        density_diffusion: AbstractSPHDensityDiffusionPlan | None = None,
        mu_i_parameters: MuIParameters | None = None,
        advection_cfl: float = 0.25,
        acoustic_cfl: float = 0.6,
        viscous_cfl: float = 0.125,
        acoustic_substeps: int | None = None,
        maximum_acoustic_substeps: int = 32,
        use_pade11_density: bool = True,
        velocity_floor: float = 1e-6,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        if physical_viscosity is not None and not isinstance(
            physical_viscosity, AbstractSPHViscosityPlan
        ):
            raise TypeError(
                "physical_viscosity must be an AbstractSPHViscosityPlan or None."
            )
        if artificial_viscosity is not None and not isinstance(
            artificial_viscosity, MonaghanArtificialViscosityPlan
        ):
            raise TypeError(
                "artificial_viscosity must be a MonaghanArtificialViscosityPlan or None."
            )
        if density_diffusion is not None and not isinstance(
            density_diffusion, AbstractSPHDensityDiffusionPlan
        ):
            raise TypeError(
                "density_diffusion must be an AbstractSPHDensityDiffusionPlan or None."
            )
        if mu_i_parameters is not None and not isinstance(mu_i_parameters, MuIParameters):
            raise TypeError("mu_i_parameters must be a MuIParameters or None.")
        if _requires_mu_i_parameters(physical_viscosity) and mu_i_parameters is None:
            raise ValueError(
                "DualCriteriaWCSPHPlan with MuILaw physical_viscosity requires mu_i_parameters."
            )
        h = float(smoothing_length)
        adv_cfl = float(advection_cfl)
        ac_cfl = float(acoustic_cfl)
        visc_cfl = float(viscous_cfl)
        v_floor = float(velocity_floor)
        if any(
            not isfinite(val) or val <= 0.0
            for val in (h, adv_cfl, ac_cfl, visc_cfl, v_floor)
        ):
            raise ValueError(
                "Smoothing length, CFL numbers, and velocity_floor must be finite and positive."
            )
        if (
            isinstance(maximum_acoustic_substeps, bool)
            or not isinstance(maximum_acoustic_substeps, int)
            or maximum_acoustic_substeps < 1
        ):
            raise ValueError("maximum_acoustic_substeps must be a positive integer.")
        if acoustic_substeps is not None and (
            isinstance(acoustic_substeps, bool)
            or not isinstance(acoustic_substeps, int)
            or acoustic_substeps < 1
        ):
            raise ValueError("acoustic_substeps must be a positive integer or None.")
        payload: dict[str, object] = {
            "kind": "dual-criteria-wcsph-plan",
            "kernel": kernel.kernel_id,
            "smoothing_length": h,
            "physical_viscosity": None
            if physical_viscosity is None
            else physical_viscosity.plan_id,
            "artificial_viscosity": None
            if artificial_viscosity is None
            else artificial_viscosity.plan_id,
            "density_diffusion": None
            if density_diffusion is None
            else density_diffusion.plan_id,
            "advection_cfl": adv_cfl,
            "acoustic_cfl": ac_cfl,
            "viscous_cfl": visc_cfl,
            "acoustic_substeps": acoustic_substeps,
            "maximum_acoustic_substeps": maximum_acoustic_substeps,
            "use_pade11_density": bool(use_pade11_density),
            "velocity_floor": v_floor,
        }
        if mu_i_parameters is not None:
            payload["has_mu_i_parameters"] = True
        generated = canonical_fingerprint(payload)
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.kernel = kernel
        self.physical_viscosity = physical_viscosity
        self.artificial_viscosity = artificial_viscosity
        self.density_diffusion = density_diffusion
        self.smoothing_length = h
        self.advection_cfl = adv_cfl
        self.acoustic_cfl = ac_cfl
        self.viscous_cfl = visc_cfl
        self.acoustic_substeps = acoustic_substeps
        self.maximum_acoustic_substeps = maximum_acoustic_substeps
        self.use_pade11_density = bool(use_pade11_density)
        self.velocity_floor = v_floor
        self.plan_id = identifier
        self.mu_i_parameters = mu_i_parameters

    def advection_step_limit(
        self,
        velocity: ArrayLike,
        active_mask: ArrayLike,
        /,
        *,
        minimum_density: ArrayLike | None = None,
        maximum_step_size: ArrayLike | None = None,
    ) -> Array:
        """Compute outer advection timestep dt_adv = cfl_a * h / max(v_max, eps)."""
        vel = jnp.asarray(velocity)
        dtype = vel.dtype if jnp.issubdtype(vel.dtype, jnp.inexact) else jnp.float64
        vel = vel.astype(dtype)
        active = jnp.asarray(active_mask, dtype=jnp.bool_)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        speed_sq = jnp.sum(vel * vel, axis=-1)
        speeds = jnp.where(
            speed_sq > zero,
            jnp.sqrt(jnp.where(speed_sq > zero, speed_sq, one)),
            zero,
        )
        v_max = jnp.max(jnp.where(active, speeds, zero))
        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        dt_adv = (
            jnp.asarray(self.advection_cfl, dtype=dtype)
            * h
            / jnp.maximum(v_max, jnp.asarray(self.velocity_floor, dtype=dtype))
        )
        if minimum_density is not None and self.physical_viscosity is not None:
            dt_visc = _viscous_step_limit(
                self.physical_viscosity,
                self.smoothing_length,
                self.viscous_cfl,
                jnp.asarray(minimum_density, dtype=dtype),
                dtype,
                implicit_viscosity_split=True,
            )
            dt_adv = jnp.minimum(dt_adv, dt_visc)
        if maximum_step_size is not None:
            dt_cap = jnp.asarray(maximum_step_size, dtype=dtype)
            dt_adv = jnp.minimum(dt_adv, dt_cap)
        return dt_adv

    def acoustic_step_limit(
        self,
        sound_speed: ArrayLike,
        velocity: ArrayLike,
        active_mask: ArrayLike,
        /,
    ) -> Array:
        """Compute inner acoustic timestep dt_ac = cfl_ac * h / max(c_max + v_max, eps)."""
        sound = jnp.asarray(sound_speed)
        dtype = sound.dtype if jnp.issubdtype(sound.dtype, jnp.inexact) else jnp.float64
        sound = sound.astype(dtype)
        vel = jnp.asarray(velocity, dtype=dtype)
        active = jnp.asarray(active_mask, dtype=jnp.bool_)
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        c_max = jnp.max(jnp.where(active, sound, zero))
        speed_sq = jnp.sum(vel * vel, axis=-1)
        speeds = jnp.where(
            speed_sq > zero,
            jnp.sqrt(jnp.where(speed_sq > zero, speed_sq, one)),
            zero,
        )
        v_max = jnp.max(jnp.where(active, speeds, zero))
        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
        return (
            jnp.asarray(self.acoustic_cfl, dtype=dtype)
            * h
            / jnp.maximum(c_max + v_max, tiny)
        )

    def _resolve_step_schedule(
        self,
        velocity: Array,
        safe_density: Array,
        sound_speed: Array,
        active: Array,
        advection_step_size: ArrayLike | None,
        maximum_advection_step: ArrayLike | None,
        /,
    ) -> tuple[Array, Array, Array]:
        dtype = velocity.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        min_rho = jnp.min(
            jnp.where(active, safe_density, jnp.asarray(jnp.inf, dtype=dtype))
        )
        if advection_step_size is None:
            dt_adv = self.advection_step_limit(
                velocity,
                active,
                minimum_density=min_rho,
                maximum_step_size=maximum_advection_step,
            )
        else:
            dt_adv = jnp.asarray(advection_step_size, dtype=dtype)
            dt_adv = eqx.error_if(
                dt_adv,
                ~jnp.isfinite(dt_adv) | (dt_adv <= zero),
                "advection_step_size must be finite and positive.",
            )
        dt_ac = self.acoustic_step_limit(sound_speed, velocity, active)
        max_sub = (
            self.acoustic_substeps
            if self.acoustic_substeps is not None
            else self.maximum_acoustic_substeps
        )
        max_sub_f = jnp.asarray(max_sub, dtype=dtype)
        if advection_step_size is None:
            dt_adv = jnp.minimum(dt_adv, max_sub_f * dt_ac)
        if self.acoustic_substeps is not None:
            substeps = jnp.asarray(self.acoustic_substeps, dtype=jnp.int32)
        else:
            ratio_ceil = jnp.clip(
                jnp.ceil(dt_adv / dt_ac),
                jnp.asarray(1.0, dtype=dtype),
                max_sub_f,
            )
            substeps = ratio_ceil.astype(jnp.int32)
        dt_sub = dt_adv / substeps.astype(dtype)
        return dt_adv, dt_sub, substeps

    def _validate_step_inputs(
        self,
        particles: ParticleDiscretization,
        neighborhood: AbstractPreparedParticleNeighborhood,
        /,
    ) -> None:
        if not isinstance(particles, ParticleDiscretization):
            raise TypeError("particles must be a ParticleDiscretization.")
        if not isinstance(neighborhood, AbstractPreparedParticleNeighborhood):
            raise TypeError(
                "neighborhood must be an AbstractPreparedParticleNeighborhood."
            )
        if neighborhood.particle_discretization_id != particles.prepared_id:
            raise ValueError(
                "Particle neighborhood was prepared for a different support."
            )
        if self.kernel.dimension != particles.ambient_dimension:
            raise ValueError("SPH kernel dimension does not match particle support.")

    def _integrate_acoustic_substeps(
        self,
        particles: ParticleDiscretization,
        material: BarotropicMaterialProtocol,
        pos0: Array,
        vel0: Array,
        safe_rho0: Array,
        rho_ref: Array,
        masses: Array,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        physical_pairs: Array,
        frozen_displacement: Array,
        frozen_distance: Array,
        frozen_grad_w: Array,
        non_acoustic_acc: Array,
        dt_sub: Array,
        substeps: Array,
        execution: ParticleExecutionPolicy,
        precision: ParticlePrecisionPolicy,
        /,
    ) -> tuple[Array, Array, Array]:
        dtype = pos0.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        active = particles.active_mask

        def density_step(rho_cur: Array, rate_cur: Array, dt_step: Array) -> Array:
            if self.use_pade11_density:
                updated = pade11_density_step(rho_cur, rate_cur, dt_step)
            else:
                updated = rho_cur + dt_step * rate_cur
            return jnp.where(active, updated, rho_ref)

        def total_density_rate(vel_cur: Array, rho_cur: Array) -> Array:
            cont = _frozen_continuity_density_rate(
                masses,
                vel_cur,
                pairs,
                frozen_grad_w,
                physical_pairs,
                particle_count=particles.capacity,
                execution=execution,
                precision=precision,
            )
            if self.density_diffusion is None:
                return jnp.where(active, cont, zero)
            sound_cur = precision.evaluation(material.sound_speed(rho_cur))
            diff = _frozen_density_diffusion_rate(
                self.density_diffusion,
                particles,
                rho_cur,
                sound_cur,
                material,
                pairs,
                geometry,
                frozen_grad_w,
                physical_pairs,
                self.kernel,
                self.smoothing_length,
                execution,
                precision,
            )
            return jnp.where(active, cont + diff, zero)

        def acoustic_substep(
            _: Array, carry: tuple[Array, Array, Array]
        ) -> tuple[Array, Array, Array]:
            pos_c, vel_c, rho_c = carry
            half_dt = half * dt_sub
            drho_0 = total_density_rate(vel_c, rho_c)
            rho_half = density_step(rho_c, drho_0, half_dt)
            pos_half = jnp.where(active[:, None], pos_c + half_dt * vel_c, pos_c)
            p_half = jnp.where(
                active, precision.evaluation(material.pressure(rho_half)), zero
            )
            f_pressure = _frozen_pressure_force(
                masses,
                rho_half,
                p_half,
                pairs,
                frozen_grad_w,
                physical_pairs,
                particle_count=particles.capacity,
                execution=execution,
                precision=precision,
            )
            sound_half = precision.evaluation(material.sound_speed(rho_half))
            f_art = _frozen_artificial_viscosity_force(
                self.artificial_viscosity,
                masses,
                rho_half,
                sound_half,
                vel_c,
                pairs,
                frozen_displacement,
                frozen_distance,
                frozen_grad_w,
                physical_pairs,
                h,
                particle_count=particles.capacity,
                execution=execution,
                precision=precision,
            )
            acc = (f_pressure + f_art) / masses[:, None] + non_acoustic_acc
            vel_next = jnp.where(active[:, None], vel_c + dt_sub * acc, zero)
            pos_next = jnp.where(active[:, None], pos_half + half_dt * vel_next, pos_c)
            drho_1 = total_density_rate(vel_next, rho_half)
            rho_next = density_step(rho_half, drho_1, half_dt)
            return pos_next, vel_next, rho_next

        return jax.lax.fori_loop(0, substeps, acoustic_substep, (pos0, vel0, safe_rho0))

    def _evaluate_outer_non_acoustic(
        self,
        particles: ParticleDiscretization,
        material: BarotropicMaterialProtocol,
        time0: Array,
        pos0: Array,
        vel0: Array,
        safe_rho0: Array,
        masses: Array,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        physical_pairs: Array,
        external_acceleration: ExternalParticleAcceleration | None,
        gravity: ArrayLike | None,
        args: object,
        execution: ParticleExecutionPolicy,
        precision: ParticlePrecisionPolicy,
        /,
    ) -> tuple[Array, Array]:
        dtype = pos0.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        active = particles.active_mask
        p0 = jnp.where(active, precision.evaluation(material.pressure(safe_rho0)), zero)
        ext_acc = _resolve_external_acceleration(
            particles,
            time0,
            pos0,
            vel0,
            safe_rho0,
            external_acceleration,
            gravity,
            args,
            precision,
        )
        if isinstance(self.physical_viscosity, ImplicitWeilerViscosityPlan):
            return ext_acc, jnp.asarray(
                0.0, dtype=precision.certification(safe_rho0).dtype
            )
        viscous = _evaluate_physical_viscosity(
            self.physical_viscosity,
            particles,
            pairs,
            geometry,
            pos0,
            vel0,
            safe_rho0,
            p0,
            physical_pairs,
            self.kernel,
            self.smoothing_length,
            execution,
            precision,
            mu_i_parameters=self.mu_i_parameters,
        )
        non_acoustic_acc = jnp.where(
            active[:, None],
            precision.evaluation(viscous.force) / masses[:, None] + ext_acc,
            zero,
        )
        return non_acoustic_acc, viscous.dissipation_rate

    def _apply_split_implicit_viscosity(
        self,
        particles: ParticleDiscretization,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        vel_ac: Array,
        rho_final: Array,
        p_final: Array,
        dt_adv: Array,
        physical_pairs: Array,
        explicit_dissipation: Array,
        execution: ParticleExecutionPolicy,
        precision: ParticlePrecisionPolicy,
        /,
    ) -> tuple[Array, Array, Array]:
        if not isinstance(self.physical_viscosity, ImplicitWeilerViscosityPlan):
            return vel_ac, explicit_dissipation, jnp.asarray(True, dtype=jnp.bool_)
        weiler_res = self.physical_viscosity.solve(
            particles,
            pairs,
            geometry,
            vel_ac,
            rho_final,
            dt_adv,
            kernel=self.kernel,
            smoothing_length=self.smoothing_length,
            physical_pairs=physical_pairs,
            pressure=p_final,
            mu_i_parameters=self.mu_i_parameters,
            execution=execution,
            precision=precision,
        )
        zero = jnp.asarray(0.0, dtype=vel_ac.dtype)
        vel_final = jnp.where(
            particles.active_mask[:, None],
            precision.evaluation(weiler_res.velocity),
            zero,
        )
        return vel_final, weiler_res.dissipation_rate, weiler_res.successful

    def step(
        self,
        particles: ParticleDiscretization,
        neighborhood: AbstractPreparedParticleNeighborhood,
        material: BarotropicMaterialProtocol,
        position: ArrayLike,
        velocity: ArrayLike,
        density: ArrayLike,
        /,
        *,
        time: ArrayLike = 0.0,
        advection_step_size: ArrayLike | None = None,
        maximum_advection_step: ArrayLike | None = None,
        external_acceleration: ExternalParticleAcceleration | None = None,
        gravity: ArrayLike | None = None,
        args: object = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> DualCriteriaStepResult:
        """Advance one outer advection step with frozen-neighbor acoustic substepping."""
        self._validate_step_inputs(particles, neighborhood)
        execution_ = (
            ParticleExecutionPolicy(realization=neighborhood.backend)
            if execution is None
            else execution
        )
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        pos0 = precision_.evaluation(position)
        vel0 = precision_.evaluation(velocity)
        rho0 = precision_.evaluation(density)
        dtype = pos0.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        time0 = jnp.asarray(time, dtype=dtype)
        active = particles.active_mask
        masses = precision_.evaluation(particles.safe_masses)
        rho_ref = _material_reference_density(material, dtype)
        safe_rho0 = jnp.where(active, rho0, rho_ref)
        vel0 = jnp.where(active[:, None], vel0, zero)

        # Single outer neighborhood rebuild + frozen pair geometry and kernel gradients.
        nb_state = neighborhood.build(pos0)
        pos0 = nb_state.require_success(pos0)
        pairs = nb_state.pair_relation
        geometry = particle_pair_geometry(pos0, pairs, box=neighborhood.box)
        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        physical_pairs = (
            pairs.valid
            & geometry.valid
            & (geometry.distance < self.kernel.support_radius(h))
            & active[pairs.left_indices]
            & active[pairs.right_indices]
        )
        frozen_displacement = precision_.evaluation(geometry.displacement)
        frozen_distance = precision_.evaluation(geometry.distance)
        frozen_grad_w = precision_.evaluation(
            self.kernel.gradient(frozen_displacement, frozen_distance, h)
        )

        non_acoustic_acc, explicit_dissipation = self._evaluate_outer_non_acoustic(
            particles,
            material,
            time0,
            pos0,
            vel0,
            safe_rho0,
            masses,
            pairs,
            geometry,
            physical_pairs,
            external_acceleration,
            gravity,
            args,
            execution_,
            precision_,
        )
        sound0 = precision_.evaluation(material.sound_speed(safe_rho0))
        dt_adv, dt_sub, substeps = self._resolve_step_schedule(
            vel0,
            safe_rho0,
            sound0,
            active,
            advection_step_size,
            maximum_advection_step,
        )
        p_init, ke_init, ie_init, te_init = _energy_and_momentum(
            particles, vel0, safe_rho0, material, precision_
        )
        pos_final, vel_ac, rho_final = self._integrate_acoustic_substeps(
            particles,
            material,
            pos0,
            vel0,
            safe_rho0,
            rho_ref,
            masses,
            pairs,
            geometry,
            physical_pairs,
            frozen_displacement,
            frozen_distance,
            frozen_grad_w,
            non_acoustic_acc,
            dt_sub,
            substeps,
            execution_,
            precision_,
        )
        p_final = jnp.where(
            active, precision_.evaluation(material.pressure(rho_final)), zero
        )
        vel_final, viscous_dissipation, viscous_ok = self._apply_split_implicit_viscosity(
            particles,
            pairs,
            geometry,
            vel_ac,
            rho_final,
            p_final,
            dt_adv,
            physical_pairs,
            explicit_dissipation,
            execution_,
            precision_,
        )
        p_fin_mom, ke_fin, ie_fin, te_fin = _energy_and_momentum(
            particles, vel_final, rho_final, material, precision_
        )
        total_mass = compensated_sum(
            jnp.where(
                active,
                precision_.certification(masses),
                jnp.asarray(0.0, dtype=ke_fin.dtype),
            )
        )
        admissible = jnp.all(jnp.where(active, material.admissible(rho_final), True))
        finite_state = (
            jnp.all(jnp.isfinite(pos_final))
            & jnp.all(jnp.isfinite(vel_final))
            & jnp.all(jnp.isfinite(rho_final))
        )
        successful = nb_state.successful & viscous_ok & admissible & finite_state
        return DualCriteriaStepResult(
            position=precision_.output(pos_final),
            velocity=precision_.output(vel_final),
            density=precision_.output(rho_final),
            pressure=precision_.output(p_final),
            time=time0 + dt_adv,
            advection_step_size=dt_adv,
            acoustic_step_size=dt_sub,
            acoustic_substeps=substeps,
            neighborhood_rebuilds=jnp.asarray(1, dtype=jnp.int32),
            total_mass=total_mass,
            initial_linear_momentum=p_init,
            final_linear_momentum=p_fin_mom,
            momentum_drift=p_fin_mom - p_init,
            initial_kinetic_energy=ke_init,
            final_kinetic_energy=ke_fin,
            initial_internal_energy=ie_init,
            final_internal_energy=ie_fin,
            initial_total_energy=te_init,
            final_total_energy=te_fin,
            energy_drift=te_fin - te_init,
            viscous_dissipation_rate=viscous_dissipation,
            neighborhood_successful=nb_state.successful,
            admissible=admissible,
            successful=successful,
        )


__all__ = [
    "DualCriteriaStepResult",
    "DualCriteriaWCSPHPlan",
]
