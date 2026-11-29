#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ._core import ParticleDiscretization
from ._free_surface import detect_free_surface, FreeSurfaceDetectionPlan
from ._neighborhood import (
    AbstractPreparedParticleNeighborhood,
    ParticleNeighborhoodState,
)
from ._pairwise import (
    particle_pair_geometry,
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy, ParticlePrecisionPolicy
from ._qualification import (
    particle_constraint_residuals,
    ParticleConstraintResiduals,
    ParticleQualificationProfile,
)
from ._smoothing import AbstractSPHSmoothingKernel
from ._sph_operators import sph_summation_density


# (velocity, multiplier, density_rate)
_ProjectionCarry: TypeAlias = tuple[Array, Array, Array]


@final
class _DFSPHPrecomputedGeometry(StrictModule):
    neighborhood: ParticleNeighborhoodState
    geometry: ParticlePairGeometry
    grad_w: Array
    valid: Array
    density: Array
    wall_grad_sum: Array
    wall_velocity_flux: Array
    factor: DFSPHFactorState


@final
class DFSPHStateLayout(StrictModule, NonTrainableState):
    capacity: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    width: int = eqx.field(static=True)

    def __init__(self, capacity: int, dimension: int, /) -> None:
        self.capacity = int(capacity)
        self.dimension = int(dimension)
        self.width = 2 * self.dimension + 2

    def pack(
        self,
        position: ArrayLike,
        velocity: ArrayLike,
        density_multiplier: ArrayLike,
        divergence_multiplier: ArrayLike,
        /,
    ) -> Array:
        q = jnp.asarray(position)
        v = jnp.asarray(velocity)
        kd = jnp.asarray(density_multiplier)
        kv = jnp.asarray(divergence_multiplier)
        if q.shape != (self.capacity, self.dimension) or v.shape != q.shape:
            raise ValueError("DFSPH position/velocity shape mismatch.")
        if kd.shape != (self.capacity,) or kv.shape != kd.shape:
            raise ValueError("DFSPH multiplier shape mismatch.")
        return jnp.concatenate((q, v, kd[:, None], kv[:, None]), axis=-1)

    def unpack(self, state: ArrayLike, /) -> tuple[Array, Array, Array, Array]:
        value = jnp.asarray(state)
        if value.shape != (self.capacity, self.width):
            raise ValueError("DFSPH state shape mismatch.")
        return (
            value[:, : self.dimension],
            value[:, self.dimension : 2 * self.dimension],
            value[:, -2],
            value[:, -1],
        )


@final
class DFSPHMethodPlan(StrictModule, NonTrainableState):
    reference_density: float = eqx.field(static=True)
    divergence_iterations: int = eqx.field(static=True)
    density_iterations: int = eqx.field(static=True)
    divergence_tolerance: float = eqx.field(static=True)
    density_tolerance: float = eqx.field(static=True)
    relaxation: float = eqx.field(static=True)
    warm_start_factor: float = eqx.field(static=True)
    maximum_multiplier: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    qualification: ParticleQualificationProfile

    def __init__(
        self,
        reference_density: float,
        /,
        *,
        divergence_iterations: int = 20,
        density_iterations: int = 30,
        divergence_tolerance: float = 1e-4,
        density_tolerance: float = 1e-4,
        relaxation: float = 0.5,
        warm_start_factor: float = 0.5,
        maximum_multiplier: float | None = None,
        qualification: ParticleQualificationProfile | None = None,
    ) -> None:
        if (
            reference_density <= 0.0
            or divergence_iterations <= 0
            or density_iterations <= 0
        ):
            raise ValueError("DFSPH method parameters are invalid.")
        if divergence_tolerance <= 0.0 or density_tolerance <= 0.0:
            raise ValueError("DFSPH tolerances must be positive.")
        if not 0.0 < relaxation <= 1.0:
            raise ValueError("DFSPH relaxation must be in (0, 1].")
        if not 0.0 <= warm_start_factor <= 1.0:
            raise ValueError("DFSPH warm_start_factor must be in [0, 1].")
        max_mult: float | None = None
        if maximum_multiplier is not None:
            max_mult = float(maximum_multiplier)
            if not np.isfinite(max_mult) or max_mult <= 0.0:
                raise ValueError("DFSPH maximum_multiplier must be finite and positive.")
        self.reference_density = float(reference_density)
        self.divergence_iterations = int(divergence_iterations)
        self.density_iterations = int(density_iterations)
        self.divergence_tolerance = float(divergence_tolerance)
        self.density_tolerance = float(density_tolerance)
        self.relaxation = float(relaxation)
        self.warm_start_factor = float(warm_start_factor)
        self.maximum_multiplier = max_mult
        self.qualification = (
            ParticleQualificationProfile() if qualification is None else qualification
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "dfsph-method",
                "reference_density": self.reference_density,
                "divergence_iterations": self.divergence_iterations,
                "density_iterations": self.density_iterations,
                "divergence_tolerance": self.divergence_tolerance,
                "density_tolerance": self.density_tolerance,
                "relaxation": self.relaxation,
                "warm_start_factor": self.warm_start_factor,
                "maximum_multiplier": self.maximum_multiplier,
                "qualification": self.qualification.profile_id,
            }
        )


@final
class DFSPHFactorState(StrictModule):
    alpha: Array
    denominator: Array
    deficient: Array


@final
class DFSPHStepResult(StrictModule):
    candidate_state: Array
    accepted_state: Array
    divergence_residual: Array
    density_residual: Array
    divergence_iterations: Array
    density_iterations: Array
    divergence_converged: Array
    density_converged: Array
    successful: Array
    factor: DFSPHFactorState
    free_surface_mask: Array
    constraints: ParticleConstraintResiduals
    numerical_constraints_satisfied: Array
    production_qualified: Array


@final
class PreparedDFSPH(StrictModule, NonTrainableState):
    particles: ParticleDiscretization
    neighborhood: AbstractPreparedParticleNeighborhood
    kernel: AbstractSPHSmoothingKernel
    plan: DFSPHMethodPlan
    free_surface: FreeSurfaceDetectionPlan | None
    execution: ParticleExecutionPolicy
    precision: ParticlePrecisionPolicy
    layout: DFSPHStateLayout
    smoothing_length: float = eqx.field(static=True)
    external_acceleration: Callable[[Array, Array, Array, Any], Array] | None
    prepared_id: str = eqx.field(static=True)

    def __init__(
        self,
        particles: ParticleDiscretization,
        neighborhood: AbstractPreparedParticleNeighborhood,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: float,
        plan: DFSPHMethodPlan,
        /,
        *,
        free_surface: FreeSurfaceDetectionPlan | None = None,
        external_acceleration: Callable[[Array, Array, Array, Any], Array] | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> None:
        self.particles = particles
        self.neighborhood = neighborhood
        self.kernel = kernel
        self.smoothing_length = float(smoothing_length)
        self.plan = plan
        self.free_surface = free_surface
        self.external_acceleration = external_acceleration
        self.execution = (
            ParticleExecutionPolicy(realization=neighborhood.backend)
            if execution is None
            else execution
        )
        self.precision = ParticlePrecisionPolicy() if precision is None else precision
        self.layout = DFSPHStateLayout(particles.capacity, particles.ambient_dimension)
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-dfsph",
                "particles": particles.prepared_id,
                "neighborhood": neighborhood.prepared_id,
                "kernel": kernel.kernel_id,
                "smoothing_length": smoothing_length,
                "plan": plan.plan_id,
            }
        )

    def initialize_state(
        self,
        position: ArrayLike,
        velocity: ArrayLike,
        density_multiplier: ArrayLike | None = None,
        divergence_multiplier: ArrayLike | None = None,
        /,
    ) -> Array:
        pos = jnp.asarray(position)
        zeros = jnp.zeros((self.particles.capacity,), dtype=pos.dtype)
        return self.layout.pack(
            pos,
            velocity,
            zeros if density_multiplier is None else density_multiplier,
            zeros if divergence_multiplier is None else divergence_multiplier,
        )

    def _wall_terms(
        self,
        position: Array,
        wall_positions: ArrayLike | None,
        wall_volumes: ArrayLike | None,
        wall_velocities: ArrayLike | None,
    ) -> tuple[Array, Array, Array]:
        if wall_positions is None and wall_volumes is None:
            return (
                jnp.zeros((self.particles.capacity,), dtype=position.dtype),
                jnp.zeros_like(position),
                jnp.zeros((self.particles.capacity,), dtype=position.dtype),
            )
        if wall_positions is None or wall_volumes is None:
            raise ValueError(
                "Both wall_positions and wall_volumes must be supplied together."
            )
        wall_x = jnp.asarray(wall_positions, dtype=position.dtype)
        wall_v_vol = jnp.asarray(wall_volumes, dtype=position.dtype)
        if wall_x.ndim != 2 or wall_x.shape[1] != self.particles.ambient_dimension:
            raise ValueError("wall_positions shape does not match ambient dimension.")
        if wall_v_vol.shape != (wall_x.shape[0],):
            raise ValueError("wall_volumes must match the wall particle count.")
        wall_vel = (
            jnp.zeros_like(wall_x)
            if wall_velocities is None
            else jnp.asarray(wall_velocities, dtype=position.dtype)
        )
        if wall_vel.shape != wall_x.shape:
            raise ValueError("wall_velocities must match wall_positions shape.")
        displacement = position[:, None, :] - wall_x[None, :, :]
        if self.neighborhood.box is not None:
            displacement = self.neighborhood.box.minimum_image(displacement)
        dist_sq = jnp.sum(displacement * displacement, axis=-1)
        zero = jnp.asarray(0.0, dtype=dist_sq.dtype)
        one = jnp.asarray(1.0, dtype=dist_sq.dtype)
        distance = jnp.where(
            dist_sq > zero,
            jnp.sqrt(jnp.where(dist_sq > zero, dist_sq, one)),
            zero,
        )
        support = self.kernel.support_radius(self.smoothing_length)
        wall_valid = self.particles.active_mask[:, None] & (distance < support)
        wall_psi = (
            jnp.asarray(self.plan.reference_density, dtype=position.dtype) * wall_v_vol
        )
        weights = jnp.where(
            wall_valid, self.kernel.value(distance, self.smoothing_length), 0.0
        )
        grad = jnp.where(
            wall_valid[..., None],
            self.kernel.gradient(displacement, distance, self.smoothing_length),
            0.0,
        )
        wall_density = jnp.sum(wall_psi[None, :] * weights, axis=1)
        wall_grad_sum = jnp.sum(wall_psi[None, :, None] * grad, axis=1)
        wall_vel_flux = jnp.sum(
            wall_psi[None, :] * jnp.sum(wall_vel[None, :, :] * grad, axis=-1),
            axis=1,
        )
        return wall_density, wall_grad_sum, wall_vel_flux

    def _compute_factor(
        self,
        pairs: ParticlePairRelation,
        grad_w: Array,
        valid: Array,
        density: Array,
        wall_grad_sum: Array,
    ) -> DFSPHFactorState:
        # Volume-normalized Bender-Koschier (2017) factor using V_j = m_j / rho_0
        # so denominator (units L^-2) and alpha = (rho_i / rho_0) / denominator (units L^2)
        # are strictly invariant under density rescaling (e.g. rho_0 = 1 vs rho_0 = 1000).
        rho0 = jnp.asarray(self.plan.reference_density, dtype=grad_w.dtype)
        volumes = self.precision.evaluation(self.particles.safe_masses) / rho0
        left = pairs.left_indices
        right = pairs.right_indices
        fluid_sum_grad = scatter_pair_sum(
            pairs,
            volumes[right, None] * grad_w,
            -volumes[left, None] * grad_w,
            size=self.particles.capacity,
            accumulation=self.execution.accumulation,
            valid=valid,
        )
        wall_vol_grad = wall_grad_sum.astype(grad_w.dtype) / rho0
        total_sum_grad = fluid_sum_grad + wall_vol_grad
        grad_sq = jnp.sum(grad_w * grad_w, axis=-1)
        # Exact unequal-mass recoil term V_i * sum_j V_j ||gradW_ij||^2 (equals sum_j ||V_j gradW_ij||^2 for equal masses).
        sum_vol_grad_sq = scatter_pair_sum(
            pairs,
            volumes[right] * grad_sq,
            volumes[left] * grad_sq,
            size=self.particles.capacity,
            accumulation=self.execution.accumulation,
            valid=valid,
        )
        denominator = (
            jnp.sum(total_sum_grad * total_sum_grad, axis=-1) + volumes * sum_vol_grad_sq
        )
        h_scale = jnp.asarray(self.smoothing_length, dtype=denominator.dtype)
        denom_tol = jnp.maximum(
            jnp.asarray(1e-12, dtype=denominator.dtype)
            / jnp.maximum(h_scale**2, jnp.asarray(1e-30, dtype=denominator.dtype)),
            jnp.finfo(denominator.dtype).tiny,
        )
        deficient = self.particles.active_mask & (denominator <= denom_tol)
        relative_density = density.astype(denominator.dtype) / rho0
        safe_denom = jnp.where(self.particles.active_mask & ~deficient, denominator, 1.0)
        alpha = jnp.where(
            self.particles.active_mask & ~deficient,
            relative_density / safe_denom,
            0.0,
        )
        return DFSPHFactorState(alpha, denominator, deficient)

    def _precompute_geometry(
        self,
        position: Array,
        *,
        wall_positions: ArrayLike | None = None,
        wall_volumes: ArrayLike | None = None,
        wall_velocities: ArrayLike | None = None,
    ) -> _DFSPHPrecomputedGeometry:
        neighborhood = self.neighborhood.build(position)
        position_ = neighborhood.require_success(position)
        geometry = particle_pair_geometry(
            position_, neighborhood.pair_relation, box=self.neighborhood.box
        )
        valid = geometry.valid & (
            geometry.distance < self.kernel.support_radius(self.smoothing_length)
        )
        grad_w = self.kernel.gradient(
            geometry.displacement, geometry.distance, self.smoothing_length
        )
        fluid_density = sph_summation_density(
            self.particles.safe_masses,
            self.particles.active_mask,
            neighborhood.pair_relation,
            geometry,
            valid,
            self.kernel,
            self.smoothing_length,
            particle_count=self.particles.capacity,
            execution=self.execution,
            precision=self.precision,
        )
        wall_density, wall_grad_sum, wall_velocity_flux = self._wall_terms(
            position_, wall_positions, wall_volumes, wall_velocities
        )
        density = jnp.where(
            self.particles.active_mask,
            fluid_density + wall_density.astype(fluid_density.dtype),
            0.0,
        )
        factor = self._compute_factor(
            neighborhood.pair_relation, grad_w, valid, density, wall_grad_sum
        )
        return _DFSPHPrecomputedGeometry(
            neighborhood,
            geometry,
            grad_w,
            valid,
            density,
            wall_grad_sum,
            wall_velocity_flux,
            factor,
        )

    def factor(
        self,
        position: Array,
        *,
        wall_positions: ArrayLike | None = None,
        wall_volumes: ArrayLike | None = None,
    ) -> DFSPHFactorState:
        precomputed = self._precompute_geometry(
            jnp.asarray(position),
            wall_positions=wall_positions,
            wall_volumes=wall_volumes,
        )
        return precomputed.factor

    def _density_rate(
        self,
        velocity: Array,
        precomputed: _DFSPHPrecomputedGeometry,
    ) -> Array:
        masses = self.precision.evaluation(self.particles.safe_masses)
        velocity_ = self.precision.evaluation(velocity)
        pairs = precomputed.neighborhood.pair_relation
        left = pairs.left_indices
        right = pairs.right_indices
        pair_rate = jnp.sum(
            (velocity_[left] - velocity_[right]) * precomputed.grad_w, axis=-1
        )
        fluid_rate = self.precision.output(
            scatter_pair_sum(
                pairs,
                masses[right] * pair_rate,
                masses[left] * pair_rate,
                size=self.particles.capacity,
                accumulation=self.execution.accumulation,
                valid=precomputed.valid,
            )
        )
        wall_rate = (
            jnp.sum(velocity_ * precomputed.wall_grad_sum, axis=-1)
            - precomputed.wall_velocity_flux
        ).astype(fluid_rate.dtype)
        return fluid_rate + wall_rate

    def _apply_stiffness_impulse(
        self,
        velocity: Array,
        stiffness: Array,
        step_size: Array,
        precomputed: _DFSPHPrecomputedGeometry,
        *,
        relaxation: float,
    ) -> Array:
        # Stiffness kappa has units [P / rho] = L^2 / T^2; physical pressure p = rho * kappa.
        # Symmetric pressure gradient yields dv_i = -omega * dt * (sum_j m_j (kappa_i/rho_i + kappa_j/rho_j) gradW_ij
        # + sum_k psi_k (kappa_i/rho_i) gradW_ik).
        masses = self.precision.evaluation(self.particles.safe_masses)
        density = self.precision.evaluation(precomputed.density)
        kappa = self.precision.evaluation(stiffness)
        safe_rho = jnp.where(density > 0.0, density, 1.0)
        kappa_over_rho = jnp.where(density > 0.0, kappa / safe_rho, 0.0)
        pairs = precomputed.neighborhood.pair_relation
        left = pairs.left_indices
        right = pairs.right_indices
        coefficient = kappa_over_rho[left] + kappa_over_rho[right]
        pair_gradient = (
            masses[left, None]
            * masses[right, None]
            * coefficient[:, None]
            * precomputed.grad_w
        )
        fluid_gradient = self.precision.output(
            scatter_pair_exchange(
                pairs,
                self.precision.accumulation(pair_gradient),
                size=self.particles.capacity,
                accumulation=self.execution.accumulation,
                valid=precomputed.valid,
            )
        )
        fluid_accel = -fluid_gradient / masses[:, None].astype(fluid_gradient.dtype)
        wall_accel = -(
            kappa_over_rho[:, None] * precomputed.wall_grad_sum.astype(kappa.dtype)
        ).astype(fluid_accel.dtype)
        dt = jnp.asarray(step_size, dtype=velocity.dtype)
        omega = jnp.asarray(relaxation, dtype=velocity.dtype)
        return velocity + omega * dt * (fluid_accel + wall_accel)

    def _bound_warm_start(
        self,
        multiplier: Array,
        factor: DFSPHFactorState,
        step_size: Array,
        solvable: Array,
        *,
        power: int,
        previous_step_size: ArrayLike | None,
    ) -> Array:
        scale = jnp.asarray(self.plan.warm_start_factor, dtype=multiplier.dtype)
        if previous_step_size is not None:
            prev_dt = jnp.asarray(previous_step_size, dtype=multiplier.dtype)
            ratio = prev_dt / jnp.maximum(step_size, jnp.finfo(multiplier.dtype).tiny)
            scale = scale * (ratio**power)
        candidate = jnp.maximum(multiplier * scale, 0.0)
        safe_dt = jnp.maximum(step_size, jnp.finfo(multiplier.dtype).tiny)
        upper_bound = (
            jnp.asarray(0.5, dtype=multiplier.dtype) * factor.alpha / (safe_dt**2)
            if self.plan.maximum_multiplier is None
            else jnp.asarray(self.plan.maximum_multiplier, dtype=multiplier.dtype)
        )
        bounded = jnp.minimum(candidate, upper_bound)
        return jnp.where(solvable, bounded, 0.0)

    def _solve_projected_lcp(
        self,
        velocity: Array,
        warm_multiplier: Array,
        precomputed: _DFSPHPrecomputedGeometry,
        step_size: Array,
        solvable: Array,
        *,
        iterations: int,
        power: int,
    ) -> tuple[Array, Array, Array, Array]:
        dtype = velocity.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        omega = jnp.asarray(self.plan.relaxation, dtype=dtype)
        safe_dt = jnp.maximum(step_size, jnp.finfo(dtype).tiny)
        rho0 = jnp.asarray(self.plan.reference_density, dtype=dtype)
        factor = precomputed.factor
        dt_scale = safe_dt if power == 1 else safe_dt**2

        velocity0 = self._apply_stiffness_impulse(
            velocity, warm_multiplier, step_size, precomputed, relaxation=1.0
        )
        rate0 = self._density_rate(velocity0, precomputed)

        def relative_error(rate: Array) -> Array:
            if power == 1:
                return rate / rho0
            return (precomputed.density + step_size * rate - rho0) / rho0

        def body(_: Array, carry: _ProjectionCarry) -> _ProjectionCarry:
            current_velocity, multiplier, current_rate = carry
            err = relative_error(current_rate)
            delta = jnp.where(solvable, err * factor.alpha / dt_scale, zero)
            candidate_mult = jnp.maximum(multiplier + omega * delta, zero)
            if self.plan.maximum_multiplier is not None:
                candidate_mult = jnp.minimum(
                    candidate_mult,
                    jnp.asarray(self.plan.maximum_multiplier, dtype=candidate_mult.dtype),
                )
            new_mult = jnp.where(solvable, candidate_mult, zero)
            applied = new_mult - multiplier
            corrected = self._apply_stiffness_impulse(
                current_velocity,
                applied,
                step_size,
                precomputed,
                relaxation=1.0,
            )
            updated_rate = self._density_rate(corrected, precomputed)
            return corrected, new_mult, updated_rate

        final_velocity, final_multiplier, final_rate = jax.lax.fori_loop(
            0, iterations, body, (velocity0, warm_multiplier, rate0)
        )
        final_err = relative_error(final_rate)
        lcp_error = jnp.where(
            final_multiplier > zero,
            jnp.abs(final_err),
            jnp.maximum(final_err, zero),
        )
        residual = jnp.max(jnp.where(solvable, lcp_error, zero))
        return final_velocity, final_multiplier, final_rate, residual

    def step_detailed(
        self,
        time: Array,
        state: Array,
        step_size: Array,
        args: Any = None,
        /,
        *,
        previous_step_size: ArrayLike | None = None,
        wall_positions: ArrayLike | None = None,
        wall_volumes: ArrayLike | None = None,
        wall_velocities: ArrayLike | None = None,
    ) -> DFSPHStepResult:
        position, velocity, density_multiplier0, divergence_multiplier0 = (
            self.layout.unpack(state)
        )
        step_size_ = jnp.asarray(step_size, dtype=position.dtype)
        precomputed = self._precompute_geometry(
            position,
            wall_positions=wall_positions,
            wall_volumes=wall_volumes,
            wall_velocities=wall_velocities,
        )
        factor = precomputed.factor
        surface_mask = jnp.zeros((self.particles.capacity,), dtype=jnp.bool_)
        if self.free_surface is not None:
            surface_mask = detect_free_surface(
                self.free_surface,
                self.particles,
                precomputed.density,
                precomputed.neighborhood.pair_relation,
                precomputed.geometry,
                precomputed.valid,
                self.kernel,
                self.smoothing_length,
                self.execution,
            ).hard_mask
        solvable = self.particles.active_mask & ~surface_mask & ~factor.deficient

        # Warm-start divergence solve (scales as dt_prev / dt, bounded non-negative).
        div_warm = self._bound_warm_start(
            divergence_multiplier0,
            factor,
            step_size_,
            solvable,
            power=1,
            previous_step_size=previous_step_size,
        )
        (
            divergence_velocity,
            divergence_multiplier,
            _,
            divergence_residual,
        ) = self._solve_projected_lcp(
            velocity,
            div_warm,
            precomputed,
            step_size_,
            solvable,
            iterations=self.plan.divergence_iterations,
            power=1,
        )
        external = (
            jnp.zeros_like(position)
            if self.external_acceleration is None
            else self.external_acceleration(time, position, divergence_velocity, args)
        )
        predicted_velocity = divergence_velocity + step_size_ * external

        # Warm-start density solve (scales as (dt_prev / dt)^2, bounded non-negative).
        dens_warm = self._bound_warm_start(
            density_multiplier0,
            factor,
            step_size_,
            solvable,
            power=2,
            previous_step_size=previous_step_size,
        )
        (
            corrected_velocity,
            density_multiplier,
            final_density_rate,
            density_residual,
        ) = self._solve_projected_lcp(
            predicted_velocity,
            dens_warm,
            precomputed,
            step_size_,
            solvable,
            iterations=self.plan.density_iterations,
            power=2,
        )
        final_density = precomputed.density + step_size_ * final_density_rate
        candidate = self.layout.pack(
            position + step_size_ * corrected_velocity,
            corrected_velocity,
            density_multiplier,
            divergence_multiplier,
        )
        divergence_converged = divergence_residual <= self.plan.divergence_tolerance
        density_converged = density_residual <= self.plan.density_tolerance
        # Guard deficient splash particles cleanly (alpha == 0) instead of failing the entire step.
        successful = (
            divergence_converged & density_converged & jnp.all(jnp.isfinite(candidate))
        )
        accepted = jnp.where(successful, candidate, state)
        constraints = particle_constraint_residuals(
            final_density,
            self.plan.reference_density,
            self.particles.safe_masses / self.plan.reference_density,
            density_rate=final_density_rate,
            step_size=step_size_,
            active_mask=self.particles.active_mask,
        )
        constraints_satisfied = self.plan.qualification.constraints_satisfied(constraints)
        production_qualified = successful & constraints_satisfied
        return DFSPHStepResult(
            candidate,
            accepted,
            divergence_residual,
            density_residual,
            jnp.asarray(self.plan.divergence_iterations, jnp.int32),
            jnp.asarray(self.plan.density_iterations, jnp.int32),
            divergence_converged,
            density_converged,
            successful,
            factor,
            surface_mask,
            constraints,
            constraints_satisfied,
            production_qualified,
        )


__all__ = [
    "DFSPHFactorState",
    "DFSPHMethodPlan",
    "DFSPHStateLayout",
    "DFSPHStepResult",
    "PreparedDFSPH",
]
