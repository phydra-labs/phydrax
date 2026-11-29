#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._interpolation import gather_patches, GatherStencil
from ..._numerics._compensated import compensated_sum
from ..._sharp_measures import QualifiedSharpGeometry
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked, parse
from .._tensor_entities import TensorEntityLayout
from ..finite_volume import FaceVelocity, PreparedMACOperators
from ..particle import ParticleDiscretization, ParticlePrecisionPolicy
from ..splatting import (
    AbstractStructuredSplatAssignment,
    MultilinearSplatAssignment,
    ParticleGridSplatBudget,
    ParticleGridSplatPlan,
    ParticleGridSplatState,
    PreparedParticleGridSplat,
    SplatExecutionPolicy,
    TensorBSplineSplatAssignment,
)
from ._types import (
    FLIPGridToParticleResult,
    FLIPParticleToGridResult,
    FLIPTransferState,
)


MACTransferMode: TypeAlias = Literal["pic-flip", "apic", "asflip"]


@final
class MACAffineGridToParticleResult(StrictModule):
    """MAC-face G2P transfer result carrying affine gradients and stencil bounds."""

    pic_velocity: Array
    flip_increment: Array
    updated_velocity: Array
    advection_velocity: Array
    affine_velocity: Array
    stencil_min_velocity: Array
    stencil_max_velocity: Array
    support: Array
    finite: Array
    successful: Array
    geometry_id: str = eqx.field(static=True)
    transfer_id: str = eqx.field(static=True)


def _uniform_bspline_inverse_inertia_factor(
    assignment: AbstractStructuredSplatAssignment,
    dimension: int,
    /,
) -> float | None:
    """Exact diagonal ``D^{-1} * dx^2`` factor for uniform quadratic/cubic B-splines."""
    if not isinstance(assignment, TensorBSplineSplatAssignment):
        return None
    degrees = (
        (assignment.degree,) * dimension
        if isinstance(assignment.degree, int)
        else assignment.degree
    )
    if len(degrees) != dimension:
        return None
    if all(degree == 2 for degree in degrees):
        return 4.0
    if all(degree == 3 for degree in degrees):
        return 3.0
    return None


def _is_multilinear_assignment(
    assignment: AbstractStructuredSplatAssignment,
    dimension: int,
    /,
) -> bool:
    if isinstance(assignment, MultilinearSplatAssignment):
        return True
    if isinstance(assignment, TensorBSplineSplatAssignment):
        degrees = (
            (assignment.degree,) * dimension
            if isinstance(assignment.degree, int)
            else assignment.degree
        )
        return len(degrees) == dimension and all(degree == 1 for degree in degrees)
    return False


def _mac_face_affine_and_bounds(
    transfer: PreparedParticleGridSplat,
    route: ParticleGridSplatState,
    face_field: Array,
    active: Array,
    *,
    is_solid_cut: bool,
) -> tuple[Array, Array, Array, Array]:
    """Compute per-particle affine vector ``c_p^{(a)}`` and stencil bounds on one MAC axis."""
    dimension = transfer.ambient_dimension
    flat = face_field.reshape((transfer.target_size, 1))
    route_values, route_valid = gather_patches(flat, route.stencil)
    route_u = route_values[..., 0]
    valid = route_valid & active[:, None]
    zero = jnp.zeros((), dtype=route_u.dtype)
    weights = jnp.where(valid, route.stencil.weights, zero)
    positive_valid = valid & (weights > zero)
    any_valid = jnp.any(positive_valid, axis=1)
    min_u = jnp.where(
        any_valid,
        jnp.min(jnp.where(positive_valid, route_u, jnp.inf), axis=1),
        zero,
    )
    max_u = jnp.where(
        any_valid,
        jnp.max(jnp.where(positive_valid, route_u, -jnp.inf), axis=1),
        zero,
    )
    assignment = transfer.plan.assignment
    inv_factor = (
        None
        if is_solid_cut
        else _uniform_bspline_inverse_inertia_factor(assignment, dimension)
    )
    if inv_factor is not None:
        spacings = jnp.stack(
            tuple(
                (coords[1] - coords[0]).astype(route_u.dtype)
                for coords in transfer.layout.coordinates_by_axis
            )
        )
        inv_inertia = inv_factor / (spacings * spacings)
        affine_moment = ein.contract(
            "pr,pr,prb->pb", weights, route_u, route.route_offsets
        )
        affine_vec = affine_moment * inv_inertia[None, :]
        affine_ok = jnp.all(jnp.isfinite(affine_vec))
    elif not is_solid_cut and _is_multilinear_assignment(assignment, dimension):
        gradients = jnp.where(valid[..., None], route.weight_gradients, zero)
        affine_vec = ein.contract("pr,prb->pb", route_u, gradients)
        affine_ok = jnp.all(jnp.isfinite(affine_vec))
    else:
        pic_u = jnp.sum(weights * route_u, axis=1)
        first_moment = ein.contract("pr,prb->pb", weights, route.route_offsets)
        centered = route.route_offsets - first_moment[:, None, :]
        centered_u = route_u - pic_u[:, None]
        moment_matrix = ein.contract("pr,pri,prj->pij", weights, centered, centered)
        moment_matrix = 0.5 * (moment_matrix + moment_matrix.swapaxes(-1, -2))
        rhs = ein.contract("pr,pr,pri->pi", weights, centered_u, centered)
        identity = jnp.broadcast_to(
            jnp.eye(dimension, dtype=route_u.dtype), moment_matrix.shape
        )
        safe_matrix = jnp.where(active[:, None, None], moment_matrix, identity)
        # Symmetric PSD minimum-norm pseudoinverse handles rank-deficient solid-cut
        # stencils (e.g. collinear or single open faces) smoothly without failing.
        eigvals, eigvecs = jnp.linalg.eigh(safe_matrix)
        eps = jnp.asarray(jnp.finfo(route_u.dtype).eps, dtype=route_u.dtype)
        tiny = jnp.asarray(jnp.finfo(route_u.dtype).tiny, dtype=route_u.dtype)
        one = jnp.ones((), dtype=route_u.dtype)
        sixty_four = jnp.asarray(64.0, dtype=route_u.dtype)
        max_eig = jnp.max(jnp.abs(eigvals), axis=-1, keepdims=True)
        eig_tol = jnp.maximum(sixty_four * eps * max_eig, sixty_four * tiny)
        retained = eigvals > eig_tol
        inv_eigvals = jnp.where(
            retained,
            one / jnp.where(retained, eigvals, one),
            zero,
        )
        proj = ein.contract("pji,pj->pi", eigvecs, rhs)
        solved_vec = ein.contract("pij,pj->pi", eigvecs, inv_eigvals * proj)
        affine_vec = jnp.where(active[:, None], solved_vec, zero)
        affine_ok = jnp.all(
            (~active)
            | (
                jnp.all(jnp.isfinite(moment_matrix), axis=(-2, -1))
                & jnp.all(jnp.isfinite(affine_vec), axis=-1)
            )
        )
    affine_vec = jnp.where(active[:, None], affine_vec, zero)
    return affine_vec, min_u, max_u, affine_ok


class FLIPParticleTransferPlan(StrictModule, NonTrainableState):
    """Matched cell/face splats for fixed-particle FLIP transfer."""

    operators: PreparedMACOperators
    assignment: AbstractStructuredSplatAssignment
    execution: SplatExecutionPolicy
    precision: ParticlePrecisionPolicy
    budget: ParticleGridSplatBudget
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        operators: PreparedMACOperators,
        /,
        *,
        assignment: AbstractStructuredSplatAssignment | None = None,
        execution: SplatExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
        budget: ParticleGridSplatBudget | None = None,
    ) -> None:
        assignment_ = (
            TensorBSplineSplatAssignment(1) if assignment is None else assignment
        )
        execution_ = SplatExecutionPolicy() if execution is None else execution
        precision_ = ParticlePrecisionPolicy() if precision is None else precision
        budget_ = ParticleGridSplatBudget() if budget is None else budget
        if not isinstance(assignment_, AbstractStructuredSplatAssignment):
            raise TypeError("assignment must be a structured splat assignment.")
        self.operators = operators
        self.assignment = assignment_
        self.execution = execution_
        self.precision = precision_
        self.budget = budget_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "flip-particle-transfer-plan",
                "operators": operators.prepared_id,
                "assignment": assignment_.assignment_id,
                "execution": execution_.policy_id,
                "precision": precision_.policy_id,
                "budget": budget_.budget_id,
            }
        )

    def prepare(
        self, particles: ParticleDiscretization, /
    ) -> PreparedFLIPParticleTransfer:
        return PreparedFLIPParticleTransfer(self, particles)


class PreparedFLIPParticleTransfer(StrictModule, NonTrainableState):
    plan: FLIPParticleTransferPlan
    particles: ParticleDiscretization
    cell: PreparedParticleGridSplat
    faces: tuple[PreparedParticleGridSplat, ...]
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self, plan: FLIPParticleTransferPlan, particles: ParticleDiscretization, /
    ) -> None:
        operators = plan.operators
        if particles.ambient_dimension != len(operators.discretization.cell_shape):
            raise ValueError("FLIP particles and MAC grid dimensions must match.")
        grid = operators.discretization.grid

        def prepared_for(layout: TensorEntityLayout) -> PreparedParticleGridSplat:
            return ParticleGridSplatPlan(
                grid,
                location=grid.location(layout.offsets),
                assignment=plan.assignment,
                boundary="reject",
                execution=plan.execution,
                precision=plan.precision,
                budget=plan.budget,
            ).prepare(particles)

        cell = prepared_for(operators.discretization.cell_layout)
        faces = tuple(
            prepared_for(layout) for layout in operators.discretization.face_layouts
        )
        self.plan = plan
        self.particles = particles
        self.cell = cell
        self.faces = faces
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-flip-particle-transfer",
                "plan": plan.plan_id,
                "particles": particles.prepared_id,
                "cell": cell.prepared_id,
                "faces": [value.prepared_id for value in faces],
            }
        )

    @property
    def dimension(self) -> int:
        return self.particles.ambient_dimension

    def build(
        self,
        position: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
    ) -> FLIPTransferState:
        return FLIPTransferState(
            self.cell.build(position, active_mask=active_mask),
            tuple(value.build(position, active_mask=active_mask) for value in self.faces),
            self.prepared_id,
        )

    def _validate_state(self, state: FLIPTransferState, /) -> None:
        if (
            not isinstance(state, FLIPTransferState)
            or state.transfer_id != self.prepared_id
        ):
            raise ValueError("FLIP transfer state belongs to another prepared transfer.")

    def _validate_geometry(self, geometry: QualifiedSharpGeometry | None, /) -> str:
        if geometry is None:
            return ""
        if (
            not isinstance(geometry, QualifiedSharpGeometry)
            or geometry.operator_id != self.plan.operators.prepared_id
        ):
            raise ValueError("FLIP geometry binds another prepared MAC grid.")
        return geometry.realization_id

    def _solid_aware_state(
        self,
        state: ParticleGridSplatState,
        target_open_fraction: ArrayLike,
        /,
    ) -> ParticleGridSplatState:
        fraction = jnp.asarray(target_open_fraction)
        if fraction.size != state.stencil.source_size:
            raise ValueError("Solid support does not match the FLIP transfer target.")
        flat = fraction.reshape(-1)
        valid = state.stencil.valid
        safe_indices = jnp.where(valid, state.stencil.indices, 0)
        route_open = flat[safe_indices]
        raw = jnp.where(valid, state.stencil.weights * route_open, 0.0)
        partition = jnp.sum(raw, axis=-1)
        scale = jnp.maximum(jnp.max(jnp.abs(raw), initial=0.0), 1.0)
        tolerance = jnp.finfo(raw.dtype).eps * max(16, raw.shape[-1]) * scale
        supported = state.source_active_mask & (partition > tolerance)
        weights = jnp.where(
            supported[..., None],
            raw / jnp.where(supported[..., None], partition[..., None], 1.0),
            0.0,
        )
        route_valid = valid & (route_open > 0.0) & supported[..., None]
        positive = route_valid & (weights > 0.0)
        minimum = jnp.min(jnp.where(positive, weights, jnp.inf), initial=jnp.inf)
        minimum = jnp.where(jnp.isfinite(minimum), minimum, 0.0)
        invalid = state.invalid_geometry_mask | (state.source_active_mask & ~supported)
        active_supported = jnp.all(~state.source_active_mask | supported)
        stencil = GatherStencil(
            indices=state.stencil.indices,
            weights=weights,
            source_size=state.stencil.source_size,
            valid=route_valid,
            support=supported,
            case_shape=state.stencil.case_shape,
        )
        return ParticleGridSplatState(
            stencil=stencil,
            assignment_state=state.assignment_state,
            source_active_mask=state.source_active_mask,
            supported_mask=supported,
            truncated_support_mask=state.truncated_support_mask,
            out_of_domain_mask=state.out_of_domain_mask,
            invalid_geometry_mask=invalid,
            partition_sums=jnp.where(supported, jnp.sum(weights, axis=-1), 0.0),
            minimum_route_weight=minimum,
            minimum_domain_margin=state.minimum_domain_margin,
            valid_route_count=jnp.sum(route_valid, dtype=jnp.int32),
            dropped_source_count=jnp.sum(
                state.source_active_mask & ~supported, dtype=jnp.int32
            ),
            invalid_geometry_count=jnp.sum(invalid, dtype=jnp.int32),
            successful=state.successful & active_supported,
            prepared_id=state.prepared_id,
        )

    def _deposit_face_axis(
        self,
        transfer: PreparedParticleGridSplat,
        route: ParticleGridSplatState,
        masses: Array,
        velocity_axis: Array,
        affine_axis: Array | None,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        if affine_axis is None:
            payload = jnp.stack((masses, masses * velocity_axis), axis=-1)
            result = transfer.deposit_content(route, payload)
            return (
                result.content[..., 0],
                result.content[..., 1],
                result.balance.maximum_absolute_balance_defect,
                result.successful,
            )
        active = route.source_active_mask
        mass_result = transfer.deposit_content(route, masses)
        route_mask = active[:, None] & route.stencil.valid
        zero = jnp.zeros((), dtype=velocity_axis.dtype)
        weights = jnp.where(route_mask, route.stencil.weights, zero)
        # Subtract the first route moment so solid-cut renormalized stencils conserve
        # linear momentum identically and remain consistent with centered G2P.
        first_moment = ein.contract("pr,prb->pb", weights, route.route_offsets)
        centered_offsets = route.route_offsets - first_moment[:, None, :]
        route_vel = velocity_axis[:, None] + ein.contract(
            "pb,prb->pr", affine_axis, centered_offsets
        )
        route_momentum = jnp.where(
            route_mask,
            weights * masses[:, None] * route_vel,
            zero,
        )
        momentum_result = transfer.scatter_route_payload(route, route_momentum)
        particle_total = compensated_sum(
            jnp.where(active, masses * velocity_axis, jnp.zeros((), dtype=masses.dtype))
        )
        grid_total = compensated_sum(momentum_result.values.reshape((-1,)))
        defect = jnp.maximum(
            mass_result.balance.maximum_absolute_balance_defect,
            jnp.abs(particle_total - grid_total),
        )
        return (
            mass_result.content,
            momentum_result.values,
            defect,
            mass_result.successful & momentum_result.successful,
        )

    def particle_to_grid(
        self,
        state: FLIPTransferState,
        velocity: ArrayLike,
        reference_density: ArrayLike,
        /,
        *,
        masses: ArrayLike | None = None,
        geometry: QualifiedSharpGeometry | None = None,
        affine_velocity: ArrayLike | None = None,
    ) -> FLIPParticleToGridResult:
        self._validate_state(state)
        geometry_id = self._validate_geometry(geometry)
        values = jnp.asarray(velocity, dtype=self.particles.safe_masses.dtype)
        expected = (self.particles.capacity, self.dimension)
        if values.shape != expected:
            raise ValueError(f"velocity must have shape {expected}.")
        affine: Array | None = None
        if affine_velocity is not None:
            affine = jnp.asarray(affine_velocity, dtype=values.dtype)
            expected_affine = (self.particles.capacity, self.dimension, self.dimension)
            if affine.shape != expected_affine:
                raise ValueError(f"affine_velocity must have shape {expected_affine}.")
        density = jnp.asarray(reference_density, dtype=values.dtype).reshape(())
        density = eqx.error_if(
            density,
            ~jnp.isfinite(density) | (density <= 0.0),
            "reference_density must be positive and finite.",
        )
        masses = (
            self.particles.masses.astype(values.dtype)
            if masses is None
            else jnp.asarray(masses, dtype=values.dtype)
        )
        if masses.shape != (self.particles.capacity,):
            raise ValueError("masses must have particle-capacity shape.")
        volume = masses / density
        cell_state = (
            state.cell
            if geometry is None
            else self._solid_aware_state(state.cell, geometry.cell_fluid_fraction)
        )
        cell = self.cell.deposit_content(cell_state, volume)
        cell_volume = (
            self.plan.operators.discretization.cell_volumes.astype(values.dtype)
            if geometry is None
            else geometry.cell_fluid_measure.astype(values.dtype)
        )
        cell_active = (
            jnp.ones_like(cell_volume, dtype=jnp.bool_)
            if geometry is None
            else geometry.cell_active
        )
        liquid_fraction = jnp.where(
            cell_active,
            cell.content / jnp.where(cell_active, cell_volume, 1.0),
            0.0,
        )
        face_mass = []
        face_momentum = []
        face_velocity = []
        face_support = []
        momentum_defect = jnp.asarray(0.0, dtype=values.dtype)
        successful = cell.successful
        for axis, (transfer, route) in enumerate(
            zip(self.faces, state.faces, strict=True)
        ):
            route = (
                route
                if geometry is None
                else self._solid_aware_state(route, geometry.face_open_fraction[axis])
            )
            mass, momentum, axis_defect, axis_ok = self._deposit_face_axis(
                transfer,
                route,
                masses,
                values[:, axis],
                None if affine is None else affine[:, axis, :],
            )
            scale = jnp.maximum(jnp.max(jnp.abs(mass), initial=0.0), 1.0)
            tolerance = jnp.finfo(mass.dtype).eps * max(16, transfer.route_count) * scale
            support = mass > tolerance
            if geometry is not None:
                support = support & geometry.face_active[axis]
            velocity_component = jnp.where(
                support, momentum / jnp.where(support, mass, 1.0), 0.0
            )
            face_mass.append(mass)
            face_momentum.append(momentum)
            face_velocity.append(velocity_component)
            face_support.append(support)
            momentum_defect = jnp.maximum(momentum_defect, axis_defect)
            successful = successful & axis_ok & jnp.all(jnp.isfinite(velocity_component))
        geometry_accepted = jnp.asarray(True) if geometry is None else geometry.accepted
        finite = (
            jnp.all(jnp.isfinite(liquid_fraction))
            & jnp.all(jnp.isfinite(values))
            & (jnp.asarray(True) if affine is None else jnp.all(jnp.isfinite(affine)))
            & jnp.all(
                jnp.stack(tuple(jnp.all(jnp.isfinite(value)) for value in face_velocity))
            )
        )
        return FLIPParticleToGridResult(
            cell.content,
            liquid_fraction,
            tuple(face_mass),
            tuple(face_momentum),
            tuple(face_velocity),
            tuple(face_support),
            cell.balance.maximum_absolute_balance_defect,
            momentum_defect,
            finite,
            successful & finite & geometry_accepted,
            geometry_id,
            self.prepared_id,
        )

    def grid_to_particle(
        self,
        state: FLIPTransferState,
        old_velocity: FaceVelocity,
        new_velocity: FaceVelocity,
        /,
        geometry: QualifiedSharpGeometry | None = None,
    ) -> FLIPGridToParticleResult:
        self._validate_state(state)
        geometry_id = self._validate_geometry(geometry)
        old = self.plan.operators.validate_velocity(old_velocity)
        new = self.plan.operators.validate_velocity(new_velocity)
        pic = []
        increment = []
        supports = []
        for axis, (transfer, route, previous, current) in enumerate(
            zip(self.faces, state.faces, old, new, strict=True)
        ):
            route = (
                route
                if geometry is None
                else self._solid_aware_state(route, geometry.face_open_fraction[axis])
            )
            pic_result = transfer.gather(route, current)
            delta_result = transfer.gather(route, current - previous)
            pic.append(pic_result.values)
            increment.append(delta_result.values)
            supports.append(pic_result.support & delta_result.support)
        pic_values = jnp.stack(tuple(pic), axis=-1)
        increments = jnp.stack(tuple(increment), axis=-1)
        support = jnp.all(jnp.stack(tuple(supports)), axis=0)
        geometry_accepted = jnp.asarray(True) if geometry is None else geometry.accepted
        finite = jnp.all(jnp.isfinite(pic_values)) & jnp.all(jnp.isfinite(increments))
        return FLIPGridToParticleResult(
            pic_values,
            increments,
            support,
            finite,
            support.all() & finite & geometry_accepted,
            geometry_id,
            self.prepared_id,
        )

    def grid_to_particle_affine(
        self,
        state: FLIPTransferState,
        old_velocity: FaceVelocity,
        new_velocity: FaceVelocity,
        particle_velocity: ArrayLike,
        /,
        *,
        mode: MACTransferMode = "apic",
        flip_ratio: float = 0.95,
        separable_ratio: float = 0.95,
        geometry: QualifiedSharpGeometry | None = None,
    ) -> MACAffineGridToParticleResult:
        """Staggered MAC-APIC / MAC-ASFlip grid-to-particle transfer."""
        self._validate_state(state)
        geometry_id = self._validate_geometry(geometry)
        mode_ = parse(mode, MACTransferMode, "mode")
        ratio = float(flip_ratio)
        if not np.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError("flip_ratio must lie in [0, 1].")
        separable = float(separable_ratio)
        if not np.isfinite(separable) or not 0.0 <= separable <= 1.0:
            raise ValueError("separable_ratio must lie in [0, 1].")
        old = self.plan.operators.validate_velocity(old_velocity)
        new = self.plan.operators.validate_velocity(new_velocity)
        previous_particle = jnp.asarray(particle_velocity, dtype=new[0].dtype)
        expected = (self.particles.capacity, self.dimension)
        if previous_particle.shape != expected:
            raise ValueError(f"particle_velocity must have shape {expected}.")
        active = state.faces[0].source_active_mask
        pic = []
        increment = []
        affine_axes = []
        min_axes = []
        max_axes = []
        supports = []
        affine_ok = jnp.asarray(True)
        for axis, (transfer, route, previous, current) in enumerate(
            zip(self.faces, state.faces, old, new, strict=True)
        ):
            route = (
                route
                if geometry is None
                else self._solid_aware_state(route, geometry.face_open_fraction[axis])
            )
            pic_result = transfer.gather(route, current)
            delta_result = transfer.gather(route, current - previous)
            affine_vec, min_u, max_u, axis_affine_ok = _mac_face_affine_and_bounds(
                transfer,
                route,
                current,
                active,
                is_solid_cut=geometry is not None,
            )
            pic.append(pic_result.values)
            increment.append(delta_result.values)
            affine_axes.append(affine_vec)
            min_axes.append(min_u)
            max_axes.append(max_u)
            supports.append(pic_result.support & delta_result.support)
            affine_ok = affine_ok & axis_affine_ok
        pic_values = jnp.stack(tuple(pic), axis=-1)
        increments = jnp.stack(tuple(increment), axis=-1)
        affine_tensor = jnp.stack(tuple(affine_axes), axis=1)
        min_vel = jnp.stack(tuple(min_axes), axis=-1)
        max_vel = jnp.stack(tuple(max_axes), axis=-1)
        support = jnp.all(jnp.stack(tuple(supports)), axis=0)
        flip_vel = previous_particle + increments
        match mode_:
            case "apic":
                updated = pic_values
                advection = pic_values
                affine_out = affine_tensor
            case "asflip":
                unclamped = (1.0 - ratio) * pic_values + ratio * flip_vel
                clamped = jnp.clip(unclamped, min_vel, max_vel)
                updated = (1.0 - separable) * unclamped + separable * clamped
                advection = pic_values
                affine_out = affine_tensor
            case "pic-flip":
                updated = (1.0 - ratio) * pic_values + ratio * flip_vel
                advection = pic_values
                affine_out = jnp.zeros_like(affine_tensor)
            case _:
                assert_never(mode_)
        updated = jnp.where(active[:, None], updated, 0.0)
        advection = jnp.where(active[:, None], advection, 0.0)
        affine_out = jnp.where(active[:, None, None], affine_out, 0.0)
        geometry_accepted = jnp.asarray(True) if geometry is None else geometry.accepted
        finite = (
            jnp.all(jnp.isfinite(pic_values))
            & jnp.all(jnp.isfinite(increments))
            & jnp.all(jnp.isfinite(updated))
            & jnp.all(jnp.isfinite(affine_out))
        )
        all_supported = jnp.all((~active) | support)
        return MACAffineGridToParticleResult(
            pic_values,
            increments,
            updated,
            advection,
            affine_out,
            min_vel,
            max_vel,
            support,
            finite,
            all_supported & affine_ok & finite & geometry_accepted,
            geometry_id,
            self.prepared_id,
        )


__all__ = [
    "FLIPParticleTransferPlan",
    "MACAffineGridToParticleResult",
    "MACTransferMode",
    "PreparedFLIPParticleTransfer",
]
