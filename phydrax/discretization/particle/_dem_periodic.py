#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import assert_never, final, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.ein import contract

from ..._exact_kernels import exact_kernel_parallelism
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._meshcore import delaunay_3d
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    inverse_small_linear,
    polar_rotation3,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...typing import checked, parse
from .._periodic_cell import PeriodicCell
from ._pairwise import particle_pair_geometry


if TYPE_CHECKING:
    from ._dem import DEMEvaluation, DEMRuntimeState, PreparedCompliantDEMDynamics


class DEMPeriodicCellState(StrictModule):
    vectors: Array
    cumulative_work: Array
    last_work: Array
    successful: Array


DEMBulkStressFrame: TypeAlias = Literal["cell_comoving", "laboratory"]


class PeriodicNeighborhoodEnvelopeEvidence(StrictModule):
    singular_value_margin: Array
    lattice_height_margin: Array
    deformation_margin: Array
    finite: Array
    complete: Array


class PeriodicNeighborhoodEnvelope(StrictModule, NonTrainableState):
    """Finite deformation certificate used to prepare conservative routes."""

    reference_vectors: Array
    minimum_singular_value: float = eqx.field(static=True)
    minimum_lattice_height: float = eqx.field(static=True)
    maximum_deformation_norm: float = eqx.field(static=True)
    envelope_id: str = eqx.field(static=True)

    def __init__(
        self,
        reference_vectors: ArrayLike,
        *,
        minimum_singular_value: float,
        minimum_lattice_height: float,
        maximum_deformation_norm: float,
    ) -> None:
        vectors = np.asarray(reference_vectors, dtype=np.float64)
        if (
            vectors.ndim != 2
            or vectors.shape[0] != vectors.shape[1]
            or vectors.shape[0] not in (2, 3)
            or np.any(~np.isfinite(vectors))
        ):
            raise ValueError("reference_vectors must be a finite 2x2 or 3x3 matrix.")
        singular = float(minimum_singular_value)
        height = float(minimum_lattice_height)
        deformation = float(maximum_deformation_norm)
        if (
            not np.isfinite(singular)
            or singular <= 0.0
            or not np.isfinite(height)
            or height <= 0.0
            or not np.isfinite(deformation)
            or deformation < 0.0
        ):
            raise ValueError("Periodic neighborhood envelope bounds are invalid.")
        actual_singular = float(np.min(np.linalg.svd(vectors, compute_uv=False)))
        if actual_singular < singular:
            raise ValueError("Reference cell lies outside its declared envelope.")
        inverse = np.linalg.solve(vectors, np.eye(vectors.shape[0], dtype=np.float64))
        actual_height = float(np.min(1.0 / np.linalg.norm(inverse, axis=0)))
        if actual_height < height:
            raise ValueError("Reference cell lies outside its declared envelope.")
        self.reference_vectors = jnp.asarray(vectors)
        self.minimum_singular_value = singular
        self.minimum_lattice_height = height
        self.maximum_deformation_norm = deformation
        self.envelope_id = canonical_fingerprint(
            {
                "kind": "periodic-neighborhood-envelope",
                "vectors": array_tree_fingerprint(vectors),
                "minimum_singular_value": singular,
                "minimum_lattice_height": height,
                "maximum_deformation_norm": deformation,
            }
        )

    def evaluate(
        self, cell_vectors: ArrayLike, /
    ) -> PeriodicNeighborhoodEnvelopeEvidence:
        vectors = jnp.asarray(cell_vectors)
        if vectors.shape != self.reference_vectors.shape:
            raise ValueError("Runtime cell vectors have the wrong shape.")
        gram = contract("ik,jk->ij", vectors, vectors, backend="jax")
        eigenvalues = jnp.linalg.eigvalsh(gram)
        minimum_singular = jnp.sqrt(jnp.maximum(jnp.min(eigenvalues), 0.0))
        inverse_result = inverse_small_linear(
            SmallLinearSolvePlan(
                vectors.shape[0],
                maximum_condition=float(np.finfo(np.float64).max),
            ),
            vectors,
        )
        inverse = inverse_result.value
        lattice_height = jnp.min(1.0 / jnp.sqrt(jnp.sum(inverse * inverse, axis=0)))
        deformation = jnp.sqrt(
            jnp.sum((vectors - self.reference_vectors.astype(vectors.dtype)) ** 2)
        )
        singular_margin = minimum_singular - self.minimum_singular_value
        height_margin = lattice_height - self.minimum_lattice_height
        deformation_margin = self.maximum_deformation_norm - deformation
        finite = (
            inverse_result.successful
            & jnp.all(jnp.isfinite(vectors))
            & jnp.all(
                jnp.isfinite(jnp.asarray((minimum_singular, lattice_height, deformation)))
            )
        )
        complete = (
            finite
            & (singular_margin >= 0.0)
            & (height_margin >= 0.0)
            & (deformation_margin >= 0.0)
        )
        return PeriodicNeighborhoodEnvelopeEvidence(
            singular_margin,
            height_margin,
            deformation_margin,
            finite,
            complete,
        )


class DEMBulkStressPlan(StrictModule, NonTrainableState):
    """Explicit selection of complete DEM virial/moment contributions."""

    include_contact: bool = eqx.field(static=True)
    include_kinetic: bool = eqx.field(static=True)
    include_barrier_virial: bool = eqx.field(static=True)
    include_body_force_moment: bool = eqx.field(static=True)
    frame: DEMBulkStressFrame = eqx.field(static=True)
    origin: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        origin: ArrayLike,
        *,
        include_contact: bool = True,
        include_kinetic: bool = True,
        include_barrier_virial: bool = False,
        include_body_force_moment: bool = False,
        frame: DEMBulkStressFrame = "cell_comoving",
    ) -> None:
        origin_ = np.asarray(origin, dtype=np.float64)
        if origin_.ndim != 1 or origin_.size not in (2, 3):
            raise ValueError("DEMBulkStressPlan origin must be a 2-D or 3-D vector.")
        if np.any(~np.isfinite(origin_)):
            raise ValueError("DEMBulkStressPlan origin must be finite.")
        frame = parse(frame, DEMBulkStressFrame, "frame")
        if not any(
            (
                include_contact,
                include_kinetic,
                include_barrier_virial,
                include_body_force_moment,
            )
        ):
            raise ValueError("At least one bulk-stress contribution must be selected.")
        self.include_contact = bool(include_contact)
        self.include_kinetic = bool(include_kinetic)
        self.include_barrier_virial = bool(include_barrier_virial)
        self.include_body_force_moment = bool(include_body_force_moment)
        self.frame = frame
        self.origin = jnp.asarray(origin_)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "dem-bulk-stress-plan",
                "origin": array_tree_fingerprint(origin_),
                "contact": include_contact,
                "kinetic": include_kinetic,
                "barrier": include_barrier_virial,
                "body_force": include_body_force_moment,
                "frame": frame,
            }
        )

    def evaluate(
        self,
        *,
        volume: ArrayLike,
        contact_force: ArrayLike,
        contact_displacement: ArrayLike,
        particle_mass: ArrayLike,
        particle_velocity: ArrayLike,
        particle_active: ArrayLike,
        barrier_force: ArrayLike | None = None,
        barrier_point: ArrayLike | None = None,
        body_force: ArrayLike | None = None,
        particle_position: ArrayLike | None = None,
    ) -> DEMBulkStress:
        force = jnp.asarray(contact_force)
        displacement = jnp.asarray(contact_displacement, dtype=force.dtype)
        mass = jnp.asarray(particle_mass, dtype=force.dtype)
        velocity = jnp.asarray(particle_velocity, dtype=force.dtype)
        active = jnp.asarray(particle_active, dtype=jnp.bool_)
        volume_ = jnp.asarray(volume, dtype=force.dtype)
        dimension = self.origin.size
        if (
            force.ndim != 2
            or force.shape[1] != dimension
            or displacement.shape != force.shape
            or mass.shape != active.shape
            or velocity.shape != (mass.size, dimension)
        ):
            raise ValueError("Bulk-stress contact/particle arrays are incompatible.")
        contact_virial = -jnp.sum(contract("pi,pj->pij", force, displacement), axis=0)
        active_mass = jnp.where(active, mass, 0.0)
        active_velocity = jnp.where(active[:, None], velocity, 0.0)
        total_mass = jnp.sum(active_mass)
        mean_velocity = jnp.sum(
            active_mass[:, None] * active_velocity, axis=0
        ) / jnp.where(total_mass > 0.0, total_mass, 1.0)
        peculiar = jnp.where(active[:, None], active_velocity - mean_velocity, 0.0)
        kinetic_virial = -jnp.sum(
            active_mass[:, None, None] * contract("pi,pj->pij", peculiar, peculiar),
            axis=0,
        )
        zero = jnp.zeros((dimension, dimension), dtype=force.dtype)
        barrier_virial = zero
        if self.include_barrier_virial:
            if barrier_force is None or barrier_point is None:
                raise ValueError("Barrier virial selection requires forces and points.")
            barrier_force_ = jnp.asarray(barrier_force, dtype=force.dtype)
            barrier_point_ = jnp.asarray(barrier_point, dtype=force.dtype)
            if (
                barrier_force_.shape != barrier_point_.shape
                or barrier_force_.shape[-1] != dimension
            ):
                raise ValueError("Barrier force/point arrays are incompatible.")
            arm = barrier_point_ - self.origin.astype(force.dtype)
            barrier_virial = -jnp.sum(contract("pi,pj->pij", barrier_force_, arm), axis=0)
        body_virial = zero
        if self.include_body_force_moment:
            if body_force is None or particle_position is None:
                raise ValueError(
                    "Body-force moment selection requires force and position."
                )
            body_force_ = jnp.asarray(body_force, dtype=force.dtype)
            particle_position_ = jnp.asarray(particle_position, dtype=force.dtype)
            if (
                body_force_.shape != particle_position_.shape
                or body_force_.shape != velocity.shape
            ):
                raise ValueError("Body-force/position arrays are incompatible.")
            origin = self.origin.astype(force.dtype)
            active_force = jnp.where(active[:, None], body_force_, 0.0)
            active_position = jnp.where(active[:, None], particle_position_, origin)
            arm = active_position - origin
            body_virial = -jnp.sum(contract("pi,pj->pij", active_force, arm), axis=0)
        contact_stress = contact_virial / volume_ if self.include_contact else zero
        kinetic_stress = kinetic_virial / volume_ if self.include_kinetic else zero
        barrier_stress = barrier_virial / volume_
        body_stress = body_virial / volume_
        total = contact_stress + kinetic_stress + barrier_stress + body_stress
        symmetry_defect = jnp.sqrt(jnp.sum((total - total.T) ** 2))
        pressure = -jnp.trace(total) / dimension
        finite = jnp.isfinite(volume_) & (volume_ > 0.0) & jnp.all(jnp.isfinite(total))
        return DEMBulkStress(
            contact_stress,
            kinetic_stress,
            barrier_stress,
            body_stress,
            total,
            pressure,
            volume_,
            symmetry_defect,
            self.origin.astype(force.dtype),
            finite,
            self.frame,
        )


class DEMBulkStress(StrictModule):
    contact_stress: Array
    kinetic_stress: Array
    barrier_stress: Array
    body_force_stress: Array
    total_stress: Array
    pressure: Array
    volume: Array
    symmetry_defect: Array
    origin: Array
    successful: Array
    frame: DEMBulkStressFrame = eqx.field(static=True)


class DEMPeriodicCellUpdate(StrictModule):
    position: Array
    velocity: Array
    state: DEMPeriodicCellState
    strain_rate: Array
    strain_increment: Array
    work: Array
    conditioning_margin: Array
    unique_image_margin: Array
    successful: Array


class DEMPeriodicCellControlPlan(StrictModule, NonTrainableState):
    prescribed_strain_rate: Array
    strain_rate_mask: Array
    target_stress: Array
    stress_mask: Array
    stress_compliance: Array
    maximum_strain_increment: float = eqx.field(static=True)
    maximum_condition_number: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        prescribed_strain_rate: ArrayLike,
        /,
        *,
        strain_rate_mask: ArrayLike | None = None,
        target_stress: ArrayLike | None = None,
        stress_mask: ArrayLike | None = None,
        stress_compliance: ArrayLike | float = 0.0,
        maximum_strain_increment: float = 0.02,
        maximum_condition_number: float = 1.5,
        plan_id: str | None = None,
    ) -> None:
        rate = np.asarray(prescribed_strain_rate, dtype=np.float64)
        if (
            rate.ndim != 2
            or rate.shape[0] != rate.shape[1]
            or rate.shape[0] not in (2, 3)
        ):
            raise ValueError("prescribed_strain_rate must be a 2x2 or 3x3 tensor.")
        if np.any(~np.isfinite(rate)):
            raise ValueError("prescribed_strain_rate must be finite.")
        rate_mask = (
            np.ones(rate.shape, dtype=np.bool_)
            if strain_rate_mask is None
            else np.asarray(strain_rate_mask, dtype=np.bool_)
        )
        controlled_mask = (
            np.zeros(rate.shape, dtype=np.bool_)
            if stress_mask is None
            else np.asarray(stress_mask, dtype=np.bool_)
        )
        target = (
            np.zeros(rate.shape)
            if target_stress is None
            else np.asarray(target_stress, dtype=np.float64)
        )
        compliance = np.asarray(stress_compliance, dtype=np.float64)
        if compliance.ndim == 0:
            compliance = np.full(rate.shape, float(compliance))
        if (
            rate_mask.shape != rate.shape
            or controlled_mask.shape != rate.shape
            or target.shape != rate.shape
            or compliance.shape != rate.shape
        ):
            raise ValueError("Cell-control tensors and masks must have matching shapes.")
        if np.any(rate_mask & controlled_mask):
            raise ValueError("Strain-rate and stress control masks must be disjoint.")
        if not np.any(rate_mask | controlled_mask):
            raise ValueError("At least one cell tensor component must be controlled.")
        if not np.array_equal(controlled_mask, controlled_mask.T):
            raise ValueError("stress_mask must be symmetric.")
        if not np.allclose(target, target.T):
            raise ValueError("target_stress must be symmetric.")
        if np.any(~np.isfinite(target)) or np.any(~np.isfinite(compliance)):
            raise ValueError("Stress targets and compliance must be finite.")
        if np.any(controlled_mask & (compliance <= 0.0)):
            raise ValueError("Stress-controlled compliance must be positive.")
        maximum_increment = float(maximum_strain_increment)
        maximum_condition = float(maximum_condition_number)
        if (
            not np.isfinite(maximum_increment)
            or maximum_increment <= 0.0
            or not np.isfinite(maximum_condition)
            or maximum_condition <= 1.0
        ):
            raise ValueError("Cell increment or conditioning limit is invalid.")
        generated = canonical_fingerprint(
            {
                "kind": "dem-periodic-cell-control",
                "rate": array_tree_fingerprint(rate),
                "rate_mask": array_tree_fingerprint(rate_mask),
                "target": array_tree_fingerprint(target),
                "stress_mask": array_tree_fingerprint(controlled_mask),
                "compliance": array_tree_fingerprint(compliance),
                "maximum_increment": maximum_increment,
                "maximum_condition": maximum_condition,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.prescribed_strain_rate = jnp.asarray(rate)
        self.strain_rate_mask = jnp.asarray(rate_mask)
        self.target_stress = jnp.asarray(target)
        self.stress_mask = jnp.asarray(controlled_mask)
        self.stress_compliance = jnp.asarray(compliance)
        self.maximum_strain_increment = maximum_increment
        self.maximum_condition_number = maximum_condition
        self.plan_id = identifier

    @property
    def ambient_dimension(self) -> int:
        return self.prescribed_strain_rate.shape[0]

    def initialize(self, cell: PeriodicCell, dtype: DTypeLike, /) -> DEMPeriodicCellState:
        if not isinstance(cell, PeriodicCell) or not cell.fully_periodic:
            raise ValueError(
                "Periodic DEM cell control requires a fully periodic PeriodicCell."
            )
        if cell.ambient_dimension != self.ambient_dimension:
            raise ValueError("Cell and control dimensions differ.")
        zero = jnp.zeros((), dtype=dtype)
        return DEMPeriodicCellState(
            cell.vectors.astype(dtype), zero, zero, jnp.asarray(True)
        )

    @checked
    def update(
        self,
        cell: PeriodicCell,
        state: DEMPeriodicCellState,
        position: ArrayLike,
        velocity: ArrayLike,
        observed_stress: ArrayLike,
        step_size: ArrayLike,
        maximum_interaction_radius: float,
        /,
    ) -> DEMPeriodicCellUpdate:
        position_ = jnp.asarray(position)
        velocity_ = jnp.asarray(velocity, dtype=position_.dtype)
        observed = jnp.asarray(observed_stress, dtype=position_.dtype)
        dt = jnp.asarray(step_size, dtype=position_.dtype)
        if position_.ndim != 2 or position_.shape != velocity_.shape:
            raise ValueError(
                "Periodic-cell position and velocity must be matching matrices."
            )
        expected = (self.ambient_dimension, self.ambient_dimension)
        if observed.shape != expected or state.vectors.shape != expected:
            raise ValueError("Periodic-cell stress and vectors have invalid shapes.")
        prescribed = jnp.where(
            self.strain_rate_mask,
            self.prescribed_strain_rate.astype(position_.dtype),
            0.0,
        )
        feedback = self.stress_compliance.astype(position_.dtype) * (
            self.target_stress.astype(position_.dtype) - observed
        )
        feedback = 0.5 * (feedback + feedback.T)
        strain_rate = prescribed + jnp.where(self.stress_mask, feedback, 0.0)
        increment = dt * strain_rate
        candidate_vectors = state.vectors + contract(
            "ij,kj->ki", increment, state.vectors
        )
        fractional = cell.fractional_with_vectors(position_, state.vectors)
        candidate_position = cell.cartesian_with_vectors(fractional, candidate_vectors)
        affine_velocity = contract(
            "ni,ij->nj", fractional, (candidate_vectors - state.vectors) / dt
        )
        candidate_velocity = velocity_ + affine_velocity
        wrapped_position, _ = cell.wrap_with_vectors(
            candidate_position, candidate_vectors
        )
        determinant = _cell_determinant(candidate_vectors)
        inverse = cell.inverse_for_vectors(candidate_vectors)
        condition_bound = (
            jnp.sqrt(jnp.sum(candidate_vectors**2))
            * jnp.sqrt(jnp.sum(inverse**2))
            / self.ambient_dimension
        )
        shifted = contract(
            "si,ij->sj", cell.image_shifts.astype(position_.dtype), candidate_vectors
        )
        nonzero_shift = jnp.any(cell.image_shifts != 0, axis=-1)
        shortest = jnp.min(
            jnp.where(
                nonzero_shift,
                jnp.sqrt(jnp.sum(shifted**2, axis=-1)),
                jnp.inf,
            )
        )
        unique_margin = 0.5 * shortest - jnp.asarray(
            maximum_interaction_radius, dtype=position_.dtype
        )
        conditioning_margin = self.maximum_condition_number - condition_bound
        work = (
            jnp.abs(_cell_determinant(state.vectors))
            * dt
            * jnp.sum(observed * strain_rate)
        )
        increment_norm = jnp.max(jnp.abs(increment))
        successful = (
            state.successful
            & (dt > 0.0)
            & jnp.all(jnp.isfinite(candidate_vectors))
            & jnp.all(jnp.isfinite(candidate_position))
            & jnp.all(jnp.isfinite(candidate_velocity))
            & jnp.isfinite(determinant)
            & (determinant > 0.0)
            & (increment_norm <= self.maximum_strain_increment)
            & (conditioning_margin >= 0.0)
            & (unique_margin > 0.0)
        )
        candidate_state = DEMPeriodicCellState(
            candidate_vectors,
            state.cumulative_work + work,
            work,
            successful,
        )
        return DEMPeriodicCellUpdate(
            wrapped_position,
            candidate_velocity,
            candidate_state,
            strain_rate,
            increment,
            work,
            conditioning_margin,
            unique_margin,
            successful,
        )


def dem_bulk_stress(
    dynamics: PreparedCompliantDEMDynamics,
    state: DEMRuntimeState,
    evaluation: DEMEvaluation,
    /,
) -> DEMBulkStress:
    if dynamics.shapes.shape_kind != "sphere":
        raise ValueError("Periodic DEM bulk stress requires sphere contact shapes.")
    cell_state = state.periodic_cell
    if cell_state is None:
        raise ValueError("DEM state has no deforming periodic cell.")
    cell = dynamics.neighborhood.box
    if not isinstance(cell, PeriodicCell):
        raise TypeError("DEM bulk stress requires a PeriodicCell neighborhood.")
    pairs = evaluation.neighborhood.pair_relation
    geometry = particle_pair_geometry(
        state.kinematics.position,
        pairs,
        box=cell,
        cell_vectors=cell_state.vectors,
    )
    pair_active = evaluation.particle_contact.active & pairs.valid
    pair_force = jnp.where(
        pair_active[:, None], evaluation.particle_contact.pair_force, 0.0
    )
    displacement = jnp.where(pair_active[:, None], geometry.displacement, 0.0)
    contact_virial = -jnp.sum(contract("pi,pj->pij", pair_force, displacement), axis=0)
    active = state.body_properties.active
    masses = jnp.where(active, state.body_properties.masses, 0.0)
    total_mass = jnp.sum(masses)
    mean_velocity = jnp.sum(
        masses[:, None] * state.kinematics.velocity, axis=0
    ) / jnp.where(total_mass > 0.0, total_mass, 1.0)
    peculiar = jnp.where(active[:, None], state.kinematics.velocity - mean_velocity, 0.0)
    kinetic_virial = -jnp.sum(
        masses[:, None, None] * contract("pi,pj->pij", peculiar, peculiar),
        axis=0,
    )
    volume = jnp.abs(_cell_determinant(cell_state.vectors))
    contact_stress = contact_virial / volume
    kinetic_stress = kinetic_virial / volume
    total_stress = contact_stress + kinetic_stress
    pressure = -jnp.trace(total_stress) / total_stress.shape[0]
    successful = (
        evaluation.successful
        & cell_state.successful
        & jnp.isfinite(volume)
        & (volume > 0.0)
        & jnp.all(jnp.isfinite(total_stress))
    )
    zero = jnp.zeros_like(total_stress)
    return DEMBulkStress(
        contact_stress,
        kinetic_stress,
        zero,
        zero,
        total_stress,
        pressure,
        volume,
        jnp.where(
            jnp.sum((total_stress - total_stress.T) ** 2) > 0.0,
            jnp.sqrt(
                jnp.where(
                    jnp.sum((total_stress - total_stress.T) ** 2) > 0.0,
                    jnp.sum((total_stress - total_stress.T) ** 2),
                    1.0,
                )
            ),
            0.0,
        ),
        jnp.asarray(cell.origin, dtype=total_stress.dtype),
        successful,
        "cell_comoving",
    )


def _cell_determinant(vectors: Array, /) -> Array:
    if vectors.shape == (2, 2):
        return vectors[0, 0] * vectors[1, 1] - vectors[0, 1] * vectors[1, 0]
    if vectors.shape == (3, 3):
        return jnp.sum(vectors[0] * jnp.cross(vectors[1], vectors[2]))
    raise ValueError("DEM periodic cells require dimension two or three.")


# ---------------------------------------------------------------------------
# Unimodular Periodic Cell Flip (Lagrange Lattice Reduction)
# ---------------------------------------------------------------------------


PeriodicCellBasisLayout: TypeAlias = Literal["columns", "rows"]


def _int_matrix_determinant(matrix: Array, /) -> Array:
    if matrix.shape == (2, 2):
        return matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    if matrix.shape == (3, 3):
        c0 = matrix[1, 1] * matrix[2, 2] - matrix[1, 2] * matrix[2, 1]
        c1 = matrix[1, 2] * matrix[2, 0] - matrix[1, 0] * matrix[2, 2]
        c2 = matrix[1, 0] * matrix[2, 1] - matrix[1, 1] * matrix[2, 0]
        return matrix[0, 0] * c0 + matrix[0, 1] * c1 + matrix[0, 2] * c2
    raise ValueError("Unimodular determinant requires a 2x2 or 3x3 integer matrix.")


@final
class PeriodicCellFlipResult(StrictModule):
    """Unimodular lattice-reduced periodic cell and consistently wrapped positions."""

    cell_matrix: Array
    positions: Array
    unimodular_matrix: Array
    image_shifts: Array
    determinant: Array
    flipped: Array
    successful: Array


def _lagrange_reduce_columns(h_col: Array, iterations: int, /) -> tuple[Array, Array]:
    """Apply pairwise unimodular column size-reduction keeping ``det(T) == 1``."""
    dim = h_col.shape[0]
    pairs: tuple[tuple[int, int], ...] = (
        ((0, 1), (1, 0)) if dim == 2 else ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1))
    )

    def reduce_pass(_: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        h_curr, t_curr = carry
        for i, j in pairs:
            col_i = h_curr[:, i]
            col_j = h_curr[:, j]
            norm_sq = jnp.dot(col_i, col_i)
            safe_norm = jnp.where(norm_sq > 0.0, norm_sq, 1.0)
            mu = jnp.where(
                norm_sq > 0.0, jnp.round(jnp.dot(col_j, col_i) / safe_norm), 0.0
            )
            m = mu.astype(jnp.int64)
            h_curr = h_curr.at[:, j].add(-mu * col_i)
            t_curr = t_curr.at[:, j].add(-m * t_curr[:, i])
        return h_curr, t_curr

    return jax.lax.fori_loop(
        0, iterations, reduce_pass, (h_col, jnp.eye(dim, dtype=jnp.int64))
    )


def _wrap_positions_in_columns(h_col: Array, pos: Array, /) -> tuple[Array, Array, Array]:
    """Wrap Cartesian positions into ``[0, 1)^d`` of column-basis cell ``h_col``."""
    dim = h_col.shape[0]
    if pos.shape[0] == 0:
        return pos, jnp.zeros((0, dim), dtype=jnp.int64), jnp.asarray(True)
    solve_plan = SmallLinearSolvePlan(
        dim, maximum_condition=float(np.finfo(np.float64).max)
    )
    frac_solve = solve_small_linear(solve_plan, h_col, pos.T)
    shifts = jax.lax.stop_gradient(jnp.floor(frac_solve.value.T).astype(jnp.int64))
    translation = contract("ni,ji->nj", shifts.astype(pos.dtype), h_col)
    return pos - translation, shifts, frac_solve.successful


def flip_periodic_cell(
    cell_matrix: ArrayLike,
    positions: ArrayLike,
    /,
    *,
    basis: PeriodicCellBasisLayout = "columns",
    max_iterations: int = 16,
) -> PeriodicCellFlipResult:
    """Apply unimodular Lagrange lattice reduction ``H_new = H @ T`` with ``det(T) == 1``.

    Eliminates extreme cell skew under large simple shear while preserving the
    exact periodic lattice and all minimum-image pairwise distances.
    """
    layout = parse(basis, PeriodicCellBasisLayout, "basis")
    iterations = int(max_iterations)
    if iterations <= 0:
        raise ValueError("max_iterations must be positive.")
    h_in = jnp.asarray(cell_matrix)
    pos = jnp.asarray(positions, dtype=h_in.dtype)
    if h_in.ndim != 2 or h_in.shape[0] != h_in.shape[1] or h_in.shape[0] not in (2, 3):
        raise ValueError("cell_matrix must be a 2x2 or 3x3 matrix.")
    dim = h_in.shape[0]
    if pos.ndim != 2 or pos.shape[1] != dim:
        raise ValueError("positions must have shape (N, d) matching cell_matrix.")

    match layout:
        case "columns":
            h_col = h_in
        case "rows":
            h_col = h_in.T
        case _:
            assert_never(layout)

    h_col_new, t_col = _lagrange_reduce_columns(h_col, iterations)
    wrapped, shifts, solve_ok = _wrap_positions_in_columns(h_col_new, pos)
    det_t = _int_matrix_determinant(t_col)
    flipped = jnp.any(t_col != jnp.eye(dim, dtype=jnp.int64))
    match layout:
        case "columns":
            h_out, t_out = h_col_new, t_col
        case "rows":
            h_out, t_out = h_col_new.T, t_col.T
        case _:
            assert_never(layout)

    successful = (
        solve_ok
        & (det_t == 1)
        & jnp.all(jnp.isfinite(h_out))
        & jnp.all(jnp.isfinite(wrapped))
    )
    return PeriodicCellFlipResult(
        cell_matrix=h_out,
        positions=wrapped,
        unimodular_matrix=t_out,
        image_shifts=shifts,
        determinant=det_t,
        flipped=flipped,
        successful=successful,
    )


# ---------------------------------------------------------------------------
# Objective Polar-Decomposition 6-Component Voigt Peri3d Stress Controller
# ---------------------------------------------------------------------------


def _tensor3_to_voigt6(tensor: Array, /) -> Array:
    """Symmetric 3x3 tensor to Voigt ``[xx, yy, zz, yz, xz, xy]``."""
    sym = 0.5 * (tensor + tensor.T)
    return jnp.stack((sym[0, 0], sym[1, 1], sym[2, 2], sym[1, 2], sym[0, 2], sym[0, 1]))


def _voigt6_to_tensor3(voigt: Array, /) -> Array:
    """Voigt ``[xx, yy, zz, yz, xz, xy]`` to symmetric 3x3 tensor."""
    return jnp.array(
        [
            [voigt[0], voigt[5], voigt[4]],
            [voigt[5], voigt[1], voigt[3]],
            [voigt[4], voigt[3], voigt[2]],
        ],
        dtype=voigt.dtype,
    )


@final
class Peri3dStressControllerState(StrictModule):
    """Integral stress-error state for :class:`Peri3dStressControllerPlan`."""

    integral_error_voigt: Array
    step_count: Array


@final
class Peri3dStressControlEvaluation(StrictModule):
    """Updated 3x3 periodic cell, objective/lab strain rates, polar rotation, and error."""

    next_cell_matrix: Array
    strain_rate_lab: Array
    strain_rate_objective: Array
    rotation_matrix: Array
    objective_stress_voigt: Array
    stress_error_voigt: Array
    next_state: Peri3dStressControllerState
    successful: Array


@final
class Peri3dStressControllerPlan(StrictModule, NonTrainableState):
    """Objective polar-decomposition 6-component Voigt stress/strain-path controller.

    Rotates observed Cauchy stress into the co-rotational frame via
    :func:`phydrax.linalg.polar_rotation3`, regulates stress-masked Voigt
    components ``[xx, yy, zz, yz, xz, xy]`` while prescribing strain rates on
    the complement, and pushes the symmetric strain rate back to the laboratory
    frame to advance the 3x3 periodic cell matrix.

    ``basis="columns"`` interprets columns of ``cell_matrix`` as lattice vectors
    (``F = H @ H_0^{-1}``, ``H_next = (I + dt D) @ H``); ``basis="rows"`` matches
    :class:`PeriodicCell` / :class:`DEMPeriodicCellControlPlan` row-vector storage
    (``H_next = H + H @ (dt D)^T``).
    """

    stress_mask: Array
    target_stress: Array
    target_strain_rate: Array
    kp_gain: Array
    ki_gain: Array
    max_strain_rate: float = eqx.field(static=True)
    basis: PeriodicCellBasisLayout = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        stress_mask: ArrayLike,
        target_stress: ArrayLike,
        target_strain_rate: ArrayLike,
        *,
        max_strain_rate: float,
        kp_gain: ArrayLike | float,
        ki_gain: ArrayLike | float = 0.0,
        basis: PeriodicCellBasisLayout = "columns",
    ) -> None:
        mask = np.asarray(stress_mask, dtype=np.bool_)
        t_stress = np.asarray(target_stress, dtype=np.float64)
        t_rate = np.asarray(target_strain_rate, dtype=np.float64)
        kp = np.asarray(kp_gain, dtype=np.float64)
        ki = np.asarray(ki_gain, dtype=np.float64)
        if kp.ndim == 0:
            kp = np.full((6,), float(kp), dtype=np.float64)
        if ki.ndim == 0:
            ki = np.full((6,), float(ki), dtype=np.float64)
        if (
            mask.shape != (6,)
            or t_stress.shape != (6,)
            or t_rate.shape != (6,)
            or kp.shape != (6,)
            or ki.shape != (6,)
        ):
            raise ValueError(
                "Peri3dStressControllerPlan Voigt inputs must have shape (6,)."
            )
        if (
            np.any(~np.isfinite(t_stress))
            or np.any(~np.isfinite(t_rate))
            or np.any(~np.isfinite(kp))
            or np.any(~np.isfinite(ki))
        ):
            raise ValueError(
                "Peri3dStressControllerPlan targets and gains must be finite."
            )
        if np.any(mask & (kp <= 0.0)) or np.any(ki < 0.0):
            raise ValueError(
                "Stress-controlled kp_gain must be positive and ki_gain >= 0."
            )
        max_rate = float(max_strain_rate)
        if not np.isfinite(max_rate) or max_rate <= 0.0:
            raise ValueError("max_strain_rate must be finite and positive.")
        layout = parse(basis, PeriodicCellBasisLayout, "basis")

        self.stress_mask = jnp.asarray(mask, dtype=jnp.bool_)
        self.target_stress = jnp.asarray(t_stress)
        self.target_strain_rate = jnp.asarray(t_rate)
        self.kp_gain = jnp.asarray(kp)
        self.ki_gain = jnp.asarray(ki)
        self.max_strain_rate = max_rate
        self.basis = layout
        self.plan_id = canonical_fingerprint(
            {
                "kind": "peri3d-stress-controller",
                "basis": layout,
                "values": array_tree_fingerprint(
                    {
                        "stress_mask": mask,
                        "target_stress": t_stress,
                        "target_strain_rate": t_rate,
                        "kp_gain": kp,
                        "ki_gain": ki,
                    }
                ),
                "max_strain_rate": max_rate,
            }
        )

    def initialize_state(
        self, dtype: DTypeLike = jnp.float64, /
    ) -> Peri3dStressControllerState:
        return Peri3dStressControllerState(
            integral_error_voigt=jnp.zeros((6,), dtype=dtype),
            step_count=jnp.zeros((), dtype=jnp.int32),
        )

    def step(
        self,
        cell_matrix: ArrayLike,
        observed_stress: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        reference_cell: ArrayLike | None = None,
        state: Peri3dStressControllerState | None = None,
    ) -> Peri3dStressControlEvaluation:
        h_curr = jnp.asarray(cell_matrix)
        dtype = h_curr.dtype
        sigma_lab = jnp.asarray(observed_stress, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype)
        if h_curr.shape != (3, 3) or sigma_lab.shape != (3, 3):
            raise ValueError(
                "Peri3dStressControllerPlan requires 3x3 cell and stress matrices."
            )
        curr_state = self.initialize_state(dtype) if state is None else state
        match self.basis:
            case "columns":
                h_col = h_curr
            case "rows":
                h_col = h_curr.T
            case _:
                assert_never(self.basis)

        if reference_cell is None:
            rotation = jnp.eye(3, dtype=dtype)
            polar_ok = jnp.asarray(True)
        else:
            h_ref = jnp.asarray(reference_cell, dtype=dtype)
            if h_ref.shape != (3, 3):
                raise ValueError("reference_cell must have shape (3, 3).")
            match self.basis:
                case "columns":
                    h_ref_col = h_ref
                case "rows":
                    h_ref_col = h_ref.T
                case _:
                    assert_never(self.basis)
            # Deformation gradient F = H_col @ H_ref_col^{-1} solved without explicit inversion.
            defgrad_solve = solve_small_linear(
                SmallLinearSolvePlan(3), h_ref_col.T, h_col.T
            )
            defgrad = defgrad_solve.value.T
            polar = polar_rotation3(defgrad)
            rotation = polar.value.astype(dtype)
            polar_ok = defgrad_solve.successful & polar.successful

        sigma_obj = rotation.T @ sigma_lab @ rotation
        sigma_voigt = _tensor3_to_voigt6(sigma_obj)
        error_voigt = self.target_stress.astype(dtype) - sigma_voigt
        trial_integral = curr_state.integral_error_voigt + jnp.where(
            self.stress_mask, error_voigt * jnp.maximum(dt, 0.0), 0.0
        )
        trial_servo_rate = (
            self.kp_gain.astype(dtype) * error_voigt
            + self.ki_gain.astype(dtype) * trial_integral
        )
        raw_rate = jnp.where(
            self.stress_mask, trial_servo_rate, self.target_strain_rate.astype(dtype)
        )
        clamped_rate = jnp.clip(raw_rate, -self.max_strain_rate, self.max_strain_rate)
        # Conditional-integration anti-windup prevents integral accumulation during saturation.
        saturated_pushing = ((raw_rate > self.max_strain_rate) & (error_voigt > 0.0)) | (
            (raw_rate < -self.max_strain_rate) & (error_voigt < 0.0)
        )
        next_integral = jnp.where(
            self.stress_mask & ~saturated_pushing,
            trial_integral,
            curr_state.integral_error_voigt,
        )

        d_obj = _voigt6_to_tensor3(clamped_rate)
        d_lab = rotation @ d_obj @ rotation.T
        h_next_col = (jnp.eye(3, dtype=dtype) + dt * d_lab) @ h_col
        match self.basis:
            case "columns":
                h_next = h_next_col
            case "rows":
                h_next = h_next_col.T
            case _:
                assert_never(self.basis)
        det_next = _cell_determinant(h_next_col)

        next_state = Peri3dStressControllerState(
            integral_error_voigt=next_integral,
            step_count=curr_state.step_count + jnp.asarray(1, dtype=jnp.int32),
        )
        successful = (
            polar_ok
            & (dt > 0.0)
            & jnp.all(jnp.isfinite(h_next))
            & jnp.isfinite(det_next)
            & (det_next > 0.0)
        )
        return Peri3dStressControlEvaluation(
            next_cell_matrix=h_next,
            strain_rate_lab=d_lab,
            strain_rate_objective=d_obj,
            rotation_matrix=rotation,
            objective_stress_voigt=sigma_voigt,
            stress_error_voigt=error_voigt,
            next_state=next_state,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Alpha-Shape Flexible Membrane Confinement (Native meshcore.delaunay_3d)
# ---------------------------------------------------------------------------


def _tetrahedron_circumradii(points: np.ndarray, tetrahedra: np.ndarray, /) -> np.ndarray:
    """Exact circumradii for 3-D tetrahedra ``(T, 4)``."""
    p0 = points[tetrahedra[:, 0]]
    a = points[tetrahedra[:, 1]] - p0
    b = points[tetrahedra[:, 2]] - p0
    c = points[tetrahedra[:, 3]] - p0
    cross_bc = np.cross(b, c)
    cross_ca = np.cross(c, a)
    cross_ab = np.cross(a, b)
    det6 = np.sum(a * cross_bc, axis=-1)
    a_sq = np.sum(a * a, axis=-1, keepdims=True)
    b_sq = np.sum(b * b, axis=-1, keepdims=True)
    c_sq = np.sum(c * c, axis=-1, keepdims=True)
    numerator = a_sq * cross_bc + b_sq * cross_ca + c_sq * cross_ab
    valid = np.abs(det6) > 1.0e-30
    safe_det = np.where(valid, 2.0 * det6, 1.0)
    radii = np.linalg.norm(numerator, axis=-1) / np.abs(safe_det)
    return np.where(valid, radii, np.inf)


def _extract_alpha_boundary_triangles(
    points: np.ndarray, kept_tetrahedra: np.ndarray, /
) -> np.ndarray:
    """Extract outward-oriented boundary triangles belonging to exactly one kept tet."""
    if kept_tetrahedra.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.int32)
    p0 = points[kept_tetrahedra[:, 0]]
    orient = np.sum(
        (points[kept_tetrahedra[:, 1]] - p0)
        * np.cross(
            points[kept_tetrahedra[:, 2]] - p0, points[kept_tetrahedra[:, 3]] - p0
        ),
        axis=-1,
    )
    oriented = kept_tetrahedra.copy()
    flip = orient < 0.0
    if np.any(flip):
        oriented[flip, 2], oriented[flip, 3] = (
            oriented[flip, 3].copy(),
            oriented[flip, 2].copy(),
        )
    # Four outward faces of positively oriented (v0, v1, v2, v3).
    face_specs = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))
    face_map: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    counts: dict[tuple[int, int, int], int] = {}
    for tet in oriented:
        for i0, i1, i2 in face_specs:
            tri = (int(tet[i0]), int(tet[i1]), int(tet[i2]))
            a, b, c = sorted(tri)
            key = (a, b, c)
            counts[key] = counts.get(key, 0) + 1
            face_map[key] = tri
    boundary = [face_map[key] for key in sorted(counts) if counts[key] == 1]
    if not boundary:
        return np.zeros((0, 3), dtype=np.int32)
    return np.asarray(boundary, dtype=np.int32)


@final
class AlphaShapeMembraneEvaluation(StrictModule):
    """Host-built flexible membrane surface triangles and confining grain forces."""

    particle_forces: Array
    boundary_triangles: Array
    outward_normals: Array
    triangle_areas: Array
    surface_particle_mask: Array
    enclosed_volume: Array
    net_force_residual: Array
    kept_tetrahedra_count: int = eqx.field(static=True)
    successful: Array


@final
class AlphaShapeMembraneConfinementPlan(StrictModule, NonTrainableState):
    """Host-side alpha-shape flexible membrane confinement using ``meshcore.delaunay_3d``.

    Triangulates particle centers in 3-D, keeps tetrahedra with circumradius
    ``R_circ < alpha``, extracts the oriented closed boundary surface, and applies
    exact hydrostatic fluid pressure ``F_i = (1/3) sum (-p_conf A_tri n_outward)``
    to surface grains without rigid-wall artifacts.
    """

    alpha: float = eqx.field(static=True)
    confining_pressure: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        alpha: float,
        confining_pressure: float,
        *,
        plan_id: str | None = None,
    ) -> None:
        alpha_ = float(alpha)
        pressure = float(confining_pressure)
        if np.isnan(alpha_) or alpha_ <= 0.0:
            raise ValueError("alpha must be positive (or +inf for the convex hull).")
        if not np.isfinite(pressure) or pressure < 0.0:
            raise ValueError("confining_pressure must be finite and nonnegative.")
        generated = canonical_fingerprint(
            {
                "kind": "alpha-shape-membrane-confinement",
                "alpha": None if np.isinf(alpha_) else alpha_,
                "confining_pressure": pressure,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.alpha = alpha_
        self.confining_pressure = pressure
        self.plan_id = identifier

    def evaluate(
        self,
        positions: ArrayLike,
        /,
        *,
        confining_pressure: float | None = None,
    ) -> AlphaShapeMembraneEvaluation:
        pts = np.asarray(positions, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 4:
            raise ValueError(
                "AlphaShapeMembraneConfinementPlan requires (N >= 4, 3) points."
            )
        if np.any(~np.isfinite(pts)):
            raise ValueError("Membrane particle positions must be finite.")
        p_conf = (
            self.confining_pressure
            if confining_pressure is None
            else float(confining_pressure)
        )
        if not np.isfinite(p_conf) or p_conf < 0.0:
            raise ValueError("confining_pressure must be finite and nonnegative.")

        tetrahedra, _ = delaunay_3d(pts, parallelism=exact_kernel_parallelism())
        circumradii = _tetrahedron_circumradii(pts, tetrahedra)
        kept = tetrahedra[circumradii < self.alpha]
        triangles = _extract_alpha_boundary_triangles(pts, kept)

        n_pts = pts.shape[0]
        forces = np.zeros((n_pts, 3), dtype=np.float64)
        surface_mask = np.zeros((n_pts,), dtype=np.bool_)
        if triangles.shape[0] == 0:
            return AlphaShapeMembraneEvaluation(
                particle_forces=jnp.asarray(forces),
                boundary_triangles=jnp.asarray(triangles),
                outward_normals=jnp.zeros((0, 3), dtype=jnp.float64),
                triangle_areas=jnp.zeros((0,), dtype=jnp.float64),
                surface_particle_mask=jnp.asarray(surface_mask),
                enclosed_volume=jnp.zeros((), dtype=jnp.float64),
                net_force_residual=jnp.zeros((3,), dtype=jnp.float64),
                kept_tetrahedra_count=kept.shape[0],
                successful=jnp.asarray(False),
            )

        v0 = pts[triangles[:, 0]]
        v1 = pts[triangles[:, 1]]
        v2 = pts[triangles[:, 2]]
        area_vectors = 0.5 * np.cross(v1 - v0, v2 - v0)
        areas = np.linalg.norm(area_vectors, axis=-1)
        safe_areas = np.where(areas > 0.0, areas, 1.0)
        normals = area_vectors / safe_areas[:, None]
        tri_forces = -p_conf * area_vectors
        nodal_share = tri_forces / 3.0
        for corner in range(3):
            np.add.at(forces, triangles[:, corner], nodal_share)
            surface_mask[triangles[:, corner]] = True

        # Divergence theorem exact enclosed volume: (1/6) sum v0 . (v1 x v2).
        volume = float(np.sum(np.sum(v0 * np.cross(v1, v2), axis=-1)) / 6.0)
        net_residual = np.sum(forces, axis=0)
        scale = max(p_conf * float(np.sum(areas)), 1.0)
        balanced = float(np.linalg.norm(net_residual)) <= 1.0e-11 * scale
        successful = (
            kept.shape[0] > 0
            and volume > 0.0
            and bool(np.all(np.isfinite(forces)))
            and balanced
        )
        return AlphaShapeMembraneEvaluation(
            particle_forces=jnp.asarray(forces),
            boundary_triangles=jnp.asarray(triangles),
            outward_normals=jnp.asarray(normals),
            triangle_areas=jnp.asarray(areas),
            surface_particle_mask=jnp.asarray(surface_mask),
            enclosed_volume=jnp.asarray(volume, dtype=jnp.float64),
            net_force_residual=jnp.asarray(net_residual),
            kept_tetrahedra_count=kept.shape[0],
            successful=jnp.asarray(successful),
        )


__all__ = [
    "AlphaShapeMembraneConfinementPlan",
    "AlphaShapeMembraneEvaluation",
    "DEMBulkStress",
    "DEMBulkStressFrame",
    "DEMBulkStressPlan",
    "DEMPeriodicCellControlPlan",
    "DEMPeriodicCellState",
    "DEMPeriodicCellUpdate",
    "Peri3dStressControlEvaluation",
    "Peri3dStressControllerPlan",
    "Peri3dStressControllerState",
    "PeriodicCellBasisLayout",
    "PeriodicCellFlipResult",
    "PeriodicNeighborhoodEnvelope",
    "PeriodicNeighborhoodEnvelopeEvidence",
    "dem_bulk_stress",
    "flip_periodic_cell",
]
