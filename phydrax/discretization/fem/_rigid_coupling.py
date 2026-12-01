#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._admissibility import domain_guard
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked, parse


if TYPE_CHECKING:
    from ..particle._articulated_mass import PreparedArticulatedMass
    from ..particle._reduced_articulation import (
        ArticulationDualityEvidence,
        PreparedReducedArticulation,
    )
    from ..particle._rigid_body import (
        PreparedRigidBodySet,
        RigidBodyKinematics,
        RigidBodyLoad,
    )
from ...linalg import (
    ArraySpace,
    BlockSpace,
    FunctionLinearOperator,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ._point_interpolation import PreparedFiniteElementPointInterpolation


class AttachmentRankEvidence(StrictModule, NonTrainableState):
    row_count: int = eqx.field(static=True)
    coordinate_count: int = eqx.field(static=True)
    numerical_rank: int = eqx.field(static=True)
    smallest_singular_value: float = eqx.field(static=True)
    rank_tolerance: float = eqx.field(static=True)
    full_row_rank: bool = eqx.field(static=True)


class RigidDeformableAttachmentEvaluation(StrictModule):
    deformable_points: Array
    rigid_points: Array
    body_levers: Array
    residual: Array
    maximum_residual: Array
    finite: Array


class RigidDeformableKKTLinearization(StrictModule, NonTrainableState):
    interpolation: PreparedFiniteElementPointInterpolation
    bodies: PreparedRigidBodySet
    body_indices: Array
    body_levers: Array
    operator_id: str = eqx.field(static=True)

    def constraint_action(
        self,
        deformable_increment: ArrayLike,
        body_translation_increment: ArrayLike,
        body_rotation_increment: ArrayLike,
        /,
    ) -> Array:
        translation = jnp.asarray(body_translation_increment)
        rotation = jnp.asarray(body_rotation_increment)
        expected = (self.bodies.capacity, 3)
        if translation.shape != expected or rotation.shape != expected:
            raise ValueError("Rigid KKT increments must have body-capacity 3-D shape.")
        deformable = self.interpolation.interpolate(deformable_increment)
        rotational = jnp.cross(self.body_levers, rotation[self.body_indices])
        return deformable - translation[self.body_indices] + rotational

    def transpose_action(
        self,
        multiplier: ArrayLike,
        /,
    ) -> tuple[Array, RigidBodyLoad]:
        from ..particle._rigid_body import RigidBodyLoad

        value = jnp.asarray(multiplier, dtype=self.body_levers.dtype)
        if value.shape != self.body_levers.shape:
            raise ValueError("Attachment multiplier shape is invalid.")
        deformable = self.interpolation.transpose_scatter(value)
        force = (
            jnp.zeros((self.bodies.capacity, 3), dtype=value.dtype)
            .at[self.body_indices]
            .add(-value)
        )
        torque = (
            jnp.zeros_like(force)
            .at[self.body_indices]
            .add(jnp.cross(self.body_levers, -value))
        )
        return deformable, RigidBodyLoad(force, torque)

    def as_linear_operator(self, /) -> FunctionLinearOperator:
        dtype = self.interpolation.field_space.dtype
        rigid_space = ArraySpace((self.bodies.capacity, 3), dtype=dtype)
        source = BlockSpace(
            (self.interpolation.field_space, rigid_space, rigid_space),
            names=("deformable", "rigid_translation", "rigid_rotation"),
        )
        target = ArraySpace(self.body_levers.shape, dtype=dtype)

        def transpose(multiplier: ArrayLike) -> tuple[Array, Array, Array]:
            deformable, rigid = self.transpose_action(multiplier)
            return deformable, rigid.force, rigid.torque

        return FunctionLinearOperator(
            lambda increment: self.constraint_action(*increment),
            source=source,
            target=target,
            transpose_action=transpose,
            operator_id=self.operator_id,
        )

    def duality_residual(
        self,
        deformable_increment: ArrayLike,
        body_translation_increment: ArrayLike,
        body_rotation_increment: ArrayLike,
        multiplier: ArrayLike,
        /,
    ) -> Array:
        constraint = self.constraint_action(
            deformable_increment,
            body_translation_increment,
            body_rotation_increment,
        )
        deformable_load, rigid_load = self.transpose_action(multiplier)
        left = jnp.sum(constraint * jnp.asarray(multiplier))
        right = (
            jnp.sum(jnp.asarray(deformable_increment) * deformable_load)
            + jnp.sum(jnp.asarray(body_translation_increment) * rigid_load.force)
            + jnp.sum(jnp.asarray(body_rotation_increment) * rigid_load.torque)
        )
        return left - right


class AttachmentActionReactionCertificate(StrictModule):
    deformable_resultant: Array
    rigid_resultant: Array
    force_balance: Array
    deformable_moment: Array
    rigid_moment: Array
    moment_balance: Array
    interpolation_duality_residual: Array
    maximum_force_defect: Array
    maximum_moment_defect: Array
    finite: Array
    valid: Array


class RigidDeformableKKTPayload(StrictModule):
    constraint_residual: Array
    multiplier: Array
    deformable_load: Array
    rigid_load: RigidBodyLoad
    linearization: RigidDeformableKKTLinearization
    operator: FunctionLinearOperator
    certificate: AttachmentActionReactionCertificate
    finite: Array
    valid: Array


class RigidDeformableAttachmentPlan(StrictModule, NonTrainableState):
    """Fixed FE-to-rigid translational constraints with exact KKT actions."""

    interpolation: PreparedFiniteElementPointInterpolation
    bodies: PreparedRigidBodySet
    body_indices: Array
    local_anchors: Array
    rank: AttachmentRankEvidence
    tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        interpolation: PreparedFiniteElementPointInterpolation,
        bodies: PreparedRigidBodySet,
        body_ids: ArrayLike,
        local_anchors: ArrayLike,
        /,
        *,
        rank_tolerance: float = 1.0e-10,
        tolerance: float = 1.0e-9,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(interpolation, PreparedFiniteElementPointInterpolation):
            raise TypeError("interpolation must be prepared FE point interpolation.")
        from ..particle._rigid_body import PreparedRigidBodySet

        if not isinstance(bodies, PreparedRigidBodySet):
            raise TypeError("bodies must be PreparedRigidBodySet.")
        if interpolation.ambient_dimension != 3 or bodies.ambient_dimension != 3:
            raise ValueError(
                "Rigid-deformable attachments currently require 3-D supports."
            )
        if interpolation.derivative_axis is not None or interpolation.value_shape != (
            interpolation.ambient_dimension,
        ):
            raise ValueError(
                "Rigid coupling requires value interpolation of a nodal vector field "
                "matching mesh dimension."
            )
        identifiers = np.asarray(body_ids)
        anchors = np.asarray(local_anchors)
        count = interpolation.attachment_count
        if (
            identifiers.shape != (count,)
            or not np.issubdtype(identifiers.dtype, np.integer)
            or anchors.shape != (count, 3)
            or np.any(~np.isfinite(anchors))
        ):
            raise ValueError("Attachment body IDs/local anchors have invalid layout.")
        particle_ids = np.asarray(bodies.particles.particle_ids)
        order = np.argsort(particle_ids, kind="stable")
        sorted_ids = particle_ids[order]
        ranks = np.searchsorted(sorted_ids, identifiers)
        safe = np.minimum(ranks, max(sorted_ids.size - 1, 0))
        present = (ranks < sorted_ids.size) & (sorted_ids[safe] == identifiers)
        if not np.all(present):
            raise ValueError("An attachment body ID is absent from rigid-body support.")
        indices = order[ranks].astype(np.int32)
        active = np.asarray(bodies.particles.active_mask, dtype=np.bool_)
        if not np.all(active[indices]):
            raise ValueError("Attachments require active rigid bodies.")
        if np.any(np.asarray(bodies.fixed_mask, dtype=np.bool_)[indices]):
            raise ValueError("KKT attachments require mobile rigid bodies.")
        rank_limit = float(rank_tolerance)
        physical_limit = float(tolerance)
        if (
            not isfinite(rank_limit)
            or rank_limit <= 0.0
            or not isfinite(physical_limit)
            or physical_limit < 0.0
        ):
            raise ValueError("Attachment rank/physical tolerances are invalid.")
        rows = 3 * count
        field_coordinates = interpolation.field_space.size
        rigid_coordinates = 6 * bodies.capacity
        matrix = np.zeros((rows, field_coordinates + rigid_coordinates))
        routes = np.asarray(interpolation.dof_routes)
        weights = np.asarray(interpolation.weights)
        for attachment in range(count):
            row = 3 * attachment
            for local, dof in enumerate(routes[attachment]):
                for component in range(3):
                    matrix[row + component, 3 * int(dof) + component] += weights[
                        attachment, local
                    ]
            body = int(indices[attachment])
            rigid_start = field_coordinates + 6 * body
            matrix[row : row + 3, rigid_start : rigid_start + 3] -= np.eye(3)
            x, y, z = anchors[attachment]
            cross_matrix = np.asarray(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
            matrix[row : row + 3, rigid_start + 3 : rigid_start + 6] += cross_matrix
        singular_values = np.linalg.svd(matrix, compute_uv=False)
        largest = max(float(singular_values[0]), 1.0)
        numerical_rank = int(np.count_nonzero(singular_values > rank_limit * largest))
        smallest = float(singular_values[-1])
        evidence = AttachmentRankEvidence(
            rows,
            matrix.shape[1],
            numerical_rank,
            smallest,
            rank_limit,
            numerical_rank == rows,
        )
        if not evidence.full_row_rank:
            raise ValueError(
                "Rigid-deformable attachment rows are duplicate or rank deficient."
            )
        generated = canonical_fingerprint(
            {
                "kind": "rigid-deformable-attachment-plan",
                "interpolation": interpolation.prepared_id,
                "bodies": bodies.prepared_id,
                "body_indices": array_tree_fingerprint(indices),
                "local_anchors": array_tree_fingerprint(anchors),
                "rank_tolerance": rank_limit.hex(),
                "tolerance": physical_limit.hex(),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty or None.")
        self.interpolation = interpolation
        self.bodies = bodies
        self.body_indices = jnp.asarray(indices)
        self.local_anchors = jnp.asarray(anchors, dtype=interpolation.weights.dtype)
        self.rank = evidence
        self.tolerance = physical_limit
        self.plan_id = identifier

    def evaluate(
        self,
        displacement: ArrayLike,
        kinematics: RigidBodyKinematics,
        /,
    ) -> RigidDeformableAttachmentEvaluation:
        from ..particle._rigid_body import (
            quaternion_rotation_matrix,
            RigidBodyKinematics,
        )

        if not isinstance(kinematics, RigidBodyKinematics):
            raise TypeError("kinematics must be RigidBodyKinematics.")
        expected = (self.bodies.capacity, 3)
        if (
            kinematics.position.shape != expected
            or kinematics.velocity.shape != expected
            or kinematics.orientation.shape != (self.bodies.capacity, 4)
            or kinematics.angular_velocity.shape != expected
        ):
            raise ValueError("Rigid kinematics do not match the attachment body set.")
        rotation = quaternion_rotation_matrix(kinematics.orientation)
        levers = contract("aij,aj->ai", rotation[self.body_indices], self.local_anchors)
        rigid_points = kinematics.position[self.body_indices] + levers
        deformable_points = (
            self.interpolation.reference_positions
            + self.interpolation.interpolate(displacement)
        )
        residual = deformable_points - rigid_points
        maximum = jnp.max(jnp.abs(residual), initial=0.0)
        finite = jnp.all(
            jnp.isfinite(
                jnp.concatenate(
                    (deformable_points, rigid_points, levers, residual), axis=0
                )
            )
        )
        return RigidDeformableAttachmentEvaluation(
            deformable_points,
            rigid_points,
            levers,
            residual,
            maximum,
            finite,
        )

    @checked
    def linearization(
        self,
        evaluation: RigidDeformableAttachmentEvaluation,
        /,
    ) -> RigidDeformableKKTLinearization:
        return RigidDeformableKKTLinearization(
            self.interpolation,
            self.bodies,
            self.body_indices,
            evaluation.body_levers,
            canonical_fingerprint(
                {
                    "kind": "rigid-deformable-kkt-linearization",
                    "plan": self.plan_id,
                }
            ),
        )

    def kkt_payload(
        self,
        displacement: ArrayLike,
        kinematics: RigidBodyKinematics,
        multiplier: ArrayLike,
        /,
    ) -> RigidDeformableKKTPayload:
        evaluation = self.evaluate(displacement, kinematics)
        linearization = self.linearization(evaluation)
        operator = linearization.as_linear_operator()
        value = jnp.asarray(multiplier, dtype=evaluation.residual.dtype)
        if value.shape != evaluation.residual.shape:
            raise ValueError(
                "Attachment multiplier must match constraint residual shape."
            )
        deformable_load, rigid_load = linearization.transpose_action(value)
        deformable_resultant = jnp.sum(deformable_load, axis=0)
        rigid_resultant = jnp.sum(rigid_load.force, axis=0)
        force_balance = deformable_resultant + rigid_resultant
        deformed_dofs = self.interpolation.deformed_dof_positions(displacement)
        deformable_moment = jnp.sum(jnp.cross(deformed_dofs, deformable_load), axis=0)
        rigid_moment = jnp.sum(
            jnp.cross(kinematics.position, rigid_load.force) + rigid_load.torque,
            axis=0,
        )
        moment_balance = deformable_moment + rigid_moment
        duality = self.interpolation.duality_evidence(displacement, value)
        maximum_force = jnp.max(jnp.abs(force_balance), initial=0.0)
        maximum_moment = jnp.max(jnp.abs(moment_balance), initial=0.0)
        finite = evaluation.finite & jnp.all(
            jnp.isfinite(
                jnp.concatenate(
                    (
                        deformable_load,
                        rigid_load.force,
                        rigid_load.torque,
                        force_balance[None, :],
                        moment_balance[None, :],
                    ),
                    axis=0,
                )
            )
        )
        certificate_valid = (
            finite
            & duality.valid
            & (maximum_force <= self.tolerance)
            & (maximum_moment <= self.tolerance)
        )
        valid = certificate_valid & (evaluation.maximum_residual <= self.tolerance)
        certificate = AttachmentActionReactionCertificate(
            deformable_resultant,
            rigid_resultant,
            force_balance,
            deformable_moment,
            rigid_moment,
            moment_balance,
            duality.residual,
            maximum_force,
            maximum_moment,
            finite,
            certificate_valid,
        )
        return RigidDeformableKKTPayload(
            evaluation.residual,
            value,
            deformable_load,
            rigid_load,
            linearization,
            operator,
            certificate,
            finite,
            valid,
        )


type DeformableAttachmentAnchorKind = Literal[
    "world",
    "rigid-body",
    "articulation-link",
    "vertex",
    "triangle-barycentric",
    "tetrahedron-barycentric",
]

_SOLVE3_ATTACHMENT = SmallLinearSolvePlan(3)


def _skew3(vectors: Array, /) -> Array:
    """Return batch of 3x3 skew-symmetric cross-product matrices ``[v]_x``."""
    x = vectors[..., 0]
    y = vectors[..., 1]
    z = vectors[..., 2]
    zero = jnp.zeros_like(x)
    return jnp.stack(
        (zero, -z, y, z, zero, -x, -y, x, zero),
        axis=-1,
    ).reshape(vectors.shape[:-1] + (3, 3))


def _validate_coordinates_3d_host(value: ArrayLike, name: str, /) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[1:] != (3,) or raw.shape[0] < 1:
        raise ValueError(f"{name} must have shape (attachment_count, 3) and be nonempty.")
    if not np.issubdtype(raw.dtype, np.floating):
        raise TypeError(f"{name} must contain real floating-point coordinates.")
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite coordinates.")
    return arr


def _validate_int_ids_1d_host(
    value: ArrayLike, expected_count: int | None, name: str, /
) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1 or raw.shape[0] < 1:
        raise ValueError(f"{name} must be a nonempty 1-D integer array.")
    if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"{name} must contain integer indices or IDs.")
    if expected_count is not None and raw.shape[0] != expected_count:
        raise ValueError(f"{name} must have length {expected_count}.")
    arr = np.asarray(raw, dtype=np.int64)
    if np.any(arr < 0):
        raise ValueError(f"{name} must be nonnegative.")
    return arr


def _validate_barycentric_host(
    barycentric: ArrayLike, count: int, width: int, name: str, /
) -> np.ndarray:
    raw = np.asarray(barycentric)
    if raw.shape != (count, width):
        raise ValueError(f"{name} must have shape {(count, width)}.")
    if not np.issubdtype(raw.dtype, np.floating):
        raise TypeError(f"{name} must contain real floating-point barycentric weights.")
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite barycentric weights.")
    if np.any(np.abs(np.sum(arr, axis=1) - 1.0) > 1.0e-5):
        raise ValueError(f"{name} rows must sum to 1 within 1e-5.")
    return arr


@final
class DeformableAttachmentAnchorSpec(StrictModule, NonTrainableState):
    """Unified endpoint specification for one side of a deformable attachment."""

    kind: DeformableAttachmentAnchorKind = eqx.field(static=True)
    attachment_count: int = eqx.field(static=True)
    vertex_count: int = eqx.field(static=True)
    body_ids: Array
    local_coordinates: Array
    element_indices: Array
    vertex_indices: Array
    barycentric_weights: Array
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind: DeformableAttachmentAnchorKind,
        /,
        *,
        attachment_count: int,
        vertex_count: int,
        body_ids: ArrayLike,
        local_coordinates: ArrayLike,
        element_indices: ArrayLike,
        vertex_indices: ArrayLike,
        barycentric_weights: ArrayLike,
        dtype: np.dtype = np.dtype(np.float64),
    ) -> None:
        parsed = parse(kind, DeformableAttachmentAnchorKind, "kind")
        if (
            isinstance(attachment_count, bool)
            or not isinstance(attachment_count, int)
            or attachment_count < 1
        ):
            raise ValueError("attachment_count must be a positive integer.")
        if (
            isinstance(vertex_count, bool)
            or not isinstance(vertex_count, int)
            or vertex_count < 0
        ):
            raise ValueError("vertex_count must be a nonnegative integer.")
        b_ids = np.asarray(body_ids, dtype=np.int64)
        l_coords = np.asarray(local_coordinates, dtype=np.float64)
        e_idx = np.asarray(element_indices, dtype=np.int32)
        v_idx = np.asarray(vertex_indices, dtype=np.int32)
        b_wts = np.asarray(barycentric_weights, dtype=np.float64)
        jax_dtype = jnp.float64 if dtype == np.float64 else jnp.float32

        self.kind = parsed
        self.attachment_count = attachment_count
        self.vertex_count = vertex_count
        self.body_ids = jnp.asarray(b_ids, dtype=jnp.int64)
        self.local_coordinates = jnp.asarray(l_coords, dtype=jax_dtype)
        self.element_indices = jnp.asarray(e_idx, dtype=jnp.int32)
        self.vertex_indices = jnp.asarray(v_idx, dtype=jnp.int32)
        self.barycentric_weights = jnp.asarray(b_wts, dtype=jax_dtype)
        self.spec_id = canonical_fingerprint(
            {
                "kind": "deformable-attachment-anchor-spec",
                "anchor_kind": parsed,
                "attachment_count": self.attachment_count,
                "vertex_count": self.vertex_count,
                "body_ids": array_tree_fingerprint(b_ids),
                "local_coordinates": array_tree_fingerprint(l_coords),
                "element_indices": array_tree_fingerprint(e_idx),
                "vertex_indices": array_tree_fingerprint(v_idx),
                "barycentric_weights": array_tree_fingerprint(b_wts),
            }
        )

    @classmethod
    def world(cls, world_positions: ArrayLike, /) -> DeformableAttachmentAnchorSpec:
        """Create fixed world-space anchor points."""
        coords = _validate_coordinates_3d_host(world_positions, "world_positions")
        count = coords.shape[0]
        raw_dtype = np.asarray(world_positions).dtype
        return cls(
            "world",
            attachment_count=count,
            vertex_count=0,
            body_ids=np.zeros((count,), dtype=np.int64),
            local_coordinates=coords,
            element_indices=np.zeros((count,), dtype=np.int32),
            vertex_indices=np.zeros((count, 4), dtype=np.int32),
            barycentric_weights=np.zeros((count, 4), dtype=np.float64),
            dtype=raw_dtype,
        )

    @classmethod
    def rigid_body(
        cls, body_ids: ArrayLike, local_anchors: ArrayLike, /
    ) -> DeformableAttachmentAnchorSpec:
        """Create rigid-body COM-local anchor points."""
        coords = _validate_coordinates_3d_host(local_anchors, "local_anchors")
        count = coords.shape[0]
        ids = _validate_int_ids_1d_host(body_ids, count, "body_ids")
        raw_dtype = np.asarray(local_anchors).dtype
        return cls(
            "rigid-body",
            attachment_count=count,
            vertex_count=0,
            body_ids=ids,
            local_coordinates=coords,
            element_indices=np.zeros((count,), dtype=np.int32),
            vertex_indices=np.zeros((count, 4), dtype=np.int32),
            barycentric_weights=np.zeros((count, 4), dtype=np.float64),
            dtype=raw_dtype,
        )

    @classmethod
    def articulation_link(
        cls, link_body_ids: ArrayLike, local_anchors: ArrayLike, /
    ) -> DeformableAttachmentAnchorSpec:
        """Create reduced-articulation link COM-local anchor points."""
        coords = _validate_coordinates_3d_host(local_anchors, "local_anchors")
        count = coords.shape[0]
        ids = _validate_int_ids_1d_host(link_body_ids, count, "link_body_ids")
        raw_dtype = np.asarray(local_anchors).dtype
        return cls(
            "articulation-link",
            attachment_count=count,
            vertex_count=0,
            body_ids=ids,
            local_coordinates=coords,
            element_indices=np.zeros((count,), dtype=np.int32),
            vertex_indices=np.zeros((count, 4), dtype=np.int32),
            barycentric_weights=np.zeros((count, 4), dtype=np.float64),
            dtype=raw_dtype,
        )

    @classmethod
    def vertex(
        cls, vertex_indices: ArrayLike, /, *, vertex_count: int
    ) -> DeformableAttachmentAnchorSpec:
        """Create deformable nodal-vertex anchor points."""
        if (
            isinstance(vertex_count, bool)
            or not isinstance(vertex_count, int)
            or vertex_count < 1
        ):
            raise ValueError("vertex_count must be a positive integer.")
        v_ids = _validate_int_ids_1d_host(vertex_indices, None, "vertex_indices")
        if np.any(v_ids >= vertex_count):
            raise ValueError("vertex_indices exceed vertex_count.")
        count = v_ids.shape[0]
        slots = np.zeros((count, 4), dtype=np.int32)
        slots[:, 0] = v_ids.astype(np.int32)
        weights = np.zeros((count, 4), dtype=np.float64)
        weights[:, 0] = 1.0
        return cls(
            "vertex",
            attachment_count=count,
            vertex_count=vertex_count,
            body_ids=np.zeros((count,), dtype=np.int64),
            local_coordinates=np.zeros((count, 3), dtype=np.float64),
            element_indices=v_ids.astype(np.int32),
            vertex_indices=slots,
            barycentric_weights=weights,
        )

    @classmethod
    def triangle_barycentric(
        cls,
        triangle_indices: ArrayLike,
        barycentric: ArrayLike,
        triangles: ArrayLike,
        /,
        *,
        vertex_count: int,
    ) -> DeformableAttachmentAnchorSpec:
        """Create deformable triangle-barycentric anchor points."""
        if (
            isinstance(vertex_count, bool)
            or not isinstance(vertex_count, int)
            or vertex_count < 1
        ):
            raise ValueError("vertex_count must be a positive integer.")
        tris = np.asarray(triangles)
        if (
            tris.ndim != 2
            or tris.shape[1:] != (3,)
            or tris.shape[0] < 1
            or np.issubdtype(tris.dtype, np.bool_)
            or not np.issubdtype(tris.dtype, np.integer)
        ):
            raise ValueError("triangles must be a nonempty integer (F, 3) array.")
        tri_arr = np.asarray(tris, dtype=np.int32)
        if np.any(tri_arr < 0) or np.any(tri_arr >= vertex_count):
            raise ValueError("triangles contain out-of-range vertex indices.")
        t_ids = _validate_int_ids_1d_host(triangle_indices, None, "triangle_indices")
        if np.any(t_ids >= tri_arr.shape[0]):
            raise ValueError("triangle_indices exceed triangle count.")
        count = t_ids.shape[0]
        bary = _validate_barycentric_host(barycentric, count, 3, "barycentric")
        slots = np.zeros((count, 4), dtype=np.int32)
        slots[:, :3] = tri_arr[t_ids]
        weights = np.zeros((count, 4), dtype=np.float64)
        weights[:, :3] = bary
        return cls(
            "triangle-barycentric",
            attachment_count=count,
            vertex_count=vertex_count,
            body_ids=np.zeros((count,), dtype=np.int64),
            local_coordinates=np.zeros((count, 3), dtype=np.float64),
            element_indices=t_ids.astype(np.int32),
            vertex_indices=slots,
            barycentric_weights=weights,
            dtype=np.asarray(barycentric).dtype,
        )

    @classmethod
    def tetrahedron_barycentric(
        cls,
        tetrahedron_indices: ArrayLike,
        barycentric: ArrayLike,
        tetrahedra: ArrayLike,
        /,
        *,
        vertex_count: int,
    ) -> DeformableAttachmentAnchorSpec:
        """Create deformable tetrahedron-barycentric anchor points."""
        if (
            isinstance(vertex_count, bool)
            or not isinstance(vertex_count, int)
            or vertex_count < 1
        ):
            raise ValueError("vertex_count must be a positive integer.")
        tets = np.asarray(tetrahedra)
        if (
            tets.ndim != 2
            or tets.shape[1:] != (4,)
            or tets.shape[0] < 1
            or np.issubdtype(tets.dtype, np.bool_)
            or not np.issubdtype(tets.dtype, np.integer)
        ):
            raise ValueError("tetrahedra must be a nonempty integer (T, 4) array.")
        tet_arr = np.asarray(tets, dtype=np.int32)
        if np.any(tet_arr < 0) or np.any(tet_arr >= vertex_count):
            raise ValueError("tetrahedra contain out-of-range vertex indices.")
        t_ids = _validate_int_ids_1d_host(
            tetrahedron_indices, None, "tetrahedron_indices"
        )
        if np.any(t_ids >= tet_arr.shape[0]):
            raise ValueError("tetrahedron_indices exceed tetrahedron count.")
        count = t_ids.shape[0]
        bary = _validate_barycentric_host(barycentric, count, 4, "barycentric")
        return cls(
            "tetrahedron-barycentric",
            attachment_count=count,
            vertex_count=vertex_count,
            body_ids=np.zeros((count,), dtype=np.int64),
            local_coordinates=np.zeros((count, 3), dtype=np.float64),
            element_indices=t_ids.astype(np.int32),
            vertex_indices=tet_arr[t_ids],
            barycentric_weights=bary,
            dtype=np.asarray(barycentric).dtype,
        )


@final
class UnifiedAttachmentSideState(StrictModule):
    """Runtime kinematic and mass inputs for one side of a unified attachment."""

    positions: Array | None = None
    velocities: Array | None = None
    inverse_masses: Array | None = None
    rigid_kinematics: RigidBodyKinematics | None = None
    articulation_configuration: Array | None = None
    articulation_velocity: Array | None = None
    articulation_mass: PreparedArticulatedMass | None = None


@final
class UnifiedAttachmentSidePullback(StrictModule):
    """Exact dual pullback for one side of a unified attachment."""

    deformable_force: Array | None
    rigid_load: RigidBodyLoad | None
    generalized_effort: Array | None
    articulation_duality: ArticulationDualityEvidence | None
    anchor_positions: Array
    anchor_levers: Array


@final
class UnifiedAttachmentProjectionResult(StrictModule):
    """Bilateral mass-splitting XPBD/TGS attachment projection with action-reaction."""

    constraint_residual: Array
    impulse: Array
    updated_multipliers: Array
    left_position_delta: Array | None
    right_position_delta: Array | None
    left_velocity_delta: Array | None
    right_velocity_delta: Array | None
    left_pullback: UnifiedAttachmentSidePullback
    right_pullback: UnifiedAttachmentSidePullback
    force_balance: Array
    moment_balance: Array
    finite: Array
    valid: Array


@final
class UnifiedAttachmentDualityEvidence(StrictModule):
    """Virtual-work duality and equilibrium certificate for unified attachments."""

    constraint_work: Array
    generalized_work: Array
    residual: Array
    relative_residual: Array
    force_balance: Array
    moment_balance: Array
    finite: Array
    valid: Array
    prepared_id: str = eqx.field(static=True)


@final
class UnifiedDeformableAttachmentPlan(StrictModule, NonTrainableState):
    """Unified bilateral attachment plan across world, rigid, articulated, and deformable anchors."""

    left: DeformableAttachmentAnchorSpec
    right: DeformableAttachmentAnchorSpec
    compliance: Array
    tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        left: DeformableAttachmentAnchorSpec,
        right: DeformableAttachmentAnchorSpec,
        /,
        *,
        compliance: ArrayLike = 0.0,
        tolerance: float = 1.0e-9,
        plan_id: str | None = None,
    ) -> None:
        if left.attachment_count != right.attachment_count:
            raise ValueError(
                "Left and right anchor specs must have identical attachment_count."
            )
        if left.kind == "world" and right.kind == "world":
            raise ValueError(
                "Cannot attach a world anchor directly to another world anchor."
            )
        count = left.attachment_count
        raw_comp = np.asarray(compliance, dtype=np.float64)
        if raw_comp.shape == ():
            comp_arr = np.full((count,), float(raw_comp), dtype=np.float64)
        elif raw_comp.shape == (count,):
            comp_arr = raw_comp
        else:
            raise ValueError(f"compliance must be scalar or have shape ({count},).")
        if np.any(~np.isfinite(comp_arr)) or np.any(comp_arr < 0.0):
            raise ValueError("compliance must be finite and nonnegative.")
        tol = float(tolerance)
        if not isfinite(tol) or tol < 0.0:
            raise ValueError("tolerance must be finite and nonnegative.")

        dtype = jnp.result_type(
            left.local_coordinates.dtype, right.local_coordinates.dtype
        )
        generated = canonical_fingerprint(
            {
                "kind": "unified-deformable-attachment-plan",
                "left": left.spec_id,
                "right": right.spec_id,
                "compliance": array_tree_fingerprint(comp_arr),
                "tolerance": tol.hex(),
            }
        )
        resolved = generated if plan_id is None else str(plan_id)
        if not resolved:
            raise ValueError("plan_id must be nonempty or None.")

        self.left = left
        self.right = right
        self.compliance = jnp.asarray(comp_arr, dtype=dtype)
        self.tolerance = tol
        self.plan_id = resolved

    def prepare(
        self,
        /,
        *,
        left_bodies: PreparedRigidBodySet | None = None,
        right_bodies: PreparedRigidBodySet | None = None,
        left_articulation: PreparedReducedArticulation | None = None,
        right_articulation: PreparedReducedArticulation | None = None,
    ) -> PreparedUnifiedDeformableAttachment:
        """Bind rigid-body and articulation indices and compute mass-splitting counts."""
        return PreparedUnifiedDeformableAttachment(
            self,
            left_bodies=left_bodies,
            right_bodies=right_bodies,
            left_articulation=left_articulation,
            right_articulation=right_articulation,
        )


def _prepare_side_binding_host(
    spec: DeformableAttachmentAnchorSpec,
    bodies: PreparedRigidBodySet | None,
    articulation: PreparedReducedArticulation | None,
    side_name: str,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Resolve body indices, unique active body slots, and mass-splitting ref counts."""
    count = spec.attachment_count
    empty_i32 = np.zeros((0,), dtype=np.int32)
    zeros_m = np.zeros((count,), dtype=np.int32)
    ones_m = np.ones((count,), dtype=np.float64)

    match spec.kind:
        case "world":
            return zeros_m, empty_i32, zeros_m, ones_m, np.ones((1,), dtype=np.float64)
        case "rigid-body":
            from ..particle._rigid_body import PreparedRigidBodySet

            if not isinstance(bodies, PreparedRigidBodySet):
                raise TypeError(
                    f"{side_name}_bodies must be PreparedRigidBodySet for 'rigid-body' anchors."
                )
            if bodies.ambient_dimension != 3:
                raise ValueError("Unified attachments require 3-D rigid bodies.")
            particle_ids = np.asarray(bodies.particles.particle_ids, dtype=np.int64)
            active = np.asarray(bodies.particles.active_mask, dtype=np.bool_)
            id_to_idx = {int(pid): idx for idx, pid in enumerate(particle_ids.tolist())}
            req_ids = np.asarray(spec.body_ids, dtype=np.int64).tolist()
            b_indices = np.empty((count,), dtype=np.int32)
            for i, pid in enumerate(req_ids):
                if pid not in id_to_idx or not active[id_to_idx[pid]]:
                    raise ValueError(
                        f"{side_name} rigid body_id={pid} is absent or inactive."
                    )
                b_indices[i] = id_to_idx[pid]
            unique_b, inv_slots, counts = np.unique(
                b_indices, return_inverse=True, return_counts=True
            )
            ref_counts = counts[inv_slots].astype(np.float64)
            return (
                b_indices,
                unique_b.astype(np.int32),
                inv_slots.astype(np.int32),
                ref_counts,
                np.ones((1,), dtype=np.float64),
            )
        case "articulation-link":
            from ..particle._reduced_articulation import PreparedReducedArticulation

            if not isinstance(articulation, PreparedReducedArticulation):
                raise TypeError(
                    f"{side_name}_articulation must be PreparedReducedArticulation "
                    "for 'articulation-link' anchors."
                )
            req_ids = np.asarray(spec.body_ids, dtype=np.int64).tolist()
            b_indices = np.asarray(
                [articulation._body_index(int(pid)) for pid in req_ids],
                dtype=np.int32,
            )
            unique_b, inv_slots, counts = np.unique(
                b_indices, return_inverse=True, return_counts=True
            )
            ref_counts = counts[inv_slots].astype(np.float64)
            return (
                b_indices,
                unique_b.astype(np.int32),
                inv_slots.astype(np.int32),
                ref_counts,
                np.ones((1,), dtype=np.float64),
            )
        case "vertex" | "triangle-barycentric" | "tetrahedron-barycentric":
            v_slots = np.asarray(spec.vertex_indices, dtype=np.int32)
            b_wts = np.asarray(spec.barycentric_weights, dtype=np.float64)
            v_counts = np.zeros((spec.vertex_count,), dtype=np.float64)
            active_slots = np.abs(b_wts) > 0.0
            if np.any(active_slots):
                np.add.at(v_counts, v_slots[active_slots], 1.0)
            v_counts = np.maximum(v_counts, 1.0)
            return zeros_m, empty_i32, zeros_m, ones_m, v_counts
        case _ as unreachable:
            assert_never(unreachable)


def _eval_side_kinematics_and_mobility(
    spec: DeformableAttachmentAnchorSpec,
    state: UnifiedAttachmentSideState,
    bodies: PreparedRigidBodySet | None,
    articulation: PreparedReducedArticulation | None,
    body_indices: Array,
    unique_body_indices: Array,
    body_unique_slots: Array,
    body_ref_counts: Array,
    vertex_ref_counts: Array,
    dtype: np.dtype,
    /,
) -> tuple[Array, Array, Array, PreparedArticulatedMass | None]:
    """Return ``(anchor_pos (M,3), levers (M,3), mobility (M,3,3), prepared_mass)``."""
    count = spec.attachment_count
    eye3 = jnp.eye(3, dtype=dtype)[None, :, :]
    zero_m3 = jnp.zeros((count, 3), dtype=dtype)

    match spec.kind:
        case "world":
            return (
                spec.local_coordinates.astype(dtype),
                zero_m3,
                jnp.zeros((count, 3, 3), dtype=dtype),
                None,
            )
        case "rigid-body":
            from ..particle._rigid_body import (
                quaternion_rotation_matrix,
                RigidBodyKinematics,
            )

            if bodies is None:
                raise RuntimeError("Prepared rigid-body attachment missing bodies.")
            kin = state.rigid_kinematics
            if not isinstance(kin, RigidBodyKinematics):
                raise TypeError("rigid-body anchor requires state.rigid_kinematics.")
            rot = quaternion_rotation_matrix(kin.orientation).astype(dtype)
            r_b = rot[body_indices]
            levers = contract("aij,aj->ai", r_b, spec.local_coordinates.astype(dtype))
            anchors = kin.position[body_indices].astype(dtype) + levers
            inv_m = bodies.inverse_masses[body_indices].astype(dtype)
            inv_i_local = bodies.inverse_inertia_com[body_indices].astype(dtype)
            inv_i_world = r_b @ inv_i_local @ jnp.swapaxes(r_b, -1, -2)
            skew_r = _skew3(levers)
            k_raw = inv_m[:, None, None] * eye3 - skew_r @ inv_i_world @ skew_r
            return (
                anchors,
                levers,
                body_ref_counts.astype(dtype)[:, None, None] * k_raw,
                None,
            )
        case "articulation-link":
            from ..particle._articulated_mass import (
                extract_active_body_mobility,
                prepare_articulated_mass,
            )
            from ..particle._rigid_body import quaternion_rotation_matrix

            if articulation is None:
                raise RuntimeError(
                    "Prepared articulation-link attachment missing articulation."
                )
            if state.articulation_configuration is None:
                raise ValueError(
                    "articulation-link anchor requires state.articulation_configuration."
                )
            q = jnp.asarray(state.articulation_configuration, dtype=dtype)
            qdot = (
                jnp.zeros((articulation.nv,), dtype=dtype)
                if state.articulation_velocity is None
                else jnp.asarray(state.articulation_velocity, dtype=dtype)
            )
            art_kin = articulation.forward_kinematics(q, qdot)
            rot = quaternion_rotation_matrix(art_kin.bodies.orientation).astype(dtype)
            r_b = rot[body_indices]
            levers = contract("aij,aj->ai", r_b, spec.local_coordinates.astype(dtype))
            anchors = art_kin.bodies.position[body_indices].astype(dtype) + levers
            prep_mass = (
                prepare_articulated_mass(articulation, q)
                if state.articulation_mass is None
                else state.articulation_mass
            )
            mob_res = extract_active_body_mobility(
                prep_mass, articulation, q, unique_body_indices
            )
            b_link = mob_res.diagonal_mobility[body_unique_slots].astype(dtype)
            g_mat = jnp.concatenate(
                (jnp.broadcast_to(eye3, (count, 3, 3)), -_skew3(levers)), axis=-1
            )
            k_raw = g_mat @ b_link @ jnp.swapaxes(g_mat, -1, -2)
            return (
                anchors,
                levers,
                body_ref_counts.astype(dtype)[:, None, None] * k_raw,
                prep_mass,
            )
        case "vertex" | "triangle-barycentric" | "tetrahedron-barycentric":
            if state.positions is None:
                raise ValueError(f"{spec.kind!r} anchor requires state.positions.")
            pos = jnp.asarray(state.positions, dtype=dtype)
            if pos.shape != (spec.vertex_count, 3):
                raise ValueError(
                    f"Deformable positions must have shape {(spec.vertex_count, 3)}."
                )
            v_idx = spec.vertex_indices
            wts = spec.barycentric_weights.astype(dtype)
            anchors = jnp.sum(wts[:, :, None] * pos[v_idx], axis=1)
            if state.inverse_masses is None:
                mobility = jnp.zeros((count, 3, 3), dtype=dtype)
            else:
                inv_m = jnp.asarray(state.inverse_masses, dtype=dtype)
                if inv_m.shape != (spec.vertex_count,):
                    raise ValueError(
                        f"Deformable inverse_masses must have shape {(spec.vertex_count,)}."
                    )
                w_split = vertex_ref_counts.astype(dtype)[v_idx] * inv_m[v_idx]
                w_eff = jnp.sum((wts * wts) * w_split, axis=1)
                mobility = w_eff[:, None, None] * eye3
            return anchors, zero_m3, mobility, None
        case _ as unreachable:
            assert_never(unreachable)


def _pullback_side_forces(
    spec: DeformableAttachmentAnchorSpec,
    state: UnifiedAttachmentSideState,
    bodies: PreparedRigidBodySet | None,
    articulation: PreparedReducedArticulation | None,
    body_indices: Array,
    anchor_positions: Array,
    anchor_levers: Array,
    forces: Array,
    /,
) -> UnifiedAttachmentSidePullback:
    """Apply exact transpose pullback of Cartesian forces/impulses on one anchor side."""
    dtype = forces.dtype
    match spec.kind:
        case "world":
            return UnifiedAttachmentSidePullback(
                deformable_force=None,
                rigid_load=None,
                generalized_effort=None,
                articulation_duality=None,
                anchor_positions=anchor_positions,
                anchor_levers=anchor_levers,
            )
        case "rigid-body":
            from ..particle._rigid_body import RigidBodyLoad

            if bodies is None:
                raise RuntimeError("Prepared rigid-body attachment missing bodies.")
            f_body = (
                jnp.zeros((bodies.capacity, 3), dtype=dtype).at[body_indices].add(forces)
            )
            t_body = (
                jnp.zeros((bodies.capacity, 3), dtype=dtype)
                .at[body_indices]
                .add(jnp.cross(anchor_levers, forces))
            )
            return UnifiedAttachmentSidePullback(
                deformable_force=None,
                rigid_load=RigidBodyLoad(f_body, t_body),
                generalized_effort=None,
                articulation_duality=None,
                anchor_positions=anchor_positions,
                anchor_levers=anchor_levers,
            )
        case "articulation-link":
            from ..particle._rigid_body import RigidBodyLoad

            if articulation is None or state.articulation_configuration is None:
                raise RuntimeError(
                    "Prepared articulation-link pullback requires articulation and q."
                )
            capacity = articulation.graph.bodies.capacity
            f_body = jnp.zeros((capacity, 3), dtype=dtype).at[body_indices].add(forces)
            t_body = (
                jnp.zeros((capacity, 3), dtype=dtype)
                .at[body_indices]
                .add(jnp.cross(anchor_levers, forces))
            )
            body_load = RigidBodyLoad(f_body, t_body)
            q = jnp.asarray(state.articulation_configuration, dtype=dtype)
            qdot = (
                jnp.zeros((articulation.nv,), dtype=dtype)
                if state.articulation_velocity is None
                else jnp.asarray(state.articulation_velocity, dtype=dtype)
            )
            gen_effort, duality = articulation.body_load_pullback(q, body_load, qdot)
            return UnifiedAttachmentSidePullback(
                deformable_force=None,
                rigid_load=body_load,
                generalized_effort=gen_effort,
                articulation_duality=duality,
                anchor_positions=anchor_positions,
                anchor_levers=anchor_levers,
            )
        case "vertex" | "triangle-barycentric" | "tetrahedron-barycentric":
            wts = spec.barycentric_weights.astype(dtype)
            contrib = wts[:, :, None] * forces[:, None, :]
            nodal = jnp.zeros((spec.vertex_count, 3), dtype=dtype)
            for corner in range(4):
                nodal = nodal.at[spec.vertex_indices[:, corner]].add(
                    contrib[:, corner, :]
                )
            return UnifiedAttachmentSidePullback(
                deformable_force=nodal,
                rigid_load=None,
                generalized_effort=None,
                articulation_duality=None,
                anchor_positions=anchor_positions,
                anchor_levers=anchor_levers,
            )
        case _ as unreachable:
            assert_never(unreachable)


def _side_kinematic_deltas(
    spec: DeformableAttachmentAnchorSpec,
    state: UnifiedAttachmentSideState,
    pullback: UnifiedAttachmentSidePullback,
    bodies: PreparedRigidBodySet | None,
    articulation: PreparedReducedArticulation | None,
    prep_mass: PreparedArticulatedMass | None,
    dt: Array,
    /,
) -> tuple[Array | None, Array | None]:
    """Compute ``(position_delta, velocity_delta)`` from pulled-back XPBD impulses."""
    dtype = dt.dtype
    inv_dt = jnp.asarray(1.0, dtype=dtype) / dt
    match spec.kind:
        case "world":
            return None, None
        case "rigid-body":
            from ..particle._rigid_body import quaternion_rotation_matrix

            if (
                bodies is None
                or state.rigid_kinematics is None
                or pullback.rigid_load is None
            ):
                return None, None
            rot = quaternion_rotation_matrix(state.rigid_kinematics.orientation).astype(
                dtype
            )
            inv_m = bodies.inverse_masses.astype(dtype)
            inv_i_w = (
                rot @ bodies.inverse_inertia_com.astype(dtype) @ jnp.swapaxes(rot, -1, -2)
            )
            dv_lin = inv_m[:, None] * pullback.rigid_load.force * inv_dt
            dv_ang = contract("bij,bj->bi", inv_i_w, pullback.rigid_load.torque) * inv_dt
            return None, jnp.concatenate((dv_lin, dv_ang), axis=-1)
        case "articulation-link":
            if (
                articulation is None
                or prep_mass is None
                or state.articulation_configuration is None
                or pullback.generalized_effort is None
            ):
                return None, None
            q = jnp.asarray(state.articulation_configuration, dtype=dtype)
            solved = prep_mass.apply_inverse(
                articulation, q, pullback.generalized_effort * inv_dt
            )
            return None, solved.value
        case "vertex" | "triangle-barycentric" | "tetrahedron-barycentric":
            if pullback.deformable_force is None or state.inverse_masses is None:
                return None, None
            inv_m = jnp.asarray(state.inverse_masses, dtype=dtype)
            dp = inv_m[:, None] * pullback.deformable_force
            return dp, dp * inv_dt
        case _ as unreachable:
            assert_never(unreachable)


def _side_virtual_displacement_and_work(
    spec: DeformableAttachmentAnchorSpec,
    state: UnifiedAttachmentSideState,
    pullback: UnifiedAttachmentSidePullback,
    bodies: PreparedRigidBodySet | None,
    articulation: PreparedReducedArticulation | None,
    body_indices: Array,
    variation: ArrayLike | None,
    dtype: np.dtype,
    /,
) -> tuple[Array, Array]:
    """Return ``(anchor_variation (M,3), generalized_virtual_work scalar)``."""
    count = spec.attachment_count
    zero = jnp.asarray(0.0, dtype=dtype)
    zero_m3 = jnp.zeros((count, 3), dtype=dtype)
    match spec.kind:
        case "world":
            return zero_m3, zero
        case "rigid-body":
            if bodies is None or pullback.rigid_load is None:
                raise RuntimeError("Missing rigid-body pullback for duality check.")
            if variation is None:
                return zero_m3, zero
            twist = jnp.asarray(variation, dtype=dtype)
            if twist.shape != (bodies.capacity, 6):
                raise ValueError(
                    f"rigid-body variation must have twist shape {(bodies.capacity, 6)}."
                )
            lin = twist[:, :3]
            ang = twist[:, 3:]
            anchor_var = lin[body_indices] + jnp.cross(
                ang[body_indices], pullback.anchor_levers
            )
            work = jnp.sum(lin * pullback.rigid_load.force) + jnp.sum(
                ang * pullback.rigid_load.torque
            )
            return anchor_var, work
        case "articulation-link":
            if (
                articulation is None
                or state.articulation_configuration is None
                or pullback.generalized_effort is None
            ):
                raise RuntimeError("Missing articulation pullback for duality check.")
            if variation is None:
                return zero_m3, zero
            dq = jnp.asarray(variation, dtype=dtype)
            if dq.shape != (articulation.nv,):
                raise ValueError(
                    f"articulation variation must have velocity shape {(articulation.nv,)}."
                )
            q = jnp.asarray(state.articulation_configuration, dtype=dtype)
            body_twists = articulation.body_velocity_action(q, dq).astype(dtype)
            lin = body_twists[body_indices, :3]
            ang = body_twists[body_indices, 3:]
            anchor_var = lin + jnp.cross(ang, pullback.anchor_levers)
            work = jnp.sum(dq * pullback.generalized_effort)
            return anchor_var, work
        case "vertex" | "triangle-barycentric" | "tetrahedron-barycentric":
            if pullback.deformable_force is None:
                raise RuntimeError("Missing deformable pullback for duality check.")
            if variation is None:
                return zero_m3, zero
            dx = jnp.asarray(variation, dtype=dtype)
            if dx.shape != (spec.vertex_count, 3):
                raise ValueError(
                    f"Deformable variation must have shape {(spec.vertex_count, 3)}."
                )
            wts = spec.barycentric_weights.astype(dtype)
            anchor_var = jnp.sum(wts[:, :, None] * dx[spec.vertex_indices], axis=1)
            work = jnp.sum(dx * pullback.deformable_force)
            return anchor_var, work
        case _ as unreachable:
            assert_never(unreachable)


def _side_resultant_and_moment(
    spec: DeformableAttachmentAnchorSpec,
    state: UnifiedAttachmentSideState,
    pullback: UnifiedAttachmentSidePullback,
    articulation: PreparedReducedArticulation | None,
    multiplier_signed: Array,
    /,
) -> tuple[Array, Array]:
    """Compute world-frame resultant force and moment about the origin for one side."""
    dtype = multiplier_signed.dtype
    match spec.kind:
        case "world":
            return (
                jnp.sum(multiplier_signed, axis=0),
                jnp.sum(jnp.cross(pullback.anchor_positions, multiplier_signed), axis=0),
            )
        case "rigid-body":
            if state.rigid_kinematics is None or pullback.rigid_load is None:
                raise RuntimeError("Missing rigid kinematics or load.")
            pos = state.rigid_kinematics.position.astype(dtype)
            return (
                jnp.sum(pullback.rigid_load.force, axis=0),
                jnp.sum(
                    jnp.cross(pos, pullback.rigid_load.force)
                    + pullback.rigid_load.torque,
                    axis=0,
                ),
            )
        case "articulation-link":
            if (
                articulation is None
                or state.articulation_configuration is None
                or pullback.rigid_load is None
            ):
                raise RuntimeError("Missing articulation kinematics or load.")
            kin = articulation.forward_kinematics(state.articulation_configuration)
            pos = kin.bodies.position.astype(dtype)
            return (
                jnp.sum(pullback.rigid_load.force, axis=0),
                jnp.sum(
                    jnp.cross(pos, pullback.rigid_load.force)
                    + pullback.rigid_load.torque,
                    axis=0,
                ),
            )
        case "vertex" | "triangle-barycentric" | "tetrahedron-barycentric":
            if state.positions is None or pullback.deformable_force is None:
                raise RuntimeError("Missing deformable positions or force.")
            pos = jnp.asarray(state.positions, dtype=dtype)
            return (
                jnp.sum(pullback.deformable_force, axis=0),
                jnp.sum(jnp.cross(pos, pullback.deformable_force), axis=0),
            )
        case _ as unreachable:
            assert_never(unreachable)


@final
class PreparedUnifiedDeformableAttachment(StrictModule, NonTrainableState):
    """Prepared bilateral attachment with mass-splitting XPBD/TGS projection and pullback."""

    plan: UnifiedDeformableAttachmentPlan
    left_bodies: PreparedRigidBodySet | None
    right_bodies: PreparedRigidBodySet | None
    left_articulation: PreparedReducedArticulation | None
    right_articulation: PreparedReducedArticulation | None
    left_body_indices: Array
    right_body_indices: Array
    left_unique_body_indices: Array
    right_unique_body_indices: Array
    left_body_unique_slots: Array
    right_body_unique_slots: Array
    left_body_ref_counts: Array
    right_body_ref_counts: Array
    left_vertex_ref_counts: Array
    right_vertex_ref_counts: Array
    attachment_count: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    def __init__(
        self,
        plan: UnifiedDeformableAttachmentPlan,
        /,
        *,
        left_bodies: PreparedRigidBodySet | None = None,
        right_bodies: PreparedRigidBodySet | None = None,
        left_articulation: PreparedReducedArticulation | None = None,
        right_articulation: PreparedReducedArticulation | None = None,
    ) -> None:
        if not isinstance(plan, UnifiedDeformableAttachmentPlan):
            raise TypeError("plan must be UnifiedDeformableAttachmentPlan.")
        l_bi, l_ub, l_us, l_brc, l_vrc = _prepare_side_binding_host(
            plan.left, left_bodies, left_articulation, "left"
        )
        r_bi, r_ub, r_us, r_brc, r_vrc = _prepare_side_binding_host(
            plan.right, right_bodies, right_articulation, "right"
        )
        dtype = plan.compliance.dtype

        self.plan = plan
        self.left_bodies = left_bodies if plan.left.kind == "rigid-body" else None
        self.right_bodies = right_bodies if plan.right.kind == "rigid-body" else None
        self.left_articulation = (
            left_articulation if plan.left.kind == "articulation-link" else None
        )
        self.right_articulation = (
            right_articulation if plan.right.kind == "articulation-link" else None
        )
        self.left_body_indices = jnp.asarray(l_bi, dtype=jnp.int32)
        self.right_body_indices = jnp.asarray(r_bi, dtype=jnp.int32)
        self.left_unique_body_indices = jnp.asarray(l_ub, dtype=jnp.int32)
        self.right_unique_body_indices = jnp.asarray(r_ub, dtype=jnp.int32)
        self.left_body_unique_slots = jnp.asarray(l_us, dtype=jnp.int32)
        self.right_body_unique_slots = jnp.asarray(r_us, dtype=jnp.int32)
        self.left_body_ref_counts = jnp.asarray(l_brc, dtype=dtype)
        self.right_body_ref_counts = jnp.asarray(r_brc, dtype=dtype)
        self.left_vertex_ref_counts = jnp.asarray(l_vrc, dtype=dtype)
        self.right_vertex_ref_counts = jnp.asarray(r_vrc, dtype=dtype)
        self.attachment_count = plan.left.attachment_count
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-unified-deformable-attachment",
                "plan": plan.plan_id,
                "left_bodies": None
                if self.left_bodies is None
                else self.left_bodies.prepared_id,
                "right_bodies": None
                if self.right_bodies is None
                else self.right_bodies.prepared_id,
                "left_articulation": (
                    None
                    if self.left_articulation is None
                    else self.left_articulation.prepared_id
                ),
                "right_articulation": (
                    None
                    if self.right_articulation is None
                    else self.right_articulation.prepared_id
                ),
                "left_body_indices": array_tree_fingerprint(l_bi),
                "right_body_indices": array_tree_fingerprint(r_bi),
                "left_ref_counts": array_tree_fingerprint((l_brc, l_vrc)),
                "right_ref_counts": array_tree_fingerprint((r_brc, r_vrc)),
            }
        )

    @checked
    def pullback(
        self,
        left_state: UnifiedAttachmentSideState,
        right_state: UnifiedAttachmentSideState,
        multiplier: ArrayLike,
        /,
    ) -> tuple[UnifiedAttachmentSidePullback, UnifiedAttachmentSidePullback]:
        """Pull back ``+multiplier`` to left and ``-multiplier`` to right."""
        lam = jnp.asarray(multiplier)
        if not jnp.issubdtype(lam.dtype, jnp.floating):
            raise TypeError("multiplier must be a real floating-point array.")
        if lam.shape != (self.attachment_count, 3):
            raise ValueError(f"multiplier must have shape {(self.attachment_count, 3)}.")
        dtype = lam.dtype
        l_pos, l_lev, _, _ = _eval_side_kinematics_and_mobility(
            self.plan.left,
            left_state,
            self.left_bodies,
            self.left_articulation,
            self.left_body_indices,
            self.left_unique_body_indices,
            self.left_body_unique_slots,
            self.left_body_ref_counts,
            self.left_vertex_ref_counts,
            dtype,
        )
        r_pos, r_lev, _, _ = _eval_side_kinematics_and_mobility(
            self.plan.right,
            right_state,
            self.right_bodies,
            self.right_articulation,
            self.right_body_indices,
            self.right_unique_body_indices,
            self.right_body_unique_slots,
            self.right_body_ref_counts,
            self.right_vertex_ref_counts,
            dtype,
        )
        left_pb = _pullback_side_forces(
            self.plan.left,
            left_state,
            self.left_bodies,
            self.left_articulation,
            self.left_body_indices,
            l_pos,
            l_lev,
            lam,
        )
        right_pb = _pullback_side_forces(
            self.plan.right,
            right_state,
            self.right_bodies,
            self.right_articulation,
            self.right_body_indices,
            r_pos,
            r_lev,
            -lam,
        )
        return left_pb, right_pb

    @checked
    def project(
        self,
        left_state: UnifiedAttachmentSideState,
        right_state: UnifiedAttachmentSideState,
        dt: ArrayLike,
        /,
        *,
        previous_multipliers: ArrayLike | None = None,
        is_tgs: bool = True,
    ) -> UnifiedAttachmentProjectionResult:
        """Project bilateral XPBD/TGS attachment constraints with mass-splitting."""
        dt_arr = jnp.asarray(dt)
        if dt_arr.shape != () or not jnp.issubdtype(dt_arr.dtype, jnp.floating):
            raise ValueError("dt must be a real floating-point scalar.")
        dtype = jnp.result_type(dt_arr.dtype, self.plan.compliance.dtype)
        dt_val = dt_arr.astype(dtype)
        dt2 = dt_val * dt_val
        eye3 = jnp.eye(3, dtype=dtype)[None, :, :]

        l_pos, l_lev, l_mob, l_mass = _eval_side_kinematics_and_mobility(
            self.plan.left,
            left_state,
            self.left_bodies,
            self.left_articulation,
            self.left_body_indices,
            self.left_unique_body_indices,
            self.left_body_unique_slots,
            self.left_body_ref_counts,
            self.left_vertex_ref_counts,
            dtype,
        )
        r_pos, r_lev, r_mob, r_mass = _eval_side_kinematics_and_mobility(
            self.plan.right,
            right_state,
            self.right_bodies,
            self.right_articulation,
            self.right_body_indices,
            self.right_unique_body_indices,
            self.right_body_unique_slots,
            self.right_body_ref_counts,
            self.right_vertex_ref_counts,
            dtype,
        )
        residual = l_pos - r_pos
        alpha_tilde = self.plan.compliance.astype(dtype) / dt2
        prev_lam = (
            jnp.zeros((self.attachment_count, 3), dtype=dtype)
            if (is_tgs or previous_multipliers is None)
            else jnp.asarray(previous_multipliers, dtype=dtype)
        )
        if prev_lam.shape != (self.attachment_count, 3):
            raise ValueError(
                "previous_multipliers must have shape (attachment_count, 3)."
            )

        delassus = l_mob + r_mob + alpha_tilde[:, None, None] * eye3
        rhs = -(residual + alpha_tilde[:, None] * prev_lam)

        def solve_one(mat: Array, vec: Array) -> tuple[Array, Array]:
            trace = jnp.trace(mat)
            active = trace > jnp.asarray(1.0e-18, dtype=dtype)
            safe_mat = domain_guard(active, mat, jnp.eye(3, dtype=dtype))
            res_s = solve_small_linear(_SOLVE3_ATTACHMENT, safe_mat, vec)
            ok = active & res_s.successful
            return jnp.where(ok, res_s.value, jnp.zeros((3,), dtype=dtype)), ok

        impulse, solve_ok = jax.vmap(solve_one)(delassus, rhs)
        updated_lam = prev_lam + impulse

        left_pb = _pullback_side_forces(
            self.plan.left,
            left_state,
            self.left_bodies,
            self.left_articulation,
            self.left_body_indices,
            l_pos,
            l_lev,
            impulse,
        )
        right_pb = _pullback_side_forces(
            self.plan.right,
            right_state,
            self.right_bodies,
            self.right_articulation,
            self.right_body_indices,
            r_pos,
            r_lev,
            -impulse,
        )
        l_dp, l_dv = _side_kinematic_deltas(
            self.plan.left,
            left_state,
            left_pb,
            self.left_bodies,
            self.left_articulation,
            l_mass,
            dt_val,
        )
        r_dp, r_dv = _side_kinematic_deltas(
            self.plan.right,
            right_state,
            right_pb,
            self.right_bodies,
            self.right_articulation,
            r_mass,
            dt_val,
        )
        l_res, l_mom = _side_resultant_and_moment(
            self.plan.left, left_state, left_pb, self.left_articulation, impulse
        )
        r_res, r_mom = _side_resultant_and_moment(
            self.plan.right, right_state, right_pb, self.right_articulation, -impulse
        )
        force_balance = l_res + r_res
        # Moment balance subtracting the residual lever arm (p_L - p_R) x impulse:
        moment_balance = (l_mom + r_mom) - jnp.sum(jnp.cross(residual, impulse), axis=0)
        finite = (
            jnp.all(jnp.isfinite(residual))
            & jnp.all(jnp.isfinite(impulse))
            & jnp.all(jnp.isfinite(force_balance))
            & jnp.all(jnp.isfinite(moment_balance))
        )
        tol = jnp.asarray(self.plan.tolerance, dtype=dtype)
        scale = jnp.maximum(jnp.sum(jnp.abs(impulse)), jnp.asarray(1.0, dtype=dtype))
        valid = (
            finite
            & jnp.all(solve_ok | (jnp.max(jnp.abs(residual), axis=-1) <= tol))
            & (jnp.max(jnp.abs(force_balance)) <= tol * scale)
            & (jnp.max(jnp.abs(moment_balance)) <= tol * scale)
        )
        return UnifiedAttachmentProjectionResult(
            constraint_residual=residual,
            impulse=impulse,
            updated_multipliers=updated_lam,
            left_position_delta=l_dp,
            right_position_delta=r_dp,
            left_velocity_delta=l_dv,
            right_velocity_delta=r_dv,
            left_pullback=left_pb,
            right_pullback=right_pb,
            force_balance=force_balance,
            moment_balance=moment_balance,
            finite=finite,
            valid=valid,
        )

    @checked
    def duality_evidence(
        self,
        left_state: UnifiedAttachmentSideState,
        right_state: UnifiedAttachmentSideState,
        multiplier: ArrayLike,
        /,
        *,
        left_variation: ArrayLike | None = None,
        right_variation: ArrayLike | None = None,
        tolerance: float = 1.0e-10,
    ) -> UnifiedAttachmentDualityEvidence:
        """Certify exact virtual-work duality across both anchor sides."""
        tol = float(tolerance)
        if not isfinite(tol) or tol <= 0.0:
            raise ValueError("tolerance must be finite and strictly positive.")
        lam = jnp.asarray(multiplier)
        dtype = lam.dtype
        left_pb, right_pb = self.pullback(left_state, right_state, lam)
        l_anchor_var, l_work = _side_virtual_displacement_and_work(
            self.plan.left,
            left_state,
            left_pb,
            self.left_bodies,
            self.left_articulation,
            self.left_body_indices,
            left_variation,
            dtype,
        )
        r_anchor_var, r_work = _side_virtual_displacement_and_work(
            self.plan.right,
            right_state,
            right_pb,
            self.right_bodies,
            self.right_articulation,
            self.right_body_indices,
            right_variation,
            dtype,
        )
        constraint_work = jnp.sum(lam * (l_anchor_var - r_anchor_var))
        generalized_work = l_work + r_work
        residual = constraint_work - generalized_work
        one = jnp.asarray(1.0, dtype=dtype)
        scale = jnp.maximum(
            jnp.maximum(jnp.abs(constraint_work), jnp.abs(generalized_work)), one
        )
        relative = jnp.abs(residual) / scale

        l_res, l_mom = _side_resultant_and_moment(
            self.plan.left, left_state, left_pb, self.left_articulation, lam
        )
        r_res, r_mom = _side_resultant_and_moment(
            self.plan.right, right_state, right_pb, self.right_articulation, -lam
        )
        gap = left_pb.anchor_positions - right_pb.anchor_positions
        force_balance = l_res + r_res
        moment_balance = (l_mom + r_mom) - jnp.sum(jnp.cross(gap, lam), axis=0)
        f_scale = jnp.maximum(jnp.sum(jnp.abs(lam)), one)
        finite = (
            jnp.isfinite(constraint_work)
            & jnp.isfinite(generalized_work)
            & jnp.isfinite(residual)
            & jnp.all(jnp.isfinite(force_balance))
            & jnp.all(jnp.isfinite(moment_balance))
        )
        tol_arr = jnp.asarray(tol, dtype=dtype)
        valid = (
            finite
            & (relative <= tol_arr)
            & (jnp.max(jnp.abs(force_balance)) <= tol_arr * f_scale)
            & (jnp.max(jnp.abs(moment_balance)) <= tol_arr * f_scale)
        )
        return UnifiedAttachmentDualityEvidence(
            constraint_work=constraint_work,
            generalized_work=generalized_work,
            residual=residual,
            relative_residual=relative,
            force_balance=force_balance,
            moment_balance=moment_balance,
            finite=finite,
            valid=valid,
            prepared_id=self.prepared_id,
        )


__all__ = [
    "AttachmentActionReactionCertificate",
    "AttachmentRankEvidence",
    "DeformableAttachmentAnchorKind",
    "DeformableAttachmentAnchorSpec",
    "PreparedUnifiedDeformableAttachment",
    "RigidDeformableAttachmentEvaluation",
    "RigidDeformableAttachmentPlan",
    "RigidDeformableKKTLinearization",
    "RigidDeformableKKTPayload",
    "UnifiedAttachmentDualityEvidence",
    "UnifiedAttachmentProjectionResult",
    "UnifiedAttachmentSidePullback",
    "UnifiedAttachmentSideState",
    "UnifiedDeformableAttachmentPlan",
]
