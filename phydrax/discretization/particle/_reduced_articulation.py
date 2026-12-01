#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import assert_never, NamedTuple, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._admissibility import safe_norm
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import ArraySpace, DualSpace, FunctionLinearOperator
from ...metrix._quaternion_state_geometry import ScalarFirstQuaternionStateGeometry
from ...metrix._state_geometry import AbstractStateGeometry
from ...typing import checked, parse
from ._articulated_kinematics import (
    _configuration_velocity_map_topology,
    articulated_body_velocity,
    articulated_motion,
    articulated_poses,
    ArticulationRootMotion,
    compute_link_rw,
    KinematicTopology,
)
from ._rigid_body import (
    _quaternion_conjugate,
    _quaternion_increment,
    _quaternion_multiply,
    _quaternion_relative_rotation_vector,
    _quaternion_retract,
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodyLoad,
)
from ._rigid_joints import (
    _d6_rotation_widths,
    D6RotationMode,
    PreparedRigidJointGraph,
    RigidJointKind,
)


if TYPE_CHECKING:
    from ...dynamics._layout import InputLayout, StateLayout


def _integer_vector(value: ArrayLike, name: str, /) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a rank-1 array.")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{name} must contain integer IDs.")
    return array.astype(np.int64, copy=False)


def _int_id_tuple(value: Sequence[int] | ArrayLike, name: str, /) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must contain integer IDs.")
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional sequence of integer IDs.")
    if array.size == 0:
        return ()
    if np.issubdtype(array.dtype, np.bool_) or not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{name} must contain integer IDs.")
    return tuple(int(item) for item in array.tolist())


def _principal_angle(value: Array, /) -> Array:
    return jnp.arctan2(jnp.sin(value), jnp.cos(value))


def _configuration_increment(
    configuration: Array,
    velocity: Array,
    step_size: Array,
    hinge_dof_indices: tuple[int, ...],
    /,
) -> Array:
    point = configuration + step_size * velocity
    if hinge_dof_indices:
        indices = jnp.asarray(hinge_dof_indices, dtype=jnp.int32)
        point = point.at[indices].set(_principal_angle(point[indices]))
    return point


def _configuration_delta(
    reference: Array,
    point: Array,
    hinge_dof_indices: tuple[int, ...],
    /,
) -> Array:
    difference = point - reference
    if hinge_dof_indices:
        indices = jnp.asarray(hinge_dof_indices, dtype=jnp.int32)
        difference = difference.at[indices].set(_principal_angle(difference[indices]))
    return difference


def _linear_segments_from_quaternions(
    nq: int,
    nv: int,
    quaternion_q_slices: tuple[tuple[int, int], ...],
    quaternion_v_slices: tuple[tuple[int, int], ...],
    /,
) -> tuple[tuple[int, int, int, int], ...]:
    segments: list[tuple[int, int, int, int]] = []
    q_cursor = 0
    v_cursor = 0
    for (qs, qe), (vs, ve) in zip(quaternion_q_slices, quaternion_v_slices, strict=True):
        if qe - qs != 4 or ve - vs != 3:
            raise ValueError(
                "Quaternion slices must have configuration width 4 and velocity width 3."
            )
        if qs < q_cursor or vs < v_cursor or (qs - q_cursor) != (vs - v_cursor):
            raise ValueError(
                "Quaternion slices must be ordered with matching scalar gaps."
            )
        if qs > q_cursor:
            segments.append((q_cursor, qs, v_cursor, vs))
        q_cursor = qe
        v_cursor = ve
    if (nq - q_cursor) != (nv - v_cursor) or q_cursor > nq or v_cursor > nv:
        raise ValueError("Quaternion slices are inconsistent with (nq, nv).")
    if q_cursor < nq:
        segments.append((q_cursor, nq, v_cursor, nv))
    return tuple(segments)


def _configuration_increment_manifold(
    configuration: Array,
    velocity: Array,
    step_size: Array,
    hinge_dof_indices: tuple[int, ...],
    linear_segments: tuple[tuple[int, int, int, int], ...],
    quaternion_q_slices: tuple[tuple[int, int], ...],
    quaternion_v_slices: tuple[tuple[int, int], ...],
    /,
) -> Array:
    if not quaternion_q_slices:
        return _configuration_increment(
            configuration, velocity, step_size, hinge_dof_indices
        )
    dtype = jnp.result_type(configuration, velocity, step_size)
    point = jnp.zeros(configuration.shape, dtype=dtype)
    for qs, qe, vs, ve in linear_segments:
        point = point.at[qs:qe].set(configuration[qs:qe] + step_size * velocity[vs:ve])
    for (qs, qe), (vs, ve) in zip(quaternion_q_slices, quaternion_v_slices, strict=True):
        point = point.at[qs:qe].set(
            _quaternion_retract(configuration[qs:qe], step_size * velocity[vs:ve])
        )
    if hinge_dof_indices:
        indices = jnp.asarray(hinge_dof_indices, dtype=jnp.int32)
        point = point.at[indices].set(_principal_angle(point[indices]))
    return point


def _configuration_delta_manifold(
    reference: Array,
    point: Array,
    hinge_v_indices: tuple[int, ...],
    linear_segments: tuple[tuple[int, int, int, int], ...],
    quaternion_q_slices: tuple[tuple[int, int], ...],
    quaternion_v_slices: tuple[tuple[int, int], ...],
    nv: int,
    /,
) -> Array:
    if not quaternion_q_slices:
        return _configuration_delta(reference, point, hinge_v_indices)
    dtype = jnp.result_type(reference, point)
    delta = jnp.zeros((nv,), dtype=dtype)
    for qs, qe, vs, ve in linear_segments:
        delta = delta.at[vs:ve].set(point[qs:qe] - reference[qs:qe])
    for (qs, qe), (vs, ve) in zip(quaternion_q_slices, quaternion_v_slices, strict=True):
        delta = delta.at[vs:ve].set(
            _quaternion_relative_rotation_vector(reference[qs:qe], point[qs:qe])
        )
    if hinge_v_indices:
        indices = jnp.asarray(hinge_v_indices, dtype=jnp.int32)
        delta = delta.at[indices].set(_principal_angle(delta[indices]))
    return delta


class ReducedArticulationState(StrictModule):
    """Canonical generalized configuration and velocity before rank-1 packing."""

    configuration: Array
    velocity: Array


class ArticulationKinematics(StrictModule):
    """Full-capacity rigid-body kinematics and homogeneous transforms."""

    bodies: RigidBodyKinematics
    body_transforms: Array
    finite: Array
    successful: Array


class ArticulationDualityEvidence(StrictModule):
    """Measured equality of body-load and generalized-load power."""

    body_power: Array
    generalized_power: Array
    residual: Array
    scale: Array
    finite: Array
    valid: Array
    articulation_id: str = eqx.field(static=True)


def _validate_state_geometry_inputs(
    state_size: int,
    nq: int,
    nv: int,
    hinge_q: tuple[int, ...],
    hinge_v: tuple[int, ...],
    quat_q: tuple[tuple[int, int], ...],
    quat_v: tuple[tuple[int, int], ...],
    identifier: str,
    /,
) -> tuple[tuple[int, int, int, int], ...]:
    if state_size <= 0 or nq < 0 or nv < 0 or nq + nv != state_size:
        raise ValueError("Reduced-articulation state dimensions are invalid.")
    if len(hinge_q) != len(hinge_v) or len(set(hinge_q)) != len(hinge_q):
        raise ValueError("Hinge coordinates must be unique configuration indices.")
    if any(index < 0 or index >= nq for index in hinge_q) or any(
        index < 0 or index >= nv for index in hinge_v
    ):
        raise ValueError(
            "Hinge coordinates must lie within configuration/velocity bounds."
        )
    if len(quat_q) != len(quat_v):
        raise ValueError("Quaternion configuration and velocity slice counts must match.")
    segments = _linear_segments_from_quaternions(nq, nv, quat_q, quat_v)
    if not identifier:
        raise ValueError("geometry_id must be nonempty.")
    return segments


class _ReducedArticulationStateGeometry(AbstractStateGeometry):
    quaternion_geometry: ScalarFirstQuaternionStateGeometry
    state_size: int = eqx.field(static=True)
    local_size: int = eqx.field(static=True)
    nq: int = eqx.field(static=True)
    nv: int = eqx.field(static=True)
    hinge_dof_indices: tuple[int, ...] = eqx.field(static=True)
    hinge_v_indices: tuple[int, ...] = eqx.field(static=True)
    quaternion_q_slices: tuple[tuple[int, int], ...] = eqx.field(static=True)
    quaternion_v_slices: tuple[tuple[int, int], ...] = eqx.field(static=True)
    linear_segments: tuple[tuple[int, int, int, int], ...] = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)
    retraction_method: str = eqx.field(static=True)
    trivial: bool = eqx.field(static=True)
    supports_exact_inverse: bool = eqx.field(static=True)
    supports_exact_differential: bool = eqx.field(static=True)
    supports_transport: bool = eqx.field(static=True)
    supports_isometric_transport: bool = eqx.field(static=True)
    supports_commutator_free: bool = eqx.field(static=True)

    def __init__(
        self,
        state_size: int,
        nq: int,
        hinge_dof_indices: tuple[int, ...],
        geometry_id: str,
        /,
        *,
        nv: int | None = None,
        hinge_v_indices: tuple[int, ...] | None = None,
        quaternion_q_slices: tuple[tuple[int, int], ...] = (),
        quaternion_v_slices: tuple[tuple[int, int], ...] = (),
    ) -> None:
        state_size_ = int(state_size)
        nq_ = int(nq)
        nv_ = state_size_ - nq_ if nv is None else int(nv)
        hinge_q = tuple(hinge_dof_indices)
        hinge_v = hinge_q if hinge_v_indices is None else tuple(hinge_v_indices)
        quat_q = tuple(quaternion_q_slices)
        quat_v = tuple(quaternion_v_slices)
        identifier = str(geometry_id)
        segments = _validate_state_geometry_inputs(
            state_size_, nq_, nv_, hinge_q, hinge_v, quat_q, quat_v, identifier
        )
        self.quaternion_geometry = ScalarFirstQuaternionStateGeometry(
            convention="spatial"
        )
        self.state_size = state_size_
        self.local_size = 2 * nv_
        self.nq = nq_
        self.nv = nv_
        self.hinge_dof_indices = hinge_q
        self.hinge_v_indices = hinge_v
        self.quaternion_q_slices = quat_q
        self.quaternion_v_slices = quat_v
        self.linear_segments = segments
        self.geometry_id = identifier
        self.retraction_method = (
            "reduced-articulation-manifold"
            if quat_q
            else "reduced-articulation-scalar-joints"
        )
        self.trivial = False
        self.supports_exact_inverse = True
        self.supports_exact_differential = True
        self.supports_transport = True
        self.supports_isometric_transport = True
        self.supports_commutator_free = True

    def _state(self, value: ArrayLike, name: str, /) -> Array:
        array = jnp.asarray(value)
        if array.shape != (self.state_size,):
            raise ValueError(
                f"{name} must have packed articulation shape {(self.state_size,)}."
            )
        return array

    def _local_vector(self, value: ArrayLike, name: str, /) -> Array:
        array = jnp.asarray(value)
        if array.shape != (self.local_size,):
            raise ValueError(
                f"{name} must have local articulation shape {(self.local_size,)}."
            )
        return array

    def _local(self, value: ArrayLike, name: str, /) -> Array:
        local = self._local_vector(value, name)
        if self.hinge_v_indices:
            indices = jnp.asarray(self.hinge_v_indices, dtype=jnp.int32)
            local = eqx.error_if(
                local,
                jnp.any(jnp.abs(local[indices]) >= jnp.pi),
                "A hinge retraction reaches the principal-angle cut locus.",
            )
        return local

    def contains(self, state: ArrayLike, /) -> Array:
        value = jnp.asarray(state)
        if value.shape != (self.state_size,):
            return jnp.asarray(False)
        valid = jnp.all(jnp.isfinite(value))
        for qs, qe in self.quaternion_q_slices:
            valid = valid & self.quaternion_geometry.contains(value[qs:qe])
        return valid

    def project_tangent(self, state: ArrayLike, vector: ArrayLike, /) -> Array:
        base = self._state(state, "State")
        ambient = self._state(vector, "Tangent")
        if not self.quaternion_q_slices:
            return ambient
        q_tangent = jnp.zeros((self.nv,), dtype=jnp.result_type(base, ambient))
        for qs, qe, vs, ve in self.linear_segments:
            q_tangent = q_tangent.at[vs:ve].set(ambient[qs:qe])
        for (qs, qe), (vs, ve) in zip(
            self.quaternion_q_slices, self.quaternion_v_slices, strict=True
        ):
            projected = self.quaternion_geometry.project_tangent(
                base[qs:qe], ambient[qs:qe]
            )
            q_tangent = q_tangent.at[vs:ve].set(projected)
        return jnp.concatenate((q_tangent, ambient[self.nq :]))

    def retract(self, state: ArrayLike, local_tangent: ArrayLike, /) -> Array:
        base = self._state(state, "State")
        local = self._local(local_tangent, "Local tangent")
        if not self.quaternion_q_slices:
            configuration = _configuration_increment(
                base[: self.nq],
                local[: self.nv],
                jnp.asarray(1.0, dtype=base.dtype),
                self.hinge_dof_indices,
            )
            return jnp.concatenate((configuration, base[self.nq :] + local[self.nv :]))
        dtype = jnp.result_type(base, local)
        configuration = jnp.zeros((self.nq,), dtype=dtype)
        for qs, qe, vs, ve in self.linear_segments:
            configuration = configuration.at[qs:qe].set(base[qs:qe] + local[vs:ve])
        for (qs, qe), (vs, ve) in zip(
            self.quaternion_q_slices, self.quaternion_v_slices, strict=True
        ):
            configuration = configuration.at[qs:qe].set(
                self.quaternion_geometry.retract(base[qs:qe], local[vs:ve])
            )
        if self.hinge_dof_indices:
            indices = jnp.asarray(self.hinge_dof_indices, dtype=jnp.int32)
            configuration = configuration.at[indices].set(
                _principal_angle(configuration[indices])
            )
        return jnp.concatenate((configuration, base[self.nq :] + local[self.nv :]))

    def inverse_retract(self, state: ArrayLike, point: ArrayLike, /) -> Array:
        base = self._state(state, "State")
        target = self._state(point, "Point")
        if not self.quaternion_q_slices:
            configuration = _configuration_delta(
                base[: self.nq], target[: self.nq], self.hinge_dof_indices
            )
            if self.hinge_dof_indices:
                indices = jnp.asarray(self.hinge_dof_indices, dtype=jnp.int32)
                margin = jnp.pi - jnp.abs(configuration[indices])
                target = eqx.error_if(
                    target,
                    jnp.any(margin <= 8.0 * jnp.finfo(target.dtype).eps),
                    "A hinge inverse retraction reaches the principal-angle cut locus.",
                )
            return jnp.concatenate((configuration, target[self.nq :] - base[self.nq :]))
        dtype = jnp.result_type(base, target)
        delta_q = jnp.zeros((self.nv,), dtype=dtype)
        for qs, qe, vs, ve in self.linear_segments:
            delta_q = delta_q.at[vs:ve].set(target[qs:qe] - base[qs:qe])
        if self.hinge_v_indices:
            indices = jnp.asarray(self.hinge_v_indices, dtype=jnp.int32)
            wrapped = _principal_angle(delta_q[indices])
            margin = jnp.pi - jnp.abs(wrapped)
            target = eqx.error_if(
                target,
                jnp.any(margin <= 8.0 * jnp.finfo(target.dtype).eps),
                "A hinge inverse retraction reaches the principal-angle cut locus.",
            )
            delta_q = delta_q.at[indices].set(wrapped)
        for (qs, qe), (vs, ve) in zip(
            self.quaternion_q_slices, self.quaternion_v_slices, strict=True
        ):
            delta_q = delta_q.at[vs:ve].set(
                self.quaternion_geometry.inverse_retract(base[qs:qe], target[qs:qe])
            )
        return jnp.concatenate((delta_q, target[self.nq :] - base[self.nq :]))

    def retraction_jvp(
        self,
        state: ArrayLike,
        local_tangent: ArrayLike,
        local_velocity: ArrayLike,
        /,
    ) -> Array:
        base = self._state(state, "State")
        local = self._local(local_tangent, "Local tangent")
        velocity = self._local_vector(local_velocity, "Local velocity")
        if not self.quaternion_q_slices:
            return velocity
        pushed = velocity
        for (qs, qe), (vs, ve) in zip(
            self.quaternion_q_slices, self.quaternion_v_slices, strict=True
        ):
            pushed = pushed.at[vs:ve].set(
                self.quaternion_geometry.retraction_jvp(
                    base[qs:qe], local[vs:ve], velocity[vs:ve]
                )
            )
        return pushed

    def retraction_inverse_jvp(
        self,
        state: ArrayLike,
        point: ArrayLike,
        tangent: ArrayLike,
        /,
    ) -> Array:
        base = self._state(state, "State")
        target = self._state(point, "Point")
        velocity = self._local_vector(tangent, "Physical tangent")
        self.inverse_retract(base, target)
        if not self.quaternion_q_slices:
            return velocity
        pulled = velocity
        for (qs, qe), (vs, ve) in zip(
            self.quaternion_q_slices, self.quaternion_v_slices, strict=True
        ):
            pulled = pulled.at[vs:ve].set(
                self.quaternion_geometry.retraction_inverse_jvp(
                    base[qs:qe], target[qs:qe], velocity[vs:ve]
                )
            )
        return pulled

    def retraction_vjp(
        self,
        state: ArrayLike,
        local_tangent: ArrayLike,
        cotangent: ArrayLike,
        /,
    ) -> Array:
        base = self._state(state, "State")
        local = self._local(local_tangent, "Local tangent")
        covector = self._local_vector(cotangent, "Physical cotangent")
        if not self.quaternion_q_slices:
            return covector
        pulled = covector
        for (qs, qe), (vs, ve) in zip(
            self.quaternion_q_slices, self.quaternion_v_slices, strict=True
        ):
            pulled = pulled.at[vs:ve].set(
                self.quaternion_geometry.retraction_vjp(
                    base[qs:qe], local[vs:ve], covector[vs:ve]
                )
            )
        return pulled

    def transport_tangent(
        self,
        state: ArrayLike,
        point: ArrayLike,
        tangent: ArrayLike,
        /,
    ) -> Array:
        base = self._state(state, "Transport source")
        target = self._state(point, "Transport target")
        velocity = self._local_vector(tangent, "Physical tangent")
        for (qs, qe), (vs, ve) in zip(
            self.quaternion_q_slices, self.quaternion_v_slices, strict=True
        ):
            self.quaternion_geometry.transport_tangent(
                base[qs:qe], target[qs:qe], velocity[vs:ve]
            )
        return velocity

    def transport_cotangent_pullback(
        self,
        state: ArrayLike,
        point: ArrayLike,
        cotangent: ArrayLike,
        /,
    ) -> Array:
        base = self._state(state, "Transport source")
        target = self._state(point, "Transport target")
        covector = self._local_vector(cotangent, "Physical cotangent")
        for (qs, qe), (vs, ve) in zip(
            self.quaternion_q_slices, self.quaternion_v_slices, strict=True
        ):
            self.quaternion_geometry.transport_cotangent_pullback(
                base[qs:qe], target[qs:qe], covector[vs:ve]
            )
        return covector

    def cut_locus_margin(self, state: ArrayLike, point: ArrayLike, /) -> Array:
        base = self._state(state, "State")
        target = self._state(point, "Point")
        margins: list[Array] = []
        if self.hinge_dof_indices:
            indices = jnp.asarray(self.hinge_dof_indices, dtype=jnp.int32)
            delta = _principal_angle(target[indices] - base[indices])
            margins.append(jnp.min(jnp.pi - jnp.abs(delta)))
        for qs, qe in self.quaternion_q_slices:
            rotation_vector = _quaternion_relative_rotation_vector(
                base[qs:qe], target[qs:qe]
            )
            margins.append(jnp.pi - safe_norm(rotation_vector))
        if not margins:
            return jnp.asarray(1.0, dtype=base.dtype)
        return jnp.min(jnp.stack(tuple(margins)))


def _resolve_plan_roots(
    root_body_id: int,
    root_motion: ArticulationRootMotion,
    root_body_ids: Sequence[int] | None,
    root_motions: Sequence[ArticulationRootMotion] | None,
    /,
) -> tuple[int, tuple[int, ...], tuple[ArticulationRootMotion, ...]]:
    if isinstance(root_body_id, bool) or not isinstance(root_body_id, Integral):
        raise TypeError("root_body_id must be an integer body ID.")
    root = int(root_body_id)
    parsed_single_motion = parse(root_motion, ArticulationRootMotion, "root_motion")
    if root_body_ids is None:
        resolved_roots = (root,)
    else:
        resolved_roots = _int_id_tuple(root_body_ids, "root_body_ids")
        if not resolved_roots:
            raise ValueError("root_body_ids must be nonempty.")
        if len(set(resolved_roots)) != len(resolved_roots):
            raise ValueError("root_body_ids must be unique.")
        if resolved_roots[0] != root:
            raise ValueError("root_body_ids[0] must equal root_body_id.")
    if root_motions is None:
        resolved_motions = (parsed_single_motion,) * len(resolved_roots)
    else:
        if isinstance(root_motions, (str, bytes)):
            raise TypeError("root_motions must be a sequence of ArticulationRootMotion.")
        resolved_motions = tuple(
            parse(motion, ArticulationRootMotion, "root_motions")
            for motion in root_motions
        )
        if len(resolved_motions) != len(resolved_roots):
            raise ValueError("root_motions must match root_body_ids length.")
        if (
            parsed_single_motion != "fixed"
            and resolved_motions[0] != parsed_single_motion
        ):
            raise ValueError("root_motion conflicts with root_motions[0].")
    return root, resolved_roots, resolved_motions


class ReducedArticulationPlan(StrictModule, NonTrainableState):
    """An oriented rooted tree or forest selecting existing rigid-joint graph edges."""

    joint_ids: Array
    parent_body_ids: Array
    child_body_ids: Array
    root_body_id: int = eqx.field(static=True)
    root_body_ids: tuple[int, ...] = eqx.field(static=True)
    root_motions: tuple[ArticulationRootMotion, ...] = eqx.field(static=True)
    loop_joint_ids: tuple[int, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        root_body_id: int,
        joint_ids: ArrayLike,
        parent_body_ids: ArrayLike,
        child_body_ids: ArrayLike,
        /,
        *,
        root_motion: ArticulationRootMotion = "fixed",
        root_body_ids: tuple[int, ...] | None = None,
        root_motions: tuple[ArticulationRootMotion, ...] | None = None,
        loop_joint_ids: tuple[int, ...] = (),
        plan_id: str | None = None,
    ) -> None:
        root, resolved_roots, resolved_motions = _resolve_plan_roots(
            root_body_id, root_motion, root_body_ids, root_motions
        )
        joints = _integer_vector(joint_ids, "joint_ids")
        parents = _integer_vector(parent_body_ids, "parent_body_ids")
        children = _integer_vector(child_body_ids, "child_body_ids")
        if parents.shape != joints.shape or children.shape != joints.shape:
            raise ValueError(
                "joint_ids, parent_body_ids, and child_body_ids must have matching shapes."
            )
        if np.unique(joints).size != joints.size:
            raise ValueError("Reduced-articulation joint IDs must be unique.")
        if np.any(parents == children):
            raise ValueError("Every articulation edge must join distinct bodies.")
        resolved_loops = _int_id_tuple(loop_joint_ids, "loop_joint_ids")
        if len(set(resolved_loops)) != len(resolved_loops):
            raise ValueError("loop_joint_ids must be unique.")
        if set(resolved_loops) & set(joints.tolist()):
            raise ValueError("loop_joint_ids must be disjoint from tree joint_ids.")
        generated = canonical_fingerprint(
            {
                "kind": "reduced-articulation-plan",
                "root_body_id": root,
                "root_body_ids": list(resolved_roots),
                "root_motions": list(resolved_motions),
                "loop_joint_ids": list(resolved_loops),
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": joints,
                        "parent_body_ids": parents,
                        "child_body_ids": children,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(joints)
        self.parent_body_ids = jnp.asarray(parents)
        self.child_body_ids = jnp.asarray(children)
        self.root_body_id = root
        self.root_body_ids = resolved_roots
        self.root_motions = resolved_motions
        self.loop_joint_ids = resolved_loops
        self.plan_id = identifier

    @property
    def edge_count(self) -> int:
        return self.joint_ids.shape[0]

    def prepare(
        self,
        graph: PreparedRigidJointGraph,
        reference: RigidBodyKinematics,
        /,
    ) -> PreparedReducedArticulation:
        return PreparedReducedArticulation(self, graph, reference)


def _validate_reference_kinematics(
    graph: PreparedRigidJointGraph, reference: RigidBodyKinematics, /
) -> PreparedRigidBodySet:
    bodies = graph.bodies
    if not isinstance(bodies, PreparedRigidBodySet):
        raise TypeError("graph.bodies must be a PreparedRigidBodySet.")
    if bodies.ambient_dimension != 3:
        raise ValueError("Reduced articulation currently requires three dimensions.")
    expected_vector_shape = (bodies.capacity, 3)
    if (
        reference.position.shape != expected_vector_shape
        or reference.velocity.shape != expected_vector_shape
        or reference.orientation.shape != (bodies.capacity, 4)
        or reference.angular_velocity.shape != expected_vector_shape
    ):
        raise ValueError("Reference rigid-body kinematics have incompatible shapes.")
    reference_leaves = (
        reference.position,
        reference.velocity,
        reference.orientation,
        reference.angular_velocity,
    )
    if not all(np.all(np.isfinite(np.asarray(leaf))) for leaf in reference_leaves):
        raise ValueError("Reference rigid-body kinematics must be finite.")
    orientation_norm = np.linalg.norm(np.asarray(reference.orientation), axis=-1)
    if not np.allclose(orientation_norm, 1.0, rtol=0.0, atol=1.0e-8):
        raise ValueError("Reference rigid-body orientations must have unit norm.")
    expected_graph_id = canonical_fingerprint(
        {
            "kind": "prepared-rigid-joint-graph",
            "plan": graph.plan.plan_id,
            "bodies": bodies.prepared_id,
            "reference": array_tree_fingerprint(
                {
                    "position": np.asarray(reference.position),
                    "orientation": np.asarray(reference.orientation),
                }
            ),
        }
    )
    if expected_graph_id != graph.prepared_id:
        raise ValueError("reference must be the pose used to prepare graph.")
    return bodies


def _resolve_active_roots(
    plan: ReducedArticulationPlan,
    body_index_by_id: dict[int, int],
    active: np.ndarray,
    fixed: np.ndarray,
    /,
) -> tuple[int, ...]:
    root_indices: list[int] = []
    for root_id, motion in zip(plan.root_body_ids, plan.root_motions, strict=True):
        root_index = body_index_by_id.get(root_id)
        if root_index is None or not active[root_index]:
            raise ValueError("Root body ID is absent from active rigid-body support.")
        match motion:
            case "fixed":
                if not fixed[root_index]:
                    raise ValueError("Fixed articulation root body must be marked fixed.")
            case "free":
                if fixed[root_index]:
                    raise ValueError(
                        "Free articulation root body must not be marked fixed."
                    )
            case unknown:
                assert_never(unknown)
        root_indices.append(root_index)
    nonroot_fixed = fixed.copy()
    for root_index in root_indices:
        nonroot_fixed[root_index] = False
    if np.any(nonroot_fixed & active):
        raise ValueError("Only fixed articulation root bodies may be fixed.")
    return tuple(root_indices)


def _collect_graph_joints(
    graph: PreparedRigidJointGraph, /
) -> dict[int, tuple[int, int, int, int]]:
    joint_by_id: dict[int, tuple[int, int, int, int]] = {}
    joint_groups = (
        (graph.plan.fixed, RigidJointKind.FIXED, graph.fixed_left, graph.fixed_right),
        (graph.plan.ball, RigidJointKind.BALL, graph.ball_left, graph.ball_right),
        (graph.plan.hinge, RigidJointKind.HINGE, graph.hinge_left, graph.hinge_right),
        (
            graph.plan.prismatic,
            RigidJointKind.PRISMATIC,
            graph.prismatic_left,
            graph.prismatic_right,
        ),
        (
            graph.plan.distance,
            RigidJointKind.DISTANCE,
            graph.distance_left,
            graph.distance_right,
        ),
        (graph.plan.d6, RigidJointKind.D6, graph.d6_left, graph.d6_right),
    )
    for joint_plan, kind, left_indices, right_indices in joint_groups:
        if joint_plan is None:
            continue
        identifiers = np.asarray(joint_plan.joint_ids, dtype=np.int64)
        left = np.asarray(left_indices, dtype=np.int32)
        right = np.asarray(right_indices, dtype=np.int32)
        for row, identifier in enumerate(identifiers):
            joint_by_id[int(identifier)] = (
                int(kind),
                row,
                int(left[row]),
                int(right[row]),
            )
    return joint_by_id


_SUPPORTED_TREE_EDGE_KINDS = frozenset(
    (
        int(RigidJointKind.FIXED),
        int(RigidJointKind.HINGE),
        int(RigidJointKind.PRISMATIC),
        int(RigidJointKind.BALL),
        int(RigidJointKind.D6),
    )
)


def _validate_plan_joints(
    plan: ReducedArticulationPlan,
    joint_ids: np.ndarray,
    joint_by_id: dict[int, tuple[int, int, int, int]],
    parent_plan_indices: np.ndarray,
    child_plan_indices: np.ndarray,
    /,
) -> tuple[list[int], list[int]]:
    kinds_plan: list[int] = []
    rows_plan: list[int] = []
    for edge, identifier in enumerate(joint_ids):
        resolved = joint_by_id.get(int(identifier))
        if resolved is None:
            raise ValueError("Articulation joint ID is absent from prepared graph.")
        kind, row, left, right = resolved
        if kind not in _SUPPORTED_TREE_EDGE_KINDS:
            raise ValueError(
                "Reduced articulation tree edges support fixed, hinge, prismatic, "
                "ball, and d6 joints only."
            )
        if left != int(parent_plan_indices[edge]) or right != int(
            child_plan_indices[edge]
        ):
            raise ValueError(
                "Articulation edges must preserve each existing joint's left-to-right orientation."
            )
        kinds_plan.append(kind)
        rows_plan.append(row)

    missing_loop_ids = sorted(
        identifier for identifier in plan.loop_joint_ids if identifier not in joint_by_id
    )
    if missing_loop_ids:
        raise ValueError(
            f"Declared loop joint IDs are absent from prepared graph: {missing_loop_ids!r}."
        )
    unconsumed = set(joint_by_id) - set(joint_ids.tolist())
    extra_unconsumed = sorted(unconsumed - set(plan.loop_joint_ids))
    if extra_unconsumed:
        raise ValueError(
            "Prepared rigid-joint graph contains joints that are neither "
            f"selected tree edges nor declared loop closures: {extra_unconsumed!r}."
        )
    return kinds_plan, rows_plan


def _order_articulation_forest(
    root_indices: tuple[int, ...],
    parent_plan_indices: np.ndarray,
    child_plan_indices: np.ndarray,
    active: np.ndarray,
    /,
) -> tuple[list[int], list[int]]:
    edge_count = parent_plan_indices.size
    active_indices = np.flatnonzero(active).astype(np.int32)
    root_set = set(root_indices)
    declared_indices = (
        set(parent_plan_indices.tolist()) | set(child_plan_indices.tolist()) | root_set
    )
    if declared_indices != set(active_indices.tolist()):
        raise ValueError(
            "Articulation forest is disconnected from active rigid-body support."
        )
    if edge_count != active_indices.size - len(root_indices):
        raise ValueError(
            "A connected articulation tree or forest must have one edge per non-root body."
        )
    if np.unique(child_plan_indices).size != child_plan_indices.size:
        raise ValueError("Every non-root articulation body must have exactly one parent.")
    if root_set & set(child_plan_indices.tolist()):
        raise ValueError("An articulation root cannot be a child edge endpoint.")

    remaining = list(range(edge_count))
    reached = set(root_indices)
    body_order = list(root_indices)
    edge_order: list[int] = []
    while remaining:
        ready = [
            edge
            for edge in remaining
            if int(parent_plan_indices[edge]) in reached
            and int(child_plan_indices[edge]) not in reached
        ]
        if not ready:
            raise ValueError(
                "Articulation edges contain a cycle or disconnected component."
            )
        for edge in ready:
            edge_order.append(edge)
            child = int(child_plan_indices[edge])
            reached.add(child)
            body_order.append(child)
            remaining.remove(edge)
    if reached != set(active_indices.tolist()):
        raise ValueError("Articulation edges do not form a spanning forest from roots.")
    return body_order, edge_order


def _prepare_edge_geometry(
    graph: PreparedRigidJointGraph,
    reference: RigidBodyKinematics,
    edge_order: list[int],
    ordered_rows: list[int],
    kinds_plan: list[int],
    parent_indices: np.ndarray,
    child_indices: np.ndarray,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[tuple[bool, bool, bool], ...],
    tuple[D6RotationMode, ...],
]:
    edge_count = len(edge_order)
    position_host = np.asarray(reference.position)
    orientation = reference.orientation
    rotation_host = np.asarray(quaternion_rotation_matrix(orientation))
    dtype = position_host.dtype
    reference_translation = np.empty((edge_count, 3), dtype=dtype)
    reference_rotation = np.empty((edge_count, 3, 3), dtype=dtype)
    reference_orientation = np.empty((edge_count, 4), dtype=dtype)
    axes = np.zeros((edge_count, 3), dtype=dtype)
    anchors = np.zeros((edge_count, 3), dtype=dtype)
    frames = np.broadcast_to(np.eye(3, dtype=dtype), (edge_count, 3, 3)).copy()
    d6_masks: list[tuple[bool, bool, bool]] = []
    d6_modes: list[D6RotationMode] = []
    for ordered_edge, (source_edge, row) in enumerate(
        zip(edge_order, ordered_rows, strict=True)
    ):
        parent = int(parent_indices[ordered_edge])
        child = int(child_indices[ordered_edge])
        reference_translation[ordered_edge] = rotation_host[parent].T @ (
            position_host[child] - position_host[parent]
        )
        reference_rotation[ordered_edge] = rotation_host[parent].T @ rotation_host[child]
        relative_orientation = _quaternion_multiply(
            _quaternion_conjugate(orientation[parent]), orientation[child]
        )
        reference_orientation[ordered_edge] = np.asarray(relative_orientation)
        kind = kinds_plan[source_edge]
        mask: tuple[bool, bool, bool] = (False, False, False)
        mode: D6RotationMode = "none"
        if kind == int(RigidJointKind.HINGE):
            axes[ordered_edge] = np.asarray(graph.hinge_axis_left[row])
            anchors[ordered_edge] = np.asarray(graph.hinge_anchor_left[row])
        elif kind == int(RigidJointKind.PRISMATIC):
            axes[ordered_edge] = np.asarray(graph.prismatic_axis_left[row])
            anchors[ordered_edge] = np.asarray(graph.prismatic_anchor_left[row])
        elif kind == int(RigidJointKind.BALL):
            anchors[ordered_edge] = np.asarray(graph.ball_anchor_left[row])
        elif kind == int(RigidJointKind.D6):
            anchors[ordered_edge] = np.asarray(graph.d6_anchor_left[row])
            frames[ordered_edge] = np.asarray(graph.d6_frame_left[row])
            if graph.plan.d6 is None:
                raise ValueError("Prepared graph is missing D6 joint plan metadata.")
            mask = graph.plan.d6.translation_mask
            mode = graph.plan.d6.rotation_mode
        d6_masks.append(mask)
        d6_modes.append(mode)
    return (
        reference_translation,
        reference_rotation,
        reference_orientation,
        axes,
        anchors,
        frames,
        tuple(d6_masks),
        tuple(d6_modes),
    )


class _AllocatedDofs(NamedTuple):
    nq: int
    nv: int
    root_q_slices: tuple[slice, ...]
    root_v_slices: tuple[slice, ...]
    root_q_offsets: tuple[int, ...]
    root_v_offsets: tuple[int, ...]
    configuration_offsets: list[int]
    velocity_offsets: list[int]
    configuration_slices: tuple[slice, ...]
    velocity_slices: tuple[slice, ...]
    edge_q_offsets: tuple[int, ...]
    edge_q_widths: tuple[int, ...]
    edge_v_offsets: tuple[int, ...]
    edge_v_widths: tuple[int, ...]
    edge_dofs: tuple[int, ...]
    hinge_q_indices: tuple[int, ...]
    hinge_v_indices: tuple[int, ...]
    quaternion_q_slices: tuple[tuple[int, int], ...]
    quaternion_v_slices: tuple[tuple[int, int], ...]
    dof_bodies: list[int]
    dof_joints: list[int]
    state_components: tuple[str, ...]
    local_components: tuple[str, ...]
    tangent_components: tuple[str, ...]
    input_components: tuple[str, ...]


def _d6_edge_widths_and_labels(
    joint_id: int,
    mask: tuple[bool, bool, bool],
    mode: D6RotationMode,
    /,
) -> tuple[int, int, tuple[str, ...], tuple[str, ...]]:
    axis_names = ("tx", "ty", "tz")
    trans_labels = tuple(
        f"{joint_id}:{axis_names[i]}" for i, enabled in enumerate(mask) if enabled
    )
    q_rot_labels: tuple[str, ...]
    v_rot_labels: tuple[str, ...]
    match mode:
        case "none":
            q_rot_labels = ()
            v_rot_labels = ()
        case "axial-1":
            q_rot_labels = (f"{joint_id}:rz",)
            v_rot_labels = (f"{joint_id}:rz",)
        case "euler-2":
            q_rot_labels = (f"{joint_id}:rx", f"{joint_id}:ry")
            v_rot_labels = (f"{joint_id}:rx", f"{joint_id}:ry")
        case "spherical":
            q_rot_labels = tuple(
                f"{joint_id}:{suffix}" for suffix in ("qw", "qx", "qy", "qz")
            )
            v_rot_labels = tuple(f"{joint_id}:{suffix}" for suffix in ("rx", "ry", "rz"))
        case unknown:
            assert_never(unknown)
    q_rot, v_rot = _d6_rotation_widths(mode)
    n_t = sum(mask)
    return (
        n_t + q_rot,
        n_t + v_rot,
        trans_labels + q_rot_labels,
        trans_labels + v_rot_labels,
    )


def _edge_widths_and_labels(
    kind: int,
    joint_id: int,
    mask: tuple[bool, bool, bool],
    mode: D6RotationMode,
    /,
) -> tuple[int, int, tuple[str, ...], tuple[str, ...]]:
    if kind == int(RigidJointKind.FIXED):
        return 0, 0, (), ()
    if kind in (int(RigidJointKind.HINGE), int(RigidJointKind.PRISMATIC)):
        return 1, 1, (f"{joint_id}",), (f"{joint_id}",)
    if kind == int(RigidJointKind.BALL):
        q_labels = tuple(f"{joint_id}:{suffix}" for suffix in ("qw", "qx", "qy", "qz"))
        v_labels = tuple(f"{joint_id}:{suffix}" for suffix in ("rx", "ry", "rz"))
        return 4, 3, q_labels, v_labels
    if kind == int(RigidJointKind.D6):
        return _d6_edge_widths_and_labels(joint_id, mask, mode)
    raise ValueError(f"Unsupported articulation edge joint kind: {kind}.")


def _allocate_root_dofs(
    root_indices: tuple[int, ...],
    root_body_ids: tuple[int, ...],
    root_motions: tuple[ArticulationRootMotion, ...],
    /,
) -> tuple[
    int,
    int,
    list[slice],
    list[slice],
    list[int],
    list[int],
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[int],
    list[int],
    list[str],
    list[str],
]:
    nq = 0
    nv = 0
    root_q_slices: list[slice] = []
    root_v_slices: list[slice] = []
    root_q_offsets: list[int] = []
    root_v_offsets: list[int] = []
    quat_q: list[tuple[int, int]] = []
    quat_v: list[tuple[int, int]] = []
    dof_bodies: list[int] = []
    dof_joints: list[int] = []
    q_labels: list[str] = []
    v_labels: list[str] = []
    for root_idx, root_id, motion in zip(
        root_indices, root_body_ids, root_motions, strict=True
    ):
        root_q_offsets.append(nq)
        root_v_offsets.append(nv)
        match motion:
            case "fixed":
                root_q_slices.append(slice(nq, nq))
                root_v_slices.append(slice(nv, nv))
            case "free":
                root_q_slices.append(slice(nq, nq + 7))
                root_v_slices.append(slice(nv, nv + 6))
                quat_q.append((nq + 3, nq + 7))
                quat_v.append((nv + 3, nv + 6))
                dof_bodies.extend([root_idx] * 6)
                dof_joints.extend([-1] * 6)
                q_labels.extend(
                    f"root:{root_id}:{suffix}"
                    for suffix in ("px", "py", "pz", "qw", "qx", "qy", "qz")
                )
                v_labels.extend(
                    f"root:{root_id}:{suffix}"
                    for suffix in ("tx", "ty", "tz", "rx", "ry", "rz")
                )
                nq += 7
                nv += 6
            case unknown:
                assert_never(unknown)
    return (
        nq,
        nv,
        root_q_slices,
        root_v_slices,
        root_q_offsets,
        root_v_offsets,
        quat_q,
        quat_v,
        dof_bodies,
        dof_joints,
        q_labels,
        v_labels,
    )


def _allocate_articulation_dofs(
    root_indices: tuple[int, ...],
    root_body_ids: tuple[int, ...],
    root_motions: tuple[ArticulationRootMotion, ...],
    ordered_joint_ids: np.ndarray,
    joint_kinds: np.ndarray,
    child_indices: np.ndarray,
    d6_masks: tuple[tuple[bool, bool, bool], ...],
    d6_modes: tuple[D6RotationMode, ...],
    /,
) -> _AllocatedDofs:
    (
        nq,
        nv,
        root_q_slices,
        root_v_slices,
        root_q_offsets,
        root_v_offsets,
        quat_q,
        quat_v,
        dof_bodies,
        dof_joints,
        q_labels,
        v_labels,
    ) = _allocate_root_dofs(root_indices, root_body_ids, root_motions)

    configuration_offsets = [nq]
    velocity_offsets = [nv]
    configuration_slices: list[slice] = []
    velocity_slices: list[slice] = []
    edge_q_offsets: list[int] = []
    edge_q_widths: list[int] = []
    edge_v_offsets: list[int] = []
    edge_v_widths: list[int] = []
    edge_dofs: list[int] = []
    hinge_q: list[int] = []
    hinge_v: list[int] = []
    for edge, kind_val in enumerate(joint_kinds.tolist()):
        kind = int(kind_val)
        joint_id = int(ordered_joint_ids[edge])
        qw, vw, edge_q_lbls, edge_v_lbls = _edge_widths_and_labels(
            kind, joint_id, d6_masks[edge], d6_modes[edge]
        )
        edge_q_offsets.append(nq)
        edge_q_widths.append(qw)
        edge_v_offsets.append(nv)
        edge_v_widths.append(vw)
        configuration_slices.append(slice(nq, nq + qw))
        velocity_slices.append(slice(nv, nv + vw))
        edge_dofs.append(-1 if qw == 0 else nq)
        if kind == int(RigidJointKind.HINGE):
            hinge_q.append(nq)
            hinge_v.append(nv)
        if qw == vw + 1 and qw >= 4:
            quat_q.append((nq + qw - 4, nq + qw))
            quat_v.append((nv + vw - 3, nv + vw))
        if vw > 0:
            dof_bodies.extend([int(child_indices[edge])] * vw)
            dof_joints.extend([edge] * vw)
        q_labels.extend(edge_q_lbls)
        v_labels.extend(edge_v_lbls)
        nq += qw
        nv += vw
        configuration_offsets.append(nq)
        velocity_offsets.append(nv)

    state_components = tuple(
        [f"q:{label}" for label in q_labels] + [f"v:{label}" for label in v_labels]
    )
    local_components = tuple(
        [f"delta_q:{label}" for label in v_labels]
        + [f"delta_v:{label}" for label in v_labels]
    )
    tangent_components = tuple(
        [f"q_rate:{label}" for label in v_labels]
        + [f"v_rate:{label}" for label in v_labels]
    )
    input_components = tuple(f"tau:{label}" for label in v_labels)
    return _AllocatedDofs(
        nq=nq,
        nv=nv,
        root_q_slices=tuple(root_q_slices),
        root_v_slices=tuple(root_v_slices),
        root_q_offsets=tuple(root_q_offsets),
        root_v_offsets=tuple(root_v_offsets),
        configuration_offsets=configuration_offsets,
        velocity_offsets=velocity_offsets,
        configuration_slices=tuple(configuration_slices),
        velocity_slices=tuple(velocity_slices),
        edge_q_offsets=tuple(edge_q_offsets),
        edge_q_widths=tuple(edge_q_widths),
        edge_v_offsets=tuple(edge_v_offsets),
        edge_v_widths=tuple(edge_v_widths),
        edge_dofs=tuple(edge_dofs),
        hinge_q_indices=tuple(hinge_q),
        hinge_v_indices=tuple(hinge_v),
        quaternion_q_slices=tuple(quat_q),
        quaternion_v_slices=tuple(quat_v),
        dof_bodies=dof_bodies,
        dof_joints=dof_joints,
        state_components=state_components,
        local_components=local_components,
        tangent_components=tangent_components,
        input_components=input_components,
    )


def _build_articulation_layouts(
    allocated: _AllocatedDofs, prepared_id: str, /
) -> tuple[StateLayout | None, InputLayout | None]:
    from ...dynamics._layout import InputLayout, StateLayout

    state_size = allocated.nq + allocated.nv
    if state_size == 0:
        return None, None
    tangent_size = 2 * allocated.nv
    geometry = _ReducedArticulationStateGeometry(
        state_size,
        allocated.nq,
        allocated.hinge_q_indices,
        f"state-geometry:reduced-articulation:{prepared_id}",
        nv=allocated.nv,
        hinge_v_indices=allocated.hinge_v_indices,
        quaternion_q_slices=allocated.quaternion_q_slices,
        quaternion_v_slices=allocated.quaternion_v_slices,
    )
    state_layout = StateLayout(
        (state_size,),
        axes=("articulation_state",),
        component_names=allocated.state_components,
        geometry=geometry,
        local_space=ArraySpace((tangent_size,)),
        tangent_space=ArraySpace((tangent_size,)),
        local_component_names=allocated.local_components,
        tangent_component_names=allocated.tangent_components,
        layout_id=f"state-layout:reduced-articulation:{prepared_id}",
    )
    input_layout = InputLayout(
        (allocated.nv,),
        axes=("generalized_input",),
        component_names=allocated.input_components,
        roles="control",
        layout_id=f"input-layout:reduced-articulation:{prepared_id}",
    )
    return state_layout, input_layout


def _skew(value: Array, /) -> Array:
    x, y, z = value[..., 0], value[..., 1], value[..., 2]
    zero = jnp.zeros_like(x)
    return jnp.stack(
        (zero, -z, y, z, zero, -x, -y, x, zero),
        axis=-1,
    ).reshape(value.shape[:-1] + (3, 3))


def _build_d6_subspace_row(
    q0: int,
    mask: tuple[bool, bool, bool],
    mode: D6RotationMode,
    max_d: int,
    nq: int,
    /,
) -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    int,
]:
    """Static gather row for a single D6 joint edge."""

    pool = [0] * max_d
    col_mode = [0] * max_d
    trans_dir = [0, 0, 0]
    trans_q = [nq, nq, nq]
    euler2_q = nq
    cursor = 0
    for axis_idx, enabled in enumerate(mask):
        if enabled:
            pool[cursor] = 4 + axis_idx
            col_mode[cursor] = 1
            trans_dir[cursor] = 1 + axis_idx
            trans_q[cursor] = q0 + cursor
            cursor += 1
    n_t = cursor
    match mode:
        case "none":
            pass
        case "axial-1":
            pool[cursor] = 6
            col_mode[cursor] = 2
        case "euler-2":
            euler2_q = q0 + n_t
            pool[cursor] = 4
            col_mode[cursor] = 2
            pool[cursor + 1] = 7
            col_mode[cursor + 1] = 2
        case "spherical":
            for axis_idx in range(3):
                pool[cursor + axis_idx] = 4 + axis_idx
                col_mode[cursor + axis_idx] = 2
        case unknown:
            assert_never(unknown)
    return tuple(pool), tuple(col_mode), tuple(trans_dir), tuple(trans_q), euler2_q


def _build_edge_subspace_row(
    kind: int,
    q0: int,
    mask: tuple[bool, bool, bool],
    mode: D6RotationMode,
    max_d: int,
    nq: int,
    /,
) -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    int,
]:
    """Static gather row for one articulation edge of any joint kind."""

    if kind == int(RigidJointKind.D6):
        return _build_d6_subspace_row(q0, mask, mode, max_d, nq)
    pool = [0] * max_d
    col_mode = [0] * max_d
    trans_dir = [0, 0, 0]
    trans_q = [nq, nq, nq]
    if kind == int(RigidJointKind.HINGE):
        pool[0] = 0
        col_mode[0] = 2
    elif kind == int(RigidJointKind.PRISMATIC):
        pool[0] = 0
        col_mode[0] = 1
        trans_dir[0] = 0
        trans_q[0] = q0
    elif kind == int(RigidJointKind.BALL):
        for axis_idx in range(3):
            pool[axis_idx] = 1 + axis_idx
            col_mode[axis_idx] = 2
    elif kind != int(RigidJointKind.FIXED):
        raise ValueError(f"Unsupported articulation edge joint kind: {kind}.")
    return tuple(pool), tuple(col_mode), tuple(trans_dir), tuple(trans_q), nq


def _build_subspace_tables(
    kinds: tuple[int, ...],
    q_offsets: tuple[int, ...],
    d6_masks: tuple[tuple[bool, bool, bool], ...],
    d6_modes: tuple[D6RotationMode, ...],
    max_d: int,
    nq: int,
    /,
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
]:
    """Static gather tables enabling fully vectorized ``joint_subspaces_world``."""

    pool_rows: list[tuple[int, ...]] = []
    mode_rows: list[tuple[int, ...]] = []
    trans_dir_rows: list[tuple[int, ...]] = []
    trans_q_rows: list[tuple[int, ...]] = []
    euler2_q_indices: list[int] = []
    for kind, q0, mask, mode in zip(kinds, q_offsets, d6_masks, d6_modes, strict=True):
        pool, col_mode, trans_dir, trans_q, euler2_q = _build_edge_subspace_row(
            kind, q0, mask, mode, max_d, nq
        )
        pool_rows.append(pool)
        mode_rows.append(col_mode)
        trans_dir_rows.append(trans_dir)
        trans_q_rows.append(trans_q)
        euler2_q_indices.append(euler2_q)
    return (
        tuple(pool_rows),
        tuple(mode_rows),
        tuple(trans_dir_rows),
        tuple(trans_q_rows),
        tuple(euler2_q_indices),
    )


class PreparedReducedArticulation(StrictModule, NonTrainableState):
    """Prepared reduced-coordinate tree or forest with pure JAX runtime actions."""

    plan: ReducedArticulationPlan
    graph: PreparedRigidJointGraph
    reference_position: Array
    reference_orientation: Array
    body_ids: Array
    body_indices: Array
    joint_ids: Array
    joint_kinds: Array
    parent_indices: Array
    child_indices: Array
    dof_body_indices: Array
    dof_joint_indices: Array
    configuration_offsets: Array
    velocity_offsets: Array
    parent_reference_translation: Array
    parent_reference_rotation: Array
    parent_reference_orientation: Array
    parent_axes: Array
    parent_anchors: Array
    parent_frames: Array
    state_layout: StateLayout | None
    input_layout: InputLayout | None
    root_index: int = eqx.field(static=True)
    root_indices: tuple[int, ...] = eqx.field(static=True)
    root_motions: tuple[ArticulationRootMotion, ...] = eqx.field(static=True)
    root_body_ids: tuple[int, ...] = eqx.field(static=True)
    root_q_slices: tuple[slice, ...] = eqx.field(static=True)
    root_v_slices: tuple[slice, ...] = eqx.field(static=True)
    loop_joint_ids: tuple[int, ...] = eqx.field(static=True)
    quaternion_q_slices: tuple[tuple[int, int], ...] = eqx.field(static=True)
    quaternion_v_slices: tuple[tuple[int, int], ...] = eqx.field(static=True)
    edge_q_widths: tuple[int, ...] = eqx.field(static=True)
    edge_v_widths: tuple[int, ...] = eqx.field(static=True)
    edge_d6_translation_masks: tuple[tuple[bool, bool, bool], ...] = eqx.field(
        static=True
    )
    edge_d6_rotation_modes: tuple[D6RotationMode, ...] = eqx.field(static=True)
    nq: int = eqx.field(static=True)
    nv: int = eqx.field(static=True)
    configuration_slice: slice = eqx.field(static=True)
    velocity_slice: slice = eqx.field(static=True)
    joint_configuration_slices: tuple[slice, ...] = eqx.field(static=True)
    joint_velocity_slices: tuple[slice, ...] = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)
    _parent_order: tuple[int, ...] = eqx.field(static=True)
    _child_order: tuple[int, ...] = eqx.field(static=True)
    _kind_order: tuple[int, ...] = eqx.field(static=True)
    _edge_dof_order: tuple[int, ...] = eqx.field(static=True)
    _edge_q_offsets: tuple[int, ...] = eqx.field(static=True)
    _edge_v_offsets: tuple[int, ...] = eqx.field(static=True)
    _root_q_offsets: tuple[int, ...] = eqx.field(static=True)
    _root_v_offsets: tuple[int, ...] = eqx.field(static=True)
    _hinge_dof_indices: tuple[int, ...] = eqx.field(static=True)
    _hinge_v_indices: tuple[int, ...] = eqx.field(static=True)
    _linear_segments: tuple[tuple[int, int, int, int], ...] = eqx.field(static=True)
    _body_id_order: tuple[int, ...] = eqx.field(static=True)
    _body_index_order: tuple[int, ...] = eqx.field(static=True)
    _subspace_pool_idx: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    _subspace_col_mode: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    _subspace_trans_dir_idx: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    _subspace_trans_q_idx: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    _subspace_euler2_q_idx: tuple[int, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: ReducedArticulationPlan,
        graph: PreparedRigidJointGraph,
        reference: RigidBodyKinematics,
        /,
    ) -> None:
        bodies = _validate_reference_kinematics(graph, reference)
        body_id_values = np.asarray(bodies.particles.particle_ids, dtype=np.int64)
        active = np.asarray(bodies.particles.active_mask, dtype=np.bool_)
        fixed = np.asarray(bodies.fixed_mask, dtype=np.bool_)
        body_index_by_id = {
            int(identifier): index for index, identifier in enumerate(body_id_values)
        }
        root_indices = _resolve_active_roots(plan, body_index_by_id, active, fixed)

        parent_ids = np.asarray(plan.parent_body_ids, dtype=np.int64)
        child_ids = np.asarray(plan.child_body_ids, dtype=np.int64)
        joint_ids = np.asarray(plan.joint_ids, dtype=np.int64)
        missing_body_ids = sorted(
            {
                int(identifier)
                for identifier in np.concatenate((parent_ids, child_ids))
                if int(identifier) not in body_index_by_id
                or not active[body_index_by_id[int(identifier)]]
            }
        )
        if missing_body_ids:
            raise ValueError(
                "Articulation body ID is absent from active rigid-body support."
            )
        parent_plan_indices = np.asarray(
            [body_index_by_id[int(identifier)] for identifier in parent_ids],
            dtype=np.int32,
        )
        child_plan_indices = np.asarray(
            [body_index_by_id[int(identifier)] for identifier in child_ids],
            dtype=np.int32,
        )

        joint_by_id = _collect_graph_joints(graph)
        kinds_plan, rows_plan = _validate_plan_joints(
            plan, joint_ids, joint_by_id, parent_plan_indices, child_plan_indices
        )
        body_order, edge_order = _order_articulation_forest(
            root_indices, parent_plan_indices, child_plan_indices, active
        )

        parent_indices = parent_plan_indices[edge_order]
        child_indices = child_plan_indices[edge_order]
        ordered_joint_ids = joint_ids[edge_order]
        joint_kinds = np.asarray(
            [kinds_plan[edge] for edge in edge_order], dtype=np.int32
        )
        ordered_rows = [rows_plan[edge] for edge in edge_order]
        (
            reference_translation,
            reference_rotation,
            reference_orientation,
            axes,
            anchors,
            frames,
            d6_masks,
            d6_modes,
        ) = _prepare_edge_geometry(
            graph,
            reference,
            edge_order,
            ordered_rows,
            kinds_plan,
            parent_indices,
            child_indices,
        )
        allocated = _allocate_articulation_dofs(
            root_indices,
            plan.root_body_ids,
            plan.root_motions,
            ordered_joint_ids,
            joint_kinds,
            child_indices,
            d6_masks,
            d6_modes,
        )

        prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-reduced-articulation",
                "plan": plan.plan_id,
                "graph": graph.prepared_id,
                "root_indices": list(root_indices),
                "root_motions": list(plan.root_motions),
                "loop_joint_ids": list(plan.loop_joint_ids),
                "d6_masks": [list(mask) for mask in d6_masks],
                "d6_modes": list(d6_modes),
                "topology": array_tree_fingerprint(
                    {
                        "body_ids": body_id_values[np.asarray(body_order)],
                        "joint_ids": ordered_joint_ids,
                        "joint_kinds": joint_kinds,
                        "parent_indices": parent_indices,
                        "child_indices": child_indices,
                        "parent_reference_translation": reference_translation,
                        "parent_reference_rotation": reference_rotation,
                        "parent_axes": axes,
                        "parent_anchors": anchors,
                        "parent_frames": frames,
                    }
                ),
            }
        )
        state_layout, input_layout = _build_articulation_layouts(allocated, prepared_id)
        linear_segments = _linear_segments_from_quaternions(
            allocated.nq,
            allocated.nv,
            allocated.quaternion_q_slices,
            allocated.quaternion_v_slices,
        )

        self.plan = plan
        self.graph = graph
        self.reference_position = jnp.asarray(reference.position)
        self.reference_orientation = jnp.asarray(reference.orientation)
        self.body_ids = jnp.asarray(body_id_values[np.asarray(body_order)])
        self.body_indices = jnp.asarray(body_order, dtype=jnp.int32)
        self.joint_ids = jnp.asarray(ordered_joint_ids)
        self.joint_kinds = jnp.asarray(joint_kinds)
        self.parent_indices = jnp.asarray(parent_indices)
        self.child_indices = jnp.asarray(child_indices)
        self.dof_body_indices = jnp.asarray(allocated.dof_bodies, dtype=jnp.int32)
        self.dof_joint_indices = jnp.asarray(allocated.dof_joints, dtype=jnp.int32)
        self.configuration_offsets = jnp.asarray(
            allocated.configuration_offsets, dtype=jnp.int32
        )
        self.velocity_offsets = jnp.asarray(allocated.velocity_offsets, dtype=jnp.int32)
        self.parent_reference_translation = jnp.asarray(reference_translation)
        self.parent_reference_rotation = jnp.asarray(reference_rotation)
        self.parent_reference_orientation = jnp.asarray(reference_orientation)
        self.parent_axes = jnp.asarray(axes)
        self.parent_anchors = jnp.asarray(anchors)
        self.parent_frames = jnp.asarray(frames)
        self.state_layout = state_layout
        self.input_layout = input_layout
        self.root_index = root_indices[0]
        self.root_indices = root_indices
        self.root_motions = plan.root_motions
        self.root_body_ids = plan.root_body_ids
        self.root_q_slices = allocated.root_q_slices
        self.root_v_slices = allocated.root_v_slices
        self.loop_joint_ids = plan.loop_joint_ids
        self.quaternion_q_slices = allocated.quaternion_q_slices
        self.quaternion_v_slices = allocated.quaternion_v_slices
        self.edge_q_widths = allocated.edge_q_widths
        self.edge_v_widths = allocated.edge_v_widths
        self.edge_d6_translation_masks = d6_masks
        self.edge_d6_rotation_modes = d6_modes
        self.nq = allocated.nq
        self.nv = allocated.nv
        self.configuration_slice = slice(0, allocated.nq)
        self.velocity_slice = slice(allocated.nq, allocated.nq + allocated.nv)
        self.joint_configuration_slices = allocated.configuration_slices
        self.joint_velocity_slices = allocated.velocity_slices
        self.prepared_id = prepared_id
        self._parent_order = tuple(int(index) for index in parent_indices)
        self._child_order = tuple(int(index) for index in child_indices)
        self._kind_order = tuple(int(value) for value in joint_kinds)
        self._edge_dof_order = allocated.edge_dofs
        self._edge_q_offsets = allocated.edge_q_offsets
        self._edge_v_offsets = allocated.edge_v_offsets
        self._root_q_offsets = allocated.root_q_offsets
        self._root_v_offsets = allocated.root_v_offsets
        self._hinge_dof_indices = allocated.hinge_q_indices
        self._hinge_v_indices = allocated.hinge_v_indices
        self._linear_segments = linear_segments
        # Host execution metadata: exact original IDs as Python integers. The
        # scientific payload remains the dynamic ``body_ids`` array.
        self._body_id_order = tuple(
            int(identifier) for identifier in body_id_values[np.asarray(body_order)]
        )
        self._body_index_order = tuple(body_order)
        max_d = max(allocated.edge_v_widths, default=1) if allocated.edge_v_widths else 1
        (
            self._subspace_pool_idx,
            self._subspace_col_mode,
            self._subspace_trans_dir_idx,
            self._subspace_trans_q_idx,
            self._subspace_euler2_q_idx,
        ) = _build_subspace_tables(
            self._kind_order,
            allocated.edge_q_offsets,
            d6_masks,
            d6_modes,
            max_d,
            allocated.nq,
        )

    @property
    def edge_count(self) -> int:
        return len(self._kind_order)

    @property
    def state_size(self) -> int:
        return self.nq + self.nv

    @property
    def hinge_dof_indices(self) -> tuple[int, ...]:
        """Configuration indices of hinge coordinates, in DOF order."""

        return self._hinge_dof_indices

    @property
    def has_free_roots(self) -> bool:
        return any(motion == "free" for motion in self.root_motions)

    @property
    def free_root_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, motion in zip(self.root_indices, self.root_motions, strict=True)
            if motion == "free"
        )

    @property
    def has_multi_dof_joints(self) -> bool:
        return any(
            kind in (int(RigidJointKind.BALL), int(RigidJointKind.D6))
            for kind in self._kind_order
        )

    @property
    def is_scalar_fixed_tree(self) -> bool:
        return not self.has_free_roots and not self.has_multi_dof_joints

    @property
    def max_edge_velocity_width(self) -> int:
        return max(self.edge_v_widths, default=1) if self.edge_v_widths else 1

    @property
    def generalized_velocity_space(self) -> ArraySpace:
        """Generalized velocity space shared by Jacobian and mass operators."""

        return ArraySpace(
            (self.nv,),
            dtype=self.reference_position.dtype,
            space_id=f"{self.prepared_id}:generalized-velocity",
        )

    @property
    def generalized_effort_space(self) -> DualSpace:
        """True dual of `generalized_velocity_space`: generalized effort/impulse."""

        return DualSpace(self.generalized_velocity_space)

    @property
    def parent_reference_transforms(self) -> Array:
        upper = jnp.concatenate(
            (
                self.parent_reference_rotation,
                self.parent_reference_translation[..., None],
            ),
            axis=-1,
        )
        bottom = jnp.broadcast_to(
            jnp.asarray([0.0, 0.0, 0.0, 1.0], dtype=upper.dtype),
            (self.edge_count, 1, 4),
        )
        return jnp.concatenate((upper, bottom), axis=-2)

    def _configuration(self, value: ArrayLike, name: str, /) -> Array:
        configuration = jnp.asarray(value, dtype=self.reference_position.dtype)
        if configuration.shape != (self.nq,):
            raise ValueError(f"{name} must have shape {(self.nq,)}.")
        return configuration

    def _velocity(self, value: ArrayLike, name: str, /) -> Array:
        velocity = jnp.asarray(value, dtype=self.reference_position.dtype)
        if velocity.shape != (self.nv,):
            raise ValueError(f"{name} must have shape {(self.nv,)}.")
        return velocity

    def zero_configuration(self, /) -> Array:
        dtype = self.reference_position.dtype
        q = jnp.zeros((self.nq,), dtype=dtype)
        identity = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=dtype)
        for qs, qe in self.quaternion_q_slices:
            q = q.at[qs:qe].set(identity)
        return q

    def reference_configuration(self, /) -> Array:
        q = self.zero_configuration()
        for root_idx, motion, rq_slice in zip(
            self.root_indices, self.root_motions, self.root_q_slices, strict=True
        ):
            if motion == "free":
                q = q.at[rq_slice.start : rq_slice.start + 3].set(
                    self.reference_position[root_idx]
                )
                q = q.at[rq_slice.start + 3 : rq_slice.stop].set(
                    self.reference_orientation[root_idx]
                )
        return q

    def reference_state(self, /) -> ReducedArticulationState:
        return ReducedArticulationState(
            self.reference_configuration(),
            jnp.zeros((self.nv,), dtype=self.reference_position.dtype),
        )

    def pack_state(
        self,
        state_or_configuration: ReducedArticulationState | ArrayLike,
        velocity: ArrayLike | None = None,
        /,
    ) -> Array:
        if isinstance(state_or_configuration, ReducedArticulationState):
            if velocity is not None:
                raise ValueError("velocity must be omitted when packing a state object.")
            configuration = self._configuration(
                state_or_configuration.configuration, "State configuration"
            )
            velocity_array = self._velocity(
                state_or_configuration.velocity, "State velocity"
            )
        else:
            if velocity is None:
                raise TypeError(
                    "velocity is required when packing a configuration array."
                )
            configuration = self._configuration(state_or_configuration, "Configuration")
            velocity_array = self._velocity(velocity, "Velocity")
        return jnp.concatenate((configuration, velocity_array))

    def unpack_state(self, packed: ArrayLike, /) -> ReducedArticulationState:
        value = jnp.asarray(packed, dtype=self.reference_position.dtype)
        if value.shape != (self.state_size,):
            raise ValueError(
                f"Packed articulation state must have shape {(self.state_size,)}."
            )
        return ReducedArticulationState(
            value[self.configuration_slice], value[self.velocity_slice]
        )

    def integrate_configuration(
        self,
        configuration: ArrayLike,
        velocity: ArrayLike,
        step_size: ArrayLike = 1.0,
        /,
    ) -> Array:
        point = self._configuration(configuration, "Configuration")
        tangent = self._velocity(velocity, "Generalized velocity")
        step = jnp.asarray(step_size, dtype=point.dtype)
        if step.shape != ():
            raise ValueError("step_size must be scalar.")
        return _configuration_increment_manifold(
            point,
            tangent,
            step,
            self._hinge_dof_indices,
            self._linear_segments,
            self.quaternion_q_slices,
            self.quaternion_v_slices,
        )

    def configuration_difference(
        self, reference: ArrayLike, point: ArrayLike, /
    ) -> Array:
        reference_array = self._configuration(reference, "Reference configuration")
        point_array = self._configuration(point, "Point configuration")
        return _configuration_delta_manifold(
            reference_array,
            point_array,
            self._hinge_v_indices,
            self._linear_segments,
            self.quaternion_q_slices,
            self.quaternion_v_slices,
            self.nv,
        )

    def configuration_velocity_map(
        self, configuration: ArrayLike, velocity: ArrayLike, /
    ) -> Array:
        """Map ``(q, v)`` to exact configuration time derivative ``q_dot`` ``(nq,)``."""

        point = self._configuration(configuration, "Configuration")
        tangent = self._velocity(velocity, "Generalized velocity")
        return _configuration_velocity_map_topology(
            self._kinematic_topology(), point, tangent
        )

    @property
    def child_anchors(self) -> Array:
        """Joint anchors in each child body's local frame: ``-R_rel0ᵀ (t_0 - p_joint_p)``."""

        arm = self.parent_reference_translation - self.parent_anchors
        rel_rot = quaternion_rotation_matrix(self.parent_reference_orientation)
        return -contract("eji,ej->ei", rel_rot, arm)

    def joint_subspaces_world(
        self,
        configuration: ArrayLike,
        position: ArrayLike | None = None,
        orientation: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        """Return world-frame edge motion subspaces ``(E, 6, max_d)`` and transforms ``(E, 6, 6)``."""

        q = self._configuration(configuration, "Configuration")
        dtype = q.dtype
        if position is None or orientation is None:
            pos, orient = self._poses(q)
        else:
            pos = jnp.asarray(position, dtype=dtype)
            orient = jnp.asarray(orientation, dtype=dtype)
            capacity = self.graph.bodies.capacity
            if pos.shape != (capacity, 3) or orient.shape != (capacity, 4):
                raise ValueError(
                    "position and orientation must match rigid-body capacity shapes."
                )
        max_d = max(1, self.max_edge_velocity_width)
        edge_count = self.edge_count
        if edge_count == 0:
            return (
                jnp.zeros((0, 6, max_d), dtype=dtype),
                jnp.zeros((0, 6, 6), dtype=dtype),
            )
        rotation = quaternion_rotation_matrix(orient)
        parent = self.parent_indices
        child = self.child_indices
        parent_rot = rotation[parent]
        child_rot = rotation[child]
        child_anc = self.child_anchors.astype(dtype)
        parent_anc = self.parent_anchors.astype(dtype)
        parent_axes = self.parent_axes.astype(dtype)
        parent_frames = self.parent_frames.astype(dtype)

        q_pad = jnp.concatenate((q, jnp.zeros((1,), dtype=dtype)))
        edge_idx = jnp.arange(edge_count, dtype=jnp.int32)
        trans_dir_idx = jnp.asarray(self._subspace_trans_dir_idx, dtype=jnp.int32)
        trans_q_idx = jnp.asarray(self._subspace_trans_q_idx, dtype=jnp.int32)
        euler2_q_idx = jnp.asarray(self._subspace_euler2_q_idx, dtype=jnp.int32)
        pool_idx = jnp.asarray(self._subspace_pool_idx, dtype=jnp.int32)
        col_mode = jnp.asarray(self._subspace_col_mode, dtype=jnp.int32)

        parent_dir_pool = jnp.stack(
            (
                parent_axes,
                parent_frames[:, :, 0],
                parent_frames[:, :, 1],
                parent_frames[:, :, 2],
            ),
            axis=1,
        )
        trans_dirs = parent_dir_pool[edge_idx[:, None], trans_dir_idx]
        trans_q = q_pad[trans_q_idx]
        shift_p = contract("ek,eki->ei", trans_q, trans_dirs)
        slide_c = contract(
            "eji,ej->ei", child_rot, contract("eij,ej->ei", parent_rot, shift_p)
        )
        displacement = compute_link_rw(
            parent_rot, child_rot, parent_anc, child_anc, slide_c
        )
        identity = jnp.broadcast_to(jnp.eye(6, dtype=dtype), (edge_count, 6, 6))
        transforms = identity.at[:, :3, 3:].set(-_skew(displacement))

        frame_world = parent_rot @ parent_frames
        axis_world = contract("eij,ej->ei", parent_rot, parent_axes)
        q_rx = q_pad[euler2_q_idx]
        r_x = quaternion_rotation_matrix(
            jax.vmap(_quaternion_increment)(parent_frames[:, :, 0] * q_rx[:, None])
        )
        euler2_y_world = contract(
            "eij,ej->ei", parent_rot, contract("eij,ej->ei", r_x, parent_frames[:, :, 1])
        )
        axis_pool = jnp.stack(
            (
                axis_world,
                parent_rot[:, :, 0],
                parent_rot[:, :, 1],
                parent_rot[:, :, 2],
                frame_world[:, :, 0],
                frame_world[:, :, 1],
                frame_world[:, :, 2],
                euler2_y_world,
            ),
            axis=1,
        )
        selected_axis = axis_pool[edge_idx[:, None], pool_idx]
        lever = -contract("eij,ej->ei", child_rot, child_anc)
        lin_rot = jnp.cross(selected_axis, lever[:, None, :])
        zeros = jnp.zeros_like(selected_axis)
        linear = jnp.where(
            (col_mode == 1)[..., None],
            selected_axis,
            jnp.where((col_mode == 2)[..., None], lin_rot, zeros),
        )
        angular = jnp.where((col_mode == 2)[..., None], selected_axis, zeros)
        subspaces = jnp.concatenate((linear, angular), axis=-1).swapaxes(-1, -2)
        return subspaces, transforms

    def _kinematic_topology(self, /) -> KinematicTopology:
        """Static tree or forest of the host edge and root order."""

        if self.is_scalar_fixed_tree:
            return KinematicTopology(
                self._kind_order,
                self._edge_dof_order,
                self._parent_order,
                self._child_order,
            )
        return KinematicTopology(
            self._kind_order,
            self._edge_dof_order,
            self._parent_order,
            self._child_order,
            q_offsets=self._edge_q_offsets,
            q_widths=self.edge_q_widths,
            v_offsets=self._edge_v_offsets,
            v_widths=self.edge_v_widths,
            root_indices=self.root_indices,
            root_motions=self.root_motions,
            root_q_offsets=self._root_q_offsets,
            root_v_offsets=self._root_v_offsets,
            d6_translation_masks=self.edge_d6_translation_masks,
            d6_rotation_modes=self.edge_d6_rotation_modes,
        )

    def _tree_geometry(self, /) -> tuple[Array, Array, Array, Array, Array, Array]:
        return (
            self.reference_position,
            self.reference_orientation,
            self.parent_reference_translation,
            self.parent_reference_orientation,
            self.parent_axes,
            self.parent_anchors,
        )

    def _poses(self, configuration: Array, /) -> tuple[Array, Array]:
        return articulated_poses(
            self._kinematic_topology(),
            *self._tree_geometry(),
            configuration,
            frames=None if self.is_scalar_fixed_tree else self.parent_frames,
        )

    def _body_velocity_from_poses(
        self,
        generalized_velocity: Array,
        position: Array,
        orientation: Array,
        /,
        *,
        configuration: Array | None = None,
    ) -> Array:
        return articulated_body_velocity(
            self._kinematic_topology(),
            self.parent_axes,
            self.parent_anchors,
            position,
            orientation,
            generalized_velocity[None],
            frames=None if self.is_scalar_fixed_tree else self.parent_frames,
            configuration=configuration,
            child_anchors=self.child_anchors,
        )[0]

    def _motion(
        self, configuration: Array, rates: Array, directions: Array, /
    ) -> tuple[Array, Array, Array, Array]:
        """Poses plus ``(K, C, 6)`` twist and directional-derivative columns.

        ``rates`` ``(K, nv)`` and ``directions`` ``(K, nv)`` must already have
        the configuration dtype. Column ``k`` is ``J(q) rates[k]`` and the
        ``jax.jvp`` of ``q -> J(q) rates[k]`` along the configuration tangent
        of ``directions[k]``; columns are independent.
        """

        return articulated_motion(
            self._kinematic_topology(),
            *self._tree_geometry(),
            configuration,
            rates,
            directions,
            frames=self.parent_frames,
        )

    @staticmethod
    def _homogeneous_transforms(position: Array, orientation: Array, /) -> Array:
        rotation = quaternion_rotation_matrix(orientation)
        upper = jnp.concatenate((rotation, position[..., None]), axis=-1)
        bottom = jnp.broadcast_to(
            jnp.asarray([0.0, 0.0, 0.0, 1.0], dtype=position.dtype),
            position.shape[:-1] + (1, 4),
        )
        return jnp.concatenate((upper, bottom), axis=-2)

    def _kinematics_from_motion(
        self,
        configuration: Array,
        generalized_velocity: Array,
        position: Array,
        orientation: Array,
        body_velocity: Array,
        /,
    ) -> ArticulationKinematics:
        """Assemble kinematics and finiteness evidence from evaluated motion."""

        bodies = RigidBodyKinematics(
            position,
            body_velocity[:, :3],
            orientation,
            body_velocity[:, 3:],
        )
        transforms = self._homogeneous_transforms(position, orientation)
        finite = (
            jnp.all(jnp.isfinite(configuration))
            & jnp.all(jnp.isfinite(generalized_velocity))
            & jnp.all(jnp.isfinite(position))
            & jnp.all(jnp.isfinite(orientation))
            & jnp.all(jnp.isfinite(body_velocity))
            & jnp.all(jnp.isfinite(transforms))
        )
        return ArticulationKinematics(bodies, transforms, finite, finite)

    def forward_kinematics(
        self,
        configuration: ArrayLike,
        velocity: ArrayLike | None = None,
        /,
    ) -> ArticulationKinematics:
        configuration_array = self._configuration(configuration, "Configuration")
        velocity_array = (
            jnp.zeros((self.nv,), dtype=configuration_array.dtype)
            if velocity is None
            else self._velocity(velocity, "Generalized velocity")
        )
        position, orientation = self._poses(configuration_array)
        body_velocity = self._body_velocity_from_poses(
            velocity_array,
            position,
            orientation,
            configuration=configuration_array,
        )
        return self._kinematics_from_motion(
            configuration_array, velocity_array, position, orientation, body_velocity
        )

    def body_transforms(self, configuration: ArrayLike, /) -> Array:
        configuration_array = self._configuration(configuration, "Configuration")
        position, orientation = self._poses(configuration_array)
        return self._homogeneous_transforms(position, orientation)

    def body_velocity_action(
        self, configuration: ArrayLike, generalized_velocity: ArrayLike, /
    ) -> Array:
        configuration_array = self._configuration(configuration, "Configuration")
        velocity_array = self._velocity(generalized_velocity, "Generalized velocity")
        position, orientation = self._poses(configuration_array)
        return self._body_velocity_from_poses(
            velocity_array,
            position,
            orientation,
            configuration=configuration_array,
        )

    def _body_index(self, body_id: int, /) -> int:
        if isinstance(body_id, bool) or not isinstance(body_id, Integral):
            raise TypeError("body_id must be an integer body ID.")
        identifier = int(body_id)
        if identifier not in self._body_id_order:
            raise ValueError("body_id is not part of this articulation.")
        order = self._body_id_order.index(identifier)
        return self._body_index_order[order]

    def body_transform(self, configuration: ArrayLike, body_id: int, /) -> Array:
        index = self._body_index(body_id)
        return self.body_transforms(configuration)[index]

    def frame_transform(
        self,
        configuration: ArrayLike,
        body_id: int,
        local_transform: ArrayLike | None = None,
        /,
    ) -> Array:
        body = self.body_transform(configuration, body_id)
        if local_transform is None:
            return body
        local = jnp.asarray(local_transform, dtype=body.dtype)
        if local.shape != (4, 4):
            raise ValueError("local_transform must be a body-to-frame 4x4 matrix.")
        return contract("ij,jk->ik", body, local)

    def body_jacobian_operator(
        self, configuration: ArrayLike, /
    ) -> FunctionLinearOperator:
        configuration_array = self._configuration(configuration, "Configuration")
        position, orientation = self._poses(configuration_array)
        source = self.generalized_velocity_space
        target = ArraySpace(
            (self.graph.bodies.capacity, 6), dtype=configuration_array.dtype
        )

        def action(generalized_velocity: Array) -> Array:
            return self._body_velocity_from_poses(
                generalized_velocity,
                position,
                orientation,
                configuration=configuration_array,
            )

        return FunctionLinearOperator(
            action,
            source=source,
            target=target,
            operator_id=f"{self.prepared_id}:body-jacobian",
        )

    def frame_jacobian_operator(
        self,
        configuration: ArrayLike,
        body_id: int,
        local_position: ArrayLike | None = None,
        /,
    ) -> FunctionLinearOperator:
        configuration_array = self._configuration(configuration, "Configuration")
        index = self._body_index(body_id)
        position, orientation = self._poses(configuration_array)
        local = (
            jnp.zeros((3,), dtype=configuration_array.dtype)
            if local_position is None
            else jnp.asarray(local_position, dtype=configuration_array.dtype)
        )
        if local.shape != (3,):
            raise ValueError("local_position must have body-frame shape (3,).")
        offset_world = contract(
            "ij,j->i", quaternion_rotation_matrix(orientation[index]), local
        )
        source = self.generalized_velocity_space
        target = ArraySpace((6,), dtype=configuration_array.dtype)

        def action(generalized_velocity: Array) -> Array:
            body_velocity = self._body_velocity_from_poses(
                generalized_velocity,
                position,
                orientation,
                configuration=configuration_array,
            )[index]
            frame_linear = body_velocity[:3] + jnp.cross(body_velocity[3:], offset_world)
            return jnp.concatenate((frame_linear, body_velocity[3:]))

        return FunctionLinearOperator(
            action,
            source=source,
            target=target,
            operator_id=(f"{self.prepared_id}:frame-jacobian:{int(body_id)}"),
        )

    @checked
    def body_load_pullback(
        self,
        configuration: ArrayLike,
        load: RigidBodyLoad,
        generalized_velocity: ArrayLike,
        /,
    ) -> tuple[Array, ArticulationDualityEvidence]:
        configuration_array = self._configuration(configuration, "Configuration")
        velocity_array = self._velocity(generalized_velocity, "Generalized velocity")
        force = jnp.asarray(load.force, dtype=configuration_array.dtype)
        torque = jnp.asarray(load.torque, dtype=configuration_array.dtype)
        expected = (self.graph.bodies.capacity, 3)
        if force.shape != expected or torque.shape != expected:
            raise ValueError(
                "Rigid-body load arrays must have body-capacity shape (N,3)."
            )
        position, orientation = self._poses(configuration_array)
        return self._body_load_pullback_from_poses(
            configuration_array, velocity_array, force, torque, position, orientation
        )

    def _body_load_pullback_from_poses(
        self,
        configuration: Array,
        generalized_velocity: Array,
        force: Array,
        torque: Array,
        position: Array,
        orientation: Array,
        /,
    ) -> tuple[Array, ArticulationDualityEvidence]:
        """Pull validated body loads back through ``J(q)ᵀ`` at evaluated poses."""

        wrench = jnp.concatenate((force, torque), axis=-1)

        def velocity_action(value: Array) -> Array:
            return self._body_velocity_from_poses(
                value,
                position,
                orientation,
                configuration=configuration,
            )

        body_velocity = velocity_action(generalized_velocity)
        transpose_action = jax.linear_transpose(
            velocity_action,
            jnp.zeros((self.nv,), dtype=configuration.dtype),
        )
        generalized_load = transpose_action(wrench)[0]
        body_power = jnp.sum(body_velocity * wrench)
        generalized_power = jnp.sum(generalized_velocity * generalized_load)
        residual = body_power - generalized_power
        scale = jnp.maximum(
            1.0, jnp.maximum(jnp.abs(body_power), jnp.abs(generalized_power))
        )
        tolerance = jnp.finfo(configuration.dtype).eps * max(
            64, 8 * self.graph.bodies.capacity * 6 * max(self.nv, 1)
        )
        finite = (
            jnp.all(jnp.isfinite(configuration))
            & jnp.all(jnp.isfinite(generalized_velocity))
            & jnp.all(jnp.isfinite(wrench))
            & jnp.all(jnp.isfinite(body_velocity))
            & jnp.all(jnp.isfinite(generalized_load))
            & jnp.all(
                jnp.isfinite(jnp.stack((body_power, generalized_power, residual, scale)))
            )
        )
        evidence = ArticulationDualityEvidence(
            body_power,
            generalized_power,
            residual,
            scale,
            finite,
            finite & (jnp.abs(residual) <= tolerance * scale),
            self.prepared_id,
        )
        return generalized_load, evidence


__all__ = [
    "ArticulationDualityEvidence",
    "ArticulationKinematics",
    "ArticulationRootMotion",
    "PreparedReducedArticulation",
    "ReducedArticulationPlan",
    "ReducedArticulationState",
    "compute_link_rw",
]
