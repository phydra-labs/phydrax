#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Generic mechanical contact-manifold history on device.

A :class:`ContactManifoldState` retains, per canonical route key of one
static route catalogue, the last witness geometry, contact frame, warm-start
impulse, fixed-branch label, accumulated slip, age, retention and material
revision.  Updates are device sorted-key joins with deterministic birth,
death, retention and eviction; active-history overflow, duplicate keys,
stale geometry revisions and nonfinite history refuse.  Warm starts and slip
history are transported through the physical world vectors into the new
contact frame.  The state is mechanical impulse history; closure-law route
state (:mod:`._route_state`) and monolithic lagged friction remain distinct.
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import assert_never, final, NamedTuple

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import DTypeLike

from phydrax.ein import contract

from ..._admissibility import safe_norm
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import finite_real_scalar, positive_finite_float, positive_integer
from ...discretization.contact._distance import contact_tangent_basis
from ...discretization.contact._face_clipping import reduce_contact_manifold_4pt
from ...discretization.particle._rigid_body import (
    _normalize_quaternion,
    _quaternion_conjugate,
    _quaternion_increment,
    _quaternion_multiply,
    _quaternion_relative_rotation_vector,
    quaternion_rotation_matrix,
)
from ...typing import ConvertibleToArray, parse
from ._cone import ContactConeBranch
from ._route_state import match_route_keys


class ContactFrameTransport(IntEnum):
    """How retained local vectors follow a changed contact frame.

    ``NORMAL_PARALLEL`` rotates the physical world vector by the minimal
    rotation carrying the old normal onto the new one, then expresses it in the
    new tangent basis; an exactly reversed normal has no defined transport and
    resets that route's history.  ``MATERIAL_FRAME`` declares that both frames
    are attached to the same material carrier (for example frames built from
    body-fixed axes); the world vector then follows the carrier rotation
    ``F_new F_old^T`` and local components are preserved.  ``SE3_ANCHORED``
    transports two body-local material anchors rigidly through each body's
    SE(3) pose, evaluates the exact tangential anchor separation in the new
    contact basis, and transports warm-start impulses through the symmetric
    relative carrier frame.
    """

    NORMAL_PARALLEL = 0
    MATERIAL_FRAME = 1
    SE3_ANCHORED = 2


@final
class ContactManifoldPolicy(StrictModule, NonTrainableState):
    """Retention and frame-transport policy of a mechanical contact manifold.

    An inactive record survives ``retention_steps - 1`` further updates before
    it dies; active records always take priority and active overflow refuses.
    ``frame_transport`` declares how retained impulses and slips follow a
    changed contact frame.  When ``anchor_stiffness`` is provided (in N/m),
    ``SE3_ANCHORED`` updates also report the active anchored elastic energy.
    """

    retention_steps: int = eqx.field(static=True)
    frame_transport: ContactFrameTransport = eqx.field(static=True)
    anchor_stiffness: float | None = eqx.field(static=True)

    def __init__(
        self,
        *,
        retention_steps: int = 2,
        frame_transport: ContactFrameTransport = ContactFrameTransport.NORMAL_PARALLEL,
        anchor_stiffness: float | None = None,
    ) -> None:
        steps = int(retention_steps)
        if steps < 0:
            raise ValueError("retention_steps must be nonnegative.")
        transport = parse(frame_transport, ContactFrameTransport, "frame_transport")
        stiffness: float | None
        if anchor_stiffness is None:
            stiffness = None
        else:
            if isinstance(anchor_stiffness, bool):
                raise TypeError("anchor_stiffness must be a real float or None.")
            stiffness = float(anchor_stiffness)
            if not (math.isfinite(stiffness) and stiffness > 0.0):
                raise ValueError("anchor_stiffness must be finite and positive.")
        self.retention_steps = steps
        self.frame_transport = transport
        self.anchor_stiffness = stiffness


def _identity_poses(batch_shape: tuple[int, ...], dtype: DTypeLike, /) -> Array:
    identity = jnp.array((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0), dtype=dtype)
    return jnp.broadcast_to(
        identity.reshape((1,) * len(batch_shape) + (7,)),
        batch_shape + (7,),
    )


def _validate_optional_array(
    value: ConvertibleToArray | None,
    expected_shape: tuple[int, ...],
    dtype: DTypeLike,
    name: str,
    /,
) -> Array | None:
    if value is None:
        return None
    array = jnp.asarray(value, dtype=dtype)
    if array.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}.")
    return array


def _validate_optional_anchored_fields(
    count: int,
    ambient: int,
    dtype: DTypeLike,
    left_local_anchor: ConvertibleToArray | None,
    right_local_anchor: ConvertibleToArray | None,
    left_pose: ConvertibleToArray | None,
    right_pose: ConvertibleToArray | None,
    /,
) -> tuple[Array | None, Array | None, Array | None, Array | None]:
    left_anchor_ = _validate_optional_array(
        left_local_anchor, (count, ambient), dtype, "left_local_anchor"
    )
    right_anchor_ = _validate_optional_array(
        right_local_anchor, (count, ambient), dtype, "right_local_anchor"
    )
    if (left_pose is not None or right_pose is not None) and ambient != 3:
        raise ValueError("SE(3) body poses require ambient dimension 3.")
    left_pose_ = _validate_optional_array(left_pose, (count, 7), dtype, "left_pose")
    right_pose_ = _validate_optional_array(right_pose, (count, 7), dtype, "right_pose")
    return left_anchor_, right_anchor_, left_pose_, right_pose_


@final
class ContactManifoldState(StrictModule, NonTrainableState):
    """Fixed-capacity key-sorted mechanical history of one route catalogue."""

    route_keys: Array
    occupied: Array
    active: Array
    witness: Array
    normal: Array
    tangent_basis: Array
    impulse: Array
    branch: Array
    slip: Array
    age: Array
    retention: Array
    material_revision: Array
    geometry_revision: Array
    transaction_revision: Array
    capacity: int = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    tangent_dimension: int = eqx.field(static=True)
    witness_count: int = eqx.field(static=True)
    catalogue_id: str = eqx.field(static=True)
    left_local_anchor: Array | None = None
    right_local_anchor: Array | None = None
    left_pose: Array | None = None
    right_pose: Array | None = None

    def __init__(
        self,
        route_keys: ConvertibleToArray,
        occupied: ConvertibleToArray,
        active: ConvertibleToArray,
        witness: ConvertibleToArray,
        normal: ConvertibleToArray,
        tangent_basis: ConvertibleToArray,
        impulse: ConvertibleToArray,
        branch: ConvertibleToArray,
        slip: ConvertibleToArray,
        age: ConvertibleToArray,
        retention: ConvertibleToArray,
        material_revision: ConvertibleToArray,
        geometry_revision: ConvertibleToArray,
        transaction_revision: ConvertibleToArray,
        /,
        *,
        catalogue_id: str,
        left_local_anchor: ConvertibleToArray | None = None,
        right_local_anchor: ConvertibleToArray | None = None,
        left_pose: ConvertibleToArray | None = None,
        right_pose: ConvertibleToArray | None = None,
    ) -> None:
        keys = jnp.asarray(route_keys)
        witness_ = jnp.asarray(witness)
        if not jnp.issubdtype(witness_.dtype, jnp.floating):
            witness_ = witness_.astype(jnp.float64)
        dtype = witness_.dtype
        if keys.ndim != 1 or not jnp.issubdtype(keys.dtype, jnp.integer):
            raise TypeError("route_keys must be one integer capacity vector.")
        capacity = keys.shape[0]
        if capacity <= 0:
            raise ValueError("Contact manifold capacity must be positive.")
        if witness_.ndim != 3 or witness_.shape[0] != capacity:
            raise ValueError("witness must have shape (capacity, witnesses, ambient).")
        witnesses, ambient = witness_.shape[1], witness_.shape[2]
        basis = jnp.asarray(tangent_basis, dtype=dtype)
        if basis.ndim != 3 or basis.shape[:2] != (capacity, ambient):
            raise ValueError("tangent_basis must have shape (capacity, ambient, T).")
        tangent = basis.shape[2]
        if ambient not in (2, 3) or tangent != ambient - 1:
            raise ValueError("Contact manifolds need ambient 2 or 3 and T = ambient-1.")
        identifier = str(catalogue_id)
        if not identifier:
            raise ValueError("catalogue_id must be nonempty.")
        shapes = {
            "occupied": (capacity,),
            "active": (capacity,),
            "normal": (capacity, ambient),
            "impulse": (capacity, 1 + tangent),
            "branch": (capacity,),
            "slip": (capacity, tangent),
            "age": (capacity,),
            "retention": (capacity,),
            "material_revision": (capacity,),
        }
        values = {
            "occupied": jnp.asarray(occupied, dtype=jnp.bool_),
            "active": jnp.asarray(active, dtype=jnp.bool_),
            "normal": jnp.asarray(normal, dtype=dtype),
            "impulse": jnp.asarray(impulse, dtype=dtype),
            "branch": jnp.asarray(branch, dtype=jnp.int8),
            "slip": jnp.asarray(slip, dtype=dtype),
            "age": jnp.asarray(age, dtype=jnp.int32),
            "retention": jnp.asarray(retention, dtype=jnp.int32),
            "material_revision": jnp.asarray(material_revision, dtype=jnp.int64),
        }
        for name, shape in shapes.items():
            if values[name].shape != shape:
                raise ValueError(f"{name} must have shape {shape}.")
        geometry = jnp.asarray(geometry_revision, dtype=jnp.int64)
        transaction = jnp.asarray(transaction_revision, dtype=jnp.int64)
        if geometry.shape != () or transaction.shape != ():
            raise ValueError("Manifold revisions must be scalars.")
        left_anchor_, right_anchor_, left_pose_, right_pose_ = (
            _validate_optional_anchored_fields(
                capacity,
                ambient,
                dtype,
                left_local_anchor,
                right_local_anchor,
                left_pose,
                right_pose,
            )
        )
        self.route_keys = keys
        self.occupied = values["occupied"]
        self.active = values["active"]
        self.witness = witness_
        self.normal = values["normal"]
        self.tangent_basis = basis
        self.impulse = values["impulse"]
        self.branch = values["branch"]
        self.slip = values["slip"]
        self.age = values["age"]
        self.retention = values["retention"]
        self.material_revision = values["material_revision"]
        self.geometry_revision = geometry
        self.transaction_revision = transaction
        self.capacity = capacity
        self.ambient_dimension = ambient
        self.tangent_dimension = tangent
        self.witness_count = witnesses
        self.catalogue_id = identifier
        self.left_local_anchor = left_anchor_
        self.right_local_anchor = right_anchor_
        self.left_pose = left_pose_
        self.right_pose = right_pose_

    @classmethod
    def empty(
        cls,
        capacity: int,
        /,
        *,
        catalogue_id: str,
        ambient_dimension: int = 3,
        witness_count: int = 2,
        dtype: DTypeLike = jnp.float64,
        anchored: bool = False,
    ) -> ContactManifoldState:
        count = int(capacity)
        ambient = int(ambient_dimension)
        witnesses = int(witness_count)
        if witnesses <= 0:
            raise ValueError("witness_count must be positive.")
        if not isinstance(anchored, bool):
            raise TypeError("anchored must be a bool.")
        if anchored and ambient != 3:
            raise ValueError("Anchored contact manifolds require ambient_dimension 3.")
        tangent = ambient - 1
        left_anchor = jnp.zeros((count, ambient), dtype=dtype) if anchored else None
        right_anchor = jnp.zeros((count, ambient), dtype=dtype) if anchored else None
        left_pose = _identity_poses((count,), dtype) if anchored else None
        right_pose = _identity_poses((count,), dtype) if anchored else None
        return cls(
            jnp.zeros((count,), dtype=jnp.int64),
            jnp.zeros((count,), dtype=jnp.bool_),
            jnp.zeros((count,), dtype=jnp.bool_),
            jnp.zeros((count, witnesses, ambient), dtype=dtype),
            jnp.zeros((count, ambient), dtype=dtype),
            jnp.zeros((count, ambient, tangent), dtype=dtype),
            jnp.zeros((count, 1 + tangent), dtype=dtype),
            jnp.full((count,), int(ContactConeBranch.UNCLASSIFIED), dtype=jnp.int8),
            jnp.zeros((count, tangent), dtype=dtype),
            jnp.zeros((count,), dtype=jnp.int32),
            jnp.zeros((count,), dtype=jnp.int32),
            jnp.zeros((count,), dtype=jnp.int64),
            jnp.asarray(0, dtype=jnp.int64),
            jnp.asarray(0, dtype=jnp.int64),
            catalogue_id=catalogue_id,
            left_local_anchor=left_anchor,
            right_local_anchor=right_anchor,
            left_pose=left_pose,
            right_pose=right_pose,
        )


@final
class ContactManifoldObservation(StrictModule):
    """Current canonical routes with witnesses, frames and material revisions."""

    route_keys: Array
    valid: Array
    normal: Array
    tangent_basis: Array
    witness: Array
    material_revision: Array
    geometry_revision: Array
    catalogue_id: str = eqx.field(static=True)
    left_local_anchor: Array | None = None
    right_local_anchor: Array | None = None
    left_pose: Array | None = None
    right_pose: Array | None = None

    def __init__(
        self,
        route_keys: ConvertibleToArray,
        valid: ConvertibleToArray,
        normal: ConvertibleToArray,
        tangent_basis: ConvertibleToArray,
        witness: ConvertibleToArray,
        material_revision: ConvertibleToArray,
        geometry_revision: ConvertibleToArray,
        /,
        *,
        catalogue_id: str,
        left_local_anchor: ConvertibleToArray | None = None,
        right_local_anchor: ConvertibleToArray | None = None,
        left_pose: ConvertibleToArray | None = None,
        right_pose: ConvertibleToArray | None = None,
    ) -> None:
        keys = jnp.asarray(route_keys)
        if keys.ndim != 1 or not jnp.issubdtype(keys.dtype, jnp.integer):
            raise TypeError("route_keys must be one integer vector.")
        count = keys.shape[0]
        normal_ = jnp.asarray(normal)
        if not jnp.issubdtype(normal_.dtype, jnp.floating):
            normal_ = normal_.astype(jnp.float64)
        if normal_.ndim != 2 or normal_.shape[0] != count:
            raise ValueError("normal must have shape (routes, ambient).")
        ambient = normal_.shape[1]
        basis = jnp.asarray(tangent_basis, dtype=normal_.dtype)
        if basis.shape != (count, ambient, ambient - 1):
            raise ValueError("tangent_basis must have shape (routes, ambient, T).")
        witness_ = jnp.asarray(witness, dtype=normal_.dtype)
        if (
            witness_.ndim != 3
            or witness_.shape[0] != count
            or (witness_.shape[2] != ambient)
        ):
            raise ValueError("witness must have shape (routes, witnesses, ambient).")
        mask = jnp.asarray(valid, dtype=jnp.bool_)
        if mask.shape != (count,):
            raise ValueError("valid must have route shape.")
        material = jnp.asarray(material_revision, dtype=jnp.int64)
        if material.shape == ():
            material = jnp.full((count,), material)
        if material.shape != (count,):
            raise ValueError("material_revision must be scalar or per route.")
        geometry = jnp.asarray(geometry_revision, dtype=jnp.int64)
        if geometry.shape != ():
            raise ValueError("geometry_revision must be one scalar.")
        identifier = str(catalogue_id)
        if not identifier:
            raise ValueError("catalogue_id must be nonempty.")
        left_anchor_, right_anchor_, left_pose_, right_pose_ = (
            _validate_optional_anchored_fields(
                count,
                ambient,
                normal_.dtype,
                left_local_anchor,
                right_local_anchor,
                left_pose,
                right_pose,
            )
        )
        self.route_keys = keys
        self.valid = mask
        self.normal = normal_
        self.tangent_basis = basis
        self.witness = witness_
        self.material_revision = material
        self.geometry_revision = geometry
        self.catalogue_id = identifier
        self.left_local_anchor = left_anchor_
        self.right_local_anchor = right_anchor_
        self.left_pose = left_pose_
        self.right_pose = right_pose_

    @property
    def capacity(self) -> int:
        return self.route_keys.shape[0]


@final
class ContactManifoldTransition(StrictModule):
    """Atomic candidate history; ``commit`` only after the full step succeeds."""

    previous: ContactManifoldState
    candidate: ContactManifoldState
    warm_start: Array
    born_keys: Array
    died_keys: Array
    resurrected_keys: Array
    born_count: Array
    died_count: Array
    resurrected_count: Array
    material_changed_count: Array
    frame_reset_count: Array
    duplicate_count: Array
    active_overflow: Array
    stale_geometry: Array
    frame_residual: Array
    finite: Array
    successful: Array
    anchor_elastic_energy: Array

    @property
    def state(self) -> ContactManifoldState:
        return self.candidate

    def commit(self, /) -> ContactManifoldState:
        return self.candidate

    def rollback(self, /) -> ContactManifoldState:
        return self.previous


def _safe_pose_parts(pose: Array, valid: Array, /) -> tuple[Array, Array]:
    dtype = pose.dtype
    batch = pose.shape[:-1]
    zero_pos = jnp.zeros((1,) * len(batch) + (3,), dtype=dtype)
    identity_quat = jnp.array((1.0, 0.0, 0.0, 0.0), dtype=dtype).reshape(
        (1,) * len(batch) + (4,)
    )
    mask = valid[..., None]
    pos = jnp.where(mask, pose[..., :3], zero_pos)
    quat = jnp.where(mask, pose[..., 3:7], identity_quat)
    return pos, quat


def _left_jacobian_inverse_apply(omega: Array, vector: Array, /) -> Array:
    """Apply closed-form SE(3) inverse left Jacobian ``V(omega)^{-1}``."""

    dtype = omega.dtype
    theta_sq = jnp.sum(omega * omega, axis=-1, keepdims=True)
    threshold = jnp.asarray(
        1.0e-2 if jnp.finfo(dtype).bits >= 64 else 1.0e-1,
        dtype=dtype,
    )
    small = theta_sq < threshold
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    safe_theta_sq = jnp.where(small, one, theta_sq)
    safe_theta = jnp.sqrt(safe_theta_sq)
    half_theta = half * safe_theta
    exact_c = (
        one - half_theta * jnp.cos(half_theta) / jnp.sin(half_theta)
    ) / safe_theta_sq
    taylor_c = (
        jnp.asarray(1.0 / 12.0, dtype=dtype)
        + theta_sq * jnp.asarray(1.0 / 720.0, dtype=dtype)
        + (theta_sq * theta_sq) * jnp.asarray(1.0 / 30240.0, dtype=dtype)
        + (theta_sq * theta_sq * theta_sq) * jnp.asarray(1.0 / 1209600.0, dtype=dtype)
    )
    coeff = jnp.where(small, taylor_c, exact_c)
    cross_1 = jnp.cross(omega, vector)
    cross_2 = jnp.cross(omega, cross_1)
    return vector - half * cross_1 + coeff * cross_2


def _body_se3_screw_displacement(
    pose_prev: Array,
    pose_curr: Array,
    contact_point: Array,
    valid: Array,
    /,
) -> Array:
    pos_prev, quat_prev = _safe_pose_parts(pose_prev, valid)
    pos_curr, quat_curr = _safe_pose_parts(pose_curr, valid)
    omega = _quaternion_relative_rotation_vector(quat_prev, quat_curr)
    q_delta = _normalize_quaternion(
        _quaternion_multiply(quat_curr, _quaternion_conjugate(quat_prev))
    )
    rot_delta = quaternion_rotation_matrix(q_delta)
    rel_prev = pos_prev - contact_point
    rel_curr = pos_curr - contact_point
    delta_t = rel_curr - contract("...ij,...j->...i", rot_delta, rel_prev)
    return _left_jacobian_inverse_apply(omega, delta_t)


def se3_midpoint_relative_displacement(
    left_pose_prev: ConvertibleToArray,
    right_pose_prev: ConvertibleToArray,
    left_pose_curr: ConvertibleToArray,
    right_pose_curr: ConvertibleToArray,
    contact_point: ConvertibleToArray,
    normal: ConvertibleToArray,
    tangent_basis: ConvertibleToArray,
    valid: ConvertibleToArray,
    /,
) -> tuple[Array, Array]:
    """Incremental SE(3)-log relative screw displacement at ``contact_point``.

    Each pose has trailing shape ``7 = (pos_3, quat_wxyz_4)`` (world COM or
    body-origin position and scalar-first unit quaternion).  For each body,
    the spatial rigid increment ``T_curr T_prev^{-1}`` is mapped to its exact
    ``se(3)`` screw ``(omega, u)`` via closed-form ``SO(3)`` logarithm and
    inverse left Jacobian ``V(omega)^{-1}``, evaluated at ``contact_point``
    as ``V(omega)^{-1}((p_curr - x_c) - R_delta(p_prev - x_c)) = u + omega x x_c``.
    The formulation is left-right antisymmetric, body-origin invariant,
    branch-safe for padded ``~valid`` slots, and smooth through zero and
    near-``pi`` rotations.  Returns ``(tangential_displacement,
    normal_displacement)`` masked to zero where ``~valid``.
    """

    left_prev = jnp.asarray(left_pose_prev)
    if not jnp.issubdtype(left_prev.dtype, jnp.floating):
        left_prev = left_prev.astype(jnp.float64)
    dtype = left_prev.dtype
    right_prev = jnp.asarray(right_pose_prev, dtype=dtype)
    left_curr = jnp.asarray(left_pose_curr, dtype=dtype)
    right_curr = jnp.asarray(right_pose_curr, dtype=dtype)
    point = jnp.asarray(contact_point, dtype=dtype)
    normal_ = jnp.asarray(normal, dtype=dtype)
    basis = jnp.asarray(tangent_basis, dtype=dtype)
    mask = jnp.asarray(valid, dtype=jnp.bool_)
    if left_prev.ndim < 1 or left_prev.shape[-1] != 7:
        raise ValueError("SE(3) poses must have trailing dimension 7.")
    batch = left_prev.shape[:-1]
    pose_shape = batch + (7,)
    if (
        right_prev.shape != pose_shape
        or left_curr.shape != pose_shape
        or right_curr.shape != pose_shape
    ):
        raise ValueError("All SE(3) pose inputs must share shape (..., 7).")
    vector_shape = batch + (3,)
    if point.shape != vector_shape or normal_.shape != vector_shape:
        raise ValueError("contact_point and normal must have shape (..., 3).")
    if (
        basis.ndim != len(batch) + 2
        or basis.shape[:-1] != vector_shape
        or basis.shape[-1] < 1
    ):
        raise ValueError("tangent_basis must have shape (..., 3, T) with T >= 1.")
    if mask.shape != batch:
        raise ValueError("valid must match the pose leading batch shape.")
    zero = jnp.asarray(0.0, dtype=dtype)
    safe_point = jnp.where(mask[..., None], point, zero)
    safe_normal = jnp.where(mask[..., None], normal_, zero)
    safe_basis = jnp.where(mask[..., None, None], basis, zero)
    left_disp = _body_se3_screw_displacement(left_prev, left_curr, safe_point, mask)
    right_disp = _body_se3_screw_displacement(right_prev, right_curr, safe_point, mask)
    rel_disp = jnp.where(mask[..., None], left_disp - right_disp, zero)
    tangential = contract("...ij,...i->...j", safe_basis, rel_disp)
    normal_disp = jnp.sum(safe_normal * rel_disp, axis=-1)
    return (
        jnp.where(mask[..., None], tangential, zero),
        jnp.where(mask, normal_disp, zero),
    )


def _carrier_rotation(
    old_left_pose: Array,
    old_right_pose: Array,
    curr_left_pose: Array,
    curr_right_pose: Array,
    valid: Array,
    /,
) -> Array:
    """Symmetric SO(3) geodesic midpoint of the left and right body rotations."""

    _, q_l_prev = _safe_pose_parts(old_left_pose, valid)
    _, q_r_prev = _safe_pose_parts(old_right_pose, valid)
    _, q_l_curr = _safe_pose_parts(curr_left_pose, valid)
    _, q_r_curr = _safe_pose_parts(curr_right_pose, valid)
    q_l_delta = _normalize_quaternion(
        _quaternion_multiply(q_l_curr, _quaternion_conjugate(q_l_prev))
    )
    q_r_delta = _normalize_quaternion(
        _quaternion_multiply(q_r_curr, _quaternion_conjugate(q_r_prev))
    )
    half_rel = jnp.asarray(
        0.5, dtype=old_left_pose.dtype
    ) * _quaternion_relative_rotation_vector(q_r_delta, q_l_delta)
    q_carrier = _normalize_quaternion(
        _quaternion_multiply(_quaternion_increment(half_rel), q_r_delta)
    )
    return quaternion_rotation_matrix(q_carrier)


def _anchored_world_points(pose: Array, local_anchor: Array, valid: Array, /) -> Array:
    pos, quat = _safe_pose_parts(pose, valid)
    rot = quaternion_rotation_matrix(quat)
    return contract("...ij,...j->...i", rot, local_anchor) + pos


def _frame_rotation(old_normal: Array, new_normal: Array, /) -> tuple[Array, Array]:
    """Minimal rotations carrying old normals onto new normals, and definedness."""

    dtype = new_normal.dtype
    cosine = jnp.sum(old_normal * new_normal, axis=-1)
    defined = cosine > -1.0 + jnp.sqrt(jnp.finfo(dtype).eps)
    ambient = new_normal.shape[-1]
    if ambient == 2:
        sine = old_normal[:, 0] * new_normal[:, 1] - old_normal[:, 1] * new_normal[:, 0]
        rotation = jnp.stack(
            (
                jnp.stack((cosine, -sine), axis=-1),
                jnp.stack((sine, cosine), axis=-1),
            ),
            axis=-2,
        )
        return rotation, defined
    axis = jnp.cross(old_normal, new_normal)
    zero = jnp.zeros_like(cosine)
    skew = jnp.stack(
        (
            jnp.stack((zero, -axis[:, 2], axis[:, 1]), axis=-1),
            jnp.stack((axis[:, 2], zero, -axis[:, 0]), axis=-1),
            jnp.stack((-axis[:, 1], axis[:, 0], zero), axis=-1),
        ),
        axis=-2,
    )
    factor = 1.0 / jnp.where(defined, 1.0 + cosine, 1.0)
    rotation = (
        jnp.eye(3, dtype=dtype)[None] + skew + factor[:, None, None] * (skew @ skew)
    )
    return rotation, defined


def _project_world_impulse(
    world_impulse: Array,
    new_normal: Array,
    new_basis: Array,
    /,
) -> Array:
    normal_part = jnp.sum(new_normal * world_impulse, axis=-1, keepdims=True)
    tangent_part = contract("cij,ci->cj", new_basis, world_impulse)
    return jnp.concatenate((normal_part, tangent_part), axis=-1)


def _normal_parallel_transport(
    old_normal: Array,
    old_basis: Array,
    old_impulse: Array,
    old_slip: Array,
    new_normal: Array,
    new_basis: Array,
    /,
) -> tuple[Array, Array, Array]:
    rotation, defined = _frame_rotation(old_normal, new_normal)
    world_impulse = old_normal * old_impulse[:, :1] + contract(
        "cij,cj->ci", old_basis, old_impulse[:, 1:]
    )
    world_slip = contract("cij,cj->ci", old_basis, old_slip)
    moved_impulse = contract("cij,cj->ci", rotation, world_impulse)
    moved_slip = contract("cij,cj->ci", rotation, world_slip)
    impulse = _project_world_impulse(moved_impulse, new_normal, new_basis)
    slip = contract("cij,ci->cj", new_basis, moved_slip)
    return impulse, slip, defined


class _AnchoredInputs(NamedTuple):
    state_left_anchor: Array
    state_right_anchor: Array
    state_left_pose: Array
    state_right_pose: Array
    obs_left_anchor: Array
    obs_right_anchor: Array
    obs_left_pose: Array
    obs_right_pose: Array
    state_had_anchors: bool


def _prepare_anchored_inputs(
    state: ContactManifoldState,
    observation: ContactManifoldObservation,
    dtype: DTypeLike,
    /,
) -> _AnchoredInputs:
    if state.ambient_dimension != 3:
        raise ValueError(
            "SE3_ANCHORED frame transport requires three-dimensional contact manifolds."
        )
    obs_left_anchor = observation.left_local_anchor
    obs_right_anchor = observation.right_local_anchor
    obs_left_pose = observation.left_pose
    obs_right_pose = observation.right_pose
    if (
        obs_left_anchor is None
        or obs_right_anchor is None
        or obs_left_pose is None
        or obs_right_pose is None
    ):
        raise ValueError(
            "SE3_ANCHORED frame transport requires observation local anchors and body poses."
        )
    st_left_anchor = state.left_local_anchor
    st_right_anchor = state.right_local_anchor
    st_left_pose = state.left_pose
    st_right_pose = state.right_pose
    present_count = sum(
        field is not None
        for field in (st_left_anchor, st_right_anchor, st_left_pose, st_right_pose)
    )
    if 0 < present_count < 4:
        raise ValueError(
            "ContactManifoldState has incomplete anchored pose/anchor fields."
        )
    if (
        st_left_anchor is None
        or st_right_anchor is None
        or st_left_pose is None
        or st_right_pose is None
    ):
        if not isinstance(state.occupied, jax_core.Tracer) and bool(
            np.any(np.asarray(state.occupied))
        ):
            raise ValueError(
                "SE3_ANCHORED frame transport requires anchored state history for occupied routes."
            )
        return _AnchoredInputs(
            state_left_anchor=jnp.zeros((state.capacity, 3), dtype=dtype),
            state_right_anchor=jnp.zeros((state.capacity, 3), dtype=dtype),
            state_left_pose=_identity_poses((state.capacity,), dtype),
            state_right_pose=_identity_poses((state.capacity,), dtype),
            obs_left_anchor=obs_left_anchor.astype(dtype),
            obs_right_anchor=obs_right_anchor.astype(dtype),
            obs_left_pose=obs_left_pose.astype(dtype),
            obs_right_pose=obs_right_pose.astype(dtype),
            state_had_anchors=False,
        )
    return _AnchoredInputs(
        state_left_anchor=st_left_anchor.astype(dtype),
        state_right_anchor=st_right_anchor.astype(dtype),
        state_left_pose=st_left_pose.astype(dtype),
        state_right_pose=st_right_pose.astype(dtype),
        obs_left_anchor=obs_left_anchor.astype(dtype),
        obs_right_anchor=obs_right_anchor.astype(dtype),
        obs_left_pose=obs_left_pose.astype(dtype),
        obs_right_pose=obs_right_pose.astype(dtype),
        state_had_anchors=True,
    )


def _se3_anchored_transport(
    state: ContactManifoldState,
    source: Array,
    obs_normal: Array,
    obs_basis: Array,
    anchored: _AnchoredInputs,
    valid: Array,
    found: Array,
    material_changed: Array,
    anchor_stiffness: float | None,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    dtype = obs_normal.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    old_normal = state.normal[source]
    old_basis = state.tangent_basis[source]
    old_impulse = state.impulse[source]
    carrier = _carrier_rotation(
        anchored.state_left_pose[source],
        anchored.state_right_pose[source],
        anchored.obs_left_pose,
        anchored.obs_right_pose,
        valid & found,
    )
    old_world_impulse = old_normal * old_impulse[:, :1] + contract(
        "cij,cj->ci", old_basis, old_impulse[:, 1:]
    )
    carrier_normal = contract("cij,cj->ci", carrier, old_normal)
    carrier_impulse = contract("cij,cj->ci", carrier, old_world_impulse)
    align_rot, defined = _frame_rotation(carrier_normal, obs_normal)
    if not anchored.state_had_anchors:
        defined = jnp.zeros_like(defined)
    moved_impulse = contract("cij,cj->ci", align_rot, carrier_impulse)
    transported_impulse = _project_world_impulse(moved_impulse, obs_normal, obs_basis)
    inherit = found & ~material_changed & defined
    active_left_anchor = jnp.where(
        inherit[:, None], anchored.state_left_anchor[source], anchored.obs_left_anchor
    )
    active_right_anchor = jnp.where(
        inherit[:, None], anchored.state_right_anchor[source], anchored.obs_right_anchor
    )
    x_left_world = _anchored_world_points(
        anchored.obs_left_pose, active_left_anchor, valid
    )
    x_right_world = _anchored_world_points(
        anchored.obs_right_pose, active_right_anchor, valid
    )
    du_anchor = contract("cij,ci->cj", obs_basis, x_left_world - x_right_world)
    du_anchor = jnp.where(valid[:, None], du_anchor, zero)
    if anchor_stiffness is None:
        energy = zero
    else:
        squared_du = jnp.sum(du_anchor * du_anchor, axis=-1)
        energy = jnp.asarray(0.5 * anchor_stiffness, dtype=dtype) * jnp.sum(
            jnp.where(valid, squared_du, zero)
        )
    return (
        transported_impulse,
        du_anchor,
        defined,
        active_left_anchor,
        active_right_anchor,
        energy,
    )


def _transport(
    policy: ContactManifoldPolicy,
    old_normal: Array,
    old_basis: Array,
    old_impulse: Array,
    old_slip: Array,
    new_normal: Array,
    new_basis: Array,
    /,
) -> tuple[Array, Array, Array]:
    match policy.frame_transport:
        case ContactFrameTransport.MATERIAL_FRAME:
            return old_impulse, old_slip, jnp.ones(old_impulse.shape[:1], dtype=jnp.bool_)
        case ContactFrameTransport.NORMAL_PARALLEL:
            return _normal_parallel_transport(
                old_normal, old_basis, old_impulse, old_slip, new_normal, new_basis
            )
        case ContactFrameTransport.SE3_ANCHORED:
            raise ValueError("SE3_ANCHORED transport requires pose and anchor payloads.")
        case _ as unreachable:
            assert_never(unreachable)


def _padded_sorted(keys: Array, selected: Array, /) -> Array:
    sentinel = jnp.iinfo(keys.dtype).max
    ordered = jnp.sort(jnp.where(selected, keys, sentinel))
    return jnp.where(ordered == sentinel, -1, ordered)


def _frame_residual(
    valid: Array, normal: Array, tangent_basis: Array, tangent_dimension: int, /
) -> Array:
    dtype = normal.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    observed_basis = jnp.where(valid[:, None, None], tangent_basis, zero)
    observed_normal = jnp.where(valid[:, None], normal, zero)
    normal_residual = jnp.max(
        jnp.abs(contract("cij,ci->cj", observed_basis, observed_normal)),
        initial=zero,
    )
    gram = contract("cik,cij->ckj", observed_basis, observed_basis)
    identity = jnp.eye(tangent_dimension, dtype=dtype)[None]
    orthogonal_residual = jnp.max(
        jnp.where(valid[:, None, None], jnp.abs(gram - identity), zero),
        initial=zero,
    )
    unit_residual = jnp.max(
        jnp.where(valid, jnp.abs(jnp.sum(observed_normal**2, axis=-1) - 1.0), zero),
        initial=zero,
    )
    return jnp.maximum(
        jnp.maximum(normal_residual, orthogonal_residual), unit_residual
    ).astype(dtype)


def _select_manifold_records(
    keys: Array,
    valid: Array,
    state: ContactManifoldState,
    policy: ContactManifoldPolicy,
    new_age: Array,
    old_continued: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    capacity = state.capacity
    count = keys.shape[0]
    remaining = state.retention - 1
    retained = state.occupied & ~old_continued & (remaining > 0)
    present = jnp.concatenate((valid, retained))
    active = jnp.concatenate((valid, jnp.zeros((capacity,), dtype=jnp.bool_)))
    record_keys = jnp.concatenate((keys, state.route_keys))
    record_retention = jnp.concatenate(
        (
            jnp.full((count,), policy.retention_steps, dtype=jnp.int32),
            remaining.astype(jnp.int32),
        )
    )
    record_age = jnp.concatenate((new_age, state.age + 1))
    priority = jnp.lexsort(
        (record_keys, -record_age, -record_retention, ~active, ~present)
    )
    top = priority[:capacity]
    selected = present[top]
    order = jnp.lexsort((record_keys[top], ~selected))
    final = top[order]
    occupied = selected[order]
    kept = jnp.zeros((count + capacity,), dtype=jnp.bool_).at[top].set(selected)
    return final, occupied, kept, remaining, record_retention


def _manifold_finite(
    candidate: ContactManifoldState, warm: Array, anchor_elastic_energy: Array, /
) -> Array:
    finite = (
        jnp.all(jnp.isfinite(candidate.witness))
        & jnp.all(jnp.isfinite(candidate.normal))
        & jnp.all(jnp.isfinite(candidate.tangent_basis))
        & jnp.all(jnp.isfinite(candidate.impulse))
        & jnp.all(jnp.isfinite(candidate.slip))
        & jnp.all(jnp.isfinite(warm))
        & jnp.isfinite(anchor_elastic_energy)
    )
    if (
        candidate.left_local_anchor is not None
        and candidate.right_local_anchor is not None
        and candidate.left_pose is not None
        and candidate.right_pose is not None
    ):
        finite = (
            finite
            & jnp.all(jnp.isfinite(candidate.left_local_anchor))
            & jnp.all(jnp.isfinite(candidate.right_local_anchor))
            & jnp.all(jnp.isfinite(candidate.left_pose))
            & jnp.all(jnp.isfinite(candidate.right_pose))
        )
    return finite


def _gather_record(
    current: Array, history: Array, final: Array, occupied: Array, /
) -> Array:
    merged = jnp.concatenate((current, history.astype(current.dtype)), axis=0)
    values = merged[final]
    mask = occupied.reshape(occupied.shape + (1,) * (values.ndim - 1))
    return jnp.where(mask, values, jnp.zeros_like(values))


def _gather_pose_record(
    current: Array, history: Array, final: Array, occupied: Array, dtype: DTypeLike, /
) -> Array:
    merged = jnp.concatenate((current, history.astype(current.dtype)), axis=0)
    values = merged[final]
    return jnp.where(
        occupied[:, None], values, _identity_poses((occupied.shape[0],), dtype)
    )


def _pose_quaternion_residual(
    valid: Array, left_pose: Array, right_pose: Array, /
) -> Array:
    """Maximum unit-quaternion norm defect ``| ||q||^2 - 1 |`` over valid routes."""

    dtype = left_pose.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    left_q = jnp.where(valid[:, None], left_pose[:, 3:7], zero)
    right_q = jnp.where(valid[:, None], right_pose[:, 3:7], zero)
    left_defect = jnp.max(
        jnp.where(valid, jnp.abs(jnp.sum(left_q * left_q, axis=-1) - one), zero),
        initial=zero,
    )
    right_defect = jnp.max(
        jnp.where(valid, jnp.abs(jnp.sum(right_q * right_q, axis=-1) - one), zero),
        initial=zero,
    )
    return jnp.maximum(left_defect, right_defect).astype(dtype)


def _validate_manifold_update_inputs(
    state: ContactManifoldState,
    observation: ContactManifoldObservation,
    policy: ContactManifoldPolicy,
    /,
) -> None:
    if not isinstance(state, ContactManifoldState):
        raise TypeError("state must be ContactManifoldState.")
    if not isinstance(observation, ContactManifoldObservation):
        raise TypeError("observation must be ContactManifoldObservation.")
    if not isinstance(policy, ContactManifoldPolicy):
        raise TypeError("policy must be ContactManifoldPolicy.")
    if observation.catalogue_id != state.catalogue_id:
        raise ValueError("Route keys are not transferable across catalogues.")
    if (
        observation.normal.shape[1] != state.ambient_dimension
        or observation.witness.shape[1] != state.witness_count
    ):
        raise ValueError("Observation geometry does not match the manifold schema.")


def _build_candidate_manifold_state(
    state: ContactManifoldState,
    observation: ContactManifoldObservation,
    keys: Array,
    valid: Array,
    obs_normal: Array,
    obs_basis: Array,
    warm: Array,
    new_branch: Array,
    new_slip: Array,
    new_age: Array,
    record_retention: Array,
    remaining: Array,
    final: Array,
    occupied: Array,
    anchored_inputs: _AnchoredInputs | None,
    active_anchors: tuple[Array, Array] | None,
    dtype: DTypeLike,
    /,
) -> ContactManifoldState:
    capacity, count = state.capacity, observation.capacity
    cand_left_anchor = (
        _gather_record(
            active_anchors[0], anchored_inputs.state_left_anchor, final, occupied
        )
        if anchored_inputs is not None and active_anchors is not None
        else None
    )
    cand_right_anchor = (
        _gather_record(
            active_anchors[1], anchored_inputs.state_right_anchor, final, occupied
        )
        if anchored_inputs is not None and active_anchors is not None
        else None
    )
    cand_left_pose = (
        _gather_pose_record(
            anchored_inputs.obs_left_pose,
            anchored_inputs.state_left_pose,
            final,
            occupied,
            dtype,
        )
        if anchored_inputs is not None
        else None
    )
    cand_right_pose = (
        _gather_pose_record(
            anchored_inputs.obs_right_pose,
            anchored_inputs.state_right_pose,
            final,
            occupied,
            dtype,
        )
        if anchored_inputs is not None
        else None
    )
    return ContactManifoldState(
        _gather_record(keys, state.route_keys, final, occupied),
        occupied,
        _gather_record(valid, jnp.zeros((capacity,), dtype=jnp.bool_), final, occupied),
        _gather_record(observation.witness.astype(dtype), state.witness, final, occupied),
        _gather_record(obs_normal, state.normal, final, occupied),
        _gather_record(obs_basis, state.tangent_basis, final, occupied),
        _gather_record(warm, state.impulse, final, occupied),
        _gather_record(new_branch, state.branch, final, occupied),
        _gather_record(new_slip, state.slip, final, occupied),
        _gather_record(new_age, state.age + 1, final, occupied),
        _gather_record(record_retention[:count], remaining, final, occupied),
        _gather_record(
            observation.material_revision, state.material_revision, final, occupied
        ),
        observation.geometry_revision,
        state.transaction_revision + 1,
        catalogue_id=state.catalogue_id,
        left_local_anchor=cand_left_anchor,
        right_local_anchor=cand_right_anchor,
        left_pose=cand_left_pose,
        right_pose=cand_right_pose,
    )


def _transport_manifold_routes(
    state: ContactManifoldState,
    observation: ContactManifoldObservation,
    policy: ContactManifoldPolicy,
    source: Array,
    obs_normal: Array,
    obs_basis: Array,
    valid: Array,
    found: Array,
    material_changed: Array,
    dtype: DTypeLike,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    _AnchoredInputs | None,
    tuple[Array, Array] | None,
]:
    zero = jnp.asarray(0.0, dtype=dtype)
    if policy.frame_transport == ContactFrameTransport.SE3_ANCHORED:
        anchored_inputs = _prepare_anchored_inputs(state, observation, dtype)
        (
            transported_impulse,
            transported_slip,
            defined,
            active_left,
            active_right,
            anchor_elastic_energy,
        ) = _se3_anchored_transport(
            state,
            source,
            obs_normal,
            obs_basis,
            anchored_inputs,
            valid,
            found,
            material_changed,
            policy.anchor_stiffness,
        )
        return (
            transported_impulse,
            transported_slip,
            defined,
            anchor_elastic_energy,
            anchored_inputs,
            (active_left, active_right),
        )
    transported_impulse, transported_slip, defined = _transport(
        policy,
        state.normal[source],
        state.tangent_basis[source],
        state.impulse[source],
        state.slip[source],
        obs_normal,
        obs_basis,
    )
    return transported_impulse, transported_slip, defined, zero, None, None


def _finalize_manifold_transition(
    state: ContactManifoldState,
    observation: ContactManifoldObservation,
    candidate: ContactManifoldState,
    keys: Array,
    valid: Array,
    obs_normal: Array,
    obs_basis: Array,
    warm: Array,
    born: Array,
    died: Array,
    resurrected: Array,
    material_changed: Array,
    frame_reset: Array,
    duplicate: Array,
    anchored_inputs: _AnchoredInputs | None,
    anchor_elastic_energy: Array,
    dtype: DTypeLike,
    /,
) -> ContactManifoldTransition:
    active_overflow = jnp.sum(valid, dtype=jnp.int32) > state.capacity
    duplicate_count = jnp.sum(duplicate, dtype=jnp.int32)
    stale_geometry = observation.geometry_revision < state.geometry_revision
    frame_residual = _frame_residual(
        valid, obs_normal, obs_basis, state.tangent_dimension
    )
    if anchored_inputs is not None:
        quat_residual = _pose_quaternion_residual(
            valid, anchored_inputs.obs_left_pose, anchored_inputs.obs_right_pose
        )
        frame_residual = jnp.maximum(frame_residual, quat_residual)
    finite = _manifold_finite(candidate, warm, anchor_elastic_energy)
    successful = (
        finite
        & (duplicate_count == 0)
        & ~active_overflow
        & ~stale_geometry
        & (frame_residual <= jnp.sqrt(jnp.finfo(dtype).eps))
    )
    if anchored_inputs is not None and not anchored_inputs.state_had_anchors:
        successful = successful & ~jnp.any(state.occupied)
    return ContactManifoldTransition(
        previous=state,
        candidate=candidate,
        warm_start=warm,
        born_keys=_padded_sorted(keys, born),
        died_keys=_padded_sorted(state.route_keys, died),
        resurrected_keys=_padded_sorted(keys, resurrected),
        born_count=jnp.sum(born, dtype=jnp.int32),
        died_count=jnp.sum(died, dtype=jnp.int32),
        resurrected_count=jnp.sum(resurrected, dtype=jnp.int32),
        material_changed_count=jnp.sum(material_changed, dtype=jnp.int32),
        frame_reset_count=jnp.sum(frame_reset, dtype=jnp.int32),
        duplicate_count=duplicate_count,
        active_overflow=active_overflow,
        stale_geometry=stale_geometry,
        frame_residual=frame_residual,
        finite=finite,
        successful=successful,
        anchor_elastic_energy=anchor_elastic_energy,
    )


def update_contact_manifold(
    state: ContactManifoldState,
    observation: ContactManifoldObservation,
    /,
    *,
    policy: ContactManifoldPolicy,
) -> ContactManifoldTransition:
    """Join current routes into history; return the atomic candidate transition."""

    _validate_manifold_update_inputs(state, observation, policy)
    count, dtype = observation.capacity, state.impulse.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    valid = observation.valid
    keys = observation.route_keys.astype(state.route_keys.dtype)
    obs_normal = observation.normal.astype(dtype)
    obs_basis = observation.tangent_basis.astype(dtype)
    found, source, duplicate, old_continued = match_route_keys(
        keys, valid, state.route_keys, state.occupied
    )
    material_changed = found & (
        state.material_revision[source] != observation.material_revision
    )
    anchored_mode = policy.frame_transport == ContactFrameTransport.SE3_ANCHORED
    (
        transported_impulse,
        transported_slip,
        defined,
        anchor_elastic_energy,
        anchored_inputs,
        active_anchors,
    ) = _transport_manifold_routes(
        state,
        observation,
        policy,
        source,
        obs_normal,
        obs_basis,
        valid,
        found,
        material_changed,
        dtype,
    )
    frame_reset = found & ~material_changed & ~defined
    inherit = found & ~material_changed & defined
    warm = jnp.where(
        valid[:, None], jnp.where(inherit[:, None], transported_impulse, zero), zero
    )
    new_slip = (
        transported_slip
        if anchored_mode
        else jnp.where(inherit[:, None], transported_slip, zero)
    )
    new_branch = jnp.where(
        inherit, state.branch[source], int(ContactConeBranch.UNCLASSIFIED)
    ).astype(jnp.int8)
    new_age = jnp.where(found, state.age[source] + 1, 0).astype(jnp.int32)
    resurrected = found & ~state.active[source]
    born = valid & ~found
    final, occupied, kept, remaining, record_retention = _select_manifold_records(
        keys, valid, state, policy, new_age, old_continued
    )
    candidate = _build_candidate_manifold_state(
        state,
        observation,
        keys,
        valid,
        obs_normal,
        obs_basis,
        warm,
        new_branch,
        new_slip,
        new_age,
        record_retention,
        remaining,
        final,
        occupied,
        anchored_inputs,
        active_anchors,
        dtype,
    )
    died = state.occupied & ~old_continued & ~kept[count:]
    return _finalize_manifold_transition(
        state,
        observation,
        candidate,
        keys,
        valid,
        obs_normal,
        obs_basis,
        warm,
        born,
        died,
        resurrected,
        material_changed,
        frame_reset,
        duplicate,
        anchored_inputs,
        anchor_elastic_energy,
        dtype,
    )


def record_contact_response(
    state: ContactManifoldState,
    route_keys: ConvertibleToArray,
    impulse: ConvertibleToArray,
    branch: ConvertibleToArray,
    slip_velocity: ConvertibleToArray,
    /,
    *,
    step_size: ConvertibleToArray,
    valid: ConvertibleToArray | None = None,
) -> ContactManifoldState:
    """Record accepted response impulses, branches and slip by sorted-key join.

    Impulses and slip rates are expressed in the frames already stored for
    their keys (the frames of the observation that produced the response).
    Responses for keys absent from the history are not recorded.
    """

    if not isinstance(state, ContactManifoldState):
        raise TypeError("state must be ContactManifoldState.")
    keys = jnp.asarray(route_keys).astype(state.route_keys.dtype)
    count = keys.shape[0]
    dtype = state.impulse.dtype
    impulse_ = jnp.asarray(impulse, dtype=dtype)
    branch_ = jnp.asarray(branch, dtype=jnp.int8)
    slip_rate = jnp.asarray(slip_velocity, dtype=dtype)
    mask = (
        jnp.ones((count,), dtype=jnp.bool_)
        if valid is None
        else jnp.asarray(valid, dtype=jnp.bool_)
    )
    if (
        keys.ndim != 1
        or impulse_.shape != (count, 1 + state.tangent_dimension)
        or branch_.shape != (count,)
        or slip_rate.shape != (count, state.tangent_dimension)
        or mask.shape != (count,)
    ):
        raise ValueError("Response keys, impulses, branches and slips disagree.")
    step = jnp.asarray(step_size, dtype=dtype)
    if step.shape != ():
        raise ValueError("step_size must be one scalar.")
    found, source, _, _ = match_route_keys(state.route_keys, state.occupied, keys, mask)
    recorded_impulse = jnp.where(found[:, None], impulse_[source], state.impulse)
    recorded_branch = jnp.where(found, branch_[source], state.branch)
    recorded_slip = jnp.where(
        found[:, None], state.slip + step * slip_rate[source], state.slip
    )
    return ContactManifoldState(
        state.route_keys,
        state.occupied,
        state.active,
        state.witness,
        state.normal,
        state.tangent_basis,
        recorded_impulse,
        recorded_branch,
        recorded_slip,
        state.age,
        state.retention,
        state.material_revision,
        state.geometry_revision,
        state.transaction_revision + 1,
        catalogue_id=state.catalogue_id,
        left_local_anchor=state.left_local_anchor,
        right_local_anchor=state.right_local_anchor,
        left_pose=state.left_pose,
        right_pose=state.right_pose,
    )


@final
class GeometricPCMReductionPolicy(StrictModule, NonTrainableState):
    """Policy for SE(3)-anchored geometric persistent contact manifold (PCM) reduction.

    Controls normal-separation and tangential-drift eviction of retained anchor
    points, normal-cone clustering (``n1 · n2 >= normal_cluster_cos``),
    spatial warm-start matching, and per-cluster 4-point reduction via
    :func:`reduce_contact_manifold_4pt`.
    """

    drift_eviction_factor: float = eqx.field(static=True)
    normal_eviction_factor: float = eqx.field(static=True)
    breaking_threshold: float = eqx.field(static=True)
    normal_cluster_cos: float = eqx.field(static=True)
    match_distance_factor: float = eqx.field(static=True)
    max_clusters: int = eqx.field(static=True)
    max_points_per_cluster: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        drift_eviction_factor: float = 1.0,
        normal_eviction_factor: float = 1.0,
        breaking_threshold: float = 0.0,
        normal_cluster_cos: float = 0.95,
        match_distance_factor: float = 1.0,
        max_clusters: int = 4,
        max_points_per_cluster: int = 4,
    ) -> None:
        drift = positive_finite_float(drift_eviction_factor, "drift_eviction_factor")
        normal_fac = finite_real_scalar(normal_eviction_factor, "normal_eviction_factor")
        if normal_fac < 0.0:
            raise ValueError("normal_eviction_factor must be nonnegative.")
        breaking = finite_real_scalar(breaking_threshold, "breaking_threshold")
        if breaking < 0.0:
            raise ValueError("breaking_threshold must be nonnegative.")
        cluster_cos = finite_real_scalar(normal_cluster_cos, "normal_cluster_cos")
        if not 0.0 <= cluster_cos <= 1.0:
            raise ValueError("normal_cluster_cos must lie in [0, 1].")
        match_fac = positive_finite_float(match_distance_factor, "match_distance_factor")
        clusters = positive_integer(max_clusters, "max_clusters")
        pts_per_cluster = positive_integer(
            max_points_per_cluster, "max_points_per_cluster"
        )
        if pts_per_cluster != 4:
            raise ValueError(
                "max_points_per_cluster must be 4 for 4-point PCM reduction."
            )
        self.drift_eviction_factor = drift
        self.normal_eviction_factor = normal_fac
        self.breaking_threshold = breaking
        self.normal_cluster_cos = cluster_cos
        self.match_distance_factor = match_fac
        self.max_clusters = clusters
        self.max_points_per_cluster = pts_per_cluster
        self.policy_id = canonical_fingerprint(
            {
                "kind": "geometric-pcm-reduction-policy",
                "drift_eviction_factor": drift,
                "normal_eviction_factor": normal_fac,
                "breaking_threshold": breaking,
                "normal_cluster_cos": cluster_cos,
                "match_distance_factor": match_fac,
                "max_clusters": clusters,
                "max_points_per_cluster": pts_per_cluster,
            }
        )


@final
class GeometricPCMUpdateResult(StrictModule):
    """Result and eviction/reduction evidence of one geometric PCM update."""

    state: ContactManifoldState
    warm_start: Array
    signed_distances: Array
    retained_count: Array
    evicted_normal_count: Array
    evicted_drift_count: Array
    matched_warm_start_count: Array
    active_count: Array
    cluster_count: Array
    overflow: Array
    finite: Array
    successful: Array


class _RetainedPriorPool(NamedTuple):
    retained: Array
    evicted_normal: Array
    evicted_drift: Array
    world_left: Array
    world_right: Array
    midpoint: Array
    local_left: Array
    local_right: Array
    normal: Array
    tangent_basis: Array
    signed_distance: Array
    impulse: Array
    slip: Array
    branch: Array
    age: Array
    route_key: Array
    material_revision: Array


class _MergedPCMPool(NamedTuple):
    valid: Array
    world_left: Array
    world_right: Array
    midpoint: Array
    local_left: Array
    local_right: Array
    normal: Array
    tangent_basis: Array
    signed_distance: Array
    impulse: Array
    slip: Array
    branch: Array
    age: Array
    route_key: Array
    material_revision: Array


def _safe_unit_normal(vectors: Array, /) -> Array:
    dtype = vectors.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    norms = safe_norm(vectors, axis=-1)
    ok = norms > zero
    safe_n = jnp.where(ok, norms, one)
    fallback = jnp.broadcast_to(jnp.asarray((0.0, 0.0, 1.0), dtype=dtype), vectors.shape)
    return jnp.where(ok[..., None], vectors / safe_n[..., None], fallback)


def _world_to_local_anchor(pose: Array, world_points: Array, /) -> Array:
    pos = pose[:3]
    quat = _normalize_quaternion(pose[3:7])
    rot = quaternion_rotation_matrix(quat)
    return contract("ji,mj->mi", rot, world_points - pos[None, :])


def _validate_and_unpack_pcm_anchors(
    state: ContactManifoldState, dtype: DTypeLike, /
) -> tuple[Array, Array, Array, Array, Array]:
    """Validate SE(3)-anchored prior state and return anchors, poses, and occupied mask."""
    cap = state.capacity
    st_left_a = state.left_local_anchor
    st_right_a = state.right_local_anchor
    st_left_p = state.left_pose
    st_right_p = state.right_pose
    present = sum(
        field is not None for field in (st_left_a, st_right_a, st_left_p, st_right_p)
    )
    if 0 < present < 4:
        raise ValueError(
            "ContactManifoldState has incomplete anchored pose/anchor fields."
        )
    occupied = state.occupied
    if st_left_a is None or st_right_a is None or st_left_p is None or st_right_p is None:
        message = (
            "Geometric PCM requires SE(3)-anchored state history for occupied slots."
        )
        if isinstance(occupied, jax_core.Tracer):
            occupied = eqx.error_if(occupied, jnp.any(occupied), message)
        elif bool(np.any(np.asarray(jax.device_get(occupied)))):
            raise ValueError(message)
        return (
            jnp.zeros((cap, 3), dtype=dtype),
            jnp.zeros((cap, 3), dtype=dtype),
            _identity_poses((cap,), dtype),
            _identity_poses((cap,), dtype),
            occupied,
        )
    return (
        st_left_a.astype(dtype),
        st_right_a.astype(dtype),
        st_left_p.astype(dtype),
        st_right_p.astype(dtype),
        occupied,
    )


def _evaluate_prior_pcm_points(
    state: ContactManifoldState,
    left_pose: Array,
    right_pose: Array,
    min_margin: Array,
    policy: GeometricPCMReductionPolicy,
    /,
) -> _RetainedPriorPool:
    """Transform prior SE(3)-anchored contacts to current poses and apply drift/normal eviction."""
    cap = state.capacity
    dtype = state.impulse.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    st_left_a, st_right_a, st_left_p, st_right_p, occupied = (
        _validate_and_unpack_pcm_anchors(state, dtype)
    )
    curr_left_b = jnp.broadcast_to(left_pose[None, :], (cap, 7))
    curr_right_b = jnp.broadcast_to(right_pose[None, :], (cap, 7))

    w_left = _anchored_world_points(curr_left_b, st_left_a, occupied)
    w_right = _anchored_world_points(curr_right_b, st_right_a, occupied)
    carrier = _carrier_rotation(
        st_left_p, st_right_p, curr_left_b, curr_right_b, occupied
    )
    n_curr = _safe_unit_normal(contract("cij,cj->ci", carrier, state.normal))
    b_curr = jax.vmap(contact_tangent_basis)(n_curr)

    old_world_imp = state.normal * state.impulse[:, :1] + contract(
        "cij,cj->ci", state.tangent_basis, state.impulse[:, 1:]
    )
    old_world_slip = contract("cij,cj->ci", state.tangent_basis, state.slip)
    rot_imp = contract("cij,cj->ci", carrier, old_world_imp)
    rot_slip = contract("cij,cj->ci", carrier, old_world_slip)
    imp_curr = _project_world_impulse(rot_imp, n_curr, b_curr)
    slip_curr = contract("cij,ci->cj", b_curr, rot_slip)

    delta = w_left - w_right
    normal_sep = jnp.sum(delta * n_curr, axis=-1)
    tangent_delta = delta - normal_sep[:, None] * n_curr
    drift_sq = jnp.sum(tangent_delta * tangent_delta, axis=-1)

    normal_thresh = jnp.maximum(
        jnp.asarray(policy.normal_eviction_factor, dtype=dtype) * min_margin,
        jnp.asarray(policy.breaking_threshold, dtype=dtype),
    )
    drift_lim = jnp.asarray(policy.drift_eviction_factor, dtype=dtype) * min_margin
    drift_thresh_sq = drift_lim * drift_lim

    evicted_normal = occupied & (normal_sep > normal_thresh)
    evicted_drift = occupied & ~evicted_normal & (drift_sq > drift_thresh_sq)
    retained = occupied & ~evicted_normal & ~evicted_drift
    midpoint = 0.5 * (w_left + w_right)

    return _RetainedPriorPool(
        retained=retained,
        evicted_normal=evicted_normal,
        evicted_drift=evicted_drift,
        world_left=jnp.where(retained[:, None], w_left, zero),
        world_right=jnp.where(retained[:, None], w_right, zero),
        midpoint=jnp.where(retained[:, None], midpoint, zero),
        local_left=jnp.where(retained[:, None], st_left_a, zero),
        local_right=jnp.where(retained[:, None], st_right_a, zero),
        normal=jnp.where(retained[:, None], n_curr, zero),
        tangent_basis=jnp.where(retained[:, None, None], b_curr, zero),
        signed_distance=jnp.where(retained, normal_sep, zero),
        impulse=jnp.where(retained[:, None], imp_curr, zero),
        slip=jnp.where(retained[:, None], slip_curr, zero),
        branch=jnp.where(
            retained,
            state.branch,
            jnp.asarray(int(ContactConeBranch.UNCLASSIFIED), dtype=jnp.int8),
        ),
        age=jnp.where(
            retained,
            state.age + jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        ).astype(jnp.int32),
        route_key=jnp.where(
            retained,
            state.route_keys,
            jnp.asarray(0, dtype=state.route_keys.dtype),
        ).astype(state.route_keys.dtype),
        material_revision=jnp.where(
            retained,
            state.material_revision,
            jnp.asarray(0, dtype=jnp.int64),
        ).astype(jnp.int64),
    )


def _match_and_merge_pcm_pool(
    state: ContactManifoldState,
    prior: _RetainedPriorPool,
    cand_left: Array,
    cand_right: Array,
    cand_normal: Array,
    cand_sd: Array,
    cand_valid: Array,
    cand_keys: Array,
    cand_mat_rev: Array,
    left_pose: Array,
    right_pose: Array,
    min_margin: Array,
    policy: GeometricPCMReductionPolicy,
    /,
) -> tuple[_MergedPCMPool, Array]:
    """Match new candidates to retained prior points for warm-start transfer and merge."""
    dtype = cand_left.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    m = cand_left.shape[0]
    cap = state.capacity

    if m == 0:
        return (
            _MergedPCMPool(
                valid=prior.retained,
                world_left=prior.world_left,
                world_right=prior.world_right,
                midpoint=prior.midpoint,
                local_left=prior.local_left,
                local_right=prior.local_right,
                normal=prior.normal,
                tangent_basis=prior.tangent_basis,
                signed_distance=prior.signed_distance,
                impulse=prior.impulse,
                slip=prior.slip,
                branch=prior.branch,
                age=prior.age,
                route_key=prior.route_key,
                material_revision=prior.material_revision,
            ),
            jnp.asarray(0, dtype=jnp.int32),
        )

    cand_n = _safe_unit_normal(cand_normal)
    cand_b = jax.vmap(contact_tangent_basis)(cand_n)
    cand_mid = 0.5 * (cand_left + cand_right)
    cand_local_l = _world_to_local_anchor(left_pose, cand_left)
    cand_local_r = _world_to_local_anchor(right_pose, cand_right)

    diff = cand_mid[:, None, :] - prior.midpoint[None, :, :]
    dist_sq = jnp.sum(diff * diff, axis=-1)
    cos_n = contract("mi,ci->mc", cand_n, prior.normal)
    match_lim = jnp.asarray(policy.match_distance_factor, dtype=dtype) * min_margin
    eligible = (
        cand_valid[:, None]
        & prior.retained[None, :]
        & (dist_sq <= match_lim * match_lim)
        & (cos_n >= jnp.asarray(policy.normal_cluster_cos, dtype=dtype))
    )
    masked_d2 = jnp.where(eligible, dist_sq, inf)
    best_prior_for_cand = jnp.argmin(masked_d2, axis=1).astype(jnp.int32)
    cand_has_match = jnp.any(eligible, axis=1)
    best_cand_for_prior = jnp.argmin(masked_d2, axis=0).astype(jnp.int32)
    cand_indices = jnp.arange(m, dtype=jnp.int32)
    matched = cand_has_match & (best_cand_for_prior[best_prior_for_cand] == cand_indices)

    prior_superseded = (
        jnp.zeros((cap,), dtype=jnp.bool_)
        .at[jnp.where(matched, best_prior_for_cand, jnp.asarray(cap, dtype=jnp.int32))]
        .set(jnp.asarray(True, dtype=jnp.bool_), mode="drop")
    )

    matched_imp, matched_slip, defined = _normal_parallel_transport(
        prior.normal[best_prior_for_cand],
        prior.tangent_basis[best_prior_for_cand],
        prior.impulse[best_prior_for_cand],
        prior.slip[best_prior_for_cand],
        cand_n,
        cand_b,
    )
    material_changed = matched & (
        cand_mat_rev != prior.material_revision[best_prior_for_cand]
    )
    inherit = matched & ~material_changed & defined
    cand_imp = jnp.where(inherit[:, None], matched_imp, zero)
    cand_slip = jnp.where(inherit[:, None], matched_slip, zero)
    cand_branch = jnp.where(
        inherit,
        prior.branch[best_prior_for_cand],
        jnp.asarray(int(ContactConeBranch.UNCLASSIFIED), dtype=jnp.int8),
    ).astype(jnp.int8)
    cand_age = jnp.where(
        matched,
        prior.age[best_prior_for_cand],
        jnp.asarray(0, dtype=jnp.int32),
    ).astype(jnp.int32)
    cand_key = jnp.where(matched, prior.route_key[best_prior_for_cand], cand_keys).astype(
        state.route_keys.dtype
    )

    prior_keep = prior.retained & ~prior_superseded
    pool = _MergedPCMPool(
        valid=jnp.concatenate((prior_keep, cand_valid), axis=0),
        world_left=jnp.concatenate((prior.world_left, cand_left), axis=0),
        world_right=jnp.concatenate((prior.world_right, cand_right), axis=0),
        midpoint=jnp.concatenate((prior.midpoint, cand_mid), axis=0),
        local_left=jnp.concatenate((prior.local_left, cand_local_l), axis=0),
        local_right=jnp.concatenate((prior.local_right, cand_local_r), axis=0),
        normal=jnp.concatenate((prior.normal, cand_n), axis=0),
        tangent_basis=jnp.concatenate((prior.tangent_basis, cand_b), axis=0),
        signed_distance=jnp.concatenate((prior.signed_distance, cand_sd), axis=0),
        impulse=jnp.concatenate((prior.impulse, cand_imp), axis=0),
        slip=jnp.concatenate((prior.slip, cand_slip), axis=0),
        branch=jnp.concatenate((prior.branch, cand_branch), axis=0),
        age=jnp.concatenate((prior.age, cand_age), axis=0),
        route_key=jnp.concatenate((prior.route_key, cand_key), axis=0),
        material_revision=jnp.concatenate(
            (prior.material_revision, cand_mat_rev), axis=0
        ),
    )
    return pool, jnp.sum(inherit, dtype=jnp.int32)


def _cluster_and_reduce_pcm_pool(
    pool: _MergedPCMPool,
    capacity: int,
    policy: GeometricPCMReductionPolicy,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Cluster pool points by normal alignment and reduce each cluster to 4 points."""
    dtype = pool.midpoint.dtype
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    cos_thresh = jnp.asarray(policy.normal_cluster_cos, dtype=dtype)
    depths = -pool.signed_distance

    type _ClusterCarry = tuple[Array, Array, Array, Array, Array]

    init_carry: _ClusterCarry = (
        pool.valid,
        jnp.zeros((capacity,), dtype=jnp.int32),
        jnp.zeros((capacity,), dtype=jnp.bool_),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )

    def body(_: int, carry: _ClusterCarry) -> _ClusterCarry:
        unassigned, out_idx, out_occ, total_sel, clusters = carry
        has_seed = jnp.any(unassigned)
        seed = jnp.argmax(jnp.where(unassigned, depths, neg_inf)).astype(jnp.int32)
        seed_n = pool.normal[seed]
        in_cluster = unassigned & has_seed & ((pool.normal @ seed_n) >= cos_thresh)
        sel_idx, sel_mask, sel_count = reduce_contact_manifold_4pt(
            pool.midpoint, depths, in_cluster, seed_n
        )
        sel_mask = sel_mask & has_seed
        sel_count = jnp.where(has_seed, sel_count, jnp.asarray(0, dtype=jnp.int32))
        offsets = total_sel + jnp.arange(4, dtype=jnp.int32)
        cap_i32 = jnp.asarray(capacity, dtype=jnp.int32)
        fits = sel_mask & (offsets < cap_i32)
        target = jnp.where(fits, offsets, cap_i32)
        out_idx = out_idx.at[target].set(sel_idx, mode="drop")
        out_occ = out_occ.at[target].set(jnp.asarray(True, dtype=jnp.bool_), mode="drop")
        unassigned = unassigned & ~in_cluster
        return (
            unassigned,
            out_idx,
            out_occ,
            total_sel + sel_count,
            clusters + has_seed.astype(jnp.int32),
        )

    rem_unassigned, out_idx, out_occ, total_sel, cluster_count = jax.lax.fori_loop(
        0, policy.max_clusters, body, init_carry
    )
    overflow = (total_sel > capacity) | jnp.any(rem_unassigned)
    return out_idx, out_occ, total_sel, cluster_count, overflow


def _prepare_pcm_candidates(
    state: ContactManifoldState,
    candidate_points_left: ConvertibleToArray,
    candidate_points_right: ConvertibleToArray,
    candidate_normals: ConvertibleToArray,
    candidate_valid: ConvertibleToArray,
    left_pose: ConvertibleToArray,
    right_pose: ConvertibleToArray,
    min_margin: ConvertibleToArray,
    candidate_signed_distances: ConvertibleToArray | None,
    candidate_route_keys: ConvertibleToArray | None,
    material_revision: ConvertibleToArray,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Validate and canonicalize geometric PCM candidate inputs and auto-generated keys."""
    dtype = state.impulse.dtype
    cand_l = jnp.asarray(candidate_points_left, dtype=dtype)
    cand_r = jnp.asarray(candidate_points_right, dtype=dtype)
    cand_n = jnp.asarray(candidate_normals, dtype=dtype)
    cand_v = jnp.asarray(candidate_valid, dtype=jnp.bool_)
    pose_l = jnp.asarray(left_pose, dtype=dtype)
    pose_r = jnp.asarray(right_pose, dtype=dtype)
    margin = jnp.asarray(min_margin, dtype=dtype).reshape(())
    if cand_l.ndim != 2 or cand_l.shape[1] != 3:
        raise ValueError("candidate_points_left must have shape (M, 3).")
    m = cand_l.shape[0]
    if cand_r.shape != (m, 3) or cand_n.shape != (m, 3) or cand_v.shape != (m,):
        raise ValueError("Candidate points, normals, and valid mask shapes disagree.")
    if pose_l.shape != (7,) or pose_r.shape != (7,):
        raise ValueError("left_pose and right_pose must have shape (7,).")
    cand_sd = (
        jnp.sum((cand_l - cand_r) * _safe_unit_normal(cand_n), axis=-1)
        if candidate_signed_distances is None
        else jnp.asarray(candidate_signed_distances, dtype=dtype)
    )
    if cand_sd.shape != (m,):
        raise ValueError("candidate_signed_distances must have shape (M,).")
    if candidate_route_keys is None:
        key_dtype = state.route_keys.dtype
        zero_key = jnp.asarray(0, dtype=key_dtype)
        one_key = jnp.asarray(1, dtype=key_dtype)
        max_retained = jnp.max(
            jnp.where(state.occupied, state.route_keys, zero_key),
            initial=zero_key,
        )
        base_id = jnp.maximum(
            max_retained + one_key,
            state.transaction_revision.astype(key_dtype) + one_key,
        )
        cand_keys = base_id + jnp.arange(m, dtype=key_dtype)
    else:
        cand_keys = jnp.asarray(candidate_route_keys, dtype=state.route_keys.dtype)
        if cand_keys.shape != (m,):
            raise ValueError("candidate_route_keys must have shape (M,).")
    mat_rev_arr = jnp.asarray(material_revision, dtype=jnp.int64)
    if mat_rev_arr.shape == ():
        cand_mat_rev = jnp.full((m,), mat_rev_arr, dtype=jnp.int64)
    elif mat_rev_arr.shape == (m,):
        cand_mat_rev = mat_rev_arr
    else:
        raise ValueError("material_revision must be scalar or candidate-shaped (M,).")
    return (
        cand_l,
        cand_r,
        cand_n,
        cand_v,
        cand_sd,
        cand_keys,
        cand_mat_rev,
        pose_l,
        pose_r,
        margin,
    )


def update_geometric_pcm_manifold(
    state: ContactManifoldState,
    candidate_points_left: ConvertibleToArray,
    candidate_points_right: ConvertibleToArray,
    candidate_normals: ConvertibleToArray,
    candidate_valid: ConvertibleToArray,
    left_pose: ConvertibleToArray,
    right_pose: ConvertibleToArray,
    min_margin: ConvertibleToArray,
    /,
    *,
    policy: GeometricPCMReductionPolicy = GeometricPCMReductionPolicy(),
    candidate_signed_distances: ConvertibleToArray | None = None,
    candidate_route_keys: ConvertibleToArray | None = None,
    material_revision: ConvertibleToArray = 0,
    geometry_revision: ConvertibleToArray = 0,
) -> GeometricPCMUpdateResult:
    """Update an SE(3)-anchored persistent contact manifold by geometric 4-pt PCM.

    Conventions match :class:`ContactManifoldState`: ``candidate_normals`` point
    from the right body toward the left body so signed separation is
    ``(p_left - p_right) · normal`` (negative in penetration).  Prior local
    anchors are transformed into the current body poses, points exceeding
    normal separation or tangential drift² ``> (drift_eviction_factor *
    min_margin)^2`` are evicted, new candidates inherit transported warm-start
    impulses and slip from matched retained points, and normal clusters
    (``n1 · n2 >= normal_cluster_cos``) are each reduced via
    :func:`reduce_contact_manifold_4pt`.
    """
    if not isinstance(state, ContactManifoldState):
        raise TypeError("state must be ContactManifoldState.")
    if not isinstance(policy, GeometricPCMReductionPolicy):
        raise TypeError("policy must be GeometricPCMReductionPolicy.")
    if state.ambient_dimension != 3 or state.witness_count < 2:
        raise ValueError(
            "Geometric PCM requires a 3-D ContactManifoldState with witness_count >= 2."
        )
    dtype = state.impulse.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    (
        cand_l,
        cand_r,
        cand_n,
        cand_v,
        cand_sd,
        cand_keys,
        cand_mat_rev,
        pose_l,
        pose_r,
        margin,
    ) = _prepare_pcm_candidates(
        state,
        candidate_points_left,
        candidate_points_right,
        candidate_normals,
        candidate_valid,
        left_pose,
        right_pose,
        min_margin,
        candidate_signed_distances,
        candidate_route_keys,
        material_revision,
    )
    geom_rev = jnp.asarray(geometry_revision, dtype=jnp.int64).reshape(())

    prior = _evaluate_prior_pcm_points(state, pose_l, pose_r, margin, policy)
    pool, matched_count = _match_and_merge_pcm_pool(
        state,
        prior,
        cand_l,
        cand_r,
        cand_n,
        cand_sd,
        cand_v,
        cand_keys,
        cand_mat_rev,
        pose_l,
        pose_r,
        margin,
        policy,
    )
    sel_idx, sel_occ, total_sel, cluster_count, overflow = _cluster_and_reduce_pcm_pool(
        pool, state.capacity, policy
    )

    # Sort selected slots by canonical route_key with unoccupied slots last.
    sel_keys_raw = jnp.where(
        sel_occ, pool.route_key[sel_idx], jnp.asarray(0, dtype=pool.route_key.dtype)
    )
    sort_order = jnp.lexsort((sel_keys_raw, ~sel_occ))
    final_idx = sel_idx[sort_order]
    occupied = sel_occ[sort_order]

    def masked(arr: Array) -> Array:
        vals = arr[final_idx]
        mask = occupied.reshape(occupied.shape + (1,) * (vals.ndim - 1))
        return jnp.where(mask, vals, jnp.zeros_like(vals))

    w_l_out = masked(pool.world_left)
    w_r_out = masked(pool.world_right)
    witness_out = jnp.zeros((state.capacity, state.witness_count, 3), dtype=dtype)
    witness_out = witness_out.at[:, 0, :].set(w_l_out).at[:, 1, :].set(w_r_out)
    out_keys = masked(pool.route_key)
    out_normal = masked(pool.normal)
    out_basis = masked(pool.tangent_basis)
    out_impulse = masked(pool.impulse)
    out_slip = masked(pool.slip)
    out_branch = jnp.where(
        occupied,
        pool.branch[final_idx],
        jnp.asarray(int(ContactConeBranch.UNCLASSIFIED), dtype=jnp.int8),
    ).astype(jnp.int8)
    out_age = masked(pool.age).astype(jnp.int32)
    out_mat_rev = masked(pool.material_revision).astype(jnp.int64)
    out_sd = masked(pool.signed_distance)
    out_local_l = masked(pool.local_left)
    out_local_r = masked(pool.local_right)
    ident_poses = _identity_poses((state.capacity,), dtype)
    out_pose_l = jnp.where(occupied[:, None], pose_l[None, :], ident_poses)
    out_pose_r = jnp.where(occupied[:, None], pose_r[None, :], ident_poses)
    out_retention = jnp.where(
        occupied, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
    )

    next_state = ContactManifoldState(
        out_keys,
        occupied,
        occupied,
        witness_out,
        out_normal,
        out_basis,
        out_impulse,
        out_branch,
        out_slip,
        out_age,
        out_retention,
        out_mat_rev,
        geom_rev,
        state.transaction_revision + jnp.asarray(1, dtype=jnp.int64),
        catalogue_id=state.catalogue_id,
        left_local_anchor=out_local_l,
        right_local_anchor=out_local_r,
        left_pose=out_pose_l,
        right_pose=out_pose_r,
    )
    stale_geometry = geom_rev < state.geometry_revision
    finite = (
        _manifold_finite(next_state, out_impulse, zero)
        & jnp.isfinite(margin)
        & (margin > zero)
        & jnp.all(jnp.isfinite(pose_l))
        & jnp.all(jnp.isfinite(pose_r))
        & jnp.all(jnp.isfinite(out_sd))
    )
    successful = finite & ~overflow & ~stale_geometry
    return GeometricPCMUpdateResult(
        state=next_state,
        warm_start=out_impulse,
        signed_distances=out_sd,
        retained_count=jnp.sum(prior.retained, dtype=jnp.int32),
        evicted_normal_count=jnp.sum(prior.evicted_normal, dtype=jnp.int32),
        evicted_drift_count=jnp.sum(prior.evicted_drift, dtype=jnp.int32),
        matched_warm_start_count=matched_count,
        active_count=jnp.minimum(total_sel, jnp.asarray(state.capacity, dtype=jnp.int32)),
        cluster_count=cluster_count,
        overflow=overflow,
        finite=finite,
        successful=successful,
    )


__all__ = [
    "ContactFrameTransport",
    "ContactManifoldObservation",
    "ContactManifoldPolicy",
    "ContactManifoldState",
    "ContactManifoldTransition",
    "GeometricPCMReductionPolicy",
    "GeometricPCMUpdateResult",
    "record_contact_response",
    "se3_midpoint_relative_displacement",
    "update_contact_manifold",
    "update_geometric_pcm_manifold",
]
