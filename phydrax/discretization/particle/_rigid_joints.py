#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.ein import contract

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._tree_math import tree_allfinite
from ...typing import checked, parse
from ._rigid_body import (
    _principal_angle,
    _quaternion_conjugate,
    _quaternion_multiply,
    _rigid_body_relative_rotation,
    _rigid_body_retract_pose,
    _rigid_body_rotation_matrix,
    PreparedRigidBodySet,
    RigidBodyKinematics,
)


def _joint_vectors(
    owner: str,
    joint_ids: ArrayLike,
    left_body_ids: ArrayLike,
    right_body_ids: ArrayLike,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    identifiers = np.asarray(joint_ids)
    left = np.asarray(left_body_ids)
    right = np.asarray(right_body_ids)
    if (
        identifiers.ndim != 1
        or left.shape != identifiers.shape
        or right.shape != identifiers.shape
    ):
        raise ValueError(f"{owner} joint IDs and endpoint IDs must be matching vectors.")
    if not all(
        np.issubdtype(value.dtype, np.integer) for value in (identifiers, left, right)
    ):
        raise TypeError(f"{owner} joint and endpoint IDs must be integers.")
    if np.unique(identifiers).size != identifiers.size:
        raise ValueError(f"{owner} joint IDs must be unique.")
    if np.any(left == right):
        raise ValueError(f"{owner} joint endpoints must be distinct.")
    return (
        identifiers.astype(np.int64, copy=False),
        left.astype(np.int64, copy=False),
        right.astype(np.int64, copy=False),
    )


def _reference_vectors(
    owner: str,
    value: ArrayLike,
    count: int,
    /,
) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[0] != count or array.shape[1] not in (2, 3):
        raise ValueError(f"{owner} must have shape ({count}, 2) or ({count}, 3).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{owner} must be finite.")
    return array


class BallJointSetPlan(StrictModule, NonTrainableState):
    joint_ids: Array
    left_body_ids: Array
    right_body_ids: Array
    reference_anchors: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        left_body_ids: ArrayLike,
        right_body_ids: ArrayLike,
        reference_anchors: ArrayLike,
        /,
        *,
        plan_id: str | None = None,
    ) -> None:
        identifiers, left, right = _joint_vectors(
            "Ball", joint_ids, left_body_ids, right_body_ids
        )
        anchors = _reference_vectors(
            "Ball reference_anchors", reference_anchors, identifiers.size
        )
        generated = canonical_fingerprint(
            {
                "kind": "ball-joint-set-plan",
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": identifiers,
                        "left": left,
                        "right": right,
                        "anchors": anchors,
                    }
                ),
            }
        )
        self.joint_ids = jnp.asarray(identifiers)
        self.left_body_ids = jnp.asarray(left)
        self.right_body_ids = jnp.asarray(right)
        self.reference_anchors = jnp.asarray(anchors)
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]


class FixedJointSetPlan(StrictModule, NonTrainableState):
    joint_ids: Array
    left_body_ids: Array
    right_body_ids: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        left_body_ids: ArrayLike,
        right_body_ids: ArrayLike,
        /,
        *,
        plan_id: str | None = None,
    ) -> None:
        identifiers, left, right = _joint_vectors(
            "Fixed", joint_ids, left_body_ids, right_body_ids
        )
        generated = canonical_fingerprint(
            {
                "kind": "fixed-joint-set-plan",
                "values": array_tree_fingerprint(
                    {"joint_ids": identifiers, "left": left, "right": right}
                ),
            }
        )
        self.joint_ids = jnp.asarray(identifiers)
        self.left_body_ids = jnp.asarray(left)
        self.right_body_ids = jnp.asarray(right)
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]


class HingeJointSetPlan(StrictModule, NonTrainableState):
    joint_ids: Array
    left_body_ids: Array
    right_body_ids: Array
    reference_anchors: Array
    reference_axes: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        left_body_ids: ArrayLike,
        right_body_ids: ArrayLike,
        reference_anchors: ArrayLike,
        reference_axes: ArrayLike,
        /,
        *,
        plan_id: str | None = None,
    ) -> None:
        identifiers, left, right = _joint_vectors(
            "Hinge", joint_ids, left_body_ids, right_body_ids
        )
        anchors = _reference_vectors(
            "Hinge reference_anchors", reference_anchors, identifiers.size
        )
        axes = _reference_vectors(
            "Hinge reference_axes", reference_axes, identifiers.size
        )
        if anchors.shape[1] != 3 or axes.shape[1] != 3:
            raise ValueError("Hinge reference geometry must be three-dimensional.")
        norms = np.linalg.norm(axes, axis=-1)
        if np.any(norms <= np.finfo(np.float64).eps):
            raise ValueError("Hinge reference axes must be nonzero.")
        axes = axes / norms[:, None]
        generated = canonical_fingerprint(
            {
                "kind": "hinge-joint-set-plan",
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": identifiers,
                        "left": left,
                        "right": right,
                        "anchors": anchors,
                        "axes": axes,
                    }
                ),
            }
        )
        self.joint_ids = jnp.asarray(identifiers)
        self.left_body_ids = jnp.asarray(left)
        self.right_body_ids = jnp.asarray(right)
        self.reference_anchors = jnp.asarray(anchors)
        self.reference_axes = jnp.asarray(axes)
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]


class PrismaticJointSetPlan(StrictModule, NonTrainableState):
    joint_ids: Array
    left_body_ids: Array
    right_body_ids: Array
    reference_anchors: Array
    reference_axes: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        left_body_ids: ArrayLike,
        right_body_ids: ArrayLike,
        reference_anchors: ArrayLike,
        reference_axes: ArrayLike,
        /,
        *,
        plan_id: str | None = None,
    ) -> None:
        identifiers, left, right = _joint_vectors(
            "Prismatic", joint_ids, left_body_ids, right_body_ids
        )
        anchors = _reference_vectors(
            "Prismatic reference_anchors", reference_anchors, identifiers.size
        )
        axes = _reference_vectors(
            "Prismatic reference_axes", reference_axes, identifiers.size
        )
        if anchors.shape != axes.shape:
            raise ValueError("Prismatic anchors and axes must have matching dimensions.")
        norms = np.linalg.norm(axes, axis=-1)
        if np.any(norms <= np.finfo(np.float64).eps):
            raise ValueError("Prismatic reference axes must be nonzero.")
        axes = axes / norms[:, None]
        generated = canonical_fingerprint(
            {
                "kind": "prismatic-joint-set-plan",
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": identifiers,
                        "left": left,
                        "right": right,
                        "anchors": anchors,
                        "axes": axes,
                    }
                ),
            }
        )
        self.joint_ids = jnp.asarray(identifiers)
        self.left_body_ids = jnp.asarray(left)
        self.right_body_ids = jnp.asarray(right)
        self.reference_anchors = jnp.asarray(anchors)
        self.reference_axes = jnp.asarray(axes)
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]


class DistanceJointSetPlan(StrictModule, NonTrainableState):
    joint_ids: Array
    left_body_ids: Array
    right_body_ids: Array
    reference_left_anchors: Array
    reference_right_anchors: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        left_body_ids: ArrayLike,
        right_body_ids: ArrayLike,
        reference_left_anchors: ArrayLike,
        reference_right_anchors: ArrayLike,
        /,
        *,
        plan_id: str | None = None,
    ) -> None:
        identifiers, left, right = _joint_vectors(
            "Distance", joint_ids, left_body_ids, right_body_ids
        )
        left_anchors = _reference_vectors(
            "Distance reference_left_anchors",
            reference_left_anchors,
            identifiers.size,
        )
        right_anchors = _reference_vectors(
            "Distance reference_right_anchors",
            reference_right_anchors,
            identifiers.size,
        )
        if left_anchors.shape != right_anchors.shape:
            raise ValueError("Distance anchors must have matching dimensions.")
        rest = np.linalg.norm(right_anchors - left_anchors, axis=-1)
        if np.any(rest <= np.finfo(np.float64).eps):
            raise ValueError("Distance-joint reference lengths must be positive.")
        generated = canonical_fingerprint(
            {
                "kind": "distance-joint-set-plan",
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": identifiers,
                        "left": left,
                        "right": right,
                        "left_anchors": left_anchors,
                        "right_anchors": right_anchors,
                    }
                ),
            }
        )
        self.joint_ids = jnp.asarray(identifiers)
        self.left_body_ids = jnp.asarray(left)
        self.right_body_ids = jnp.asarray(right)
        self.reference_left_anchors = jnp.asarray(left_anchors)
        self.reference_right_anchors = jnp.asarray(right_anchors)
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]


type D6RotationMode = Literal["none", "axial-1", "euler-2", "spherical"]


def _d6_rotation_widths(mode: D6RotationMode, /) -> tuple[int, int]:
    match mode:
        case "none":
            return 0, 0
        case "axial-1":
            return 1, 1
        case "euler-2":
            return 2, 2
        case "spherical":
            return 4, 3
        case unknown:
            assert_never(unknown)


def _validate_d6_translation_mask(
    mask: tuple[bool, bool, bool], /
) -> tuple[bool, bool, bool]:
    if not isinstance(mask, tuple) or not all(
        isinstance(flag, bool | np.bool_) for flag in mask
    ):
        raise TypeError("D6 translation_mask must be a tuple of booleans.")
    if len(mask) != 3:
        raise ValueError("D6 translation_mask must have length three.")
    return (bool(mask[0]), bool(mask[1]), bool(mask[2]))


def _validate_d6_frames(
    reference_frames: ArrayLike | None,
    count: int,
    default_dtype: np.dtype,
    /,
) -> np.ndarray:
    if reference_frames is None:
        return np.broadcast_to(np.eye(3, dtype=default_dtype), (count, 3, 3)).copy()
    frames = np.asarray(reference_frames)
    if np.issubdtype(frames.dtype, np.bool_):
        raise TypeError("D6 reference_frames must contain numeric rotation matrices.")
    if not np.issubdtype(frames.dtype, np.floating):
        frames = frames.astype(np.float64)
    if frames.shape != (count, 3, 3):
        raise ValueError(f"D6 reference_frames must have shape ({count}, 3, 3).")
    if not np.all(np.isfinite(frames)):
        raise ValueError("D6 reference_frames must be finite.")
    if count > 0:
        tolerance = 1.0e-6 if frames.dtype == np.float64 else 1.0e-5
        gram = contract("nji,njk->nik", frames, frames)
        eye = np.eye(3, dtype=frames.dtype)
        if not np.allclose(gram, eye, rtol=0.0, atol=tolerance):
            raise ValueError("D6 reference_frames must be orthogonal.")
        determinant = np.linalg.det(frames)
        if not np.allclose(determinant, 1.0, rtol=0.0, atol=tolerance):
            raise ValueError("D6 reference_frames must be proper SO(3) rotations.")
    return frames


@final
class D6JointSetPlan(StrictModule, NonTrainableState):
    """Three-dimensional multi-DOF joint set with selective translation and rotation.

    ``reference_frames`` specifies each joint's proper SO(3) frame in the world
    reference pose (columns are the local x, y, z joint axes). ``translation_mask``
    selects free translation along those three axes, and ``rotation_mode`` selects
    zero, axial-1, euler-2, or spherical (unit quaternion) rotational freedom.
    """

    joint_ids: Array
    left_body_ids: Array
    right_body_ids: Array
    reference_anchors: Array
    reference_frames: Array
    translation_mask: tuple[bool, bool, bool] = eqx.field(static=True)
    rotation_mode: D6RotationMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_ids: ArrayLike,
        left_body_ids: ArrayLike,
        right_body_ids: ArrayLike,
        reference_anchors: ArrayLike,
        *,
        reference_frames: ArrayLike | None = None,
        translation_mask: tuple[bool, bool, bool] = (False, False, False),
        rotation_mode: D6RotationMode = "none",
        plan_id: str | None = None,
    ) -> None:
        identifiers, left, right = _joint_vectors(
            "D6", joint_ids, left_body_ids, right_body_ids
        )
        anchors = _reference_vectors(
            "D6 reference_anchors", reference_anchors, identifiers.size
        )
        if anchors.shape[1] != 3:
            raise ValueError("D6 reference geometry must be three-dimensional.")
        if not np.issubdtype(anchors.dtype, np.floating):
            anchors = anchors.astype(np.float64)
        mask = _validate_d6_translation_mask(translation_mask)
        mode = parse(rotation_mode, D6RotationMode, "rotation_mode")
        frames = _validate_d6_frames(reference_frames, identifiers.size, anchors.dtype)
        generated = canonical_fingerprint(
            {
                "kind": "d6-joint-set-plan",
                "translation_mask": list(mask),
                "rotation_mode": mode,
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": identifiers,
                        "left": left,
                        "right": right,
                        "anchors": anchors,
                        "frames": frames,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(identifiers)
        self.left_body_ids = jnp.asarray(left)
        self.right_body_ids = jnp.asarray(right)
        self.reference_anchors = jnp.asarray(anchors)
        self.reference_frames = jnp.asarray(frames)
        self.translation_mask = mask
        self.rotation_mode = mode
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.joint_ids.shape[0]

    @property
    def configuration_width(self) -> int:
        q_rot, _ = _d6_rotation_widths(self.rotation_mode)
        return sum(self.translation_mask) + q_rot

    @property
    def velocity_width(self) -> int:
        _, v_rot = _d6_rotation_widths(self.rotation_mode)
        return sum(self.translation_mask) + v_rot


def _validate_mimic_acyclic(followers: np.ndarray, leaders: np.ndarray, /) -> None:
    leader_of = {
        int(follower): int(leader)
        for follower, leader in zip(followers.tolist(), leaders.tolist())
    }
    state: dict[int, int] = {}
    for start in leader_of:
        if state.get(start, 0) != 0:
            continue
        node = start
        path: list[int] = []
        while node in leader_of and state.get(node, 0) == 0:
            state[node] = 1
            path.append(node)
            node = leader_of[node]
        if state.get(node, 0) == 1:
            raise ValueError("Mimic joint coupling graph must be acyclic.")
        for visited in path:
            state[visited] = 2


def _validate_mimic_joint_ids(
    follower_joint_ids: ArrayLike,
    leader_joint_ids: ArrayLike,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    followers = np.asarray(follower_joint_ids)
    leaders = np.asarray(leader_joint_ids)
    if not np.issubdtype(followers.dtype, np.integer) or not np.issubdtype(
        leaders.dtype, np.integer
    ):
        raise TypeError(
            "Mimic follower_joint_ids and leader_joint_ids must contain integers."
        )
    if followers.ndim != 1 or leaders.shape != followers.shape:
        raise ValueError(
            "Mimic follower_joint_ids and leader_joint_ids must be matching 1D vectors."
        )
    followers_ = followers.astype(np.int64, copy=False)
    leaders_ = leaders.astype(np.int64, copy=False)
    if np.unique(followers_).size != followers_.size:
        raise ValueError("Mimic follower_joint_ids must be unique.")
    if np.any(followers_ == leaders_):
        raise ValueError("A joint cannot mimic itself.")
    _validate_mimic_acyclic(followers_, leaders_)
    return followers_, leaders_


def _validate_mimic_coefficients(
    multiplier: ArrayLike,
    offset: ArrayLike | None,
    expected_shape: tuple[int, ...],
    /,
) -> tuple[np.ndarray, np.ndarray]:
    raw_multiplier = np.asarray(multiplier)
    if np.issubdtype(raw_multiplier.dtype, np.bool_):
        raise TypeError("Mimic multiplier must be numeric.")
    multiplier_ = raw_multiplier.astype(np.float64, copy=False)
    if offset is None:
        offset_ = np.zeros(expected_shape, dtype=np.float64)
    else:
        raw_offset = np.asarray(offset)
        if np.issubdtype(raw_offset.dtype, np.bool_):
            raise TypeError("Mimic offset must be numeric.")
        offset_ = raw_offset.astype(np.float64, copy=False)
    if multiplier_.shape != expected_shape or offset_.shape != expected_shape:
        raise ValueError(
            "Mimic multiplier and offset must be 1D vectors matching follower_joint_ids."
        )
    if not np.all(np.isfinite(multiplier_)) or not np.all(np.isfinite(offset_)):
        raise ValueError("Mimic multiplier and offset must be finite.")
    return multiplier_, offset_


def _validate_mimic_compliance(
    natural_frequency: ArrayLike | None,
    damping_ratio: ArrayLike | None,
    expected_shape: tuple[int, ...],
    /,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if natural_frequency is None:
        if damping_ratio is not None:
            raise ValueError("Mimic damping_ratio requires natural_frequency.")
        return None, None
    raw_freq = np.asarray(natural_frequency)
    if np.issubdtype(raw_freq.dtype, np.bool_):
        raise TypeError("Mimic natural_frequency must be numeric.")
    freq = raw_freq.astype(np.float64, copy=False)
    if freq.ndim == 0:
        freq = np.full(expected_shape, freq, dtype=np.float64)
    elif freq.shape != expected_shape:
        raise ValueError(
            "Mimic natural_frequency must be scalar or match follower_joint_ids."
        )
    if not np.all(np.isfinite(freq)) or np.any(freq < 0.0):
        raise ValueError("Mimic natural_frequency must be finite and nonnegative.")

    if damping_ratio is None:
        damp = np.ones(expected_shape, dtype=np.float64)
    else:
        raw_damp = np.asarray(damping_ratio)
        if np.issubdtype(raw_damp.dtype, np.bool_):
            raise TypeError("Mimic damping_ratio must be numeric.")
        damp = raw_damp.astype(np.float64, copy=False)
        if damp.ndim == 0:
            damp = np.full(expected_shape, damp, dtype=np.float64)
        elif damp.shape != expected_shape:
            raise ValueError(
                "Mimic damping_ratio must be scalar or match follower_joint_ids."
            )
        if not np.all(np.isfinite(damp)) or np.any(damp < 0.0):
            raise ValueError("Mimic damping_ratio must be finite and nonnegative.")
    return freq, damp


def _validate_mimic_effort_bounds(
    effort_bounds: tuple[ArrayLike, ArrayLike] | None,
    expected_shape: tuple[int, ...],
    /,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if effort_bounds is None:
        return None, None
    if not isinstance(effort_bounds, tuple) or len(effort_bounds) != 2:
        raise TypeError("Mimic effort_bounds must be a (lower, upper) tuple or None.")
    raw_lo = np.asarray(effort_bounds[0])
    raw_hi = np.asarray(effort_bounds[1])
    if np.issubdtype(raw_lo.dtype, np.bool_) or np.issubdtype(raw_hi.dtype, np.bool_):
        raise TypeError("Mimic effort_bounds must be numeric.")
    lo = raw_lo.astype(np.float64, copy=False)
    hi = raw_hi.astype(np.float64, copy=False)
    if lo.ndim == 0:
        lo = np.full(expected_shape, lo, dtype=np.float64)
    if hi.ndim == 0:
        hi = np.full(expected_shape, hi, dtype=np.float64)
    if lo.shape != expected_shape or hi.shape != expected_shape:
        raise ValueError(
            "Mimic effort_bounds entries must be scalar or match follower_joint_ids."
        )
    if (
        np.any(np.isnan(lo))
        or np.any(np.isnan(hi))
        or np.any(lo > hi)
        or np.any(lo == np.inf)
        or np.any(hi == -np.inf)
    ):
        raise ValueError(
            "Mimic effort_bounds lower must not exceed upper; NaN, +inf lower, "
            "and -inf upper bounds are invalid."
        )
    return lo, hi


@final
class MimicJointCouplingPlan(StrictModule, NonTrainableState):
    """Affine kinematic coupling ``q_follower = multiplier * q_leader + offset``.

    Optional inertia-invariant physical compliance is parameterized by angular
    ``natural_frequency`` (``omega_n >= 0`` in rad/s; zero denotes a rigid row)
    and dimensionless ``damping_ratio`` (``zeta >= 0``), yielding
    ``k_p = omega_n^2 / r_i``, ``k_d = 2 * omega_n * zeta / r_i``, and
    ``cfm_i = 1 / (h * (h * k_p + k_d))`` from the exact bilateral diagonal
    response ``r_i = (J_B M_tilde^-1 J_B^T)_{ii}``. Optional ``effort_bounds``
    ``(lower, upper)`` caps transmitted mimic effort and enables coupled
    ``ContactBlockIdentity.MIMIC_COUPLING`` box rows.
    """

    follower_joint_ids: Array
    leader_joint_ids: Array
    multiplier: Array
    offset: Array
    natural_frequency: Array | None
    damping_ratio: Array | None
    effort_lower: Array | None
    effort_upper: Array | None
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        follower_joint_ids: ArrayLike,
        leader_joint_ids: ArrayLike,
        multiplier: ArrayLike,
        offset: ArrayLike | None = None,
        *,
        natural_frequency: ArrayLike | None = None,
        damping_ratio: ArrayLike | None = None,
        effort_bounds: tuple[ArrayLike, ArrayLike] | None = None,
        plan_id: str | None = None,
    ) -> None:
        followers_, leaders_ = _validate_mimic_joint_ids(
            follower_joint_ids, leader_joint_ids
        )
        multiplier_, offset_ = _validate_mimic_coefficients(
            multiplier, offset, followers_.shape
        )
        freq_, damp_ = _validate_mimic_compliance(
            natural_frequency, damping_ratio, followers_.shape
        )
        effort_lo_, effort_hi_ = _validate_mimic_effort_bounds(
            effort_bounds, followers_.shape
        )
        fp_values: dict[str, np.ndarray] = {
            "follower_joint_ids": followers_,
            "leader_joint_ids": leaders_,
            "multiplier": multiplier_,
            "offset": offset_,
        }
        if freq_ is not None and damp_ is not None:
            fp_values["natural_frequency"] = freq_
            fp_values["damping_ratio"] = damp_
        if effort_lo_ is not None and effort_hi_ is not None:
            fp_values["effort_lower"] = effort_lo_
            fp_values["effort_upper"] = effort_hi_
        generated = canonical_fingerprint(
            {
                "kind": "mimic-joint-coupling-plan",
                "values": array_tree_fingerprint(fp_values),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.follower_joint_ids = jnp.asarray(followers_)
        self.leader_joint_ids = jnp.asarray(leaders_)
        self.multiplier = jnp.asarray(multiplier_)
        self.offset = jnp.asarray(offset_)
        self.natural_frequency = None if freq_ is None else jnp.asarray(freq_)
        self.damping_ratio = None if damp_ is None else jnp.asarray(damp_)
        self.effort_lower = None if effort_lo_ is None else jnp.asarray(effort_lo_)
        self.effort_upper = None if effort_hi_ is None else jnp.asarray(effort_hi_)
        self.plan_id = identifier

    @property
    def count(self) -> int:
        return self.follower_joint_ids.shape[0]

    @property
    def has_compliance(self) -> bool:
        return self.natural_frequency is not None

    @property
    def has_effort_bounds(self) -> bool:
        return self.effort_lower is not None and self.effort_upper is not None

    @property
    def effort_bounds(self) -> tuple[Array, Array] | None:
        if self.effort_lower is None or self.effort_upper is None:
            return None
        return self.effort_lower, self.effort_upper


class RigidJointGraphPlan(StrictModule, NonTrainableState):
    fixed: FixedJointSetPlan | None
    ball: BallJointSetPlan | None
    hinge: HingeJointSetPlan | None
    prismatic: PrismaticJointSetPlan | None
    distance: DistanceJointSetPlan | None
    d6: D6JointSetPlan | None
    allow_redundant_constraints: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        fixed: FixedJointSetPlan | None = None,
        ball: BallJointSetPlan | None = None,
        hinge: HingeJointSetPlan | None = None,
        prismatic: PrismaticJointSetPlan | None = None,
        distance: DistanceJointSetPlan | None = None,
        d6: D6JointSetPlan | None = None,
        allow_redundant_constraints: bool = False,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(allow_redundant_constraints, bool):
            raise TypeError("allow_redundant_constraints must be a bool.")
        expected = (
            ("fixed", fixed, FixedJointSetPlan),
            ("ball", ball, BallJointSetPlan),
            ("hinge", hinge, HingeJointSetPlan),
            ("prismatic", prismatic, PrismaticJointSetPlan),
            ("distance", distance, DistanceJointSetPlan),
            ("d6", d6, D6JointSetPlan),
        )
        for name, value, kind in expected:
            if value is not None and not isinstance(value, kind):
                raise TypeError(f"{name} must be a {kind.__name__} or None.")
        identifier_arrays = tuple(
            np.asarray(value.joint_ids) for _, value, _ in expected if value is not None
        )
        if identifier_arrays:
            identifiers = np.concatenate(identifier_arrays)
            if np.unique(identifiers).size != identifiers.size:
                raise ValueError("Joint IDs must be globally unique across joint kinds.")
        generated = canonical_fingerprint(
            {
                "kind": "rigid-joint-graph-plan",
                "plans": {
                    name: None if value is None else value.plan_id
                    for name, value, _ in expected
                },
                "allow_redundant_constraints": allow_redundant_constraints,
            }
        )
        self.fixed = fixed
        self.ball = ball
        self.hinge = hinge
        self.prismatic = prismatic
        self.distance = distance
        self.d6 = d6
        self.allow_redundant_constraints = allow_redundant_constraints
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    def constraint_count_for_dimension(self, dimension: int, /) -> int:
        if dimension not in (2, 3):
            raise ValueError("Rigid joint dimension must be two or three.")
        angular = 1 if dimension == 2 else 3
        return (
            (dimension + angular) * (0 if self.fixed is None else self.fixed.count)
            + dimension * (0 if self.ball is None else self.ball.count)
            + (0 if self.hinge is None else 5 * self.hinge.count)
            + (dimension - 1 + angular)
            * (0 if self.prismatic is None else self.prismatic.count)
            + (0 if self.distance is None else self.distance.count)
            + (0 if self.d6 is None else (6 - self.d6.velocity_width) * self.d6.count)
        )

    @property
    def constraint_count(self) -> int:
        return self.constraint_count_for_dimension(3)

    def prepare(
        self,
        bodies: PreparedRigidBodySet,
        reference: RigidBodyKinematics,
        /,
    ) -> PreparedRigidJointGraph:
        return PreparedRigidJointGraph(self, bodies, reference)


class RigidJointResiduals(StrictModule):
    fixed_translation: Array
    fixed_rotation: Array
    ball_anchor: Array
    hinge_anchor: Array
    hinge_axis: Array
    prismatic_translation: Array
    prismatic_rotation: Array
    distance: Array
    d6_translation: Array | None = None
    d6_rotation: Array | None = None


class RigidJointMultipliers(StrictModule):
    fixed_translation: Array
    fixed_rotation: Array
    ball_anchor: Array
    hinge_anchor: Array
    hinge_axis: Array
    prismatic_translation: Array
    prismatic_rotation: Array
    distance: Array
    d6_translation: Array | None = None
    d6_rotation: Array | None = None


class _RigidMobileIncrement(StrictModule):
    translation: Array
    rotation: Array


class RigidJointKind(IntEnum):
    FIXED = 1
    BALL = 2
    HINGE = 3
    PRISMATIC = 4
    DISTANCE = 5
    FREE = 6
    D6 = 7


class RigidJointRowLayout(StrictModule, NonTrainableState):
    joint_ids: Array
    joint_kinds: Array
    row_joint_slots: Array
    row_kinds: Array
    row_local_indices: Array
    layout_id: str = eqx.field(static=True)

    @property
    def joint_count(self) -> int:
        return self.joint_ids.shape[0]

    @property
    def row_count(self) -> int:
        return self.row_joint_slots.shape[0]

    def row_active(self, joint_active: Array, /) -> Array:
        if joint_active.shape != self.joint_ids.shape:
            raise ValueError("joint_active shape does not match joint row layout.")
        return joint_active[self.row_joint_slots]


class PreparedRigidJointGraph(StrictModule, NonTrainableState):
    plan: RigidJointGraphPlan
    bodies: PreparedRigidBodySet
    mobile_indices: Array
    row_layout: RigidJointRowLayout
    fixed_left: Array
    fixed_right: Array
    fixed_rest_offset: Array
    fixed_rest_orientation: Array
    ball_left: Array
    ball_right: Array
    ball_anchor_left: Array
    ball_anchor_right: Array
    ball_rest_orientation: Array
    hinge_left: Array
    hinge_right: Array
    hinge_anchor_left: Array
    hinge_anchor_right: Array
    hinge_axis_left: Array
    hinge_axis_right: Array
    hinge_transverse_left_1: Array
    hinge_transverse_left_2: Array
    hinge_transverse_right_1: Array
    hinge_transverse_right_2: Array
    prismatic_left: Array
    prismatic_right: Array
    prismatic_anchor_left: Array
    prismatic_anchor_right: Array
    prismatic_axis_left: Array
    prismatic_transverse_left: Array
    prismatic_rest_orientation: Array
    distance_left: Array
    distance_right: Array
    distance_anchor_left: Array
    distance_anchor_right: Array
    distance_rest_length: Array
    d6_left: Array
    d6_right: Array
    d6_anchor_left: Array
    d6_anchor_right: Array
    d6_frame_left: Array
    d6_frame_right: Array
    prepared_id: str = eqx.field(static=True)

    @staticmethod
    def _validate_reference(
        plan: RigidJointGraphPlan,
        bodies: PreparedRigidBodySet,
        reference: RigidBodyKinematics,
        /,
    ) -> tuple[int, int]:
        dimension = bodies.ambient_dimension
        angular_dimension = bodies.angular_dimension
        if dimension == 2 and plan.hinge is not None:
            raise ValueError("HingeJointSetPlan is three-dimensional only.")
        if dimension == 2 and plan.d6 is not None:
            raise ValueError("D6JointSetPlan is three-dimensional only.")
        expected_position = (bodies.capacity, dimension)
        if (
            reference.position.shape != expected_position
            or reference.velocity.shape != expected_position
            or reference.orientation.shape
            != (bodies.capacity, bodies.orientation_dimension)
            or reference.angular_velocity.shape != (bodies.capacity, angular_dimension)
        ):
            raise ValueError("Reference rigid-body kinematics have incompatible shapes.")
        if not bool(np.asarray(tree_allfinite(reference))):
            raise ValueError("Reference rigid-body kinematics must be finite.")
        if dimension == 3:
            orientation_norm = np.linalg.norm(np.asarray(reference.orientation), axis=-1)
            if not np.allclose(orientation_norm, 1.0, rtol=0.0, atol=1.0e-8):
                raise ValueError("Reference rigid-body orientations must have unit norm.")
        for joint_plan in (plan.ball, plan.prismatic, plan.distance):
            if joint_plan is None:
                continue
            vectors = (
                (joint_plan.reference_anchors,)
                if not isinstance(joint_plan, DistanceJointSetPlan)
                else (
                    joint_plan.reference_left_anchors,
                    joint_plan.reference_right_anchors,
                )
            )
            if any(value.shape[-1] != dimension for value in vectors):
                raise ValueError(
                    "Joint reference geometry dimension does not match bodies."
                )
        return dimension, angular_dimension

    @checked
    def __init__(
        self,
        plan: RigidJointGraphPlan,
        bodies: PreparedRigidBodySet,
        reference: RigidBodyKinematics,
        /,
    ) -> None:
        dimension, angular_dimension = self._validate_reference(plan, bodies, reference)

        active = np.asarray(bodies.particles.active_mask, dtype=np.bool_)
        fixed_mask = np.asarray(bodies.fixed_mask, dtype=np.bool_)
        mobile_mask = active & ~fixed_mask
        mobile_indices = np.flatnonzero(mobile_mask).astype(np.int32)

        fixed_left, fixed_right = self._endpoints(plan.fixed, bodies, active, fixed_mask)
        ball_left, ball_right = self._endpoints(plan.ball, bodies, active, fixed_mask)
        hinge_left, hinge_right = self._endpoints(plan.hinge, bodies, active, fixed_mask)
        prismatic_left, prismatic_right = self._endpoints(
            plan.prismatic, bodies, active, fixed_mask
        )
        distance_left, distance_right = self._endpoints(
            plan.distance, bodies, active, fixed_mask
        )
        d6_left, d6_right = self._endpoints(plan.d6, bodies, active, fixed_mask)
        if (
            not plan.allow_redundant_constraints
            and plan.constraint_count_for_dimension(dimension)
            > (dimension + angular_dimension) * mobile_indices.size
        ):
            raise ValueError("Joint rows exceed available mobile rigid-body coordinates.")
        row_layout = self._build_row_layout(plan, dimension, angular_dimension)

        position = np.asarray(reference.position)
        orientation = reference.orientation
        rotation = np.asarray(_rigid_body_rotation_matrix(bodies, orientation))

        if plan.fixed is None:
            fixed_rest_offset = np.empty((0, dimension), dtype=position.dtype)
            fixed_rest_orientation = jnp.empty(
                (0, bodies.orientation_dimension), dtype=orientation.dtype
            )
        else:
            relative = position[fixed_right] - position[fixed_left]
            fixed_rest_offset = contract("nji,nj->ni", rotation[fixed_left], relative)
            if dimension == 2:
                fixed_rest_orientation = _principal_angle(
                    orientation[fixed_right] - orientation[fixed_left]
                )
            else:
                fixed_rest_orientation = _quaternion_multiply(
                    _quaternion_conjugate(orientation[fixed_left]),
                    orientation[fixed_right],
                )

        ball_anchor_left, ball_anchor_right = self._local_anchors(
            None if plan.ball is None else np.asarray(plan.ball.reference_anchors),
            ball_left,
            ball_right,
            position,
            rotation,
        )
        if plan.ball is None:
            ball_rest_orientation = jnp.empty(
                (0, bodies.orientation_dimension), dtype=orientation.dtype
            )
        elif dimension == 2:
            ball_rest_orientation = _principal_angle(
                orientation[ball_right] - orientation[ball_left]
            )
        else:
            ball_rest_orientation = _quaternion_multiply(
                _quaternion_conjugate(orientation[ball_left]),
                orientation[ball_right],
            )
        hinge_anchor_left, hinge_anchor_right = self._local_anchors(
            None if plan.hinge is None else np.asarray(plan.hinge.reference_anchors),
            hinge_left,
            hinge_right,
            position,
            rotation,
        )

        if plan.hinge is None:
            hinge_axis_left = np.empty((0, 3), dtype=position.dtype)
            hinge_axis_right = np.empty((0, 3), dtype=position.dtype)
            left_transverse_1 = np.empty((0, 3), dtype=position.dtype)
            left_transverse_2 = np.empty((0, 3), dtype=position.dtype)
            transverse_1 = np.empty((0, 3), dtype=position.dtype)
            transverse_2 = np.empty((0, 3), dtype=position.dtype)
        else:
            axes = np.asarray(plan.hinge.reference_axes, dtype=position.dtype)
            hinge_axis_left = contract("nji,nj->ni", rotation[hinge_left], axes)
            hinge_axis_right = contract("nji,nj->ni", rotation[hinge_right], axes)
            seeds = np.eye(3, dtype=position.dtype)[np.argmin(np.abs(axes), axis=-1)]
            basis_1_world = np.cross(axes, seeds)
            basis_1_world /= np.linalg.norm(basis_1_world, axis=-1)[:, None]
            basis_2_world = np.cross(axes, basis_1_world)
            left_transverse_1 = contract(
                "nji,nj->ni", rotation[hinge_left], basis_1_world
            )
            left_transverse_2 = contract(
                "nji,nj->ni", rotation[hinge_left], basis_2_world
            )
            transverse_1 = contract("nji,nj->ni", rotation[hinge_right], basis_1_world)
            transverse_2 = contract("nji,nj->ni", rotation[hinge_right], basis_2_world)

        prismatic_anchor_left, prismatic_anchor_right = self._local_anchors(
            None
            if plan.prismatic is None
            else np.asarray(plan.prismatic.reference_anchors),
            prismatic_left,
            prismatic_right,
            position,
            rotation,
        )
        if plan.prismatic is None:
            prismatic_axis_left = np.empty((0, dimension), dtype=position.dtype)
            prismatic_transverse_left = np.empty(
                (0, dimension - 1, dimension), dtype=position.dtype
            )
            prismatic_rest_orientation = jnp.empty(
                (0, bodies.orientation_dimension), dtype=orientation.dtype
            )
        else:
            axes = np.asarray(plan.prismatic.reference_axes, dtype=position.dtype)
            prismatic_axis_left = contract("nji,nj->ni", rotation[prismatic_left], axes)
            if dimension == 2:
                normal_world = np.stack((-axes[:, 1], axes[:, 0]), axis=-1)
                transverse_world = normal_world[:, None, :]
                prismatic_rest_orientation = _principal_angle(
                    orientation[prismatic_right] - orientation[prismatic_left]
                )
            else:
                seeds = np.eye(3, dtype=position.dtype)[np.argmin(np.abs(axes), axis=-1)]
                first = np.cross(axes, seeds)
                first /= np.linalg.norm(first, axis=-1)[:, None]
                transverse_world = np.stack((first, np.cross(axes, first)), axis=1)
                prismatic_rest_orientation = _quaternion_multiply(
                    _quaternion_conjugate(orientation[prismatic_left]),
                    orientation[prismatic_right],
                )
            prismatic_transverse_left = contract(
                "nji,nkj->nki", rotation[prismatic_left], transverse_world
            )

        if plan.distance is None:
            distance_anchor_left = np.empty((0, dimension), dtype=position.dtype)
            distance_anchor_right = np.empty((0, dimension), dtype=position.dtype)
            distance_rest_length = np.empty((0,), dtype=position.dtype)
        else:
            distance_anchor_left = contract(
                "nji,nj->ni",
                rotation[distance_left],
                np.asarray(plan.distance.reference_left_anchors)
                - position[distance_left],
            )
            distance_anchor_right = contract(
                "nji,nj->ni",
                rotation[distance_right],
                np.asarray(plan.distance.reference_right_anchors)
                - position[distance_right],
            )
            distance_rest_length = np.linalg.norm(
                np.asarray(plan.distance.reference_right_anchors)
                - np.asarray(plan.distance.reference_left_anchors),
                axis=-1,
            )

        d6_anchor_left, d6_anchor_right, d6_frame_left, d6_frame_right = (
            self._prepare_d6_geometry(plan.d6, d6_left, d6_right, position, rotation)
        )

        self.plan = plan
        self.bodies = bodies
        self.mobile_indices = jnp.asarray(mobile_indices)
        self.row_layout = row_layout
        self.fixed_left = jnp.asarray(fixed_left)
        self.fixed_right = jnp.asarray(fixed_right)
        self.fixed_rest_offset = jnp.asarray(fixed_rest_offset, dtype=position.dtype)
        self.fixed_rest_orientation = fixed_rest_orientation
        self.ball_left = jnp.asarray(ball_left)
        self.ball_right = jnp.asarray(ball_right)
        self.ball_anchor_left = jnp.asarray(ball_anchor_left, dtype=position.dtype)
        self.ball_anchor_right = jnp.asarray(ball_anchor_right, dtype=position.dtype)
        self.ball_rest_orientation = ball_rest_orientation
        self.hinge_left = jnp.asarray(hinge_left)
        self.hinge_right = jnp.asarray(hinge_right)
        self.hinge_anchor_left = jnp.asarray(hinge_anchor_left, dtype=position.dtype)
        self.hinge_anchor_right = jnp.asarray(hinge_anchor_right, dtype=position.dtype)
        self.hinge_axis_left = jnp.asarray(hinge_axis_left, dtype=position.dtype)
        self.hinge_axis_right = jnp.asarray(hinge_axis_right, dtype=position.dtype)
        self.hinge_transverse_left_1 = jnp.asarray(
            left_transverse_1, dtype=position.dtype
        )
        self.hinge_transverse_left_2 = jnp.asarray(
            left_transverse_2, dtype=position.dtype
        )
        self.hinge_transverse_right_1 = jnp.asarray(transverse_1, dtype=position.dtype)
        self.hinge_transverse_right_2 = jnp.asarray(transverse_2, dtype=position.dtype)
        self.prismatic_left = jnp.asarray(prismatic_left)
        self.prismatic_right = jnp.asarray(prismatic_right)
        self.prismatic_anchor_left = jnp.asarray(
            prismatic_anchor_left, dtype=position.dtype
        )
        self.prismatic_anchor_right = jnp.asarray(
            prismatic_anchor_right, dtype=position.dtype
        )
        self.prismatic_axis_left = jnp.asarray(prismatic_axis_left, dtype=position.dtype)
        self.prismatic_transverse_left = jnp.asarray(
            prismatic_transverse_left, dtype=position.dtype
        )
        self.prismatic_rest_orientation = prismatic_rest_orientation
        self.distance_left = jnp.asarray(distance_left)
        self.distance_right = jnp.asarray(distance_right)
        self.distance_anchor_left = jnp.asarray(
            distance_anchor_left, dtype=position.dtype
        )
        self.distance_anchor_right = jnp.asarray(
            distance_anchor_right, dtype=position.dtype
        )
        self.distance_rest_length = jnp.asarray(
            distance_rest_length, dtype=position.dtype
        )
        self.d6_left = jnp.asarray(d6_left)
        self.d6_right = jnp.asarray(d6_right)
        self.d6_anchor_left = jnp.asarray(d6_anchor_left, dtype=position.dtype)
        self.d6_anchor_right = jnp.asarray(d6_anchor_right, dtype=position.dtype)
        self.d6_frame_left = jnp.asarray(d6_frame_left, dtype=position.dtype)
        self.d6_frame_right = jnp.asarray(d6_frame_right, dtype=position.dtype)
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-rigid-joint-graph",
                "plan": plan.plan_id,
                "bodies": bodies.prepared_id,
                "reference": array_tree_fingerprint(
                    {
                        "position": position,
                        "orientation": np.asarray(reference.orientation),
                    }
                ),
            }
        )

    @staticmethod
    def _build_row_layout(
        plan: RigidJointGraphPlan,
        dimension: int,
        angular_dimension: int,
        /,
    ) -> RigidJointRowLayout:
        d6_rows = 0 if plan.d6 is None else 6 - plan.d6.velocity_width
        layout_parts = (
            (
                plan.fixed,
                RigidJointKind.FIXED,
                dimension + angular_dimension,
            ),
            (plan.ball, RigidJointKind.BALL, dimension),
            (plan.hinge, RigidJointKind.HINGE, 5),
            (
                plan.prismatic,
                RigidJointKind.PRISMATIC,
                dimension - 1 + angular_dimension,
            ),
            (plan.distance, RigidJointKind.DISTANCE, 1),
            (plan.d6, RigidJointKind.D6, d6_rows),
        )
        joint_ids_parts: list[np.ndarray] = []
        joint_kind_parts: list[np.ndarray] = []
        row_slot_parts: list[np.ndarray] = []
        row_kind_parts: list[np.ndarray] = []
        row_local_parts: list[np.ndarray] = []
        joint_offset = 0
        for joint_plan, kind, rows_per_joint in layout_parts:
            if joint_plan is None:
                continue
            count = joint_plan.count
            joint_ids_parts.append(np.asarray(joint_plan.joint_ids, dtype=np.int64))
            joint_kind_parts.append(np.full((count,), int(kind), dtype=np.int32))
            row_slot_parts.append(
                np.repeat(
                    np.arange(joint_offset, joint_offset + count, dtype=np.int32),
                    rows_per_joint,
                )
            )
            row_kind_parts.append(
                np.full((count * rows_per_joint,), int(kind), dtype=np.int32)
            )
            row_local_parts.append(
                np.tile(np.arange(rows_per_joint, dtype=np.int32), count)
            )
            joint_offset += count
        joint_ids_layout = (
            np.concatenate(joint_ids_parts)
            if joint_ids_parts
            else np.empty((0,), dtype=np.int64)
        )
        joint_kinds_layout = (
            np.concatenate(joint_kind_parts)
            if joint_kind_parts
            else np.empty((0,), dtype=np.int32)
        )
        row_slots_layout = (
            np.concatenate(row_slot_parts)
            if row_slot_parts
            else np.empty((0,), dtype=np.int32)
        )
        row_kinds_layout = (
            np.concatenate(row_kind_parts)
            if row_kind_parts
            else np.empty((0,), dtype=np.int32)
        )
        row_local_layout = (
            np.concatenate(row_local_parts)
            if row_local_parts
            else np.empty((0,), dtype=np.int32)
        )
        return RigidJointRowLayout(
            jnp.asarray(joint_ids_layout),
            jnp.asarray(joint_kinds_layout),
            jnp.asarray(row_slots_layout),
            jnp.asarray(row_kinds_layout),
            jnp.asarray(row_local_layout),
            canonical_fingerprint(
                {
                    "kind": "rigid-joint-row-layout",
                    "dimension": dimension,
                    "values": array_tree_fingerprint(
                        {
                            "joint_ids": joint_ids_layout,
                            "joint_kinds": joint_kinds_layout,
                            "row_slots": row_slots_layout,
                            "row_kinds": row_kinds_layout,
                            "row_local": row_local_layout,
                        }
                    ),
                }
            ),
        )

    @classmethod
    def _prepare_d6_geometry(
        cls,
        plan: D6JointSetPlan | None,
        left: np.ndarray,
        right: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
        /,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        anchor_left, anchor_right = cls._local_anchors(
            None
            if plan is None
            else np.asarray(plan.reference_anchors, dtype=position.dtype),
            left,
            right,
            position,
            rotation,
        )
        if plan is None:
            empty_frames = np.empty((0, 3, 3), dtype=position.dtype)
            return anchor_left, anchor_right, empty_frames, empty_frames
        frames = np.asarray(plan.reference_frames, dtype=position.dtype)
        frame_left = contract("nji,njk->nik", rotation[left], frames)
        frame_right = contract("nji,njk->nik", rotation[right], frames)
        return anchor_left, anchor_right, frame_left, frame_right

    @staticmethod
    def _endpoints(
        plan: FixedJointSetPlan
        | BallJointSetPlan
        | HingeJointSetPlan
        | PrismaticJointSetPlan
        | DistanceJointSetPlan
        | D6JointSetPlan
        | None,
        bodies: PreparedRigidBodySet,
        active: np.ndarray,
        fixed_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if plan is None:
            empty = np.empty((0,), dtype=np.int32)
            return empty, empty
        body_ids = np.asarray(bodies.particles.particle_ids)
        order = np.argsort(body_ids)
        sorted_ids = body_ids[order]
        left_rank = np.searchsorted(sorted_ids, np.asarray(plan.left_body_ids))
        right_rank = np.searchsorted(sorted_ids, np.asarray(plan.right_body_ids))
        left_valid = (left_rank < sorted_ids.size) & (
            sorted_ids[np.minimum(left_rank, max(sorted_ids.size - 1, 0))]
            == np.asarray(plan.left_body_ids)
        )
        right_valid = (right_rank < sorted_ids.size) & (
            sorted_ids[np.minimum(right_rank, max(sorted_ids.size - 1, 0))]
            == np.asarray(plan.right_body_ids)
        )
        if not np.all(left_valid & right_valid):
            raise ValueError("Joint endpoint ID is absent from rigid-body support.")
        left = order[left_rank].astype(np.int32)
        right = order[right_rank].astype(np.int32)
        if not np.all(active[left] & active[right]):
            raise ValueError("Joint endpoints must be active bodies.")
        if np.any(fixed_mask[left] & fixed_mask[right]):
            raise ValueError("A joint must have at least one mobile endpoint.")
        return left, right

    @staticmethod
    def _local_anchors(
        anchors: np.ndarray | None,
        left: np.ndarray,
        right: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if anchors is None:
            empty = np.empty((0, position.shape[-1]), dtype=position.dtype)
            return empty, empty
        left_offset = anchors - position[left]
        right_offset = anchors - position[right]
        return (
            contract("nji,nj->ni", rotation[left], left_offset),
            contract("nji,nj->ni", rotation[right], right_offset),
        )

    @property
    def mobile_count(self) -> int:
        return self.mobile_indices.shape[0]

    @property
    def constraint_count(self) -> int:
        return self.plan.constraint_count_for_dimension(self.bodies.ambient_dimension)

    def pack_residuals(self, value: RigidJointResiduals, /) -> Array:
        parts = [
            jnp.concatenate(
                (value.fixed_translation, value.fixed_rotation), axis=-1
            ).reshape(-1),
            value.ball_anchor.reshape(-1),
            jnp.concatenate((value.hinge_anchor, value.hinge_axis), axis=-1).reshape(-1),
            jnp.concatenate(
                (
                    value.prismatic_translation,
                    value.prismatic_rotation,
                ),
                axis=-1,
            ).reshape(-1),
            value.distance.reshape(-1),
        ]
        if value.d6_translation is not None or value.d6_rotation is not None:
            if value.d6_translation is None or value.d6_rotation is None:
                raise ValueError(
                    "D6 translation and rotation residuals must be provided together."
                )
            parts.append(
                jnp.concatenate(
                    (value.d6_translation, value.d6_rotation), axis=-1
                ).reshape(-1)
            )
        return jnp.concatenate(tuple(parts), axis=0)

    def pack_multipliers(self, value: RigidJointMultipliers, /) -> Array:
        return self.pack_residuals(
            RigidJointResiduals(
                value.fixed_translation,
                value.fixed_rotation,
                value.ball_anchor,
                value.hinge_anchor,
                value.hinge_axis,
                value.prismatic_translation,
                value.prismatic_rotation,
                value.distance,
                value.d6_translation,
                value.d6_rotation,
            )
        )

    def empty_multipliers(
        self, dtype: DTypeLike | None = None, /
    ) -> RigidJointMultipliers:
        dtype_ = self.bodies.particles.safe_masses.dtype if dtype is None else dtype
        dimension = self.bodies.ambient_dimension
        angular = self.bodies.angular_dimension
        d6_translation: Array | None = None
        d6_rotation: Array | None = None
        if self.plan.d6 is not None:
            locked_t = 3 - sum(self.plan.d6.translation_mask)
            locked_r = 3 - _d6_rotation_widths(self.plan.d6.rotation_mode)[1]
            d6_translation = jnp.zeros((self.d6_left.shape[0], locked_t), dtype=dtype_)
            d6_rotation = jnp.zeros((self.d6_left.shape[0], locked_r), dtype=dtype_)
        return RigidJointMultipliers(
            jnp.zeros((self.fixed_left.shape[0], dimension), dtype=dtype_),
            jnp.zeros((self.fixed_left.shape[0], angular), dtype=dtype_),
            jnp.zeros((self.ball_left.shape[0], dimension), dtype=dtype_),
            jnp.zeros((self.hinge_left.shape[0], 3), dtype=dtype_),
            jnp.zeros((self.hinge_left.shape[0], 2), dtype=dtype_),
            jnp.zeros((self.prismatic_left.shape[0], dimension - 1), dtype=dtype_),
            jnp.zeros((self.prismatic_left.shape[0], angular), dtype=dtype_),
            jnp.zeros((self.distance_left.shape[0],), dtype=dtype_),
            d6_translation,
            d6_rotation,
        )

    def empty_increment(self, dtype: DTypeLike | None = None, /) -> _RigidMobileIncrement:
        dtype_ = self.bodies.particles.safe_masses.dtype if dtype is None else dtype
        return _RigidMobileIncrement(
            jnp.zeros((self.mobile_count, self.bodies.ambient_dimension), dtype=dtype_),
            jnp.zeros((self.mobile_count, self.bodies.angular_dimension), dtype=dtype_),
        )

    def retract(
        self,
        base: RigidBodyKinematics,
        increment: _RigidMobileIncrement,
        /,
    ) -> RigidBodyKinematics:
        translation = (
            jnp.zeros_like(base.position)
            .at[self.mobile_indices]
            .set(increment.translation)
        )
        rotation = (
            jnp.zeros_like(base.angular_velocity)
            .at[self.mobile_indices]
            .set(increment.rotation)
        )
        return _rigid_body_retract_pose(self.bodies, base, translation, rotation)

    def _d6_residuals(
        self,
        kinematics: RigidBodyKinematics,
        rotation: Array,
        /,
    ) -> tuple[Array | None, Array | None]:
        d6_plan = self.plan.d6
        if d6_plan is None:
            return None, None
        dtype = kinematics.position.dtype
        count = self.d6_left.shape[0]
        frame_left_world = contract(
            "...ij,...jk->...ik", rotation[self.d6_left], self.d6_frame_left
        )
        frame_right_world = contract(
            "...ij,...jk->...ik", rotation[self.d6_right], self.d6_frame_right
        )
        locked_axes = tuple(
            axis for axis, free in enumerate(d6_plan.translation_mask) if not free
        )
        if locked_axes:
            d6_left_offset = contract(
                "...ij,...j->...i", rotation[self.d6_left], self.d6_anchor_left
            )
            d6_right_offset = contract(
                "...ij,...j->...i", rotation[self.d6_right], self.d6_anchor_right
            )
            separation = (
                kinematics.position[self.d6_right]
                + d6_right_offset
                - kinematics.position[self.d6_left]
                - d6_left_offset
            )
            d6_translation = jnp.stack(
                tuple(
                    jnp.sum(frame_left_world[..., :, axis] * separation, axis=-1)
                    for axis in locked_axes
                ),
                axis=-1,
            )
        else:
            d6_translation = jnp.zeros((count, 0), dtype=dtype)

        r_rel = contract("...ji,...jk->...ik", frame_left_world, frame_right_world)
        match d6_plan.rotation_mode:
            case "none":
                half = jnp.asarray(0.5, dtype=dtype)
                one = jnp.asarray(1.0, dtype=dtype)
                zero = jnp.asarray(0.0, dtype=dtype)
                six = jnp.asarray(6.0, dtype=dtype)
                tol = jnp.asarray(1.0e-12, dtype=dtype)
                skew_vec = half * jnp.stack(
                    (
                        r_rel[..., 2, 1] - r_rel[..., 1, 2],
                        r_rel[..., 0, 2] - r_rel[..., 2, 0],
                        r_rel[..., 1, 0] - r_rel[..., 0, 1],
                    ),
                    axis=-1,
                )
                cosine = half * (
                    r_rel[..., 0, 0] + r_rel[..., 1, 1] + r_rel[..., 2, 2] - one
                )
                sq = jnp.sum(skew_vec * skew_vec, axis=-1)
                small = (sq < tol) & (cosine > zero)
                safe_sq = jnp.where(small, one, sq)
                sine = jnp.sqrt(safe_sq)
                scale = jnp.where(small, one + sq / six, jnp.arctan2(sine, cosine) / sine)
                d6_rotation = scale[..., None] * skew_vec
            case "axial-1":
                d6_rotation = jnp.stack((r_rel[..., 2, 0], r_rel[..., 2, 1]), axis=-1)
            case "euler-2":
                d6_rotation = r_rel[..., 0, 1][..., None]
            case "spherical":
                d6_rotation = jnp.zeros((count, 0), dtype=dtype)
            case unknown:
                assert_never(unknown)
        return d6_translation, d6_rotation

    def residuals(self, kinematics: RigidBodyKinematics, /) -> RigidJointResiduals:
        rotation = _rigid_body_rotation_matrix(self.bodies, kinematics.orientation)
        dimension = self.bodies.ambient_dimension

        fixed_relative = (
            kinematics.position[self.fixed_right] - kinematics.position[self.fixed_left]
        )
        fixed_translation = (
            contract("...ji,...j->...i", rotation[self.fixed_left], fixed_relative)
            - self.fixed_rest_offset
        )
        if dimension == 2:
            fixed_current_orientation = _principal_angle(
                kinematics.orientation[self.fixed_right]
                - kinematics.orientation[self.fixed_left]
            )
        else:
            fixed_current_orientation = _quaternion_multiply(
                _quaternion_conjugate(kinematics.orientation[self.fixed_left]),
                kinematics.orientation[self.fixed_right],
            )
        fixed_rotation = _rigid_body_relative_rotation(
            self.bodies,
            self.fixed_rest_orientation,
            fixed_current_orientation,
        )

        ball_left_offset = contract(
            "...ij,...j->...i", rotation[self.ball_left], self.ball_anchor_left
        )
        ball_right_offset = contract(
            "...ij,...j->...i", rotation[self.ball_right], self.ball_anchor_right
        )
        ball_anchor = (
            kinematics.position[self.ball_left]
            + ball_left_offset
            - kinematics.position[self.ball_right]
            - ball_right_offset
        )

        if dimension == 3:
            hinge_left_offset = contract(
                "...ij,...j->...i", rotation[self.hinge_left], self.hinge_anchor_left
            )
            hinge_right_offset = contract(
                "...ij,...j->...i",
                rotation[self.hinge_right],
                self.hinge_anchor_right,
            )
            hinge_anchor = (
                kinematics.position[self.hinge_left]
                + hinge_left_offset
                - kinematics.position[self.hinge_right]
                - hinge_right_offset
            )
            left_axis = contract(
                "...ij,...j->...i", rotation[self.hinge_left], self.hinge_axis_left
            )
            transverse_1 = contract(
                "...ij,...j->...i",
                rotation[self.hinge_right],
                self.hinge_transverse_right_1,
            )
            transverse_2 = contract(
                "...ij,...j->...i",
                rotation[self.hinge_right],
                self.hinge_transverse_right_2,
            )
            hinge_axis = jnp.stack(
                (
                    jnp.sum(left_axis * transverse_1, axis=-1),
                    jnp.sum(left_axis * transverse_2, axis=-1),
                ),
                axis=-1,
            )
        else:
            dtype = kinematics.position.dtype
            hinge_anchor = jnp.zeros((0, 3), dtype=dtype)
            hinge_axis = jnp.zeros((0, 2), dtype=dtype)

        prismatic_left_offset = contract(
            "...ij,...j->...i",
            rotation[self.prismatic_left],
            self.prismatic_anchor_left,
        )
        prismatic_right_offset = contract(
            "...ij,...j->...i",
            rotation[self.prismatic_right],
            self.prismatic_anchor_right,
        )
        prismatic_separation = (
            kinematics.position[self.prismatic_right]
            + prismatic_right_offset
            - kinematics.position[self.prismatic_left]
            - prismatic_left_offset
        )
        prismatic_transverse_world = contract(
            "...ij,...kj->...ki",
            rotation[self.prismatic_left],
            self.prismatic_transverse_left,
        )
        prismatic_translation = jnp.sum(
            prismatic_transverse_world * prismatic_separation[:, None, :],
            axis=-1,
        )
        if dimension == 2:
            prismatic_current_orientation = _principal_angle(
                kinematics.orientation[self.prismatic_right]
                - kinematics.orientation[self.prismatic_left]
            )
        else:
            prismatic_current_orientation = _quaternion_multiply(
                _quaternion_conjugate(kinematics.orientation[self.prismatic_left]),
                kinematics.orientation[self.prismatic_right],
            )
        prismatic_rotation = _rigid_body_relative_rotation(
            self.bodies,
            self.prismatic_rest_orientation,
            prismatic_current_orientation,
        )

        distance_left_offset = contract(
            "...ij,...j->...i",
            rotation[self.distance_left],
            self.distance_anchor_left,
        )
        distance_right_offset = contract(
            "...ij,...j->...i",
            rotation[self.distance_right],
            self.distance_anchor_right,
        )
        distance_vector = (
            kinematics.position[self.distance_right]
            + distance_right_offset
            - kinematics.position[self.distance_left]
            - distance_left_offset
        )
        distance = (
            jnp.sum(distance_vector * distance_vector, axis=-1)
            - self.distance_rest_length * self.distance_rest_length
        ) / (2.0 * self.distance_rest_length)
        d6_translation, d6_rotation = self._d6_residuals(kinematics, rotation)
        return RigidJointResiduals(
            fixed_translation,
            fixed_rotation,
            ball_anchor,
            hinge_anchor,
            hinge_axis,
            prismatic_translation,
            prismatic_rotation,
            distance,
            d6_translation,
            d6_rotation,
        )

    def hinge_alignment(self, kinematics: RigidBodyKinematics, /) -> Array:
        if self.bodies.ambient_dimension == 2:
            return jnp.ones((0,), dtype=kinematics.position.dtype)
        rotation = _rigid_body_rotation_matrix(self.bodies, kinematics.orientation)
        left_axis = contract(
            "...ij,...j->...i", rotation[self.hinge_left], self.hinge_axis_left
        )
        right_axis = contract(
            "...ij,...j->...i", rotation[self.hinge_right], self.hinge_axis_right
        )
        return jnp.sum(left_axis * right_axis, axis=-1)

    def velocity_residuals(
        self,
        kinematics: RigidBodyKinematics,
        linear_velocity: Array,
        angular_velocity: Array,
        /,
    ) -> RigidJointResiduals:
        zero = self.empty_increment(kinematics.position.dtype)
        tangent = _RigidMobileIncrement(linear_velocity, angular_velocity)
        function = lambda increment: self.residuals(self.retract(kinematics, increment))
        return jax.jvp(function, (zero,), (tangent,))[1]

    def current_velocity_residuals(
        self, kinematics: RigidBodyKinematics, /
    ) -> RigidJointResiduals:
        return self.velocity_residuals(
            kinematics,
            kinematics.velocity[self.mobile_indices],
            kinematics.angular_velocity[self.mobile_indices],
        )

    def layout_endpoints(self) -> tuple[Array, Array]:
        """Left and right body indices of every joint slot in `row_layout` order."""
        return (
            jnp.concatenate(
                (
                    self.fixed_left,
                    self.ball_left,
                    self.hinge_left,
                    self.prismatic_left,
                    self.distance_left,
                    self.d6_left,
                )
            ),
            jnp.concatenate(
                (
                    self.fixed_right,
                    self.ball_right,
                    self.hinge_right,
                    self.prismatic_right,
                    self.distance_right,
                    self.d6_right,
                )
            ),
        )

    def endpoint_jacobian_blocks(
        self,
        action: Callable[[_RigidMobileIncrement], RigidJointResiduals],
        body_colors: Array,
        dtype: DTypeLike,
        /,
    ) -> tuple[Array, Array]:
        """Exact endpoint blocks of a joint-local linear map of mobile increments.

        ``action`` must be linear and give the rows of each joint as a function of
        its two endpoint increments only, as every velocity residual of this graph
        does. ``body_colors`` assigns each mobile body color ``0`` or ``1`` (other
        bodies ``-1``) such that the two mobile endpoints of a joint differ. One
        action per color and coordinate then isolates every endpoint column:
        ``2 (dimension + angular)`` actions in total, independent of graph size.
        Tangents use ``dtype``, the increment dtype of ``action``.

        Returns ``(left, right)`` with shape ``(joints, dimension + angular,
        dimension + angular)``: joint slots and local rows follow `row_layout`
        (padded rows are zero), columns are the endpoint translation then
        rotation coordinates. Blocks of non-mobile endpoints are zero.
        """
        dimension = self.bodies.ambient_dimension
        width = dimension + self.bodies.angular_dimension
        mobile_colors = body_colors[self.mobile_indices]
        selected = (
            mobile_colors[None, :] == jnp.arange(2, dtype=body_colors.dtype)[:, None]
        )
        basis = jnp.eye(width, dtype=dtype)
        tangents = jnp.where(
            selected[:, None, :, None], basis[None, :, None, :], 0
        ).reshape(2 * width, self.mobile_count, width)

        def apply(tangent: Array) -> Array:
            increment = _RigidMobileIncrement(
                tangent[:, :dimension], tangent[:, dimension:]
            )
            return self.pack_residuals(action(increment))

        columns = jax.vmap(apply)(tangents).reshape(2, width, self.row_layout.row_count)
        slots = self.row_layout.row_joint_slots
        local = self.row_layout.row_local_indices
        rows = jnp.arange(self.row_layout.row_count)

        def endpoint(bodies: Array) -> Array:
            color = body_colors[bodies][slots]
            values = columns[jnp.clip(color, 0, 1), :, rows]
            values = jnp.where(color[:, None] >= 0, values, 0)
            blocks = jnp.zeros(
                (self.row_layout.joint_count, width, width), dtype=columns.dtype
            )
            return blocks.at[slots, local].set(values)

        left, right = self.layout_endpoints()
        return endpoint(left), endpoint(right)


def rigid_joint_pairing(
    multipliers: RigidJointMultipliers,
    residuals: RigidJointResiduals,
    /,
) -> Array:
    total = (
        jnp.vdot(multipliers.fixed_translation, residuals.fixed_translation)
        + jnp.vdot(multipliers.fixed_rotation, residuals.fixed_rotation)
        + jnp.vdot(multipliers.ball_anchor, residuals.ball_anchor)
        + jnp.vdot(multipliers.hinge_anchor, residuals.hinge_anchor)
        + jnp.vdot(multipliers.hinge_axis, residuals.hinge_axis)
        + jnp.vdot(multipliers.prismatic_translation, residuals.prismatic_translation)
        + jnp.vdot(multipliers.prismatic_rotation, residuals.prismatic_rotation)
        + jnp.vdot(multipliers.distance, residuals.distance)
    )
    if multipliers.d6_translation is not None and residuals.d6_translation is not None:
        total = total + jnp.vdot(multipliers.d6_translation, residuals.d6_translation)
    if multipliers.d6_rotation is not None and residuals.d6_rotation is not None:
        total = total + jnp.vdot(multipliers.d6_rotation, residuals.d6_rotation)
    return total.real


def rigid_joint_maximum_residual(residuals: RigidJointResiduals, /) -> Array:
    leaves = jax.tree.leaves(residuals)
    maxima = tuple(
        jnp.max(jnp.abs(value), initial=jnp.asarray(0.0, dtype=value.dtype))
        for value in leaves
    )
    return jnp.max(jnp.stack(maxima), initial=0.0)


__all__ = [
    "BallJointSetPlan",
    "D6JointSetPlan",
    "D6RotationMode",
    "DistanceJointSetPlan",
    "FixedJointSetPlan",
    "HingeJointSetPlan",
    "MimicJointCouplingPlan",
    "PreparedRigidJointGraph",
    "PrismaticJointSetPlan",
    "RigidJointGraphPlan",
    "RigidJointKind",
    "RigidJointMultipliers",
    "RigidJointResiduals",
    "RigidJointRowLayout",
    "rigid_joint_maximum_residual",
]
