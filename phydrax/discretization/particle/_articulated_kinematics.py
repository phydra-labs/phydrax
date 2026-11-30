#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Coarse fixed-base articulated kinematics with a native device-resident schedule.

Four primitives own the kinematic tree traversals of a reduced articulation:

* ``_poses_p`` — forward pose recursion from the reference pose and scalar
  joint coordinates;
* ``_velocity_p`` — ``K`` independent world twist columns ``J(q) u`` at given
  poses, linear in ``u``;
* ``_velocity_transpose_p`` — the linear transpose of ``_velocity_p``: ``K``
  independent body wrench columns pulled back to generalized loads;
* ``_motion_p`` — the shared poses with ``K`` independent twist columns
  ``J(q) u_k`` and directional-derivative columns, column ``k`` being one
  ``jax.jvp`` of ``q -> J(q) u_k`` along ``d_k``.

The tree is static: a :class:`KinematicTopology` of per-edge joint kinds,
configuration indices, parents and children in topological storage order.
Hinge and prismatic edges move with their configuration coordinate; every
other kind is a fixed edge that never reads it. Twists are world COM linear
then angular velocity.

``_*_world`` functions are the canonical JAX meanings: the original
per-edge recursion unrolled over the static edges, so every derivative of
every order — including JAX's structural (symbolic) zeros and therefore its
``0 * NaN`` behaviour — is the derivative of that recursion. Each carry keeps
its own dtype: steps compute in the promoted type and round into the carry.
Numerical operands carry a leading world axis ``W`` of extent ``W`` or one
(shared and read in place); ``jax.vmap`` folds mapped operands into the world
axis so batched worlds bind one operation.

On an admitted CUDA target (``backends._mosaic.lower_mosaic_or_reference``)
every primitive lowers to one Mosaic GPU kernel in which each thread owns one
complete sequential traversal — one world for poses and one
``(world, column)`` lane otherwise. Per-edge arithmetic is not a second
implementation: the reference step functions are traced to jaxprs and
scalarized into the kernel. Motion derivative columns follow the reference's
JVP activity exactly: before tracing, a static schedule replays JAX's
symbolic-zero propagation through the unrolled recursion (carry arrays become
active only once a ``q``-dependent value is stored in them), and every edge
runs a JVP program in which exactly the inactive step inputs are constants,
so the kernel omits precisely the terms JAX omits. Scratch carries are
private kernel outputs that are discarded. Admission is static and shared
with the sweeps: one float32/float64 dtype for every floating operand, at
least one world, body, edge and column, the sweep body/edge/column bounds and
signed 32-bit buffer extents; anything else lowers the reference.
Derivatives of every primitive differentiate the reference. The direct
transpose of the twist action binds the native pullback; the transpose of the
pullback is its reference's linear transpose, the linear part ``J u`` of the
twist action without its ``u``-independent constants.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import cache, lru_cache, partial
from typing import Any, assert_never, final, Literal, NamedTuple, Protocol, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax._src.core import ShapedArray
from jax.extend import core
from jax.interpreters import ad, batching
from jax.typing import ArrayLike, DTypeLike

from phydrax.ein import contract

from ..._strict import StrictModule
from ...typing import parse
from ._articulated_sweeps import (
    _admitted,
    _Emitter,
    _launch,
    _map_worlds,
    _primitive,
    _reference_jvp,
    _require,
    _require_placeholder,
    _require_real,
    _Role,
    _spans_worlds,
    _world_batch,
    _world_count,
    _world_reader,
)
from ._rigid_body import (
    _quaternion_increment,
    _quaternion_multiply,
    quaternion_rotation_matrix,
)
from ._rigid_joints import _d6_rotation_widths, D6RotationMode, RigidJointKind


if TYPE_CHECKING:
    from jax.extend.mlir import ir


type Tangent = Array | ad.Zero
type Primal = Array | ad.UndefinedPrimal
type ArticulationRootMotion = Literal["fixed", "free"]

_KIND_FIXED = int(RigidJointKind.FIXED)
_KIND_BALL = int(RigidJointKind.BALL)
_KIND_HINGE = int(RigidJointKind.HINGE)
_KIND_PRISMATIC = int(RigidJointKind.PRISMATIC)
_KIND_D6 = int(RigidJointKind.D6)
# Step branches; every kind other than hinge and prismatic is fixed.
_FIXED = 0
_HINGE = 1
_PRISMATIC = 2
# Per-body pose scratch of the motion kernel: position, orientation and
# their tangents.
_POSE_WIDTH = 14


def _branch(kind: int, /) -> int:
    if kind == _KIND_HINGE:
        return _HINGE
    if kind == _KIND_PRISMATIC:
        return _PRISMATIC
    return _FIXED


def _require_int_tuple(value: object, name: str, /) -> tuple[int, ...]:
    if not isinstance(value, tuple) or not all(type(item) is int for item in value):
        raise TypeError(f"{name} must be a tuple of Python ints.")
    return value


def _validate_d6_topology_metadata(
    edge_count: int,
    d6_translation_masks: tuple[tuple[bool, bool, bool], ...] | None,
    d6_rotation_modes: tuple[D6RotationMode, ...] | None,
    /,
) -> tuple[tuple[tuple[bool, bool, bool], ...], tuple[D6RotationMode, ...]]:
    if d6_translation_masks is None:
        masks: tuple[tuple[bool, bool, bool], ...] = ((False, False, False),) * edge_count
    else:
        if (
            not isinstance(d6_translation_masks, tuple)
            or len(d6_translation_masks) != edge_count
        ):
            raise ValueError(
                "d6_translation_masks must be a tuple with one 3-bool entry per edge."
            )
        checked_masks: list[tuple[bool, bool, bool]] = []
        for entry in d6_translation_masks:
            if (
                not isinstance(entry, tuple)
                or len(entry) != 3
                or not all(isinstance(flag, bool) for flag in entry)
            ):
                raise TypeError(
                    "Each d6_translation_masks entry must be a 3-tuple of bools."
                )
            checked_masks.append((entry[0], entry[1], entry[2]))
        masks = tuple(checked_masks)
    if d6_rotation_modes is None:
        modes: tuple[D6RotationMode, ...] = ("none",) * edge_count
    else:
        if (
            not isinstance(d6_rotation_modes, tuple)
            or len(d6_rotation_modes) != edge_count
        ):
            raise ValueError("d6_rotation_modes must have one entry per edge.")
        modes = tuple(
            parse(mode, D6RotationMode, "d6_rotation_modes") for mode in d6_rotation_modes
        )
    return masks, modes


def _validate_root_topology_metadata(
    root_indices: tuple[int, ...],
    root_motions: tuple[ArticulationRootMotion, ...],
    root_q_offsets: tuple[int, ...],
    root_v_offsets: tuple[int, ...],
    /,
) -> tuple[
    tuple[int, ...],
    tuple[ArticulationRootMotion, ...],
    tuple[int, ...],
    tuple[int, ...],
]:
    indices = _require_int_tuple(root_indices, "root_indices")
    count = len(indices)
    if not isinstance(root_motions, tuple):
        raise TypeError("root_motions must be a tuple of ArticulationRootMotion.")
    if count > 0 and len(root_motions) == 0:
        motions: tuple[ArticulationRootMotion, ...] = ("fixed",) * count
    elif len(root_motions) != count:
        raise ValueError("root_motions must match root_indices length.")
    else:
        motions = tuple(
            parse(motion, ArticulationRootMotion, "root_motions")
            for motion in root_motions
        )
    q_off = _require_int_tuple(root_q_offsets, "root_q_offsets")
    v_off = _require_int_tuple(root_v_offsets, "root_v_offsets")
    if count > 0 and len(q_off) == 0 and len(v_off) == 0:
        q_list: list[int] = []
        v_list: list[int] = []
        q_cursor = 0
        v_cursor = 0
        for motion in motions:
            q_list.append(q_cursor)
            v_list.append(v_cursor)
            match motion:
                case "fixed":
                    pass
                case "free":
                    q_cursor += 7
                    v_cursor += 6
                case unknown:
                    assert_never(unknown)
        q_off = tuple(q_list)
        v_off = tuple(v_list)
    elif len(q_off) != count or len(v_off) != count:
        raise ValueError(
            "root_q_offsets and root_v_offsets must match root_indices length."
        )
    return indices, motions, q_off, v_off


def _resolve_edge_dof_slices(
    kinds: tuple[int, ...],
    coordinates: tuple[int, ...],
    q_offsets: tuple[int, ...] | None,
    q_widths: tuple[int, ...] | None,
    v_offsets: tuple[int, ...] | None,
    v_widths: tuple[int, ...] | None,
    /,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    edge_count = len(kinds)
    if q_offsets is None and q_widths is None and v_offsets is None and v_widths is None:
        scalar_widths = tuple(
            1 if kind in (_KIND_HINGE, _KIND_PRISMATIC) else 0 for kind in kinds
        )
        scalar_offsets = tuple(
            coord if width == 1 else 0
            for coord, width in zip(coordinates, scalar_widths, strict=True)
        )
        return scalar_offsets, scalar_widths, scalar_offsets, scalar_widths
    if q_offsets is None or q_widths is None or v_offsets is None or v_widths is None:
        raise ValueError(
            "q_offsets, q_widths, v_offsets, and v_widths must be supplied together."
        )
    resolved = (
        _require_int_tuple(q_offsets, "q_offsets"),
        _require_int_tuple(q_widths, "q_widths"),
        _require_int_tuple(v_offsets, "v_offsets"),
        _require_int_tuple(v_widths, "v_widths"),
    )
    if any(len(group) != edge_count for group in resolved):
        raise ValueError("Edge offset and width tuples must have one entry per edge.")
    return resolved


def _validate_edge_widths(
    kinds: tuple[int, ...],
    q_widths: tuple[int, ...],
    v_widths: tuple[int, ...],
    masks: tuple[tuple[bool, bool, bool], ...],
    modes: tuple[D6RotationMode, ...],
    /,
) -> None:
    for kind, qw, vw, mask, mode in zip(
        kinds, q_widths, v_widths, masks, modes, strict=True
    ):
        if qw < 0 or vw < 0:
            raise ValueError("Kinematic topology edge widths must be non-negative.")
        if kind == _KIND_D6:
            q_rot, v_rot = _d6_rotation_widths(mode)
            n_t = sum(mask)
            if (qw, vw) != (n_t + q_rot, n_t + v_rot):
                raise ValueError(
                    f"D6 edge width ({qw}, {vw}) does not match mask {mask} and mode {mode!r}."
                )
        elif kind == _KIND_BALL and (qw, vw) not in ((0, 0), (4, 3)):
            raise ValueError(f"BALL edge width ({qw}, {vw}) must be (4, 3) or (0, 0).")
        elif kind in (_KIND_HINGE, _KIND_PRISMATIC) and (qw, vw) != (1, 1):
            raise ValueError(f"Scalar edge width ({qw}, {vw}) must be (1, 1).")


@final
class KinematicTopology(StrictModule):
    """Static tree or forest in topological edge storage order.

    ``kinds`` are rigid-joint kinds, ``coordinates`` the scalar configuration
    index of each hinge or prismatic edge — ignored on fixed edges — and
    ``parents``/``children`` body storage indices. Multi-DOF edges and
    floating/multi-root forests populate ``q_offsets``, ``q_widths``,
    ``v_offsets``, ``v_widths``, root tuples, and D6 metadata.
    """

    kinds: tuple[int, ...] = eqx.field(static=True)
    coordinates: tuple[int, ...] = eqx.field(static=True)
    parents: tuple[int, ...] = eqx.field(static=True)
    children: tuple[int, ...] = eqx.field(static=True)
    q_offsets: tuple[int, ...] = eqx.field(static=True)
    q_widths: tuple[int, ...] = eqx.field(static=True)
    v_offsets: tuple[int, ...] = eqx.field(static=True)
    v_widths: tuple[int, ...] = eqx.field(static=True)
    root_indices: tuple[int, ...] = eqx.field(static=True)
    root_motions: tuple[ArticulationRootMotion, ...] = eqx.field(static=True)
    root_q_offsets: tuple[int, ...] = eqx.field(static=True)
    root_v_offsets: tuple[int, ...] = eqx.field(static=True)
    d6_translation_masks: tuple[tuple[bool, bool, bool], ...] = eqx.field(static=True)
    d6_rotation_modes: tuple[D6RotationMode, ...] = eqx.field(static=True)

    def __init__(
        self,
        kinds: tuple[int, ...],
        coordinates: tuple[int, ...],
        parents: tuple[int, ...],
        children: tuple[int, ...],
        *,
        q_offsets: tuple[int, ...] | None = None,
        q_widths: tuple[int, ...] | None = None,
        v_offsets: tuple[int, ...] | None = None,
        v_widths: tuple[int, ...] | None = None,
        root_indices: tuple[int, ...] = (),
        root_motions: tuple[ArticulationRootMotion, ...] = (),
        root_q_offsets: tuple[int, ...] = (),
        root_v_offsets: tuple[int, ...] = (),
        d6_translation_masks: tuple[tuple[bool, bool, bool], ...] | None = None,
        d6_rotation_modes: tuple[D6RotationMode, ...] | None = None,
    ) -> None:
        values = (kinds, coordinates, parents, children)
        if not all(
            isinstance(group, tuple) and all(type(value) is int for value in group)
            for group in values
        ):
            raise TypeError("Kinematic topology entries must be tuples of Python ints.")
        if len({len(group) for group in values}) != 1:
            raise ValueError("Kinematic topology tuples must have one entry per edge.")
        edge_count = len(kinds)
        q_off, q_wid, v_off, v_wid = _resolve_edge_dof_slices(
            kinds, coordinates, q_offsets, q_widths, v_offsets, v_widths
        )
        r_idx, r_mot, r_q, r_v = _validate_root_topology_metadata(
            root_indices, root_motions, root_q_offsets, root_v_offsets
        )
        masks, modes = _validate_d6_topology_metadata(
            edge_count, d6_translation_masks, d6_rotation_modes
        )
        _validate_edge_widths(kinds, q_wid, v_wid, masks, modes)
        self.kinds = kinds
        self.coordinates = coordinates
        self.parents = parents
        self.children = children
        self.q_offsets = q_off
        self.q_widths = q_wid
        self.v_offsets = v_off
        self.v_widths = v_wid
        self.root_indices = r_idx
        self.root_motions = r_mot
        self.root_q_offsets = r_q
        self.root_v_offsets = r_v
        self.d6_translation_masks = masks
        self.d6_rotation_modes = modes

    @property
    def edge_count(self) -> int:
        return len(self.kinds)

    @property
    def branches(self) -> tuple[int, ...]:
        return tuple(_branch(kind) for kind in self.kinds)

    @property
    def is_scalar_fixed_tree(self) -> bool:
        return all(motion == "fixed" for motion in self.root_motions) and all(
            kind in (_KIND_FIXED, _KIND_HINGE, _KIND_PRISMATIC) for kind in self.kinds
        )

    @property
    def has_quaternions(self) -> bool:
        return any(motion == "free" for motion in self.root_motions) or any(
            qw == vw + 1 and qw >= 4
            for qw, vw in zip(self.q_widths, self.v_widths, strict=True)
        )

    def _require_bodies(self, bodies: int, edges: int, /) -> None:
        if self.edge_count != edges:
            raise ValueError(
                f"Kinematic topology has {self.edge_count} edges; operands have {edges}."
            )
        for parent, child in zip(self.parents, self.children, strict=True):
            if not (0 <= parent < bodies and 0 <= child < bodies):
                raise ValueError("Kinematic topology body indices must be in range.")
        for root in self.root_indices:
            if not (0 <= root < bodies):
                raise ValueError("Kinematic topology root indices must be in range.")

    def require_q(self, bodies: int, edges: int, q_size: int, /) -> None:
        """Refuse a topology whose configuration slices fall outside ``q_size``."""

        self._require_bodies(bodies, edges)
        for motion, rq in zip(self.root_motions, self.root_q_offsets, strict=True):
            if motion == "free" and not (0 <= rq and rq + 7 <= q_size):
                raise ValueError(
                    "Free root configuration slice must lie within configuration size."
                )
        for q0, qw in zip(self.q_offsets, self.q_widths, strict=True):
            if qw > 0 and not (0 <= q0 and q0 + qw <= q_size):
                raise ValueError(
                    "Moving kinematic edges must index existing configuration coordinates."
                )

    def require_v(self, bodies: int, edges: int, v_size: int, /) -> None:
        """Refuse a topology whose velocity slices fall outside ``v_size``."""

        self._require_bodies(bodies, edges)
        for motion, rv in zip(self.root_motions, self.root_v_offsets, strict=True):
            if motion == "free" and not (0 <= rv and rv + 6 <= v_size):
                raise ValueError(
                    "Free root velocity slice must lie within velocity size."
                )
        for v0, vw in zip(self.v_offsets, self.v_widths, strict=True):
            if vw > 0 and not (0 <= v0 and v0 + vw <= v_size):
                raise ValueError(
                    "Moving kinematic edges must index existing velocity coordinates."
                )

    def require(self, bodies: int, edges: int, *sizes: int) -> None:
        """Refuse a tree that does not index the given body and coordinate extents."""

        self._require_bodies(bodies, edges)
        if len(sizes) == 2:
            self.require_q(bodies, edges, sizes[0])
            self.require_v(bodies, edges, sizes[1])
            return
        for size in sizes:
            self.require_q(bodies, edges, size)
            self.require_v(bodies, edges, size)


# ---------------------------------------------------------------------------
# Canonical per-edge steps.
# ---------------------------------------------------------------------------


def _normalize_preserving_sign(value: Array, /) -> Array:
    norm = jnp.sqrt(jnp.sum(value * value, axis=-1, keepdims=True))
    return value / jnp.maximum(norm, jnp.finfo(value.dtype).tiny)


def _pose_step(
    branch: int,
    parent_position: Array,
    parent_orientation: Array,
    translation: Array,
    relative_orientation: Array,
    axis: Array,
    anchor: Array,
    coordinate: Array | None,
    /,
) -> tuple[Array, Array]:
    """Child pose from its parent pose and the edge's joint coordinate."""

    parent_rotation = quaternion_rotation_matrix(parent_orientation)
    if branch == _HINGE:
        if coordinate is None:
            raise RuntimeError("Hinge pose step requires a scalar coordinate.")
        joint_orientation = _quaternion_increment(axis * coordinate)
        joint_rotation = quaternion_rotation_matrix(joint_orientation)
        arm = translation - anchor
        translation = anchor + contract("ij,j->i", joint_rotation, arm)
        relative_orientation = _quaternion_multiply(
            joint_orientation, relative_orientation
        )
    elif branch == _PRISMATIC:
        if coordinate is None:
            raise RuntimeError("Prismatic pose step requires a scalar coordinate.")
        translation = translation + axis * coordinate
    child_position = parent_position + contract("ij,j->i", parent_rotation, translation)
    child_orientation = _normalize_preserving_sign(
        _quaternion_multiply(parent_orientation, relative_orientation)
    )
    return child_position, child_orientation


def _velocity_step(
    branch: int,
    rate: Array | None,
    parent_linear: Array,
    parent_angular: Array,
    parent_position: Array,
    child_position: Array,
    parent_orientation: Array,
    axis: Array,
    anchor: Array,
    /,
) -> tuple[Array, Array]:
    """Child world twist from its parent twist, the poses and the joint rate."""

    parent_rotation = quaternion_rotation_matrix(parent_orientation)
    if branch == _HINGE:
        if rate is None:
            raise RuntimeError("Hinge velocity step requires a scalar rate.")
        axis_world = contract("ij,j->i", parent_rotation, axis)
        anchor_world = parent_position + contract("ij,j->i", parent_rotation, anchor)
        child_angular = parent_angular + rate * axis_world
        anchor_velocity = parent_linear + jnp.cross(
            parent_angular, anchor_world - parent_position
        )
        child_linear = anchor_velocity + jnp.cross(
            child_angular, child_position - anchor_world
        )
    elif branch == _PRISMATIC:
        if rate is None:
            raise RuntimeError("Prismatic velocity step requires a scalar rate.")
        axis_world = contract("ij,j->i", parent_rotation, axis)
        child_angular = parent_angular
        child_linear = (
            parent_linear
            + jnp.cross(parent_angular, child_position - parent_position)
            + rate * axis_world
        )
    else:
        child_angular = parent_angular
        child_linear = parent_linear + jnp.cross(
            parent_angular, child_position - parent_position
        )
    return child_linear, child_angular


# ---------------------------------------------------------------------------
# Multi-DOF per-edge steps (BALL and D6) and tangent-to-configuration map.
# ---------------------------------------------------------------------------


def _d6_translation_shift(
    frame: Array, values: Array, mask: tuple[bool, bool, bool], /
) -> tuple[Array, int]:
    shift = jnp.zeros((3,), dtype=jnp.result_type(frame, values))
    cursor = 0
    for axis_idx, enabled in enumerate(mask):
        if enabled:
            shift = shift + frame[:, axis_idx] * values[cursor]
            cursor += 1
    return shift, cursor


def _d6_joint_orientation(frame: Array, q_rot: Array, mode: D6RotationMode, /) -> Array:
    match mode:
        case "none":
            return jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=frame.dtype)
        case "axial-1":
            return _quaternion_increment(frame[:, 2] * q_rot[0])
        case "euler-2":
            q_x = _quaternion_increment(frame[:, 0] * q_rot[0])
            q_y = _quaternion_increment(frame[:, 1] * q_rot[1])
            return _quaternion_multiply(q_x, q_y)
        case "spherical":
            q_rel = _normalize_preserving_sign(q_rot)
            rotated_vec = contract("ij,j->i", frame, q_rel[1:])
            return jnp.concatenate((q_rel[:1], rotated_vec))
        case unknown:
            assert_never(unknown)


def _pose_step_ball(
    parent_position: Array,
    parent_orientation: Array,
    translation: Array,
    relative_orientation: Array,
    anchor: Array,
    q_edge: Array,
    /,
) -> tuple[Array, Array]:
    parent_rotation = quaternion_rotation_matrix(parent_orientation)
    joint_orientation = _normalize_preserving_sign(q_edge)
    joint_rotation = quaternion_rotation_matrix(joint_orientation)
    arm = translation - anchor
    shifted = anchor + contract("ij,j->i", joint_rotation, arm)
    rel_orient = _quaternion_multiply(joint_orientation, relative_orientation)
    child_position = parent_position + contract("ij,j->i", parent_rotation, shifted)
    child_orientation = _normalize_preserving_sign(
        _quaternion_multiply(parent_orientation, rel_orient)
    )
    return child_position, child_orientation


def _pose_step_d6(
    parent_position: Array,
    parent_orientation: Array,
    translation: Array,
    relative_orientation: Array,
    anchor: Array,
    frame: Array,
    q_edge: Array,
    mask: tuple[bool, bool, bool],
    mode: D6RotationMode,
    /,
) -> tuple[Array, Array]:
    parent_rotation = quaternion_rotation_matrix(parent_orientation)
    shift, n_t = _d6_translation_shift(frame, q_edge, mask)
    joint_orientation = _d6_joint_orientation(frame, q_edge[n_t:], mode)
    joint_rotation = quaternion_rotation_matrix(joint_orientation)
    arm = translation - anchor
    shifted = anchor + shift + contract("ij,j->i", joint_rotation, arm)
    rel_orient = _quaternion_multiply(joint_orientation, relative_orientation)
    child_position = parent_position + contract("ij,j->i", parent_rotation, shifted)
    child_orientation = _normalize_preserving_sign(
        _quaternion_multiply(parent_orientation, rel_orient)
    )
    return child_position, child_orientation


def _velocity_step_ball(
    rate_edge: Array,
    parent_linear: Array,
    parent_angular: Array,
    parent_position: Array,
    child_position: Array,
    parent_orientation: Array,
    anchor: Array,
    /,
) -> tuple[Array, Array]:
    parent_rotation = quaternion_rotation_matrix(parent_orientation)
    omega_joint_world = contract("ij,j->i", parent_rotation, rate_edge)
    anchor_world = parent_position + contract("ij,j->i", parent_rotation, anchor)
    child_angular = parent_angular + omega_joint_world
    anchor_velocity = parent_linear + jnp.cross(
        parent_angular, anchor_world - parent_position
    )
    child_linear = anchor_velocity + jnp.cross(
        child_angular, child_position - anchor_world
    )
    return child_linear, child_angular


def _d6_joint_omega_parent(
    frame: Array, v_rot: Array, q_rot: Array | None, mode: D6RotationMode, /
) -> Array:
    match mode:
        case "none":
            return jnp.zeros((3,), dtype=jnp.result_type(frame, v_rot))
        case "axial-1":
            return frame[:, 2] * v_rot[0]
        case "euler-2":
            if q_rot is None:
                raise ValueError(
                    "articulated_body_velocity requires configuration for D6 euler-2 edges."
                )
            q_x = _quaternion_increment(frame[:, 0] * q_rot[0])
            r_x = quaternion_rotation_matrix(q_x)
            axis_y = contract("ij,j->i", r_x, frame[:, 1])
            return frame[:, 0] * v_rot[0] + axis_y * v_rot[1]
        case "spherical":
            return contract("ij,j->i", frame, v_rot)
        case unknown:
            assert_never(unknown)


def _velocity_step_d6(
    rate_edge: Array,
    q_edge: Array | None,
    parent_linear: Array,
    parent_angular: Array,
    parent_position: Array,
    child_position: Array,
    parent_orientation: Array,
    anchor: Array,
    frame: Array,
    mask: tuple[bool, bool, bool],
    mode: D6RotationMode,
    /,
) -> tuple[Array, Array]:
    parent_rotation = quaternion_rotation_matrix(parent_orientation)
    v_shift_local, n_t = _d6_translation_shift(frame, rate_edge, mask)
    v_shift_world = contract("ij,j->i", parent_rotation, v_shift_local)
    q_rot = None if q_edge is None else q_edge[n_t:]
    omega_parent = _d6_joint_omega_parent(frame, rate_edge[n_t:], q_rot, mode)
    omega_joint_world = contract("ij,j->i", parent_rotation, omega_parent)
    if mode != "none":
        if n_t > 0:
            if q_edge is None:
                raise ValueError(
                    "articulated_body_velocity requires configuration for D6 edges "
                    "combining translation and rotation."
                )
            q_shift_local, _ = _d6_translation_shift(frame, q_edge, mask)
            moved_anchor_local = anchor + q_shift_local
        else:
            moved_anchor_local = anchor
        moved_anchor_world = parent_position + contract(
            "ij,j->i", parent_rotation, moved_anchor_local
        )
        rot_linear = jnp.cross(omega_joint_world, child_position - moved_anchor_world)
    else:
        rot_linear = jnp.zeros((3,), dtype=jnp.result_type(parent_linear, v_shift_world))
    child_angular = parent_angular + omega_joint_world
    child_linear = (
        parent_linear
        + jnp.cross(parent_angular, child_position - parent_position)
        + v_shift_world
        + rot_linear
    )
    return child_linear, child_angular


def _quaternion_time_derivative(quaternion: Array, angular_velocity: Array, /) -> Array:
    pure = jnp.concatenate(
        (jnp.zeros((1,), dtype=angular_velocity.dtype), angular_velocity)
    )
    return 0.5 * _quaternion_multiply(pure, quaternion)


def _configuration_velocity_map_topology(
    topology: KinematicTopology,
    configuration: Array,
    velocity: Array,
    /,
) -> Array:
    """Map generalized velocity ``v`` ``(nv,)`` to configuration derivative ``q_dot`` ``(nq,)``."""

    if not topology.has_quaternions:
        return velocity
    dtype = jnp.result_type(configuration, velocity)
    q_dot = jnp.zeros(configuration.shape, dtype=dtype)
    for motion, rq, rv in zip(
        topology.root_motions,
        topology.root_q_offsets,
        topology.root_v_offsets,
        strict=True,
    ):
        if motion == "free":
            q_dot = q_dot.at[rq : rq + 3].set(velocity[rv : rv + 3])
            quat_dot = _quaternion_time_derivative(
                configuration[rq + 3 : rq + 7], velocity[rv + 3 : rv + 6]
            )
            q_dot = q_dot.at[rq + 3 : rq + 7].set(quat_dot)
    for q0, qw, v0, vw in zip(
        topology.q_offsets,
        topology.q_widths,
        topology.v_offsets,
        topology.v_widths,
        strict=True,
    ):
        if qw == 0:
            continue
        if qw == vw:
            q_dot = q_dot.at[q0 : q0 + qw].set(velocity[v0 : v0 + vw])
        else:
            n_t = qw - 4
            if n_t > 0:
                q_dot = q_dot.at[q0 : q0 + n_t].set(velocity[v0 : v0 + n_t])
            quat_dot = _quaternion_time_derivative(
                configuration[q0 + n_t : q0 + qw], velocity[v0 + n_t : v0 + vw]
            )
            q_dot = q_dot.at[q0 + n_t : q0 + qw].set(quat_dot)
    return q_dot


def _edge_frame(frames: Array | None, edge: int, dtype: np.dtype, /) -> Array:
    if frames is None:
        return jnp.eye(3, dtype=dtype)
    return frames[edge]


# ---------------------------------------------------------------------------
# Canonical single-world references: the unrolled recursion.
# ---------------------------------------------------------------------------


def _apply_free_root_poses(
    position: Array,
    orientation: Array,
    configuration: Array,
    topology: KinematicTopology,
    /,
) -> tuple[Array, Array]:
    for root_idx, motion, rq in zip(
        topology.root_indices,
        topology.root_motions,
        topology.root_q_offsets,
        strict=True,
    ):
        match motion:
            case "fixed":
                pass
            case "free":
                root_pos = configuration[rq : rq + 3]
                root_quat = _normalize_preserving_sign(configuration[rq + 3 : rq + 7])
                position = position.at[root_idx].set(root_pos.astype(position.dtype))
                orientation = orientation.at[root_idx].set(
                    root_quat.astype(orientation.dtype)
                )
            case unknown:
                assert_never(unknown)
    return position, orientation


def _pose_edge_general(
    kind: int,
    qw: int,
    q0: int,
    parent_position: Array,
    parent_orientation: Array,
    translation: Array,
    relative_orientation: Array,
    axis: Array,
    anchor: Array,
    frame: Array,
    configuration: Array,
    mask: tuple[bool, bool, bool],
    mode: D6RotationMode,
    /,
) -> tuple[Array, Array]:
    if kind == _KIND_BALL and qw == 4:
        return _pose_step_ball(
            parent_position,
            parent_orientation,
            translation,
            relative_orientation,
            anchor,
            configuration[q0 : q0 + 4],
        )
    if kind == _KIND_D6:
        return _pose_step_d6(
            parent_position,
            parent_orientation,
            translation,
            relative_orientation,
            anchor,
            frame,
            configuration[q0 : q0 + qw],
            mask,
            mode,
        )
    branch = _branch(kind) if qw > 0 else _FIXED
    return _pose_step(
        branch,
        parent_position,
        parent_orientation,
        translation,
        relative_orientation,
        axis,
        anchor,
        None if branch == _FIXED else configuration[q0],
    )


def _poses_world(
    reference_position: Array,
    reference_orientation: Array,
    translation: Array,
    relative_orientation: Array,
    axes: Array,
    anchors: Array,
    configuration: Array,
    /,
    *,
    topology: KinematicTopology,
    frames: Array | None = None,
) -> tuple[Array, Array]:
    """Forward pose recursion; bodies that are never a child keep their pose."""

    position = reference_position
    orientation = reference_orientation
    if topology.is_scalar_fixed_tree and frames is None:
        for edge, (branch, coordinate, parent, child) in enumerate(
            zip(
                topology.branches,
                topology.coordinates,
                topology.parents,
                topology.children,
                strict=True,
            )
        ):
            child_position, child_orientation = _pose_step(
                branch,
                position[parent],
                orientation[parent],
                translation[edge],
                relative_orientation[edge],
                axes[edge],
                anchors[edge],
                None if branch == _FIXED else configuration[coordinate],
            )
            position = position.at[child].set(child_position.astype(position.dtype))
            orientation = orientation.at[child].set(
                child_orientation.astype(orientation.dtype)
            )
        return position, orientation

    position, orientation = _apply_free_root_poses(
        position, orientation, configuration, topology
    )
    frame_dtype = np.dtype(position.dtype)
    for edge in range(topology.edge_count):
        parent = topology.parents[edge]
        child = topology.children[edge]
        child_position, child_orientation = _pose_edge_general(
            topology.kinds[edge],
            topology.q_widths[edge],
            topology.q_offsets[edge],
            position[parent],
            orientation[parent],
            translation[edge],
            relative_orientation[edge],
            axes[edge],
            anchors[edge],
            _edge_frame(frames, edge, frame_dtype),
            configuration,
            topology.d6_translation_masks[edge],
            topology.d6_rotation_modes[edge],
        )
        position = position.at[child].set(child_position.astype(position.dtype))
        orientation = orientation.at[child].set(
            child_orientation.astype(orientation.dtype)
        )
    return position, orientation


def _apply_free_root_velocities(
    linear: Array,
    angular: Array,
    velocity: Array,
    topology: KinematicTopology,
    /,
) -> tuple[Array, Array]:
    for root_idx, motion, rv in zip(
        topology.root_indices,
        topology.root_motions,
        topology.root_v_offsets,
        strict=True,
    ):
        match motion:
            case "fixed":
                pass
            case "free":
                linear = linear.at[root_idx].set(
                    velocity[rv : rv + 3].astype(linear.dtype)
                )
                angular = angular.at[root_idx].set(
                    velocity[rv + 3 : rv + 6].astype(angular.dtype)
                )
            case unknown:
                assert_never(unknown)
    return linear, angular


def _velocity_edge_general(
    kind: int,
    qw: int,
    q0: int,
    vw: int,
    v0: int,
    parent_linear: Array,
    parent_angular: Array,
    parent_position: Array,
    child_position: Array,
    parent_orientation: Array,
    axis: Array,
    anchor: Array,
    frame: Array,
    velocity: Array,
    configuration: Array | None,
    mask: tuple[bool, bool, bool],
    mode: D6RotationMode,
    /,
) -> tuple[Array, Array]:
    if kind == _KIND_BALL and vw == 3:
        return _velocity_step_ball(
            velocity[v0 : v0 + 3],
            parent_linear,
            parent_angular,
            parent_position,
            child_position,
            parent_orientation,
            anchor,
        )
    if kind == _KIND_D6:
        q_edge = None if configuration is None else configuration[q0 : q0 + qw]
        return _velocity_step_d6(
            velocity[v0 : v0 + vw],
            q_edge,
            parent_linear,
            parent_angular,
            parent_position,
            child_position,
            parent_orientation,
            anchor,
            frame,
            mask,
            mode,
        )
    branch = _branch(kind) if vw > 0 else _FIXED
    return _velocity_step(
        branch,
        None if branch == _FIXED else velocity[v0],
        parent_linear,
        parent_angular,
        parent_position,
        child_position,
        parent_orientation,
        axis,
        anchor,
    )


def _velocity_column(
    axes: Array,
    anchors: Array,
    position: Array,
    orientation: Array,
    velocity: Array,
    /,
    *,
    topology: KinematicTopology,
    frames: Array | None = None,
    configuration: Array | None = None,
) -> Array:
    """``(C, 6)`` world twists of one generalized-velocity column."""

    linear = jnp.zeros_like(position)
    angular = jnp.zeros_like(position)
    if topology.is_scalar_fixed_tree and frames is None and configuration is None:
        for edge, (branch, coordinate, parent, child) in enumerate(
            zip(
                topology.branches,
                topology.coordinates,
                topology.parents,
                topology.children,
                strict=True,
            )
        ):
            child_linear, child_angular = _velocity_step(
                branch,
                None if branch == _FIXED else velocity[coordinate],
                linear[parent],
                angular[parent],
                position[parent],
                position[child],
                orientation[parent],
                axes[edge],
                anchors[edge],
            )
            linear = linear.at[child].set(child_linear.astype(linear.dtype))
            angular = angular.at[child].set(child_angular.astype(angular.dtype))
        return jnp.concatenate((linear, angular), axis=-1)

    linear, angular = _apply_free_root_velocities(linear, angular, velocity, topology)
    frame_dtype = np.dtype(position.dtype)
    for edge in range(topology.edge_count):
        parent = topology.parents[edge]
        child = topology.children[edge]
        child_linear, child_angular = _velocity_edge_general(
            topology.kinds[edge],
            topology.q_widths[edge],
            topology.q_offsets[edge],
            topology.v_widths[edge],
            topology.v_offsets[edge],
            linear[parent],
            angular[parent],
            position[parent],
            position[child],
            orientation[parent],
            axes[edge],
            anchors[edge],
            _edge_frame(frames, edge, frame_dtype),
            velocity,
            configuration,
            topology.d6_translation_masks[edge],
            topology.d6_rotation_modes[edge],
        )
        linear = linear.at[child].set(child_linear.astype(linear.dtype))
        angular = angular.at[child].set(child_angular.astype(angular.dtype))
    return jnp.concatenate((linear, angular), axis=-1)


def _velocity_world(
    axes: Array,
    anchors: Array,
    position: Array,
    orientation: Array,
    velocity: Array,
    /,
    *,
    topology: KinematicTopology,
    frames: Array | None = None,
    configuration: Array | None = None,
) -> tuple[Array]:
    """``(K, C, 6)`` twists of ``(K, V)`` independent velocity columns."""

    if velocity.shape[0] == 0:
        return (jnp.zeros((0, position.shape[0], 6), dtype=position.dtype),)
    column = partial(
        _velocity_column,
        axes,
        anchors,
        position,
        orientation,
        topology=topology,
        frames=frames,
        configuration=configuration,
    )
    return (jax.vmap(column)(velocity),)


def _velocity_transpose_world(
    axes: Array,
    anchors: Array,
    position: Array,
    orientation: Array,
    cotangent: Array,
    /,
    *,
    topology: KinematicTopology,
    velocity_size: int,
    velocity_dtype: np.dtype,
    frames: Array | None = None,
    configuration: Array | None = None,
) -> tuple[Array]:
    """Linear transpose of ``_velocity_world`` in its velocity columns."""

    template = jax.ShapeDtypeStruct((cotangent.shape[0], velocity_size), velocity_dtype)

    def action(velocity: Array) -> Array:
        return _velocity_world(
            axes,
            anchors,
            position,
            orientation,
            velocity,
            topology=topology,
            frames=frames,
            configuration=configuration,
        )[0]

    (result,) = jax.linear_transpose(action, template)(cotangent)
    return (result,)


def _motion_world(
    reference_position: Array,
    reference_orientation: Array,
    translation: Array,
    relative_orientation: Array,
    axes: Array,
    anchors: Array,
    configuration: Array,
    rates: Array,
    directions: Array,
    /,
    *,
    topology: KinematicTopology,
    frames: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Shared poses, twist columns ``J(q) u_k`` and their directional derivatives.

    Column ``k`` is one ``jax.jvp`` of ``q -> J(q) rates[k]`` (pose recursion
    followed by the twist recursion) along ``directions[k]`` (mapped via the
    configuration velocity map when ``topology`` has quaternion slices).
    """

    geometry = (
        reference_position,
        reference_orientation,
        translation,
        relative_orientation,
        axes,
        anchors,
    )
    position, orientation = _poses_world(
        *geometry, configuration, topology=topology, frames=frames
    )
    if rates.shape[0] == 0:
        empty = jnp.zeros((0, position.shape[0], 6), dtype=position.dtype)
        return position, orientation, empty, empty

    pass_config = not topology.is_scalar_fixed_tree

    def column(rate: Array, direction: Array) -> tuple[Array, Array]:
        direction_q = _configuration_velocity_map_topology(
            topology, configuration, direction
        )

        def action(point: Array) -> Array:
            position_, orientation_ = _poses_world(
                *geometry, point, topology=topology, frames=frames
            )
            return _velocity_column(
                axes,
                anchors,
                position_,
                orientation_,
                rate,
                topology=topology,
                frames=frames,
                configuration=point if pass_config else None,
            )

        return jax.jvp(action, (configuration,), (direction_q,))

    twists, derivatives = jax.vmap(column)(rates, directions)
    return position, orientation, twists, derivatives


# ---------------------------------------------------------------------------
# World-axis references bound by the primitives.
# ---------------------------------------------------------------------------


def _pose_roles(*, has_frames: bool = False) -> tuple[_Role, ...]:
    return (_Role.WORLD,) * 7 + (_Role.WORLD if has_frames else _Role.PLACEHOLDER,)


def _velocity_roles(
    *, has_frames: bool = False, has_configuration: bool = False
) -> tuple[_Role, ...]:
    return (_Role.WORLD,) * 5 + (
        _Role.WORLD if has_frames else _Role.PLACEHOLDER,
        _Role.WORLD if has_configuration else _Role.PLACEHOLDER,
    )


def _motion_roles(*, has_frames: bool = False) -> tuple[_Role, ...]:
    return (_Role.WORLD,) * 9 + (_Role.WORLD if has_frames else _Role.PLACEHOLDER,)


_POSE_ROLES = (_Role.WORLD,) * 7
_VELOCITY_ROLES = (_Role.WORLD,) * 5
_MOTION_ROLES = (_Role.WORLD,) * 9
# Position of the operand in which the velocity primitives are linear.
_LINEAR = 4


def _poses_world_bound(
    reference_position: Array,
    reference_orientation: Array,
    translation: Array,
    relative_orientation: Array,
    axes: Array,
    anchors: Array,
    configuration: Array,
    frames: Array,
    /,
    *,
    topology: KinematicTopology,
    has_frames: bool,
) -> tuple[Array, Array]:
    return _poses_world(
        reference_position,
        reference_orientation,
        translation,
        relative_orientation,
        axes,
        anchors,
        configuration,
        topology=topology,
        frames=frames if has_frames else None,
    )


def _velocity_world_bound(
    axes: Array,
    anchors: Array,
    position: Array,
    orientation: Array,
    velocity: Array,
    frames: Array,
    configuration: Array,
    /,
    *,
    topology: KinematicTopology,
    has_frames: bool,
    has_configuration: bool,
) -> tuple[Array]:
    return _velocity_world(
        axes,
        anchors,
        position,
        orientation,
        velocity,
        topology=topology,
        frames=frames if has_frames else None,
        configuration=configuration if has_configuration else None,
    )


def _velocity_transpose_world_bound(
    axes: Array,
    anchors: Array,
    position: Array,
    orientation: Array,
    cotangent: Array,
    frames: Array,
    configuration: Array,
    /,
    *,
    topology: KinematicTopology,
    velocity_size: int,
    velocity_dtype: np.dtype,
    has_frames: bool,
    has_configuration: bool,
) -> tuple[Array]:
    return _velocity_transpose_world(
        axes,
        anchors,
        position,
        orientation,
        cotangent,
        topology=topology,
        velocity_size=velocity_size,
        velocity_dtype=velocity_dtype,
        frames=frames if has_frames else None,
        configuration=configuration if has_configuration else None,
    )


def _motion_world_bound(
    reference_position: Array,
    reference_orientation: Array,
    translation: Array,
    relative_orientation: Array,
    axes: Array,
    anchors: Array,
    configuration: Array,
    rates: Array,
    directions: Array,
    frames: Array,
    /,
    *,
    topology: KinematicTopology,
    has_frames: bool,
) -> tuple[Array, Array, Array, Array]:
    return _motion_world(
        reference_position,
        reference_orientation,
        translation,
        relative_orientation,
        axes,
        anchors,
        configuration,
        rates,
        directions,
        topology=topology,
        frames=frames if has_frames else None,
    )


def _poses_reference(
    *operands: Array, topology: KinematicTopology, has_frames: bool = False
) -> tuple[Array, ...]:
    return _map_worlds(
        partial(_poses_world_bound, topology=topology, has_frames=has_frames),
        _pose_roles(has_frames=has_frames),
        operands,
    )


def _velocity_reference(
    *operands: Array,
    topology: KinematicTopology,
    has_frames: bool = False,
    has_configuration: bool = False,
) -> tuple[Array, ...]:
    return _map_worlds(
        partial(
            _velocity_world_bound,
            topology=topology,
            has_frames=has_frames,
            has_configuration=has_configuration,
        ),
        _velocity_roles(has_frames=has_frames, has_configuration=has_configuration),
        operands,
    )


def _velocity_transpose_reference(
    *operands: Array,
    topology: KinematicTopology,
    velocity_size: int,
    velocity_dtype: np.dtype,
    has_frames: bool = False,
    has_configuration: bool = False,
) -> tuple[Array, ...]:
    return _map_worlds(
        partial(
            _velocity_transpose_world_bound,
            topology=topology,
            velocity_size=velocity_size,
            velocity_dtype=velocity_dtype,
            has_frames=has_frames,
            has_configuration=has_configuration,
        ),
        _velocity_roles(has_frames=has_frames, has_configuration=has_configuration),
        operands,
    )


def _motion_reference(
    *operands: Array, topology: KinematicTopology, has_frames: bool = False
) -> tuple[Array, ...]:
    return _map_worlds(
        partial(_motion_world_bound, topology=topology, has_frames=has_frames),
        _motion_roles(has_frames=has_frames),
        operands,
    )


# ---------------------------------------------------------------------------
# Abstract evaluation.
# ---------------------------------------------------------------------------


def _result_avals(
    reference: Callable[..., tuple[Array, ...]],
    operands: Sequence[ShapedArray],
    /,
    **params: object,
) -> tuple[ShapedArray, ...]:
    """Result types are those of the canonical reference, including promotion."""

    specs = tuple(
        jax.ShapeDtypeStruct(value.shape, value.dtype, weak_type=value.weak_type)
        for value in operands
    )
    result = jax.eval_shape(partial(reference, **params), *specs)
    return tuple(
        ShapedArray(value.shape, value.dtype, weak_type=value.weak_type)
        for value in result
    )


def _require_rank(value: ShapedArray, rank: int, name: str, /) -> None:
    _require_real(value, name)
    if value.ndim != rank:
        raise ValueError(f"Articulated kinematic {name} must have rank {rank}.")


def _require_topology(topology: object, /) -> KinematicTopology:
    if not isinstance(topology, KinematicTopology):
        raise TypeError("Articulated kinematics require a KinematicTopology.")
    return topology


def _require_tree(operands: Sequence[ShapedArray], worlds: int, /) -> tuple[int, int]:
    """Validate the reference pose and edge geometry; return body and edge counts."""

    (
        reference_position,
        reference_orientation,
        translation,
        relative_orientation,
        axes,
        anchors,
    ) = operands[:6]
    _require_rank(reference_position, 3, "reference position")
    _require_rank(translation, 3, "edge translation")
    bodies = reference_position.shape[1]
    edges = translation.shape[1]
    _require(reference_position, worlds, (bodies, 3), "reference position")
    _require(reference_orientation, worlds, (bodies, 4), "reference orientation")
    _require(translation, worlds, (edges, 3), "edge translation")
    _require(relative_orientation, worlds, (edges, 4), "edge orientation")
    _require(axes, worlds, (edges, 3), "joint axes")
    _require(anchors, worlds, (edges, 3), "joint anchors")
    return bodies, edges


def _require_poses(operands: Sequence[ShapedArray], worlds: int, /) -> tuple[int, int]:
    axes, anchors, position, orientation = operands[:4]
    _require_rank(axes, 3, "joint axes")
    _require_rank(position, 3, "position")
    bodies = position.shape[1]
    edges = axes.shape[1]
    _require(axes, worlds, (edges, 3), "joint axes")
    _require(anchors, worlds, (edges, 3), "joint anchors")
    _require(position, worlds, (bodies, 3), "position")
    _require(orientation, worlds, (bodies, 4), "orientation")
    return bodies, edges


def _require_optional_frames(
    frames: ShapedArray, worlds: int, edges: int, has_frames: bool, /
) -> None:
    if has_frames:
        _require(frames, worlds, (edges, 3, 3), "joint frames")
    else:
        _require_placeholder(frames, "joint frames")


def _poses_abstract(
    *operands: ShapedArray, topology: KinematicTopology, has_frames: bool = False
) -> tuple[ShapedArray, ...]:
    topology = _require_topology(topology)
    configuration, frames = operands[6], operands[7]
    _require_rank(configuration, 2, "configuration")
    worlds = _world_count(
        [value.shape for value in operands], _pose_roles(has_frames=has_frames)
    )
    bodies, edges = _require_tree(operands, worlds)
    _require(configuration, worlds, configuration.shape[1:], "configuration")
    _require_optional_frames(frames, worlds, edges, has_frames)
    topology.require_q(bodies, edges, configuration.shape[1])
    return _result_avals(
        _poses_reference, operands, topology=topology, has_frames=has_frames
    )


def _velocity_abstract(
    *operands: ShapedArray,
    topology: KinematicTopology,
    has_frames: bool = False,
    has_configuration: bool = False,
) -> tuple[ShapedArray, ...]:
    topology = _require_topology(topology)
    velocity, frames, configuration = operands[_LINEAR], operands[5], operands[6]
    _require_rank(velocity, 3, "generalized velocity")
    worlds = _world_count(
        [value.shape for value in operands],
        _velocity_roles(has_frames=has_frames, has_configuration=has_configuration),
    )
    bodies, edges = _require_poses(operands, worlds)
    _require(velocity, worlds, velocity.shape[1:], "generalized velocity")
    _require_optional_frames(frames, worlds, edges, has_frames)
    if has_configuration:
        _require_rank(configuration, 2, "configuration")
        _require(configuration, worlds, configuration.shape[1:], "configuration")
        topology.require_q(bodies, edges, configuration.shape[1])
    else:
        _require_placeholder(configuration, "configuration")
    topology.require_v(bodies, edges, velocity.shape[2])
    return _result_avals(
        _velocity_reference,
        operands,
        topology=topology,
        has_frames=has_frames,
        has_configuration=has_configuration,
    )


def _velocity_transpose_abstract(
    *operands: ShapedArray,
    topology: KinematicTopology,
    velocity_size: int,
    velocity_dtype: np.dtype,
    has_frames: bool = False,
    has_configuration: bool = False,
) -> tuple[ShapedArray, ...]:
    topology = _require_topology(topology)
    cotangent, frames, configuration = operands[_LINEAR], operands[5], operands[6]
    _require_rank(cotangent, 4, "body cotangent")
    if type(velocity_size) is not int or velocity_size < 0:
        raise ValueError("Articulated velocity size must be a non-negative integer.")
    if not jnp.issubdtype(velocity_dtype, jnp.floating):
        raise TypeError("Articulated velocity dtype must be real floating.")
    worlds = _world_count(
        [value.shape for value in operands],
        _velocity_roles(has_frames=has_frames, has_configuration=has_configuration),
    )
    bodies, edges = _require_poses(operands, worlds)
    _require(cotangent, worlds, (cotangent.shape[1], bodies, 6), "body cotangent")
    if cotangent.dtype != operands[2].dtype:
        raise TypeError("Articulated body cotangents must have the position dtype.")
    _require_optional_frames(frames, worlds, edges, has_frames)
    if has_configuration:
        _require_rank(configuration, 2, "configuration")
        _require(configuration, worlds, configuration.shape[1:], "configuration")
        topology.require_q(bodies, edges, configuration.shape[1])
    else:
        _require_placeholder(configuration, "configuration")
    topology.require_v(bodies, edges, velocity_size)
    return _result_avals(
        _velocity_transpose_reference,
        operands,
        topology=topology,
        velocity_size=velocity_size,
        velocity_dtype=velocity_dtype,
        has_frames=has_frames,
        has_configuration=has_configuration,
    )


def _motion_abstract(
    *operands: ShapedArray, topology: KinematicTopology, has_frames: bool = False
) -> tuple[ShapedArray, ...]:
    topology = _require_topology(topology)
    configuration, rates, directions, frames = operands[6:]
    _require_rank(configuration, 2, "configuration")
    _require_rank(rates, 3, "rates")
    _require_rank(directions, 3, "directions")
    worlds = _world_count(
        [value.shape for value in operands], _motion_roles(has_frames=has_frames)
    )
    bodies, edges = _require_tree(operands, worlds)
    coordinates = configuration.shape[1]
    columns = rates.shape[1]
    velocity_width = rates.shape[2]
    direction_width = velocity_width if topology.has_quaternions else coordinates
    _require(configuration, worlds, (coordinates,), "configuration")
    _require(rates, worlds, (columns, velocity_width), "rates")
    _require(directions, worlds, (columns, direction_width), "directions")
    _require_optional_frames(frames, worlds, edges, has_frames)
    if directions.dtype != configuration.dtype:
        raise TypeError(
            "Articulated motion directions must have the configuration dtype."
        )
    topology.require_q(bodies, edges, coordinates)
    topology.require_v(bodies, edges, velocity_width)
    return _result_avals(
        _motion_reference, operands, topology=topology, has_frames=has_frames
    )


# ---------------------------------------------------------------------------
# Step programs and their JVP activity.
# ---------------------------------------------------------------------------

_POSE_SHAPES: tuple[tuple[int, ...], ...] = ((3,), (4,), (3,), (4,), (3,), (3,), ())
_VELOCITY_SHAPES: tuple[tuple[int, ...], ...] = (
    (),
    (3,),
    (3,),
    (3,),
    (3,),
    (4,),
    (3,),
    (3,),
)
_STEPS: dict[
    str, tuple[Callable[..., tuple[Array, Array]], tuple[tuple[int, ...], ...]]
] = {
    "pose": (_pose_step, _POSE_SHAPES),
    "velocity": (_velocity_step, _VELOCITY_SHAPES),
}
_CALLS = frozenset(("jit", "pjit", "closed_call", "core_call"))


def _call_jaxpr(eqn: core.JaxprEqn, /) -> core.ClosedJaxpr | None:
    if eqn.primitive.name not in _CALLS:
        return None
    closed = eqn.params.get("jaxpr", eqn.params.get("call_jaxpr"))
    if not isinstance(closed, core.ClosedJaxpr):
        closed = core.ClosedJaxpr(closed, ())
    return closed


def _activity(jaxpr: core.Jaxpr, active: Sequence[bool], /) -> tuple[bool, ...]:
    """Which outputs carry a structurally nonzero JVP tangent.

    Replays JAX's symbolic-zero propagation: a floating result is active when
    one of its operands is; calls propagate per output through their bodies.
    """

    marked = {
        variable for variable, flag in zip(jaxpr.invars, active, strict=True) if flag
    }

    def is_active(atom: object) -> bool:
        return isinstance(atom, core.Var) and atom in marked

    for eqn in jaxpr.eqns:
        flags = [is_active(atom) for atom in eqn.invars]
        if not any(flags):
            continue
        inner = _call_jaxpr(eqn)
        outputs = (
            _activity(inner.jaxpr, flags)
            if inner is not None
            else (True,) * len(eqn.outvars)
        )
        for variable, flag in zip(eqn.outvars, outputs, strict=True):
            if flag and jnp.issubdtype(_shaped(variable).dtype, jnp.inexact):
                marked.add(variable)
    return tuple(is_active(atom) for atom in jaxpr.outvars)


def _specs(
    shapes: Sequence[tuple[int, ...]], dtype: np.dtype, /
) -> tuple[jax.ShapeDtypeStruct, ...]:
    return tuple(jax.ShapeDtypeStruct(shape, dtype) for shape in shapes)


@cache
def _primal_program(name: str, branch: int, dtype: np.dtype, /) -> core.ClosedJaxpr:
    """The step itself; inputs and outputs in step order."""
    step, shapes = _STEPS[name]
    return jax.make_jaxpr(partial(step, branch))(*_specs(shapes, dtype))


class _Derivative(NamedTuple):
    """A step JVP with exactly the active inputs differentiated.

    ``closed`` takes every step input followed by the tangents of the active
    inputs and returns the step outputs followed by output tangents (when any
    input is active). ``outputs`` marks the structurally nonzero tangents.
    """

    closed: core.ClosedJaxpr
    inputs: tuple[bool, ...]
    outputs: tuple[bool, ...]


@cache
def _derivative(
    name: str, branch: int, active: tuple[bool, ...], dtype: np.dtype, /
) -> _Derivative:
    step, shapes = _STEPS[name]
    specs = _specs(shapes, dtype)
    primal = _primal_program(name, branch, dtype)
    outputs = _activity(primal.jaxpr, active)
    positions = tuple(position for position, flag in enumerate(active) if flag)
    if not positions:
        return _Derivative(primal, active, outputs)

    def run(*values: Array) -> object:
        primals = values[: len(specs)]
        tangents = values[len(specs) :]

        # Inactive inputs are closed-over constants: JAX keeps their tangents
        # symbolic and omits every term they would multiply.
        def differentiated(*inputs: Array) -> tuple[Array, Array]:
            arguments = list(primals)
            for position, value in zip(positions, inputs, strict=True):
                arguments[position] = value
            return step(branch, *arguments)

        return jax.jvp(
            differentiated, tuple(primals[position] for position in positions), tangents
        )

    closed = jax.make_jaxpr(run)(*specs, *(specs[position] for position in positions))
    return _Derivative(closed, active, outputs)


@cache
def _transpose_program(branch: int, dtype: np.dtype, /) -> core.ClosedJaxpr:
    """Linear transpose of the twist step in (rate, parent linear, parent angular)."""

    scalar, vector = jax.ShapeDtypeStruct((), dtype), jax.ShapeDtypeStruct((3,), dtype)
    quaternion = jax.ShapeDtypeStruct((4,), dtype)

    def run(*values: Array) -> object:
        parent_position, child_position, parent_orientation, axis, anchor = values[:5]
        return jax.linear_transpose(
            lambda rate, linear, angular: _velocity_step(
                branch,
                rate,
                linear,
                angular,
                parent_position,
                child_position,
                parent_orientation,
                axis,
                anchor,
            ),
            scalar,
            vector,
            vector,
        )(values[5:])

    return jax.make_jaxpr(run)(vector, vector, quaternion, vector, vector, vector, vector)


class _Stage(NamedTuple):
    """Per-edge program codes of one traversal and each program's carry activity."""

    programs: tuple[_Derivative, ...]
    carries: tuple[tuple[bool, bool], ...]
    branches: tuple[int, ...]
    codes: tuple[int, ...]


@lru_cache(maxsize=64)
def _motion_schedule(
    topology: KinematicTopology, dtype: np.dtype, /
) -> tuple[_Stage, _Stage]:
    """Replay the reference JVP's activity through the unrolled recursion.

    Every carried array of the reference starts as a ``q``-independent
    constant and becomes active once an active value is stored in it; its
    gathered entries are then active (numerically zero where untouched).
    """

    def stage(
        name: str,
        inputs: Callable[[int, bool, bool], tuple[bool, ...]],
    ) -> tuple[_Stage, tuple[bool, bool]]:
        keys: dict[tuple[int, bool, bool], int] = {}
        programs: list[_Derivative] = []
        carries: list[tuple[bool, bool]] = []
        branches: list[int] = []
        codes: list[int] = []
        first = second = False
        for branch in topology.branches:
            key = (branch, first, second)
            if key not in keys:
                keys[key] = len(programs)
                programs.append(
                    _derivative(name, branch, inputs(branch, first, second), dtype)
                )
                carries.append((first, second))
                branches.append(branch)
            code = keys[key]
            codes.append(code)
            outputs = programs[code].outputs
            first = first or outputs[0]
            second = second or outputs[1]
        return (
            _Stage(tuple(programs), tuple(carries), tuple(branches), tuple(codes)),
            (first, second),
        )

    poses, (position, orientation) = stage(
        "pose",
        lambda branch, position_, orientation_: (
            position_,
            orientation_,
            False,
            False,
            False,
            False,
            branch != _FIXED,
        ),
    )
    twists, _ = stage(
        "velocity",
        lambda branch, linear, angular: (
            False,
            linear,
            angular,
            position,
            position,
            orientation,
            False,
            False,
        ),
    )
    return poses, twists


# ---------------------------------------------------------------------------
# Scalarization of step programs.
# ---------------------------------------------------------------------------

_SCALAR_DTYPES = (np.dtype(np.bool_), np.dtype(np.float32), np.dtype(np.float64))


class _Scalars(Protocol):
    """Scalar operations of one backend over values of the jaxpr's own dtypes."""

    def literal(self, value: bool | float, dtype: np.dtype, /) -> Any: ...

    def unary(self, name: str, value: Any, /) -> Any: ...

    def binary(self, name: str, left: Any, right: Any, /) -> Any: ...

    def compare(self, name: str, left: Any, right: Any, /) -> Any: ...

    def select(self, predicate: Any, on_false: Any, on_true: Any, /) -> Any: ...

    def convert(self, value: Any, source: np.dtype, target: np.dtype, /) -> Any: ...


class _MosaicScalars:
    """Scalar operations emitted as MLIR ``arith``/``math`` in one kernel lane."""

    def __init__(self) -> None:
        from jax.experimental.mosaic import gpu as mgpu
        from jax.extend.mlir import ir
        from jax.extend.mlir.dialects import arith, math as mlir_math

        self._mgpu = mgpu
        self._arith = arith
        self._math = mlir_math
        self._types = {
            np.dtype(np.bool_): ir.IntegerType.get_signless(1),
            np.dtype(np.float32): ir.F32Type.get(),
            np.dtype(np.float64): ir.F64Type.get(),
        }

    def literal(self, value: bool | float, dtype: np.dtype, /) -> ir.Value:
        if dtype == np.dtype(np.bool_):
            return self._mgpu.c(int(bool(value)), self._types[dtype])
        return self._mgpu.c(float(value), self._types[dtype])

    def unary(self, name: str, value: ir.Value, /) -> ir.Value:
        operation = {
            "neg": self._arith.negf,
            "sqrt": self._math.sqrt,
            "sin": self._math.sin,
            "cos": self._math.cos,
        }[name]
        return operation(value)

    def binary(self, name: str, left: ir.Value, right: ir.Value, /) -> ir.Value:
        operation = {
            "add": self._arith.addf,
            "sub": self._arith.subf,
            "mul": self._arith.mulf,
            "div": self._arith.divf,
            # NaN-propagating, as XLA maximum and minimum.
            "max": self._arith.maximumf,
            "min": self._arith.minimumf,
        }[name]
        return operation(left, right)

    def compare(self, name: str, left: ir.Value, right: ir.Value, /) -> ir.Value:
        predicate = self._arith.CmpFPredicate
        ordered = {
            "eq": predicate.OEQ,
            "ne": predicate.UNE,
            "lt": predicate.OLT,
            "le": predicate.OLE,
            "gt": predicate.OGT,
            "ge": predicate.OGE,
        }[name]
        return self._arith.cmpf(ordered, left, right)

    def select(
        self, predicate: ir.Value, on_false: ir.Value, on_true: ir.Value, /
    ) -> ir.Value:
        return self._arith.select(predicate, on_true, on_false)

    def convert(self, value: ir.Value, source: np.dtype, target: np.dtype, /) -> ir.Value:
        result = self._types[target]
        if source == np.dtype(np.bool_):
            return self._arith.uitofp(result, value)
        if source.itemsize < target.itemsize:
            return self._arith.extf(result, value)
        return self._arith.truncf(result, value)


type _Values = np.ndarray

_UNARY = frozenset(("neg", "sqrt", "sin", "cos"))
_BINARY = {"add": "add", "add_any": "add", "sub": "sub", "mul": "mul", "div": "div"}
_BINARY |= {"max": "max", "min": "min"}
_COMPARE = frozenset(("eq", "ne", "lt", "le", "gt", "ge"))


def _object_array(shape: tuple[int, ...], /) -> np.ndarray:
    return np.empty(shape, dtype=object)


def _shaped(atom: core.Var | core.Literal, /) -> ShapedArray:
    """The array type of one jaxpr atom; step programs hold arrays only."""

    aval = atom.aval
    if not isinstance(aval, ShapedArray):
        raise NotImplementedError(
            "Articulated kinematic kernels scalarize only array values."
        )
    return aval


def _scalar_dtype(atom: core.Var | core.Literal, /) -> np.dtype:
    resolved = np.dtype(_shaped(atom).dtype)
    if resolved not in _SCALAR_DTYPES:
        raise NotImplementedError(
            f"Articulated kinematic kernels cannot scalarize {resolved} values."
        )
    return resolved


def _constant(ops: _Scalars, value: object, dtype: np.dtype, /) -> _Values:
    host = np.asarray(value, dtype=dtype)
    result = _object_array(host.shape)
    for index in np.ndindex(host.shape):
        result[index] = ops.literal(
            bool(host[index]) if dtype == np.dtype(np.bool_) else float(host[index]),
            dtype,
        )
    return result


def _elementwise(function: Callable[..., object], *values: _Values) -> _Values:
    arrays = np.broadcast_arrays(*values)
    result = _object_array(arrays[0].shape)
    for index in np.ndindex(result.shape):
        result[index] = function(*(array[index] for array in arrays))
    return result


def _sum(ops: _Scalars, terms: Sequence[object], dtype: np.dtype, /) -> object:
    """Ascending sequential sum; an empty sum is an exact zero."""
    if not terms:
        return ops.literal(0.0, dtype)
    total = terms[0]
    for term in terms[1:]:
        total = ops.binary("add", total, term)
    return total


def _integer_power(
    ops: _Scalars, value: object, exponent: int, dtype: np.dtype, /
) -> object:
    """Square-and-multiply grouping of ``lax.integer_pow``."""

    if exponent == 0:
        return ops.literal(1.0, dtype)
    reciprocal = exponent < 0
    remaining = -exponent if reciprocal else exponent
    accumulated = None
    base = value
    while remaining > 0:
        if remaining & 1:
            accumulated = (
                base if accumulated is None else ops.binary("mul", accumulated, base)
            )
        remaining >>= 1
        if remaining > 0:
            base = ops.binary("mul", base, base)
    if reciprocal:
        return ops.binary("div", ops.literal(1.0, dtype), accumulated)
    return accumulated


def _pad(
    operand: _Values, fill: object, config: Sequence[tuple[int, int, int]], /
) -> _Values:
    result = operand
    for axis, (low, high, interior) in enumerate(config):
        extent = result.shape[axis]
        size = extent + max(extent - 1, 0) * interior
        shape = list(result.shape)
        shape[axis] = size
        spread = np.full(shape, fill, dtype=object)
        selector = [slice(None)] * result.ndim
        selector[axis] = slice(0, size, interior + 1)
        spread[tuple(selector)] = result
        for edge, amount in ((0, low), (1, high)):
            if amount >= 0:
                shape = list(spread.shape)
                shape[axis] = amount
                block = np.full(shape, fill, dtype=object)
                pieces = (block, spread) if edge == 0 else (spread, block)
                spread = np.concatenate(pieces, axis=axis)
            else:
                selector = [slice(None)] * spread.ndim
                selector[axis] = (
                    slice(-amount, None)
                    if edge == 0
                    else slice(None, spread.shape[axis] + amount)
                )
                spread = spread[tuple(selector)]
        result = spread
    return result


def _dot_general(
    ops: _Scalars, eqn: core.JaxprEqn, left: _Values, right: _Values, /
) -> _Values:
    (left_contract, right_contract), (left_batch, right_batch) = eqn.params[
        "dimension_numbers"
    ]
    dtype = _scalar_dtype(eqn.outvars[0])
    if any(_scalar_dtype(atom) != dtype for atom in eqn.invars):
        raise NotImplementedError("Mixed-precision contractions are not scalarized.")
    left_free = [
        d for d in range(left.ndim) if d not in left_contract and d not in left_batch
    ]
    right_free = [
        d for d in range(right.ndim) if d not in right_contract and d not in right_batch
    ]
    batch_shape = [left.shape[d] for d in left_batch]
    left_shape = [left.shape[d] for d in left_free]
    right_shape = [right.shape[d] for d in right_free]
    batch = math.prod(batch_shape)
    rows = math.prod(left_shape)
    columns = math.prod(right_shape)
    depth = math.prod(left.shape[d] for d in left_contract)
    lhs = np.transpose(left, list(left_batch) + left_free + list(left_contract)).reshape(
        (batch, rows, depth)
    )
    rhs = np.transpose(
        right, list(right_batch) + right_free + list(right_contract)
    ).reshape((batch, columns, depth))
    result = _object_array((batch, rows, columns))
    for b in range(batch):
        for i in range(rows):
            for j in range(columns):
                result[b, i, j] = _sum(
                    ops,
                    [ops.binary("mul", lhs[b, i, k], rhs[b, j, k]) for k in range(depth)],
                    dtype,
                )
    return result.reshape(tuple(batch_shape + left_shape + right_shape))


def _apply_elementwise(
    ops: _Scalars, eqn: core.JaxprEqn, inputs: list[_Values], /
) -> list[_Values] | None:
    name = eqn.primitive.name
    params = eqn.params
    if name in _BINARY:
        operation = _BINARY[name]
        return [_elementwise(lambda a, b: ops.binary(operation, a, b), *inputs)]
    if name in _UNARY:
        return [_elementwise(lambda a: ops.unary(name, a), inputs[0])]
    if name in _COMPARE:
        return [_elementwise(lambda a, b: ops.compare(name, a, b), *inputs)]
    if name == "integer_pow":
        dtype = _scalar_dtype(eqn.outvars[0])
        return [
            _elementwise(lambda a: _integer_power(ops, a, params["y"], dtype), inputs[0])
        ]
    if name == "select_n":
        predicate, *cases = inputs
        if len(cases) != 2 or _scalar_dtype(eqn.invars[0]) != np.dtype(np.bool_):
            raise NotImplementedError("Only boolean two-way selects are scalarized.")
        return [_elementwise(ops.select, predicate, *cases)]
    if name == "convert_element_type":
        source = _scalar_dtype(eqn.invars[0])
        target = np.dtype(params["new_dtype"])
        if source == target:
            return [inputs[0]]
        if target == np.dtype(np.bool_):
            raise NotImplementedError("Conversions to bool are not scalarized.")
        return [_elementwise(lambda a: ops.convert(a, source, target), inputs[0])]
    if name in ("copy", "copy_p"):
        return [inputs[0]]
    return None


def _apply_structural(
    ops: _Scalars, eqn: core.JaxprEqn, inputs: list[_Values], /
) -> list[_Values] | None:
    name = eqn.primitive.name
    params = eqn.params
    if name == "broadcast_in_dim":
        operand = inputs[0]
        shape = tuple(params["shape"])
        expanded = [1] * len(shape)
        for position, dimension in enumerate(params["broadcast_dimensions"]):
            expanded[dimension] = operand.shape[position]
        view = np.broadcast_to(operand.reshape(expanded), shape)
        result = _object_array(shape)
        result[...] = view
        return [result]
    if name == "reshape":
        if params.get("dimensions") is not None:
            raise NotImplementedError("Transposing reshapes are not scalarized.")
        return [inputs[0].reshape(tuple(params["new_sizes"]))]
    if name == "squeeze":
        return [np.squeeze(inputs[0], axis=tuple(params["dimensions"]))]
    if name == "transpose":
        return [np.transpose(inputs[0], tuple(params["permutation"]))]
    if name == "slice":
        strides = params["strides"] or (1,) * inputs[0].ndim
        selector = tuple(
            slice(start, limit, stride)
            for start, limit, stride in zip(
                params["start_indices"], params["limit_indices"], strides, strict=True
            )
        )
        return [inputs[0][selector]]
    if name == "concatenate":
        return [np.concatenate(inputs, axis=params["dimension"])]
    if name == "stack":
        return [np.stack(inputs, axis=params["axis"])]
    if name == "split":
        boundaries = np.cumsum(params["sizes"])[:-1]
        return list(np.split(inputs[0], boundaries, axis=params["axis"]))
    if name == "pad":
        operand, fill = inputs
        return [_pad(operand, fill[()], params["padding_config"])]
    return None


def _apply_reduce_sum(
    ops: _Scalars, eqn: core.JaxprEqn, operand: _Values, /
) -> list[_Values]:
    dtype = _scalar_dtype(eqn.outvars[0])
    axes = tuple(eqn.params["axes"])
    kept = [d for d in range(operand.ndim) if d not in axes]
    moved = np.transpose(operand, kept + list(axes))
    rows = moved.reshape(
        (
            math.prod(operand.shape[d] for d in kept),
            math.prod(operand.shape[d] for d in axes),
        )
    )
    result = _object_array((rows.shape[0],))
    for row in range(rows.shape[0]):
        result[row] = _sum(ops, list(rows[row]), dtype)
    return [result.reshape(tuple(operand.shape[d] for d in kept))]


def _apply(ops: _Scalars, eqn: core.JaxprEqn, inputs: list[_Values], /) -> list[_Values]:
    """Scalarize one equation over object arrays of scalar values."""

    for atom in (*eqn.invars, *eqn.outvars):
        _scalar_dtype(atom)
    elementwise = _apply_elementwise(ops, eqn, inputs)
    if elementwise is not None:
        return elementwise
    structural = _apply_structural(ops, eqn, inputs)
    if structural is not None:
        return structural
    name = eqn.primitive.name
    if name == "reduce_sum":
        return _apply_reduce_sum(ops, eqn, inputs[0])
    if name == "dot_general":
        return [_dot_general(ops, eqn, *inputs)]
    inner = _call_jaxpr(eqn)
    if inner is not None:
        return _evaluate(inner, ops, *inputs)
    raise NotImplementedError(
        f"Articulated kinematic kernels cannot scalarize primitive {name!r}."
    )


def _evaluate(
    closed: core.ClosedJaxpr, ops: _Scalars, *arguments: _Values
) -> list[_Values]:
    """Evaluate one step jaxpr elementwise through a scalar-operation backend."""

    jaxpr = closed.jaxpr
    environment: dict[core.Var, _Values] = {}

    def read(atom: core.Var | core.Literal) -> _Values:
        if isinstance(atom, core.Literal):
            return _constant(ops, atom.val, _scalar_dtype(atom))
        return environment[atom]

    for variable, value in zip(jaxpr.constvars, closed.consts, strict=True):
        environment[variable] = _constant(ops, value, _scalar_dtype(variable))
    for variable, value in zip(jaxpr.invars, arguments, strict=True):
        if value.shape != tuple(_shaped(variable).shape):
            raise ValueError("Scalarized step arguments have the wrong shape.")
        environment[variable] = value
    for eqn in jaxpr.eqns:
        outputs = _apply(ops, eqn, [read(atom) for atom in eqn.invars])
        for variable, value in zip(eqn.outvars, outputs, strict=True):
            if not isinstance(variable, core.DropVar):
                environment[variable] = value
    return [read(atom) for atom in jaxpr.outvars]


# ---------------------------------------------------------------------------
# Native Mosaic GPU kernels.
# ---------------------------------------------------------------------------


def _load(
    emit: _Emitter,
    ref: ir.Value,
    prefix: Sequence[ir.Value | int],
    start: int,
    size: int,
    /,
) -> _Values:
    result = _object_array((size,))
    for component in range(size):
        result[component] = emit.load(ref, *prefix, start + component)
    return result


def _ir_values(values: _Values, /) -> list[ir.Value]:
    """The MLIR scalars of one scalarized array, in row-major order."""

    from jax.extend.mlir import ir as mlir

    flat: list[ir.Value] = []
    for value in values.reshape(-1).tolist():
        if not isinstance(value, mlir.Value):
            raise TypeError("Scalarized kernel values must be MLIR values.")
        flat.append(value)
    return flat


def _store(
    emit: _Emitter,
    values: _Values,
    ref: ir.Value,
    prefix: Sequence[ir.Value | int],
    start: int,
    /,
) -> None:
    for component, value in enumerate(_ir_values(values)):
        emit.store(value, ref, *prefix, start + component)


def _zero(
    emit: _Emitter,
    ref: ir.Value,
    prefix: Sequence[ir.Value | int],
    start: int,
    size: int,
    /,
) -> None:
    for component in range(size):
        emit.store(emit.zero, ref, *prefix, start + component)


def _scalar(value: object, /) -> _Values:
    result = _object_array(())
    result[()] = value
    return result


def _int32(values: Sequence[int], /) -> Array:
    return jnp.asarray(np.asarray(values, dtype=np.int32).reshape(-1))


def _edge_arrays(
    topology: KinematicTopology, codes: Sequence[int], /
) -> tuple[Array, Array, Array, Array]:
    """Int32 parents, children, coordinates (zero when fixed) and program codes."""

    coordinates = tuple(
        coordinate if branch != _FIXED else 0
        for branch, coordinate in zip(
            topology.branches, topology.coordinates, strict=True
        )
    )
    return (
        _int32(topology.parents),
        _int32(topology.children),
        _int32(coordinates),
        _int32(codes),
    )


class _Edge(NamedTuple):
    parent: ir.Value
    child: ir.Value
    coordinate: ir.Value
    code: ir.Value


def _edge(emit: _Emitter, refs: Sequence[ir.Value], edge: ir.Value, /) -> _Edge:
    from jax.extend.mlir.dialects import arith

    parent, child, coordinate = (
        arith.index_cast(emit.index, emit.load(ref, edge)) for ref in refs[:3]
    )
    return _Edge(parent, child, coordinate, emit.load(refs[3], edge))


def _is(emit: _Emitter, code: ir.Value, value: int, /) -> ir.Value:
    from jax.experimental.mosaic import gpu as mgpu
    from jax.extend.mlir.dialects import arith

    return arith.cmpi(arith.CmpIPredicate.eq, code, mgpu.c(value, emit.integer))


def _is_zero(emit: _Emitter, value: ir.Value, /) -> ir.Value:
    from jax.extend.mlir.dialects import arith

    return arith.cmpi(arith.CmpIPredicate.eq, value, emit.constant(0))


def _poses_native(
    *operands: Array, topology: KinematicTopology, has_frames: bool = False
) -> tuple[Array, ...]:
    if not topology.is_scalar_fixed_tree or has_frames:
        return _poses_reference(*operands, topology=topology, has_frames=has_frames)
    scalar_operands = operands[:7]
    configuration = scalar_operands[6]
    worlds = _world_count([operand.shape for operand in scalar_operands], _POSE_ROLES)
    bodies = scalar_operands[0].shape[1]
    edges = scalar_operands[2].shape[1]
    size = configuration.shape[1]
    dtype = np.dtype(scalar_operands[0].dtype)
    branches = topology.branches
    edge_arrays = _edge_arrays(topology, branches)
    if not _admitted(
        floating=scalar_operands,
        indices=edge_arrays,
        worlds=worlds,
        bodies=bodies,
        edges=edges,
        lanes=worlds,
        columns=1,
        buffers=(worlds * bodies * 4, worlds * edges * 4, worlds * size),
    ):
        return _poses_reference(*operands, topology=topology, has_frames=has_frames)
    spans = _spans_worlds(scalar_operands, _POSE_ROLES, worlds)
    numeric = scalar_operands[:6] + ((configuration,) if size else ())
    kernel_operands = numeric + edge_arrays

    def body(emit: _Emitter, world: ir.Value, refs: tuple[ir.Value, ...]) -> None:
        at = _world_reader(emit, world, spans)
        configuration_ref = refs[6] if size else None
        edge_refs = refs[len(numeric) : len(kernel_operands)]
        position_ref, orientation_ref = refs[len(kernel_operands) :]
        ops = _MosaicScalars()
        output = (world,)

        @emit.loop(bodies)
        def _(body_index: ir.Value) -> None:
            _store(
                emit,
                _load(emit, refs[0], (at(0), body_index), 0, 3),
                position_ref,
                (*output, body_index),
                0,
            )
            _store(
                emit,
                _load(emit, refs[1], (at(1), body_index), 0, 4),
                orientation_ref,
                (*output, body_index),
                0,
            )

        @emit.loop(edges)
        def _(edge_index: ir.Value) -> None:
            edge = _edge(emit, edge_refs, edge_index)
            inputs = (
                _load(emit, position_ref, (*output, edge.parent), 0, 3),
                _load(emit, orientation_ref, (*output, edge.parent), 0, 4),
                _load(emit, refs[2], (at(2), edge_index), 0, 3),
                _load(emit, refs[3], (at(3), edge_index), 0, 4),
                _load(emit, refs[4], (at(4), edge_index), 0, 3),
                _load(emit, refs[5], (at(5), edge_index), 0, 3),
            )
            for branch in sorted(set(branches)):
                with emit.when(_is(emit, edge.code, branch)):
                    if branch == _FIXED or configuration_ref is None:
                        coordinate = _scalar(ops.literal(0.0, dtype))
                    else:
                        coordinate = _scalar(
                            emit.load(configuration_ref, at(6), edge.coordinate)
                        )
                    child_position, child_orientation = _evaluate(
                        _primal_program("pose", branch, dtype), ops, *inputs, coordinate
                    )
                    _store(emit, child_position, position_ref, (*output, edge.child), 0)
                    _store(
                        emit, child_orientation, orientation_ref, (*output, edge.child), 0
                    )

    itemsize = dtype.itemsize
    out_type = (
        jax.ShapeDtypeStruct((worlds, bodies, 3), dtype),
        jax.ShapeDtypeStruct((worlds, bodies, 4), dtype),
    )
    return _launch(
        body,
        kernel_operands,
        out_type,
        dtype=dtype,
        index_dtype=np.dtype(np.int32),
        lanes=worlds,
        flops=worlds * edges * 160,
        bytes_accessed=worlds
        * (itemsize * (14 * bodies + edges * (14 + 14 + 1)) + edges * 16),
    )


def _velocity_native(
    *operands: Array,
    topology: KinematicTopology,
    has_frames: bool = False,
    has_configuration: bool = False,
) -> tuple[Array, ...]:
    if not topology.is_scalar_fixed_tree or has_frames or has_configuration:
        return _velocity_reference(
            *operands,
            topology=topology,
            has_frames=has_frames,
            has_configuration=has_configuration,
        )
    scalar_operands = operands[:5]
    velocity = scalar_operands[_LINEAR]
    worlds = _world_count([operand.shape for operand in scalar_operands], _VELOCITY_ROLES)
    bodies = scalar_operands[2].shape[1]
    edges = scalar_operands[0].shape[1]
    _, columns, size = velocity.shape
    dtype = np.dtype(scalar_operands[2].dtype)
    branches = topology.branches
    edge_arrays = _edge_arrays(topology, branches)
    if not _admitted(
        floating=scalar_operands,
        indices=edge_arrays,
        worlds=worlds,
        bodies=bodies,
        edges=edges,
        lanes=worlds * columns,
        columns=columns,
        buffers=(
            worlds * columns * bodies * 6,
            worlds * columns * size,
            worlds * bodies * 4,
        ),
    ):
        return _velocity_reference(
            *operands,
            topology=topology,
            has_frames=has_frames,
            has_configuration=has_configuration,
        )
    spans = _spans_worlds(scalar_operands, _VELOCITY_ROLES, worlds)
    numeric = scalar_operands[:4] + ((velocity,) if size else ())
    kernel_operands = numeric + edge_arrays

    def body(emit: _Emitter, lane: ir.Value, refs: tuple[ir.Value, ...]) -> None:
        world, column = emit.split(lane, columns)
        at = _world_reader(emit, world, spans)
        velocity_ref = refs[4] if size else None
        edge_refs = refs[len(numeric) : len(kernel_operands)]
        (twist_ref,) = refs[len(kernel_operands) :]
        ops = _MosaicScalars()
        lane_prefix = (world, column)

        @emit.loop(bodies)
        def _(body_index: ir.Value) -> None:
            _zero(emit, twist_ref, (*lane_prefix, body_index), 0, 6)

        @emit.loop(edges)
        def _(edge_index: ir.Value) -> None:
            edge = _edge(emit, edge_refs, edge_index)
            inputs = (
                _load(emit, twist_ref, (*lane_prefix, edge.parent), 0, 3),
                _load(emit, twist_ref, (*lane_prefix, edge.parent), 3, 3),
                _load(emit, refs[2], (at(2), edge.parent), 0, 3),
                _load(emit, refs[2], (at(2), edge.child), 0, 3),
                _load(emit, refs[3], (at(3), edge.parent), 0, 4),
                _load(emit, refs[0], (at(0), edge_index), 0, 3),
                _load(emit, refs[1], (at(1), edge_index), 0, 3),
            )
            for branch in sorted(set(branches)):
                with emit.when(_is(emit, edge.code, branch)):
                    if branch == _FIXED or velocity_ref is None:
                        rate = _scalar(ops.literal(0.0, dtype))
                    else:
                        rate = _scalar(
                            emit.load(velocity_ref, at(4), column, edge.coordinate)
                        )
                    child_linear, child_angular = _evaluate(
                        _primal_program("velocity", branch, dtype), ops, rate, *inputs
                    )
                    _store(emit, child_linear, twist_ref, (*lane_prefix, edge.child), 0)
                    _store(emit, child_angular, twist_ref, (*lane_prefix, edge.child), 3)

    itemsize = dtype.itemsize
    lanes = worlds * columns
    out_type = (jax.ShapeDtypeStruct((worlds, columns, bodies, 6), dtype),)
    return _launch(
        body,
        kernel_operands,
        out_type,
        dtype=dtype,
        index_dtype=np.dtype(np.int32),
        lanes=lanes,
        flops=lanes * edges * 90,
        bytes_accessed=lanes
        * (itemsize * (6 * bodies + edges * (6 + 6 + 3 + 3 + 4 + 6 + 1)) + edges * 16),
    )


def _velocity_transpose_native(
    *operands: Array,
    topology: KinematicTopology,
    velocity_size: int,
    velocity_dtype: np.dtype,
    has_frames: bool = False,
    has_configuration: bool = False,
) -> tuple[Array, ...]:
    if not topology.is_scalar_fixed_tree or has_frames or has_configuration:
        return _velocity_transpose_reference(
            *operands,
            topology=topology,
            velocity_size=velocity_size,
            velocity_dtype=velocity_dtype,
            has_frames=has_frames,
            has_configuration=has_configuration,
        )
    scalar_operands = operands[:5]
    cotangent = scalar_operands[_LINEAR]
    worlds = _world_count([operand.shape for operand in scalar_operands], _VELOCITY_ROLES)
    bodies = scalar_operands[2].shape[1]
    edges = scalar_operands[0].shape[1]
    columns = cotangent.shape[1]
    dtype = np.dtype(scalar_operands[2].dtype)
    branches = topology.branches
    edge_arrays = _edge_arrays(topology, branches)
    if (
        np.dtype(velocity_dtype) != dtype
        or velocity_size == 0
        or not _admitted(
            floating=scalar_operands,
            indices=edge_arrays,
            worlds=worlds,
            bodies=bodies,
            edges=edges,
            lanes=worlds * columns,
            columns=columns,
            buffers=(
                worlds * columns * bodies * 6,
                worlds * columns * velocity_size,
                worlds * bodies * 4,
            ),
        )
    ):
        return _velocity_transpose_reference(
            *operands,
            topology=topology,
            velocity_size=velocity_size,
            velocity_dtype=velocity_dtype,
            has_frames=has_frames,
            has_configuration=has_configuration,
        )
    spans = _spans_worlds(scalar_operands, _VELOCITY_ROLES, worlds)
    kernel_operands = tuple(scalar_operands) + edge_arrays

    def body(emit: _Emitter, lane: ir.Value, refs: tuple[ir.Value, ...]) -> None:
        world, column = emit.split(lane, columns)
        at = _world_reader(emit, world, spans)
        edge_refs = refs[5:9]
        result_ref, workspace_ref = refs[9:]
        ops = _MosaicScalars()
        lane_prefix = (world, column)

        @emit.loop(bodies)
        def _(body_index: ir.Value) -> None:
            _store(
                emit,
                _load(emit, refs[4], (at(4), column, body_index), 0, 6),
                workspace_ref,
                (*lane_prefix, body_index),
                0,
            )

        @emit.loop(velocity_size)
        def _(index: ir.Value) -> None:
            emit.store(emit.zero, result_ref, world, column, index)

        @emit.loop(edges)
        def _(step: ir.Value) -> None:
            edge_index = emit.reversed_edge(step, edges)
            edge = _edge(emit, edge_refs, edge_index)
            # Transpose of the child store: release its cotangent and clear it.
            released = _load(emit, workspace_ref, (*lane_prefix, edge.child), 0, 6)
            _zero(emit, workspace_ref, (*lane_prefix, edge.child), 0, 6)
            inputs = (
                _load(emit, refs[2], (at(2), edge.parent), 0, 3),
                _load(emit, refs[2], (at(2), edge.child), 0, 3),
                _load(emit, refs[3], (at(3), edge.parent), 0, 4),
                _load(emit, refs[0], (at(0), edge_index), 0, 3),
                _load(emit, refs[1], (at(1), edge_index), 0, 3),
                released[:3],
                released[3:],
            )
            for branch in sorted(set(branches)):
                with emit.when(_is(emit, edge.code, branch)):
                    rate_bar, linear_bar, angular_bar = _evaluate(
                        _transpose_program(branch, dtype), ops, *inputs
                    )
                    parent_bar = _ir_values(linear_bar) + _ir_values(angular_bar)
                    for component, update in enumerate(parent_bar):
                        emit.store(
                            emit.add(
                                emit.load(
                                    workspace_ref, world, column, edge.parent, component
                                ),
                                update,
                            ),
                            workspace_ref,
                            world,
                            column,
                            edge.parent,
                            component,
                        )
                    # Fixed edges never read the velocity.
                    if branch != _FIXED:
                        (rate_update,) = _ir_values(rate_bar)
                        emit.store(
                            emit.add(
                                emit.load(result_ref, world, column, edge.coordinate),
                                rate_update,
                            ),
                            result_ref,
                            world,
                            column,
                            edge.coordinate,
                        )

    itemsize = dtype.itemsize
    lanes = worlds * columns
    out_type = (
        jax.ShapeDtypeStruct((worlds, columns, velocity_size), dtype),
        jax.ShapeDtypeStruct((worlds, columns, bodies, 6), dtype),
    )
    (result, _) = _launch(
        body,
        kernel_operands,
        out_type,
        dtype=dtype,
        index_dtype=np.dtype(np.int32),
        lanes=lanes,
        flops=lanes * edges * 120,
        bytes_accessed=lanes
        * (
            itemsize * (12 * bodies + velocity_size + edges * (6 * 3 + 3 + 3 + 4 + 6 + 2))
            + edges * 16
        ),
    )
    return (result,)


def _emit_motion_pose_stage(
    emit: _Emitter,
    ops: _MosaicScalars,
    zero: _Values,
    edges: int,
    pose_stage: _Stage,
    at: Callable[[int], ir.Value],
    operand: Callable[[int], ir.Value],
    refs: tuple[ir.Value, ...],
    edge_refs: tuple[ir.Value, ...],
    pose_ref: ir.Value,
    lane_prefix: tuple[ir.Value, ir.Value],
    column: ir.Value,
    /,
) -> None:
    @emit.loop(edges)
    def _(edge_index: ir.Value) -> None:
        edge = _edge(emit, edge_refs, edge_index)
        parent = (*lane_prefix, edge.parent)
        child = (*lane_prefix, edge.child)
        primals = (
            _load(emit, pose_ref, parent, 0, 3),
            _load(emit, pose_ref, parent, 3, 4),
            _load(emit, refs[2], (at(2), edge_index), 0, 3),
            _load(emit, refs[3], (at(3), edge_index), 0, 4),
            _load(emit, refs[4], (at(4), edge_index), 0, 3),
            _load(emit, refs[5], (at(5), edge_index), 0, 3),
        )
        for code, (program, carries, branch) in enumerate(
            zip(
                pose_stage.programs,
                pose_stage.carries,
                pose_stage.branches,
                strict=True,
            )
        ):
            with emit.when(_is(emit, edge.code, code)):
                if branch == _FIXED:
                    coordinate, coordinate_dot = zero, zero
                else:
                    coordinate = _scalar(emit.load(operand(6), at(6), edge.coordinate))
                    coordinate_dot = _scalar(
                        emit.load(operand(8), at(8), column, edge.coordinate)
                    )
                tangents: list[_Values] = []
                if program.inputs[0]:
                    tangents.append(_load(emit, pose_ref, parent, 7, 3))
                if program.inputs[1]:
                    tangents.append(_load(emit, pose_ref, parent, 10, 4))
                if program.inputs[6]:
                    tangents.append(coordinate_dot)
                values = _evaluate(program.closed, ops, *primals, coordinate, *tangents)
                _store(emit, values[0], pose_ref, child, 0)
                _store(emit, values[1], pose_ref, child, 3)
                for output, (offset, width) in enumerate(((7, 3), (10, 4))):
                    if program.outputs[output]:
                        _store(emit, values[2 + output], pose_ref, child, offset)
                    elif carries[output]:
                        _zero(emit, pose_ref, child, offset, width)


def _emit_motion_twist_stage(
    emit: _Emitter,
    ops: _MosaicScalars,
    zero: _Values,
    edges: int,
    twist_stage: _Stage,
    at: Callable[[int], ir.Value],
    operand: Callable[[int], ir.Value],
    refs: tuple[ir.Value, ...],
    edge_refs: tuple[ir.Value, ...],
    twist_code_ref: ir.Value,
    pose_ref: ir.Value,
    twist_ref: ir.Value,
    derivative_ref: ir.Value,
    lane_prefix: tuple[ir.Value, ir.Value],
    column: ir.Value,
    /,
) -> None:
    @emit.loop(edges)
    def _(edge_index: ir.Value) -> None:
        edge = _edge(emit, edge_refs, edge_index)
        code_value = emit.load(twist_code_ref, edge_index)
        parent = (*lane_prefix, edge.parent)
        child = (*lane_prefix, edge.child)
        primals = (
            _load(emit, twist_ref, parent, 0, 3),
            _load(emit, twist_ref, parent, 3, 3),
            _load(emit, pose_ref, parent, 0, 3),
            _load(emit, pose_ref, child, 0, 3),
            _load(emit, pose_ref, parent, 3, 4),
            _load(emit, refs[4], (at(4), edge_index), 0, 3),
            _load(emit, refs[5], (at(5), edge_index), 0, 3),
        )
        for code, (program, carries, branch) in enumerate(
            zip(
                twist_stage.programs,
                twist_stage.carries,
                twist_stage.branches,
                strict=True,
            )
        ):
            with emit.when(_is(emit, code_value, code)):
                rate = (
                    zero
                    if branch == _FIXED
                    else _scalar(emit.load(operand(7), at(7), column, edge.coordinate))
                )
                tangents: list[_Values] = []
                for position, (source, prefix, first, width) in enumerate(
                    (
                        (derivative_ref, parent, 0, 3),
                        (derivative_ref, parent, 3, 3),
                        (pose_ref, parent, 7, 3),
                        (pose_ref, child, 7, 3),
                        (pose_ref, parent, 10, 4),
                    ),
                    start=1,
                ):
                    if program.inputs[position]:
                        tangents.append(_load(emit, source, prefix, first, width))
                values = _evaluate(program.closed, ops, rate, *primals, *tangents)
                _store(emit, values[0], twist_ref, child, 0)
                _store(emit, values[1], twist_ref, child, 3)
                for output, offset in enumerate((0, 3)):
                    if program.outputs[output]:
                        _store(emit, values[2 + output], derivative_ref, child, offset)
                    elif carries[output]:
                        _zero(emit, derivative_ref, child, offset, 3)


def _motion_native(
    *operands: Array, topology: KinematicTopology, has_frames: bool = False
) -> tuple[Array, ...]:
    if not topology.is_scalar_fixed_tree or has_frames:
        return _motion_reference(*operands, topology=topology, has_frames=has_frames)
    scalar_operands = operands[:9]
    configuration, rates, directions = scalar_operands[6:]
    worlds = _world_count([operand.shape for operand in scalar_operands], _MOTION_ROLES)
    bodies = scalar_operands[0].shape[1]
    edges = scalar_operands[2].shape[1]
    size = configuration.shape[1]
    _, columns, rate_size = rates.shape
    dtype = np.dtype(scalar_operands[0].dtype)
    probe = _edge_arrays(topology, topology.branches)
    if not _admitted(
        floating=scalar_operands,
        indices=probe,
        worlds=worlds,
        bodies=bodies,
        edges=edges,
        lanes=worlds * columns,
        columns=columns,
        buffers=(
            worlds * columns * bodies * _POSE_WIDTH,
            worlds * columns * max(size, rate_size),
            worlds * edges * 4,
        ),
    ):
        return _motion_reference(*operands, topology=topology, has_frames=has_frames)
    pose_stage, twist_stage = _motion_schedule(topology, dtype)
    pose_arrays = _edge_arrays(topology, pose_stage.codes)
    twist_codes = jnp.asarray(np.asarray(twist_stage.codes, dtype=np.int32))
    spans = _spans_worlds(scalar_operands, _MOTION_ROLES, worlds)
    present = tuple(
        position for position, used in ((6, size), (7, rate_size), (8, size)) if used
    )
    numeric = scalar_operands[:6] + tuple(
        scalar_operands[position] for position in present
    )
    kernel_operands = numeric + pose_arrays + (twist_codes,)
    slot = {position: 6 + offset for offset, position in enumerate(present)}

    def body(emit: _Emitter, lane: ir.Value, refs: tuple[ir.Value, ...]) -> None:
        world, column = emit.split(lane, columns)
        at = _world_reader(emit, world, spans)
        edge_refs = refs[len(numeric) : len(numeric) + 4]
        twist_code_ref = refs[len(numeric) + 4]
        position_ref, orientation_ref, twist_ref, derivative_ref, pose_ref = refs[
            len(kernel_operands) :
        ]
        ops = _MosaicScalars()
        zero = _scalar(ops.literal(0.0, dtype))
        lane_prefix = (world, column)

        def operand(position: int) -> ir.Value:
            return refs[slot[position]]

        @emit.loop(bodies)
        def _(body_index: ir.Value) -> None:
            pose = (*lane_prefix, body_index)
            _store(
                emit, _load(emit, refs[0], (at(0), body_index), 0, 3), pose_ref, pose, 0
            )
            _store(
                emit, _load(emit, refs[1], (at(1), body_index), 0, 4), pose_ref, pose, 3
            )
            _zero(emit, pose_ref, pose, 7, _POSE_WIDTH - 7)

        _emit_motion_pose_stage(
            emit,
            ops,
            zero,
            edges,
            pose_stage,
            at,
            operand,
            refs,
            edge_refs,
            pose_ref,
            lane_prefix,
            column,
        )

        # Every lane of a world traverses the same poses; column zero publishes.
        with emit.when(_is_zero(emit, column)):

            @emit.loop(bodies)
            def _(body_index: ir.Value) -> None:
                pose = (*lane_prefix, body_index)
                _store(
                    emit,
                    _load(emit, pose_ref, pose, 0, 3),
                    position_ref,
                    (world, body_index),
                    0,
                )
                _store(
                    emit,
                    _load(emit, pose_ref, pose, 3, 4),
                    orientation_ref,
                    (world, body_index),
                    0,
                )

        @emit.loop(bodies)
        def _(body_index: ir.Value) -> None:
            _zero(emit, twist_ref, (*lane_prefix, body_index), 0, 6)
            _zero(emit, derivative_ref, (*lane_prefix, body_index), 0, 6)

        _emit_motion_twist_stage(
            emit,
            ops,
            zero,
            edges,
            twist_stage,
            at,
            operand,
            refs,
            edge_refs,
            twist_code_ref,
            pose_ref,
            twist_ref,
            derivative_ref,
            lane_prefix,
            column,
        )

    itemsize = dtype.itemsize
    lanes = worlds * columns
    out_type = (
        jax.ShapeDtypeStruct((worlds, bodies, 3), dtype),
        jax.ShapeDtypeStruct((worlds, bodies, 4), dtype),
        jax.ShapeDtypeStruct((worlds, columns, bodies, 6), dtype),
        jax.ShapeDtypeStruct((worlds, columns, bodies, 6), dtype),
        jax.ShapeDtypeStruct((worlds, columns, bodies, _POSE_WIDTH), dtype),
    )
    position, orientation, twists, derivatives, _ = _launch(
        body,
        kernel_operands,
        out_type,
        dtype=dtype,
        index_dtype=np.dtype(np.int32),
        lanes=lanes,
        flops=lanes * edges * 700,
        bytes_accessed=lanes
        * (
            itemsize * (bodies * (2 * _POSE_WIDTH + 24) + edges * (28 + 14 + 2 + 36 + 13))
            + edges * 20
        ),
    )
    return position, orientation, twists, derivatives


# ---------------------------------------------------------------------------
# Primitives, derivatives, transposes and batching.
# ---------------------------------------------------------------------------

_poses_p = _primitive(
    "phydrax_articulated_poses", _poses_abstract, _poses_reference, _poses_native
)
_velocity_p = _primitive(
    "phydrax_articulated_body_velocity",
    _velocity_abstract,
    _velocity_reference,
    _velocity_native,
)
_velocity_transpose_p = _primitive(
    "phydrax_articulated_body_velocity_transpose",
    _velocity_transpose_abstract,
    _velocity_transpose_reference,
    _velocity_transpose_native,
)
_motion_p = _primitive(
    "phydrax_articulated_motion", _motion_abstract, _motion_reference, _motion_native
)


def _jvp_rule(
    primitive: core.Primitive,
    reference: Callable[..., tuple[Array, ...]],
    roles_for: Callable[..., tuple[_Role, ...]],
) -> Callable[..., tuple[tuple[Array, ...], tuple[Tangent, ...]]]:
    """Native primal; tangents differentiate the unrolled reference."""

    def rule(
        primals: tuple[Array, ...], tangents: tuple[Tangent, ...], **params: object
    ) -> tuple[tuple[Array, ...], tuple[Tangent, ...]]:
        roles = roles_for(**params)
        return _reference_jvp(primitive, reference, roles, primals, tangents, **params)

    return rule


def _linear_operand(operands: Sequence[Primal], /) -> ShapedArray:
    """The array type of the one undefined (linear) operand of a transpose."""

    undefined = [
        position
        for position, value in enumerate(operands)
        if isinstance(value, ad.UndefinedPrimal)
    ]
    if undefined != [_LINEAR]:
        raise ValueError(
            "Articulated velocity actions are linear only in their velocity or "
            "cotangent columns; poses and geometry cannot be transposed."
        )
    linear = operands[_LINEAR]
    if not isinstance(linear, ad.UndefinedPrimal):
        raise TypeError(
            "Articulated velocity transpose linear operand must be undefined."
        )
    aval = linear.aval
    if not isinstance(aval, ShapedArray):
        raise TypeError("Articulated velocity transposes need array operands.")
    return aval


def _world_sum(value: Array, aval: ShapedArray, /) -> Array:
    """Sum a per-world transpose over the worlds sharing one operand."""
    if value.shape != aval.shape:
        value = jnp.sum(value, axis=0, keepdims=True)
    return value


def _velocity_transpose_rule(
    cotangents: Sequence[Tangent],
    *operands: Primal,
    topology: KinematicTopology,
    has_frames: bool = False,
    has_configuration: bool = False,
) -> tuple[Tangent | None, ...]:
    velocity = _linear_operand(operands)
    (cotangent,) = cotangents
    if isinstance(cotangent, ad.Zero):
        result: Tangent = ad.Zero(velocity)
    else:
        (value,) = _velocity_transpose_p.bind(
            *operands[:_LINEAR],
            cotangent,
            *operands[_LINEAR + 1 :],
            topology=topology,
            velocity_size=velocity.shape[-1],
            velocity_dtype=np.dtype(velocity.dtype),
            has_frames=has_frames,
            has_configuration=has_configuration,
        )
        result = _world_sum(value, velocity)
    trailing = len(operands) - _LINEAR - 1
    return (None,) * _LINEAR + (result,) + (None,) * trailing


def _velocity_transpose_transpose(
    cotangents: Sequence[Tangent],
    *operands: Primal,
    topology: KinematicTopology,
    velocity_size: int,
    velocity_dtype: np.dtype,
    has_frames: bool = False,
    has_configuration: bool = False,
) -> tuple[Tangent | None, ...]:
    """Transpose of the pullback: the linear part ``J u`` of the twist action.

    The twist action can carry ``u``-independent constants (``0 * NaN`` from
    structurally constant carries) that the pullback excludes, so its
    transpose is the owning reference's linear transpose rather than the
    primal action. Operands shared across worlds are reduced by that
    transpose.
    """

    body_cotangent = _linear_operand(operands)
    (cotangent,) = cotangents
    trailing = len(operands) - _LINEAR - 1
    if isinstance(cotangent, ad.Zero):
        return (None,) * _LINEAR + (ad.Zero(body_cotangent),) + (None,) * trailing
    fixed_before = tuple(
        value for value in operands[:_LINEAR] if not isinstance(value, ad.UndefinedPrimal)
    )
    fixed_after = tuple(
        value
        for value in operands[_LINEAR + 1 :]
        if not isinstance(value, ad.UndefinedPrimal)
    )

    def pullback(value: Array) -> Array:
        return _velocity_transpose_reference(
            *fixed_before,
            value,
            *fixed_after,
            topology=topology,
            velocity_size=velocity_size,
            velocity_dtype=velocity_dtype,
            has_frames=has_frames,
            has_configuration=has_configuration,
        )[0]

    (result,) = jax.linear_transpose(
        pullback, jax.ShapeDtypeStruct(body_cotangent.shape, body_cotangent.dtype)
    )(cotangent)
    return (None,) * _LINEAR + (result,) + (None,) * trailing


def _batch_rule(
    primitive: core.Primitive,
    reference: Callable[..., tuple[Array, ...]],
    roles_for: Callable[..., tuple[_Role, ...]],
) -> Callable[..., tuple[tuple[Array, ...], tuple[int | None, ...]]]:
    def rule(
        operands: tuple[Array, ...], axes: tuple[int | None, ...], **params: object
    ) -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
        roles = roles_for(**params)
        return _world_batch(primitive, reference, roles, operands, axes, **params)

    return rule


def _pose_param_roles(**params: object) -> tuple[_Role, ...]:
    return _pose_roles(has_frames=bool(params.get("has_frames", False)))


def _velocity_param_roles(**params: object) -> tuple[_Role, ...]:
    return _velocity_roles(
        has_frames=bool(params.get("has_frames", False)),
        has_configuration=bool(params.get("has_configuration", False)),
    )


def _motion_param_roles(**params: object) -> tuple[_Role, ...]:
    return _motion_roles(has_frames=bool(params.get("has_frames", False)))


for _p, _reference, _roles_for in (
    (_poses_p, _poses_reference, _pose_param_roles),
    (_velocity_p, _velocity_reference, _velocity_param_roles),
    (_velocity_transpose_p, _velocity_transpose_reference, _velocity_param_roles),
    (_motion_p, _motion_reference, _motion_param_roles),
):
    ad.primitive_jvps[_p] = _jvp_rule(_p, _reference, _roles_for)
    batching.primitive_batchers[_p] = _batch_rule(_p, _reference, _roles_for)
ad.primitive_transposes[_velocity_p] = _velocity_transpose_rule
ad.primitive_transposes[_velocity_transpose_p] = _velocity_transpose_transpose
del _p, _reference, _roles_for


# ---------------------------------------------------------------------------
# Single-world interfaces.
# ---------------------------------------------------------------------------


def _real(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if not jnp.issubdtype(array.dtype, jnp.floating):
        raise TypeError(f"{name} must be a real floating array.")
    return array


type _Geometry = tuple[Array, Array, Array, Array, Array, Array]


def _tree_geometry(
    reference_position: ArrayLike,
    reference_orientation: ArrayLike,
    translation: ArrayLike,
    relative_orientation: ArrayLike,
    axes: ArrayLike,
    anchors: ArrayLike,
    /,
) -> _Geometry:
    """The six numerical tree operands with a shared leading world axis."""

    return (
        _real(reference_position, "reference_position")[None],
        _real(reference_orientation, "reference_orientation")[None],
        _real(translation, "translation")[None],
        _real(relative_orientation, "relative_orientation")[None],
        _real(axes, "axes")[None],
        _real(anchors, "anchors")[None],
    )


def _optional_frames(frames: ArrayLike | None, dtype: np.dtype, /) -> tuple[Array, bool]:
    if frames is None:
        return jnp.zeros((), dtype=dtype), False
    return _real(frames, "frames")[None], True


def _optional_configuration(
    configuration: ArrayLike | None, dtype: np.dtype, /
) -> tuple[Array, bool]:
    if configuration is None:
        return jnp.zeros((), dtype=dtype), False
    point = _real(configuration, "configuration")
    if point.ndim != 1:
        raise ValueError("configuration must be a rank-1 coordinate array.")
    return point[None], True


def articulated_poses(
    topology: KinematicTopology,
    reference_position: ArrayLike,
    reference_orientation: ArrayLike,
    translation: ArrayLike,
    relative_orientation: ArrayLike,
    axes: ArrayLike,
    anchors: ArrayLike,
    configuration: ArrayLike,
    /,
    *,
    frames: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Forward pose recursion of one tree or forest.

    Shapes: reference pose ``(C, 3)``/``(C, 4)``, parent-frame edge
    translation ``(E, 3)``, relative orientation ``(E, 4)``, joint axes and
    anchors ``(E, 3)``, optional joint frames ``(E, 3, 3)``, and configuration
    ``(Q,)``. Returns body positions ``(C, 3)`` and orientations ``(C, 4)``;
    bodies that are never a child or free root keep their reference pose.
    """

    point = _real(configuration, "configuration")
    if point.ndim != 1:
        raise ValueError("configuration must be a rank-1 coordinate array.")
    geometry = _tree_geometry(
        reference_position,
        reference_orientation,
        translation,
        relative_orientation,
        axes,
        anchors,
    )
    frames_operand, has_frames = _optional_frames(frames, np.dtype(geometry[0].dtype))
    position, orientation = _poses_p.bind(
        *geometry,
        point[None],
        frames_operand,
        topology=_require_topology(topology),
        has_frames=has_frames,
    )
    return position[0], orientation[0]


def articulated_body_velocity(
    topology: KinematicTopology,
    axes: ArrayLike,
    anchors: ArrayLike,
    position: ArrayLike,
    orientation: ArrayLike,
    generalized_velocity: ArrayLike,
    /,
    *,
    frames: ArrayLike | None = None,
    configuration: ArrayLike | None = None,
) -> Array:
    """``(K, C, 6)`` world twists of ``(K, V)`` generalized-velocity columns.

    The action is linear in ``generalized_velocity``; ``jax.linear_transpose``
    binds the native transpose. Unvisited bodies have zero twist.
    """

    velocity = _real(generalized_velocity, "generalized_velocity")
    if velocity.ndim != 2:
        raise ValueError("generalized_velocity must have (column, velocity) shape.")
    pos = _real(position, "position")
    dtype = np.dtype(pos.dtype)
    frames_operand, has_frames = _optional_frames(frames, dtype)
    config_operand, has_configuration = _optional_configuration(configuration, dtype)
    (twists,) = _velocity_p.bind(
        _real(axes, "axes")[None],
        _real(anchors, "anchors")[None],
        pos[None],
        _real(orientation, "orientation")[None],
        velocity[None],
        frames_operand,
        config_operand,
        topology=_require_topology(topology),
        has_frames=has_frames,
        has_configuration=has_configuration,
    )
    return twists[0]


def articulated_body_velocity_transpose(
    topology: KinematicTopology,
    axes: ArrayLike,
    anchors: ArrayLike,
    position: ArrayLike,
    orientation: ArrayLike,
    body_cotangent: ArrayLike,
    /,
    *,
    velocity_size: int,
    velocity_dtype: DTypeLike | None = None,
    frames: ArrayLike | None = None,
    configuration: ArrayLike | None = None,
) -> Array:
    """``(K, V)`` generalized loads pulled back from ``(K, C, 6)`` body wrenches."""

    cotangent = _real(body_cotangent, "body_cotangent")
    if cotangent.ndim != 3:
        raise ValueError("body_cotangent must have (column, body, 6) shape.")
    pos = _real(position, "position")
    dtype = np.dtype(pos.dtype)
    resolved_dtype = dtype if velocity_dtype is None else np.dtype(velocity_dtype)
    frames_operand, has_frames = _optional_frames(frames, dtype)
    config_operand, has_configuration = _optional_configuration(configuration, dtype)
    (generalized,) = _velocity_transpose_p.bind(
        _real(axes, "axes")[None],
        _real(anchors, "anchors")[None],
        pos[None],
        _real(orientation, "orientation")[None],
        cotangent[None],
        frames_operand,
        config_operand,
        topology=_require_topology(topology),
        velocity_size=velocity_size,
        velocity_dtype=resolved_dtype,
        has_frames=has_frames,
        has_configuration=has_configuration,
    )
    return generalized[0]


def articulated_motion(
    topology: KinematicTopology,
    reference_position: ArrayLike,
    reference_orientation: ArrayLike,
    translation: ArrayLike,
    relative_orientation: ArrayLike,
    axes: ArrayLike,
    anchors: ArrayLike,
    configuration: ArrayLike,
    rates: ArrayLike,
    directions: ArrayLike,
    /,
    *,
    frames: ArrayLike | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Shared poses with independent twist and directional-derivative columns.

    Operands are those of :func:`articulated_poses` plus ``(K, V)`` rate and
    ``(K, V)`` (or ``(K, Q)`` when ``Q == V``) direction columns in the
    configuration dtype. Returns positions ``(C, 3)``, orientations ``(C, 4)``,
    twists ``(K, C, 6)`` with ``twists[k] = J(q) rates[k]`` and derivatives
    ``(K, C, 6)`` equal to ``jax.jvp`` of ``q -> J(q) rates[k]`` along the
    configuration tangent of ``directions[k]``.
    """

    point = _real(configuration, "configuration")
    rate = _real(rates, "rates")
    direction = _real(directions, "directions")
    if point.ndim != 1 or rate.ndim != 2 or direction.ndim != 2:
        raise ValueError("configuration must be (Q,) and rates/directions (K, V)/(K, Q).")
    geometry = _tree_geometry(
        reference_position,
        reference_orientation,
        translation,
        relative_orientation,
        axes,
        anchors,
    )
    frames_operand, has_frames = _optional_frames(frames, np.dtype(geometry[0].dtype))
    position, orientation, twists, derivatives = _motion_p.bind(
        *geometry,
        point[None],
        rate[None],
        direction[None],
        frames_operand,
        topology=_require_topology(topology),
        has_frames=has_frames,
    )
    return position[0], orientation[0], twists[0], derivatives[0]


__all__ = [
    "ArticulationRootMotion",
    "KinematicTopology",
    "articulated_body_velocity",
    "articulated_body_velocity_transpose",
    "articulated_motion",
    "articulated_poses",
]
