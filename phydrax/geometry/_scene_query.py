#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Pure-JAX multi-shape scene queries with two-level BVH acceleration.

Provides fixed-capacity, fail-closed ``raycast``, ``sweep``, ``overlap``,
``point_distance``, and ``compute_penetration`` queries over scenes combining
four shape kinds:

- ``"convex-core"`` (Minkowski-rounded analytic and polytope convex cores);
- ``"triangle-mesh"`` (BVH-accelerated oriented triangle meshes);
- ``"heightfield"`` (2-D elevation grids with optional per-cell hole masks);
- ``"subgrid-sdf"`` (two-level coarse-plus-sparse quantized narrow-band SDFs).

Static actors occupy an immutable host-built SAH ``PackedBVH``; dynamic actors
occupy a refittable ``PackedBVH`` updated on device via
``refit_packed_bvh_bounds`` on every pose update; compound actors with multiple
attached shapes carry a second-level actor-local ``PackedBVH``. Linear sweeps
apply long-range origin-offset AABB clipping prior to GJK conservative
advancement so million-meter sweeps retain local floating-point precision.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import IntEnum
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import DTypeLike

from .._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    DOMAIN_REASON_SHIFT,
    reason_bits_where,
    safe_norm,
)
from .._bvh import (
    aabb_dist2,
    BVHBuildKind,
    BVHBuildPolicy,
    PackedBVH,
    prepare_bvh,
    refit_packed_bvh_bounds,
)
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..discretization.particle._rigid_body import (
    _normalize_quaternion,
    quaternion_rotation_matrix,
)
from ..discretization.spatial._sdf_subgrid import (
    PreparedQuantizedSubgridSDF,
    sample_quantized_subgrid_sdf,
)
from ..ein import contract
from ..typing import (
    as_array,
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float,
    parse,
    Scope,
    Size,
    UInt32,
)
from ._convex_core import (
    _closest_point_core_batch,
    _closest_point_triangle_single,
    _core_support_single,
    convex_core_aabb,
    convex_core_pack_aabb,
    ConvexCoreKind,
    ConvexCorePack,
    ConvexCoreParameters,
)
from ._gjk_epa import (
    _reduce_simplex,
    convex_core_proximity,
    EPAPolicy,
    gjk_raycast_sweep,
    GJKPolicy,
)
from ._triangle_ray import (
    intersect_triangle_rays,
    prepare_triangle_ray_query,
    PreparedTriangleRayQuery,
    TriangleRayIntersectionStatus,
    TriangleRayQueryPlan,
)


type SceneQueryMode = Literal["closest-block", "any-hit", "multi-touch"]
type SceneShapeKind = Literal[
    "convex-core",
    "triangle-mesh",
    "heightfield",
    "subgrid-sdf",
]


class SceneShapeKindCode(IntEnum):
    """Integer encoding of ``SceneShapeKind``."""

    CONVEX_CORE = 0
    TRIANGLE_MESH = 1
    HEIGHTFIELD = 2
    SUBGRID_SDF = 3


class SceneQueryStatus(IntEnum):
    """Fail-closed terminal status for a scene query lane."""

    HIT = 0
    MISS = 1
    TOUCH_OVERFLOW = 2
    STACK_OVERFLOW = 3
    INVALID_INPUT = 4
    UNSUPPORTED_SHAPE = 5
    NONCONVERGED = 6


# Domain admissibility reason bits above DOMAIN_REASON_SHIFT.
_REASON_TOUCH_OVERFLOW = 1 << (DOMAIN_REASON_SHIFT + 0)
_REASON_STACK_OVERFLOW = 1 << (DOMAIN_REASON_SHIFT + 1)
_REASON_UNSUPPORTED_SHAPE = 1 << (DOMAIN_REASON_SHIFT + 2)
_REASON_NONCONVERGED = 1 << (DOMAIN_REASON_SHIFT + 3)


class HeightFieldRowDim(Dim, minimum=2):
    """Number of sample rows along local X in a heightfield."""


class HeightFieldColDim(Dim, minimum=2):
    """Number of sample columns along local Y in a heightfield."""


class HeightFieldCellRowDim(Dim, minimum=1):
    """Number of cell rows (``rows - 1``) in a heightfield."""


class HeightFieldCellColDim(Dim, minimum=1):
    """Number of cell columns (``columns - 1``) in a heightfield."""


class SceneActorDim(Dim, minimum=1):
    """Number of rigid actors in a scene query."""


@final
class SceneActorVelocities(StrictModule):
    """Differentiable per-actor rigid linear and angular velocity state.

    Surface velocity at world hit point ``p_hit`` on actor ``a`` is
    ``v_hit = linear_velocities[a] + cross(angular_velocities[a], p_hit - reference_points[a])``.
    """

    __strict_contract__ = True

    linear_velocities: Float[SceneActorDim, Literal[3]]
    angular_velocities: Float[SceneActorDim, Literal[3]]
    reference_points: Float[SceneActorDim, Literal[3]]

    def __init__(
        self,
        linear_velocities: ConvertibleToArray,
        angular_velocities: ConvertibleToArray,
        reference_points: ConvertibleToArray | None = None,
        /,
        *,
        dtype: DTypeLike | None = None,
    ) -> None:
        scope = Scope()
        raw_lin = jnp.asarray(linear_velocities)
        if dtype is not None:
            dt = jnp.dtype(dtype)
        elif jnp.issubdtype(raw_lin.dtype, jnp.floating):
            dt = raw_lin.dtype
        else:
            dt = jnp.dtype(jnp.float64)
        lin = as_array(
            raw_lin.astype(dt),
            Float[SceneActorDim, Literal[3]],
            "linear_velocities",
            scope=scope,
        )
        ang = as_array(
            jnp.asarray(angular_velocities, dtype=dt),
            Float[SceneActorDim, Literal[3]],
            "angular_velocities",
            scope=scope,
        )
        ref_raw = (
            jnp.zeros_like(lin)
            if reference_points is None
            else jnp.asarray(reference_points, dtype=dt)
        )
        ref = as_array(
            ref_raw,
            Float[SceneActorDim, Literal[3]],
            "reference_points",
            scope=scope,
        )
        self.linear_velocities = lin
        self.angular_velocities = ang
        self.reference_points = ref


_DEFAULT_FILTER_WORDS = (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)


def _validate_uint32_words(
    words: ConvertibleToArray, name: str, /
) -> tuple[Array, np.ndarray]:
    raw = np.asarray(words)
    if (
        raw.shape != (4,)
        or raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.integer)
    ):
        raise ValueError(f"{name} must be an integer array of shape (4,).")
    if np.any(raw < 0) or np.any(raw > 0xFFFFFFFF):
        raise ValueError(f"{name} entries must lie in [0, 2**32 - 1].")
    host = raw.astype(np.uint32, copy=False)
    return jnp.asarray(host, dtype=jnp.uint32), host


def _validate_pose_host(pose: ConvertibleToArray, name: str, /) -> np.ndarray:
    arr = np.asarray(pose, dtype=np.float64)
    if arr.shape != (7,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite length-7 pose (pos_3, quat_wxyz_4).")
    q_norm = float(np.linalg.norm(arr[3:7]))
    if q_norm <= 0.0:
        raise ValueError(f"{name} quaternion must have positive norm.")
    out = arr.copy()
    out[3:7] = out[3:7] / q_norm
    return out


def _pose_to_pos_rot(pose: Array, /) -> tuple[Array, Array]:
    pos = pose[..., :3]
    quat = _normalize_quaternion(pose[..., 3:7])
    rot = quaternion_rotation_matrix(quat)
    return pos, rot


def _compose_world_pose(
    actor_pos: Array,
    actor_rot: Array,
    local_pos: Array,
    local_rot: Array,
    /,
) -> tuple[Array, Array]:
    return actor_pos + actor_rot @ local_pos, actor_rot @ local_rot


def _transform_local_box_to_world(
    local_min: Array,
    local_max: Array,
    pos: Array,
    rot: Array,
    /,
) -> tuple[Array, Array]:
    """Tight world AABB of an oriented local box ``[local_min, local_max]``."""
    center = jnp.asarray(0.5, dtype=pos.dtype) * (local_min + local_max)
    half = jnp.asarray(0.5, dtype=pos.dtype) * (local_max - local_min)
    world_center = pos + rot @ center
    world_half = jnp.abs(rot) @ half
    return world_center - world_half, world_center + world_half


def _ray_aabb_interval(
    origin: Array,
    direction: Array,
    bbox_min: Array,
    bbox_max: Array,
    max_distance: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Slab intersection of ray ``origin + t * direction`` on ``[0, max_distance]``."""
    dtype = origin.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    nonzero = direction != zero
    safe_dir = jnp.where(nonzero, direction, one)
    inv_dir = one / safe_dir
    t0 = (bbox_min - origin) * inv_dir
    t1 = (bbox_max - origin) * inv_dir
    slab_near = jnp.where(nonzero, jnp.minimum(t0, t1), -inf)
    slab_far = jnp.where(nonzero, jnp.maximum(t0, t1), inf)
    inside_par = (origin >= bbox_min) & (origin <= bbox_max)
    par_ok = jnp.all(nonzero | inside_par)
    t_near = jnp.maximum(jnp.max(slab_near), zero)
    t_far = jnp.minimum(jnp.min(slab_far), max_distance)
    hit = par_ok & (t_far >= t_near) & (t_near <= max_distance)
    return hit, t_near, t_far


def _aabb_overlap(min_a: Array, max_a: Array, min_b: Array, max_b: Array, /) -> Array:
    return jnp.all((min_a <= max_b) & (min_b <= max_a))


@final
class SceneQueryFilter(StrictModule, NonTrainableState):
    """4-word ``uint32`` bitwise filter and static/dynamic inclusion mask."""

    __strict_contract__ = True

    words: UInt32[Literal[4]]
    include_static: bool = eqx.field(static=True)
    include_dynamic: bool = eqx.field(static=True)
    filter_id: str = eqx.field(static=True)

    def __init__(
        self,
        words: ConvertibleToArray = _DEFAULT_FILTER_WORDS,
        /,
        *,
        include_static: bool = True,
        include_dynamic: bool = True,
    ) -> None:
        if not isinstance(include_static, bool) or not isinstance(include_dynamic, bool):
            raise TypeError("include_static and include_dynamic must be bool.")
        words_dev, words_host = _validate_uint32_words(words, "words")
        self.words = words_dev
        self.include_static = include_static
        self.include_dynamic = include_dynamic
        self.filter_id = canonical_fingerprint(
            {
                "kind": "scene-query-filter",
                "words": [int(v) for v in words_host],
                "include_static": include_static,
                "include_dynamic": include_dynamic,
            }
        )


@final
class HeightFieldGeometrySpec(StrictModule, NonTrainableState):
    """2-D elevation grid ``(R, C)`` with axis scales and optional cell hole mask.

    Grid sample ``(r, c)`` sits at local coordinates
    ``(r * row_scale, c * column_scale, heights[r, c] * height_scale)``.
    Each cell ``(r, c)`` in ``[0, R-2] x [0, C-2]`` is triangulated into two
    upward-facing CCW triangles unless disabled by ``hole_mask[r, c]``.
    """

    __strict_contract__ = True

    heights: Float[HeightFieldRowDim, HeightFieldColDim]
    hole_mask: Bool[HeightFieldCellRowDim, HeightFieldCellColDim]
    local_min: Float[Literal[3]]
    local_max: Float[Literal[3]]
    row_scale: float = eqx.field(static=True)
    column_scale: float = eqx.field(static=True)
    height_scale: float = eqx.field(static=True)
    thickness: float = eqx.field(static=True)
    rows: Size[HeightFieldRowDim] = eqx.field(static=True)
    columns: Size[HeightFieldColDim] = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        heights: ConvertibleToArray,
        /,
        *,
        row_scale: float = 1.0,
        column_scale: float = 1.0,
        height_scale: float = 1.0,
        hole_mask: ConvertibleToArray | None = None,
        thickness: float = 0.0,
        dtype: DTypeLike = jnp.float64,
    ) -> None:
        r_scale = positive_finite_float(row_scale, "row_scale")
        c_scale = positive_finite_float(column_scale, "column_scale")
        h_scale = positive_finite_float(height_scale, "height_scale")
        thick = finite_real_scalar(thickness, "thickness")
        if thick < 0.0:
            raise ValueError("thickness must be nonnegative.")
        dt = jnp.dtype(dtype)
        scope = Scope()
        h_arr = as_array(
            heights, Float[HeightFieldRowDim, HeightFieldColDim], "heights", scope=scope
        ).astype(dt)
        h_host = np.asarray(jax.device_get(h_arr), dtype=np.float64)
        if not np.all(np.isfinite(h_host)):
            raise ValueError("Heightfield heights must be finite.")
        rows, cols = h_host.shape
        cell_shape = (rows - 1, cols - 1)
        if hole_mask is None:
            holes_host = np.zeros(cell_shape, dtype=np.bool_)
        else:
            raw_holes = np.asarray(hole_mask, dtype=np.bool_)
            if raw_holes.shape == cell_shape:
                holes_host = raw_holes
            elif raw_holes.shape == (rows, cols):
                holes_host = raw_holes[: rows - 1, : cols - 1]
            else:
                raise ValueError(
                    f"hole_mask must have shape {cell_shape} or {(rows, cols)}; "
                    f"got {raw_holes.shape}."
                )
        holes_arr = as_array(
            holes_host,
            Bool[HeightFieldCellRowDim, HeightFieldCellColDim],
            "hole_mask",
            scope=scope,
        )
        z_min = float(np.min(h_host)) * h_scale - thick
        z_max = float(np.max(h_host)) * h_scale
        l_min = jnp.asarray((0.0, 0.0, z_min), dtype=dt)
        l_max = jnp.asarray(((rows - 1) * r_scale, (cols - 1) * c_scale, z_max), dtype=dt)
        self.heights = h_arr
        self.hole_mask = holes_arr
        self.local_min = l_min
        self.local_max = l_max
        self.row_scale = r_scale
        self.column_scale = c_scale
        self.height_scale = h_scale
        self.thickness = thick
        self.rows = rows
        self.columns = cols
        self.spec_id = canonical_fingerprint(
            {
                "kind": "heightfield-geometry-spec",
                "rows": rows,
                "columns": cols,
                "row_scale": r_scale,
                "column_scale": c_scale,
                "height_scale": h_scale,
                "thickness": thick,
                "arrays": array_tree_fingerprint(
                    {"heights": h_host, "holes": holes_host}
                ),
            }
        )


def _validate_optional_nonnegative_int(value: int | None, name: str, /) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer or None.")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")


def _validate_scene_shape_payload(
    kind: SceneShapeKind,
    convex_core: ConvexCoreParameters | None,
    prep_mesh: PreparedTriangleRayQuery | None,
    heightfield: HeightFieldGeometrySpec | None,
    subgrid_sdf: PreparedQuantizedSubgridSDF | None,
    /,
) -> str:
    payload_count = sum(
        item is not None for item in (convex_core, prep_mesh, heightfield, subgrid_sdf)
    )
    if payload_count != 1:
        raise ValueError("SceneShapeEntry requires exactly one shape payload.")
    match kind:
        case "convex-core":
            if convex_core is None:
                raise ValueError("kind='convex-core' requires convex_core payload.")
            payload: dict[str, object] = {
                "kind": "convex-core",
                "core_kind": convex_core.kind,
                "he": array_tree_fingerprint(
                    np.asarray(jax.device_get(convex_core.half_extents))
                ),
                "margin": float(np.asarray(jax.device_get(convex_core.margin))),
            }
            if convex_core.vertices is not None and convex_core.faces is not None:
                payload["mesh"] = array_tree_fingerprint(
                    {
                        "vertices": np.asarray(jax.device_get(convex_core.vertices)),
                        "faces": np.asarray(jax.device_get(convex_core.faces)),
                    }
                )
            return canonical_fingerprint(payload)
        case "triangle-mesh":
            if prep_mesh is None:
                raise ValueError("kind='triangle-mesh' requires triangle_mesh payload.")
            return prep_mesh.prepared_id
        case "heightfield":
            if heightfield is None:
                raise ValueError("kind='heightfield' requires heightfield payload.")
            return heightfield.spec_id
        case "subgrid-sdf":
            if subgrid_sdf is None:
                raise ValueError("kind='subgrid-sdf' requires subgrid_sdf payload.")
            return subgrid_sdf.sdf_id
        case _ as unreachable:
            assert_never(unreachable)


@final
class SceneShapeEntry(StrictModule, NonTrainableState):
    """One typed shape attached to a static or dynamic scene actor."""

    __strict_contract__ = True

    kind: SceneShapeKind = eqx.field(static=True)
    actor_index: int | None = eqx.field(static=True)
    shape_id: int | None = eqx.field(static=True)
    is_static: bool = eqx.field(static=True)
    local_position: Float[Literal[3]]
    local_orientation: Float[Literal[4]]
    filter_words: UInt32[Literal[4]]
    convex_core: ConvexCoreParameters | None
    triangle_mesh: PreparedTriangleRayQuery | None
    heightfield: HeightFieldGeometrySpec | None
    subgrid_sdf: PreparedQuantizedSubgridSDF | None
    entry_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        kind: SceneShapeKind,
        /,
        *,
        convex_core: ConvexCoreParameters | None = None,
        triangle_mesh: TriangleRayQueryPlan | PreparedTriangleRayQuery | None = None,
        heightfield: HeightFieldGeometrySpec | None = None,
        subgrid_sdf: PreparedQuantizedSubgridSDF | None = None,
        actor_index: int | None = None,
        shape_id: int | None = None,
        is_static: bool = True,
        local_position: ConvertibleToArray = (0.0, 0.0, 0.0),
        local_orientation: ConvertibleToArray = _IDENTITY_QUAT,
        filter_words: ConvertibleToArray = _DEFAULT_FILTER_WORDS,
        dtype: DTypeLike = jnp.float64,
    ) -> None:
        kind_ = parse(kind, SceneShapeKind, "kind")
        if not isinstance(is_static, bool):
            raise TypeError("is_static must be a bool.")
        _validate_optional_nonnegative_int(actor_index, "actor_index")
        _validate_optional_nonnegative_int(shape_id, "shape_id")
        dt = jnp.dtype(dtype)
        lpos_host = np.asarray(local_position, dtype=np.float64)
        lori_host = np.asarray(local_orientation, dtype=np.float64)
        if lpos_host.shape != (3,) or not np.all(np.isfinite(lpos_host)):
            raise ValueError("local_position must be finite with shape (3,).")
        if lori_host.shape != (4,) or not np.all(np.isfinite(lori_host)):
            raise ValueError("local_orientation must be finite with shape (4,).")
        q_norm = float(np.linalg.norm(lori_host))
        if q_norm <= 0.0:
            raise ValueError("local_orientation must have positive norm.")
        lori_host = lori_host / q_norm
        words_dev, words_host = _validate_uint32_words(filter_words, "filter_words")

        prep_mesh: PreparedTriangleRayQuery | None = None
        if triangle_mesh is not None:
            prep_mesh = (
                prepare_triangle_ray_query(triangle_mesh)
                if isinstance(triangle_mesh, TriangleRayQueryPlan)
                else triangle_mesh
            )
            if prep_mesh.hit_mode != "closest":
                raise ValueError("Scene triangle meshes require hit_mode='closest'.")
        payload_id = _validate_scene_shape_payload(
            kind_, convex_core, prep_mesh, heightfield, subgrid_sdf
        )

        self.kind = kind_
        self.actor_index = actor_index
        self.shape_id = shape_id
        self.is_static = is_static
        self.local_position = jnp.asarray(lpos_host, dtype=dt)
        self.local_orientation = jnp.asarray(lori_host, dtype=dt)
        self.filter_words = words_dev
        self.convex_core = convex_core
        self.triangle_mesh = prep_mesh
        self.heightfield = heightfield
        self.subgrid_sdf = subgrid_sdf
        self.entry_id = canonical_fingerprint(
            {
                "kind": "scene-shape-entry",
                "shape_kind": kind_,
                "actor_index": actor_index,
                "shape_id": shape_id,
                "is_static": is_static,
                "local_position": lpos_host.tolist(),
                "local_orientation": lori_host.tolist(),
                "filter_words": [int(v) for v in words_host],
                "payload": payload_id,
            }
        )

    @classmethod
    def from_convex_core(
        cls,
        core: ConvexCoreParameters,
        /,
        *,
        actor_index: int | None = None,
        shape_id: int | None = None,
        is_static: bool = True,
        local_position: ConvertibleToArray = (0.0, 0.0, 0.0),
        local_orientation: ConvertibleToArray = _IDENTITY_QUAT,
        filter_words: ConvertibleToArray = _DEFAULT_FILTER_WORDS,
    ) -> SceneShapeEntry:
        return cls(
            "convex-core",
            convex_core=core,
            actor_index=actor_index,
            shape_id=shape_id,
            is_static=is_static,
            local_position=local_position,
            local_orientation=local_orientation,
            filter_words=filter_words,
            dtype=core.half_extents.dtype,
        )

    @classmethod
    def from_triangle_mesh(
        cls,
        mesh: TriangleRayQueryPlan | PreparedTriangleRayQuery,
        /,
        *,
        actor_index: int | None = None,
        shape_id: int | None = None,
        is_static: bool = True,
        local_position: ConvertibleToArray = (0.0, 0.0, 0.0),
        local_orientation: ConvertibleToArray = _IDENTITY_QUAT,
        filter_words: ConvertibleToArray = _DEFAULT_FILTER_WORDS,
    ) -> SceneShapeEntry:
        return cls(
            "triangle-mesh",
            triangle_mesh=mesh,
            actor_index=actor_index,
            shape_id=shape_id,
            is_static=is_static,
            local_position=local_position,
            local_orientation=local_orientation,
            filter_words=filter_words,
        )

    @classmethod
    def from_heightfield(
        cls,
        heightfield: HeightFieldGeometrySpec,
        /,
        *,
        actor_index: int | None = None,
        shape_id: int | None = None,
        is_static: bool = True,
        local_position: ConvertibleToArray = (0.0, 0.0, 0.0),
        local_orientation: ConvertibleToArray = _IDENTITY_QUAT,
        filter_words: ConvertibleToArray = _DEFAULT_FILTER_WORDS,
    ) -> SceneShapeEntry:
        return cls(
            "heightfield",
            heightfield=heightfield,
            actor_index=actor_index,
            shape_id=shape_id,
            is_static=is_static,
            local_position=local_position,
            local_orientation=local_orientation,
            filter_words=filter_words,
            dtype=heightfield.heights.dtype,
        )

    @classmethod
    def from_subgrid_sdf(
        cls,
        sdf: PreparedQuantizedSubgridSDF,
        /,
        *,
        actor_index: int | None = None,
        shape_id: int | None = None,
        is_static: bool = True,
        local_position: ConvertibleToArray = (0.0, 0.0, 0.0),
        local_orientation: ConvertibleToArray = _IDENTITY_QUAT,
        filter_words: ConvertibleToArray = _DEFAULT_FILTER_WORDS,
    ) -> SceneShapeEntry:
        return cls(
            "subgrid-sdf",
            subgrid_sdf=sdf,
            actor_index=actor_index,
            shape_id=shape_id,
            is_static=is_static,
            local_position=local_position,
            local_orientation=local_orientation,
            filter_words=filter_words,
        )


def _shape_world_aabb(
    entry: SceneShapeEntry,
    actor_pos: Array,
    actor_rot: Array,
    /,
) -> tuple[Array, Array]:
    dtype = actor_pos.dtype
    loc_pos = entry.local_position.astype(dtype)
    loc_rot = quaternion_rotation_matrix(entry.local_orientation.astype(dtype))
    pos, rot = _compose_world_pose(actor_pos, actor_rot, loc_pos, loc_rot)
    match entry.kind:
        case "convex-core":
            if entry.convex_core is None:
                raise ValueError("Missing convex_core payload.")
            box = convex_core_aabb(entry.convex_core, pos, rot).astype(dtype)
            return box[0], box[1]
        case "triangle-mesh":
            if entry.triangle_mesh is None:
                raise ValueError("Missing triangle_mesh payload.")
            lmin = entry.triangle_mesh.reference_geometry.bbox_min[0].astype(dtype)
            lmax = entry.triangle_mesh.reference_geometry.bbox_max[0].astype(dtype)
            return _transform_local_box_to_world(lmin, lmax, pos, rot)
        case "heightfield":
            if entry.heightfield is None:
                raise ValueError("Missing heightfield payload.")
            lmin = entry.heightfield.local_min.astype(dtype)
            lmax = entry.heightfield.local_max.astype(dtype)
            return _transform_local_box_to_world(lmin, lmax, pos, rot)
        case "subgrid-sdf":
            if entry.subgrid_sdf is None:
                raise ValueError("Missing subgrid_sdf payload.")
            lmin = entry.subgrid_sdf.lower_bound.astype(dtype)
            lmax = entry.subgrid_sdf.upper_bound.astype(dtype)
            return _transform_local_box_to_world(lmin, lmax, pos, rot)
        case _ as unreachable:
            assert_never(unreachable)


def _shape_actor_local_aabb(
    entry: SceneShapeEntry, dtype: jnp.dtype, /
) -> tuple[Array, Array]:
    return _shape_world_aabb(entry, jnp.zeros((3,), dtype=dtype), jnp.eye(3, dtype=dtype))


# ---------------------------------------------------------------------------
# Pure-JAX low-level geometry kernels (triangle, heightfield DDA, SDF trace)
# ---------------------------------------------------------------------------


def _ray_triangle_mt(
    origin: Array,
    direction: Array,
    v0: Array,
    v1: Array,
    v2: Array,
    max_distance: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Möller-Trumbore ray-triangle hit on ``[0, max_distance]`` with unit normal."""
    dtype = origin.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(1.0e-12, dtype=dtype)
    bary_tol = jnp.asarray(1.0e-9, dtype=dtype)
    e1 = v1 - v0
    e2 = v2 - v0
    p_vec = jnp.cross(direction, e2)
    det = jnp.dot(e1, p_vec)
    nonpar = jnp.abs(det) > eps
    safe_det = jnp.where(nonpar, det, one)
    t_vec = origin - v0
    u = jnp.dot(t_vec, p_vec) / safe_det
    q_vec = jnp.cross(t_vec, e1)
    v = jnp.dot(direction, q_vec) / safe_det
    t = jnp.dot(e2, q_vec) / safe_det
    hit = (
        nonpar
        & (u >= -bary_tol)
        & (v >= -bary_tol)
        & (u + v <= one + bary_tol)
        & (t >= -bary_tol)
        & (t <= max_distance + bary_tol)
        & jnp.isfinite(t)
    )
    t_clamped = jnp.clip(t, zero, max_distance)
    raw_n = jnp.cross(e1, e2)
    n_len = safe_norm(raw_n)
    unit_n = raw_n / jnp.where(n_len > eps, n_len, one)
    # Orient normal to face incoming ray if hit from below.
    unit_n = jnp.where(jnp.dot(unit_n, direction) <= zero, unit_n, -unit_n)
    return hit, t_clamped, unit_n


def _heightfield_cell_triangles(
    hf: HeightFieldGeometrySpec,
    r: Array,
    c: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array]:
    dx = jnp.asarray(hf.row_scale, dtype=dtype)
    dy = jnp.asarray(hf.column_scale, dtype=dtype)
    hs = jnp.asarray(hf.height_scale, dtype=dtype)
    heights = hf.heights.astype(dtype)
    r1 = r + jnp.int32(1)
    c1 = c + jnp.int32(1)
    x0 = r.astype(dtype) * dx
    x1 = r1.astype(dtype) * dx
    y0 = c.astype(dtype) * dy
    y1 = c1.astype(dtype) * dy
    v00 = jnp.stack((x0, y0, heights[r, c] * hs))
    v10 = jnp.stack((x1, y0, heights[r1, c] * hs))
    v11 = jnp.stack((x1, y1, heights[r1, c1] * hs))
    v01 = jnp.stack((x0, y1, heights[r, c1] * hs))
    return v00, v10, v11, v01


def _heightfield_point_in_cell_slab(
    hf: HeightFieldGeometrySpec,
    r: Array,
    c: Array,
    p_loc: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    """Return True when ``p_loc`` lies inside solid column slab ``[z_surf - thickness, z_surf]``."""
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    dx = jnp.asarray(hf.row_scale, dtype=dtype)
    dy = jnp.asarray(hf.column_scale, dtype=dtype)
    hs = jnp.asarray(hf.height_scale, dtype=dtype)
    th = jnp.asarray(hf.thickness, dtype=dtype)
    heights = hf.heights.astype(dtype)
    r1 = r + jnp.int32(1)
    c1 = c + jnp.int32(1)
    tx = (p_loc[0] - r.astype(dtype) * dx) / dx
    ty = (p_loc[1] - c.astype(dtype) * dy) / dy
    in_xy = (tx >= zero) & (tx <= one) & (ty >= zero) & (ty <= one)
    z00 = heights[r, c] * hs
    z10 = heights[r1, c] * hs
    z11 = heights[r1, c1] * hs
    z01 = heights[r, c1] * hs
    z_t0 = (one - tx) * z00 + (tx - ty) * z10 + ty * z11
    z_t1 = (one - ty) * z00 + tx * z11 + (ty - tx) * z01
    z_surf = jnp.where(tx >= ty, z_t0, z_t1)
    return in_xy & (p_loc[2] <= z_surf) & (p_loc[2] >= z_surf - th)


def _heightfield_cell_exterior_walls(
    hf: HeightFieldGeometrySpec,
    r: Array,
    c: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Return boolean flags for exterior or hole-adjacent vertical cell walls."""
    n_r = jnp.int32(hf.rows - 1)
    n_c = jnp.int32(hf.columns - 1)
    z_i = jnp.int32(0)
    one_i = jnp.int32(1)
    wall_r0 = (r == z_i) | hf.hole_mask[jnp.maximum(r - one_i, z_i), c]
    wall_r1 = (r == n_r - one_i) | hf.hole_mask[jnp.minimum(r + one_i, n_r - one_i), c]
    wall_c0 = (c == z_i) | hf.hole_mask[r, jnp.maximum(c - one_i, z_i)]
    wall_c1 = (c == n_c - one_i) | hf.hole_mask[r, jnp.minimum(c + one_i, n_c - one_i)]
    return wall_r0, wall_r1, wall_c0, wall_c1


def _unit_face_normal(a: Array, b: Array, c: Array, fallback: Array, /) -> Array:
    dtype = a.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    raw = jnp.cross(b - a, c - a)
    length = safe_norm(raw)
    return jnp.where(
        length > jnp.asarray(1.0e-12, dtype=dtype),
        raw / jnp.where(length > zero, length, one),
        fallback,
    )


def _update_closest_tri(
    p_loc: Array,
    a: Array,
    b: Array,
    c: Array,
    outward_fallback: Array,
    active: Array,
    best_cp: Array,
    best_d2: Array,
    best_n: Array,
    /,
) -> tuple[Array, Array, Array]:
    cp, d2 = _closest_point_triangle_single(p_loc, a, b, c)
    fn = _unit_face_normal(a, b, c, outward_fallback)
    better = active & (d2 < best_d2)
    return (
        jnp.where(better, cp, best_cp),
        jnp.where(better, d2, best_d2),
        jnp.where(better, fn, best_n),
    )


def _heightfield_cell_closest_point(
    hf: HeightFieldGeometrySpec,
    r: Array,
    c: Array,
    p_loc: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Closest boundary point, squared distance, outward normal, and slab-interior flag."""
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    true = jnp.asarray(True, dtype=jnp.bool_)
    up = jnp.asarray((0.0, 0.0, 1.0), dtype=dtype)
    v00, v10, v11, v01 = _heightfield_cell_triangles(hf, r, c, dtype)
    cp, d2, fn = _update_closest_tri(
        p_loc, v00, v10, v11, up, true, jnp.zeros((3,), dtype=dtype), inf, up
    )
    cp, d2, fn = _update_closest_tri(p_loc, v00, v11, v01, up, true, cp, d2, fn)
    if hf.thickness <= 0.0:
        return cp, d2, fn, jnp.asarray(False, dtype=jnp.bool_)

    in_slab = _heightfield_point_in_cell_slab(hf, r, c, p_loc, dtype)
    shift = jnp.stack((zero, zero, -jnp.asarray(hf.thickness, dtype=dtype)))
    b00, b10, b11, b01 = v00 + shift, v10 + shift, v11 + shift, v01 + shift
    down = jnp.asarray((0.0, 0.0, -1.0), dtype=dtype)
    # Bottom triangles have reversed winding so their face normal points downward (-z).
    cp, d2, fn = _update_closest_tri(p_loc, b00, b11, b10, down, true, cp, d2, fn)
    cp, d2, fn = _update_closest_tri(p_loc, b00, b01, b11, down, true, cp, d2, fn)

    wall_r0, wall_r1, wall_c0, wall_c1 = _heightfield_cell_exterior_walls(hf, r, c)
    neg_x = jnp.stack((-one, zero, zero))
    pos_x = jnp.stack((one, zero, zero))
    neg_y = jnp.stack((zero, -one, zero))
    pos_y = jnp.stack((zero, one, zero))
    for active, p0, p1, q1, q0, fb in (
        (wall_r0, v00, v01, b01, b00, neg_x),
        (wall_r1, v11, v10, b10, b11, pos_x),
        (wall_c0, v10, v00, b00, b10, neg_y),
        (wall_c1, v01, v11, b11, b01, pos_y),
    ):
        cp, d2, fn = _update_closest_tri(p_loc, p0, p1, q1, fb, active, cp, d2, fn)
        cp, d2, fn = _update_closest_tri(p_loc, p0, q1, q0, fb, active, cp, d2, fn)
    return cp, d2, fn, in_slab


def _heightfield_cell_overlap_core(
    hf: HeightFieldGeometrySpec,
    r: Array,
    c: Array,
    query_core: ConvexCoreParameters,
    p_loc: Array,
    r_loc: Array,
    gjk_policy: GJKPolicy,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array]:
    """Overlap test of ``query_core`` vs solid heightfield cell (including slab thickness)."""
    zero = jnp.asarray(0.0, dtype=dtype)
    margin = query_core.margin.astype(dtype)
    v00, v10, v11, v01 = _heightfield_cell_triangles(hf, r, c, dtype)
    d0, _, _, h0, nc0 = _core_vs_triangle_gjk(
        query_core, p_loc, r_loc, v00, v10, v11, gjk_policy
    )
    d1, _, _, h1, nc1 = _core_vs_triangle_gjk(
        query_core, p_loc, r_loc, v00, v11, v01, gjk_policy
    )
    hit = h0 | h1 | (d0 <= margin) | (d1 <= margin)
    nc = nc0 | nc1
    if hf.thickness <= 0.0:
        return hit, nc

    in_slab = _heightfield_point_in_cell_slab(hf, r, c, p_loc, dtype)
    hit = hit | in_slab
    shift = jnp.stack((zero, zero, -jnp.asarray(hf.thickness, dtype=dtype)))
    b00, b10, b11, b01 = v00 + shift, v10 + shift, v11 + shift, v01 + shift
    wall_r0, wall_r1, wall_c0, wall_c1 = _heightfield_cell_exterior_walls(hf, r, c)

    def check_tri(
        a: Array, b: Array, cc: Array, active: Array, cur_hit: Array, cur_nc: Array
    ) -> tuple[Array, Array]:
        do_run = active & (~cur_hit)
        dt, _, _, ht, nct = jax.lax.cond(
            do_run,
            lambda _: _core_vs_triangle_gjk(
                query_core, p_loc, r_loc, a, b, cc, gjk_policy
            ),
            lambda _: (
                jnp.asarray(jnp.inf, dtype=dtype),
                jnp.zeros((3,), dtype=dtype),
                jnp.zeros((3,), dtype=dtype),
                jnp.asarray(False, dtype=jnp.bool_),
                jnp.asarray(False, dtype=jnp.bool_),
            ),
            None,
        )
        return cur_hit | (do_run & (ht | (dt <= margin))), cur_nc | (do_run & nct)

    true = jnp.asarray(True, dtype=jnp.bool_)
    hit, nc = check_tri(b00, b11, b10, true, hit, nc)
    hit, nc = check_tri(b00, b01, b11, true, hit, nc)
    for active, p0, p1, q1, q0 in (
        (wall_r0, v00, v01, b01, b00),
        (wall_r1, v11, v10, b10, b11),
        (wall_c0, v10, v00, b00, b10),
        (wall_c1, v01, v11, b11, b01),
    ):
        hit, nc = check_tri(p0, p1, q1, active, hit, nc)
        hit, nc = check_tri(p0, q1, q0, active, hit, nc)
    return hit, nc


def _raycast_heightfield_local(
    hf: HeightFieldGeometrySpec,
    origin: Array,
    direction: Array,
    max_distance: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Exact 2-D Amanatides-Woo DDA ray-march over a heightfield in local space."""
    dtype = origin.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    lmin = hf.local_min.astype(dtype)
    lmax = hf.local_max.astype(dtype)
    box_hit, t_enter, t_exit = _ray_aabb_interval(
        origin, direction, lmin, lmax, max_distance
    )

    dx = jnp.asarray(hf.row_scale, dtype=dtype)
    dy = jnp.asarray(hf.column_scale, dtype=dtype)
    n_r = hf.rows - 1
    n_c = hf.columns - 1
    p_start = origin + t_enter * direction
    r0 = jnp.clip(
        jnp.floor(p_start[0] / dx).astype(jnp.int32), jnp.int32(0), jnp.int32(n_r - 1)
    )
    c0 = jnp.clip(
        jnp.floor(p_start[1] / dy).astype(jnp.int32), jnp.int32(0), jnp.int32(n_c - 1)
    )

    dir_x_nz = jnp.abs(direction[0]) > jnp.asarray(1.0e-15, dtype=dtype)
    dir_y_nz = jnp.abs(direction[1]) > jnp.asarray(1.0e-15, dtype=dtype)
    step_r = jnp.where(direction[0] >= zero, jnp.int32(1), jnp.int32(-1))
    step_c = jnp.where(direction[1] >= zero, jnp.int32(1), jnp.int32(-1))
    next_x = (r0 + jnp.where(step_r > 0, jnp.int32(1), jnp.int32(0))).astype(dtype) * dx
    next_y = (c0 + jnp.where(step_c > 0, jnp.int32(1), jnp.int32(0))).astype(dtype) * dy
    safe_dx = jnp.where(dir_x_nz, direction[0], one)
    safe_dy = jnp.where(dir_y_nz, direction[1], one)
    t_max_r0 = jnp.where(dir_x_nz, (next_x - origin[0]) / safe_dx, inf)
    t_max_c0 = jnp.where(dir_y_nz, (next_y - origin[1]) / safe_dy, inf)
    t_delta_r = jnp.where(dir_x_nz, jnp.abs(dx / safe_dx), inf)
    t_delta_c = jnp.where(dir_y_nz, jnp.abs(dy / safe_dy), inf)

    # A monotone 2-D DDA visits at most n_r + n_c - 1 cells across an n_r x n_c grid.
    max_steps = n_r + n_c + 1
    init_n = jnp.asarray((0.0, 0.0, 1.0), dtype=dtype)

    def dda_body(
        _: int,
        carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        r, c, t_mr, t_mc, t_cur, found, best_t, best_n = carry
        in_grid = (
            box_hit
            & (~found)
            & (r >= jnp.int32(0))
            & (r < jnp.int32(n_r))
            & (c >= jnp.int32(0))
            & (c < jnp.int32(n_c))
            & (t_cur <= t_exit + jnp.asarray(1.0e-9, dtype=dtype))
        )
        safe_r = jnp.clip(r, jnp.int32(0), jnp.int32(n_r - 1))
        safe_c = jnp.clip(c, jnp.int32(0), jnp.int32(n_c - 1))
        solid_cell = in_grid & (~hf.hole_mask[safe_r, safe_c])
        v00, v10, v11, v01 = _heightfield_cell_triangles(hf, safe_r, safe_c, dtype)
        h0, t0, n0 = _ray_triangle_mt(origin, direction, v00, v10, v11, max_distance)
        h1, t1, n1 = _ray_triangle_mt(origin, direction, v00, v11, v01, max_distance)
        h0 = solid_cell & h0
        h1 = solid_cell & h1
        t0_m = jnp.where(h0, t0, inf)
        t1_m = jnp.where(h1, t1, inf)
        pick0 = t0_m <= t1_m
        cell_hit = h0 | h1
        cell_t = jnp.where(pick0, t0_m, t1_m)
        cell_n = jnp.where(pick0, n0, n1)
        new_found = found | cell_hit
        new_best_t = jnp.where(cell_hit, cell_t, best_t)
        new_best_n = jnp.where(cell_hit, cell_n, best_n)

        step_row = t_mr <= t_mc
        next_r = jnp.where(in_grid & (~cell_hit) & step_row, r + step_r, r)
        next_c = jnp.where(in_grid & (~cell_hit) & (~step_row), c + step_c, c)
        next_t_cur = jnp.where(in_grid & (~cell_hit), jnp.minimum(t_mr, t_mc), t_cur)
        next_t_mr = jnp.where(in_grid & (~cell_hit) & step_row, t_mr + t_delta_r, t_mr)
        next_t_mc = jnp.where(in_grid & (~cell_hit) & (~step_row), t_mc + t_delta_c, t_mc)
        return (
            next_r,
            next_c,
            next_t_mr,
            next_t_mc,
            next_t_cur,
            new_found,
            new_best_t,
            new_best_n,
        )

    _, _, _, _, _, hit, best_t, best_n = jax.lax.fori_loop(
        0,
        max_steps,
        dda_body,
        (
            r0,
            c0,
            t_max_r0,
            t_max_c0,
            t_enter,
            jnp.asarray(False, dtype=jnp.bool_),
            inf,
            init_n,
        ),
    )
    hit_pos = origin + jnp.where(hit, best_t, zero) * direction
    return hit, best_t, hit_pos, best_n


def _raycast_sdf_local(
    sdf: PreparedQuantizedSubgridSDF,
    origin: Array,
    direction: Array,
    max_distance: Array,
    max_steps: int,
    hit_tolerance: float,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Sphere-trace a quantized subgrid SDF inside its local bounding box.

    Returns ``(hit, distance, position, normal, initial_overlap, nonconverged)``.
    """
    dtype = origin.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    tol = jnp.asarray(hit_tolerance, dtype=dtype)
    lmin = sdf.lower_bound.astype(dtype)
    lmax = sdf.upper_bound.astype(dtype)
    box_hit, t_enter, t_exit = _ray_aabb_interval(
        origin, direction, lmin, lmax, max_distance
    )

    s0 = sample_quantized_subgrid_sdf(sdf, origin + t_enter * direction)
    init_inside = box_hit & (s0.distance <= tol)
    max_steps_i = jnp.int32(max_steps)

    def trace_cond(carry: tuple[Array, Array, Array, Array, Array]) -> Array:
        _, _, _, done, step = carry
        return (~done) & (step < max_steps_i)

    def trace_body(
        carry: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        t, t_prev, hit, done, step = carry
        active = box_hit & (~done) & (t <= t_exit)
        p = origin + t * direction
        res = sample_quantized_subgrid_sdf(sdf, p)
        phi = res.distance.astype(dtype)
        hit_now = active & (phi <= tol)
        step_len = jnp.maximum(jnp.asarray(0.95, dtype=dtype) * phi, half * tol)
        t_adv = t + step_len
        past = active & (~hit_now) & (t_adv > t_exit)
        adv = active & (~hit_now) & (~past)
        t_next = jnp.where(adv, t_adv, t)
        t_prev_next = jnp.where(adv, t, t_prev)
        return (
            t_next,
            t_prev_next,
            hit | hit_now,
            done | hit_now | past,
            step + jnp.int32(1),
        )

    t_final, t_prev_fin, hit, done_fin, _ = jax.lax.while_loop(
        trace_cond,
        trace_body,
        (
            t_enter,
            t_enter,
            init_inside,
            (~box_hit) | init_inside,
            jnp.int32(0),
        ),
    )
    nonconverged = box_hit & (~done_fin)

    # Safeguarded approaching Newton polish with grazing bisection fallback.
    p_hit = origin + t_final * direction
    s_hit = sample_quantized_subgrid_sdf(sdf, p_hit)
    phi_hit = s_hit.distance.astype(dtype)
    slope = jnp.dot(s_hit.gradient.astype(dtype), direction)
    approaching = (
        hit
        & (~nonconverged)
        & (~init_inside)
        & (slope < jnp.asarray(-1.0e-6, dtype=dtype))
    )
    safe_slope = jnp.where(approaching, slope, -one)
    max_polish = jnp.asarray(4.0, dtype=dtype) * tol
    delta_t = jnp.clip(-phi_hit / safe_slope, -max_polish, max_polish)
    t_newton = jnp.clip(t_final + delta_t, t_enter, t_exit)

    use_bisect = (
        hit
        & (~nonconverged)
        & (~init_inside)
        & (~approaching)
        & (phi_hit < zero)
        & (t_prev_fin < t_final)
    )

    def bisect_step(_i: int, bracket: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = bracket
        mid = half * (lo + hi)
        phi_mid = sample_quantized_subgrid_sdf(
            sdf, origin + mid * direction
        ).distance.astype(dtype)
        go_right = phi_mid > zero
        return jnp.where(go_right, mid, lo), jnp.where(go_right, hi, mid)

    _, t_bisect = jax.lax.fori_loop(0, 3, bisect_step, (t_prev_fin, t_final))
    t_out = jnp.where(approaching, t_newton, jnp.where(use_bisect, t_bisect, t_final))
    valid_hit = hit & (~nonconverged)
    p_out = origin + jnp.where(valid_hit, t_out, zero) * direction
    n_out = sample_quantized_subgrid_sdf(sdf, p_out).normal.astype(dtype)
    return (
        valid_hit,
        jnp.where(valid_hit, t_out, inf),
        p_out,
        n_out,
        init_inside & (t_enter <= tol),
        nonconverged,
    )


def _triangle_support_single(v0: Array, v1: Array, v2: Array, d: Array, /) -> Array:
    verts = jnp.stack((v0, v1, v2), axis=0)
    return verts[jnp.argmax(verts @ d)]


def _core_vs_triangle_gjk(
    core: ConvexCoreParameters,
    pos_a: Array,
    rot_a: Array,
    v0: Array,
    v1: Array,
    v2: Array,
    policy: GJKPolicy,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Fixed-budget GJK core distance between a ``ConvexCore`` and a 3-D triangle.

    Returns ``(core_distance, normal_a_to_tri, witness_tri, intersecting, nonconverged)``.
    """
    dtype = pos_a.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tol = jnp.asarray(policy.tolerance, dtype=dtype)
    rel_tol = jnp.asarray(policy.relative_tolerance, dtype=dtype)
    s_tol = jnp.asarray(policy.simplex_tolerance, dtype=dtype)
    he = core.half_extents.astype(dtype)
    verts_a = None if core.vertices is None else core.vertices.astype(dtype)

    def mink_sup(direction: Array) -> tuple[Array, Array, Array]:
        loc_a, _ = _core_support_single(
            core.kind, he, rot_a.T @ direction, verts_a, core.gauss_map
        )
        wa = rot_a @ loc_a + pos_a
        wb = _triangle_support_single(v0, v1, v2, -direction)
        return wa - wb, wa, wb

    tri_c = (v0 + v1 + v2) / jnp.asarray(3.0, dtype=dtype)
    c_dir = tri_c - pos_a
    init_dir = jnp.where(
        safe_norm(c_dir) > s_tol, c_dir, jnp.asarray((1.0, 0.0, 0.0), dtype=dtype)
    )
    w0, wa0, wb0 = mink_sup(init_dir)
    sc0 = jnp.zeros((4, 3), dtype=dtype).at[0].set(w0)
    sa0 = jnp.zeros((4, 3), dtype=dtype).at[0].set(wa0)
    sb0 = jnp.zeros((4, 3), dtype=dtype).at[0].set(wb0)
    w_vec0 = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype)
    ia0 = jnp.full((4,), -1, dtype=jnp.int32)
    ib0 = jnp.full((4,), -1, dtype=jnp.int32)
    init_hit = safe_norm(w0) <= s_tol
    max_it_i = jnp.int32(policy.max_iterations)

    def cond(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> Array:
        _, _, _, _, _, _, done, _, step = carry
        return (~done) & (step < max_it_i)

    def body(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
        sc, sa, sb, w_vec, size, v, done, hit_orig, step = carry
        d_now = safe_norm(v)
        safe_d = jnp.where(d_now > zero, d_now, one)
        w, wa, wb = mink_sup(-v)
        gap = d_now - jnp.dot(w, v) / safe_d
        tol_eff = tol + rel_tol * d_now
        slots = jnp.arange(4, dtype=jnp.int32)
        dup = jnp.any(
            (slots < size)
            & (
                jnp.sum((sc - w[None, :]) ** 2, axis=-1)
                <= s_tol * s_tol * jnp.maximum(jnp.dot(w, w), one)
            )
        )
        conv = (gap <= tol_eff) | dup
        slot = jnp.minimum(size, jnp.int32(3))
        sc_e = sc.at[slot].set(w)
        sa_e = sa.at[slot].set(wa)
        sb_e = sb.at[slot].set(wb)
        ext_sz = jnp.minimum(size + jnp.int32(1), jnp.int32(4))
        r_sc, r_sa, r_sb, _, _, r_w, r_sz, r_v, r_hit = _reduce_simplex(
            sc_e, sa_e, sb_e, ia0, ib0, ext_sz, s_tol
        )
        active = ~done
        upd = active & (~conv)
        return (
            jnp.where(upd, r_sc, sc),
            jnp.where(upd, r_sa, sa),
            jnp.where(upd, r_sb, sb),
            jnp.where(upd, r_w, w_vec),
            jnp.where(upd, r_sz, size),
            jnp.where(upd, r_v, v),
            done | (active & (conv | r_hit)),
            hit_orig | (active & (~conv) & r_hit),
            step + jnp.int32(1),
        )

    _, _, sb_end, w_end, _, v_end, done_end, hit_origin, _ = jax.lax.while_loop(
        cond,
        body,
        (
            sc0,
            sa0,
            sb0,
            w_vec0,
            jnp.int32(1),
            w0,
            init_hit,
            init_hit,
            jnp.int32(0),
        ),
    )
    nonconverged = ~done_end
    d_end = jnp.where(hit_origin, zero, safe_norm(v_end))
    w_b = contract("i,ij->j", w_end, sb_end)
    # v_end = wa - wb, so direction from A to B (triangle) is -v_end / ||v_end||.
    tri_n_raw = jnp.cross(v1 - v0, v2 - v0)
    tri_n_len = safe_norm(tri_n_raw)
    tri_n = tri_n_raw / jnp.where(tri_n_len > s_tol, tri_n_len, one)
    tri_n = jnp.where(jnp.dot(pos_a - tri_c, tri_n) >= zero, -tri_n, tri_n)
    n_out = jnp.where(
        d_end > s_tol,
        -v_end / jnp.where(d_end > s_tol, d_end, one),
        tri_n,
    )
    return d_end, n_out, w_b, hit_origin, nonconverged


def _origin_offset_clip(
    start_pos: Array,
    unit_dir: Array,
    max_distance: Array,
    core_c0: Array,
    core_ext: Array,
    target_min: Array,
    target_max: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Clip sweep ray against combined AABB ``[-comb_ext, +comb_ext]`` with origin offset."""
    dtype = start_pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    t_center = half * (target_min + target_max)
    t_ext = half * (target_max - target_min)
    comb_ext = t_ext + core_ext
    rel_origin = (start_pos + core_c0) - t_center
    aabb_hit, t_near, t_far = _ray_aabb_interval(
        rel_origin, unit_dir, -comb_ext, comb_ext, max_distance
    )
    comb_radius = safe_norm(comb_ext)
    surface_offset = jnp.maximum(
        jnp.asarray(1.0e-3, dtype=dtype),
        jnp.asarray(0.02, dtype=dtype) * comb_radius,
    )
    offset = jnp.maximum(zero, t_near - surface_offset)
    return aabb_hit, t_near, t_far, offset


def _sweep_core_vs_triangle(
    eff_core: ConvexCoreParameters,
    start_pos: Array,
    start_rot: Array,
    unit_dir: Array,
    max_distance: Array,
    core_c0: Array,
    core_ext: Array,
    v0: Array,
    v1: Array,
    v2: Array,
    gjk_policy: GJKPolicy,
    max_sweep_steps: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Conservative-advancement sweep of ``eff_core`` vs triangle with origin-offset clipping.

    Returns ``(hit, distance, contact_point, outward_normal, initial_overlap, nonconverged)``.
    """
    dtype = start_pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    c_tol = jnp.asarray(1.0e-7, dtype=dtype)
    margin = eff_core.margin.astype(dtype)

    tri_min = jnp.minimum(jnp.minimum(v0, v1), v2)
    tri_max = jnp.maximum(jnp.maximum(v0, v1), v2)
    aabb_hit, t_near, t_far, offset = _origin_offset_clip(
        start_pos, unit_dir, max_distance, core_c0, core_ext, tri_min, tri_max
    )
    tri_c = (v0 + v1 + v2) / jnp.asarray(3.0, dtype=dtype)
    rel_start = (start_pos - tri_c) + offset * unit_dir
    lv0 = v0 - tri_c
    lv1 = v1 - tri_c
    lv2 = v2 - tri_c
    seg_len = jnp.maximum(t_far - offset, zero)

    d0, n0, wb0, ov0, nc0 = _core_vs_triangle_gjk(
        eff_core, rel_start, start_rot, lv0, lv1, lv2, gjk_policy
    )
    init_ov = aabb_hit & (t_near <= zero) & (~nc0) & (ov0 | ((d0 - margin) <= c_tol))
    init_nc = aabb_hit & nc0
    max_steps_i = jnp.int32(max_sweep_steps)

    def ca_cond(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> Array:
        _, _, _, _, done, _, step = carry
        return (~done) & (step < max_steps_i)

    def ca_body(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        s, hit, normal, wb, done, gjk_nc, step = carry
        active = aabb_hit & (~done)
        p_s = rel_start + s * unit_dir
        d_c, n_c, wb_c, ov_c, nc_c = _core_vs_triangle_gjk(
            eff_core, p_s, start_rot, lv0, lv1, lv2, gjk_policy
        )
        bad = active & nc_c
        gap = d_c - margin
        hit_now = active & (~nc_c) & (ov_c | (gap <= c_tol))
        v_close = jnp.dot(unit_dir, n_c)
        sep = active & (~nc_c) & (~hit_now) & (v_close <= zero)
        ds = gap / jnp.where(v_close > zero, v_close, one)
        s_next = s + ds
        past = active & (~nc_c) & (~hit_now) & (~sep) & (s_next > seg_len)
        adv = active & (~nc_c) & (~hit_now) & (~sep) & (~past)
        return (
            jnp.where(adv, s_next, s),
            hit | hit_now,
            jnp.where(hit_now | adv, n_c, normal),
            jnp.where(hit_now | adv, wb_c, wb),
            done | bad | hit_now | sep | past,
            gjk_nc | bad,
            step + jnp.int32(1),
        )

    s_fin, hit, normal_ab, wb_fin, done_fin, gjk_nc, _ = jax.lax.while_loop(
        ca_cond,
        ca_body,
        (
            zero,
            init_ov,
            n0,
            wb0,
            (~aabb_hit) | init_ov | init_nc,
            init_nc,
            jnp.int32(0),
        ),
    )
    nonconverged = gjk_nc | (aabb_hit & (~done_fin))
    total_dist = jnp.where(init_ov, zero, offset + s_fin)
    valid_hit = hit & (~nonconverged) & (total_dist <= max_distance)
    outward_n = -normal_ab
    hit_pos = wb_fin + tri_c
    return (
        valid_hit,
        jnp.where(valid_hit, total_dist, inf),
        hit_pos,
        outward_n,
        init_ov,
        nonconverged,
    )


def _refine_sdf_ball_min_local(
    sdf: PreparedQuantizedSubgridSDF,
    center: Array,
    radius: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Minimize ``sdf`` over closed ball ``B(center, radius)`` when ``center`` is outside the box."""
    dtype = center.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    lower = sdf.lower_bound.astype(dtype)
    upper = sdf.upper_bound.astype(dtype)
    x0 = jnp.clip(center, lower, upper)
    s0 = sample_quantized_subgrid_sdf(sdf, x0)
    d0 = s0.distance.astype(dtype)
    n0 = s0.normal.astype(dtype)

    def project_ball(p: Array) -> Array:
        delta = p - center
        dn = safe_norm(delta)
        safe_dn = jnp.where(dn > zero, dn, one)
        return jnp.where(dn > radius, center + (radius / safe_dn) * delta, p)

    def step_body(
        _step: int, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        x, d_cur, n_cur = carry
        x_target = center - radius * n_cur
        x_step = project_ball(x - jnp.maximum(d_cur, zero) * n_cur)
        x_mid = project_ball(half * (x + x_target))
        r1 = sample_quantized_subgrid_sdf(sdf, x_target)
        r2 = sample_quantized_subgrid_sdf(sdf, x_step)
        r3 = sample_quantized_subgrid_sdf(sdf, x_mid)
        d1 = r1.distance.astype(dtype)
        d2 = r2.distance.astype(dtype)
        d3 = r3.distance.astype(dtype)
        use2 = d2 < d1
        cx = jnp.where(use2, x_step, x_target)
        cd = jnp.where(use2, d2, d1)
        cn = jnp.where(use2, r2.normal.astype(dtype), r1.normal.astype(dtype))
        use3 = d3 < cd
        cx = jnp.where(use3, x_mid, cx)
        cd = jnp.where(use3, d3, cd)
        cn = jnp.where(use3, r3.normal.astype(dtype), cn)
        improve = cd < d_cur
        return (
            jnp.where(improve, cx, x),
            jnp.where(improve, cd, d_cur),
            jnp.where(improve, cn, n_cur),
        )

    x_fin, d_fin, n_fin = jax.lax.fori_loop(0, 6, step_body, (x0, d0, n0))
    return d_fin, n_fin, x_fin


def _sdf_core_min_point_local(
    sdf: PreparedQuantizedSubgridSDF,
    core: ConvexCoreParameters,
    pos_loc: Array,
    rot_loc: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Minimize ``sdf`` over ``core`` in SDF local space (exact for spheres, Frank-Wolfe for general)."""
    dtype = pos_loc.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    margin = core.margin.astype(dtype)
    lower = sdf.lower_bound.astype(dtype)
    upper = sdf.upper_bound.astype(dtype)
    if core.kind == "point":
        res = sample_quantized_subgrid_sdf(sdf, pos_loc)
        signed_c = res.distance.astype(dtype) - margin
        n_c = res.normal.astype(dtype)
        w_c = pos_loc - margin * n_c
        r_box = safe_norm(pos_loc - jnp.clip(pos_loc, lower, upper))
        needs_ball_refine = (~res.in_bounds) & (margin > zero) & (r_box <= margin)
        return jax.lax.cond(
            needs_ball_refine,
            lambda _unused: _refine_sdf_ball_min_local(sdf, pos_loc, margin),
            lambda _unused: (signed_c, n_c, w_c),
            None,
        )

    he = core.half_extents.astype(dtype)
    verts = None if core.vertices is None else core.vertices.astype(dtype)

    def support_world(d: Array) -> Array:
        loc_s, _ = _core_support_single(
            core.kind, he, rot_loc.T @ d, verts, core.gauss_map
        )
        return pos_loc + rot_loc @ loc_s

    s_c = sample_quantized_subgrid_sdf(sdf, pos_loc)
    x0 = support_world(-s_c.normal.astype(dtype))
    s_x0 = sample_quantized_subgrid_sdf(sdf, x0)
    d_c0 = s_c.distance.astype(dtype)
    d_x0 = s_x0.distance.astype(dtype)
    use_x0 = d_x0 < d_c0
    best_x0 = jnp.where(use_x0, x0, pos_loc)
    best_d0 = jnp.where(use_x0, d_x0, d_c0)
    best_n0 = jnp.where(use_x0, s_x0.normal.astype(dtype), s_c.normal.astype(dtype))

    def fw_body(
        step: int, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        x, d_cur, n_cur = carry
        target = support_world(-n_cur)
        alpha = jnp.asarray(2.0, dtype=dtype) / jnp.asarray(step + 2, dtype=dtype)
        x_try1 = target
        x_try2 = (one - alpha) * x + alpha * target
        r1 = sample_quantized_subgrid_sdf(sdf, x_try1)
        r2 = sample_quantized_subgrid_sdf(sdf, x_try2)
        d1 = r1.distance.astype(dtype)
        d2 = r2.distance.astype(dtype)
        pick1 = d1 <= d2
        cand_x = jnp.where(pick1, x_try1, x_try2)
        cand_d = jnp.where(pick1, d1, d2)
        cand_n = jnp.where(pick1, r1.normal.astype(dtype), r2.normal.astype(dtype))
        improve = cand_d < d_cur
        return (
            jnp.where(improve, cand_x, x),
            jnp.where(improve, cand_d, d_cur),
            jnp.where(improve, cand_n, n_cur),
        )

    x_fin, d_fin, n_fin = jax.lax.fori_loop(0, 12, fw_body, (best_x0, best_d0, best_n0))
    fin_in_bounds = jnp.all((x_fin >= lower) & (x_fin <= upper))
    r_fin = safe_norm(x_fin - jnp.clip(x_fin, lower, upper))
    needs_fin_refine = (~fin_in_bounds) & (margin > zero) & (r_fin <= margin)
    return jax.lax.cond(
        needs_fin_refine,
        lambda _unused: _refine_sdf_ball_min_local(sdf, x_fin, margin),
        lambda _unused: (d_fin - margin, n_fin, x_fin - margin * n_fin),
        None,
    )


def _sweep_core_vs_sdf_local(
    sdf: PreparedQuantizedSubgridSDF,
    eff_core: ConvexCoreParameters,
    start_pos: Array,
    start_rot: Array,
    unit_dir: Array,
    max_distance: Array,
    core_c0: Array,
    core_ext: Array,
    max_steps: int,
    hit_tolerance: float,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Conservative-advancement sweep of ``eff_core`` against SDF with origin-offset clipping."""
    dtype = start_pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    tol = jnp.asarray(hit_tolerance, dtype=dtype)
    lmin = sdf.lower_bound.astype(dtype)
    lmax = sdf.upper_bound.astype(dtype)

    aabb_hit, t_near, t_far, offset = _origin_offset_clip(
        start_pos, unit_dir, max_distance, core_c0, core_ext, lmin, lmax
    )
    p0 = start_pos + offset * unit_dir
    d0, n0, w0 = _sdf_core_min_point_local(sdf, eff_core, p0, start_rot)
    init_ov = aabb_hit & (t_near <= zero) & (d0 <= tol)
    seg_len = jnp.maximum(t_far - offset, zero)
    max_steps_i = jnp.int32(max_steps)

    def ca_cond(
        carry: tuple[Array, Array, Array, Array, Array, Array],
    ) -> Array:
        _, _, _, _, done, step = carry
        return (~done) & (step < max_steps_i)

    def ca_body(
        carry: tuple[Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        s, hit, normal, wit, done, step = carry
        active = aabb_hit & (~done) & (s <= seg_len)
        p_s = p0 + s * unit_dir
        d_s, n_s, w_s = _sdf_core_min_point_local(sdf, eff_core, p_s, start_rot)
        hit_now = active & (d_s <= tol)
        step_len = jnp.maximum(jnp.asarray(0.95, dtype=dtype) * d_s, half * tol)
        s_next = s + step_len
        past = active & (~hit_now) & (s_next > seg_len)
        adv = active & (~hit_now) & (~past)
        return (
            jnp.where(adv, s_next, s),
            hit | hit_now,
            jnp.where(hit_now | active, n_s, normal),
            jnp.where(hit_now | active, w_s, wit),
            done | hit_now | past,
            step + jnp.int32(1),
        )

    s_fin, hit, n_fin, w_fin, done_fin, _ = jax.lax.while_loop(
        ca_cond,
        ca_body,
        (zero, init_ov, n0, w0, (~aabb_hit) | init_ov, jnp.int32(0)),
    )
    nonconverged = aabb_hit & (~done_fin)
    total_dist = jnp.where(init_ov, zero, offset + s_fin)
    valid_hit = hit & (~nonconverged) & (total_dist <= max_distance)
    return (
        valid_hit,
        jnp.where(valid_hit, total_dist, inf),
        w_fin,
        n_fin,
        init_ov,
        nonconverged,
    )


# ---------------------------------------------------------------------------
# Bounded while-loop PackedBVH traversal & fused Level-2 nearest kernels
# ---------------------------------------------------------------------------


def _bvh_collect_ray_candidates(
    bvh: PackedBVH,
    origin: Array,
    direction: Array,
    max_distance: Array,
    stack_capacity: int,
    /,
    *,
    expand_ext: Array | None = None,
    item_map: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Bounded ``while_loop`` BVH ray traversal returning compact candidate buffers.

    Returns ``(cand_items, cand_t_near, cand_count, stack_overflow, visits)``.
    """
    dtype = origin.dtype
    ext = jnp.zeros((3,), dtype=dtype) if expand_ext is None else expand_ext
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    zero_i = jnp.int32(0)
    one_i = jnp.int32(1)
    n_items = bvh.item_count
    n_items_i = jnp.int32(n_items)
    stack_cap_i = jnp.int32(stack_capacity)
    node_count_i = jnp.int32(bvh.node_count)

    root_hit, _, _ = _ray_aabb_interval(
        origin,
        direction,
        bvh.bbox_min[0].astype(dtype) - ext,
        bvh.bbox_max[0].astype(dtype) + ext,
        max_distance,
    )
    stack0 = jnp.full((stack_capacity,), -1, dtype=jnp.int32).at[0].set(zero_i)
    sz0 = jnp.where(root_hit, one_i, zero_i)
    cand0 = jnp.full((n_items,), -1, dtype=jnp.int32)
    t_near0 = jnp.full((n_items,), inf, dtype=dtype)

    def cond(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> Array:
        _, sz, _, _, _, overflow, visits = carry
        return (sz > zero_i) & (~overflow) & (visits < node_count_i)

    def body(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        stk, sz, cands, t_nears, count, overflow, visits = carry
        sz_pop = sz - one_i
        node = stk[sz_pop]
        safe_node = jnp.maximum(node, zero_i)
        leaf = bvh.leaf_id[safe_node]
        is_leaf = leaf >= zero_i
        safe_leaf = jnp.maximum(leaf, zero_i)
        items = bvh.leaf_items[safe_leaf]

        def append_slot(
            slot: int, state: tuple[Array, Array, Array]
        ) -> tuple[Array, Array, Array]:
            cur_c, cur_t, cur_n = state
            raw_it = items[slot]
            safe_it = jnp.maximum(raw_it, zero_i)
            it_hit, it_tn, _ = _ray_aabb_interval(
                origin,
                direction,
                bvh.item_bbox_min[safe_it].astype(dtype) - ext,
                bvh.item_bbox_max[safe_it].astype(dtype) + ext,
                max_distance,
            )
            keep = is_leaf & (raw_it >= zero_i) & it_hit
            mapped = raw_it if item_map is None else item_map[safe_it]
            write_pos = jnp.where(keep, cur_n, n_items_i)
            return (
                cur_c.at[write_pos].set(mapped, mode="drop"),
                cur_t.at[write_pos].set(it_tn, mode="drop"),
                cur_n + keep.astype(jnp.int32),
            )

        cands_next, t_nears_next, count_next = jax.lax.fori_loop(
            0, bvh.leaf_size, append_slot, (cands, t_nears, count)
        )

        is_internal = ~is_leaf
        lc = bvh.left[safe_node]
        rc = bvh.right[safe_node]
        safe_lc = jnp.maximum(lc, zero_i)
        safe_rc = jnp.maximum(rc, zero_i)
        hit_l, tl_near, _ = _ray_aabb_interval(
            origin,
            direction,
            bvh.bbox_min[safe_lc].astype(dtype) - ext,
            bvh.bbox_max[safe_lc].astype(dtype) + ext,
            max_distance,
        )
        hit_r, tr_near, _ = _ray_aabb_interval(
            origin,
            direction,
            bvh.bbox_min[safe_rc].astype(dtype) - ext,
            bvh.bbox_max[safe_rc].astype(dtype) + ext,
            max_distance,
        )
        push_l = is_internal & (lc >= zero_i) & hit_l
        push_r = is_internal & (rc >= zero_i) & hit_r
        both = push_l & push_r
        only_l = push_l & (~push_r)
        n_push = push_l.astype(jnp.int32) + push_r.astype(jnp.int32)
        room = (sz_pop + n_push) <= stack_cap_i
        ov_next = overflow | (is_internal & (~room))
        near_c = jnp.where(tl_near <= tr_near, lc, rc)
        far_c = jnp.where(tl_near <= tr_near, rc, lc)
        first_node = jnp.where(both, far_c, jnp.where(only_l, lc, rc))
        p0 = jnp.where((n_push >= one_i) & room, sz_pop, stack_cap_i)
        p1 = jnp.where(both & room, sz_pop + one_i, stack_cap_i)
        stk_next = stk.at[p0].set(first_node, mode="drop").at[p1].set(near_c, mode="drop")
        sz_next = sz_pop + jnp.where(room, n_push, zero_i)
        return (
            stk_next,
            sz_next,
            cands_next,
            t_nears_next,
            count_next,
            ov_next,
            visits + one_i,
        )

    _, sz_end, cand_end, t_near_end, count_end, ov_end, visits_end = jax.lax.while_loop(
        cond,
        body,
        (
            stack0,
            sz0,
            cand0,
            t_near0,
            zero_i,
            jnp.asarray(False, dtype=jnp.bool_),
            zero_i,
        ),
    )
    return cand_end, t_near_end, count_end, ov_end | (sz_end > zero_i), visits_end


def _bvh_collect_box_candidates(
    bvh: PackedBVH,
    query_min: Array,
    query_max: Array,
    stack_capacity: int,
    /,
    *,
    item_map: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Bounded ``while_loop`` BVH AABB-overlap traversal returning compact candidates.

    Returns ``(cand_items, cand_count, stack_overflow, visits)``.
    """
    dtype = query_min.dtype
    zero_i = jnp.int32(0)
    one_i = jnp.int32(1)
    n_items = bvh.item_count
    n_items_i = jnp.int32(n_items)
    stack_cap_i = jnp.int32(stack_capacity)
    node_count_i = jnp.int32(bvh.node_count)

    root_hit = _aabb_overlap(
        query_min,
        query_max,
        bvh.bbox_min[0].astype(dtype),
        bvh.bbox_max[0].astype(dtype),
    )
    stack0 = jnp.full((stack_capacity,), -1, dtype=jnp.int32).at[0].set(zero_i)
    sz0 = jnp.where(root_hit, one_i, zero_i)
    cand0 = jnp.full((n_items,), -1, dtype=jnp.int32)

    def cond(carry: tuple[Array, Array, Array, Array, Array, Array]) -> Array:
        _, sz, _, _, overflow, visits = carry
        return (sz > zero_i) & (~overflow) & (visits < node_count_i)

    def body(
        carry: tuple[Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        stk, sz, cands, count, overflow, visits = carry
        sz_pop = sz - one_i
        node = stk[sz_pop]
        safe_node = jnp.maximum(node, zero_i)
        leaf = bvh.leaf_id[safe_node]
        is_leaf = leaf >= zero_i
        safe_leaf = jnp.maximum(leaf, zero_i)
        items = bvh.leaf_items[safe_leaf]

        def append_slot(slot: int, state: tuple[Array, Array]) -> tuple[Array, Array]:
            cur_c, cur_n = state
            raw_it = items[slot]
            safe_it = jnp.maximum(raw_it, zero_i)
            it_hit = _aabb_overlap(
                query_min,
                query_max,
                bvh.item_bbox_min[safe_it].astype(dtype),
                bvh.item_bbox_max[safe_it].astype(dtype),
            )
            keep = is_leaf & (raw_it >= zero_i) & it_hit
            mapped = raw_it if item_map is None else item_map[safe_it]
            write_pos = jnp.where(keep, cur_n, n_items_i)
            return cur_c.at[write_pos].set(mapped, mode="drop"), cur_n + keep.astype(
                jnp.int32
            )

        cands_next, count_next = jax.lax.fori_loop(
            0, bvh.leaf_size, append_slot, (cands, count)
        )

        is_internal = ~is_leaf
        lc = bvh.left[safe_node]
        rc = bvh.right[safe_node]
        safe_lc = jnp.maximum(lc, zero_i)
        safe_rc = jnp.maximum(rc, zero_i)
        push_l = (
            is_internal
            & (lc >= zero_i)
            & _aabb_overlap(
                query_min,
                query_max,
                bvh.bbox_min[safe_lc].astype(dtype),
                bvh.bbox_max[safe_lc].astype(dtype),
            )
        )
        push_r = (
            is_internal
            & (rc >= zero_i)
            & _aabb_overlap(
                query_min,
                query_max,
                bvh.bbox_min[safe_rc].astype(dtype),
                bvh.bbox_max[safe_rc].astype(dtype),
            )
        )
        both = push_l & push_r
        only_l = push_l & (~push_r)
        n_push = push_l.astype(jnp.int32) + push_r.astype(jnp.int32)
        room = (sz_pop + n_push) <= stack_cap_i
        ov_next = overflow | (is_internal & (~room))
        first_node = jnp.where(both, rc, jnp.where(only_l, lc, rc))
        p0 = jnp.where((n_push >= one_i) & room, sz_pop, stack_cap_i)
        p1 = jnp.where(both & room, sz_pop + one_i, stack_cap_i)
        stk_next = stk.at[p0].set(first_node, mode="drop").at[p1].set(lc, mode="drop")
        sz_next = sz_pop + jnp.where(room, n_push, zero_i)
        return stk_next, sz_next, cands_next, count_next, ov_next, visits + one_i

    _, sz_end, cand_end, count_end, ov_end, visits_end = jax.lax.while_loop(
        cond,
        body,
        (
            stack0,
            sz0,
            cand0,
            zero_i,
            jnp.asarray(False, dtype=jnp.bool_),
            zero_i,
        ),
    )
    return cand_end, count_end, ov_end | (sz_end > zero_i), visits_end


def _bvh_collect_nearest_candidates(
    bvh: PackedBVH,
    point: Array,
    stack_capacity: int,
    /,
    *,
    init_upper2: Array | None = None,
    item_eligible: Array | None = None,
    item_nonempty: Array | None = None,
    item_map: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Bounded near-child-first ``while_loop`` BVH point-distance pruning without O(N) pre-scan.

    Returns ``(cand_items, cand_d2, cand_count, best_upper2, stack_overflow, visits)``.
    """
    dtype = point.dtype
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    zero_i = jnp.int32(0)
    one_i = jnp.int32(1)
    n_items = bvh.item_count
    n_items_i = jnp.int32(n_items)
    stack_cap_i = jnp.int32(stack_capacity)
    node_count_i = jnp.int32(bvh.node_count)
    upper0 = inf if init_upper2 is None else init_upper2.astype(dtype)

    root_d2 = aabb_dist2(
        point, bvh.bbox_min[0].astype(dtype), bvh.bbox_max[0].astype(dtype)
    )
    stack0 = jnp.full((stack_capacity,), -1, dtype=jnp.int32).at[0].set(zero_i)
    sz0 = jnp.where(root_d2 <= upper0, one_i, zero_i)
    cand0 = jnp.full((n_items,), -1, dtype=jnp.int32)
    d2_0 = jnp.full((n_items,), inf, dtype=dtype)

    def cond(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> Array:
        _, sz, _, _, _, _, overflow, visits = carry
        return (sz > zero_i) & (~overflow) & (visits < node_count_i)

    def body(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        stk, sz, cands, cand_d2s, count, best_u2, overflow, visits = carry
        sz_pop = sz - one_i
        node = stk[sz_pop]
        safe_node = jnp.maximum(node, zero_i)
        d2_node = aabb_dist2(
            point,
            bvh.bbox_min[safe_node].astype(dtype),
            bvh.bbox_max[safe_node].astype(dtype),
        )
        visit = d2_node <= best_u2
        leaf = bvh.leaf_id[safe_node]
        is_leaf = visit & (leaf >= zero_i)
        safe_leaf = jnp.maximum(leaf, zero_i)
        items = bvh.leaf_items[safe_leaf]

        def append_slot(
            slot: int, state: tuple[Array, Array, Array, Array]
        ) -> tuple[Array, Array, Array, Array]:
            cur_c, cur_d2, cur_n, cur_u2 = state
            raw_it = items[slot]
            safe_it = jnp.maximum(raw_it, zero_i)
            valid_it = is_leaf & (raw_it >= zero_i)
            if item_eligible is not None:
                valid_it = valid_it & item_eligible[safe_it]
            lo = bvh.item_bbox_min[safe_it].astype(dtype)
            hi = bvh.item_bbox_max[safe_it].astype(dtype)
            it_d2 = aabb_dist2(point, lo, hi)
            far_delta = jnp.maximum(jnp.abs(point - lo), jnp.abs(point - hi))
            it_far2 = jnp.dot(far_delta, far_delta)
            can_tighten = valid_it
            if item_nonempty is not None:
                can_tighten = can_tighten & item_nonempty[safe_it]
            next_u2 = jnp.where(can_tighten, jnp.minimum(cur_u2, it_far2), cur_u2)
            keep = valid_it & (it_d2 <= next_u2)
            mapped = raw_it if item_map is None else item_map[safe_it]
            write_pos = jnp.where(keep, cur_n, n_items_i)
            return (
                cur_c.at[write_pos].set(mapped, mode="drop"),
                cur_d2.at[write_pos].set(it_d2, mode="drop"),
                cur_n + keep.astype(jnp.int32),
                next_u2,
            )

        cands_next, d2s_next, count_next, u2_next = jax.lax.fori_loop(
            0, bvh.leaf_size, append_slot, (cands, cand_d2s, count, best_u2)
        )

        is_internal = visit & (leaf < zero_i)
        lc = bvh.left[safe_node]
        rc = bvh.right[safe_node]
        safe_lc = jnp.maximum(lc, zero_i)
        safe_rc = jnp.maximum(rc, zero_i)
        d2_l = aabb_dist2(
            point,
            bvh.bbox_min[safe_lc].astype(dtype),
            bvh.bbox_max[safe_lc].astype(dtype),
        )
        d2_r = aabb_dist2(
            point,
            bvh.bbox_min[safe_rc].astype(dtype),
            bvh.bbox_max[safe_rc].astype(dtype),
        )
        push_l = is_internal & (lc >= zero_i) & (d2_l <= u2_next)
        push_r = is_internal & (rc >= zero_i) & (d2_r <= u2_next)
        both = push_l & push_r
        only_l = push_l & (~push_r)
        n_push = push_l.astype(jnp.int32) + push_r.astype(jnp.int32)
        room = (sz_pop + n_push) <= stack_cap_i
        ov_next = overflow | (is_internal & (~room))
        near_c = jnp.where(d2_l <= d2_r, lc, rc)
        far_c = jnp.where(d2_l <= d2_r, rc, lc)
        first_node = jnp.where(both, far_c, jnp.where(only_l, lc, rc))
        p0 = jnp.where((n_push >= one_i) & room, sz_pop, stack_cap_i)
        p1 = jnp.where(both & room, sz_pop + one_i, stack_cap_i)
        stk_next = stk.at[p0].set(first_node, mode="drop").at[p1].set(near_c, mode="drop")
        sz_next = sz_pop + jnp.where(room, n_push, zero_i)
        return (
            stk_next,
            sz_next,
            cands_next,
            d2s_next,
            count_next,
            u2_next,
            ov_next,
            visits + one_i,
        )

    _, sz_end, cand_end, d2_end, count_end, u2_end, ov_end, visits_end = (
        jax.lax.while_loop(
            cond,
            body,
            (
                stack0,
                sz0,
                cand0,
                d2_0,
                zero_i,
                upper0,
                jnp.asarray(False, dtype=jnp.bool_),
                zero_i,
            ),
        )
    )
    return cand_end, d2_end, count_end, u2_end, ov_end | (sz_end > zero_i), visits_end


def _mesh_nearest_triangle_bvh(
    mesh: PreparedTriangleRayQuery,
    p_loc: Array,
    stack_capacity: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Fused Level-2 BVH nearest-triangle traversal evaluating only O(log T) triangles.

    Returns ``(dist, closest_point_loc, normal_loc, stack_overflow, visits, evals)``.
    """
    dtype = p_loc.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    zero_i = jnp.int32(0)
    one_i = jnp.int32(1)
    bvh = mesh.bvh
    tris = mesh.reference_geometry.triangle_vertices.astype(dtype)
    normals = mesh.reference_geometry.normals.astype(dtype)
    stack_cap_i = jnp.int32(stack_capacity)
    node_count_i = jnp.int32(bvh.node_count)
    stack0 = jnp.full((stack_capacity,), -1, dtype=jnp.int32).at[0].set(zero_i)

    def cond(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> Array:
        _, sz, _, _, _, overflow, visits, _ = carry
        return (sz > zero_i) & (~overflow) & (visits < node_count_i)

    def body(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        stk, sz, best_d2, best_cp, best_tri, overflow, visits, evals = carry
        sz_pop = sz - one_i
        node = stk[sz_pop]
        safe_node = jnp.maximum(node, zero_i)
        d2_node = aabb_dist2(
            p_loc,
            bvh.bbox_min[safe_node].astype(dtype),
            bvh.bbox_max[safe_node].astype(dtype),
        )
        visit = d2_node <= best_d2
        leaf = bvh.leaf_id[safe_node]
        is_leaf = visit & (leaf >= zero_i)
        safe_leaf = jnp.maximum(leaf, zero_i)
        items = bvh.leaf_items[safe_leaf]

        def eval_slot(
            slot: int, state: tuple[Array, Array, Array, Array]
        ) -> tuple[Array, Array, Array, Array]:
            cur_d2, cur_cp, cur_tri, cur_evals = state
            raw_it = items[slot]
            safe_it = jnp.maximum(raw_it, zero_i)
            it_d2_lb = aabb_dist2(
                p_loc,
                bvh.item_bbox_min[safe_it].astype(dtype),
                bvh.item_bbox_max[safe_it].astype(dtype),
            )
            do_tri = is_leaf & (raw_it >= zero_i) & (it_d2_lb <= cur_d2)
            tri = tris[safe_it]
            cp, tri_d2 = _closest_point_triangle_single(p_loc, tri[0], tri[1], tri[2])
            better = do_tri & (tri_d2 < cur_d2)
            return (
                jnp.where(better, tri_d2, cur_d2),
                jnp.where(better, cp, cur_cp),
                jnp.where(better, safe_it, cur_tri),
                cur_evals + do_tri.astype(jnp.int32),
            )

        best_d2_n, best_cp_n, best_tri_n, evals_n = jax.lax.fori_loop(
            0, bvh.leaf_size, eval_slot, (best_d2, best_cp, best_tri, evals)
        )

        is_internal = visit & (leaf < zero_i)
        lc = bvh.left[safe_node]
        rc = bvh.right[safe_node]
        safe_lc = jnp.maximum(lc, zero_i)
        safe_rc = jnp.maximum(rc, zero_i)
        d2_l = aabb_dist2(
            p_loc,
            bvh.bbox_min[safe_lc].astype(dtype),
            bvh.bbox_max[safe_lc].astype(dtype),
        )
        d2_r = aabb_dist2(
            p_loc,
            bvh.bbox_min[safe_rc].astype(dtype),
            bvh.bbox_max[safe_rc].astype(dtype),
        )
        push_l = is_internal & (lc >= zero_i) & (d2_l <= best_d2_n)
        push_r = is_internal & (rc >= zero_i) & (d2_r <= best_d2_n)
        both = push_l & push_r
        only_l = push_l & (~push_r)
        n_push = push_l.astype(jnp.int32) + push_r.astype(jnp.int32)
        room = (sz_pop + n_push) <= stack_cap_i
        ov_next = overflow | (is_internal & (~room))
        near_c = jnp.where(d2_l <= d2_r, lc, rc)
        far_c = jnp.where(d2_l <= d2_r, rc, lc)
        first_node = jnp.where(both, far_c, jnp.where(only_l, lc, rc))
        p0 = jnp.where((n_push >= one_i) & room, sz_pop, stack_cap_i)
        p1 = jnp.where(both & room, sz_pop + one_i, stack_cap_i)
        stk_next = stk.at[p0].set(first_node, mode="drop").at[p1].set(near_c, mode="drop")
        sz_next = sz_pop + jnp.where(room, n_push, zero_i)
        return (
            stk_next,
            sz_next,
            best_d2_n,
            best_cp_n,
            best_tri_n,
            ov_next,
            visits + one_i,
            evals_n,
        )

    _, sz_end, best_d2, best_cp, best_tri, ov_end, visits_end, evals_end = (
        jax.lax.while_loop(
            cond,
            body,
            (
                stack0,
                one_i,
                inf,
                jnp.zeros((3,), dtype=dtype),
                zero_i,
                jnp.asarray(False, dtype=jnp.bool_),
                zero_i,
                zero_i,
            ),
        )
    )
    dist = jnp.sqrt(jnp.maximum(best_d2, zero))
    diff = p_loc - best_cp
    dn = safe_norm(diff)
    n_loc = jnp.where(
        dn > jnp.asarray(1.0e-12, dtype=dtype),
        diff / jnp.where(dn > zero, dn, one),
        normals[best_tri],
    )
    return dist, best_cp, n_loc, ov_end | (sz_end > zero_i), visits_end, evals_end


def _heightfield_nearest_cell_bvh(
    hf: HeightFieldGeometrySpec,
    hf_bvh: PackedBVH,
    cell_coords: Array,
    p_loc: Array,
    stack_capacity: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Fused Level-2 BVH nearest-cell traversal over solid heightfield cells.

    Returns ``(signed_distance, closest_point_loc, normal_loc, stack_overflow, visits, evals)``.
    """
    dtype = p_loc.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    zero_i = jnp.int32(0)
    one_i = jnp.int32(1)
    stack_cap_i = jnp.int32(stack_capacity)
    node_count_i = jnp.int32(hf_bvh.node_count)
    stack0 = jnp.full((stack_capacity,), -1, dtype=jnp.int32).at[0].set(zero_i)

    def cond(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> Array:
        _, sz, _, _, _, _, overflow, visits, _ = carry
        return (sz > zero_i) & (~overflow) & (visits < node_count_i)

    def body(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
        stk, sz, best_d2, best_cp, best_fn, in_slab, overflow, visits, evals = carry
        sz_pop = sz - one_i
        node = stk[sz_pop]
        safe_node = jnp.maximum(node, zero_i)
        d2_node = aabb_dist2(
            p_loc,
            hf_bvh.bbox_min[safe_node].astype(dtype),
            hf_bvh.bbox_max[safe_node].astype(dtype),
        )
        visit = d2_node <= best_d2
        leaf = hf_bvh.leaf_id[safe_node]
        is_leaf = visit & (leaf >= zero_i)
        safe_leaf = jnp.maximum(leaf, zero_i)
        items = hf_bvh.leaf_items[safe_leaf]

        def eval_slot(
            slot: int, state: tuple[Array, Array, Array, Array, Array]
        ) -> tuple[Array, Array, Array, Array, Array]:
            cur_d2, cur_cp, cur_fn, cur_in, cur_evals = state
            raw_it = items[slot]
            safe_it = jnp.maximum(raw_it, zero_i)
            it_d2_lb = aabb_dist2(
                p_loc,
                hf_bvh.item_bbox_min[safe_it].astype(dtype),
                hf_bvh.item_bbox_max[safe_it].astype(dtype),
            )
            do_cell = is_leaf & (raw_it >= zero_i) & (it_d2_lb <= cur_d2)
            rr = cell_coords[safe_it, 0]
            cc = cell_coords[safe_it, 1]
            cp, cell_d2, fn, cell_in = _heightfield_cell_closest_point(
                hf, rr, cc, p_loc, dtype
            )
            better = do_cell & (cell_d2 < cur_d2)
            return (
                jnp.where(better, cell_d2, cur_d2),
                jnp.where(better, cp, cur_cp),
                jnp.where(better, fn, cur_fn),
                cur_in | (do_cell & cell_in),
                cur_evals + do_cell.astype(jnp.int32),
            )

        best_d2_n, best_cp_n, best_fn_n, in_slab_n, evals_n = jax.lax.fori_loop(
            0,
            hf_bvh.leaf_size,
            eval_slot,
            (best_d2, best_cp, best_fn, in_slab, evals),
        )

        is_internal = visit & (leaf < zero_i)
        lc = hf_bvh.left[safe_node]
        rc = hf_bvh.right[safe_node]
        safe_lc = jnp.maximum(lc, zero_i)
        safe_rc = jnp.maximum(rc, zero_i)
        d2_l = aabb_dist2(
            p_loc,
            hf_bvh.bbox_min[safe_lc].astype(dtype),
            hf_bvh.bbox_max[safe_lc].astype(dtype),
        )
        d2_r = aabb_dist2(
            p_loc,
            hf_bvh.bbox_min[safe_rc].astype(dtype),
            hf_bvh.bbox_max[safe_rc].astype(dtype),
        )
        push_l = is_internal & (lc >= zero_i) & (d2_l <= best_d2_n)
        push_r = is_internal & (rc >= zero_i) & (d2_r <= best_d2_n)
        both = push_l & push_r
        only_l = push_l & (~push_r)
        n_push = push_l.astype(jnp.int32) + push_r.astype(jnp.int32)
        room = (sz_pop + n_push) <= stack_cap_i
        ov_next = overflow | (is_internal & (~room))
        near_c = jnp.where(d2_l <= d2_r, lc, rc)
        far_c = jnp.where(d2_l <= d2_r, rc, lc)
        first_node = jnp.where(both, far_c, jnp.where(only_l, lc, rc))
        p0 = jnp.where((n_push >= one_i) & room, sz_pop, stack_cap_i)
        p1 = jnp.where(both & room, sz_pop + one_i, stack_cap_i)
        stk_next = stk.at[p0].set(first_node, mode="drop").at[p1].set(near_c, mode="drop")
        sz_next = sz_pop + jnp.where(room, n_push, zero_i)
        return (
            stk_next,
            sz_next,
            best_d2_n,
            best_cp_n,
            best_fn_n,
            in_slab_n,
            ov_next,
            visits + one_i,
            evals_n,
        )

    _, sz_end, best_d2, best_cp, best_fn, in_slab, ov_end, visits_end, evals_end = (
        jax.lax.while_loop(
            cond,
            body,
            (
                stack0,
                one_i,
                inf,
                jnp.zeros((3,), dtype=dtype),
                jnp.asarray((0.0, 0.0, 1.0), dtype=dtype),
                jnp.asarray(False, dtype=jnp.bool_),
                jnp.asarray(False, dtype=jnp.bool_),
                zero_i,
                zero_i,
            ),
        )
    )
    mag = jnp.sqrt(jnp.maximum(best_d2, zero))
    sd = jnp.where(in_slab, -mag, mag)
    diff = p_loc - best_cp
    dn = safe_norm(diff)
    out_n = jnp.where(
        dn > jnp.asarray(1.0e-12, dtype=dtype),
        diff / jnp.where(dn > zero, dn, one),
        best_fn,
    )
    n_loc = jnp.where(in_slab, best_fn, out_n)
    return sd, best_cp, n_loc, ov_end | (sz_end > zero_i), visits_end, evals_end


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@final
class SceneRaycastResult(StrictModule):
    """Fail-closed raycast result across ``closest-block``, ``any-hit``, and ``multi-touch``."""

    hit: Array
    distance: Array
    position: Array
    normal: Array
    hit_velocities: Array
    shape_id: Array
    actor_index: Array
    initial_overlap: Array
    touch_valid: Array
    touch_distances: Array
    touch_positions: Array
    touch_normals: Array
    touch_shape_ids: Array
    touch_actor_indices: Array
    touch_count: Array
    overflow: Array
    stack_overflow: Array
    status: Array
    admissibility: AdmissibilityHeader


@final
class SceneSweepResult(StrictModule):
    """Fail-closed convex-core linear sweep result with origin-offset clipping."""

    hit: Array
    distance: Array
    position: Array
    normal: Array
    shape_id: Array
    actor_index: Array
    initial_overlap: Array
    mtd_depth: Array
    touch_valid: Array
    touch_distances: Array
    touch_positions: Array
    touch_normals: Array
    touch_shape_ids: Array
    touch_actor_indices: Array
    touch_count: Array
    overflow: Array
    stack_overflow: Array
    status: Array
    admissibility: AdmissibilityHeader


@final
class SceneOverlapResult(StrictModule):
    """Fail-closed convex-core overlap query result."""

    overlaps: Array
    touch_valid: Array
    touch_shape_ids: Array
    touch_actor_indices: Array
    touch_count: Array
    overflow: Array
    stack_overflow: Array
    status: Array
    admissibility: AdmissibilityHeader


@final
class ScenePointDistanceResult(StrictModule):
    """Closest point, signed/unsigned distance, outward normal, and shape ownership."""

    distance: Array
    signed_distance: Array
    closest_point: Array
    normal: Array
    inside: Array
    shape_id: Array
    actor_index: Array
    valid: Array
    stack_overflow: Array
    status: Array
    admissibility: AdmissibilityHeader


@final
class ScenePenetrationResult(StrictModule):
    """Minimum translation distance (MTD) push-out direction, depth, and refusal status."""

    penetrating: Array
    direction: Array
    depth: Array
    shape_id: Array
    actor_index: Array
    stack_overflow: Array
    unsupported_encountered: Array
    status: Array
    admissibility: AdmissibilityHeader


# ---------------------------------------------------------------------------
# SceneQueryPlan and PreparedSceneQuery
# ---------------------------------------------------------------------------


def _resolve_plan_actors_and_ids(
    items: tuple[SceneShapeEntry, ...], /
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    explicit_actors = [item.actor_index for item in items if item.actor_index is not None]
    next_actor = (max(explicit_actors) + 1) if explicit_actors else 0
    resolved_actors: list[int] = []
    for item in items:
        if item.actor_index is None:
            resolved_actors.append(next_actor)
            next_actor += 1
        else:
            resolved_actors.append(item.actor_index)
    actor_count = max(resolved_actors) + 1

    actor_static_map: dict[int, bool] = {}
    for item, a_idx in zip(items, resolved_actors, strict=True):
        prev = actor_static_map.get(a_idx)
        if prev is not None and prev != item.is_static:
            raise ValueError(
                f"Actor {a_idx} mixes static and dynamic SceneShapeEntry objects."
            )
        actor_static_map[a_idx] = item.is_static

    used_ids = {item.shape_id for item in items if item.shape_id is not None}
    next_id = (max(used_ids) + 1) if used_ids else 0
    resolved_ids: list[int] = []
    for item in items:
        if item.shape_id is None:
            resolved_ids.append(next_id)
            next_id += 1
        else:
            resolved_ids.append(item.shape_id)
    if len(set(resolved_ids)) != len(resolved_ids):
        raise ValueError("SceneShapeEntry shape_id values must be unique.")
    return actor_count, tuple(resolved_actors), tuple(resolved_ids)


def _resolve_initial_poses_host(
    initial_poses: ConvertibleToArray | None, actor_count: int, /
) -> np.ndarray:
    if initial_poses is None:
        return np.tile(
            np.asarray((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0), dtype=np.float64),
            (actor_count, 1),
        )
    raw_poses = np.asarray(initial_poses, dtype=np.float64)
    if raw_poses.shape != (actor_count, 7):
        raise ValueError(
            f"initial_poses must have shape ({actor_count}, 7); got {raw_poses.shape}."
        )
    return np.stack(
        [
            _validate_pose_host(raw_poses[i], f"initial_poses[{i}]")
            for i in range(actor_count)
        ],
        axis=0,
    )


@final
class SceneQueryPlan(StrictModule, NonTrainableState):
    """Immutable host specification of a multi-shape queryable scene."""

    shapes: tuple[SceneShapeEntry, ...]
    initial_poses: Array
    max_touches: int = eqx.field(static=True)
    traversal_stack_capacity: int = eqx.field(static=True)
    bvh_leaf_size: int = eqx.field(static=True)
    max_sweep_iterations: int = eqx.field(static=True)
    max_sphere_trace_steps: int = eqx.field(static=True)
    hit_tolerance: float = eqx.field(static=True)
    inside_parity_guard: bool = eqx.field(static=True)
    gjk_policy: GJKPolicy
    epa_policy: EPAPolicy
    actor_count: int = eqx.field(static=True)
    resolved_actor_indices: tuple[int, ...] = eqx.field(static=True)
    resolved_shape_ids: tuple[int, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        shapes: Sequence[SceneShapeEntry],
        /,
        *,
        initial_poses: ConvertibleToArray | None = None,
        max_touches: int = 8,
        traversal_stack_capacity: int = 64,
        bvh_leaf_size: int = 4,
        max_sweep_iterations: int = 64,
        max_sphere_trace_steps: int = 128,
        hit_tolerance: float = 1.0e-7,
        inside_parity_guard: bool = False,
        gjk_policy: GJKPolicy = GJKPolicy(),
        epa_policy: EPAPolicy = EPAPolicy(),
        dtype: DTypeLike = jnp.float64,
    ) -> None:
        items = tuple(shapes)
        if not items or any(not isinstance(item, SceneShapeEntry) for item in items):
            raise ValueError(
                "SceneQueryPlan requires a nonempty sequence of SceneShapeEntry."
            )
        if not isinstance(inside_parity_guard, bool):
            raise TypeError("inside_parity_guard must be a bool.")
        mt = positive_integer(max_touches, "max_touches")
        stack_cap = positive_integer(traversal_stack_capacity, "traversal_stack_capacity")
        leaf_sz = positive_integer(bvh_leaf_size, "bvh_leaf_size")
        sweep_it = positive_integer(max_sweep_iterations, "max_sweep_iterations")
        trace_steps = positive_integer(max_sphere_trace_steps, "max_sphere_trace_steps")
        h_tol = positive_finite_float(hit_tolerance, "hit_tolerance")
        actor_count, resolved_actors, resolved_ids = _resolve_plan_actors_and_ids(items)
        poses_host = _resolve_initial_poses_host(initial_poses, actor_count)
        dt = jnp.dtype(dtype)

        self.shapes = items
        self.initial_poses = jnp.asarray(poses_host, dtype=dt)
        self.max_touches = mt
        self.traversal_stack_capacity = stack_cap
        self.bvh_leaf_size = leaf_sz
        self.max_sweep_iterations = sweep_it
        self.max_sphere_trace_steps = trace_steps
        self.hit_tolerance = h_tol
        self.inside_parity_guard = inside_parity_guard
        self.gjk_policy = gjk_policy
        self.epa_policy = epa_policy
        self.actor_count = actor_count
        self.resolved_actor_indices = resolved_actors
        self.resolved_shape_ids = resolved_ids
        payload: dict[str, object] = {
            "kind": "scene-query-plan",
            "entries": [item.entry_id for item in items],
            "actors": list(resolved_actors),
            "shape_ids": list(resolved_ids),
            "initial_poses": array_tree_fingerprint(poses_host),
            "max_touches": mt,
            "traversal_stack_capacity": stack_cap,
            "bvh_leaf_size": leaf_sz,
            "max_sweep_iterations": sweep_it,
            "max_sphere_trace_steps": trace_steps,
            "hit_tolerance": h_tol,
            "gjk_policy": gjk_policy.policy_id,
            "epa_policy": epa_policy.policy_id,
        }
        if inside_parity_guard:
            payload["inside_parity_guard"] = True
        self.plan_id = canonical_fingerprint(payload)

    def prepare(self) -> PreparedSceneQuery:
        """Build static, dynamic, and compound actor-local PackedBVH hierarchies."""
        return prepare_scene_query(self)


type _TouchBuffer = tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]


def _touch_buffer_init(max_touches: int, dtype: jnp.dtype, /) -> _TouchBuffer:
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    return (
        jnp.zeros((max_touches,), dtype=jnp.bool_),
        jnp.full((max_touches,), inf, dtype=dtype),
        jnp.zeros((max_touches, 3), dtype=dtype),
        jnp.zeros((max_touches, 3), dtype=dtype),
        jnp.full((max_touches,), -1, dtype=jnp.int32),
        jnp.full((max_touches,), -1, dtype=jnp.int32),
        jnp.zeros((max_touches,), dtype=jnp.bool_),
        jnp.zeros((max_touches,), dtype=dtype),
        jnp.int32(0),
    )


def _touch_buffer_insert(
    buf: _TouchBuffer,
    hit: Array,
    dist: Array,
    pos: Array,
    norm: Array,
    sid: Array,
    aid: Array,
    iov: Array,
    mtd: Array,
    mode: SceneQueryMode,
    /,
) -> _TouchBuffer:
    t_val, t_dist, t_pos, t_norm, t_sid, t_aid, t_iov, t_mtd, t_cnt = buf
    dtype = t_dist.dtype
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    next_cnt = t_cnt + hit.astype(jnp.int32)
    match mode:
        case "closest-block" | "any-hit":
            better = hit & (
                (~t_val[0])
                | (dist < t_dist[0])
                | ((dist == t_dist[0]) & (sid < t_sid[0]))
            )
            return (
                t_val.at[0].set(jnp.where(better, hit, t_val[0])),
                t_dist.at[0].set(jnp.where(better, dist, t_dist[0])),
                t_pos.at[0].set(jnp.where(better, pos, t_pos[0])),
                t_norm.at[0].set(jnp.where(better, norm, t_norm[0])),
                t_sid.at[0].set(jnp.where(better, sid, t_sid[0])),
                t_aid.at[0].set(jnp.where(better, aid, t_aid[0])),
                t_iov.at[0].set(jnp.where(better, iov, t_iov[0])),
                t_mtd.at[0].set(jnp.where(better, mtd, t_mtd[0])),
                next_cnt,
            )
        case "multi-touch":
            mt = t_val.shape[0]
            all_val = jnp.concatenate((t_val, hit[None]), axis=0)
            all_dist = jnp.concatenate((t_dist, dist[None]), axis=0)
            all_pos = jnp.concatenate((t_pos, pos[None, :]), axis=0)
            all_norm = jnp.concatenate((t_norm, norm[None, :]), axis=0)
            all_sid = jnp.concatenate((t_sid, sid[None]), axis=0)
            all_aid = jnp.concatenate((t_aid, aid[None]), axis=0)
            all_iov = jnp.concatenate((t_iov, iov[None]), axis=0)
            all_mtd = jnp.concatenate((t_mtd, mtd[None]), axis=0)
            sort_dist = jnp.where(all_val, all_dist, inf)
            sort_sid = jnp.where(all_val, all_sid, jnp.int32(0x7FFFFFFF))
            order = jnp.lexsort((sort_sid, sort_dist))[:mt].astype(jnp.int32)
            return (
                all_val[order],
                all_dist[order],
                all_pos[order],
                all_norm[order],
                all_sid[order],
                all_aid[order],
                all_iov[order],
                all_mtd[order],
                next_cnt,
            )
        case _ as unreachable:
            assert_never(unreachable)


def _touch_buffer_finalize(
    buf: _TouchBuffer,
    input_ok: Array,
    stack_ov: Array,
    nonconverged: Array,
    mode: SceneQueryMode,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]:
    t_val, t_dist, t_pos, t_norm, t_sid, t_aid, t_iov, t_mtd, t_cnt = buf
    dtype = t_dist.dtype
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    mt = t_val.shape[0]
    slots = jnp.arange(mt, dtype=jnp.int32)
    fail = (~input_ok) | stack_ov | nonconverged
    actual_count = jnp.where(fail, jnp.int32(0), t_cnt)
    match mode:
        case "closest-block" | "any-hit":
            touch_ov = jnp.asarray(False, dtype=jnp.bool_)
            keep = t_val & (~fail) & (slots == jnp.int32(0))
        case "multi-touch":
            touch_ov = (~fail) & (actual_count > jnp.int32(mt))
            keep = t_val & (~fail) & (~touch_ov)
        case _ as unreachable:
            assert_never(unreachable)

    o_dist = jnp.where(keep, t_dist, inf)
    o_pos = jnp.where(keep[:, None], t_pos, zero)
    o_norm = jnp.where(keep[:, None], t_norm, zero)
    o_sid = jnp.where(keep, t_sid, jnp.int32(-1))
    o_aid = jnp.where(keep, t_aid, jnp.int32(-1))
    o_iov = jnp.where(keep, t_iov, jnp.asarray(False, dtype=jnp.bool_))
    o_mtd = jnp.where(keep, t_mtd, zero)
    has_hit = keep[0]
    status = jnp.where(
        ~input_ok,
        jnp.asarray(SceneQueryStatus.INVALID_INPUT.value, dtype=jnp.int32),
        jnp.where(
            stack_ov,
            jnp.asarray(SceneQueryStatus.STACK_OVERFLOW.value, dtype=jnp.int32),
            jnp.where(
                nonconverged,
                jnp.asarray(SceneQueryStatus.NONCONVERGED.value, dtype=jnp.int32),
                jnp.where(
                    touch_ov,
                    jnp.asarray(SceneQueryStatus.TOUCH_OVERFLOW.value, dtype=jnp.int32),
                    jnp.where(
                        has_hit,
                        jnp.asarray(SceneQueryStatus.HIT.value, dtype=jnp.int32),
                        jnp.asarray(SceneQueryStatus.MISS.value, dtype=jnp.int32),
                    ),
                ),
            ),
        ),
    )
    return (
        has_hit,
        o_dist[0],
        o_pos[0],
        o_norm[0],
        o_sid[0],
        o_aid[0],
        o_iov[0],
        keep,
        o_dist,
        o_pos,
        o_norm,
        o_sid,
        o_aid,
        actual_count,
        touch_ov,
        o_mtd[0],
        status,
    )


def _apply_inside_parity_guard(
    t_val: Array,
    t_dist: Array,
    t_pos: Array,
    t_norm: Array,
    t_sid: Array,
    t_aid: Array,
    t_iov: Array,
    t_cnt: Array,
    touch_ov: Array,
    fail: Array,
    actor_count: int,
    hit_tolerance: float,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Track per-actor parity on sorted multi-touch hits and deduplicate abutting walls."""
    dtype = t_dist.dtype
    mt = t_val.shape[0]
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    tol = jnp.asarray(hit_tolerance, dtype=dtype)
    parallel_cos = jnp.asarray(1.0 - 1.0e-3, dtype=dtype)
    zero_i = jnp.int32(0)
    neg_i = jnp.int32(-1)
    last_slot = jnp.int32(mt - 1)

    init_state = (
        jnp.zeros((mt,), dtype=jnp.bool_),
        jnp.full((mt,), inf, dtype=dtype),
        jnp.zeros((mt, 3), dtype=dtype),
        jnp.zeros((mt, 3), dtype=dtype),
        jnp.full((mt,), neg_i, dtype=jnp.int32),
        jnp.full((mt,), neg_i, dtype=jnp.int32),
        jnp.zeros((mt,), dtype=jnp.bool_),
        jnp.zeros((actor_count,), dtype=jnp.bool_),
        jnp.asarray(-jnp.inf, dtype=dtype),
        jnp.zeros((3,), dtype=dtype),
        neg_i,
        zero_i,
    )

    def body(k: Array, state: tuple[Array, ...]) -> tuple[Array, ...]:
        (
            ov,
            od,
            op,
            on,
            osid,
            oaid,
            oiov,
            parity,
            prev_d,
            prev_n,
            prev_a,
            out_cnt,
        ) = state
        valid_k = t_val[k]
        d_k = t_dist[k]
        p_k = t_pos[k]
        n_k = t_norm[k]
        sid_k = t_sid[k]
        aid_k = t_aid[k]
        iov_k = t_iov[k]

        safe_aid = jnp.maximum(aid_k, zero_i)
        toggle = valid_k & (aid_k >= zero_i)
        parity = parity.at[safe_aid].set(
            jnp.where(toggle, ~parity[safe_aid], parity[safe_aid])
        )
        band = tol * jnp.maximum(one, jnp.abs(d_k))
        coincident = valid_k & (out_cnt > zero_i) & (jnp.abs(d_k - prev_d) <= band)
        same_actor = coincident & (aid_k == prev_a)
        parallel_wall = coincident & (jnp.abs(jnp.dot(n_k, prev_n)) >= parallel_cos)
        emit = valid_k & (~(same_actor | parallel_wall))

        slot = jnp.minimum(out_cnt, last_slot)
        ov = ov.at[slot].set(jnp.where(emit, valid_k, ov[slot]))
        od = od.at[slot].set(jnp.where(emit, d_k, od[slot]))
        op = op.at[slot].set(jnp.where(emit, p_k, op[slot]))
        on = on.at[slot].set(jnp.where(emit, n_k, on[slot]))
        osid = osid.at[slot].set(jnp.where(emit, sid_k, osid[slot]))
        oaid = oaid.at[slot].set(jnp.where(emit, aid_k, oaid[slot]))
        oiov = oiov.at[slot].set(jnp.where(emit, iov_k, oiov[slot]))
        next_prev_d = jnp.where(emit, d_k, prev_d)
        next_prev_n = jnp.where(emit, n_k, prev_n)
        next_prev_a = jnp.where(emit, aid_k, prev_a)
        next_cnt = out_cnt + emit.astype(jnp.int32)
        return (
            ov,
            od,
            op,
            on,
            osid,
            oaid,
            oiov,
            parity,
            next_prev_d,
            next_prev_n,
            next_prev_a,
            next_cnt,
        )

    out = jax.lax.fori_loop(0, mt, body, init_state)
    ov, od, op, on, osid, oaid, oiov = out[:7]
    out_cnt = out[11]
    keep_raw = fail | touch_ov
    return (
        jnp.where(keep_raw, t_val, ov),
        jnp.where(keep_raw, t_dist, od),
        jnp.where(keep_raw, t_pos, op),
        jnp.where(keep_raw, t_norm, on),
        jnp.where(keep_raw, t_sid, osid),
        jnp.where(keep_raw, t_aid, oaid),
        jnp.where(keep_raw, t_iov, oiov),
        jnp.where(keep_raw, t_cnt, out_cnt),
    )


def _query_admissibility(
    status: Array,
    finite: Array,
    overflow: Array,
    stack_overflow: Array,
    unsupported: Array,
    nonconverged: Array,
    owner: str,
    evidence_id: str,
    dtype: jnp.dtype,
    /,
) -> AdmissibilityHeader:
    ok = (
        (status == jnp.int32(int(SceneQueryStatus.HIT)))
        | (status == jnp.int32(int(SceneQueryStatus.MISS)))
    ) & finite
    reasons = (
        reason_bits_where(finite, AdmissibilityReason.NONFINITE)
        | reason_bits_where(~overflow, _REASON_TOUCH_OVERFLOW)
        | reason_bits_where(~stack_overflow, _REASON_STACK_OVERFLOW)
        | reason_bits_where(~unsupported, _REASON_UNSUPPORTED_SHAPE)
        | reason_bits_where(~nonconverged, _REASON_NONCONVERGED)
    )
    margin = jnp.where(
        ok,
        jnp.asarray(1.0, dtype=dtype),
        jnp.where(
            finite, jnp.asarray(-1.0, dtype=dtype), jnp.asarray(-jnp.inf, dtype=dtype)
        ),
    )
    return AdmissibilityHeader(margin, reasons, owner, evidence_id)


def _compute_actor_world_aabbs(
    shapes: tuple[SceneShapeEntry, ...],
    actor_shapes: tuple[tuple[int, ...], ...],
    actor_indices: tuple[int, ...],
    poses: Array,
    /,
) -> tuple[Array, Array]:
    dtype = poses.dtype
    mins: list[Array] = []
    maxs: list[Array] = []
    for a_idx in actor_indices:
        a_pos, a_rot = _pose_to_pos_rot(poses[a_idx])
        s_mins: list[Array] = []
        s_maxs: list[Array] = []
        for s_idx in actor_shapes[a_idx]:
            lo, hi = _shape_world_aabb(shapes[s_idx], a_pos, a_rot)
            s_mins.append(lo)
            s_maxs.append(hi)
        mins.append(jnp.min(jnp.stack(s_mins, axis=0), axis=0))
        maxs.append(jnp.max(jnp.stack(s_maxs, axis=0), axis=0))
    return jnp.stack(mins, axis=0).astype(dtype), jnp.stack(maxs, axis=0).astype(dtype)


def _reconstruct_packed_core(
    pack: ConvexCorePack,
    template: ConvexCoreParameters,
    pack_idx: Array,
    dtype: jnp.dtype,
    /,
) -> ConvexCoreParameters:
    """Slice dynamic leaves for ``pack_idx`` into a static-kind ``ConvexCoreParameters``."""
    he = pack.half_extents[pack_idx].astype(dtype)
    margin = pack.margins[pack_idx].astype(dtype)
    if template.kind == "polytope":
        v_off = pack.vertex_offsets[pack_idx]
        v_cnt = pack.vertex_counts[pack_idx]
        v_rel = jnp.arange(pack.max_vertices_per_polytope, dtype=jnp.int32)
        v_last = jnp.int32(pack.vertex_pool.shape[0] - 1)
        v_idx = jnp.minimum(jnp.where(v_rel < v_cnt, v_off + v_rel, v_off), v_last)
        verts = pack.vertex_pool[v_idx].astype(dtype)
        f_off = pack.face_offsets[pack_idx]
        f_cnt = pack.face_counts[pack_idx]
        f_rel = jnp.arange(pack.max_faces_per_polytope, dtype=jnp.int32)
        f_last = jnp.int32(pack.face_pool.shape[0] - 1)
        f_idx = jnp.minimum(f_off + f_rel, f_last)
        raw_faces = pack.face_pool[f_idx]
        faces = jnp.where((f_rel < f_cnt)[:, None], raw_faces, jnp.int32(0))
        return eqx.tree_at(
            lambda c: (c.half_extents, c.margin, c.vertices, c.faces),
            template,
            (he, margin, verts, faces),
        )
    return eqx.tree_at(
        lambda c: (c.half_extents, c.margin),
        template,
        (he, margin),
    )


def _raycast_convex_core_kernel(
    core: ConvexCoreParameters,
    w_pos: Array,
    w_rot: Array,
    origin: Array,
    unit_dir: Array,
    max_distance: Array,
    gjk_policy: GJKPolicy,
    epa_policy: EPAPolicy,
    max_sweep_iterations: int,
    hit_tolerance: float,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    dtype = origin.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    box = convex_core_aabb(core, w_pos, w_rot).astype(dtype)
    aabb_hit, t_near, t_far, offset = _origin_offset_clip(
        origin,
        unit_dir,
        max_distance,
        jnp.zeros((3,), dtype=dtype),
        jnp.zeros((3,), dtype=dtype),
        box[0],
        box[1],
    )
    rel_o = (origin - w_pos) + offset * unit_dir
    seg_len = jnp.maximum(t_far - offset, zero)
    ray_pt = ConvexCoreParameters.point(0.0, dtype=dtype)
    sw = gjk_raycast_sweep(
        ray_pt,
        rel_o,
        jnp.eye(3, dtype=dtype),
        seg_len * unit_dir,
        core,
        jnp.zeros((3,), dtype=dtype),
        w_rot,
        gjk_policy=gjk_policy,
        epa_policy=epa_policy,
        max_sweep_iterations=max_sweep_iterations,
        contact_tolerance=hit_tolerance,
    )
    nonconv = aabb_hit & (~sw.admissibility.eligible)
    is_init_ov = aabb_hit & (~nonconv) & (t_near <= zero) & sw.initial_overlap
    dist = jnp.where(is_init_ov, zero, offset + sw.toi * seg_len)
    hit = aabb_hit & (~nonconv) & sw.hit & (dist <= max_distance)
    hit_pos = origin + jnp.where(hit, dist, zero) * unit_dir
    raw_out_n = -sw.normal
    p_hit_loc = w_rot.T @ (hit_pos - w_pos)
    _, _, c_n, _ = _closest_point_core_batch(core, p_hit_loc[None, :])
    surf_n = w_rot @ c_n[0].astype(dtype)
    out_n = jnp.where(
        safe_norm(raw_out_n) > jnp.asarray(1.0e-8, dtype=dtype),
        raw_out_n,
        surf_n,
    )
    return hit, jnp.where(hit, dist, inf), hit_pos, out_n, is_init_ov, nonconv


def _sweep_convex_core_kernel(
    target: ConvexCoreParameters,
    w_pos: Array,
    w_rot: Array,
    eff_core: ConvexCoreParameters,
    start_pos: Array,
    start_rot: Array,
    unit_dir: Array,
    max_distance: Array,
    core_c0: Array,
    core_ext: Array,
    compute_mtd: bool,
    gjk_policy: GJKPolicy,
    epa_policy: EPAPolicy,
    max_sweep_iterations: int,
    hit_tolerance: float,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    dtype = start_pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    t_box = convex_core_aabb(target, w_pos, w_rot).astype(dtype)
    aabb_hit, t_near, t_far, offset = _origin_offset_clip(
        start_pos, unit_dir, max_distance, core_c0, core_ext, t_box[0], t_box[1]
    )
    rel_start = (start_pos - w_pos) + offset * unit_dir
    seg_len = jnp.maximum(t_far - offset, zero)
    sw = gjk_raycast_sweep(
        eff_core,
        rel_start,
        start_rot,
        seg_len * unit_dir,
        target,
        jnp.zeros((3,), dtype=dtype),
        w_rot,
        gjk_policy=gjk_policy,
        epa_policy=epa_policy,
        max_sweep_iterations=max_sweep_iterations,
        contact_tolerance=hit_tolerance,
    )
    nonconv = aabb_hit & (~sw.admissibility.eligible)
    init_ov = aabb_hit & (~nonconv) & (t_near <= zero) & sw.initial_overlap
    dist = jnp.where(init_ov, zero, offset + sw.toi * seg_len)
    hit = aabb_hit & (~nonconv) & sw.hit & (dist <= max_distance)
    raw_out_n = -sw.normal
    hit_pos = sw.witness_b + w_pos
    p_hit_loc = w_rot.T @ (hit_pos - w_pos)
    _, _, c_n, _ = _closest_point_core_batch(target, p_hit_loc[None, :])
    surf_n = w_rot @ c_n[0].astype(dtype)
    out_n = jnp.where(
        safe_norm(raw_out_n) > jnp.asarray(1.0e-8, dtype=dtype),
        raw_out_n,
        surf_n,
    )
    mtd_depth = zero
    if compute_mtd:
        prox = convex_core_proximity(
            eff_core,
            start_pos - w_pos,
            start_rot,
            target,
            jnp.zeros((3,), dtype=dtype),
            w_rot,
            gjk_policy=gjk_policy,
            epa_policy=epa_policy,
        )
        nonconv = nonconv | (init_ov & (~prox.admissibility.eligible))
        mtd_depth = jnp.where(
            init_ov & (~nonconv), jnp.maximum(-prox.signed_distance, zero), zero
        )
        out_n = jnp.where(init_ov, -prox.normal, out_n)
        hit_pos = jnp.where(init_ov, prox.witness_b + w_pos, hit_pos)
    hit = hit & (~nonconv)
    return hit, jnp.where(hit, dist, inf), hit_pos, out_n, init_ov, mtd_depth, nonconv


def _overlap_convex_core_kernel(
    target: ConvexCoreParameters,
    w_pos: Array,
    w_rot: Array,
    query_core: ConvexCoreParameters,
    q_pos: Array,
    q_rot: Array,
    gjk_policy: GJKPolicy,
    epa_policy: EPAPolicy,
    /,
) -> tuple[Array, Array]:
    dtype = q_pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    prox = convex_core_proximity(
        query_core,
        q_pos - w_pos,
        q_rot,
        target,
        jnp.zeros((3,), dtype=dtype),
        w_rot,
        gjk_policy=gjk_policy,
        epa_policy=epa_policy,
    )
    nonconv = ~prox.admissibility.eligible
    return (prox.signed_distance <= zero) & (~nonconv), nonconv


def _point_distance_convex_core_kernel(
    core: ConvexCoreParameters,
    w_pos: Array,
    w_rot: Array,
    point: Array,
    /,
) -> tuple[Array, Array, Array]:
    dtype = point.dtype
    p_loc = w_rot.T @ (point - w_pos)
    c_pt, c_sd, c_n, _ = _closest_point_core_batch(core, p_loc[None, :])
    margin = core.margin.astype(dtype)
    pt_l = c_pt[0].astype(dtype) + margin * c_n[0].astype(dtype)
    sd = c_sd[0].astype(dtype) - margin
    n_l = c_n[0].astype(dtype)
    return sd, w_pos + w_rot @ pt_l, w_rot @ n_l


def _penetration_convex_core_kernel(
    target: ConvexCoreParameters,
    w_pos: Array,
    w_rot: Array,
    query_core: ConvexCoreParameters,
    q_pos: Array,
    q_rot: Array,
    gjk_policy: GJKPolicy,
    epa_policy: EPAPolicy,
    /,
) -> tuple[Array, Array, Array, Array]:
    dtype = q_pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    z3 = jnp.zeros((3,), dtype=dtype)
    prox = convex_core_proximity(
        query_core,
        q_pos - w_pos,
        q_rot,
        target,
        jnp.zeros((3,), dtype=dtype),
        w_rot,
        gjk_policy=gjk_policy,
        epa_policy=epa_policy,
    )
    nonconv = ~prox.admissibility.eligible
    pen = (prox.signed_distance < zero) & (~nonconv)
    depth = jnp.where(pen, -prox.signed_distance, zero)
    push_dir = jnp.where(pen, -prox.normal, z3)
    return pen, push_dir, depth, nonconv


def _sweep_triangle_mesh_single(
    mesh: PreparedTriangleRayQuery,
    w_pos: Array,
    w_rot: Array,
    eff_core: ConvexCoreParameters,
    start_pos: Array,
    start_rot: Array,
    unit_dir: Array,
    max_distance: Array,
    stack_cap: int,
    gjk_policy: GJKPolicy,
    max_sweep_iterations: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    dtype = start_pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    false = jnp.asarray(False, dtype=jnp.bool_)
    s_loc = w_rot.T @ (start_pos - w_pos)
    r_loc = w_rot.T @ start_rot
    d_loc = w_rot.T @ unit_dir
    q_box = convex_core_aabb(eff_core, jnp.zeros((3,), dtype=dtype), r_loc).astype(dtype)
    lc0 = jnp.asarray(0.5, dtype=dtype) * (q_box[0] + q_box[1])
    lext = jnp.asarray(0.5, dtype=dtype) * (q_box[1] - q_box[0])
    cand_tris, cand_tn, n_cand, t_ov, _ = _bvh_collect_ray_candidates(
        mesh.bvh, s_loc + lc0, d_loc, max_distance, stack_cap, expand_ext=lext
    )
    tris = mesh.reference_geometry.triangle_vertices.astype(dtype)

    def cond(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> Array:
        k, _, _, _, _, _, _ = carry
        return (k < n_cand) & (~t_ov)

    def body(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        k, b_hit, b_d, b_p, b_n, b_iov, b_nc = carry
        idx = jnp.maximum(cand_tris[k], jnp.int32(0))
        skip = b_hit & (cand_tn[k] > b_d)
        th, td, tp, tn, tiov, tnc = jax.lax.cond(
            skip,
            lambda _: (
                false,
                inf,
                jnp.zeros((3,), dtype=dtype),
                jnp.zeros((3,), dtype=dtype),
                false,
                false,
            ),
            lambda _: _sweep_core_vs_triangle(
                eff_core,
                s_loc,
                r_loc,
                d_loc,
                max_distance,
                lc0,
                lext,
                tris[idx, 0],
                tris[idx, 1],
                tris[idx, 2],
                gjk_policy,
                max_sweep_iterations,
            ),
            None,
        )
        better = th & ((~b_hit) | (td < b_d))
        return (
            k + jnp.int32(1),
            b_hit | th,
            jnp.where(better, td, b_d),
            jnp.where(better, tp, b_p),
            jnp.where(better, tn, b_n),
            jnp.where(better, tiov, b_iov),
            b_nc | tnc,
        )

    _, hit, dist, p_l, n_l, iov, nc = jax.lax.while_loop(
        cond,
        body,
        (
            jnp.int32(0),
            false,
            inf,
            jnp.zeros((3,), dtype=dtype),
            jnp.zeros((3,), dtype=dtype),
            false,
            false,
        ),
    )
    ok = hit & (~t_ov) & (~nc)
    return (
        ok,
        jnp.where(ok, dist, inf),
        w_pos + w_rot @ p_l,
        w_rot @ n_l,
        iov,
        zero,
        t_ov,
        nc,
    )


def _sweep_heightfield_single(
    hf: HeightFieldGeometrySpec,
    hf_bvh: PackedBVH | None,
    cell_coords: Array | None,
    w_pos: Array,
    w_rot: Array,
    eff_core: ConvexCoreParameters,
    start_pos: Array,
    start_rot: Array,
    unit_dir: Array,
    max_distance: Array,
    stack_cap: int,
    gjk_policy: GJKPolicy,
    max_sweep_iterations: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    dtype = start_pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    false = jnp.asarray(False, dtype=jnp.bool_)
    if hf_bvh is None or cell_coords is None:
        z3 = jnp.zeros((3,), dtype=dtype)
        return false, inf, z3, z3, false, zero, false, false

    s_loc = w_rot.T @ (start_pos - w_pos)
    r_loc = w_rot.T @ start_rot
    d_loc = w_rot.T @ unit_dir
    q_box = convex_core_aabb(eff_core, jnp.zeros((3,), dtype=dtype), r_loc).astype(dtype)
    lc0 = jnp.asarray(0.5, dtype=dtype) * (q_box[0] + q_box[1])
    lext = jnp.asarray(0.5, dtype=dtype) * (q_box[1] - q_box[0])
    cand_cells, cand_tn, n_cand, c_ov, _ = _bvh_collect_ray_candidates(
        hf_bvh, s_loc + lc0, d_loc, max_distance, stack_cap, expand_ext=lext
    )

    def cond(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> Array:
        k, _, _, _, _, _, _ = carry
        return (k < n_cand) & (~c_ov)

    def body(
        carry: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        k, b_hit, b_d, b_p, b_n, b_iov, b_nc = carry
        c_idx = jnp.maximum(cand_cells[k], jnp.int32(0))
        rr = cell_coords[c_idx, 0]
        cc = cell_coords[c_idx, 1]
        skip = b_hit & (cand_tn[k] > b_d)

        def eval_cell(_: None) -> tuple[Array, Array, Array, Array, Array, Array]:
            v00, v10, v11, v01 = _heightfield_cell_triangles(hf, rr, cc, dtype)
            h0, d0, p0, n0, ov0, nc0 = _sweep_core_vs_triangle(
                eff_core,
                s_loc,
                r_loc,
                d_loc,
                max_distance,
                lc0,
                lext,
                v00,
                v10,
                v11,
                gjk_policy,
                max_sweep_iterations,
            )
            h1, d1, p1, n1, ov1, nc1 = _sweep_core_vs_triangle(
                eff_core,
                s_loc,
                r_loc,
                d_loc,
                max_distance,
                lc0,
                lext,
                v00,
                v11,
                v01,
                gjk_policy,
                max_sweep_iterations,
            )
            pick0 = h0 & ((~h1) | (d0 <= d1))
            return (
                h0 | h1,
                jnp.where(pick0, d0, d1),
                jnp.where(pick0, p0, p1),
                jnp.where(pick0, n0, n1),
                jnp.where(pick0, ov0, ov1),
                nc0 | nc1,
            )

        ch, cd, cp, cn, ciov, cnc = jax.lax.cond(
            skip,
            lambda _: (
                false,
                inf,
                jnp.zeros((3,), dtype=dtype),
                jnp.zeros((3,), dtype=dtype),
                false,
                false,
            ),
            eval_cell,
            None,
        )
        better = ch & ((~b_hit) | (cd < b_d))
        return (
            k + jnp.int32(1),
            b_hit | ch,
            jnp.where(better, cd, b_d),
            jnp.where(better, cp, b_p),
            jnp.where(better, cn, b_n),
            jnp.where(better, ciov, b_iov),
            b_nc | cnc,
        )

    _, hit, dist, p_l, n_l, iov, nc = jax.lax.while_loop(
        cond,
        body,
        (
            jnp.int32(0),
            false,
            inf,
            jnp.zeros((3,), dtype=dtype),
            jnp.zeros((3,), dtype=dtype),
            false,
            false,
        ),
    )
    ok = hit & (~c_ov) & (~nc)
    return (
        ok,
        jnp.where(ok, dist, inf),
        w_pos + w_rot @ p_l,
        w_rot @ n_l,
        iov,
        zero,
        c_ov,
        nc,
    )


def _sweep_subgrid_sdf_single(
    sdf: PreparedQuantizedSubgridSDF,
    w_pos: Array,
    w_rot: Array,
    eff_core: ConvexCoreParameters,
    start_pos: Array,
    start_rot: Array,
    unit_dir: Array,
    max_distance: Array,
    compute_mtd: bool,
    max_sphere_trace_steps: int,
    hit_tolerance: float,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    dtype = start_pos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    false = jnp.asarray(False, dtype=jnp.bool_)
    s_loc = w_rot.T @ (start_pos - w_pos)
    r_loc = w_rot.T @ start_rot
    d_loc = w_rot.T @ unit_dir
    q_box = convex_core_aabb(eff_core, jnp.zeros((3,), dtype=dtype), r_loc).astype(dtype)
    lc0 = jnp.asarray(0.5, dtype=dtype) * (q_box[0] + q_box[1])
    lext = jnp.asarray(0.5, dtype=dtype) * (q_box[1] - q_box[0])
    hit, dist, p_l, n_l, iov, nc = _sweep_core_vs_sdf_local(
        sdf,
        eff_core,
        s_loc,
        r_loc,
        d_loc,
        max_distance,
        lc0,
        lext,
        max_sphere_trace_steps,
        hit_tolerance,
    )
    mtd_depth = zero
    if compute_mtd:
        sd0, n_mtd, _ = _sdf_core_min_point_local(sdf, eff_core, s_loc, r_loc)
        mtd_depth = jnp.where(iov, jnp.maximum(-sd0, zero), zero)
        n_l = jnp.where(iov, n_mtd, n_l)
    return hit, dist, w_pos + w_rot @ p_l, w_rot @ n_l, iov, mtd_depth, false, nc


def _overlap_triangle_mesh_single(
    mesh: PreparedTriangleRayQuery,
    w_pos: Array,
    w_rot: Array,
    query_core: ConvexCoreParameters,
    q_pos: Array,
    q_rot: Array,
    stack_cap: int,
    gjk_policy: GJKPolicy,
    /,
) -> tuple[Array, Array, Array]:
    dtype = q_pos.dtype
    false = jnp.asarray(False, dtype=jnp.bool_)
    p_loc = w_rot.T @ (q_pos - w_pos)
    r_loc = w_rot.T @ q_rot
    q_box = convex_core_aabb(query_core, p_loc, r_loc).astype(dtype)
    cand_tris, n_cand, t_ov, _ = _bvh_collect_box_candidates(
        mesh.bvh, q_box[0], q_box[1], stack_cap
    )
    tris = mesh.reference_geometry.triangle_vertices.astype(dtype)
    margin = query_core.margin.astype(dtype)

    def cond(carry: tuple[Array, Array, Array]) -> Array:
        k, found, _ = carry
        return (k < n_cand) & (~found) & (~t_ov)

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        k, found, nc = carry
        idx = jnp.maximum(cand_tris[k], jnp.int32(0))
        d_c, _, _, hit_c, nc_c = _core_vs_triangle_gjk(
            query_core, p_loc, r_loc, tris[idx, 0], tris[idx, 1], tris[idx, 2], gjk_policy
        )
        return k + jnp.int32(1), found | ((~nc_c) & (hit_c | (d_c <= margin))), nc | nc_c

    _, ov, nc = jax.lax.while_loop(cond, body, (jnp.int32(0), false, false))
    return ov & (~t_ov) & (~nc), t_ov, nc


def _overlap_heightfield_single(
    hf: HeightFieldGeometrySpec,
    hf_bvh: PackedBVH | None,
    cell_coords: Array | None,
    w_pos: Array,
    w_rot: Array,
    query_core: ConvexCoreParameters,
    q_pos: Array,
    q_rot: Array,
    stack_cap: int,
    gjk_policy: GJKPolicy,
    /,
) -> tuple[Array, Array, Array]:
    dtype = q_pos.dtype
    false = jnp.asarray(False, dtype=jnp.bool_)
    if hf_bvh is None or cell_coords is None:
        return false, false, false
    p_loc = w_rot.T @ (q_pos - w_pos)
    r_loc = w_rot.T @ q_rot
    q_box = convex_core_aabb(query_core, p_loc, r_loc).astype(dtype)
    cand_cells, n_cand, c_ov, _ = _bvh_collect_box_candidates(
        hf_bvh, q_box[0], q_box[1], stack_cap
    )

    def cond(carry: tuple[Array, Array, Array]) -> Array:
        k, found, _ = carry
        return (k < n_cand) & (~found) & (~c_ov)

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        k, found, nc = carry
        c_idx = jnp.maximum(cand_cells[k], jnp.int32(0))
        rr = cell_coords[c_idx, 0]
        cc = cell_coords[c_idx, 1]
        hit_c, nc_c = _heightfield_cell_overlap_core(
            hf, rr, cc, query_core, p_loc, r_loc, gjk_policy, dtype
        )
        return k + jnp.int32(1), found | ((~nc_c) & hit_c), nc | nc_c

    _, ov, nc = jax.lax.while_loop(cond, body, (jnp.int32(0), false, false))
    return ov & (~c_ov) & (~nc), c_ov, nc


def _merge_actor_candidates_with_key(
    dst_ids: Array,
    dst_keys: Array,
    dst_count: Array,
    src_ids: Array,
    src_keys: Array,
    src_count: Array,
    /,
) -> tuple[Array, Array, Array]:
    zero_i = jnp.int32(0)
    one_i = jnp.int32(1)
    cap_i = jnp.int32(dst_ids.shape[0])

    def cond(carry: tuple[Array, Array, Array, Array]) -> Array:
        k, _, _, _ = carry
        return k < src_count

    def body(
        carry: tuple[Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array]:
        k, ids, keys, cnt = carry
        pos = jnp.where(cnt < cap_i, cnt, cap_i)
        return (
            k + one_i,
            ids.at[pos].set(src_ids[k], mode="drop"),
            keys.at[pos].set(src_keys[k], mode="drop"),
            cnt + one_i,
        )

    _, out_ids, out_keys, out_cnt = jax.lax.while_loop(
        cond, body, (zero_i, dst_ids, dst_keys, dst_count)
    )
    return out_ids, out_keys, out_cnt


def _merge_actor_candidates(
    dst_ids: Array,
    dst_count: Array,
    src_ids: Array,
    src_count: Array,
    /,
) -> tuple[Array, Array]:
    zero_i = jnp.int32(0)
    one_i = jnp.int32(1)
    cap_i = jnp.int32(dst_ids.shape[0])

    def cond(carry: tuple[Array, Array, Array]) -> Array:
        k, _, _ = carry
        return k < src_count

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        k, ids, cnt = carry
        pos = jnp.where(cnt < cap_i, cnt, cap_i)
        return k + one_i, ids.at[pos].set(src_ids[k], mode="drop"), cnt + one_i

    _, out_ids, out_cnt = jax.lax.while_loop(cond, body, (zero_i, dst_ids, dst_count))
    return out_ids, out_cnt


@final
class PreparedSceneQuery(StrictModule, NonTrainableState):
    """Prepared two-level BVH scene owner supporting pure-JAX geometric queries."""

    plan: SceneQueryPlan
    reference_poses: Array
    static_bvh: PackedBVH | None
    dynamic_bvh: PackedBVH | None
    compound_bvhs: tuple[PackedBVH | None, ...]
    heightfield_bvhs: tuple[PackedBVH | None, ...]
    heightfield_cell_coords: tuple[Array | None, ...]
    convex_core_pack: ConvexCorePack | None
    convex_pack_templates: tuple[ConvexCoreParameters, ...]
    convex_pack_kind_branch: Array
    shape_to_pack_index: Array
    shape_to_nonconvex_index: Array
    shape_local_positions: Array
    shape_local_orientations: Array
    shape_filter_words: Array
    shape_is_static_arr: Array
    shape_actor_ids_arr: Array
    shape_ids_arr: Array
    actor_is_static_arr: Array
    actor_shape_offsets: Array
    actor_shape_counts: Array
    actor_shape_pool: Array
    actor_to_compound_index: Array
    actor_nonempty_arr: Array
    static_actor_ids_arr: Array
    dynamic_actor_ids_arr: Array
    dyn_convex_shape_ids: Array
    dyn_convex_local_actor_ids: Array
    dyn_nonconvex_pairs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    static_actor_indices: tuple[int, ...] = eqx.field(static=True)
    dynamic_actor_indices: tuple[int, ...] = eqx.field(static=True)
    compound_actor_indices: tuple[int, ...] = eqx.field(static=True)
    max_compound_shapes: int = eqx.field(static=True)
    nonconvex_shape_indices: tuple[int, ...] = eqx.field(static=True)
    actor_shapes: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    actor_is_static: tuple[bool, ...] = eqx.field(static=True)
    shape_actor_indices: tuple[int, ...] = eqx.field(static=True)
    shape_ids: tuple[int, ...] = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @property
    def shape_count(self) -> int:
        return len(self.plan.shapes)

    @property
    def actor_count(self) -> int:
        return self.plan.actor_count

    def _resolve_poses(
        self, scene_poses: ConvertibleToArray | None, dtype: jnp.dtype, /
    ) -> tuple[Array, Array]:
        """Resolve poses while keeping static actors locked to ``static_bvh``."""
        ref = self.reference_poses.astype(dtype)
        if scene_poses is None:
            return ref, jnp.all(jnp.isfinite(ref))
        raw = jnp.asarray(scene_poses, dtype=dtype)
        if raw.shape != (self.actor_count, 7):
            raise ValueError(
                f"scene_poses must have shape ({self.actor_count}, 7); got {raw.shape}."
            )
        poses_finite = jnp.all(jnp.isfinite(raw))
        # Static actors occupy an immutable host-built static_bvh; pin their rows
        # to reference_poses so BVH bounds and narrowphase poses never diverge.
        pinned = jnp.where(self.actor_is_static_arr[:, None], ref, raw)
        return pinned, poses_finite

    def _shape_world_pose(
        self, s_idx: Array, poses: Array, dtype: jnp.dtype, /
    ) -> tuple[Array, Array]:
        a_idx = self.shape_actor_ids_arr[s_idx]
        a_pos, a_rot = _pose_to_pos_rot(poses[a_idx])
        l_pos = self.shape_local_positions[s_idx].astype(dtype)
        l_rot = quaternion_rotation_matrix(
            self.shape_local_orientations[s_idx].astype(dtype)
        )
        return _compose_world_pose(a_pos, a_rot, l_pos, l_rot)

    def _shape_filter_mask(self, query_filter: SceneQueryFilter, /) -> Array:
        words_match = jnp.any(
            (self.shape_filter_words & query_filter.words[None, :]) != jnp.uint32(0),
            axis=-1,
        )
        static_ok = self.shape_is_static_arr & jnp.asarray(
            query_filter.include_static, dtype=jnp.bool_
        )
        dyn_ok = (~self.shape_is_static_arr) & jnp.asarray(
            query_filter.include_dynamic, dtype=jnp.bool_
        )
        return words_match & (static_ok | dyn_ok)

    def _active_dynamic_bvh(self, poses: Array, /) -> PackedBVH | None:
        if self.dynamic_bvh is None:
            return None
        dtype = poses.dtype
        n_dyn = len(self.dynamic_actor_indices)
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        dyn_min = jnp.full((n_dyn, 3), inf, dtype=dtype)
        dyn_max = jnp.full((n_dyn, 3), -inf, dtype=dtype)
        pack = self.convex_core_pack
        if pack is not None and self.dyn_convex_shape_ids.shape[0] > 0:

            def eval_dyn_cx(s_idx: Array) -> tuple[Array, Array]:
                w_pos, w_rot = self._shape_world_pose(s_idx, poses, dtype)
                p_idx = self.shape_to_pack_index[s_idx]
                box = convex_core_pack_aabb(pack, p_idx, w_pos, w_rot).astype(dtype)
                return box[0], box[1]

            c_mins, c_maxs = jax.vmap(eval_dyn_cx)(self.dyn_convex_shape_ids)
            dyn_min = jnp.minimum(
                dyn_min,
                jax.ops.segment_min(
                    c_mins, self.dyn_convex_local_actor_ids, num_segments=n_dyn
                ),
            )
            dyn_max = jnp.maximum(
                dyn_max,
                jax.ops.segment_max(
                    c_maxs, self.dyn_convex_local_actor_ids, num_segments=n_dyn
                ),
            )
        for local_d, s_idx in self.dyn_nonconvex_pairs:
            a_idx = self.shape_actor_indices[s_idx]
            a_pos, a_rot = _pose_to_pos_rot(poses[a_idx])
            lo, hi = _shape_world_aabb(self.plan.shapes[s_idx], a_pos, a_rot)
            dyn_min = dyn_min.at[local_d].set(jnp.minimum(dyn_min[local_d], lo))
            dyn_max = dyn_max.at[local_d].set(jnp.maximum(dyn_max[local_d], hi))
        return refit_packed_bvh_bounds(self.dynamic_bvh, dyn_min, dyn_max)

    def refit(self, scene_poses: ConvertibleToArray, /) -> PreparedSceneQuery:
        """Return a copy with dynamic actor BVH refitted on device to ``scene_poses``."""
        poses, _ = self._resolve_poses(scene_poses, self.reference_poses.dtype)
        new_dyn = self._active_dynamic_bvh(poses)
        return eqx.tree_at(
            lambda q: (q.reference_poses, q.dynamic_bvh),
            self,
            (poses, new_dyn),
            is_leaf=lambda x: x is None,
        )

    def _collect_level1_ray_actors(
        self,
        origin: Array,
        unit_dir: Array,
        max_distance: Array,
        dyn_bvh: PackedBVH | None,
        query_filter: SceneQueryFilter,
        /,
        *,
        expand_ext: Array | None = None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        dtype = origin.dtype
        stack_cap = self.plan.traversal_stack_capacity
        cand_ids = jnp.full((self.actor_count,), -1, dtype=jnp.int32)
        cand_tn = jnp.full(
            (self.actor_count,), jnp.asarray(jnp.inf, dtype=dtype), dtype=dtype
        )
        cand_cnt = jnp.int32(0)
        stack_ov = jnp.asarray(False, dtype=jnp.bool_)
        visits = jnp.int32(0)
        if self.static_bvh is not None and query_filter.include_static:
            s_ids, s_tn, s_cnt, s_ov, s_vis = _bvh_collect_ray_candidates(
                self.static_bvh,
                origin,
                unit_dir,
                max_distance,
                stack_cap,
                expand_ext=expand_ext,
                item_map=self.static_actor_ids_arr,
            )
            cand_ids, cand_tn, cand_cnt = _merge_actor_candidates_with_key(
                cand_ids, cand_tn, cand_cnt, s_ids, s_tn, s_cnt
            )
            stack_ov = stack_ov | s_ov
            visits = visits + s_vis
        if dyn_bvh is not None and query_filter.include_dynamic:
            d_ids, d_tn, d_cnt, d_ov, d_vis = _bvh_collect_ray_candidates(
                dyn_bvh,
                origin,
                unit_dir,
                max_distance,
                stack_cap,
                expand_ext=expand_ext,
                item_map=self.dynamic_actor_ids_arr,
            )
            cand_ids, cand_tn, cand_cnt = _merge_actor_candidates_with_key(
                cand_ids, cand_tn, cand_cnt, d_ids, d_tn, d_cnt
            )
            stack_ov = stack_ov | d_ov
            visits = visits + d_vis
        return cand_ids, cand_tn, cand_cnt, stack_ov, visits

    def _collect_level1_box_actors(
        self,
        q_min: Array,
        q_max: Array,
        dyn_bvh: PackedBVH | None,
        query_filter: SceneQueryFilter,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        stack_cap = self.plan.traversal_stack_capacity
        cand_ids = jnp.full((self.actor_count,), -1, dtype=jnp.int32)
        cand_cnt = jnp.int32(0)
        stack_ov = jnp.asarray(False, dtype=jnp.bool_)
        visits = jnp.int32(0)
        if self.static_bvh is not None and query_filter.include_static:
            s_ids, s_cnt, s_ov, s_vis = _bvh_collect_box_candidates(
                self.static_bvh,
                q_min,
                q_max,
                stack_cap,
                item_map=self.static_actor_ids_arr,
            )
            cand_ids, cand_cnt = _merge_actor_candidates(cand_ids, cand_cnt, s_ids, s_cnt)
            stack_ov = stack_ov | s_ov
            visits = visits + s_vis
        if dyn_bvh is not None and query_filter.include_dynamic:
            d_ids, d_cnt, d_ov, d_vis = _bvh_collect_box_candidates(
                dyn_bvh,
                q_min,
                q_max,
                stack_cap,
                item_map=self.dynamic_actor_ids_arr,
            )
            cand_ids, cand_cnt = _merge_actor_candidates(cand_ids, cand_cnt, d_ids, d_cnt)
            stack_ov = stack_ov | d_ov
            visits = visits + d_vis
        return cand_ids, cand_cnt, stack_ov, visits

    def _collect_level1_nearest_actors(
        self,
        point: Array,
        dyn_bvh: PackedBVH | None,
        query_filter: SceneQueryFilter,
        shape_filter_ok: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        dtype = point.dtype
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        stack_cap = self.plan.traversal_stack_capacity
        actor_eligible = jax.ops.segment_max(
            shape_filter_ok.astype(jnp.int32),
            self.shape_actor_ids_arr,
            num_segments=self.actor_count,
        ) > jnp.int32(0)
        cand_ids = jnp.full((self.actor_count,), -1, dtype=jnp.int32)
        cand_d2 = jnp.full((self.actor_count,), inf, dtype=dtype)
        cand_cnt = jnp.int32(0)
        best_u2 = inf
        stack_ov = jnp.asarray(False, dtype=jnp.bool_)
        visits = jnp.int32(0)
        if self.static_bvh is not None and query_filter.include_static:
            s_elig = actor_eligible[self.static_actor_ids_arr]
            s_nonemp = self.actor_nonempty_arr[self.static_actor_ids_arr]
            s_ids, s_d2, s_cnt, best_u2, s_ov, s_vis = _bvh_collect_nearest_candidates(
                self.static_bvh,
                point,
                stack_cap,
                init_upper2=best_u2,
                item_eligible=s_elig,
                item_nonempty=s_nonemp,
                item_map=self.static_actor_ids_arr,
            )
            cand_ids, cand_d2, cand_cnt = _merge_actor_candidates_with_key(
                cand_ids, cand_d2, cand_cnt, s_ids, s_d2, s_cnt
            )
            stack_ov = stack_ov | s_ov
            visits = visits + s_vis
        if dyn_bvh is not None and query_filter.include_dynamic:
            d_elig = actor_eligible[self.dynamic_actor_ids_arr]
            d_nonemp = self.actor_nonempty_arr[self.dynamic_actor_ids_arr]
            d_ids, d_d2, d_cnt, best_u2, d_ov, d_vis = _bvh_collect_nearest_candidates(
                dyn_bvh,
                point,
                stack_cap,
                init_upper2=best_u2,
                item_eligible=d_elig,
                item_nonempty=d_nonemp,
                item_map=self.dynamic_actor_ids_arr,
            )
            cand_ids, cand_d2, cand_cnt = _merge_actor_candidates_with_key(
                cand_ids, cand_d2, cand_cnt, d_ids, d_d2, d_cnt
            )
            stack_ov = stack_ov | d_ov
            visits = visits + d_vis
        return cand_ids, cand_d2, cand_cnt, best_u2, stack_ov, visits

    def _append_shape_candidate(
        self,
        s_idx: Array,
        key: Array,
        valid: Array,
        cx_ids: Array,
        cx_keys: Array,
        cx_cnt: Array,
        nc_ids: Array,
        nc_keys: Array,
        nc_cnt: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        zero_i = jnp.int32(0)
        safe_s = jnp.maximum(s_idx, zero_i)
        is_cx = valid & (self.shape_to_pack_index[safe_s] >= zero_i)
        is_nc = valid & (self.shape_to_nonconvex_index[safe_s] >= zero_i)
        cx_cap = jnp.int32(cx_ids.shape[0])
        nc_cap = jnp.int32(nc_ids.shape[0])
        cx_pos = jnp.where(is_cx & (cx_cnt < cx_cap), cx_cnt, cx_cap)
        nc_pos = jnp.where(is_nc & (nc_cnt < nc_cap), nc_cnt, nc_cap)
        return (
            cx_ids.at[cx_pos].set(safe_s, mode="drop"),
            cx_keys.at[cx_pos].set(key, mode="drop"),
            cx_cnt + is_cx.astype(jnp.int32),
            nc_ids.at[nc_pos].set(safe_s, mode="drop"),
            nc_keys.at[nc_pos].set(key, mode="drop"),
            nc_cnt + is_nc.astype(jnp.int32),
        )

    def _expand_single_shape_actors(
        self,
        cand_actors: Array,
        cand_keys: Array,
        cand_count: Array,
        shape_filter_ok: Array,
        max_key: Array | None,
        dtype: jnp.dtype,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        zero_i = jnp.int32(0)
        one_i = jnp.int32(1)
        cx_cap = max(
            1, 0 if self.convex_core_pack is None else self.convex_core_pack.count
        )
        nc_cap = max(1, len(self.nonconvex_shape_indices))
        cx_ids0 = jnp.full((cx_cap,), -1, dtype=jnp.int32)
        cx_keys0 = jnp.full((cx_cap,), inf, dtype=dtype)
        nc_ids0 = jnp.full((nc_cap,), -1, dtype=jnp.int32)
        nc_keys0 = jnp.full((nc_cap,), inf, dtype=dtype)

        def cond(
            carry: tuple[Array, Array, Array, Array, Array, Array, Array],
        ) -> Array:
            return carry[0] < cand_count

        def body(
            carry: tuple[Array, Array, Array, Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
            k, cx_ids, cx_keys, cx_cnt, nc_ids, nc_keys, nc_cnt = carry
            a_idx = jnp.maximum(cand_actors[k], zero_i)
            s_idx = self.actor_shape_pool[self.actor_shape_offsets[a_idx]]
            ok = shape_filter_ok[s_idx]
            if max_key is not None:
                ok = ok & (cand_keys[k] <= max_key)
            cx_ids, cx_keys, cx_cnt, nc_ids, nc_keys, nc_cnt = (
                self._append_shape_candidate(
                    s_idx,
                    cand_keys[k],
                    ok,
                    cx_ids,
                    cx_keys,
                    cx_cnt,
                    nc_ids,
                    nc_keys,
                    nc_cnt,
                )
            )
            return k + one_i, cx_ids, cx_keys, cx_cnt, nc_ids, nc_keys, nc_cnt

        _, cx_ids, cx_keys, cx_cnt, nc_ids, nc_keys, nc_cnt = jax.lax.while_loop(
            cond, body, (zero_i, cx_ids0, cx_keys0, zero_i, nc_ids0, nc_keys0, zero_i)
        )
        return (
            cx_ids,
            cx_keys,
            cx_cnt,
            nc_ids,
            nc_keys,
            nc_cnt,
            jnp.asarray(False, dtype=jnp.bool_),
        )

    def _expand_compound_actor_candidates(
        self,
        cand_actors: Array,
        cand_keys: Array,
        cand_count: Array,
        poses: Array,
        shape_filter_ok: Array,
        comp_branches: list[Callable[[Array], tuple[Array, Array, Array, Array]]],
        max_key: Array | None,
        dtype: jnp.dtype,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        zero_i = jnp.int32(0)
        one_i = jnp.int32(1)
        max_c = self.max_compound_shapes
        cx_cap = max(
            1, 0 if self.convex_core_pack is None else self.convex_core_pack.count
        )
        nc_cap = max(1, len(self.nonconvex_shape_indices))
        cx_ids0 = jnp.full((cx_cap,), -1, dtype=jnp.int32)
        cx_keys0 = jnp.full((cx_cap,), inf, dtype=dtype)
        nc_ids0 = jnp.full((nc_cap,), -1, dtype=jnp.int32)
        nc_keys0 = jnp.full((nc_cap,), inf, dtype=dtype)

        def cond(
            carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
        ) -> Array:
            return carry[0] < cand_count

        def body(
            carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
            k, cx_ids, cx_keys, cx_cnt, nc_ids, nc_keys, nc_cnt, ov = carry
            a_idx = jnp.maximum(cand_actors[k], zero_i)
            comp_slot = self.actor_to_compound_index[a_idx]
            keep_actor = (
                jnp.asarray(True, dtype=jnp.bool_)
                if max_key is None
                else (cand_keys[k] <= max_key)
            )

            def eval_comp(_unused: None) -> tuple[Array, Array, Array, Array]:
                slot = jnp.maximum(comp_slot, zero_i)
                if len(comp_branches) == 1:
                    return comp_branches[0](poses[a_idx])
                return jax.lax.switch(slot, comp_branches, poses[a_idx])

            def eval_single(_unused: None) -> tuple[Array, Array, Array, Array]:
                s0 = self.actor_shape_pool[self.actor_shape_offsets[a_idx]]
                ids = jnp.full((max_c,), -1, dtype=jnp.int32).at[0].set(s0)
                keys = jnp.full((max_c,), inf, dtype=dtype).at[0].set(cand_keys[k])
                return ids, keys, one_i, jnp.asarray(False, dtype=jnp.bool_)

            sub_ids, sub_keys, sub_cnt, sub_ov = jax.lax.cond(
                keep_actor & (comp_slot >= zero_i), eval_comp, eval_single, None
            )

            def append_sub(
                j: int, state: tuple[Array, Array, Array, Array, Array, Array]
            ) -> tuple[Array, Array, Array, Array, Array, Array]:
                c_i, c_k, c_n, n_i, n_k, n_n = state
                s_cand = sub_ids[j]
                safe_s = jnp.maximum(s_cand, zero_i)
                valid = (
                    keep_actor
                    & (jnp.int32(j) < sub_cnt)
                    & (s_cand >= zero_i)
                    & shape_filter_ok[safe_s]
                )
                if max_key is not None:
                    valid = valid & (sub_keys[j] <= max_key)
                return self._append_shape_candidate(
                    safe_s, sub_keys[j], valid, c_i, c_k, c_n, n_i, n_k, n_n
                )

            cx_ids, cx_keys, cx_cnt, nc_ids, nc_keys, nc_cnt = jax.lax.fori_loop(
                0, max_c, append_sub, (cx_ids, cx_keys, cx_cnt, nc_ids, nc_keys, nc_cnt)
            )
            return (
                k + one_i,
                cx_ids,
                cx_keys,
                cx_cnt,
                nc_ids,
                nc_keys,
                nc_cnt,
                ov | (keep_actor & sub_ov),
            )

        _, cx_ids, cx_keys, cx_cnt, nc_ids, nc_keys, nc_cnt, ov_end = jax.lax.while_loop(
            cond,
            body,
            (
                zero_i,
                cx_ids0,
                cx_keys0,
                zero_i,
                nc_ids0,
                nc_keys0,
                zero_i,
                jnp.asarray(False, dtype=jnp.bool_),
            ),
        )
        return cx_ids, cx_keys, cx_cnt, nc_ids, nc_keys, nc_cnt, ov_end

    def _expand_actor_candidates_ray(
        self,
        cand_actors: Array,
        cand_keys: Array,
        cand_count: Array,
        origin: Array,
        unit_dir: Array,
        max_distance: Array,
        poses: Array,
        shape_filter_ok: Array,
        /,
        *,
        expand_ext: Array | None = None,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        dtype = origin.dtype
        if not self.compound_actor_indices:
            return self._expand_single_shape_actors(
                cand_actors, cand_keys, cand_count, shape_filter_ok, None, dtype
            )
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        stack_cap = self.plan.traversal_stack_capacity
        max_c = self.max_compound_shapes

        def make_branch(
            a_idx_static: int,
        ) -> Callable[[Array], tuple[Array, Array, Array, Array]]:
            comp_bvh = self.compound_bvhs[a_idx_static]
            if comp_bvh is None:
                raise ValueError("Missing compound BVH.")
            s_map = jnp.asarray(self.actor_shapes[a_idx_static], dtype=jnp.int32)
            pad_n = max_c - s_map.shape[0]

            def run_branch(pose_a: Array) -> tuple[Array, Array, Array, Array]:
                a_pos, a_rot = _pose_to_pos_rot(pose_a)
                o_loc = a_rot.T @ (origin - a_pos)
                d_loc = a_rot.T @ unit_dir
                ext_loc = None if expand_ext is None else (jnp.abs(a_rot.T) @ expand_ext)
                sub_ids, sub_tn, sub_cnt, sub_ov, _ = _bvh_collect_ray_candidates(
                    comp_bvh,
                    o_loc,
                    d_loc,
                    max_distance,
                    stack_cap,
                    expand_ext=ext_loc,
                    item_map=s_map,
                )
                if pad_n > 0:
                    sub_ids = jnp.concatenate(
                        (sub_ids, jnp.full((pad_n,), -1, dtype=jnp.int32))
                    )
                    sub_tn = jnp.concatenate(
                        (sub_tn, jnp.full((pad_n,), inf, dtype=dtype))
                    )
                return sub_ids, sub_tn, sub_cnt, sub_ov

            return run_branch

        branches = [make_branch(ai) for ai in self.compound_actor_indices]
        return self._expand_compound_actor_candidates(
            cand_actors,
            cand_keys,
            cand_count,
            poses,
            shape_filter_ok,
            branches,
            None,
            dtype,
        )

    def _expand_actor_candidates_box(
        self,
        cand_actors: Array,
        cand_count: Array,
        q_min: Array,
        q_max: Array,
        poses: Array,
        shape_filter_ok: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array]:
        dtype = q_min.dtype
        zero_keys = jnp.zeros((cand_actors.shape[0],), dtype=dtype)
        if not self.compound_actor_indices:
            cx_ids, _, cx_cnt, nc_ids, _, nc_cnt, ov = self._expand_single_shape_actors(
                cand_actors, zero_keys, cand_count, shape_filter_ok, None, dtype
            )
            return cx_ids, cx_cnt, nc_ids, nc_cnt, ov
        stack_cap = self.plan.traversal_stack_capacity
        max_c = self.max_compound_shapes

        def make_branch(
            a_idx_static: int,
        ) -> Callable[[Array], tuple[Array, Array, Array, Array]]:
            comp_bvh = self.compound_bvhs[a_idx_static]
            if comp_bvh is None:
                raise ValueError("Missing compound BVH.")
            s_map = jnp.asarray(self.actor_shapes[a_idx_static], dtype=jnp.int32)
            pad_n = max_c - s_map.shape[0]

            def run_branch(pose_a: Array) -> tuple[Array, Array, Array, Array]:
                a_pos, a_rot = _pose_to_pos_rot(pose_a)
                loc_min, loc_max = _transform_local_box_to_world(
                    q_min - a_pos,
                    q_max - a_pos,
                    jnp.zeros((3,), dtype=dtype),
                    a_rot.T,
                )
                sub_ids, sub_cnt, sub_ov, _ = _bvh_collect_box_candidates(
                    comp_bvh, loc_min, loc_max, stack_cap, item_map=s_map
                )
                if pad_n > 0:
                    sub_ids = jnp.concatenate(
                        (sub_ids, jnp.full((pad_n,), -1, dtype=jnp.int32))
                    )
                return sub_ids, jnp.zeros((max_c,), dtype=dtype), sub_cnt, sub_ov

            return run_branch

        branches = [make_branch(ai) for ai in self.compound_actor_indices]
        cx_ids, _, cx_cnt, nc_ids, _, nc_cnt, ov = self._expand_compound_actor_candidates(
            cand_actors,
            zero_keys,
            cand_count,
            poses,
            shape_filter_ok,
            branches,
            None,
            dtype,
        )
        return cx_ids, cx_cnt, nc_ids, nc_cnt, ov

    def _expand_actor_candidates_nearest(
        self,
        cand_actors: Array,
        cand_d2: Array,
        cand_count: Array,
        best_u2: Array,
        point: Array,
        poses: Array,
        shape_filter_ok: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        dtype = point.dtype
        if not self.compound_actor_indices:
            return self._expand_single_shape_actors(
                cand_actors, cand_d2, cand_count, shape_filter_ok, best_u2, dtype
            )
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        stack_cap = self.plan.traversal_stack_capacity
        max_c = self.max_compound_shapes

        def make_branch(
            a_idx_static: int,
        ) -> Callable[[Array], tuple[Array, Array, Array, Array]]:
            comp_bvh = self.compound_bvhs[a_idx_static]
            if comp_bvh is None:
                raise ValueError("Missing compound BVH.")
            s_map = jnp.asarray(self.actor_shapes[a_idx_static], dtype=jnp.int32)
            pad_n = max_c - s_map.shape[0]

            def run_branch(pose_a: Array) -> tuple[Array, Array, Array, Array]:
                a_pos, a_rot = _pose_to_pos_rot(pose_a)
                p_loc = a_rot.T @ (point - a_pos)
                sub_ids, sub_d2, sub_cnt, _, sub_ov, _ = _bvh_collect_nearest_candidates(
                    comp_bvh,
                    p_loc,
                    stack_cap,
                    init_upper2=best_u2,
                    item_eligible=shape_filter_ok[s_map],
                    item_map=s_map,
                )
                if pad_n > 0:
                    sub_ids = jnp.concatenate(
                        (sub_ids, jnp.full((pad_n,), -1, dtype=jnp.int32))
                    )
                    sub_d2 = jnp.concatenate(
                        (sub_d2, jnp.full((pad_n,), inf, dtype=dtype))
                    )
                return sub_ids, sub_d2, sub_cnt, sub_ov

            return run_branch

        branches = [make_branch(ai) for ai in self.compound_actor_indices]
        return self._expand_compound_actor_candidates(
            cand_actors,
            cand_d2,
            cand_count,
            poses,
            shape_filter_ok,
            branches,
            best_u2,
            dtype,
        )

    def _eval_packed_convex_raycast(
        self,
        s_idx: Array,
        poses: Array,
        origin: Array,
        unit_dir: Array,
        max_distance: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        pack = self.convex_core_pack
        if pack is None:
            raise ValueError("Missing convex_core_pack.")
        dtype = origin.dtype
        w_pos, w_rot = self._shape_world_pose(s_idx, poses, dtype)
        p_idx = self.shape_to_pack_index[s_idx]
        branch = self.convex_pack_kind_branch[p_idx]

        def make_branch(
            template: ConvexCoreParameters,
        ) -> Callable[[Array], tuple[Array, Array, Array, Array, Array, Array]]:
            def run(pi: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
                core = _reconstruct_packed_core(pack, template, pi, dtype)
                return _raycast_convex_core_kernel(
                    core,
                    w_pos,
                    w_rot,
                    origin,
                    unit_dir,
                    max_distance,
                    self.plan.gjk_policy,
                    self.plan.epa_policy,
                    self.plan.max_sweep_iterations,
                    self.plan.hit_tolerance,
                )

            return run

        branches = [make_branch(t) for t in self.convex_pack_templates]
        if len(branches) == 1:
            return branches[0](p_idx)
        return jax.lax.switch(branch, branches, p_idx)

    def _eval_nonconvex_raycast(
        self,
        s_idx: Array,
        poses: Array,
        origin: Array,
        unit_dir: Array,
        max_distance: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        dtype = origin.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        false = jnp.asarray(False, dtype=jnp.bool_)
        nc_slot = self.shape_to_nonconvex_index[s_idx]

        def make_branch(
            shape_i: int,
        ) -> Callable[[None], tuple[Array, Array, Array, Array, Array, Array, Array]]:
            entry = self.plan.shapes[shape_i]
            a_idx = self.shape_actor_indices[shape_i]

            def run(
                _unused: None,
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
                a_pos, a_rot = _pose_to_pos_rot(poses[a_idx])
                l_pos = entry.local_position.astype(dtype)
                l_rot = quaternion_rotation_matrix(entry.local_orientation.astype(dtype))
                w_pos, w_rot = _compose_world_pose(a_pos, a_rot, l_pos, l_rot)
                o_loc = w_rot.T @ (origin - w_pos)
                d_loc = w_rot.T @ unit_dir
                match entry.kind:
                    case "triangle-mesh":
                        if entry.triangle_mesh is None:
                            raise ValueError("Missing triangle_mesh payload.")
                        res = intersect_triangle_rays(
                            entry.triangle_mesh,
                            o_loc[None, :],
                            d_loc[None, :],
                            max_distances=max_distance[None],
                        )
                        dist = res.intersection.distances[0].astype(dtype)
                        tri_ok = (
                            res.successful[0] & (dist >= zero) & (dist <= max_distance)
                        )
                        tri_ov = res.status[0] == jnp.int32(
                            int(
                                TriangleRayIntersectionStatus.TRAVERSAL_CAPACITY_EXHAUSTED
                            )
                        )
                        tri_unresolved = ~(
                            res.successful[0]
                            | tri_ov
                            | (res.status[0] == int(TriangleRayIntersectionStatus.MISS))
                        )
                        pos_w = w_pos + w_rot @ res.intersection.points[0].astype(dtype)
                        n_loc = res.oriented_normals[0].astype(dtype)
                        n_loc = jnp.where(jnp.dot(n_loc, d_loc) <= zero, n_loc, -n_loc)
                        return (
                            tri_ok,
                            jnp.where(tri_ok, dist, inf),
                            pos_w,
                            w_rot @ n_loc,
                            false,
                            tri_ov,
                            tri_unresolved,
                        )
                    case "heightfield":
                        if entry.heightfield is None:
                            raise ValueError("Missing heightfield payload.")
                        hit, dist, p_loc, n_loc = _raycast_heightfield_local(
                            entry.heightfield, o_loc, d_loc, max_distance
                        )
                        return (
                            hit,
                            dist,
                            w_pos + w_rot @ p_loc,
                            w_rot @ n_loc,
                            false,
                            false,
                            false,
                        )
                    case "subgrid-sdf":
                        if entry.subgrid_sdf is None:
                            raise ValueError("Missing subgrid_sdf payload.")
                        hit, dist, p_loc, n_loc, init_ov, nc = _raycast_sdf_local(
                            entry.subgrid_sdf,
                            o_loc,
                            d_loc,
                            max_distance,
                            self.plan.max_sphere_trace_steps,
                            self.plan.hit_tolerance,
                        )
                        return (
                            hit,
                            dist,
                            w_pos + w_rot @ p_loc,
                            w_rot @ n_loc,
                            init_ov,
                            false,
                            nc,
                        )
                    case "convex-core":
                        raise ValueError("Convex core dispatched to nonconvex branch.")
                    case _ as unreachable:
                        assert_never(unreachable)

            return run

        branches = [make_branch(si) for si in self.nonconvex_shape_indices]
        if len(branches) == 1:
            return branches[0](None)
        return jax.lax.switch(nc_slot, branches, None)

    def _run_touch_loops(
        self,
        input_ok: Array,
        cx_ids: Array,
        cx_keys: Array,
        cx_cnt: Array,
        nc_ids: Array,
        nc_keys: Array,
        nc_cnt: Array,
        stack_ov: Array,
        eval_cx: Callable[
            [Array], tuple[Array, Array, Array, Array, Array, Array, Array]
        ],
        eval_nc: Callable[
            [Array], tuple[Array, Array, Array, Array, Array, Array, Array, Array]
        ],
        mode: SceneQueryMode,
        dtype: jnp.dtype,
        *,
        distance_cull: bool,
    ) -> tuple[_TouchBuffer, Array, Array]:
        zero = jnp.asarray(0.0, dtype=dtype)
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        false = jnp.asarray(False, dtype=jnp.bool_)
        z3 = jnp.zeros((3,), dtype=dtype)
        zero_i = jnp.int32(0)
        one_i = jnp.int32(1)
        buf = _touch_buffer_init(self.plan.max_touches, dtype)
        nonconv = false

        if self.convex_core_pack is not None:

            def cx_cond(carry: tuple[Array, _TouchBuffer, Array]) -> Array:
                k, b, _ = carry
                stop = b[0][0] if mode == "any-hit" else false
                return input_ok & (~stack_ov) & (k < cx_cnt) & (~stop)

            def cx_body(
                carry: tuple[Array, _TouchBuffer, Array],
            ) -> tuple[Array, _TouchBuffer, Array]:
                k, b, nc_acc = carry
                s_idx = jnp.maximum(cx_ids[k], zero_i)
                skip = (
                    b[0][0] & (cx_keys[k] > b[1][0])
                    if (distance_cull and mode == "closest-block")
                    else false
                )
                sh, sd, sp, sn, siov, smtd, snc = jax.lax.cond(
                    skip,
                    lambda _unused: (false, inf, z3, z3, false, zero, false),
                    lambda _unused: eval_cx(s_idx),
                    None,
                )
                b_next = _touch_buffer_insert(
                    b,
                    sh,
                    sd,
                    sp,
                    sn,
                    self.shape_ids_arr[s_idx],
                    self.shape_actor_ids_arr[s_idx],
                    siov,
                    smtd,
                    mode,
                )
                return k + one_i, b_next, nc_acc | snc

            _, buf, nonconv = jax.lax.while_loop(cx_cond, cx_body, (zero_i, buf, nonconv))

        if self.nonconvex_shape_indices:

            def nc_cond(carry: tuple[Array, _TouchBuffer, Array, Array]) -> Array:
                k, b, sov, _ = carry
                stop = b[0][0] if mode == "any-hit" else false
                return input_ok & (~sov) & (k < nc_cnt) & (~stop)

            def nc_body(
                carry: tuple[Array, _TouchBuffer, Array, Array],
            ) -> tuple[Array, _TouchBuffer, Array, Array]:
                k, b, sov, nc_acc = carry
                s_idx = jnp.maximum(nc_ids[k], zero_i)
                skip = (
                    b[0][0] & (nc_keys[k] > b[1][0])
                    if (distance_cull and mode == "closest-block")
                    else false
                )
                sh, sd, sp, sn, siov, smtd, ssov, snc = jax.lax.cond(
                    skip,
                    lambda _unused: (false, inf, z3, z3, false, zero, false, false),
                    lambda _unused: eval_nc(s_idx),
                    None,
                )
                b_next = _touch_buffer_insert(
                    b,
                    sh,
                    sd,
                    sp,
                    sn,
                    self.shape_ids_arr[s_idx],
                    self.shape_actor_ids_arr[s_idx],
                    siov,
                    smtd,
                    mode,
                )
                return k + one_i, b_next, sov | ssov, nc_acc | snc

            _, buf, stack_ov, nonconv = jax.lax.while_loop(
                nc_cond, nc_body, (zero_i, buf, stack_ov, nonconv)
            )
        return buf, stack_ov, nonconv

    @checked
    def raycast(
        self,
        origins: ConvertibleToArray,
        directions: ConvertibleToArray,
        max_distances: ConvertibleToArray,
        poses: ConvertibleToArray | None = None,
        *,
        query_filter: SceneQueryFilter = SceneQueryFilter(),
        mode: SceneQueryMode = "closest-block",
        actor_velocities: SceneActorVelocities | None = None,
    ) -> SceneRaycastResult:
        """Pure-JAX raycast against all admitted shapes in the scene."""
        # The scalar kernel keeps both hierarchy levels, touch ordering, parity
        # filtering, and failure masking in one vmap. Their intermediate
        # buffers have fixed capacity; exposing them as separate batched phases
        # would materialize one full candidate bank per ray.
        mode_ = parse(mode, SceneQueryMode, "mode")
        orig = jnp.asarray(origins)
        if not jnp.issubdtype(orig.dtype, jnp.floating):
            orig = orig.astype(jnp.float64)
        dtype = orig.dtype
        dirs = jnp.asarray(directions, dtype=dtype)
        max_d = jnp.asarray(max_distances, dtype=dtype)
        if orig.ndim < 1 or orig.shape[-1] != 3 or dirs.shape != orig.shape:
            raise ValueError("origins and directions must share shape (..., 3).")
        batch = orig.shape[:-1]
        if max_d.shape != batch:
            raise ValueError(f"max_distances must have shape {batch}; got {max_d.shape}.")
        scene_poses, poses_finite = self._resolve_poses(poses, dtype)
        if actor_velocities is not None:
            if actor_velocities.linear_velocities.shape[0] != self.plan.actor_count:
                raise ValueError(
                    f"actor_velocities must have {self.plan.actor_count} actors; "
                    f"got {actor_velocities.linear_velocities.shape[0]}."
                )
            lin_vel = actor_velocities.linear_velocities.astype(dtype)
            ang_vel = actor_velocities.angular_velocities.astype(dtype)
            ref_pts = actor_velocities.reference_points.astype(dtype)
            vel_finite = (
                jnp.all(jnp.isfinite(lin_vel))
                & jnp.all(jnp.isfinite(ang_vel))
                & jnp.all(jnp.isfinite(ref_pts))
            )
            poses_finite = poses_finite & vel_finite
        else:
            lin_vel = None
            ang_vel = None
            ref_pts = None
        dyn_bvh = self._active_dynamic_bvh(scene_poses)
        shape_filter_ok = self._shape_filter_mask(query_filter)

        flat_o = orig.reshape((-1, 3))
        flat_d = dirs.reshape((-1, 3))
        flat_m = max_d.reshape((-1,))
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        mt = self.plan.max_touches

        def eval_one(o: Array, d: Array, md: Array) -> tuple[Array, ...]:
            d_norm = safe_norm(d)
            input_ok = (
                jnp.all(jnp.isfinite(o))
                & jnp.all(jnp.isfinite(d))
                & jnp.isfinite(md)
                & (d_norm > zero)
                & (md >= zero)
                & poses_finite
            )
            u_dir = d / jnp.where(d_norm > zero, d_norm, one)
            safe_md = jnp.where(input_ok, md, zero)
            a_ids, a_tn, a_cnt, ov1, _ = self._collect_level1_ray_actors(
                o, u_dir, safe_md, dyn_bvh, query_filter
            )
            cx_ids, cx_tn, cx_cnt, nc_ids, nc_tn, nc_cnt, ov2 = (
                self._expand_actor_candidates_ray(
                    a_ids, a_tn, a_cnt, o, u_dir, safe_md, scene_poses, shape_filter_ok
                )
            )

            def eval_cx(
                s_idx: Array,
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
                sh, sd, sp, sn, siov, snc = self._eval_packed_convex_raycast(
                    s_idx, scene_poses, o, u_dir, safe_md
                )
                return sh, sd, sp, sn, siov, zero, snc

            def eval_nc(
                s_idx: Array,
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
                sh, sd, sp, sn, siov, ssov, snc = self._eval_nonconvex_raycast(
                    s_idx, scene_poses, o, u_dir, safe_md
                )
                return sh, sd, sp, sn, siov, zero, ssov, snc

            buf, stack_ov, nonconv = self._run_touch_loops(
                input_ok,
                cx_ids,
                cx_tn,
                cx_cnt,
                nc_ids,
                nc_tn,
                nc_cnt,
                ov1 | ov2,
                eval_cx,
                eval_nc,
                mode_,
                dtype,
                distance_cull=True,
            )
            fin = _touch_buffer_finalize(buf, input_ok, stack_ov, nonconv, mode_)
            (
                has_hit,
                dist0,
                pos0,
                norm0,
                sid0,
                aid0,
                iov0,
                t_val,
                t_dist,
                t_pos,
                t_norm,
                t_sid,
                t_aid,
                t_cnt,
                t_ov,
                _mtd0,
                status,
            ) = fin
            if self.plan.inside_parity_guard and mode_ == "multi-touch":
                fail = (~input_ok) | stack_ov | nonconv
                t_val, t_dist, t_pos, t_norm, t_sid, t_aid, t_iov, t_cnt = (
                    _apply_inside_parity_guard(
                        t_val,
                        t_dist,
                        t_pos,
                        t_norm,
                        t_sid,
                        t_aid,
                        buf[6],
                        t_cnt,
                        t_ov,
                        fail,
                        self.plan.actor_count,
                        self.plan.hit_tolerance,
                    )
                )
                has_hit = t_val[0]
                dist0 = t_dist[0]
                pos0 = t_pos[0]
                norm0 = t_norm[0]
                sid0 = t_sid[0]
                aid0 = t_aid[0]
                iov0 = t_iov[0]
            return (
                has_hit,
                dist0,
                pos0,
                norm0,
                sid0,
                aid0,
                iov0,
                t_val,
                t_dist,
                t_pos,
                t_norm,
                t_sid,
                t_aid,
                t_cnt,
                t_ov,
                stack_ov,
                status,
                input_ok,
                nonconv,
            )

        (
            hit,
            dist,
            pos,
            norm,
            sid,
            aid,
            iov,
            t_val,
            t_dist,
            t_pos,
            t_norm,
            t_sid,
            t_aid,
            t_cnt,
            t_ov,
            s_ov,
            status,
            input_ok,
            nonconv,
        ) = jax.vmap(eval_one)(flat_o, flat_d, flat_m)
        if lin_vel is not None and ang_vel is not None and ref_pts is not None:
            safe_aid = jnp.maximum(aid, jnp.int32(0))
            v_hit = lin_vel[safe_aid] + jnp.cross(
                ang_vel[safe_aid], pos - ref_pts[safe_aid]
            )
            hit_vel = jnp.where(hit[:, None], v_hit, zero)
        else:
            hit_vel = jnp.zeros_like(pos)
        status_b = status.reshape(batch)
        adm = _query_admissibility(
            status_b,
            input_ok.reshape(batch),
            t_ov.reshape(batch),
            s_ov.reshape(batch),
            jnp.zeros(batch, dtype=jnp.bool_),
            nonconv.reshape(batch),
            f"scene-query.raycast:{self.prepared_id}",
            query_filter.filter_id,
            dtype,
        )
        return SceneRaycastResult(
            hit=hit.reshape(batch),
            distance=dist.reshape(batch),
            position=pos.reshape((*batch, 3)),
            normal=norm.reshape((*batch, 3)),
            hit_velocities=hit_vel.reshape((*batch, 3)),
            shape_id=sid.reshape(batch),
            actor_index=aid.reshape(batch),
            initial_overlap=iov.reshape(batch),
            touch_valid=t_val.reshape((*batch, mt)),
            touch_distances=t_dist.reshape((*batch, mt)),
            touch_positions=t_pos.reshape((*batch, mt, 3)),
            touch_normals=t_norm.reshape((*batch, mt, 3)),
            touch_shape_ids=t_sid.reshape((*batch, mt)),
            touch_actor_indices=t_aid.reshape((*batch, mt)),
            touch_count=t_cnt.reshape(batch),
            overflow=t_ov.reshape(batch),
            stack_overflow=s_ov.reshape(batch),
            status=status_b,
            admissibility=adm,
        )

    def _eval_packed_convex_sweep(
        self,
        s_idx: Array,
        poses: Array,
        eff_core: ConvexCoreParameters,
        start_pos: Array,
        start_rot: Array,
        unit_dir: Array,
        max_distance: Array,
        core_c0: Array,
        core_ext: Array,
        compute_mtd: bool,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        pack = self.convex_core_pack
        if pack is None:
            raise ValueError("Missing convex_core_pack.")
        dtype = start_pos.dtype
        w_pos, w_rot = self._shape_world_pose(s_idx, poses, dtype)
        p_idx = self.shape_to_pack_index[s_idx]
        branch = self.convex_pack_kind_branch[p_idx]

        def make_branch(
            template: ConvexCoreParameters,
        ) -> Callable[[Array], tuple[Array, Array, Array, Array, Array, Array, Array]]:
            def run(
                pi: Array,
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
                target = _reconstruct_packed_core(pack, template, pi, dtype)
                return _sweep_convex_core_kernel(
                    target,
                    w_pos,
                    w_rot,
                    eff_core,
                    start_pos,
                    start_rot,
                    unit_dir,
                    max_distance,
                    core_c0,
                    core_ext,
                    compute_mtd,
                    self.plan.gjk_policy,
                    self.plan.epa_policy,
                    self.plan.max_sweep_iterations,
                    self.plan.hit_tolerance,
                )

            return run

        branches = [make_branch(t) for t in self.convex_pack_templates]
        if len(branches) == 1:
            return branches[0](p_idx)
        return jax.lax.switch(branch, branches, p_idx)

    def _eval_nonconvex_sweep(
        self,
        s_idx: Array,
        poses: Array,
        eff_core: ConvexCoreParameters,
        start_pos: Array,
        start_rot: Array,
        unit_dir: Array,
        max_distance: Array,
        compute_mtd: bool,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        dtype = start_pos.dtype
        nc_slot = self.shape_to_nonconvex_index[s_idx]

        def make_branch(
            shape_i: int,
        ) -> Callable[
            [None], tuple[Array, Array, Array, Array, Array, Array, Array, Array]
        ]:
            entry = self.plan.shapes[shape_i]
            a_idx = self.shape_actor_indices[shape_i]
            hf_bvh = self.heightfield_bvhs[shape_i]
            hf_coords = self.heightfield_cell_coords[shape_i]

            def run(
                _unused: None,
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
                a_pos, a_rot = _pose_to_pos_rot(poses[a_idx])
                l_pos = entry.local_position.astype(dtype)
                l_rot = quaternion_rotation_matrix(entry.local_orientation.astype(dtype))
                w_pos, w_rot = _compose_world_pose(a_pos, a_rot, l_pos, l_rot)
                match entry.kind:
                    case "triangle-mesh":
                        if entry.triangle_mesh is None:
                            raise ValueError("Missing triangle_mesh payload.")
                        return _sweep_triangle_mesh_single(
                            entry.triangle_mesh,
                            w_pos,
                            w_rot,
                            eff_core,
                            start_pos,
                            start_rot,
                            unit_dir,
                            max_distance,
                            self.plan.traversal_stack_capacity,
                            self.plan.gjk_policy,
                            self.plan.max_sweep_iterations,
                        )
                    case "heightfield":
                        if entry.heightfield is None:
                            raise ValueError("Missing heightfield payload.")
                        return _sweep_heightfield_single(
                            entry.heightfield,
                            hf_bvh,
                            hf_coords,
                            w_pos,
                            w_rot,
                            eff_core,
                            start_pos,
                            start_rot,
                            unit_dir,
                            max_distance,
                            self.plan.traversal_stack_capacity,
                            self.plan.gjk_policy,
                            self.plan.max_sweep_iterations,
                        )
                    case "subgrid-sdf":
                        if entry.subgrid_sdf is None:
                            raise ValueError("Missing subgrid_sdf payload.")
                        return _sweep_subgrid_sdf_single(
                            entry.subgrid_sdf,
                            w_pos,
                            w_rot,
                            eff_core,
                            start_pos,
                            start_rot,
                            unit_dir,
                            max_distance,
                            compute_mtd,
                            self.plan.max_sphere_trace_steps,
                            self.plan.hit_tolerance,
                        )
                    case "convex-core":
                        raise ValueError("Convex core dispatched to nonconvex branch.")
                    case _ as unreachable:
                        assert_never(unreachable)

            return run

        branches = [make_branch(si) for si in self.nonconvex_shape_indices]
        if len(branches) == 1:
            return branches[0](None)
        return jax.lax.switch(nc_slot, branches, None)

    def _validate_sweep_inputs(
        self,
        swept_core: ConvexCoreParameters,
        start_poses: ConvertibleToArray,
        directions: ConvertibleToArray,
        max_distances: ConvertibleToArray,
        inflation: float,
        compute_mtd: bool,
        mode: SceneQueryMode,
        /,
    ) -> tuple[
        SceneQueryMode,
        ConvexCoreParameters,
        Array,
        Array,
        Array,
        tuple[int, ...],
        jnp.dtype,
    ]:
        mode_ = parse(mode, SceneQueryMode, "mode")
        inf_val = finite_real_scalar(inflation, "inflation")
        if inf_val < 0.0:
            raise ValueError("inflation must be nonnegative.")
        if not isinstance(compute_mtd, bool):
            raise TypeError("compute_mtd must be a bool.")
        sp = jnp.asarray(start_poses)
        if not jnp.issubdtype(sp.dtype, jnp.floating):
            sp = sp.astype(jnp.float64)
        dtype = sp.dtype
        dirs = jnp.asarray(directions, dtype=dtype)
        max_d = jnp.asarray(max_distances, dtype=dtype)
        if sp.ndim < 1 or sp.shape[-1] != 7:
            raise ValueError("start_poses must have shape (..., 7).")
        batch = sp.shape[:-1]
        if dirs.shape != (*batch, 3) or max_d.shape != batch:
            raise ValueError("directions and max_distances must match start_poses batch.")
        eff_core = eqx.tree_at(
            lambda c: c.margin,
            swept_core,
            swept_core.margin.astype(dtype) + jnp.asarray(inf_val, dtype=dtype),
        )
        return mode_, eff_core, sp, dirs, max_d, batch, dtype

    @checked
    def sweep(
        self,
        swept_core: ConvexCoreParameters,
        start_poses: ConvertibleToArray,
        directions: ConvertibleToArray,
        max_distances: ConvertibleToArray,
        scene_poses: ConvertibleToArray | None = None,
        *,
        inflation: float = 0.0,
        compute_mtd: bool = False,
        query_filter: SceneQueryFilter = SceneQueryFilter(),
        mode: SceneQueryMode = "closest-block",
    ) -> SceneSweepResult:
        """Pure-JAX linear sweep with long-range origin-offset AABB clipping."""
        mode_, eff_core, sp, dirs, max_d, batch, dtype = self._validate_sweep_inputs(
            swept_core,
            start_poses,
            directions,
            max_distances,
            inflation,
            compute_mtd,
            mode,
        )
        s_poses, poses_finite = self._resolve_poses(scene_poses, dtype)
        dyn_bvh = self._active_dynamic_bvh(s_poses)
        shape_filter_ok = self._shape_filter_mask(query_filter)

        flat_sp = sp.reshape((-1, 7))
        flat_d = dirs.reshape((-1, 3))
        flat_m = max_d.reshape((-1,))
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        mt = self.plan.max_touches

        def eval_one(pose_q: Array, d: Array, md: Array) -> tuple[Array, ...]:
            d_norm = safe_norm(d)
            q_norm = safe_norm(pose_q[3:7])
            input_ok = (
                jnp.all(jnp.isfinite(pose_q))
                & jnp.all(jnp.isfinite(d))
                & jnp.isfinite(md)
                & (d_norm > zero)
                & (q_norm > zero)
                & (md >= zero)
                & poses_finite
            )
            u_dir = d / jnp.where(d_norm > zero, d_norm, one)
            safe_md = jnp.where(input_ok, md, zero)
            s_pos, s_rot = _pose_to_pos_rot(pose_q)
            q_box = convex_core_aabb(
                eff_core, jnp.zeros((3,), dtype=dtype), s_rot
            ).astype(dtype)
            core_c0 = jnp.asarray(0.5, dtype=dtype) * (q_box[0] + q_box[1])
            core_ext = jnp.asarray(0.5, dtype=dtype) * (q_box[1] - q_box[0])
            a_ids, a_tn, a_cnt, ov1, _ = self._collect_level1_ray_actors(
                s_pos + core_c0,
                u_dir,
                safe_md,
                dyn_bvh,
                query_filter,
                expand_ext=core_ext,
            )
            cx_ids, cx_tn, cx_cnt, nc_ids, nc_tn, nc_cnt, ov2 = (
                self._expand_actor_candidates_ray(
                    a_ids,
                    a_tn,
                    a_cnt,
                    s_pos + core_c0,
                    u_dir,
                    safe_md,
                    s_poses,
                    shape_filter_ok,
                    expand_ext=core_ext,
                )
            )
            buf, stack_ov, nonconv = self._run_touch_loops(
                input_ok,
                cx_ids,
                cx_tn,
                cx_cnt,
                nc_ids,
                nc_tn,
                nc_cnt,
                ov1 | ov2,
                lambda s_idx: self._eval_packed_convex_sweep(
                    s_idx,
                    s_poses,
                    eff_core,
                    s_pos,
                    s_rot,
                    u_dir,
                    safe_md,
                    core_c0,
                    core_ext,
                    compute_mtd,
                ),
                lambda s_idx: self._eval_nonconvex_sweep(
                    s_idx,
                    s_poses,
                    eff_core,
                    s_pos,
                    s_rot,
                    u_dir,
                    safe_md,
                    compute_mtd,
                ),
                mode_,
                dtype,
                distance_cull=True,
            )
            fin = _touch_buffer_finalize(buf, input_ok, stack_ov, nonconv, mode_)
            return (*fin[:16], stack_ov, fin[16], input_ok, nonconv)

        (
            hit,
            dist,
            pos,
            norm,
            sid,
            aid,
            iov,
            t_val,
            t_dist,
            t_pos,
            t_norm,
            t_sid,
            t_aid,
            t_cnt,
            t_ov,
            mtd_out,
            s_ov,
            status,
            input_ok,
            nonconv,
        ) = jax.vmap(eval_one)(flat_sp, flat_d, flat_m)
        status_b = status.reshape(batch)
        adm = _query_admissibility(
            status_b,
            input_ok.reshape(batch),
            t_ov.reshape(batch),
            s_ov.reshape(batch),
            jnp.zeros(batch, dtype=jnp.bool_),
            nonconv.reshape(batch),
            f"scene-query.sweep:{self.prepared_id}",
            query_filter.filter_id,
            dtype,
        )
        return SceneSweepResult(
            hit=hit.reshape(batch),
            distance=dist.reshape(batch),
            position=pos.reshape((*batch, 3)),
            normal=norm.reshape((*batch, 3)),
            shape_id=sid.reshape(batch),
            actor_index=aid.reshape(batch),
            initial_overlap=iov.reshape(batch),
            mtd_depth=mtd_out.reshape(batch),
            touch_valid=t_val.reshape((*batch, mt)),
            touch_distances=t_dist.reshape((*batch, mt)),
            touch_positions=t_pos.reshape((*batch, mt, 3)),
            touch_normals=t_norm.reshape((*batch, mt, 3)),
            touch_shape_ids=t_sid.reshape((*batch, mt)),
            touch_actor_indices=t_aid.reshape((*batch, mt)),
            touch_count=t_cnt.reshape(batch),
            overflow=t_ov.reshape(batch),
            stack_overflow=s_ov.reshape(batch),
            status=status_b,
            admissibility=adm,
        )

    def _eval_packed_convex_overlap(
        self,
        s_idx: Array,
        poses: Array,
        query_core: ConvexCoreParameters,
        q_pos: Array,
        q_rot: Array,
        /,
    ) -> tuple[Array, Array]:
        pack = self.convex_core_pack
        if pack is None:
            raise ValueError("Missing convex_core_pack.")
        dtype = q_pos.dtype
        w_pos, w_rot = self._shape_world_pose(s_idx, poses, dtype)
        p_idx = self.shape_to_pack_index[s_idx]
        branch = self.convex_pack_kind_branch[p_idx]

        def make_branch(
            template: ConvexCoreParameters,
        ) -> Callable[[Array], tuple[Array, Array]]:
            def run(pi: Array) -> tuple[Array, Array]:
                target = _reconstruct_packed_core(pack, template, pi, dtype)
                return _overlap_convex_core_kernel(
                    target,
                    w_pos,
                    w_rot,
                    query_core,
                    q_pos,
                    q_rot,
                    self.plan.gjk_policy,
                    self.plan.epa_policy,
                )

            return run

        branches = [make_branch(t) for t in self.convex_pack_templates]
        if len(branches) == 1:
            return branches[0](p_idx)
        return jax.lax.switch(branch, branches, p_idx)

    def _eval_nonconvex_overlap(
        self,
        s_idx: Array,
        poses: Array,
        query_core: ConvexCoreParameters,
        q_pos: Array,
        q_rot: Array,
        /,
    ) -> tuple[Array, Array, Array]:
        dtype = q_pos.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        false = jnp.asarray(False, dtype=jnp.bool_)
        nc_slot = self.shape_to_nonconvex_index[s_idx]

        def make_branch(
            shape_i: int,
        ) -> Callable[[None], tuple[Array, Array, Array]]:
            entry = self.plan.shapes[shape_i]
            a_idx = self.shape_actor_indices[shape_i]
            hf_bvh = self.heightfield_bvhs[shape_i]
            hf_coords = self.heightfield_cell_coords[shape_i]

            def run(_unused: None) -> tuple[Array, Array, Array]:
                a_pos, a_rot = _pose_to_pos_rot(poses[a_idx])
                l_pos = entry.local_position.astype(dtype)
                l_rot = quaternion_rotation_matrix(entry.local_orientation.astype(dtype))
                w_pos, w_rot = _compose_world_pose(a_pos, a_rot, l_pos, l_rot)
                match entry.kind:
                    case "triangle-mesh":
                        if entry.triangle_mesh is None:
                            raise ValueError("Missing triangle_mesh payload.")
                        return _overlap_triangle_mesh_single(
                            entry.triangle_mesh,
                            w_pos,
                            w_rot,
                            query_core,
                            q_pos,
                            q_rot,
                            self.plan.traversal_stack_capacity,
                            self.plan.gjk_policy,
                        )
                    case "heightfield":
                        if entry.heightfield is None:
                            raise ValueError("Missing heightfield payload.")
                        return _overlap_heightfield_single(
                            entry.heightfield,
                            hf_bvh,
                            hf_coords,
                            w_pos,
                            w_rot,
                            query_core,
                            q_pos,
                            q_rot,
                            self.plan.traversal_stack_capacity,
                            self.plan.gjk_policy,
                        )
                    case "subgrid-sdf":
                        if entry.subgrid_sdf is None:
                            raise ValueError("Missing subgrid_sdf payload.")
                        p_loc = w_rot.T @ (q_pos - w_pos)
                        r_loc = w_rot.T @ q_rot
                        sd, _, _ = _sdf_core_min_point_local(
                            entry.subgrid_sdf, query_core, p_loc, r_loc
                        )
                        return sd <= zero, false, false
                    case "convex-core":
                        raise ValueError("Convex core dispatched to nonconvex branch.")
                    case _ as unreachable:
                        assert_never(unreachable)

            return run

        branches = [make_branch(si) for si in self.nonconvex_shape_indices]
        if len(branches) == 1:
            return branches[0](None)
        return jax.lax.switch(nc_slot, branches, None)

    @checked
    def overlap(
        self,
        query_core: ConvexCoreParameters,
        query_poses: ConvertibleToArray,
        scene_poses: ConvertibleToArray | None = None,
        *,
        query_filter: SceneQueryFilter = SceneQueryFilter(),
        mode: SceneQueryMode = "multi-touch",
    ) -> SceneOverlapResult:
        """Pure-JAX overlap query returning all overlapping shapes up to ``max_touches``."""
        mode_ = parse(mode, SceneQueryMode, "mode")
        qp = jnp.asarray(query_poses)
        if not jnp.issubdtype(qp.dtype, jnp.floating):
            qp = qp.astype(jnp.float64)
        dtype = qp.dtype
        if qp.ndim < 1 or qp.shape[-1] != 7:
            raise ValueError("query_poses must have shape (..., 7).")
        batch = qp.shape[:-1]
        s_poses, poses_finite = self._resolve_poses(scene_poses, dtype)
        dyn_bvh = self._active_dynamic_bvh(s_poses)
        shape_filter_ok = self._shape_filter_mask(query_filter)

        flat_qp = qp.reshape((-1, 7))
        zero = jnp.asarray(0.0, dtype=dtype)
        z3 = jnp.zeros((3,), dtype=dtype)
        mt = self.plan.max_touches

        def eval_one(pose_q: Array) -> tuple[Array, ...]:
            q_norm = safe_norm(pose_q[3:7])
            input_ok = jnp.all(jnp.isfinite(pose_q)) & (q_norm > zero) & poses_finite
            q_pos, q_rot = _pose_to_pos_rot(pose_q)
            q_box = convex_core_aabb(query_core, q_pos, q_rot).astype(dtype)
            a_ids, a_cnt, ov1, _ = self._collect_level1_box_actors(
                q_box[0], q_box[1], dyn_bvh, query_filter
            )
            cx_ids, cx_cnt, nc_ids, nc_cnt, ov2 = self._expand_actor_candidates_box(
                a_ids, a_cnt, q_box[0], q_box[1], s_poses, shape_filter_ok
            )
            cx_zeros = jnp.zeros((cx_ids.shape[0],), dtype=dtype)
            nc_zeros = jnp.zeros((nc_ids.shape[0],), dtype=dtype)

            def eval_cx(
                s_idx: Array,
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
                sh, snc = self._eval_packed_convex_overlap(
                    s_idx, s_poses, query_core, q_pos, q_rot
                )
                return sh, zero, z3, z3, sh, zero, snc

            def eval_nc(
                s_idx: Array,
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
                sh, ssov, snc = self._eval_nonconvex_overlap(
                    s_idx, s_poses, query_core, q_pos, q_rot
                )
                return sh, zero, z3, z3, sh, zero, ssov, snc

            buf, stack_ov, nonconv = self._run_touch_loops(
                input_ok,
                cx_ids,
                cx_zeros,
                cx_cnt,
                nc_ids,
                nc_zeros,
                nc_cnt,
                ov1 | ov2,
                eval_cx,
                eval_nc,
                mode_,
                dtype,
                distance_cull=False,
            )
            fin = _touch_buffer_finalize(buf, input_ok, stack_ov, nonconv, mode_)
            return (
                fin[0],
                fin[7],
                fin[11],
                fin[12],
                fin[13],
                fin[14],
                stack_ov,
                fin[16],
                input_ok,
                nonconv,
            )

        ov, t_val, t_sid, t_aid, t_cnt, t_ov, s_ov, status, input_ok, nonconv = jax.vmap(
            eval_one
        )(flat_qp)
        status_b = status.reshape(batch)
        adm = _query_admissibility(
            status_b,
            input_ok.reshape(batch),
            t_ov.reshape(batch),
            s_ov.reshape(batch),
            jnp.zeros(batch, dtype=jnp.bool_),
            nonconv.reshape(batch),
            f"scene-query.overlap:{self.prepared_id}",
            query_filter.filter_id,
            dtype,
        )
        return SceneOverlapResult(
            overlaps=ov.reshape(batch),
            touch_valid=t_val.reshape((*batch, mt)),
            touch_shape_ids=t_sid.reshape((*batch, mt)),
            touch_actor_indices=t_aid.reshape((*batch, mt)),
            touch_count=t_cnt.reshape(batch),
            overflow=t_ov.reshape(batch),
            stack_overflow=s_ov.reshape(batch),
            status=status_b,
            admissibility=adm,
        )

    def _eval_packed_convex_point_distance(
        self, s_idx: Array, poses: Array, point: Array, /
    ) -> tuple[Array, Array, Array]:
        pack = self.convex_core_pack
        if pack is None:
            raise ValueError("Missing convex_core_pack.")
        dtype = point.dtype
        w_pos, w_rot = self._shape_world_pose(s_idx, poses, dtype)
        p_idx = self.shape_to_pack_index[s_idx]
        branch = self.convex_pack_kind_branch[p_idx]

        def make_branch(
            template: ConvexCoreParameters,
        ) -> Callable[[Array], tuple[Array, Array, Array]]:
            def run(pi: Array) -> tuple[Array, Array, Array]:
                core = _reconstruct_packed_core(pack, template, pi, dtype)
                return _point_distance_convex_core_kernel(core, w_pos, w_rot, point)

            return run

        branches = [make_branch(t) for t in self.convex_pack_templates]
        if len(branches) == 1:
            return branches[0](p_idx)
        return jax.lax.switch(branch, branches, p_idx)

    def _eval_nonconvex_point_distance(
        self, s_idx: Array, poses: Array, point: Array, /
    ) -> tuple[Array, Array, Array, Array]:
        dtype = point.dtype
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        false = jnp.asarray(False, dtype=jnp.bool_)
        z3 = jnp.zeros((3,), dtype=dtype)
        nc_slot = self.shape_to_nonconvex_index[s_idx]

        def make_branch(
            shape_i: int,
        ) -> Callable[[None], tuple[Array, Array, Array, Array]]:
            entry = self.plan.shapes[shape_i]
            a_idx = self.shape_actor_indices[shape_i]
            hf_bvh = self.heightfield_bvhs[shape_i]
            hf_coords = self.heightfield_cell_coords[shape_i]

            def run(_unused: None) -> tuple[Array, Array, Array, Array]:
                a_pos, a_rot = _pose_to_pos_rot(poses[a_idx])
                l_pos = entry.local_position.astype(dtype)
                l_rot = quaternion_rotation_matrix(entry.local_orientation.astype(dtype))
                w_pos, w_rot = _compose_world_pose(a_pos, a_rot, l_pos, l_rot)
                p_loc = w_rot.T @ (point - w_pos)
                match entry.kind:
                    case "triangle-mesh":
                        if entry.triangle_mesh is None:
                            raise ValueError("Missing triangle_mesh payload.")
                        dist, cp_l, n_l, t_ov, _, _ = _mesh_nearest_triangle_bvh(
                            entry.triangle_mesh, p_loc, self.plan.traversal_stack_capacity
                        )
                        return dist, w_pos + w_rot @ cp_l, w_rot @ n_l, t_ov
                    case "heightfield":
                        if entry.heightfield is None:
                            raise ValueError("Missing heightfield payload.")
                        if hf_bvh is None or hf_coords is None:
                            return inf, z3, z3, false
                        sd, cp_l, n_l, c_ov, _, _ = _heightfield_nearest_cell_bvh(
                            entry.heightfield,
                            hf_bvh,
                            hf_coords,
                            p_loc,
                            self.plan.traversal_stack_capacity,
                        )
                        return sd, w_pos + w_rot @ cp_l, w_rot @ n_l, c_ov
                    case "subgrid-sdf":
                        if entry.subgrid_sdf is None:
                            raise ValueError("Missing subgrid_sdf payload.")
                        res = sample_quantized_subgrid_sdf(entry.subgrid_sdf, p_loc)
                        sd = res.distance.astype(dtype)
                        n_l = res.normal.astype(dtype)
                        cp_l = p_loc - sd * n_l
                        return sd, w_pos + w_rot @ cp_l, w_rot @ n_l, false
                    case "convex-core":
                        raise ValueError("Convex core dispatched to nonconvex branch.")
                    case _ as unreachable:
                        assert_never(unreachable)

            return run

        branches = [make_branch(si) for si in self.nonconvex_shape_indices]
        if len(branches) == 1:
            return branches[0](None)
        return jax.lax.switch(nc_slot, branches, None)

    def _run_point_distance_loops(
        self,
        pt: Array,
        s_poses: Array,
        input_ok: Array,
        cx_ids: Array,
        cx_d2s: Array,
        cx_cnt: Array,
        nc_ids: Array,
        nc_d2s: Array,
        nc_cnt: Array,
        stack_ov: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        dtype = pt.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        eps = jnp.asarray(1.0e-9, dtype=dtype)
        zero_i = jnp.int32(0)
        one_i = jnp.int32(1)
        best_sd = inf
        best_cp = jnp.zeros((3,), dtype=dtype)
        best_n = jnp.zeros((3,), dtype=dtype)
        best_sid = jnp.int32(-1)
        best_aid = jnp.int32(-1)

        if self.convex_core_pack is not None:

            def cx_cond(
                carry: tuple[Array, Array, Array, Array, Array, Array],
            ) -> Array:
                return input_ok & (~stack_ov) & (carry[0] < cx_cnt)

            def cx_body(
                carry: tuple[Array, Array, Array, Array, Array, Array],
            ) -> tuple[Array, Array, Array, Array, Array, Array]:
                k, b_sd, b_cp, b_n, b_sid, b_aid = carry
                s_idx = jnp.maximum(cx_ids[k], zero_i)
                prune_lim = jnp.where(b_sd <= zero, zero, (b_sd + eps) * (b_sd + eps))
                skip = jnp.isfinite(b_sd) & (cx_d2s[k] > prune_lim)
                sd, cp, n_w = jax.lax.cond(
                    skip,
                    lambda _unused: (
                        inf,
                        jnp.zeros((3,), dtype=dtype),
                        jnp.zeros((3,), dtype=dtype),
                    ),
                    lambda _unused: self._eval_packed_convex_point_distance(
                        s_idx, s_poses, pt
                    ),
                    None,
                )
                sid = self.shape_ids_arr[s_idx]
                aid = self.shape_actor_ids_arr[s_idx]
                better = (sd < b_sd) | ((sd == b_sd) & (sid < b_sid))
                return (
                    k + one_i,
                    jnp.where(better, sd, b_sd),
                    jnp.where(better, cp, b_cp),
                    jnp.where(better, n_w, b_n),
                    jnp.where(better, sid, b_sid),
                    jnp.where(better, aid, b_aid),
                )

            _, best_sd, best_cp, best_n, best_sid, best_aid = jax.lax.while_loop(
                cx_cond,
                cx_body,
                (zero_i, best_sd, best_cp, best_n, best_sid, best_aid),
            )

        if self.nonconvex_shape_indices:

            def nc_cond(
                carry: tuple[Array, Array, Array, Array, Array, Array, Array],
            ) -> Array:
                return input_ok & (~carry[6]) & (carry[0] < nc_cnt)

            def nc_body(
                carry: tuple[Array, Array, Array, Array, Array, Array, Array],
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
                k, b_sd, b_cp, b_n, b_sid, b_aid, sov = carry
                s_idx = jnp.maximum(nc_ids[k], zero_i)
                prune_lim = jnp.where(b_sd <= zero, zero, (b_sd + eps) * (b_sd + eps))
                skip = jnp.isfinite(b_sd) & (nc_d2s[k] > prune_lim)
                sd, cp, n_w, s_ov = jax.lax.cond(
                    skip,
                    lambda _unused: (
                        inf,
                        jnp.zeros((3,), dtype=dtype),
                        jnp.zeros((3,), dtype=dtype),
                        jnp.asarray(False, dtype=jnp.bool_),
                    ),
                    lambda _unused: self._eval_nonconvex_point_distance(
                        s_idx, s_poses, pt
                    ),
                    None,
                )
                sid = self.shape_ids_arr[s_idx]
                aid = self.shape_actor_ids_arr[s_idx]
                better = (~s_ov) & ((sd < b_sd) | ((sd == b_sd) & (sid < b_sid)))
                return (
                    k + one_i,
                    jnp.where(better, sd, b_sd),
                    jnp.where(better, cp, b_cp),
                    jnp.where(better, n_w, b_n),
                    jnp.where(better, sid, b_sid),
                    jnp.where(better, aid, b_aid),
                    sov | s_ov,
                )

            _, best_sd, best_cp, best_n, best_sid, best_aid, stack_ov = (
                jax.lax.while_loop(
                    nc_cond,
                    nc_body,
                    (zero_i, best_sd, best_cp, best_n, best_sid, best_aid, stack_ov),
                )
            )
        return best_sd, best_cp, best_n, best_sid, best_aid, stack_ov

    @checked
    def point_distance(
        self,
        points: ConvertibleToArray,
        scene_poses: ConvertibleToArray | None = None,
        *,
        query_filter: SceneQueryFilter = SceneQueryFilter(),
    ) -> ScenePointDistanceResult:
        """Pure-JAX closest point and signed/unsigned distance query."""
        pts = jnp.asarray(points)
        if not jnp.issubdtype(pts.dtype, jnp.floating):
            pts = pts.astype(jnp.float64)
        dtype = pts.dtype
        if pts.ndim < 1 or pts.shape[-1] != 3:
            raise ValueError("points must have shape (..., 3).")
        batch = pts.shape[:-1]
        s_poses, poses_finite = self._resolve_poses(scene_poses, dtype)
        dyn_bvh = self._active_dynamic_bvh(s_poses)
        shape_filter_ok = self._shape_filter_mask(query_filter)

        flat_p = pts.reshape((-1, 3))
        zero = jnp.asarray(0.0, dtype=dtype)
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        neg_one_i = jnp.int32(-1)

        def eval_one(pt: Array) -> tuple[Array, ...]:
            input_ok = jnp.all(jnp.isfinite(pt)) & poses_finite
            a_ids, a_d2, a_cnt, best_u2, ov1, _ = self._collect_level1_nearest_actors(
                pt, dyn_bvh, query_filter, shape_filter_ok
            )
            cx_ids, cx_d2s, cx_cnt, nc_ids, nc_d2s, nc_cnt, ov2 = (
                self._expand_actor_candidates_nearest(
                    a_ids, a_d2, a_cnt, best_u2, pt, s_poses, shape_filter_ok
                )
            )
            best_sd, best_cp, best_n, best_sid, best_aid, stack_ov = (
                self._run_point_distance_loops(
                    pt,
                    s_poses,
                    input_ok,
                    cx_ids,
                    cx_d2s,
                    cx_cnt,
                    nc_ids,
                    nc_d2s,
                    nc_cnt,
                    ov1 | ov2,
                )
            )
            valid = input_ok & (~stack_ov) & jnp.isfinite(best_sd)
            dist = jnp.where(valid, jnp.maximum(best_sd, zero), inf)
            sd_out = jnp.where(valid, best_sd, inf)
            cp_out = jnp.where(valid, best_cp, zero)
            n_out = jnp.where(valid, best_n, zero)
            inside = valid & (best_sd <= zero)
            sid_out = jnp.where(valid, best_sid, neg_one_i)
            aid_out = jnp.where(valid, best_aid, neg_one_i)
            status = jnp.where(
                ~input_ok,
                jnp.asarray(SceneQueryStatus.INVALID_INPUT.value, dtype=jnp.int32),
                jnp.where(
                    stack_ov,
                    jnp.asarray(SceneQueryStatus.STACK_OVERFLOW.value, dtype=jnp.int32),
                    jnp.where(
                        valid,
                        jnp.asarray(SceneQueryStatus.HIT.value, dtype=jnp.int32),
                        jnp.asarray(SceneQueryStatus.MISS.value, dtype=jnp.int32),
                    ),
                ),
            )
            return (
                dist,
                sd_out,
                cp_out,
                n_out,
                inside,
                sid_out,
                aid_out,
                valid,
                stack_ov,
                status,
                input_ok,
            )

        dist, sd, cp, n_w, inside, sid, aid, valid, s_ov, status, input_ok = jax.vmap(
            eval_one
        )(flat_p)
        status_b = status.reshape(batch)
        adm = _query_admissibility(
            status_b,
            input_ok.reshape(batch),
            jnp.zeros(batch, dtype=jnp.bool_),
            s_ov.reshape(batch),
            jnp.zeros(batch, dtype=jnp.bool_),
            jnp.zeros(batch, dtype=jnp.bool_),
            f"scene-query.point_distance:{self.prepared_id}",
            query_filter.filter_id,
            dtype,
        )
        return ScenePointDistanceResult(
            distance=dist.reshape(batch),
            signed_distance=sd.reshape(batch),
            closest_point=cp.reshape((*batch, 3)),
            normal=n_w.reshape((*batch, 3)),
            inside=inside.reshape(batch),
            shape_id=sid.reshape(batch),
            actor_index=aid.reshape(batch),
            valid=valid.reshape(batch),
            stack_overflow=s_ov.reshape(batch),
            status=status_b,
            admissibility=adm,
        )

    def _eval_packed_convex_penetration(
        self,
        s_idx: Array,
        poses: Array,
        query_core: ConvexCoreParameters,
        q_pos: Array,
        q_rot: Array,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        pack = self.convex_core_pack
        if pack is None:
            raise ValueError("Missing convex_core_pack.")
        dtype = q_pos.dtype
        w_pos, w_rot = self._shape_world_pose(s_idx, poses, dtype)
        p_idx = self.shape_to_pack_index[s_idx]
        branch = self.convex_pack_kind_branch[p_idx]

        def make_branch(
            template: ConvexCoreParameters,
        ) -> Callable[[Array], tuple[Array, Array, Array, Array]]:
            def run(pi: Array) -> tuple[Array, Array, Array, Array]:
                target = _reconstruct_packed_core(pack, template, pi, dtype)
                return _penetration_convex_core_kernel(
                    target,
                    w_pos,
                    w_rot,
                    query_core,
                    q_pos,
                    q_rot,
                    self.plan.gjk_policy,
                    self.plan.epa_policy,
                )

            return run

        branches = [make_branch(t) for t in self.convex_pack_templates]
        if len(branches) == 1:
            return branches[0](p_idx)
        return jax.lax.switch(branch, branches, p_idx)

    def _eval_nonconvex_penetration(
        self,
        s_idx: Array,
        poses: Array,
        query_core: ConvexCoreParameters,
        q_pos: Array,
        q_rot: Array,
        /,
    ) -> tuple[Array, Array, Array, Array]:
        dtype = q_pos.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        false = jnp.asarray(False, dtype=jnp.bool_)
        true = jnp.asarray(True, dtype=jnp.bool_)
        z3 = jnp.zeros((3,), dtype=dtype)
        nc_slot = self.shape_to_nonconvex_index[s_idx]

        def make_branch(
            shape_i: int,
        ) -> Callable[[None], tuple[Array, Array, Array, Array]]:
            entry = self.plan.shapes[shape_i]
            a_idx = self.shape_actor_indices[shape_i]

            def run(_unused: None) -> tuple[Array, Array, Array, Array]:
                a_pos, a_rot = _pose_to_pos_rot(poses[a_idx])
                l_pos = entry.local_position.astype(dtype)
                l_rot = quaternion_rotation_matrix(entry.local_orientation.astype(dtype))
                w_pos, w_rot = _compose_world_pose(a_pos, a_rot, l_pos, l_rot)
                match entry.kind:
                    case "subgrid-sdf":
                        if entry.subgrid_sdf is None:
                            raise ValueError("Missing subgrid_sdf payload.")
                        p_loc = w_rot.T @ (q_pos - w_pos)
                        r_loc = w_rot.T @ q_rot
                        sd, n_loc, _ = _sdf_core_min_point_local(
                            entry.subgrid_sdf, query_core, p_loc, r_loc
                        )
                        pen = sd < zero
                        depth = jnp.where(pen, -sd, zero)
                        push_dir = jnp.where(pen, w_rot @ n_loc, z3)
                        return pen, push_dir, depth, false
                    case "triangle-mesh" | "heightfield":
                        return false, z3, zero, true
                    case "convex-core":
                        raise ValueError("Convex core dispatched to nonconvex branch.")
                    case _ as unreachable:
                        assert_never(unreachable)

            return run

        branches = [make_branch(si) for si in self.nonconvex_shape_indices]
        if len(branches) == 1:
            return branches[0](None)
        return jax.lax.switch(nc_slot, branches, None)

    def _run_penetration_loops(
        self,
        query_core: ConvexCoreParameters,
        q_pos: Array,
        q_rot: Array,
        s_poses: Array,
        input_ok: Array,
        cx_ids: Array,
        cx_cnt: Array,
        nc_ids: Array,
        nc_cnt: Array,
        stack_ov: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        dtype = q_pos.dtype
        false = jnp.asarray(False, dtype=jnp.bool_)
        zero_i = jnp.int32(0)
        one_i = jnp.int32(1)
        best_pen = false
        best_dir = jnp.zeros((3,), dtype=dtype)
        best_dep = jnp.asarray(-1.0, dtype=dtype)
        best_sid = jnp.int32(-1)
        best_aid = jnp.int32(-1)
        any_unsup = false
        any_nonconv = false

        if self.convex_core_pack is not None:

            def cx_cond(
                carry: tuple[Array, Array, Array, Array, Array, Array, Array],
            ) -> Array:
                return input_ok & (~stack_ov) & (carry[0] < cx_cnt)

            def cx_body(
                carry: tuple[Array, Array, Array, Array, Array, Array, Array],
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
                k, b_pen, b_dir, b_dep, b_sid, b_aid, nc_acc = carry
                s_idx = jnp.maximum(cx_ids[k], zero_i)
                p_hit, p_dir, p_dep, p_nc = self._eval_packed_convex_penetration(
                    s_idx, s_poses, query_core, q_pos, q_rot
                )
                sid = self.shape_ids_arr[s_idx]
                aid = self.shape_actor_ids_arr[s_idx]
                better = p_hit & (
                    (~b_pen) | (p_dep > b_dep) | ((p_dep == b_dep) & (sid < b_sid))
                )
                return (
                    k + one_i,
                    b_pen | p_hit,
                    jnp.where(better, p_dir, b_dir),
                    jnp.where(better, p_dep, b_dep),
                    jnp.where(better, sid, b_sid),
                    jnp.where(better, aid, b_aid),
                    nc_acc | p_nc,
                )

            _, best_pen, best_dir, best_dep, best_sid, best_aid, any_nonconv = (
                jax.lax.while_loop(
                    cx_cond,
                    cx_body,
                    (
                        zero_i,
                        best_pen,
                        best_dir,
                        best_dep,
                        best_sid,
                        best_aid,
                        any_nonconv,
                    ),
                )
            )

        if self.nonconvex_shape_indices:

            def nc_cond(
                carry: tuple[Array, Array, Array, Array, Array, Array, Array],
            ) -> Array:
                return input_ok & (~stack_ov) & (carry[0] < nc_cnt)

            def nc_body(
                carry: tuple[Array, Array, Array, Array, Array, Array, Array],
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
                k, b_pen, b_dir, b_dep, b_sid, b_aid, unsup_acc = carry
                s_idx = jnp.maximum(nc_ids[k], zero_i)
                p_hit, p_dir, p_dep, p_unsup = self._eval_nonconvex_penetration(
                    s_idx, s_poses, query_core, q_pos, q_rot
                )
                sid = self.shape_ids_arr[s_idx]
                aid = self.shape_actor_ids_arr[s_idx]
                better = p_hit & (
                    (~b_pen) | (p_dep > b_dep) | ((p_dep == b_dep) & (sid < b_sid))
                )
                return (
                    k + one_i,
                    b_pen | p_hit,
                    jnp.where(better, p_dir, b_dir),
                    jnp.where(better, p_dep, b_dep),
                    jnp.where(better, sid, b_sid),
                    jnp.where(better, aid, b_aid),
                    unsup_acc | p_unsup,
                )

            _, best_pen, best_dir, best_dep, best_sid, best_aid, any_unsup = (
                jax.lax.while_loop(
                    nc_cond,
                    nc_body,
                    (
                        zero_i,
                        best_pen,
                        best_dir,
                        best_dep,
                        best_sid,
                        best_aid,
                        any_unsup,
                    ),
                )
            )
        return best_pen, best_dir, best_dep, best_sid, best_aid, any_unsup, any_nonconv

    @checked
    def compute_penetration(
        self,
        query_core: ConvexCoreParameters,
        query_poses: ConvertibleToArray,
        scene_poses: ConvertibleToArray | None = None,
        *,
        query_filter: SceneQueryFilter = SceneQueryFilter(),
    ) -> ScenePenetrationResult:
        """Compute deepest MTD push-out direction and nonnegative depth via EPA / SDF gradient."""
        qp = jnp.asarray(query_poses)
        if not jnp.issubdtype(qp.dtype, jnp.floating):
            qp = qp.astype(jnp.float64)
        dtype = qp.dtype
        if qp.ndim < 1 or qp.shape[-1] != 7:
            raise ValueError("query_poses must have shape (..., 7).")
        batch = qp.shape[:-1]
        s_poses, poses_finite = self._resolve_poses(scene_poses, dtype)
        dyn_bvh = self._active_dynamic_bvh(s_poses)
        shape_filter_ok = self._shape_filter_mask(query_filter)

        flat_qp = qp.reshape((-1, 7))
        zero = jnp.asarray(0.0, dtype=dtype)
        neg_one_i = jnp.int32(-1)

        def eval_one(pose_q: Array) -> tuple[Array, ...]:
            q_norm = safe_norm(pose_q[3:7])
            input_ok = jnp.all(jnp.isfinite(pose_q)) & (q_norm > zero) & poses_finite
            q_pos, q_rot = _pose_to_pos_rot(pose_q)
            q_box = convex_core_aabb(query_core, q_pos, q_rot).astype(dtype)
            a_ids, a_cnt, ov1, _ = self._collect_level1_box_actors(
                q_box[0], q_box[1], dyn_bvh, query_filter
            )
            cx_ids, cx_cnt, nc_ids, nc_cnt, ov2 = self._expand_actor_candidates_box(
                a_ids, a_cnt, q_box[0], q_box[1], s_poses, shape_filter_ok
            )
            stack_ov = ov1 | ov2
            best_pen, best_dir, best_dep, best_sid, best_aid, any_unsup, any_nonconv = (
                self._run_penetration_loops(
                    query_core,
                    q_pos,
                    q_rot,
                    s_poses,
                    input_ok,
                    cx_ids,
                    cx_cnt,
                    nc_ids,
                    nc_cnt,
                    stack_ov,
                )
            )
            fail = (~input_ok) | stack_ov | any_unsup | any_nonconv
            is_pen = best_pen & (~fail)
            out_dir = jnp.where(is_pen, best_dir, jnp.zeros((3,), dtype=dtype))
            out_dep = jnp.where(is_pen, best_dep, zero)
            sid_out = jnp.where(is_pen, best_sid, neg_one_i)
            aid_out = jnp.where(is_pen, best_aid, neg_one_i)
            status = jnp.where(
                ~input_ok,
                jnp.asarray(SceneQueryStatus.INVALID_INPUT.value, dtype=jnp.int32),
                jnp.where(
                    stack_ov,
                    jnp.asarray(SceneQueryStatus.STACK_OVERFLOW.value, dtype=jnp.int32),
                    jnp.where(
                        any_unsup,
                        jnp.asarray(
                            SceneQueryStatus.UNSUPPORTED_SHAPE.value, dtype=jnp.int32
                        ),
                        jnp.where(
                            any_nonconv,
                            jnp.asarray(
                                SceneQueryStatus.NONCONVERGED.value, dtype=jnp.int32
                            ),
                            jnp.where(
                                is_pen,
                                jnp.asarray(SceneQueryStatus.HIT.value, dtype=jnp.int32),
                                jnp.asarray(SceneQueryStatus.MISS.value, dtype=jnp.int32),
                            ),
                        ),
                    ),
                ),
            )
            return (
                is_pen,
                out_dir,
                out_dep,
                sid_out,
                aid_out,
                stack_ov,
                any_unsup,
                status,
                input_ok,
                any_nonconv,
            )

        pen, direction, depth, sid, aid, s_ov, unsup, status, input_ok, nonconv = (
            jax.vmap(eval_one)(flat_qp)
        )
        status_b = status.reshape(batch)
        adm = _query_admissibility(
            status_b,
            input_ok.reshape(batch),
            jnp.zeros(batch, dtype=jnp.bool_),
            s_ov.reshape(batch),
            unsup.reshape(batch),
            nonconv.reshape(batch),
            f"scene-query.compute_penetration:{self.prepared_id}",
            query_filter.filter_id,
            dtype,
        )
        return ScenePenetrationResult(
            penetrating=pen.reshape(batch),
            direction=direction.reshape((*batch, 3)),
            depth=depth.reshape(batch),
            shape_id=sid.reshape(batch),
            actor_index=aid.reshape(batch),
            stack_overflow=s_ov.reshape(batch),
            unsupported_encountered=unsup.reshape(batch),
            status=status_b,
            admissibility=adm,
        )


def _build_heightfield_cell_bvh_host(
    hf: HeightFieldGeometrySpec,
    bvh_policy: BVHBuildPolicy,
    dtype: jnp.dtype,
    /,
) -> tuple[PackedBVH | None, Array | None, bool]:
    h_host = np.asarray(jax.device_get(hf.heights), dtype=np.float64) * hf.height_scale
    holes = np.asarray(jax.device_get(hf.hole_mask), dtype=np.bool_)
    solid_coords = np.argwhere(~holes).astype(np.int32)
    if solid_coords.shape[0] == 0:
        return None, None, False
    rr = solid_coords[:, 0]
    cc = solid_coords[:, 1]
    z_vals = np.stack(
        (
            h_host[rr, cc],
            h_host[rr + 1, cc],
            h_host[rr + 1, cc + 1],
            h_host[rr, cc + 1],
        ),
        axis=-1,
    )
    c_min = np.stack(
        (
            rr.astype(np.float64) * hf.row_scale,
            cc.astype(np.float64) * hf.column_scale,
            np.min(z_vals, axis=-1) - hf.thickness,
        ),
        axis=-1,
    )
    c_max = np.stack(
        (
            (rr + 1).astype(np.float64) * hf.row_scale,
            (cc + 1).astype(np.float64) * hf.column_scale,
            np.max(z_vals, axis=-1),
        ),
        axis=-1,
    )
    return (
        prepare_bvh(c_min, c_max, policy=bvh_policy, dtype=dtype),
        jnp.asarray(solid_coords, dtype=jnp.int32),
        True,
    )


def _make_template_core(
    kind: ConvexCoreKind,
    pack: ConvexCorePack,
    dtype: jnp.dtype,
    /,
) -> ConvexCoreParameters:
    if kind == "polytope":
        return ConvexCoreParameters(
            "polytope",
            jnp.zeros((3,), dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
            vertices=jnp.zeros((pack.max_vertices_per_polytope, 3), dtype=dtype),
            faces=jnp.zeros((pack.max_faces_per_polytope, 3), dtype=jnp.int32),
            dtype=dtype,
        )
    if kind == "ellipsoid":
        return ConvexCoreParameters(
            "ellipsoid",
            jnp.ones((3,), dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
            dtype=dtype,
        )
    return ConvexCoreParameters(
        kind,
        jnp.zeros((3,), dtype=dtype),
        jnp.asarray(0.0, dtype=dtype),
        dtype=dtype,
    )


def _prepare_convex_pack_and_indices(
    shapes: tuple[SceneShapeEntry, ...], dtype: jnp.dtype, /
) -> tuple[
    ConvexCorePack | None,
    tuple[ConvexCoreParameters, ...],
    Array,
    Array,
    tuple[int, ...],
    Array,
]:
    cx_cores: list[ConvexCoreParameters] = []
    shape_to_pack = np.full((len(shapes),), -1, dtype=np.int32)
    shape_to_nc = np.full((len(shapes),), -1, dtype=np.int32)
    nc_indices: list[int] = []
    for s_idx, entry in enumerate(shapes):
        if entry.kind == "convex-core":
            if entry.convex_core is None:
                raise ValueError("Missing convex_core payload.")
            shape_to_pack[s_idx] = len(cx_cores)
            cx_cores.append(entry.convex_core)
        else:
            shape_to_nc[s_idx] = len(nc_indices)
            nc_indices.append(s_idx)

    if not cx_cores:
        return (
            None,
            (),
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.asarray(shape_to_pack, dtype=jnp.int32),
            tuple(nc_indices),
            jnp.asarray(shape_to_nc, dtype=jnp.int32),
        )

    pack = ConvexCorePack.from_cores(cx_cores, dtype=dtype)
    distinct_kinds: list[ConvexCoreKind] = []
    kind_to_branch: dict[ConvexCoreKind, int] = {}
    branch_idx = np.empty((len(cx_cores),), dtype=np.int32)
    for i, core in enumerate(cx_cores):
        slot = kind_to_branch.get(core.kind)
        if slot is None:
            slot = len(distinct_kinds)
            distinct_kinds.append(core.kind)
            kind_to_branch[core.kind] = slot
        branch_idx[i] = slot
    templates = tuple(_make_template_core(k, pack, dtype) for k in distinct_kinds)
    return (
        pack,
        templates,
        jnp.asarray(branch_idx, dtype=jnp.int32),
        jnp.asarray(shape_to_pack, dtype=jnp.int32),
        tuple(nc_indices),
        jnp.asarray(shape_to_nc, dtype=jnp.int32),
    )


def _prepare_compound_and_heightfield_bvhs_host(
    plan: SceneQueryPlan,
    actor_shapes: tuple[tuple[int, ...], ...],
    bvh_policy: BVHBuildPolicy,
    dtype: jnp.dtype,
    /,
) -> tuple[
    tuple[PackedBVH | None, ...],
    tuple[int, ...],
    np.ndarray,
    int,
    tuple[PackedBVH | None, ...],
    tuple[Array | None, ...],
    np.ndarray,
]:
    compound_bvhs: list[PackedBVH | None] = []
    compound_actors: list[int] = []
    actor_to_comp = np.full((plan.actor_count,), -1, dtype=np.int32)
    max_comp = 1
    for a_idx in range(plan.actor_count):
        s_tuple = actor_shapes[a_idx]
        if len(s_tuple) <= 1:
            compound_bvhs.append(None)
            continue
        actor_to_comp[a_idx] = len(compound_actors)
        compound_actors.append(a_idx)
        max_comp = max(max_comp, len(s_tuple))
        c_mins: list[np.ndarray] = []
        c_maxs: list[np.ndarray] = []
        for s_idx in s_tuple:
            lo, hi = _shape_actor_local_aabb(plan.shapes[s_idx], dtype)
            c_mins.append(np.asarray(jax.device_get(lo), dtype=np.float64))
            c_maxs.append(np.asarray(jax.device_get(hi), dtype=np.float64))
        compound_bvhs.append(
            prepare_bvh(
                np.stack(c_mins, axis=0),
                np.stack(c_maxs, axis=0),
                policy=bvh_policy,
                dtype=dtype,
            )
        )

    hf_bvhs: list[PackedBVH | None] = []
    hf_coords: list[Array | None] = []
    shape_nonempty: list[bool] = []
    for entry in plan.shapes:
        if entry.kind == "heightfield":
            if entry.heightfield is None:
                raise ValueError("Missing heightfield payload.")
            hb, hc, nonempty = _build_heightfield_cell_bvh_host(
                entry.heightfield, bvh_policy, dtype
            )
            hf_bvhs.append(hb)
            hf_coords.append(hc)
            shape_nonempty.append(nonempty)
        else:
            hf_bvhs.append(None)
            hf_coords.append(None)
            shape_nonempty.append(True)

    actor_nonempty = np.asarray(
        [all(shape_nonempty[s_idx] for s_idx in s_tuple) for s_tuple in actor_shapes],
        dtype=np.bool_,
    )
    return (
        tuple(compound_bvhs),
        tuple(compound_actors),
        actor_to_comp,
        max_comp,
        tuple(hf_bvhs),
        tuple(hf_coords),
        actor_nonempty,
    )


@checked
def prepare_scene_query(plan: SceneQueryPlan, /) -> PreparedSceneQuery:
    """Build Level-1 static/dynamic SAH BVHs, Level-2 compound/heightfield BVHs, and ConvexCorePack."""
    dtype = plan.initial_poses.dtype
    bvh_policy = BVHBuildPolicy(kind=BVHBuildKind.SAH, leaf_size=plan.bvh_leaf_size)

    actor_shape_lists: list[list[int]] = [[] for _ in range(plan.actor_count)]
    actor_static: list[bool] = [True] * plan.actor_count
    for s_idx, (entry, a_idx) in enumerate(
        zip(plan.shapes, plan.resolved_actor_indices, strict=True)
    ):
        actor_shape_lists[a_idx].append(s_idx)
        actor_static[a_idx] = entry.is_static
    if any(len(lst) == 0 for lst in actor_shape_lists):
        raise ValueError(
            "Every actor index in [0, actor_count) must own at least one shape."
        )
    actor_shapes = tuple(tuple(lst) for lst in actor_shape_lists)
    static_actors = tuple(i for i in range(plan.actor_count) if actor_static[i])
    dynamic_actors = tuple(i for i in range(plan.actor_count) if not actor_static[i])

    static_bvh: PackedBVH | None = None
    if static_actors:
        s_min, s_max = _compute_actor_world_aabbs(
            plan.shapes, actor_shapes, static_actors, plan.initial_poses
        )
        static_bvh = prepare_bvh(
            np.asarray(jax.device_get(s_min)),
            np.asarray(jax.device_get(s_max)),
            policy=bvh_policy,
            dtype=dtype,
        )

    dynamic_bvh: PackedBVH | None = None
    if dynamic_actors:
        d_min, d_max = _compute_actor_world_aabbs(
            plan.shapes, actor_shapes, dynamic_actors, plan.initial_poses
        )
        dynamic_bvh = prepare_bvh(
            np.asarray(jax.device_get(d_min)),
            np.asarray(jax.device_get(d_max)),
            policy=bvh_policy,
            dtype=dtype,
        )

    (
        compound_bvhs,
        compound_actors,
        actor_to_comp,
        max_comp,
        hf_bvhs,
        hf_coords,
        actor_nonempty,
    ) = _prepare_compound_and_heightfield_bvhs_host(plan, actor_shapes, bvh_policy, dtype)
    (
        cx_pack,
        cx_templates,
        cx_kind_branch,
        shape_to_pack,
        nc_indices,
        shape_to_nc,
    ) = _prepare_convex_pack_and_indices(plan.shapes, dtype)

    offsets = np.empty((plan.actor_count,), dtype=np.int32)
    counts = np.empty((plan.actor_count,), dtype=np.int32)
    pool: list[int] = []
    for a_idx, s_tuple in enumerate(actor_shapes):
        offsets[a_idx] = len(pool)
        counts[a_idx] = len(s_tuple)
        pool.extend(s_tuple)

    dyn_cx_s: list[int] = []
    dyn_cx_la: list[int] = []
    dyn_nc_pairs: list[tuple[int, int]] = []
    for local_d, a_idx in enumerate(dynamic_actors):
        for s_idx in actor_shapes[a_idx]:
            if plan.shapes[s_idx].kind == "convex-core":
                dyn_cx_s.append(s_idx)
                dyn_cx_la.append(local_d)
            else:
                dyn_nc_pairs.append((local_d, s_idx))

    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-scene-query",
            "plan": plan.plan_id,
            "static_actors": list(static_actors),
            "dynamic_actors": list(dynamic_actors),
            "compound_counts": [len(lst) for lst in actor_shapes],
        }
    )
    return PreparedSceneQuery(
        plan=plan,
        reference_poses=plan.initial_poses,
        static_bvh=static_bvh,
        dynamic_bvh=dynamic_bvh,
        compound_bvhs=compound_bvhs,
        heightfield_bvhs=hf_bvhs,
        heightfield_cell_coords=hf_coords,
        convex_core_pack=cx_pack,
        convex_pack_templates=cx_templates,
        convex_pack_kind_branch=cx_kind_branch,
        shape_to_pack_index=shape_to_pack,
        shape_to_nonconvex_index=shape_to_nc,
        shape_local_positions=jnp.stack(
            [e.local_position.astype(dtype) for e in plan.shapes], axis=0
        ),
        shape_local_orientations=jnp.stack(
            [e.local_orientation.astype(dtype) for e in plan.shapes], axis=0
        ),
        shape_filter_words=jnp.stack([e.filter_words for e in plan.shapes], axis=0),
        shape_is_static_arr=jnp.asarray(
            [e.is_static for e in plan.shapes], dtype=jnp.bool_
        ),
        shape_actor_ids_arr=jnp.asarray(plan.resolved_actor_indices, dtype=jnp.int32),
        shape_ids_arr=jnp.asarray(plan.resolved_shape_ids, dtype=jnp.int32),
        actor_is_static_arr=jnp.asarray(actor_static, dtype=jnp.bool_),
        actor_shape_offsets=jnp.asarray(offsets, dtype=jnp.int32),
        actor_shape_counts=jnp.asarray(counts, dtype=jnp.int32),
        actor_shape_pool=jnp.asarray(pool, dtype=jnp.int32),
        actor_to_compound_index=jnp.asarray(actor_to_comp, dtype=jnp.int32),
        actor_nonempty_arr=jnp.asarray(actor_nonempty, dtype=jnp.bool_),
        static_actor_ids_arr=jnp.asarray(static_actors, dtype=jnp.int32),
        dynamic_actor_ids_arr=jnp.asarray(dynamic_actors, dtype=jnp.int32),
        dyn_convex_shape_ids=jnp.asarray(dyn_cx_s, dtype=jnp.int32),
        dyn_convex_local_actor_ids=jnp.asarray(dyn_cx_la, dtype=jnp.int32),
        dyn_nonconvex_pairs=tuple(dyn_nc_pairs),
        static_actor_indices=static_actors,
        dynamic_actor_indices=dynamic_actors,
        compound_actor_indices=compound_actors,
        max_compound_shapes=max_comp,
        nonconvex_shape_indices=nc_indices,
        actor_shapes=actor_shapes,
        actor_is_static=tuple(actor_static),
        shape_actor_indices=plan.resolved_actor_indices,
        shape_ids=plan.resolved_shape_ids,
        prepared_id=prepared_id,
    )


__all__ = [
    "HeightFieldCellColDim",
    "HeightFieldCellRowDim",
    "HeightFieldColDim",
    "HeightFieldGeometrySpec",
    "HeightFieldRowDim",
    "PreparedSceneQuery",
    "SceneActorDim",
    "SceneActorVelocities",
    "SceneOverlapResult",
    "ScenePenetrationResult",
    "ScenePointDistanceResult",
    "SceneQueryFilter",
    "SceneQueryMode",
    "SceneQueryPlan",
    "SceneQueryStatus",
    "SceneRaycastResult",
    "SceneShapeEntry",
    "SceneShapeKind",
    "SceneShapeKindCode",
    "SceneSweepResult",
    "prepare_scene_query",
]
