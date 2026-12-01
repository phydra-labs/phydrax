#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Body-attached collision geometry and articulated trajectories.

Admits positive-radius spheres and capsules (zero-overhead fast path), rotated
Minkowski-rounded ``ConvexCore`` primitives (box, cylinder, cone, ellipsoid,
convex polytope), and quantized narrow-band subgrid SDFs attached to the bodies
of one prepared reduced articulation (fixed-base trees, floating-base trees,
multi-root forests, and scalar/ball/D6 joints), plus static planes. Geometry
positions are exact native forward kinematics evaluated on the binding path.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from math import pi
from numbers import Integral
from typing import assert_never, final, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...geometry._convex_core import (
    convex_core_kind_from_code,
    ConvexCoreKindCode,
    ConvexCorePack,
    ConvexCoreParameters,
)
from ...typing import ConvertibleToArray
from ..particle._articulated_kinematics import _d6_translation_shift
from ..particle._reduced_articulation import PreparedReducedArticulation
from ..particle._rigid_body import _quaternion_retract, quaternion_rotation_matrix
from ..particle._rigid_joints import D6RotationMode, RigidJointKind
from ..spatial._sdf_subgrid import PreparedQuantizedSubgridSDF
from ._guarantee import ContactGuaranteeLevel
from ._implicit_geometry import PlaneContactGeometry
from ._surface import (
    CollisionFeatureKind,
    CollisionFeaturePolicy,
    CollisionSurfacePlan,
    ContactPairPolicy,
)
from ._trajectory import (
    _interval_times,
    _revision,
    AbstractContactTrajectory,
    ContactPathEnclosure,
    ContactPathMidpointBound,
)


class ArticulatedPrimitiveKind(IntEnum):
    """Admitted body-attached collision primitive kinds."""

    SPHERE = 0
    CAPSULE = 1
    BOX = 2
    CYLINDER = 3
    CONE = 4
    ELLIPSOID = 5
    CONVEX_POLYTOPE = 6
    SUBGRID_SDF = 7


_CONVEX_CORE_PRIMITIVE_KINDS = frozenset(
    {
        ArticulatedPrimitiveKind.BOX,
        ArticulatedPrimitiveKind.CYLINDER,
        ArticulatedPrimitiveKind.CONE,
        ArticulatedPrimitiveKind.ELLIPSOID,
        ArticulatedPrimitiveKind.CONVEX_POLYTOPE,
    }
)

_EXPECTED_CORE_KIND_CODE: dict[ArticulatedPrimitiveKind, ConvexCoreKindCode] = {
    ArticulatedPrimitiveKind.SPHERE: ConvexCoreKindCode.POINT,
    ArticulatedPrimitiveKind.CAPSULE: ConvexCoreKindCode.SEGMENT,
    ArticulatedPrimitiveKind.BOX: ConvexCoreKindCode.BOX,
    ArticulatedPrimitiveKind.CYLINDER: ConvexCoreKindCode.CYLINDER,
    ArticulatedPrimitiveKind.CONE: ConvexCoreKindCode.CONE,
    ArticulatedPrimitiveKind.ELLIPSOID: ConvexCoreKindCode.ELLIPSOID,
    ArticulatedPrimitiveKind.CONVEX_POLYTOPE: ConvexCoreKindCode.POLYTOPE,
}


# Scene feature IDs are ``3 * primitive_id + role`` with role 0 (sphere center
# or capsule first endpoint), 1 (capsule second endpoint), and 2 (capsule axis).
_FEATURE_STRIDE = 3
_MAXIMUM_PRIMITIVE_ID = (np.iinfo(np.int64).max - 2) // _FEATURE_STRIDE


def _integer_ids(value: ConvertibleToArray, name: str, /) -> np.ndarray:
    values = np.asarray(value)
    if values.ndim != 1 or (values.size and not np.issubdtype(values.dtype, np.integer)):
        raise TypeError(f"{name} must be one integer vector.")
    values = values.astype(np.int64, copy=False)
    if np.any(values < 0) or np.unique(values).size != values.size:
        raise ValueError(f"{name} must be unique and nonnegative.")
    return values


def _real_matrix(
    value: ConvertibleToArray, shape: tuple[int, ...], name: str, /
) -> np.ndarray:
    values = np.asarray(value)
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise TypeError(f"{name} must contain real numbers.")
    values = values.astype(np.float64, copy=False)
    if values.shape != shape:
        raise ValueError(f"{name} must have shape {shape}.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite.")
    return values


def _feature_labels(
    value: ConvertibleToArray | None, count: int, name: str, /
) -> np.ndarray:
    if value is None:
        return np.zeros((count,), dtype=np.int64)
    values = np.asarray(value)
    if values.shape != (count,) or (
        count and not np.issubdtype(values.dtype, np.integer)
    ):
        raise TypeError(f"{name} must contain one integer per declared item.")
    values = values.astype(np.int64, copy=False)
    if np.any(values < 0):
        raise ValueError(f"{name} must be nonnegative.")
    return values


class _HostPrimitives(NamedTuple):
    """Validated host primitive declaration, in declared or canonical order."""

    ids: np.ndarray
    body_ids: np.ndarray
    kinds: np.ndarray
    first: np.ndarray
    second: np.ndarray
    radii: np.ndarray
    materials: np.ndarray


class _HostBodies(NamedTuple):
    """Articulation body-ID map used to attach primitives."""

    index_by_body: dict[int, int]
    root_index: int
    root_body_id: int
    plane_body_id: int
    fixed_root_indices: frozenset[int]


class _HostPlanes(NamedTuple):
    """Validated static plane declaration."""

    ids: np.ndarray
    normals: np.ndarray
    offsets: np.ndarray
    materials: np.ndarray


class _HostLayout(NamedTuple):
    """Scene vertex/edge layout of canonically ordered primitives."""

    vertex_primitives: np.ndarray
    vertex_roles: np.ndarray
    vertex_body_indices: np.ndarray
    edges: np.ndarray
    edge_ids: np.ndarray


class _HostTopology(NamedTuple):
    """Static articulation edge topology in topological order."""

    parents: tuple[int, ...]
    children: tuple[int, ...]
    kinds: tuple[int, ...]
    dofs: tuple[int, ...]


class _PathAncestry(NamedTuple):
    """Per-body ancestor rate sums along one path interval (body capacity)."""

    prismatic: Array
    hinge: Array
    moment: Array
    rotating: Array
    coordinate_error: Array


def _box_distance_upper(
    first_center: Array,
    first_radius: Array,
    second_center: Array,
    second_radius: Array,
    /,
) -> Array:
    """Upper bound of the distance between points of two axis-aligned boxes."""
    reach = jnp.abs(first_center - second_center) + first_radius + second_radius
    return jnp.sqrt(jnp.sum(reach * reach, axis=-1)) * (
        1.0 + 4.0 * jnp.finfo(reach.dtype).eps
    )


def _declared_primitives(
    primitive_ids: ConvertibleToArray,
    primitive_body_ids: ConvertibleToArray,
    primitive_kinds: tuple[ArticulatedPrimitiveKind, ...],
    local_first: ConvertibleToArray,
    local_second: ConvertibleToArray,
    radii: ConvertibleToArray,
    primitive_material_ids: ConvertibleToArray | None,
    /,
) -> _HostPrimitives:
    identifiers = _integer_ids(primitive_ids, "primitive_ids")
    count = identifiers.size
    if count == 0:
        raise ValueError("Articulated collision geometry requires a primitive.")
    if np.any(identifiers > _MAXIMUM_PRIMITIVE_ID):
        raise ValueError("primitive_ids exceed the injective scene feature-ID range.")
    bodies = np.asarray(primitive_body_ids)
    if bodies.shape != (count,) or not np.issubdtype(bodies.dtype, np.integer):
        raise TypeError("primitive_body_ids must contain one integer per primitive.")
    kinds_raw = tuple(primitive_kinds)
    if len(kinds_raw) != count or not all(
        isinstance(kind, ArticulatedPrimitiveKind) for kind in kinds_raw
    ):
        raise TypeError(
            "primitive_kinds must contain one ArticulatedPrimitiveKind per primitive."
        )
    first = _real_matrix(local_first, (count, 3), "local_first")
    second = _real_matrix(local_second, (count, 3), "local_second")
    radius = _real_matrix(radii, (count,), "radii")
    if np.any(radius <= 0.0):
        raise ValueError("Primitive radii must be positive.")
    kinds = np.asarray([int(kind) for kind in kinds_raw], dtype=np.int32)
    sphere = kinds == int(ArticulatedPrimitiveKind.SPHERE)
    capsule = kinds == int(ArticulatedPrimitiveKind.CAPSULE)
    if np.any(sphere & np.any(first != second, axis=-1)):
        raise ValueError("Sphere primitives require local_second equal to local_first.")
    lengths = np.linalg.norm(second - first, axis=-1)
    if np.any(capsule & ~(lengths > 0.0)):
        raise ValueError("Capsule primitives require distinct axis endpoints.")
    materials = _feature_labels(primitive_material_ids, count, "primitive_material_ids")
    return _HostPrimitives(
        identifiers,
        bodies.astype(np.int64, copy=False),
        kinds,
        first,
        second,
        radius,
        materials,
    )


def _validated_local_orientations(
    local_orientations: ConvertibleToArray | None,
    count: int,
    order: np.ndarray,
    /,
) -> np.ndarray | None:
    if local_orientations is None:
        return None
    quats = _real_matrix(local_orientations, (count, 4), "local_orientations")
    norms = np.linalg.norm(quats, axis=-1)
    if np.any(~(norms > 0.0)) or np.any(np.abs(norms - 1.0) > 1.0e-5):
        raise ValueError("local_orientations must contain unit quaternions.")
    quats = quats / norms[:, None]
    return quats[order]


def _reorder_convex_core_pack(
    pack: ConvexCorePack, indices: np.ndarray, /
) -> ConvexCorePack:
    idx = jnp.asarray(indices, dtype=jnp.int32)
    return ConvexCorePack(
        pack.kind_codes[idx],
        pack.half_extents[idx],
        pack.margins[idx],
        pack.vertex_offsets[idx],
        pack.vertex_counts[idx],
        pack.face_offsets[idx],
        pack.face_counts[idx],
        pack.vertex_pool,
        pack.face_pool,
        max_vertices_per_polytope=pack.max_vertices_per_polytope,
        max_faces_per_polytope=pack.max_faces_per_polytope,
    )


def _prepare_cores_from_pack(
    needs_core: np.ndarray,
    is_sdf: np.ndarray,
    order: np.ndarray,
    pack: ConvexCorePack,
    /,
) -> tuple[ConvexCorePack, tuple[int, ...]]:
    count = needs_core.size
    if pack.count == count:
        reordered = (
            pack
            if np.array_equal(order, np.arange(count, dtype=order.dtype))
            else _reorder_convex_core_pack(pack, order)
        )
        ordered_sdf = is_sdf[order]
        core_indices = tuple(-1 if bool(ordered_sdf[i]) else i for i in range(count))
        return reordered, core_indices
    needed_count = int(np.sum(needs_core))
    if needed_count > 0 and pack.count == needed_count:
        declared_map = np.full((count,), -1, dtype=np.int64)
        declared_map[needs_core] = np.arange(needed_count, dtype=np.int64)
        ordered_map = declared_map[order]
        return pack, tuple(int(v) for v in ordered_map)
    raise ValueError(
        "convex_cores pack count must equal either primitive count or the number "
        "of convex-core primitives."
    )


def _prepare_cores_from_sequence(
    needs_core: np.ndarray,
    is_sdf: np.ndarray,
    order: np.ndarray,
    seq: tuple[ConvexCoreParameters | None, ...],
    /,
) -> tuple[ConvexCorePack | None, tuple[int, ...]]:
    count = needs_core.size
    if len(seq) != count:
        raise ValueError(
            f"convex_cores sequence length ({len(seq)}) must equal primitive count ({count})."
        )
    ordered_seq = [seq[int(i)] for i in order]
    ordered_needs = needs_core[order]
    ordered_sdf = is_sdf[order]
    packed_list: list[ConvexCoreParameters] = []
    indices_list: list[int] = []
    for i, item in enumerate(ordered_seq):
        if item is None:
            if bool(ordered_needs[i]):
                raise ValueError(
                    "Every BOX/CYLINDER/CONE/ELLIPSOID/CONVEX_POLYTOPE primitive "
                    "requires a ConvexCoreParameters entry."
                )
            indices_list.append(-1)
        elif isinstance(item, ConvexCoreParameters):
            if bool(ordered_sdf[i]):
                raise ValueError("SUBGRID_SDF primitives cannot bind a convex core.")
            indices_list.append(len(packed_list))
            packed_list.append(item)
        else:
            raise TypeError(
                "convex_cores sequence entries must be ConvexCoreParameters or None."
            )
    if not packed_list:
        return None, (-1,) * count
    return ConvexCorePack.from_cores(packed_list, dtype=jnp.float64), tuple(indices_list)


def _prepare_articulated_convex_cores(
    declared_kinds: np.ndarray,
    order: np.ndarray,
    convex_cores: ConvexCorePack | Sequence[ConvexCoreParameters | None] | None,
    /,
) -> tuple[ConvexCorePack | None, tuple[int, ...]]:
    count = declared_kinds.size
    needs_core = np.asarray(
        [
            ArticulatedPrimitiveKind(int(k)) in _CONVEX_CORE_PRIMITIVE_KINDS
            for k in declared_kinds
        ],
        dtype=np.bool_,
    )
    is_sdf = declared_kinds == int(ArticulatedPrimitiveKind.SUBGRID_SDF)
    if convex_cores is None:
        if np.any(needs_core):
            raise ValueError("Non-sphere/capsule convex primitives require convex_cores.")
        return None, (-1,) * count
    if isinstance(convex_cores, ConvexCorePack):
        return _prepare_cores_from_pack(needs_core, is_sdf, order, convex_cores)
    if isinstance(convex_cores, (str, bytes)) or not isinstance(convex_cores, Sequence):
        raise TypeError(
            "convex_cores must be a ConvexCorePack, a sequence of ConvexCoreParameters | None, or None."
        )
    return _prepare_cores_from_sequence(needs_core, is_sdf, order, tuple(convex_cores))


def _convex_core_enclosing_radius(pack: ConvexCorePack, index: int, /) -> float:
    """Exact minimal enclosing sphere radius around local origin for one packed core."""
    code = ConvexCoreKindCode(int(np.asarray(jax.device_get(pack.kind_codes[index]))))
    he = np.asarray(jax.device_get(pack.half_extents[index]), dtype=np.float64)
    margin = float(np.asarray(jax.device_get(pack.margins[index]), dtype=np.float64))
    match code:
        case ConvexCoreKindCode.POINT | ConvexCoreKindCode.SEGMENT:
            return margin
        case ConvexCoreKindCode.BOX:
            return float(np.linalg.norm(he)) + margin
        case ConvexCoreKindCode.CYLINDER | ConvexCoreKindCode.CONE:
            return float(np.hypot(he[0], he[2])) + margin
        case ConvexCoreKindCode.ELLIPSOID:
            return float(np.max(he)) + margin
        case ConvexCoreKindCode.POLYTOPE:
            v_off = int(np.asarray(jax.device_get(pack.vertex_offsets[index])))
            v_cnt = int(np.asarray(jax.device_get(pack.vertex_counts[index])))
            if v_cnt <= 0:
                return margin
            verts = np.asarray(
                jax.device_get(pack.vertex_pool[v_off : v_off + v_cnt]),
                dtype=np.float64,
            )
            return float(np.max(np.linalg.norm(verts, axis=-1))) + margin
        case unknown:
            assert_never(unknown)


def _subgrid_sdf_min_enclosing_radius(sdf: PreparedQuantizedSubgridSDF, /) -> float:
    """Rigorous 1-Lipschitz lower bound on the enclosing radius of ``{x : sdf(x) <= 0}``."""
    lo = np.asarray(jax.device_get(sdf.lower_bound), dtype=np.float64)
    hi = np.asarray(jax.device_get(sdf.upper_bound), dtype=np.float64)
    coarse = np.asarray(jax.device_get(sdf.coarse_sdf), dtype=np.float64)
    nx, ny, nz = coarse.shape
    xs = np.linspace(lo[0], hi[0], nx)
    ys = np.linspace(lo[1], hi[1], ny)
    zs = np.linspace(lo[2], hi[2], nz)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    norms = np.linalg.norm(grid, axis=-1)
    coarse_err = 1.0e-5 * max(1.0, float(np.max(norms)))
    upper_coarse = coarse + coarse_err
    coarse_in = upper_coarse <= 0.0
    bound = (
        float(np.max(norms[coarse_in] - upper_coarse[coarse_in]))
        if np.any(coarse_in)
        else 0.0
    )
    ind = np.asarray(jax.device_get(sdf.indirection_table), dtype=np.int32)
    active_cells = np.argwhere(ind >= 0)
    if active_cells.size == 0:
        return bound
    atlas = np.asarray(jax.device_get(sdf.subgrid_atlas), dtype=np.float64)
    match sdf.quantization:
        case "float32":
            vals = atlas
        case "uint8" | "uint16":
            vals = float(jax.device_get(sdf.subgrid_min_value)) + atlas * float(
                jax.device_get(sdf.subgrid_scale)
            )
        case unknown:
            assert_never(unknown)
    sub_n = sdf.subgrid_size + 1
    c_sp = np.asarray(jax.device_get(sdf.coarse_spacing), dtype=np.float64)
    f_sp = np.asarray(jax.device_get(sdf.fine_spacing), dtype=np.float64)
    local_idx = np.stack(
        np.meshgrid(
            np.arange(sub_n, dtype=np.float64),
            np.arange(sub_n, dtype=np.float64),
            np.arange(sub_n, dtype=np.float64),
            indexing="ij",
        ),
        axis=-1,
    )
    local_offsets = local_idx * f_sp
    q_err = float(sdf.quantization_error_bound) + coarse_err
    for cell in active_cells:
        cx, cy, cz = int(cell[0]), int(cell[1]), int(cell[2])
        block = int(ind[cx, cy, cz])
        origin = lo + np.asarray((cx, cy, cz), dtype=np.float64) * c_sp
        fnorms = np.linalg.norm(origin + local_offsets, axis=-1)
        fupper = vals[block] + q_err
        fin = fupper <= 0.0
        if np.any(fin):
            bound = max(bound, float(np.max(fnorms[fin] - fupper[fin])))
    return bound


def _validate_primitive_cores_and_radii(
    ordered_kinds: np.ndarray,
    ordered_radii: np.ndarray,
    core_pack: ConvexCorePack | None,
    core_indices: tuple[int, ...],
    sdfs: tuple[PreparedQuantizedSubgridSDF, ...],
    sdf_indices: tuple[int, ...],
    /,
) -> None:
    """Validate kind agreement and conservative enclosing radii for cores and SDFs."""
    pack_codes = (
        None
        if core_pack is None
        else np.asarray(jax.device_get(core_pack.kind_codes), dtype=np.int32)
    )
    for i in range(ordered_kinds.size):
        prim_kind = ArticulatedPrimitiveKind(int(ordered_kinds[i]))
        radius = float(ordered_radii[i])
        core_idx = core_indices[i]
        if core_pack is not None and pack_codes is not None and core_idx >= 0:
            if prim_kind == ArticulatedPrimitiveKind.SUBGRID_SDF:
                raise ValueError("SUBGRID_SDF primitives cannot bind a convex core.")
            expected_code = _EXPECTED_CORE_KIND_CODE[prim_kind]
            actual_code = ConvexCoreKindCode(int(pack_codes[core_idx]))
            if actual_code != expected_code:
                expected_name = convex_core_kind_from_code(expected_code)
                actual_name = convex_core_kind_from_code(actual_code)
                raise ValueError(
                    f"Primitive {i} has kind {prim_kind.name}, which requires convex core "
                    f"kind {expected_name!r}, got {actual_name!r}."
                )
            min_radius = _convex_core_enclosing_radius(core_pack, core_idx)
            tol = 1.0e-9 * max(1.0, min_radius)
            if radius < min_radius - tol:
                raise ValueError(
                    f"Primitive {i} ({prim_kind.name}) radius {radius} is smaller than "
                    f"its convex core enclosing radius {min_radius}."
                )
        if prim_kind == ArticulatedPrimitiveKind.SUBGRID_SDF:
            sdf_min_radius = _subgrid_sdf_min_enclosing_radius(sdfs[sdf_indices[i]])
            tol = 1.0e-9 * max(1.0, sdf_min_radius)
            if radius < sdf_min_radius - tol:
                raise ValueError(
                    f"Primitive {i} (SUBGRID_SDF) radius {radius} is smaller than "
                    f"its subgrid SDF enclosing radius lower bound {sdf_min_radius}."
                )


def _prepare_articulated_subgrid_sdfs(
    declared_kinds: np.ndarray,
    order: np.ndarray,
    subgrid_sdfs: Sequence[PreparedQuantizedSubgridSDF],
    primitive_sdf_indices: ConvertibleToArray | None,
    /,
) -> tuple[tuple[PreparedQuantizedSubgridSDF, ...], tuple[int, ...]]:
    count = declared_kinds.size
    sdfs = tuple(subgrid_sdfs)
    if any(not isinstance(sdf, PreparedQuantizedSubgridSDF) for sdf in sdfs):
        raise TypeError("subgrid_sdfs must contain PreparedQuantizedSubgridSDF values.")
    is_sdf = declared_kinds == int(ArticulatedPrimitiveKind.SUBGRID_SDF)
    sdf_count = int(np.sum(is_sdf))
    if primitive_sdf_indices is None:
        declared_idx = np.full((count,), -1, dtype=np.int64)
        if sdf_count > 0:
            if len(sdfs) == sdf_count:
                declared_idx[is_sdf] = np.arange(sdf_count, dtype=np.int64)
            elif len(sdfs) == 1:
                declared_idx[is_sdf] = 0
            else:
                raise ValueError(
                    "SUBGRID_SDF primitives require one shared subgrid SDF, one per "
                    "SUBGRID_SDF primitive, or explicit primitive_sdf_indices."
                )
    else:
        raw = np.asarray(primitive_sdf_indices)
        if (
            raw.shape != (count,)
            or raw.dtype == np.bool_
            or not np.issubdtype(raw.dtype, np.integer)
        ):
            raise TypeError(
                "primitive_sdf_indices must be an integer vector of primitive count."
            )
        declared_idx = raw.astype(np.int64, copy=False)
        if np.any(is_sdf & ((declared_idx < 0) | (declared_idx >= len(sdfs)))):
            raise ValueError(
                "SUBGRID_SDF primitives require valid indices into subgrid_sdfs."
            )
        if np.any(~is_sdf & (declared_idx != -1)):
            raise ValueError(
                "Non-SUBGRID_SDF primitives must have primitive_sdf_indices == -1."
            )
    ordered_idx = tuple(int(declared_idx[int(i)]) for i in order)
    return sdfs, ordered_idx


def _static_plane_body_id(
    articulation: PreparedReducedArticulation,
    index_by_body: dict[int, int],
    /,
) -> int:
    """Return a fixed root body ID when present, else a disjoint nonnegative sentinel."""
    for root_body_id, motion in zip(
        articulation.root_body_ids, articulation.root_motions, strict=True
    ):
        if motion == "fixed":
            return int(root_body_id)
    used = set(index_by_body)
    candidate = max(max(used, default=-1) + 1, 0)
    if candidate <= np.iinfo(np.int64).max and candidate not in used:
        return candidate
    candidate = 0
    while candidate in used:
        candidate += 1
    return candidate


def _articulation_bodies(
    articulation: PreparedReducedArticulation, primitive_bodies: np.ndarray, /
) -> _HostBodies:
    body_ids = np.asarray(articulation.body_ids, dtype=np.int64)
    body_indices = np.asarray(articulation.body_indices, dtype=np.int64)
    index_by_body = {
        int(body): int(index) for body, index in zip(body_ids, body_indices, strict=True)
    }
    missing = sorted({int(body) for body in primitive_bodies} - set(index_by_body))
    if missing:
        raise ValueError(f"Primitive body IDs are not articulation bodies: {missing}.")
    root_index = int(articulation.root_index)
    root_body_id = int(body_ids[body_indices == root_index][0])
    fixed_root_indices = frozenset(
        int(index)
        for index, motion in zip(
            articulation.root_indices, articulation.root_motions, strict=True
        )
        if motion == "fixed"
    )
    plane_body_id = _static_plane_body_id(articulation, index_by_body)
    return _HostBodies(
        index_by_body, root_index, root_body_id, plane_body_id, fixed_root_indices
    )


def _declared_planes(
    plane_ids: ConvertibleToArray,
    plane_normals: ConvertibleToArray | None,
    plane_offsets: ConvertibleToArray | None,
    plane_material_ids: ConvertibleToArray | None,
    /,
) -> _HostPlanes:
    identifiers = _integer_ids(plane_ids, "plane_ids")
    count = identifiers.size
    normals = _real_matrix(
        np.empty((0, 3)) if plane_normals is None else plane_normals,
        (count, 3),
        "plane_normals",
    )
    offsets = _real_matrix(
        np.empty((0,)) if plane_offsets is None else plane_offsets,
        (count,),
        "plane_offsets",
    )
    if np.any(~(np.linalg.norm(normals, axis=-1) > 0.0)):
        raise ValueError("Plane normals must be nonzero.")
    materials = _feature_labels(plane_material_ids, count, "plane_material_ids")
    return _HostPlanes(identifiers, normals, offsets, materials)


def _excluded_body_pairs(
    excluded_body_pairs: ConvertibleToArray | None,
    index_by_body: dict[int, int],
    /,
) -> tuple[tuple[int, int], ...]:
    raw = (
        np.empty((0, 2), dtype=np.int64)
        if excluded_body_pairs is None
        else np.asarray(excluded_body_pairs)
    )
    if raw.size == 0:
        raw = np.empty((0, 2), dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1:] != (2,) or not np.issubdtype(raw.dtype, np.integer):
        raise TypeError("excluded_body_pairs must be an integer (pairs, 2) array.")
    pairs = np.sort(raw.astype(np.int64, copy=False), axis=1)
    if np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("Excluded body pairs must join distinct bodies.")
    unknown = sorted({int(body) for body in pairs.reshape(-1)} - set(index_by_body))
    if unknown:
        raise ValueError(f"Excluded body IDs are not articulation bodies: {unknown}.")
    return tuple(sorted({(int(left), int(right)) for left, right in pairs}))


def _scene_layout(primitives: _HostPrimitives, body_index: np.ndarray, /) -> _HostLayout:
    """One vertex per sphere/convex/SDF center; two vertices and one axis edge per capsule."""
    vertex_primitives: list[int] = []
    vertex_roles: list[int] = []
    edges: list[tuple[int, int]] = []
    edge_ids: list[int] = []
    for primitive, (identifier, kind) in enumerate(
        zip(primitives.ids, primitives.kinds, strict=True)
    ):
        vertex_primitives.append(primitive)
        vertex_roles.append(0)
        if kind == int(ArticulatedPrimitiveKind.CAPSULE):
            vertex_primitives.append(primitive)
            vertex_roles.append(1)
            edges.append((len(vertex_primitives) - 2, len(vertex_primitives) - 1))
            edge_ids.append(_FEATURE_STRIDE * int(identifier) + 2)
    vertex_primitive_array = np.asarray(vertex_primitives, dtype=np.int64)
    return _HostLayout(
        vertex_primitive_array,
        np.asarray(vertex_roles, dtype=np.int64),
        body_index[vertex_primitive_array],
        np.asarray(edges, dtype=np.int32).reshape((-1, 2)),
        np.asarray(edge_ids, dtype=np.int64),
    )


def _excluded_vertex_pairs(
    vertex_body_ids: np.ndarray, excluded: tuple[tuple[int, int], ...], /
) -> np.ndarray:
    """Vertex pairs on the same body or on a declared excluded body pair."""
    excluded_set = set(excluded)
    count = vertex_body_ids.size
    pairs = [
        (left, right)
        for left in range(count)
        for right in range(left + 1, count)
        if vertex_body_ids[left] == vertex_body_ids[right]
        or (
            min(int(vertex_body_ids[left]), int(vertex_body_ids[right])),
            max(int(vertex_body_ids[left]), int(vertex_body_ids[right])),
        )
        in excluded_set
    ]
    return np.asarray(pairs, dtype=np.int64).reshape((-1, 2))


def _surface_plan(
    articulation: PreparedReducedArticulation,
    primitives: _HostPrimitives,
    layout: _HostLayout,
    excluded: tuple[tuple[int, int], ...],
    participant: int,
    fixed_root_indices: frozenset[int],
    /,
) -> tuple[CollisionSurfacePlan, str]:
    """Collision surface plan and feature provenance of the primitive scene."""
    vertices = layout.vertex_primitives
    vertex_count = vertices.size
    vertex_body_ids = primitives.body_ids[vertices]
    provenance = canonical_fingerprint(
        {
            "kind": "articulated-collision-features",
            "articulation": articulation.prepared_id,
            "primitive_ids": primitives.ids.tolist(),
            "primitive_kinds": primitives.kinds.tolist(),
            "primitive_body_ids": primitives.body_ids.tolist(),
        }
    )
    if fixed_root_indices:
        static_mask = np.isin(
            layout.vertex_body_indices, tuple(sorted(fixed_root_indices))
        )
    else:
        static_mask = np.zeros((vertex_count,), dtype=np.bool_)
    surface_plan = CollisionSurfacePlan(
        _FEATURE_STRIDE * primitives.ids[vertices] + layout.vertex_roles,
        ambient_dimension=3,
        edges=layout.edges,
        edge_ids=layout.edge_ids,
        codimensional_mask=np.ones((vertex_count,), dtype=np.bool_),
        pair_policy=ContactPairPolicy(
            vertex_count,
            excluded_vertex_pairs=_excluded_vertex_pairs(vertex_body_ids, excluded),
        ),
        participant_ids=participant,
        body_ids=vertex_body_ids,
        material_ids=primitives.materials[vertices],
        static_mask=static_mask,
        physical_radius=primitives.radii[vertices],
        feature_provenance_id=provenance,
        allow_isolated_vertices=True,
    )
    return surface_plan, provenance


def _static_planes(
    planes: _HostPlanes, participant: int, plane_body_id: int, provenance: str, /
) -> tuple[PlaneContactGeometry, ...]:
    """Static world planes attached to a fixed root or disjoint world body ID."""
    return tuple(
        PlaneContactGeometry(
            planes.normals[index],
            planes.offsets[index],
            feature_policy=CollisionFeaturePolicy(
                np.asarray((planes.ids[index],), dtype=np.int64),
                np.asarray((int(CollisionFeatureKind.ANALYTIC),), dtype=np.int32),
                participant_ids=participant,
                body_ids=plane_body_id,
                material_ids=int(planes.materials[index]),
                patch_ids=0,
                static_mask=True,
                provenance_id=f"{provenance}:plane:{int(planes.ids[index])}",
            ),
        )
        for index in range(planes.ids.size)
    )


def _articulation_topology(articulation: PreparedReducedArticulation, /) -> _HostTopology:
    """Static joint edges (topological order) and their configuration DOFs."""
    parents = np.asarray(articulation.parent_indices, dtype=np.int64)
    children = np.asarray(articulation.child_indices, dtype=np.int64)
    joint_kinds = np.asarray(articulation.joint_kinds, dtype=np.int64)
    offsets = np.asarray(articulation.configuration_offsets, dtype=np.int64)
    return _HostTopology(
        tuple(int(value) for value in parents),
        tuple(int(value) for value in children),
        tuple(int(value) for value in joint_kinds),
        tuple(
            -1 if int(kind) == int(RigidJointKind.FIXED) else int(offsets[edge])
            for edge, kind in enumerate(joint_kinds)
        ),
    )


def _geometry_fingerprint(
    articulation: PreparedReducedArticulation,
    surface_plan: CollisionSurfacePlan,
    planes_declared: _HostPlanes,
    planes: tuple[PlaneContactGeometry, ...],
    excluded: tuple[tuple[int, int], ...],
    core_pack: ConvexCorePack | None,
    core_indices: tuple[int, ...],
    orientations_host: np.ndarray | None,
    sdf_tuple: tuple[PreparedQuantizedSubgridSDF, ...],
    sdf_indices: tuple[int, ...],
    /,
) -> str:
    payload: dict[str, object] = {
        "kind": "articulated-collision-geometry",
        "articulation": articulation.prepared_id,
        "surface": surface_plan.topology_id,
        "plane_ids": planes_declared.ids.tolist(),
        "plane_geometry": [plane.geometry_id for plane in planes],
        "excluded_body_pairs": [list(pair) for pair in excluded],
    }
    if core_pack is not None:
        payload["convex_cores"] = core_pack.pack_id
        payload["primitive_core_indices"] = list(core_indices)
    if orientations_host is not None:
        payload["local_orientations"] = array_tree_fingerprint(orientations_host)
    if sdf_tuple:
        payload["subgrid_sdfs"] = [sdf.sdf_id for sdf in sdf_tuple]
        payload["primitive_sdf_indices"] = list(sdf_indices)
    return canonical_fingerprint(payload)


@final
class ArticulatedCollisionGeometry(StrictModule, NonTrainableState):
    """Collision primitives attached to articulation bodies and static world planes.

    Primitives are canonically ordered by scientific primitive ID. The contact
    scene layout is: one vertex per sphere, convex-core, or subgrid-SDF center;
    two vertices (first, second endpoint in body-attached order) and one edge
    per capsule. ``radii`` are stored as feature physical radii and are
    validated at construction to enclose every bound convex core or subgrid SDF
    around its local center, so broadphase search and CCD apply primitive radii
    once on top of vertex-center enclosures without double-counting. Primitives
    attached to the fixed articulation root are static. Same-body pairs and
    declared excluded body pairs are excluded through vertex-pair exclusions;
    static-static pairs are excluded by the shared static rule. When all
    primitives are spheres or capsules, the zero-overhead analytic fast path is
    preserved with identical layout and identity.
    """

    surface_plan: CollisionSurfacePlan
    planes: tuple[PlaneContactGeometry, ...]
    primitive_body_indices: Array
    local_first: Array
    local_second: Array
    convex_cores: ConvexCorePack | None
    local_orientations: Array | None
    subgrid_sdfs: tuple[PreparedQuantizedSubgridSDF, ...]
    primitive_ids: tuple[int, ...] = eqx.field(static=True)
    primitive_body_ids: tuple[int, ...] = eqx.field(static=True)
    primitive_kinds: tuple[ArticulatedPrimitiveKind, ...] = eqx.field(static=True)
    primitive_core_indices: tuple[int, ...] = eqx.field(static=True)
    primitive_sdf_indices: tuple[int, ...] = eqx.field(static=True)
    plane_ids: tuple[int, ...] = eqx.field(static=True)
    vertex_primitives: tuple[int, ...] = eqx.field(static=True)
    vertex_roles: tuple[int, ...] = eqx.field(static=True)
    vertex_bodies: tuple[int, ...] = eqx.field(static=True)
    excluded_body_pairs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    edge_parents: tuple[int, ...] = eqx.field(static=True)
    edge_children: tuple[int, ...] = eqx.field(static=True)
    edge_kinds: tuple[int, ...] = eqx.field(static=True)
    edge_dofs: tuple[int, ...] = eqx.field(static=True)
    participant_id: int = eqx.field(static=True)
    articulation_id: str = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)

    def __init__(
        self,
        articulation: PreparedReducedArticulation,
        /,
        *,
        primitive_ids: ConvertibleToArray,
        primitive_body_ids: ConvertibleToArray,
        primitive_kinds: tuple[ArticulatedPrimitiveKind, ...],
        local_first: ConvertibleToArray,
        local_second: ConvertibleToArray,
        radii: ConvertibleToArray,
        plane_ids: ConvertibleToArray = (),
        plane_normals: ConvertibleToArray | None = None,
        plane_offsets: ConvertibleToArray | None = None,
        excluded_body_pairs: ConvertibleToArray | None = None,
        primitive_material_ids: ConvertibleToArray | None = None,
        plane_material_ids: ConvertibleToArray | None = None,
        participant_id: int = 0,
        convex_cores: (
            ConvexCorePack | Sequence[ConvexCoreParameters | None] | None
        ) = None,
        local_orientations: ConvertibleToArray | None = None,
        subgrid_sdfs: Sequence[PreparedQuantizedSubgridSDF] = (),
        primitive_sdf_indices: ConvertibleToArray | None = None,
    ) -> None:
        if not isinstance(articulation, PreparedReducedArticulation):
            raise TypeError("articulation must be a PreparedReducedArticulation.")
        declared = _declared_primitives(
            primitive_ids,
            primitive_body_ids,
            primitive_kinds,
            local_first,
            local_second,
            radii,
            primitive_material_ids,
        )
        bodies = _articulation_bodies(articulation, declared.body_ids)
        planes_declared = _declared_planes(
            plane_ids, plane_normals, plane_offsets, plane_material_ids
        )
        excluded = _excluded_body_pairs(excluded_body_pairs, bodies.index_by_body)
        if isinstance(participant_id, bool) or not isinstance(participant_id, Integral):
            raise TypeError("participant_id must be an integer.")
        participant = int(participant_id)
        if participant < 0:
            raise ValueError("participant_id must be nonnegative.")
        order = np.argsort(declared.ids, kind="stable")
        primitives = _HostPrimitives(*(values[order] for values in declared))
        orientations_host = _validated_local_orientations(
            local_orientations, declared.ids.size, order
        )
        core_pack, core_indices = _prepare_articulated_convex_cores(
            declared.kinds, order, convex_cores
        )
        sdf_tuple, sdf_indices = _prepare_articulated_subgrid_sdfs(
            declared.kinds, order, subgrid_sdfs, primitive_sdf_indices
        )
        _validate_primitive_cores_and_radii(
            primitives.kinds,
            primitives.radii,
            core_pack,
            core_indices,
            sdf_tuple,
            sdf_indices,
        )
        body_index = np.asarray(
            [bodies.index_by_body[int(body)] for body in primitives.body_ids],
            dtype=np.int64,
        )
        layout = _scene_layout(primitives, body_index)
        surface_plan, provenance = _surface_plan(
            articulation,
            primitives,
            layout,
            excluded,
            participant,
            bodies.fixed_root_indices,
        )
        planes = _static_planes(
            planes_declared, participant, bodies.plane_body_id, provenance
        )
        topology = _articulation_topology(articulation)
        self.surface_plan = surface_plan
        self.planes = planes
        self.primitive_body_indices = jnp.asarray(body_index, dtype=jnp.int32)
        self.local_first = jnp.asarray(primitives.first)
        self.local_second = jnp.asarray(primitives.second)
        self.convex_cores = core_pack
        self.local_orientations = (
            None
            if orientations_host is None
            else jnp.asarray(orientations_host, dtype=jnp.float64)
        )
        self.subgrid_sdfs = sdf_tuple
        self.primitive_ids = tuple(int(value) for value in primitives.ids)
        self.primitive_body_ids = tuple(int(value) for value in primitives.body_ids)
        self.primitive_kinds = tuple(
            ArticulatedPrimitiveKind(int(value)) for value in primitives.kinds
        )
        self.primitive_core_indices = core_indices
        self.primitive_sdf_indices = sdf_indices
        self.plane_ids = tuple(int(value) for value in planes_declared.ids)
        self.vertex_primitives = tuple(int(value) for value in layout.vertex_primitives)
        self.vertex_roles = tuple(int(value) for value in layout.vertex_roles)
        self.vertex_bodies = tuple(int(value) for value in layout.vertex_body_indices)
        self.excluded_body_pairs = excluded
        self.edge_parents = topology.parents
        self.edge_children = topology.children
        self.edge_kinds = topology.kinds
        self.edge_dofs = topology.dofs
        self.participant_id = participant
        self.articulation_id = articulation.prepared_id
        self.geometry_id = _geometry_fingerprint(
            articulation,
            surface_plan,
            planes_declared,
            planes,
            excluded,
            core_pack,
            core_indices,
            orientations_host,
            sdf_tuple,
            sdf_indices,
        )

    @property
    def is_sphere_capsule_only(self) -> bool:
        return all(
            kind in (ArticulatedPrimitiveKind.SPHERE, ArticulatedPrimitiveKind.CAPSULE)
            for kind in self.primitive_kinds
        )

    @property
    def primitive_count(self) -> int:
        return len(self.primitive_ids)

    @property
    def vertex_count(self) -> int:
        return len(self.vertex_primitives)

    @property
    def plane_count(self) -> int:
        return len(self.planes)

    @property
    def vertex_body_indices(self) -> Array:
        """Articulation body-capacity index of every scene vertex."""
        return jnp.asarray(self.vertex_bodies, dtype=jnp.int32)

    @property
    def vertex_local_positions(self) -> Array:
        primitives = jnp.asarray(self.vertex_primitives, dtype=jnp.int32)
        second = jnp.asarray(self.vertex_roles, dtype=jnp.bool_)[:, None]
        return jnp.where(
            second, self.local_second[primitives], self.local_first[primitives]
        )

    def _check(self, articulation: PreparedReducedArticulation, /) -> None:
        if (
            not isinstance(articulation, PreparedReducedArticulation)
            or articulation.prepared_id != self.articulation_id
        ):
            raise ValueError("Articulation does not match the collision geometry.")

    def primitive_world_poses(
        self, articulation: PreparedReducedArticulation, configuration: ArrayLike, /
    ) -> tuple[Array, Array]:
        """World-frame ``(positions, rotations)`` of shape ``((P, 3), (P, 3, 3))``."""
        self._check(articulation)
        transforms = articulation.body_transforms(configuration)
        dtype = transforms.dtype
        bodies = self.primitive_body_indices
        body_pos = transforms[bodies, :3, 3]
        body_rot = transforms[bodies, :3, :3]
        is_capsule = jnp.asarray(
            [kind == ArticulatedPrimitiveKind.CAPSULE for kind in self.primitive_kinds],
            dtype=jnp.bool_,
        )
        local_origin = jnp.where(
            is_capsule[:, None],
            0.5 * (self.local_first + self.local_second),
            self.local_first,
        ).astype(dtype)
        world_pos = body_pos + (body_rot @ local_origin[..., None])[..., 0]
        if self.local_orientations is None:
            world_rot = body_rot
        else:
            local_rot = quaternion_rotation_matrix(self.local_orientations.astype(dtype))
            world_rot = body_rot @ local_rot
        return world_pos, world_rot

    def vertex_positions(
        self, articulation: PreparedReducedArticulation, configuration: ArrayLike, /
    ) -> Array:
        """World scene-vertex positions by native FK at a lifted configuration."""
        self._check(articulation)
        transforms = articulation.body_transforms(configuration)
        bodies = self.vertex_body_indices
        local = self.vertex_local_positions.astype(transforms.dtype)
        rotation = transforms[bodies, :3, :3]
        return transforms[bodies, :3, 3] + (rotation @ local[..., None])[..., 0]

    def point_velocities(
        self,
        articulation: PreparedReducedArticulation,
        configuration: ArrayLike,
        generalized_velocity: ArrayLike,
        body_indices: ArrayLike,
        points: ArrayLike,
        /,
    ) -> Array:
        """Velocities of world points rigidly attached to articulation bodies.

        A negative body index denotes static world geometry with zero velocity.
        """
        self._check(articulation)
        configuration_ = jnp.asarray(configuration)
        poses = articulation.body_transforms(configuration_)
        body_velocity = articulation.body_velocity_action(
            configuration_, generalized_velocity
        )
        indices = jnp.asarray(body_indices, dtype=jnp.int32)
        world_points = jnp.asarray(points, dtype=body_velocity.dtype)
        if world_points.shape != indices.shape + (3,):
            raise ValueError("points must have shape body_indices.shape + (3,).")
        attached = indices >= 0
        safe = jnp.where(attached, indices, 0)
        linear = body_velocity[safe, :3]
        angular = body_velocity[safe, 3:]
        arm = world_points - poses[safe, :3, 3]
        velocity = linear + jnp.cross(angular, arm)
        return jnp.where(attached[..., None], velocity, 0.0)

    def point_force_pullback(
        self,
        articulation: PreparedReducedArticulation,
        configuration: ArrayLike,
        body_indices: ArrayLike,
        points: ArrayLike,
        forces: ArrayLike,
        /,
    ) -> Array:
        """Generalized effort of world forces applied at body-attached points.

        This is the exact transpose of :meth:`point_velocities` at fixed
        configuration, so impulse power is preserved.
        """
        self._check(articulation)
        configuration_ = jnp.asarray(configuration)
        template = jnp.zeros((articulation.nv,), dtype=configuration_.dtype)

        def action(velocity: Array, /) -> Array:
            return self.point_velocities(
                articulation, configuration_, velocity, body_indices, points
            )

        force = jnp.asarray(forces, dtype=configuration_.dtype)
        return jax.linear_transpose(action, template)(force)[0]

    def vertex_velocities(
        self,
        articulation: PreparedReducedArticulation,
        configuration: ArrayLike,
        generalized_velocity: ArrayLike,
        /,
    ) -> Array:
        positions = self.vertex_positions(articulation, configuration)
        return self.point_velocities(
            articulation,
            configuration,
            generalized_velocity,
            self.vertex_body_indices,
            positions,
        )

    def vertex_force_pullback(
        self,
        articulation: PreparedReducedArticulation,
        configuration: ArrayLike,
        forces: ArrayLike,
        /,
    ) -> Array:
        positions = self.vertex_positions(articulation, configuration)
        return self.point_force_pullback(
            articulation,
            configuration,
            self.vertex_body_indices,
            positions,
            forces,
        )


@final
class ArticulatedLiftedPath(StrictModule):
    """The binding segment path ``q(s) = q0 + s h v`` in lifted scalar coordinates.

    No principal-angle wrapping is applied: endpoints modulo ``2π`` do not define
    the path, and hinge winding is owned by the plant history.
    """

    articulation: PreparedReducedArticulation
    start_configuration: Array
    velocity: Array
    step_size: Array
    path_revision: Array

    def __init__(
        self,
        articulation: PreparedReducedArticulation,
        start_configuration: ArrayLike,
        velocity: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        revision: ArrayLike = 0,
    ) -> None:
        if not isinstance(articulation, PreparedReducedArticulation):
            raise TypeError("articulation must be a PreparedReducedArticulation.")
        start = jnp.asarray(
            start_configuration, dtype=articulation.reference_position.dtype
        )
        rate = jnp.asarray(velocity, dtype=start.dtype)
        step = jnp.asarray(step_size, dtype=start.dtype)
        if start.shape != (articulation.nq,) or rate.shape != (articulation.nv,):
            raise ValueError("Lifted path configuration/velocity shapes are invalid.")
        if step.shape != ():
            raise ValueError("step_size must be scalar.")
        self.articulation = articulation
        self.start_configuration = start
        self.velocity = rate
        self.step_size = step
        self.path_revision = _revision(revision)

    @property
    def increment(self) -> Array:
        return self.step_size * self.velocity

    def configuration(self, time: ArrayLike, /) -> Array:
        time_ = jnp.asarray(time, dtype=self.start_configuration.dtype)
        if not self.articulation.quaternion_q_slices:
            return self.start_configuration + time_ * self.increment
        dt = time_ * self.step_size
        point = jnp.zeros_like(self.start_configuration)
        q_cursor = 0
        v_cursor = 0
        for (qs, qe), (vs, ve) in zip(
            self.articulation.quaternion_q_slices,
            self.articulation.quaternion_v_slices,
            strict=True,
        ):
            if qs > q_cursor:
                point = point.at[q_cursor:qs].set(
                    self.start_configuration[q_cursor:qs]
                    + dt * self.velocity[v_cursor:vs]
                )
            point = point.at[qs:qe].set(
                _quaternion_retract(
                    self.start_configuration[qs:qe], dt * self.velocity[vs:ve]
                )
            )
            q_cursor = qe
            v_cursor = ve
        if q_cursor < self.articulation.nq:
            point = point.at[q_cursor : self.articulation.nq].set(
                self.start_configuration[q_cursor : self.articulation.nq]
                + dt * self.velocity[v_cursor : self.articulation.nv]
            )
        return point

    def end_configuration(self) -> Array:
        return self.configuration(1.0)


def _interval_product(
    left_center: Array, left_radius: Array, right_center: Array, right_radius: Array, /
) -> tuple[Array, Array]:
    """Midpoint-radius enclosure of an interval matrix product.

    The radius includes a modeled floating-point allowance; it is not a
    directed-rounding certificate.
    """
    center = left_center @ right_center
    absolute_left = jnp.abs(left_center)
    absolute_right = jnp.abs(right_center)
    radius = (
        absolute_left @ right_radius
        + left_radius @ absolute_right
        + left_radius @ right_radius
    )
    gamma = 16.0 * jnp.finfo(center.dtype).eps
    return center, radius + gamma * (absolute_left @ absolute_right + radius)


def _sine_cosine_enclosure(
    lower: Array, upper: Array, /
) -> tuple[Array, Array, Array, Array]:
    """Enclose ``sin`` and ``cos`` over ``[lower, upper]`` with interior extrema.

    Returns midpoint/radius pairs. Intervals of width at least ``2π`` give the
    full range ``[-1, 1]``. Argument-reduction and evaluation errors are covered
    by a modeled allowance proportional to the angle magnitude.
    """
    eps = jnp.finfo(lower.dtype).eps
    allowance = 16.0 * eps * (1.0 + jnp.maximum(jnp.abs(lower), jnp.abs(upper)))
    first = lower - allowance
    last = upper + allowance
    period = 2.0 * pi

    def contains(phase: float, /) -> Array:
        turns = jnp.ceil((first - phase) / period)
        return phase + period * turns <= last + allowance

    full = last - first >= period
    sine_first, sine_last = jnp.sin(first), jnp.sin(last)
    cosine_first, cosine_last = jnp.cos(first), jnp.cos(last)
    sine_low = jnp.where(contains(-0.5 * pi), -1.0, jnp.minimum(sine_first, sine_last))
    sine_high = jnp.where(contains(0.5 * pi), 1.0, jnp.maximum(sine_first, sine_last))
    cosine_low = jnp.where(contains(pi), -1.0, jnp.minimum(cosine_first, cosine_last))
    cosine_high = jnp.where(contains(0.0), 1.0, jnp.maximum(cosine_first, cosine_last))
    sine_low = jnp.clip(jnp.where(full, -1.0, sine_low) - 4.0 * eps, -1.0, 1.0)
    sine_high = jnp.clip(jnp.where(full, 1.0, sine_high) + 4.0 * eps, -1.0, 1.0)
    cosine_low = jnp.clip(jnp.where(full, -1.0, cosine_low) - 4.0 * eps, -1.0, 1.0)
    cosine_high = jnp.clip(jnp.where(full, 1.0, cosine_high) + 4.0 * eps, -1.0, 1.0)
    return (
        0.5 * (sine_low + sine_high),
        0.5 * (sine_high - sine_low),
        0.5 * (cosine_low + cosine_high),
        0.5 * (cosine_high - cosine_low),
    )


def _skew(vector: Array, /) -> Array:
    x, y, z = vector[0], vector[1], vector[2]
    zero = jnp.zeros_like(x)
    return jnp.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape((3, 3))


def _safe_norm(vector: Array, /) -> Array:
    squared = jnp.sum(vector * vector, axis=-1)
    return jnp.where(squared > 0.0, jnp.sqrt(jnp.where(squared > 0.0, squared, 1.0)), 0.0)


def _chordal_scale(angle: Array, /) -> Array:
    """Exact SO(3) operator-norm bound ``2 sin(min(pi, angle) / 2)``."""
    clamped = jnp.minimum(jnp.asarray(pi, dtype=angle.dtype), jnp.maximum(angle, 0.0))
    return 2.0 * jnp.sin(0.5 * clamped)


def _d6_edge_motion(
    q_edge_mid: Array,
    v_edge: Array,
    tau: Array,
    reference_translation: Array,
    anchor: Array,
    frame: Array,
    mask: tuple[bool, bool, bool],
    mode: D6RotationMode,
    /,
) -> tuple[Array, Array, Array, Array]:
    dtype = tau.dtype
    zero = jnp.zeros((), dtype=dtype)
    shift_mid, n_t = _d6_translation_shift(frame, q_edge_mid, mask)
    delta_trans = tau * _safe_norm(v_edge[:n_t]) if n_t > 0 else zero
    v_rot = v_edge[n_t:]
    match mode:
        case "none":
            return (
                delta_trans,
                zero,
                reference_translation + shift_mid,
                jnp.zeros((3,), dtype=dtype),
            )
        case "axial-1":
            delta_angle = tau * jnp.abs(v_rot[0])
        case "euler-2":
            delta_angle = tau * (jnp.abs(v_rot[0]) + jnp.abs(v_rot[1]))
        case "spherical":
            delta_angle = tau * _safe_norm(v_rot)
        case unknown:
            assert_never(unknown)
    return delta_trans, delta_angle, anchor + shift_mid, reference_translation - anchor


def _edge_motion_bounds(
    kind: int,
    q_edge_mid: Array,
    v_edge: Array,
    tau: Array,
    reference_translation: Array,
    anchor: Array,
    axis: Array,
    frame: Array,
    mask: tuple[bool, bool, bool],
    mode: D6RotationMode,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Conservative ``(delta_trans, delta_angle, u_mid, arm)`` for one edge."""
    dtype = tau.dtype
    zero = jnp.zeros((), dtype=dtype)
    zero3 = jnp.zeros((3,), dtype=dtype)
    if kind == int(RigidJointKind.FIXED):
        return zero, zero, reference_translation, zero3
    if kind == int(RigidJointKind.HINGE):
        delta_angle = tau * jnp.abs(v_edge[0]) * _safe_norm(axis)
        return zero, delta_angle, anchor, reference_translation - anchor
    if kind == int(RigidJointKind.PRISMATIC):
        delta_trans = tau * jnp.abs(v_edge[0]) * _safe_norm(axis)
        return delta_trans, zero, reference_translation + axis * q_edge_mid[0], zero3
    if kind == int(RigidJointKind.BALL):
        delta_angle = tau * _safe_norm(v_edge)
        return zero, delta_angle, anchor, reference_translation - anchor
    if kind == int(RigidJointKind.D6):
        return _d6_edge_motion(
            q_edge_mid,
            v_edge,
            tau,
            reference_translation,
            anchor,
            frame,
            mask,
            mode,
        )
    raise ValueError(f"Unsupported articulation edge joint kind: {kind}.")


@final
class ArticulatedPathFrames(StrictModule):
    """Interval enclosures of articulated body frames over a path interval.

    Rotations and positions are midpoint/radius interval enclosures of every
    body transform for all lifted configurations on the interval; rotation
    entries are intersected with ``[-1, 1]``. ``anchor_center``/``anchor_radius``
    enclose each joint anchor in world coordinates.
    """

    rotation_center: Array
    rotation_radius: Array
    position_center: Array
    position_radius: Array
    anchor_center: Array
    anchor_radius: Array


@final
class ArticulatedContactTrajectory(AbstractContactTrajectory):
    """Scene-vertex trajectory of articulated primitives along a lifted path.

    ``evaluate(s)`` is exact native FK of ``q(s)`` for every primitive center
    (sphere, convex core, or subgrid SDF) and capsule endpoint. Interval bounds
    and midpoint displacements uniformly enclose these **vertex-center**
    trajectories without pre-inflating by primitive radii; broadphase search
    and CCD apply ``surface_plan.physical_radius`` (validated to enclose every
    convex core and subgrid SDF around its center) exactly once to obtain
    conservative surface separation bounds without double-counting.

    Interval bounds intersect (1) an interval forward-kinematics box built from
    sine/cosine enclosures of every ancestor hinge (including interior extrema
    and full turns) and prismatic offsets, and (2) a midpoint ball whose radius
    bounds the Jacobian-column speed ``sum |h v_j| |a_j| dist(x, anchor_j)``
    over the interval. Both contract with the interval. For a vertex whose
    ancestor hinges all have exactly zero increment, every ancestor rotation is
    constant and the world path is exactly affine in ``s``; its bounds are
    additionally intersected with the endpoint hull, which keeps cancellation
    between prismatic ancestors (zero net angular velocity of moving hinges is
    not sufficient and keeps the generic bounds). The declared guarantee is
    ``ENCLOSURE_CONSERVATIVE``: analytic enclosures with a modeled, not
    directed-rounding, floating-point allowance.
    """

    geometry: ArticulatedCollisionGeometry
    path: ArticulatedLiftedPath
    _trajectory_id: str = eqx.field(static=True)

    def __init__(
        self, geometry: ArticulatedCollisionGeometry, path: ArticulatedLiftedPath, /
    ) -> None:
        if not isinstance(geometry, ArticulatedCollisionGeometry):
            raise TypeError("geometry must be ArticulatedCollisionGeometry.")
        if not isinstance(path, ArticulatedLiftedPath):
            raise TypeError("path must be ArticulatedLiftedPath.")
        geometry._check(path.articulation)
        self.geometry = geometry
        self.path = path
        self._trajectory_id = canonical_fingerprint(
            {
                "kind": "articulated-lifted-contact-trajectory",
                "geometry": geometry.geometry_id,
                "articulation": path.articulation.prepared_id,
                "dtype": str(path.start_configuration.dtype),
            }
        )

    @property
    def trajectory_id(self) -> str:
        return self._trajectory_id

    @property
    def guarantee_level(self) -> ContactGuaranteeLevel:
        return ContactGuaranteeLevel.ENCLOSURE_CONSERVATIVE

    @property
    def revision(self) -> Array:
        return self.path.path_revision

    def evaluate(self, time: ArrayLike, /) -> Array:
        return self.geometry.vertex_positions(
            self.path.articulation, self.path.configuration(time)
        )

    def frames(
        self, lower_time: ArrayLike, upper_time: ArrayLike, /
    ) -> ArticulatedPathFrames:
        """Enclose every body frame and joint anchor over ``[lower, upper]``."""
        articulation = self.path.articulation
        if not articulation.is_scalar_fixed_tree:
            raise ValueError(
                "Interval frame enclosures are defined for scalar fixed-base trees; "
                "use interval_bounds for general articulations."
            )
        geometry = self.geometry
        dtype = self.path.start_configuration.dtype
        lower, upper, _ = _interval_times(lower_time, upper_time, dtype)
        eps = jnp.finfo(dtype).eps
        first = self.path.configuration(lower)
        last = self.path.configuration(upper)
        coordinate_allowance = (
            8.0
            * eps
            * (jnp.abs(self.path.start_configuration) + jnp.abs(self.path.increment))
        )
        coordinate_low = jnp.minimum(first, last) - coordinate_allowance
        coordinate_high = jnp.maximum(first, last) + coordinate_allowance
        rotation_center = quaternion_rotation_matrix(articulation.reference_orientation)
        rotation_radius = jnp.zeros_like(rotation_center)
        position_center = articulation.reference_position
        position_radius = jnp.zeros_like(position_center)
        identity = jnp.eye(3, dtype=dtype)
        zero_matrix = jnp.zeros((3, 3), dtype=dtype)
        zero_vector = jnp.zeros((3,), dtype=dtype)
        anchors_center: list[Array] = []
        anchors_radius: list[Array] = []
        for edge, (parent, child, kind, dof) in enumerate(
            zip(
                geometry.edge_parents,
                geometry.edge_children,
                geometry.edge_kinds,
                geometry.edge_dofs,
                strict=True,
            )
        ):
            parent_rotation = (rotation_center[parent], rotation_radius[parent])
            parent_position = (position_center[parent], position_radius[parent])
            anchor_local = articulation.parent_anchors[edge]
            anchor, anchor_spread = _interval_product(
                parent_rotation[0], parent_rotation[1], anchor_local, zero_vector
            )
            anchors_center.append(parent_position[0] + anchor)
            anchors_radius.append(parent_position[1] + anchor_spread)
            reference_rotation = articulation.parent_reference_rotation[edge]
            reference_translation = articulation.parent_reference_translation[edge]
            axis = articulation.parent_axes[edge]
            if kind == int(RigidJointKind.HINGE):
                axis_norm = jnp.sqrt(jnp.sum(axis * axis))
                skew = _skew(axis / axis_norm)
                skew_squared = skew @ skew
                sine, sine_radius, cosine, cosine_radius = _sine_cosine_enclosure(
                    axis_norm * coordinate_low[dof], axis_norm * coordinate_high[dof]
                )
                joint_center = identity + sine * skew + (1.0 - cosine) * skew_squared
                joint_radius = sine_radius * jnp.abs(skew) + cosine_radius * jnp.abs(
                    skew_squared
                )
                joint_radius = joint_radius + 16.0 * eps * (
                    jnp.abs(identity) + jnp.abs(skew) + jnp.abs(skew_squared)
                )
                relative_rotation = _interval_product(
                    joint_center, joint_radius, reference_rotation, zero_matrix
                )
                arm, arm_radius = _interval_product(
                    joint_center,
                    joint_radius,
                    reference_translation - anchor_local,
                    zero_vector,
                )
                relative_translation = (anchor_local + arm, arm_radius)
            elif kind == int(RigidJointKind.PRISMATIC):
                offset_center = 0.5 * (coordinate_low[dof] + coordinate_high[dof])
                offset_radius = 0.5 * (coordinate_high[dof] - coordinate_low[dof])
                relative_rotation = (reference_rotation, zero_matrix)
                relative_translation = (
                    reference_translation + axis * offset_center,
                    jnp.abs(axis) * offset_radius
                    + 8.0 * eps * jnp.abs(reference_translation + axis * offset_center),
                )
            else:
                relative_rotation = (reference_rotation, zero_matrix)
                relative_translation = (reference_translation, zero_vector)
            child_rotation, child_rotation_radius = _interval_product(
                parent_rotation[0],
                parent_rotation[1],
                relative_rotation[0],
                relative_rotation[1],
            )
            child_offset, child_offset_radius = _interval_product(
                parent_rotation[0],
                parent_rotation[1],
                relative_translation[0],
                relative_translation[1],
            )
            rotation_low = jnp.maximum(child_rotation - child_rotation_radius, -1.0)
            rotation_high = jnp.minimum(child_rotation + child_rotation_radius, 1.0)
            rotation_center = rotation_center.at[child].set(
                0.5 * (rotation_low + rotation_high)
            )
            rotation_radius = rotation_radius.at[child].set(
                0.5 * (rotation_high - rotation_low)
            )
            position_center = position_center.at[child].set(
                parent_position[0] + child_offset
            )
            position_radius = position_radius.at[child].set(
                parent_position[1]
                + child_offset_radius
                + 8.0 * eps * jnp.abs(parent_position[0] + child_offset)
            )
        anchor_center = (
            jnp.stack(anchors_center)
            if anchors_center
            else jnp.zeros((0, 3), dtype=dtype)
        )
        anchor_radius = (
            jnp.stack(anchors_radius)
            if anchors_radius
            else jnp.zeros((0, 3), dtype=dtype)
        )
        return ArticulatedPathFrames(
            rotation_center,
            rotation_radius,
            position_center,
            position_radius,
            anchor_center,
            anchor_radius,
        )

    def _ancestry(self, frames: ArticulatedPathFrames, /) -> _PathAncestry:
        """Accumulate per-body ancestry quantities by one root-to-leaf pass.

        Edges are in topological order, so each child reads its parent's
        already-accumulated values. Work and workspace are ``O(edges + body
        capacity)``; no vertex-by-edge array is formed.

        For body ``b`` with origin ``o_b``, ancestor hinges ``j`` with anchors
        ``a_j`` and rates ``w_j = |h v_j| |axis_j|``, and ancestor prismatic rates
        ``u_j``, the triangle inequality gives for any point ``x`` rigid on ``b``
        ``|dx/ds| <= P_b + M_b + H_b |x - o_b|`` with ``P_b = sum u_j``,
        ``H_b = sum w_j`` and ``M_b = sum w_j |o_b - a_j|``. Distances are upper
        bounds between interval boxes, propagated by
        ``|o_c - a_j| <= |o_c - o_p| + |o_p - a_j|``.

        ``rotating[b]`` is true when any ancestor hinge has a nonzero
        increment (zero net angular velocity is not sufficient), and
        ``coordinate_error[b]`` bounds the world effect of rounding the lifted
        prismatic coordinates of the ancestors.
        """
        geometry = self.geometry
        articulation = self.path.articulation
        dtype = self.path.start_configuration.dtype
        eps = jnp.finfo(dtype).eps
        capacity = frames.position_center.shape[0]
        prismatic = jnp.zeros((capacity,), dtype=dtype)
        hinge = jnp.zeros((capacity,), dtype=dtype)
        moment = jnp.zeros((capacity,), dtype=dtype)
        coordinate_error = jnp.zeros((capacity,), dtype=dtype)
        rotating = jnp.zeros((capacity,), dtype=jnp.bool_)
        for edge, (parent, child, kind, dof) in enumerate(
            zip(
                geometry.edge_parents,
                geometry.edge_children,
                geometry.edge_kinds,
                geometry.edge_dofs,
                strict=True,
            )
        ):
            hop = _box_distance_upper(
                frames.position_center[child],
                frames.position_radius[child],
                frames.position_center[parent],
                frames.position_radius[parent],
            )
            child_prismatic = prismatic[parent]
            child_hinge = hinge[parent]
            child_moment = moment[parent] + hinge[parent] * hop
            child_error = coordinate_error[parent]
            child_rotating = rotating[parent]
            if dof >= 0:
                increment = self.path.increment[dof]
                axis = articulation.parent_axes[edge]
                axis_norm = jnp.sqrt(jnp.sum(axis * axis))
                rate = jnp.abs(increment) * axis_norm
                if kind == int(RigidJointKind.HINGE):
                    arm = _box_distance_upper(
                        frames.position_center[child],
                        frames.position_radius[child],
                        frames.anchor_center[edge],
                        frames.anchor_radius[edge],
                    )
                    child_hinge = child_hinge + rate
                    child_moment = child_moment + rate * arm
                    child_rotating = child_rotating | (increment != 0.0)
                else:
                    span = jnp.abs(self.path.start_configuration[dof]) + jnp.abs(
                        increment
                    )
                    child_prismatic = child_prismatic + rate
                    child_error = child_error + 8.0 * eps * axis_norm * span
            prismatic = prismatic.at[child].set(child_prismatic)
            hinge = hinge.at[child].set(child_hinge)
            moment = moment.at[child].set(child_moment)
            coordinate_error = coordinate_error.at[child].set(child_error)
            rotating = rotating.at[child].set(child_rotating)
        return _PathAncestry(prismatic, hinge, moment, rotating, coordinate_error)

    def _manifold_body_bounds(
        self, q_mid: Array, tau: Array, /
    ) -> tuple[Array, Array, Array]:
        """Conservative per-body ``(vec_disp, iso_disp, geodesic_angle)`` over ``tau``."""
        articulation = self.path.articulation
        geometry = self.geometry
        velocity = self.path.velocity
        dtype = q_mid.dtype
        capacity = articulation.reference_position.shape[0]
        body_vec_disp = jnp.zeros((capacity, 3), dtype=dtype)
        body_iso_disp = jnp.zeros((capacity,), dtype=dtype)
        body_angle = jnp.zeros((capacity,), dtype=dtype)
        for root_idx, motion, rv in zip(
            articulation.root_indices,
            articulation.root_motions,
            articulation.root_v_slices,
            strict=True,
        ):
            match motion:
                case "fixed":
                    pass
                case "free":
                    v_lin = velocity[rv.start : rv.start + 3]
                    v_ang = velocity[rv.start + 3 : rv.stop]
                    body_vec_disp = body_vec_disp.at[root_idx].set(tau * jnp.abs(v_lin))
                    body_angle = body_angle.at[root_idx].set(tau * _safe_norm(v_ang))
                case unknown:
                    assert_never(unknown)
        for edge, (parent, child, kind) in enumerate(
            zip(
                geometry.edge_parents,
                geometry.edge_children,
                geometry.edge_kinds,
                strict=True,
            )
        ):
            q_slice = articulation.joint_configuration_slices[edge]
            v_slice = articulation.joint_velocity_slices[edge]
            delta_trans, delta_angle, u_mid, arm_vec = _edge_motion_bounds(
                kind,
                q_mid[q_slice],
                velocity[v_slice],
                tau,
                articulation.parent_reference_translation[edge],
                articulation.parent_anchors[edge],
                articulation.parent_axes[edge],
                articulation.parent_frames[edge],
                articulation.edge_d6_translation_masks[edge],
                articulation.edge_d6_rotation_modes[edge],
            )
            parent_angle = body_angle[parent]
            child_angle = parent_angle + delta_angle
            child_iso = (
                body_iso_disp[parent]
                + delta_trans
                + _chordal_scale(parent_angle) * _safe_norm(u_mid)
                + _chordal_scale(child_angle) * _safe_norm(arm_vec)
            )
            body_vec_disp = body_vec_disp.at[child].set(body_vec_disp[parent])
            body_iso_disp = body_iso_disp.at[child].set(child_iso)
            body_angle = body_angle.at[child].set(child_angle)
        return body_vec_disp, body_iso_disp, body_angle

    def _manifold_interval_bounds(
        self, lower: Array, upper: Array, interval_valid: Array, /
    ) -> tuple[ContactPathEnclosure, ContactPathMidpointBound]:
        """Conservative midpoint-ball + SO(3) chordal enclosure for general articulations."""
        articulation = self.path.articulation
        geometry = self.geometry
        dtype = self.path.start_configuration.dtype
        eps = jnp.finfo(dtype).eps
        midpoint = 0.5 * (lower + upper)
        tau = 0.5 * jnp.maximum(upper - lower, 0.0) * jnp.abs(self.path.step_size)
        q_mid = self.path.configuration(midpoint)
        positions = geometry.vertex_positions(articulation, q_mid)
        body_vec_disp, body_iso_disp, body_angle = self._manifold_body_bounds(q_mid, tau)
        bodies = geometry.vertex_body_indices
        local = geometry.vertex_local_positions.astype(dtype)
        local_norm = _safe_norm(local)
        iso_part = body_iso_disp[bodies] + _chordal_scale(body_angle[bodies]) * local_norm
        vec_part = body_vec_disp[bodies]
        raw_displacement = _safe_norm(vec_part) + iso_part
        raw_radius = vec_part + iso_part[:, None]
        edge_count = len(geometry.edge_kinds)
        scale = (
            jnp.max(jnp.abs(positions), axis=-1)
            + local_norm
            + jnp.max(jnp.abs(articulation.reference_position))
            + 1.0
        )
        allowance = 64.0 * (edge_count + len(articulation.root_indices) + 1) * eps * scale
        displacement = raw_displacement * (1.0 + 16.0 * eps) + 2.0 * allowance
        radius = raw_radius * (1.0 + 16.0 * eps) + 2.0 * allowance[:, None]
        enclosure_lower = positions - radius
        enclosure_upper = positions + radius
        finite = (
            jnp.all(jnp.isfinite(enclosure_lower))
            & jnp.all(jnp.isfinite(enclosure_upper))
            & jnp.all(jnp.isfinite(positions))
            & jnp.all(jnp.isfinite(displacement))
        )
        successful = finite & interval_valid & jnp.all(enclosure_lower <= enclosure_upper)
        level = jnp.asarray(int(self.guarantee_level), dtype=jnp.int32)
        return (
            ContactPathEnclosure(
                enclosure_lower,
                enclosure_upper,
                lower,
                upper,
                level,
                self.revision,
                finite,
                successful,
                self.trajectory_id,
            ),
            ContactPathMidpointBound(
                midpoint,
                positions,
                displacement,
                lower,
                upper,
                level,
                self.revision,
                finite,
                successful,
                self.trajectory_id,
            ),
        )

    def interval_bounds(
        self, lower_time: ArrayLike = 0.0, upper_time: ArrayLike = 1.0, /
    ) -> tuple[ContactPathEnclosure, ContactPathMidpointBound]:
        articulation = self.path.articulation
        geometry = self.geometry
        dtype = self.path.start_configuration.dtype
        lower, upper, interval_valid = _interval_times(lower_time, upper_time, dtype)
        if not (
            articulation.is_scalar_fixed_tree and len(articulation.root_indices) == 1
        ):
            return self._manifold_interval_bounds(lower, upper, interval_valid)
        eps = jnp.finfo(dtype).eps
        frames = self.frames(lower, upper)
        bodies = geometry.vertex_body_indices
        local = geometry.vertex_local_positions.astype(dtype)
        local_absolute = jnp.abs(local)
        rotation = frames.rotation_center[bodies]
        rotation_radius = frames.rotation_radius[bodies]
        box_center = (
            frames.position_center[bodies] + (rotation @ local[..., None])[..., 0]
        )
        box_radius = (
            frames.position_radius[bodies]
            + (rotation_radius @ local_absolute[..., None])[..., 0]
            + 16.0
            * eps
            * (
                (jnp.abs(rotation) @ local_absolute[..., None])[..., 0]
                + jnp.abs(frames.position_center[bodies])
            )
        )
        midpoint = 0.5 * (lower + upper)
        positions = self.evaluate(midpoint)
        edge_count = len(geometry.edge_kinds)
        scale = (
            jnp.max(jnp.abs(positions), axis=-1)
            + jnp.sqrt(jnp.sum(local * local, axis=-1))
            + jnp.max(jnp.abs(frames.position_center))
        )
        evaluation_allowance = 64.0 * (edge_count + 1) * eps * scale
        ancestry = self._ancestry(frames)
        origin_distance = _box_distance_upper(
            box_center,
            box_radius,
            frames.position_center[bodies],
            frames.position_radius[bodies],
        )
        speed = (
            ancestry.prismatic[bodies]
            + ancestry.moment[bodies]
            + ancestry.hinge[bodies] * origin_distance
        )
        displacement = (
            0.5 * (upper - lower) * speed * (1.0 + 16.0 * eps)
            + 2.0 * evaluation_allowance
        )
        enclosure_lower = jnp.maximum(
            positions - displacement[:, None],
            box_center - box_radius - evaluation_allowance[:, None],
        )
        enclosure_upper = jnp.minimum(
            positions + displacement[:, None],
            box_center + box_radius + evaluation_allowance[:, None],
        )
        # Constant-rotation ancestry: when every ancestor hinge increment is
        # exactly zero, all ancestor rotations are fixed and the vertex path is
        # exactly affine in s, so it lies in the hull of its endpoint positions.
        # Summed independent joint intervals cannot express cancellation between
        # prismatic ancestors moving in opposite directions.
        affine = ~ancestry.rotating[bodies]
        coordinate_error = ancestry.coordinate_error[bodies]
        first = self.evaluate(lower)
        last = self.evaluate(upper)
        affine_scale = (
            jnp.maximum(
                jnp.maximum(
                    jnp.max(jnp.abs(first), axis=-1), jnp.max(jnp.abs(last), axis=-1)
                ),
                jnp.max(jnp.abs(positions), axis=-1),
            )
            + jnp.sqrt(jnp.sum(local * local, axis=-1))
            + jnp.max(jnp.abs(frames.position_center))
        )
        affine_allowance = 64.0 * (edge_count + 1) * eps * affine_scale + coordinate_error
        affine_displacement = (
            0.5 * jnp.sqrt(jnp.sum((last - first) ** 2, axis=-1)) * (1.0 + 16.0 * eps)
            + 2.0 * affine_allowance
        )
        displacement = jnp.where(
            affine, jnp.minimum(displacement, affine_displacement), displacement
        )
        enclosure_lower = jnp.where(
            affine[:, None],
            jnp.maximum(
                enclosure_lower, jnp.minimum(first, last) - affine_allowance[:, None]
            ),
            enclosure_lower,
        )
        enclosure_upper = jnp.where(
            affine[:, None],
            jnp.minimum(
                enclosure_upper, jnp.maximum(first, last) + affine_allowance[:, None]
            ),
            enclosure_upper,
        )
        finite = (
            jnp.all(jnp.isfinite(enclosure_lower))
            & jnp.all(jnp.isfinite(enclosure_upper))
            & jnp.all(jnp.isfinite(positions))
            & jnp.all(jnp.isfinite(displacement))
        )
        successful = finite & interval_valid & jnp.all(enclosure_lower <= enclosure_upper)
        level = jnp.asarray(int(self.guarantee_level), dtype=jnp.int32)
        return (
            ContactPathEnclosure(
                enclosure_lower,
                enclosure_upper,
                lower,
                upper,
                level,
                self.revision,
                finite,
                successful,
                self.trajectory_id,
            ),
            ContactPathMidpointBound(
                midpoint,
                positions,
                displacement,
                lower,
                upper,
                level,
                self.revision,
                finite,
                successful,
                self.trajectory_id,
            ),
        )

    def bounds(
        self, lower_time: ArrayLike, upper_time: ArrayLike, /
    ) -> tuple[Array, Array]:
        enclosure, _ = self.interval_bounds(lower_time, upper_time)
        return enclosure.lower, enclosure.upper

    def enclosure(
        self, lower_time: ArrayLike = 0.0, upper_time: ArrayLike = 1.0, /
    ) -> ContactPathEnclosure:
        return self.interval_bounds(lower_time, upper_time)[0]

    def midpoint_bound(
        self, lower_time: ArrayLike = 0.0, upper_time: ArrayLike = 1.0, /
    ) -> ContactPathMidpointBound:
        return self.interval_bounds(lower_time, upper_time)[1]


__all__ = [
    "ArticulatedCollisionGeometry",
    "ArticulatedContactTrajectory",
    "ArticulatedLiftedPath",
    "ArticulatedPathFrames",
    "ArticulatedPrimitiveKind",
]
