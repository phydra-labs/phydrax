#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host validation of labeled multiregion surfaces with exact predicates.

Four independent certificates are combined:

1. **Region cycles.** For every edge and finite label, the signed incidence of
   the label's oriented boundary faces must vanish (the boundary of the 2-chain
   is zero). An odd unsigned count means the region is open; an even count with
   a nonzero sum means inconsistent labels or orientation.
2. **Wedge labels.** The faces around each edge are ordered counterclockwise
   about ``v1 - v0`` with exact ``orient3d`` signs. Between consecutive faces
   ``a -> b`` the wedge region must be the same seen from both faces: it is
   ``right(a)`` when ``a`` traverses ``v0 -> v1`` and ``left(a)`` otherwise, and
   ``left(b)`` when ``b`` traverses ``v0 -> v1`` and ``right(b)`` otherwise. An
   edge with no mismatched wedge is interior; exactly one mismatched wedge
   between two boundary labels is a wire border; anything else is rejected.
3. **Vertex stars and region connectivity.** Every sheet meets a vertex in one
   fan (no singular pinch points); under the dry-foam profile every pair of
   regions meeting at an interior vertex shares a film there (complete region
   graph). Face sides joined across consistent wedges give the connected
   components of every label; a finite region must be one component.
4. **Embedding.** Exact face degeneracy, positive signed finite-region volumes
   and BVH broad phase plus exact triangle-pair narrow phase for
   self-intersection away from shared vertices and edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ..._bvh import bvh_overlap_pair_blocks, host_tree_arrays, PackedBVH, prepare_bvh
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._geometry_predicates import (
    orient2d,
    orient3d,
    PredicateMode,
    resolve_host_predicate_mode,
)
from ..._meshcore._multiregion import (
    multiregion_degenerate_faces,
    multiregion_edge_wedges,
    multiregion_region_cycles,
    multiregion_shell_nesting,
    multiregion_vertex_stars,
)
from .._rational import (
    fraction_down,
    fraction_up,
    rational_cross,
    rational_dot,
    rational_point3,
    rational_sub,
    RationalPoint3,
)
from ._contracts import (
    DRY_FOAM_EDGE_VALENCE,
    DRY_FOAM_VERTEX_REGIONS,
    MultiRegionSurfaceEvidence,
    MultiRegionSurfaceStatus,
    MultiRegionSurfaceValidationPolicy,
)
from ._state import MultiRegionSurfaceState
from ._topology import MultiRegionSurfaceTopology


_PROJECTION_AXES = np.asarray(((1, 2), (0, 2), (0, 1)))
_FLOAT64_EPS = float(np.finfo(np.float64).eps)
_FLOAT64_TINY = float(np.finfo(np.float64).tiny)
_FLOAT64_ETA = float(np.nextafter(0.0, 1.0))


@dataclass(frozen=True, slots=True)
class _Combinatorial:
    consistent: bool
    inconsistent_edges: int
    watertight: bool
    open_edges: int


@dataclass(frozen=True, slots=True)
class _Wedges:
    consistent: bool
    inconsistent_edges: int
    border: np.ndarray
    uncertain: int
    links: np.ndarray


@dataclass(frozen=True, slots=True)
class _Stars:
    singular: np.ndarray
    incomplete: np.ndarray


@dataclass(frozen=True, slots=True)
class _Valence:
    supported: bool
    maximum_edge: int
    maximum_vertex_regions: int
    nonphysical_edges: int
    nonphysical_vertices: int


@dataclass(frozen=True, slots=True)
class _Intersections:
    checked: bool
    intersecting: int
    uncertain: int
    candidates: int


def _region_cycles(
    labels: np.ndarray,
    face_edges: np.ndarray,
    face_edge_signs: np.ndarray,
    finite: np.ndarray,
    edge_count: int,
    region_count: int,
    /,
) -> _Combinatorial:
    """Signed/unsigned incidence of every finite label at every edge (exact)."""
    native = multiregion_region_cycles(
        labels, face_edges, face_edge_signs, finite, edge_count, region_count
    )
    if native is not None:
        inc_edges, open_edges = native
        return _Combinatorial(
            consistent=inc_edges == 0,
            inconsistent_edges=inc_edges,
            watertight=open_edges == 0,
            open_edges=open_edges,
        )
    edges = face_edges.reshape(-1)
    signs = face_edge_signs.reshape(-1)
    left = np.repeat(labels[:, 0], 3)
    right = np.repeat(labels[:, 1], 3)
    keys = np.concatenate((edges * region_count + left, edges * region_count + right))
    contributions = np.concatenate((signs, -signs))
    signed = np.zeros((edge_count * region_count,), dtype=np.int64)
    counts = np.zeros((edge_count * region_count,), dtype=np.int64)
    np.add.at(signed, keys, contributions)
    np.add.at(counts, keys, 1)
    signed = signed.reshape((edge_count, region_count))[:, finite]
    counts = counts.reshape((edge_count, region_count))[:, finite]
    open_edges = np.any(counts % 2 == 1, axis=1)
    inconsistent = np.any((counts % 2 == 0) & (signed != 0), axis=1)
    return _Combinatorial(
        consistent=not bool(np.any(inconsistent)),
        inconsistent_edges=int(np.count_nonzero(inconsistent)),
        watertight=not bool(np.any(open_edges)),
        open_edges=int(np.count_nonzero(open_edges)),
    )


def _opposite_vertices(
    faces: np.ndarray, edges: np.ndarray, edge_faces: np.ndarray, /
) -> np.ndarray:
    """Vertex of each incident face not on its edge, shaped like ``edge_faces``."""
    rows = faces[np.maximum(edge_faces, 0)]
    on_edge = (rows == edges[:, None, 0:1]) | (rows == edges[:, None, 1:2])
    return np.take_along_axis(rows, np.argmax(~on_edge, axis=2)[..., None], axis=2)[
        ..., 0
    ]


def _cyclic_order(
    points: np.ndarray,
    edges: np.ndarray,
    opposite: np.ndarray,
    mode: PredicateMode,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact counterclockwise order of equal-valence faces about ``v1 - v0``.

    Rays are grouped against the first face (0: itself, 1: upper open half,
    2: antiparallel, 3: lower open half) and ranked inside their half by the
    number of rays preceding them; coincident keys mark overlapping faces.
    """
    count, valence = opposite.shape
    v0 = points[edges[:, 0]][:, None, None, :]
    v1 = points[edges[:, 1]][:, None, None, :]
    rays = points[opposite]
    first = np.broadcast_to(rays[:, :, None, :], (count, valence, valence, 3))
    second = np.broadcast_to(rays[:, None, :, :], (count, valence, valence, 3))
    sigma = orient3d(
        np.broadcast_to(v0, first.shape),
        np.broadcast_to(v1, first.shape),
        first,
        second,
        mode=mode,
    )
    signs = np.asarray(sigma.signs, dtype=np.int16)
    certain = np.all(np.asarray(sigma.certain), axis=(1, 2))
    reference = signs[:, 0, :]
    triangle = np.stack((points[edges[:, 0]], points[edges[:, 1]], rays[:, 0]), axis=1)
    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    axes = _PROJECTION_AXES[np.argmax(np.abs(normal), axis=1)]

    def project(values: np.ndarray, /) -> np.ndarray:
        return np.take_along_axis(values, axes[:, None, :], axis=-1)

    base = np.broadcast_to(
        project(points[edges[:, 0]][:, None, :]), rays.shape[:2] + (2,)
    )
    tip = np.broadcast_to(project(points[edges[:, 1]][:, None, :]), rays.shape[:2] + (2,))
    side = orient2d(base, tip, project(rays), mode=mode)
    side_signs = np.asarray(side.signs, dtype=np.int16)
    certain &= np.all(np.asarray(side.certain), axis=1)
    same_side = side_signs == side_signs[:, :1]
    group = np.where(
        reference > 0, 1, np.where(reference < 0, 3, np.where(same_side, 0, 2))
    )
    same_group = group[:, :, None] == group[:, None, :]
    precedes = same_group & (signs > 0)
    rank = np.sum(precedes, axis=1)
    key = group * valence + rank
    order = np.argsort(key, axis=1, kind="stable")
    ordered_keys = np.take_along_axis(key, order, axis=1)
    distinct = np.all(np.diff(ordered_keys, axis=1) != 0, axis=1)
    return order, certain & distinct


def _edge_wedges(
    edges: np.ndarray,
    edge_faces: np.ndarray,
    edge_signs: np.ndarray,
    finite: np.ndarray,
    points: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    mode: PredicateMode,
    /,
) -> _Wedges:
    """Exact wedge-label consistency of the given edges.

    ``edge_faces``/``edge_signs`` are ``-1``/``0`` padded incidence rows. The
    returned ``links`` join face sides ``2 f + s`` (``s = 0`` left, ``1`` right)
    across every consistent wedge; they generate the label components.
    """
    if mode is PredicateMode.EXACT:
        native = multiregion_edge_wedges(
            points, faces, labels, edges, edge_faces, edge_signs, finite
        )
        if native is not None:
            inc_edges, unc_edges, border_arr, links_arr = native
            return _Wedges(
                consistent=inc_edges == 0,
                inconsistent_edges=inc_edges,
                border=border_arr,
                uncertain=unc_edges,
                links=links_arr,
            )
    valence = np.sum(edge_faces >= 0, axis=1)
    inconsistent = np.zeros((edges.shape[0],), dtype=np.bool_)
    border = np.zeros((edges.shape[0],), dtype=np.bool_)
    uncertain = 0
    links = [np.zeros((0, 2), dtype=np.int64)]
    for width in np.unique(valence):
        rows = np.flatnonzero(valence == width)
        local_faces = edge_faces[rows, :width]
        local_signs = edge_signs[rows, :width]
        if width <= 2:
            order = np.broadcast_to(np.arange(width), local_faces.shape)
            certain = np.ones((rows.size,), dtype=np.bool_)
        else:
            opposite = _opposite_vertices(faces, edges[rows], local_faces)
            order, certain = _cyclic_order(points, edges[rows], opposite, mode)
        ordered_faces = np.take_along_axis(local_faces, order, axis=1)
        ordered_signs = np.take_along_axis(local_signs, order, axis=1)
        face_left = labels[ordered_faces, 0]
        face_right = labels[ordered_faces, 1]
        after = np.where(ordered_signs > 0, face_right, face_left)
        before = np.where(ordered_signs > 0, face_left, face_right)
        following = np.roll(before, -1, axis=1)
        mismatch = after != following
        mismatches = np.sum(mismatch, axis=1)
        mismatch_boundary = np.all(
            ~mismatch | (~finite[after] & ~finite[following]), axis=1
        )
        is_border = (mismatches == 1) & mismatch_boundary & certain
        bad = ~certain | (mismatches >= 2) | ((mismatches == 1) & ~mismatch_boundary)
        inconsistent[rows] = bad
        border[rows] = is_border
        uncertain += int(np.count_nonzero(~certain))
        after_sides = 2 * ordered_faces + np.where(ordered_signs > 0, 1, 0)
        before_sides = 2 * ordered_faces + np.where(ordered_signs > 0, 0, 1)
        joined = ~mismatch & certain[:, None]
        links.append(
            np.stack(
                (after_sides[joined], np.roll(before_sides, -1, axis=1)[joined]), axis=1
            )
        )
    return _Wedges(
        consistent=not bool(np.any(inconsistent)),
        inconsistent_edges=int(np.count_nonzero(inconsistent)),
        border=border,
        uncertain=uncertain,
        links=np.concatenate(links).astype(np.int64),
    )


def _wedge_labels(
    topology: MultiRegionSurfaceTopology,
    points: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    mode: PredicateMode,
    /,
) -> _Wedges:
    """Exact wedge-label consistency of every active edge."""
    return _edge_wedges(
        np.asarray(topology.edges[: topology.edge_count], dtype=np.int64),
        np.asarray(topology.edge_faces[: topology.edge_count], dtype=np.int64),
        np.asarray(topology.edge_face_signs[: topology.edge_count], dtype=np.int64),
        np.asarray(topology.region_finite),
        points,
        faces,
        labels,
        mode,
    )


def _region_components(
    labels: np.ndarray, links: np.ndarray, region_count: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Connected components of every label: counts per region, component per face side."""
    sides = 2 * labels.shape[0]
    graph = sp.coo_matrix(
        (np.ones((links.shape[0],)), (links[:, 0], links[:, 1])), shape=(sides, sides)
    )
    _, component = connected_components(graph, directed=False)
    keys = np.unique(
        np.stack(
            (
                np.asarray(labels, dtype=np.int64).reshape(-1),
                np.asarray(component, dtype=np.int64),
            ),
            axis=1,
        ),
        axis=0,
    )
    return np.bincount(keys[:, 0], minlength=region_count), component


def _component_volumes(
    points: np.ndarray, faces: np.ndarray, labels: np.ndarray, component: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Signed enclosed volume and region of every face-side component.

    A component of a finite label is a closed 2-cycle, so its signed volume is
    independent of the reference point: positive for an outer shell, negative
    for the boundary of an enclosed cavity. One spatially connected finite
    region has exactly one positive shell.
    """
    corners = points[faces] - np.mean(points, axis=0)
    volume = np.sum(corners[:, 0] * np.cross(corners[:, 1], corners[:, 2]), axis=1) / 6.0
    side_volume = np.stack((volume, -volume), axis=1).reshape(-1)
    count = int(np.max(component)) + 1
    region = np.zeros((count,), dtype=np.int64)
    region[component] = labels.reshape(-1)
    return np.bincount(component, weights=side_volume, minlength=count), region


def _vertex_stars(
    faces: np.ndarray,
    labels: np.ndarray,
    edge_faces: np.ndarray,
    edges: np.ndarray,
    border: np.ndarray,
    vertex_count: int,
    region_count: int,
    /,
) -> _Stars:
    """Singular sheet fans and incomplete region graphs at every vertex (exact).

    Corners of one sheet are joined across the manifold (two-face, same-pair)
    edges at both edge vertices; more than one component per
    ``(vertex, pair)`` is a singular vertex. The region graph of a vertex has
    its incident regions as nodes and the pairs of its incident faces as
    edges; it is complete when it has ``n (n - 1) / 2`` pairs. Border vertices
    (wires) are exempt from completeness.
    """
    native = multiregion_vertex_stars(
        faces, labels, edges, edge_faces, border, vertex_count, region_count
    )
    if native is not None:
        return _Stars(singular=native[0], incomplete=native[1])
    ordered = np.sort(labels, axis=1)
    pair_key = ordered[:, 0] * region_count + ordered[:, 1]
    corner_vertices = faces.reshape(-1)
    corner_pairs = np.repeat(pair_key, 3)
    valence = np.sum(edge_faces >= 0, axis=1)
    padded = np.full(
        (edge_faces.shape[0], max(2, edge_faces.shape[1])), -1, dtype=np.int64
    )
    padded[:, : edge_faces.shape[1]] = edge_faces
    first, second = padded[:, 0], padded[:, 1]
    manifold = (valence == 2) & (pair_key[first] == pair_key[np.maximum(second, 0)])
    rows, cols = [], []
    for end in (0, 1):
        vertex = edges[manifold, end]
        left = first[manifold]
        right = second[manifold]
        rows.append(3 * left + np.argmax(faces[left] == vertex[:, None], axis=1))
        cols.append(3 * right + np.argmax(faces[right] == vertex[:, None], axis=1))
    corners = corner_vertices.size
    row = np.concatenate(rows)
    graph = sp.coo_matrix(
        (np.ones((row.size,)), (row, np.concatenate(cols))), shape=(corners, corners)
    )
    _, component = connected_components(graph, directed=False)
    slot_key = np.asarray(corner_vertices, dtype=np.int64) * (
        region_count * region_count
    ) + np.asarray(corner_pairs, dtype=np.int64)
    fans = np.unique(
        np.stack((slot_key, np.asarray(component, dtype=np.int64)), axis=1), axis=0
    )
    slots, fan_count = np.unique(fans[:, 0], return_counts=True)
    singular = np.zeros((vertex_count,), dtype=np.bool_)
    singular[slots[fan_count > 1] // (region_count * region_count)] = True
    vertex_regions = np.unique(
        np.repeat(corner_vertices, 2) * region_count
        + np.repeat(labels, 3, axis=0).reshape(-1)
    )
    vertex_pairs = np.unique(
        corner_vertices * (region_count * region_count) + corner_pairs
    )
    regions = np.bincount(vertex_regions // region_count, minlength=vertex_count)
    pairs = np.bincount(
        vertex_pairs // (region_count * region_count), minlength=vertex_count
    )
    border_vertices = np.zeros((vertex_count,), dtype=np.bool_)
    border_vertices[edges[border].reshape(-1)] = True
    incomplete = (pairs != regions * (regions - 1) // 2) & ~border_vertices
    return _Stars(singular=singular, incomplete=incomplete)


def _valence_support(
    topology: MultiRegionSurfaceTopology,
    faces: np.ndarray,
    labels: np.ndarray,
    border: np.ndarray,
    profile: str,
    /,
) -> _Valence:
    """Edge valence and vertex region counts against the validation profile."""
    edge_faces = np.asarray(topology.edge_faces[: topology.edge_count], dtype=np.int64)
    edges = np.asarray(topology.edges[: topology.edge_count], dtype=np.int64)
    valence = np.sum(edge_faces >= 0, axis=1)
    vertex_count = topology.vertex_count
    corner_vertices = np.repeat(faces.reshape(-1), 2)
    corner_regions = np.tile(labels, (1, 3)).reshape(-1)
    region_keys = np.unique(corner_vertices * topology.region_count + corner_regions)
    regions_per_vertex = np.bincount(
        region_keys // topology.region_count, minlength=vertex_count
    )
    border_vertices = np.zeros((vertex_count,), dtype=np.bool_)
    border_vertices[edges[border].reshape(-1)] = True
    match profile:
        case "general":
            bad_edges = np.zeros_like(border)
            bad_vertices = np.zeros((vertex_count,), dtype=np.bool_)
        case "dry_foam":
            bad_edges = ~border & (valence != 2) & (valence != DRY_FOAM_EDGE_VALENCE)
            bad_vertices = ~border_vertices & (
                regions_per_vertex > DRY_FOAM_VERTEX_REGIONS
            )
        case "manifold_two_region":
            profile_admitted = (
                topology.region_count == 2
                and topology.region_pair_count == 1
                and len(topology.finite_region_indices) == 1
                and len(topology.boundary_region_indices) == 1
            )
            bad_edges = border | (valence != 2) | (not profile_admitted)
            bad_vertices = (regions_per_vertex != 2) | (not profile_admitted)
        case _:
            raise ValueError(f"Unknown validation profile {profile!r}.")
    return _Valence(
        supported=not (bool(np.any(bad_edges)) or bool(np.any(bad_vertices))),
        maximum_edge=int(np.max(valence)),
        maximum_vertex_regions=int(np.max(regions_per_vertex)),
        nonphysical_edges=int(np.count_nonzero(bad_edges)),
        nonphysical_vertices=int(np.count_nonzero(bad_vertices)),
    )


def _degenerate_faces(
    triangles: np.ndarray, mode: PredicateMode, /
) -> tuple[np.ndarray, np.ndarray]:
    """Exactly collinear faces: every coordinate projection has zero orientation.

    One certified nonzero projection proves a face nondegenerate; otherwise all
    three projections must be certified.
    """
    if mode is PredicateMode.EXACT and triangles.shape[0] > 0:
        flat_points = np.ascontiguousarray(triangles, dtype=np.float64).reshape((-1, 3))
        indexed_faces = np.arange(3 * triangles.shape[0], dtype=np.int64).reshape((-1, 3))
        native = multiregion_degenerate_faces(flat_points, indexed_faces)
        if native is not None:
            return native
    degenerate = np.ones((triangles.shape[0],), dtype=np.bool_)
    all_certain = np.ones((triangles.shape[0],), dtype=np.bool_)
    proven = np.zeros((triangles.shape[0],), dtype=np.bool_)
    for axes in _PROJECTION_AXES:
        projected = triangles[:, :, axes]
        result = orient2d(projected[:, 0], projected[:, 1], projected[:, 2], mode=mode)
        signs = np.asarray(result.signs)
        certain = np.asarray(result.certain)
        degenerate &= signs == 0
        all_certain &= certain
        proven |= certain & (signs != 0)
    return degenerate & ~proven, proven | all_certain


def _signed_volumes(
    points: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    finite_indices: tuple[int, ...],
    region_count: int,
    /,
) -> np.ndarray:
    """Divergence-theorem volumes of finite regions about the vertex centroid."""
    centered = points - np.mean(points, axis=0)
    corners = centered[faces]
    contribution = (
        np.sum(corners[:, 0] * np.cross(corners[:, 1], corners[:, 2]), axis=1) / 6.0
    )
    volumes = np.zeros((region_count,), dtype=np.float64)
    np.add.at(volumes, labels[:, 0], contribution)
    np.add.at(volumes, labels[:, 1], -contribution)
    return volumes[list(finite_indices)]


def _euler_characteristics(
    faces: np.ndarray,
    labels: np.ndarray,
    face_edges: np.ndarray,
    finite_indices: tuple[int, ...],
    /,
) -> tuple[int, ...]:
    values = []
    for region in finite_indices:
        selected = np.any(labels == region, axis=1)
        vertices = np.unique(faces[selected]).size
        edges = np.unique(face_edges[selected]).size
        values.append(vertices - edges + int(np.count_nonzero(selected)))
    return tuple(values)


def _self_intersections(
    points: np.ndarray,
    faces: np.ndarray,
    valid: np.ndarray,
    /,
) -> tuple[_Intersections, PackedBVH | None]:
    """Exhaustively scan BVH-overlap face pairs with exact narrow predicates."""
    from .._triangle_intersection import _triangle_pairs_intersect

    selected = np.flatnonzero(valid)
    if selected.size < 2:
        return _Intersections(True, 0, 0, 0), None
    triangles = points[faces[selected]]
    bvh = prepare_bvh(
        np.min(triangles, axis=1), np.max(triangles, axis=1), dtype=np.float64
    )
    intersecting = 0
    uncertain = 0
    candidates = 0
    for first, second in bvh_overlap_pair_blocks(bvh, bvh, include_touching=True):
        keep = first < second
        first = selected[first[keep]]
        second = selected[second[keep]]
        candidates += first.size
        if first.size:
            hit, certain = _triangle_pairs_intersect(points, faces[first], faces[second])
            intersecting += int(np.count_nonzero(hit & certain))
            uncertain += int(np.count_nonzero(~certain))
    shared_bvh = bvh if selected.size == faces.shape[0] else None
    return _Intersections(True, intersecting, uncertain, candidates), shared_bvh


@dataclass(frozen=True, slots=True)
class _Connectivity:
    singular_vertices: int
    incomplete_vertices: int
    completeness_required: bool
    disconnected_finite_regions: int
    component_counts: tuple[int, ...]
    face_side_components: np.ndarray


def _exact_vertex(
    points: np.ndarray, cache: dict[int, RationalPoint3], index: int, /
) -> RationalPoint3:
    cached = cache.get(index)
    if cached is None:
        cached = rational_point3(points[index])
        cache[index] = cached
    return cached


def _rational_point_bounds(
    point: RationalPoint3, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return binary64 approximation, directed bounds, and exact half-width error."""
    approx = np.asarray(
        (float(point[0]), float(point[1]), float(point[2])), dtype=np.float64
    )
    lower = np.asarray(
        (fraction_down(point[0]), fraction_down(point[1]), fraction_down(point[2])),
        dtype=np.float64,
    )
    upper = np.asarray(
        (fraction_up(point[0]), fraction_up(point[1]), fraction_up(point[2])),
        dtype=np.float64,
    )
    return approx, lower, upper, upper - lower


def _ray_hits_boxes(
    origin_lo: np.ndarray,
    origin_hi: np.ndarray,
    direction_lo: np.ndarray,
    direction_hi: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    /,
) -> np.ndarray:
    """Conservative AABB filter for boxes that may meet the open ray ``t > 0``."""
    count = box_min.shape[0]
    may_hit = np.ones((count,), dtype=np.bool_)
    t_low = np.zeros((count,), dtype=np.float64)
    t_high = np.full((count,), np.inf, dtype=np.float64)
    lower_scale = 1.0 - 8.0 * _FLOAT64_EPS
    upper_scale = 1.0 + 8.0 * _FLOAT64_EPS
    tiny_pad = 16.0 * _FLOAT64_TINY
    with np.errstate(over="ignore", under="ignore"):
        for axis in range(3):
            d_lo_raw = float(direction_lo[axis])
            d_hi_raw = float(direction_hi[axis])
            if d_lo_raw == 0.0 and d_hi_raw == 0.0:
                may_hit &= (box_min[:, axis] <= origin_hi[axis]) & (
                    origin_lo[axis] <= box_max[:, axis]
                )
                continue
            if d_lo_raw > 0.0:
                d_lo, d_hi = d_lo_raw, d_hi_raw
                o_lo, o_hi = float(origin_lo[axis]), float(origin_hi[axis])
                lo, hi = box_min[:, axis], box_max[:, axis]
            elif d_hi_raw < 0.0:
                d_lo, d_hi = -d_hi_raw, -d_lo_raw
                o_lo, o_hi = -float(origin_hi[axis]), -float(origin_lo[axis])
                lo, hi = -box_max[:, axis], -box_min[:, axis]
            else:
                continue
            may_hit &= hi >= o_lo
            raw_t0 = np.where(lo > o_hi, lo - o_hi, 0.0) / d_hi
            t0 = np.where(
                np.isfinite(raw_t0),
                np.maximum(0.0, raw_t0 * lower_scale - tiny_pad),
                0.0,
            )
            raw_t1 = np.where(hi >= o_lo, hi - o_lo, 0.0) / d_lo
            t1 = np.where(
                np.isfinite(raw_t1),
                raw_t1 * upper_scale + tiny_pad,
                np.inf,
            )
            t_low = np.maximum(t_low, t0)
            t_high = np.minimum(t_high, t1)
    return may_hit & (t_low <= t_high)


def _bvh_ray_candidate_faces(
    origin_lo: np.ndarray,
    origin_hi: np.ndarray,
    direction_lo: np.ndarray,
    direction_hi: np.ndarray,
    tree: tuple[np.ndarray, ...],
    /,
) -> np.ndarray:
    """Traverse a host packed BVH for faces whose AABBs may meet the open ray."""
    node_min, node_max, left, right, leaf_id, leaf_items, item_min, item_max = tree
    if node_min.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)
    nodes = np.zeros((1,), dtype=np.int64)
    leaf_chunks: list[np.ndarray] = []
    while nodes.size:
        hit = _ray_hits_boxes(
            origin_lo,
            origin_hi,
            direction_lo,
            direction_hi,
            node_min[nodes],
            node_max[nodes],
        )
        active = nodes[hit]
        if not active.size:
            break
        is_leaf = leaf_id[active] >= 0
        if np.any(is_leaf):
            items = leaf_items[leaf_id[active[is_leaf]]].reshape(-1)
            valid_items = items[items >= 0]
            if valid_items.size:
                leaf_chunks.append(valid_items)
        internal = active[~is_leaf]
        if not internal.size:
            break
        nodes = np.concatenate((left[internal], right[internal]))
    if not leaf_chunks:
        return np.empty((0,), dtype=np.int64)
    candidates = np.concatenate(leaf_chunks)
    item_hit = _ray_hits_boxes(
        origin_lo,
        origin_hi,
        direction_lo,
        direction_hi,
        item_min[candidates],
        item_max[candidates],
    )
    return candidates[item_hit]


def _perm3(first: np.ndarray, second: np.ndarray, third: np.ndarray, /) -> np.ndarray:
    return (
        first[:, 0] * (second[:, 1] * third[:, 2] + second[:, 2] * third[:, 1])
        + first[:, 1] * (second[:, 2] * third[:, 0] + second[:, 0] * third[:, 2])
        + first[:, 2] * (second[:, 0] * third[:, 1] + second[:, 1] * third[:, 0])
    )


def _det3_with_bound(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    ew: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized binary64 3x3 determinant and conservative total error bound."""
    det = (
        u[:, 0] * (v[:, 1] * w[:, 2] - v[:, 2] * w[:, 1])
        + u[:, 1] * (v[:, 2] * w[:, 0] - v[:, 0] * w[:, 2])
        + u[:, 2] * (v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0])
    )
    ua, va, wa = np.abs(u), np.abs(v), np.abs(w)
    u_hi = ua + eu
    v_hi = va + ev
    w_hi = wa + ew
    perm = _perm3(ua, va, wa)
    pert = _perm3(eu, v_hi, w_hi) + _perm3(u_hi, ev, w_hi) + _perm3(u_hi, v_hi, ew)
    underflow = (
        16.0
        * _FLOAT64_ETA
        * (np.sum(u_hi, axis=-1) + np.sum(v_hi, axis=-1) + np.sum(w_hi, axis=-1))
    )
    bound = 16.0 * _FLOAT64_EPS * perm + 2.0 * pert + underflow + 16.0 * _FLOAT64_TINY
    return det, bound


def _certified_signs(
    values: np.ndarray, bounds: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(values) & np.isfinite(bounds)
    return finite & (values > bounds), finite & (values < -bounds)


def _exact_face_ray_crossing(
    origin: RationalPoint3,
    direction: RationalPoint3,
    p0: RationalPoint3,
    p1: RationalPoint3,
    p2: RationalPoint3,
    /,
) -> int | None:
    """Exact crossing sign (+1/-1/0) of one triangle, or ``None`` on degeneracy."""
    q0 = rational_sub(p0, origin)
    q1 = rational_sub(p1, origin)
    q2 = rational_sub(p2, origin)
    normal = rational_cross(rational_sub(p1, p0), rational_sub(p2, p0))
    denom = rational_dot(direction, normal)
    numer = rational_dot(q0, normal)
    if denom == 0:
        return None if numer == 0 else 0
    if denom > 0:
        if numer <= 0:
            return 0
        w0 = rational_dot(direction, rational_cross(q1, q2))
        if w0 < 0:
            return 0
        w1 = rational_dot(direction, rational_cross(q2, q0))
        if w1 < 0:
            return 0
        w2 = denom - w0 - w1
        if w2 < 0:
            return 0
        return None if (w0 == 0 or w1 == 0 or w2 == 0) else 1
    if numer >= 0:
        return 0
    w0 = rational_dot(direction, rational_cross(q1, q2))
    if w0 > 0:
        return 0
    w1 = rational_dot(direction, rational_cross(q2, q0))
    if w1 > 0:
        return 0
    w2 = denom - w0 - w1
    if w2 > 0:
        return 0
    return None if (w0 == 0 or w1 == 0 or w2 == 0) else -1


def _ray_windings(
    origin: RationalPoint3,
    direction: RationalPoint3,
    origin_float: np.ndarray,
    origin_err: np.ndarray,
    direction_float: np.ndarray,
    direction_err: np.ndarray,
    face_index: int,
    candidates: np.ndarray,
    points: np.ndarray,
    exact_points: dict[int, RationalPoint3],
    faces: np.ndarray,
    labels: np.ndarray,
    region_count: int,
    /,
) -> list[int] | None:
    """Float-filtered exact signed region-cycle crossings along ``origin + t * direction``.

    Uses vectorized binary64 Plucker determinants with conservative error bounds
    and falls back to exact ``Fraction`` arithmetic only on ambiguous candidates.
    Returns ``None`` if the ray touches any triangle edge, vertex, or coplanar
    plane so the caller selects the next moment-curve direction.
    """
    windings = [0] * region_count
    others = candidates[candidates != face_index]
    if not others.size:
        return windings
    tri = points[faces[others]]
    p0, p1, p2 = tri[:, 0], tri[:, 1], tri[:, 2]
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        q0 = p0 - origin_float
        q1 = p1 - origin_float
        q2 = p2 - origin_float
        eq0 = 2.0 * _FLOAT64_EPS * np.abs(q0) + origin_err
        eq1 = 2.0 * _FLOAT64_EPS * np.abs(q1) + origin_err
        eq2 = 2.0 * _FLOAT64_EPS * np.abs(q2) + origin_err
        e01 = p1 - p0
        e02 = p2 - p0
        ee01 = 2.0 * _FLOAT64_EPS * np.abs(e01)
        ee02 = 2.0 * _FLOAT64_EPS * np.abs(e02)
        d_vec = np.broadcast_to(direction_float, p0.shape)
        ed_vec = np.broadcast_to(direction_err, p0.shape)
        denom, b_denom = _det3_with_bound(d_vec, e01, e02, ed_vec, ee01, ee02)
        numer, b_numer = _det3_with_bound(q0, q1, q2, eq0, eq1, eq2)
        w0, b_w0 = _det3_with_bound(d_vec, q1, q2, ed_vec, eq1, eq2)
        w1, b_w1 = _det3_with_bound(d_vec, q2, q0, ed_vec, eq2, eq0)
        w2, b_w2 = _det3_with_bound(d_vec, q0, q1, ed_vec, eq0, eq1)
    d_pos, d_neg = _certified_signs(denom, b_denom)
    n_pos, n_neg = _certified_signs(numer, b_numer)
    w0_pos, w0_neg = _certified_signs(w0, b_w0)
    w1_pos, w1_neg = _certified_signs(w1, b_w1)
    w2_pos, w2_neg = _certified_signs(w2, b_w2)
    miss = (d_pos & (n_neg | w0_neg | w1_neg | w2_neg)) | (
        d_neg & (n_pos | w0_pos | w1_pos | w2_pos)
    )
    hit_pos = d_pos & n_pos & w0_pos & w1_pos & w2_pos
    hit_neg = d_neg & n_neg & w0_neg & w1_neg & w2_neg
    ambiguous = ~(miss | hit_pos | hit_neg)
    for other in others[ambiguous].tolist():
        i0, i1, i2 = int(faces[other, 0]), int(faces[other, 1]), int(faces[other, 2])
        crossing = _exact_face_ray_crossing(
            origin,
            direction,
            _exact_vertex(points, exact_points, i0),
            _exact_vertex(points, exact_points, i1),
            _exact_vertex(points, exact_points, i2),
        )
        if crossing is None:
            return None
        if crossing != 0:
            windings[int(labels[other, 0])] += crossing
            windings[int(labels[other, 1])] -= crossing
    for other in others[hit_pos].tolist():
        windings[int(labels[other, 0])] += 1
        windings[int(labels[other, 1])] -= 1
    for other in others[hit_neg].tolist():
        windings[int(labels[other, 0])] -= 1
        windings[int(labels[other, 1])] += 1
    return windings


def _shell_nesting_consistent(
    topology: MultiRegionSurfaceTopology,
    points: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    component: np.ndarray,
    bvh: PackedBVH | None = None,
    /,
) -> bool:
    """Verify every face-side component's region label against exact 3D nesting.

    For a closed, non-degenerate, non-self-intersecting multiregion complex,
    each finite region bounds a closed oriented 2-cycle whose exact winding
    number is constant on every chamber of ``R^3 \\ M``. On the chamber facing
    a component labeled ``r``, the winding number must be 1 for ``r`` (when
    ``r`` is finite) and 0 for every other finite region.
    """
    finite_mask = np.asarray(
        topology.region_finite[: topology.region_count], dtype=np.bool_
    )
    finite_indices = np.flatnonzero(finite_mask).tolist()
    if not finite_indices:
        return True
    native_nesting = multiregion_shell_nesting(
        points, faces, labels, finite_mask, component, topology.edge_count
    )
    if native_nesting is not None:
        return native_nesting
    if bvh is None:
        if faces.shape[0] == 0:
            return True
        triangles = points[faces]
        bvh = prepare_bvh(
            np.min(triangles, axis=1), np.max(triangles, axis=1), dtype=np.float64
        )
    tree = host_tree_arrays(bvh)
    exact_points: dict[int, RationalPoint3] = {}
    component_count = int(np.max(component)) + 1
    first_side = np.full((component_count,), -1, dtype=np.int64)
    for side_index, comp_id in enumerate(component.tolist()):
        if first_side[comp_id] < 0:
            first_side[comp_id] = side_index
    max_directions = 2 * (topology.edge_count + topology.face_count) + 16
    for comp_id in range(component_count):
        side_index = int(first_side[comp_id])
        if side_index < 0:
            continue
        face_index = side_index // 2
        side = side_index % 2
        owner = int(labels[face_index, side])
        i0, i1, i2 = (
            int(faces[face_index, 0]),
            int(faces[face_index, 1]),
            int(faces[face_index, 2]),
        )
        a = _exact_vertex(points, exact_points, i0)
        b = _exact_vertex(points, exact_points, i1)
        c = _exact_vertex(points, exact_points, i2)
        origin: RationalPoint3 = (
            (a[0] + b[0] + c[0]) / 3,
            (a[1] + b[1] + c[1]) / 3,
            (a[2] + b[2] + c[2]) / 3,
        )
        origin_float, origin_lo, origin_hi, origin_err = _rational_point_bounds(origin)
        face_normal = rational_cross(rational_sub(b, a), rational_sub(c, a))
        side_normal: RationalPoint3 = (
            (-face_normal[0], -face_normal[1], -face_normal[2])
            if side == 0
            else face_normal
        )
        resolved = False
        for step in range(max_directions):
            if step == 0:
                raw: RationalPoint3 = (Fraction(1), Fraction(0), Fraction(0))
            elif step == 1:
                raw = (Fraction(0), Fraction(1), Fraction(0))
            elif step == 2:
                raw = (Fraction(0), Fraction(0), Fraction(1))
            else:
                k = step - 2
                raw = (Fraction(1), Fraction(k), Fraction(k * k))
            alignment = rational_dot(raw, side_normal)
            if alignment == 0:
                continue
            direction: RationalPoint3 = (
                (-raw[0], -raw[1], -raw[2]) if alignment < 0 else raw
            )
            direction_float, direction_lo, direction_hi, direction_err = (
                _rational_point_bounds(direction)
            )
            candidates = _bvh_ray_candidate_faces(
                origin_lo, origin_hi, direction_lo, direction_hi, tree
            )
            windings = _ray_windings(
                origin,
                direction,
                origin_float,
                origin_err,
                direction_float,
                direction_err,
                face_index,
                candidates,
                points,
                exact_points,
                faces,
                labels,
                topology.region_count,
            )
            if windings is None:
                continue
            for region_index in finite_indices:
                expected = 1 if region_index == owner else 0
                if windings[region_index] != expected:
                    return False
            resolved = True
            break
        if not resolved:
            return False
    return True


def _connectivity(
    topology: MultiRegionSurfaceTopology,
    points: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    wedges: _Wedges,
    profile: str,
    /,
) -> _Connectivity:
    stars = _vertex_stars(
        faces,
        labels,
        np.asarray(topology.edge_faces[: topology.edge_count], dtype=np.int64),
        np.asarray(topology.edges[: topology.edge_count], dtype=np.int64),
        wedges.border,
        topology.vertex_count,
        topology.region_count,
    )
    counts, component = _region_components(labels, wedges.links, topology.region_count)
    volumes, owner = _component_volumes(points, faces, labels, component)
    pieces = np.bincount(owner[volumes > 0.0], minlength=topology.region_count)
    finite = np.asarray(topology.region_finite[: topology.region_count])
    match profile:
        case "general" | "manifold_two_region":
            required = False
        case "dry_foam":
            required = True
        case _:
            raise ValueError(f"Unknown validation profile {profile!r}.")
    return _Connectivity(
        singular_vertices=int(np.count_nonzero(stars.singular)),
        incomplete_vertices=int(np.count_nonzero(stars.incomplete)),
        completeness_required=required,
        disconnected_finite_regions=int(np.count_nonzero(finite & (pieces > 1))),
        component_counts=tuple(int(value) for value in counts),
        face_side_components=component,
    )


def _connectivity_status(connectivity: _Connectivity, /) -> MultiRegionSurfaceStatus:
    if connectivity.singular_vertices:
        return MultiRegionSurfaceStatus.SINGULAR_VERTEX
    if connectivity.completeness_required and connectivity.incomplete_vertices:
        return MultiRegionSurfaceStatus.REGION_GRAPH_INCOMPLETE
    if connectivity.disconnected_finite_regions:
        return MultiRegionSurfaceStatus.DISCONNECTED_FINITE_REGION
    return MultiRegionSurfaceStatus.ACCEPTED


def _status(
    finite: bool,
    combinatorial: _Combinatorial,
    wedges: _Wedges,
    valence: _Valence,
    connectivity: _Connectivity,
    degenerate: int,
    positive: bool,
    intersections: _Intersections,
    uncertain: int,
    /,
) -> MultiRegionSurfaceStatus:
    if not finite:
        return MultiRegionSurfaceStatus.NONFINITE_GEOMETRY
    if not (combinatorial.consistent and wedges.consistent):
        return MultiRegionSurfaceStatus.LABEL_ORIENTATION_INCONSISTENT
    if not combinatorial.watertight:
        return MultiRegionSurfaceStatus.REGION_NOT_WATERTIGHT
    if not valence.supported:
        return MultiRegionSurfaceStatus.NONPHYSICAL_VALENCE
    connected = _connectivity_status(connectivity)
    if connected is not MultiRegionSurfaceStatus.ACCEPTED:
        return connected
    if degenerate:
        return MultiRegionSurfaceStatus.DEGENERATE_FACE
    if not positive:
        return MultiRegionSurfaceStatus.NONPOSITIVE_VOLUME
    if intersections.intersecting:
        return MultiRegionSurfaceStatus.SELF_INTERSECTION
    if uncertain:
        return MultiRegionSurfaceStatus.UNCERTAIN_PREDICATE
    return MultiRegionSurfaceStatus.ACCEPTED


def _geometry_id(topology: MultiRegionSurfaceTopology, points: np.ndarray, /) -> str:
    """Canonical identity of one topology epoch at the given active positions."""
    return canonical_fingerprint(
        {
            "kind": "multiregion-surface-geometry",
            "topology": topology.topology_id,
            "positions": array_tree_fingerprint(points),
        }
    )


def validate_multiregion_surface(
    topology: MultiRegionSurfaceTopology,
    state: MultiRegionSurfaceState,
    /,
    *,
    policy: MultiRegionSurfaceValidationPolicy | None = None,
) -> MultiRegionSurfaceEvidence:
    """Exact host validation of one topology epoch and its current geometry.

    Never raises for a scientifically invalid surface: every failure is
    reported in the returned evidence ``status``. This is a host preparation
    boundary (it reads device arrays once) and is not traced.
    """
    if not isinstance(topology, MultiRegionSurfaceTopology):
        raise TypeError("topology must be a MultiRegionSurfaceTopology.")
    if not isinstance(state, MultiRegionSurfaceState):
        raise TypeError("state must be a MultiRegionSurfaceState.")
    policy_ = MultiRegionSurfaceValidationPolicy() if policy is None else policy
    if not isinstance(policy_, MultiRegionSurfaceValidationPolicy):
        raise TypeError("policy must be a MultiRegionSurfaceValidationPolicy.")
    state.require_topology(topology)
    mode = resolve_host_predicate_mode(PredicateMode.EXACT)
    points = np.asarray(state.positions[: topology.vertex_count], dtype=np.float64)
    faces = topology.host_faces()
    labels = topology.host_face_labels()
    face_edges = np.asarray(topology.face_edges[: topology.face_count], dtype=np.int64)
    face_edge_signs = np.asarray(
        topology.face_edge_signs[: topology.face_count], dtype=np.int64
    )
    finite_regions = np.asarray(topology.region_finite[: topology.region_count])
    finite_indices = topology.finite_region_indices
    combinatorial = _region_cycles(
        labels,
        face_edges,
        face_edge_signs,
        finite_regions,
        topology.edge_count,
        topology.region_count,
    )
    finite = bool(np.all(np.isfinite(points)))
    empty_border = np.zeros((topology.edge_count,), dtype=np.bool_)
    wedges = (
        _wedge_labels(topology, points, faces, labels, mode)
        if finite
        else _Wedges(
            False, topology.edge_count, empty_border, 0, np.zeros((0, 2), dtype=np.int64)
        )
    )
    valence = _valence_support(topology, faces, labels, wedges.border, policy_.profile)
    connectivity = _connectivity(topology, points, faces, labels, wedges, policy_.profile)
    if finite:
        degenerate, degenerate_certain = _degenerate_faces(points[faces], mode)
        volumes = _signed_volumes(
            points, faces, labels, finite_indices, topology.region_count
        )
    else:
        degenerate = np.zeros((topology.face_count,), dtype=np.bool_)
        degenerate_certain = np.ones((topology.face_count,), dtype=np.bool_)
        volumes = np.full((len(finite_indices),), np.nan)
    positive = bool(np.all(volumes > 0.0))
    face_bvh: PackedBVH | None = None
    if finite and policy_.check_self_intersection:
        intersections, face_bvh = _self_intersections(points, faces, ~degenerate)
    else:
        intersections = _Intersections(False, 0, 0, 0)
    uncertain = (
        wedges.uncertain
        + int(np.count_nonzero(~degenerate_certain))
        + intersections.uncertain
    )
    status = _status(
        finite,
        combinatorial,
        wedges,
        valence,
        connectivity,
        int(np.count_nonzero(degenerate)),
        positive,
        intersections,
        uncertain,
    )
    nesting_consistent = True
    if status is MultiRegionSurfaceStatus.ACCEPTED:
        nesting_consistent = _shell_nesting_consistent(
            topology,
            points,
            faces,
            labels,
            connectivity.face_side_components,
            face_bvh,
        )
        if not nesting_consistent:
            status = MultiRegionSurfaceStatus.LABEL_ORIENTATION_INCONSISTENT
    geometry_id = _geometry_id(topology, points)
    euler = _euler_characteristics(faces, labels, face_edges, finite_indices)
    return MultiRegionSurfaceEvidence(
        status=status,
        accepted=status is MultiRegionSurfaceStatus.ACCEPTED,
        profile=policy_.profile,
        label_orientation_consistent=(
            combinatorial.consistent and wedges.consistent and nesting_consistent
        ),
        inconsistent_edge_count=max(
            combinatorial.inconsistent_edges, wedges.inconsistent_edges
        ),
        finite_regions_watertight=combinatorial.watertight,
        open_finite_edge_count=combinatorial.open_edges,
        border_edge_count=int(np.count_nonzero(wedges.border)),
        valence_supported=valence.supported,
        maximum_edge_valence=valence.maximum_edge,
        maximum_vertex_regions=valence.maximum_vertex_regions,
        nonphysical_edge_count=valence.nonphysical_edges,
        nonphysical_vertex_count=valence.nonphysical_vertices,
        degenerate_face_count=int(np.count_nonzero(degenerate)),
        finite=finite,
        finite_region_ids=topology.finite_region_ids,
        signed_volumes=tuple(float(value) for value in volumes),
        positive_volumes=positive,
        region_euler_characteristics=euler,
        region_component_counts=connectivity.component_counts,
        singular_vertex_count=connectivity.singular_vertices,
        incomplete_region_graph_vertex_count=connectivity.incomplete_vertices,
        self_intersection_checked=intersections.checked,
        intersecting_pair_count=intersections.intersecting,
        uncertain_pair_count=uncertain,
        candidate_pair_count=intersections.candidates,
        predicate_mode=mode.value,
        capacity=topology.plan.capacity_evidence(topology.counts),
        topology_id=topology.topology_id,
        lineage_id=topology.lineage_id,
        geometry_id=geometry_id,
        evidence_id=canonical_fingerprint(
            {
                "kind": "multiregion-surface-evidence",
                "geometry": geometry_id,
                "policy": policy_.policy_id,
                "status": status.name,
            }
        ),
    )


__all__ = ["validate_multiregion_surface"]
