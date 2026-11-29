#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact-predicate Delaunay, constrained Delaunay, Voronoi, and power diagrams.

All constructions are host-only immutable preparation executed by the native
meshcore library (adaptive expansion arithmetic with index-ordered symbolic
perturbation).  Every combinatorial decision is exact for inputs inside the
meshcore exact domain, results are canonically ordered and deterministic, and
the native status plus library identity is retained as
:class:`TriangulationEvidence`.

Voronoi and power cells are the generator's (weighted) bisector halfspaces
towards its Delaunay/regular-triangulation neighbors, intersected with an
axis-aligned box and optional convex-domain halfspaces ``{x : n . x <= h}``.
The two cells sharing a bisector use exactly opposite plane coefficients, and
every vertex classification in the clipper is exact, so cells cover the domain
without overlap up to the rounding of constructed vertex coordinates.  Cells are
stored as polygon/polyhedron CSR (:class:`DiagramCells`) with measures and
centroids.
"""

from __future__ import annotations

import math
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError

from .._exact_kernels import exact_kernel_parallelism
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._geometry_predicates import orient2d, orient3d, PredicateMode
from .._meshcore import (
    clip_box_halfplanes,
    clip_box_halfspaces,
    constrained_delaunay_2d,
    delaunay_2d,
    delaunay_3d,
    meshcore_identity,
    MeshcoreError,
    MeshcoreStatus,
    regular_2d,
    regular_3d,
)
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import parse


TriangulationProvider: TypeAlias = Literal["meshcore", "qhull"]

# Qhull's documented Delaunay defaults for two and three dimensions, passed
# explicitly so the construction is part of the recorded identity.
_QHULL_OPTIONS = "Qbb Qc Qz Q12"


@final
class TriangulationEvidence(StrictModule, NonTrainableState):
    """Route, provider status and identity, and counts of a triangulation.

    ``provider`` is ``"meshcore"`` (exact predicates, ``predicate_mode``
    ``EXACT``) or ``"qhull"`` (SciPy's floating-point Qhull with recorded
    options, ``predicate_mode`` ``FILTERED``: ties are resolved by Qhull, not
    certified). ``provider_identity`` names the library build or options.
    """

    route: str = eqx.field(static=True)
    status: str = eqx.field(static=True)
    provider: TriangulationProvider = eqx.field(static=True)
    predicate_mode: PredicateMode = eqx.field(static=True)
    provider_identity: str = eqx.field(static=True)
    input_point_count: int = eqx.field(static=True)
    vertex_count: int = eqx.field(static=True)
    duplicate_count: int = eqx.field(static=True)
    redundant_count: int = eqx.field(static=True)
    steiner_count: int = eqx.field(static=True)
    simplex_count: int = eqx.field(static=True)
    minimum_angle_degrees: float = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        route: str,
        status: MeshcoreStatus,
        input_point_count: int,
        vertex_count: int,
        duplicate_count: int,
        redundant_count: int,
        steiner_count: int,
        simplex_count: int,
        minimum_angle_degrees: float,
        content: dict,
        provider: TriangulationProvider = "meshcore",
    ) -> None:
        if not isinstance(status, MeshcoreStatus):
            raise TypeError("status must be a MeshcoreStatus.")
        provider_ = parse(provider, TriangulationProvider, "provider")
        counts = (
            input_point_count,
            vertex_count,
            duplicate_count,
            redundant_count,
            steiner_count,
            simplex_count,
        )
        if any(count < 0 for count in counts):
            raise ValueError("Triangulation counts must be nonnegative.")
        match provider_:
            case "meshcore":
                identity = meshcore_identity()
                mode = PredicateMode.EXACT
            case "qhull":
                identity = f"scipy-qhull {scipy.__version__} {_QHULL_OPTIONS}"
                mode = PredicateMode.FILTERED
            case unreachable:
                assert_never(unreachable)
        self.route = route
        self.status = status.name.lower()
        self.provider = provider_
        self.predicate_mode = mode
        self.provider_identity = identity
        self.input_point_count = input_point_count
        self.vertex_count = vertex_count
        self.duplicate_count = duplicate_count
        self.redundant_count = redundant_count
        self.steiner_count = steiner_count
        self.simplex_count = simplex_count
        self.minimum_angle_degrees = float(minimum_angle_degrees)
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "triangulation-evidence",
                "route": route,
                "status": self.status,
                "provider": provider_,
                "identity": identity,
                "counts": list(counts),
                "content": content,
            }
        )


# ------------------------------------------------------------------ helpers


def _point_array(points: object, name: str, dimensions: tuple[int, ...], /) -> np.ndarray:
    array = np.asarray(points)
    if np.issubdtype(array.dtype, np.bool_) or not (
        np.issubdtype(array.dtype, np.floating) or np.issubdtype(array.dtype, np.integer)
    ):
        raise TypeError(f"{name} must be a real floating or integer array.")
    if array.ndim != 2 or array.shape[1] not in dimensions:
        shapes = " or ".join(f"(n, {dimension})" for dimension in dimensions)
        raise ValueError(f"{name} must have shape {shapes}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    converted = np.array(array, dtype=np.float64, copy=True)
    converted.setflags(write=False)
    return converted


def _frozen(array: np.ndarray, /) -> np.ndarray:
    result = np.ascontiguousarray(array)
    result.setflags(write=False)
    return result


def _minimum_angle_degrees(points: np.ndarray, triangles: np.ndarray, /) -> float:
    if triangles.shape[0] == 0:
        return math.nan
    corners = points[triangles]
    angles = []
    for vertex in range(3):
        first = corners[:, (vertex + 1) % 3] - corners[:, vertex]
        second = corners[:, (vertex + 2) % 3] - corners[:, vertex]
        cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        dot = np.sum(first * second, axis=1)
        angles.append(np.arctan2(np.abs(cross), dot))
    return float(np.degrees(np.min(np.stack(angles, axis=1))))


def _spans_space(points: np.ndarray, /) -> bool:
    """Exact test that the points affinely span their ambient space."""

    dimension = points.shape[1]
    if points.shape[0] <= dimension:
        return False
    origin = points[0]
    distinct = np.flatnonzero(np.any(points != origin, axis=1))
    if distinct.size == 0:
        return False
    second = points[distinct[0]]
    if dimension == 2:
        turns = orient2d(origin, second, points, mode=PredicateMode.EXACT)
        return bool(np.any(turns.signs != 0))
    collinear = np.ones(points.shape[0], dtype=np.bool_)
    for axes in ((1, 2), (2, 0), (0, 1)):
        turns = orient2d(
            origin[list(axes)],
            second[list(axes)],
            points[:, list(axes)],
            mode=PredicateMode.EXACT,
        )
        collinear &= turns.signs == 0
    off_line = np.flatnonzero(~collinear)
    if off_line.size == 0:
        return False
    third = points[off_line[0]]
    volumes = orient3d(origin, second, third, points, mode=PredicateMode.EXACT)
    return bool(np.any(volumes.signs != 0))


def _simplex_edges(simplices: np.ndarray, /) -> np.ndarray:
    width = simplices.shape[1]
    pairs = [
        simplices[:, [first, second]]
        for first in range(width)
        for second in range(first + 1, width)
    ]
    if not pairs or simplices.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int64)
    edges = np.sort(np.concatenate(pairs, axis=0).astype(np.int64), axis=1)
    return np.unique(edges, axis=0)


def _raise_for_items(status: np.ndarray, operation: str, /) -> None:
    failed = np.flatnonzero(status != MeshcoreStatus.OK)
    if failed.size == 0:
        return
    code = MeshcoreStatus(int(status[failed[0]]))
    match code:
        case (
            MeshcoreStatus.CAPACITY_EXCEEDED
            | MeshcoreStatus.ALLOCATION_FAILURE
            | MeshcoreStatus.INTERNAL_ERROR
        ):
            raise MeshcoreError(code, f"{operation}: cell {int(failed[0])} failed")
        case MeshcoreStatus.UNRESOLVED:
            raise MeshcoreError(code, f"{operation}: cell {int(failed[0])} is unresolved")
        case MeshcoreStatus.INDEX_RANGE_ERROR:
            raise OverflowError(f"{operation}: native index range exceeded")
        case _:
            raise ValueError(
                f"{operation}: cell {int(failed[0])} has invalid input ({code.name})."
            )


def _qhull_delaunay(points: np.ndarray, /) -> tuple[np.ndarray, np.ndarray, int, int]:
    """SciPy Qhull Delaunay in the canonical simplex convention."""
    count, dimension = points.shape
    if count <= dimension:
        raise ValueError("Delaunay triangulation needs more points than dimensions.")
    try:
        triangulation = Delaunay(points, qhull_options=_QHULL_OPTIONS)
    except QhullError as error:
        raise ValueError(f"Qhull Delaunay triangulation failed: {error}") from error
    simplices = np.sort(np.asarray(triangulation.simplices, dtype=np.int32), axis=1)
    vertices = points[simplices]
    volumes = np.linalg.det(np.swapaxes(vertices[:, 1:] - vertices[:, :1], 1, 2))
    simplices[volumes < 0] = simplices[volumes < 0][
        :, [*range(dimension - 1), dimension, dimension - 1]
    ]
    simplices = simplices[np.lexsort(simplices.T[::-1])]
    vertex_map = np.arange(count, dtype=np.int32)
    duplicates = redundant = 0
    for point, _, nearest in np.asarray(triangulation.coplanar, dtype=np.int64):
        vertex_map[point] = nearest
        if np.array_equal(points[point], points[nearest]):
            duplicates += 1
        else:
            redundant += 1
    return simplices, vertex_map, duplicates, redundant


# ------------------------------------------------------------------ triangulations


@final
class DelaunayTriangulation(StrictModule, NonTrainableState):
    """Delaunay triangulation (2D) or tetrahedralization (3D).

    ``simplices`` are positively oriented and canonically ordered. The
    ``"meshcore"`` provider (default) is exact: cocircular and cospherical ties
    are resolved by index-ordered symbolic perturbation. The ``"qhull"``
    provider uses SciPy's Qhull (a core dependency) with the recorded options;
    its floating-point ties are deterministic but not certified, so it suits
    auxiliary constructions that need no exact predicates. ``vertex_map``
    sends each input point to its triangulation vertex (the smallest index of
    identical points; Qhull's nearest vertex for any other point it leaves out,
    counted as ``redundant_count``).
    """

    points: np.ndarray
    simplices: np.ndarray
    vertex_map: np.ndarray
    evidence: TriangulationEvidence

    def __init__(
        self,
        points: object,
        /,
        *,
        provider: TriangulationProvider = "meshcore",
    ) -> None:
        point_array = _point_array(points, "points", (2, 3))
        provider_ = parse(provider, TriangulationProvider, "provider")
        dimension = point_array.shape[1]
        count = point_array.shape[0]
        match provider_:
            case "meshcore":
                if dimension == 2:
                    simplices, vertex_map = delaunay_2d(point_array)
                else:
                    simplices, vertex_map = delaunay_3d(
                        point_array, parallelism=exact_kernel_parallelism()
                    )
                duplicates = int(np.count_nonzero(vertex_map != np.arange(count)))
                redundant = 0
            case "qhull":
                simplices, vertex_map, duplicates, redundant = _qhull_delaunay(
                    point_array
                )
            case unreachable:
                assert_never(unreachable)
        self.points = point_array
        self.simplices = _frozen(simplices)
        self.vertex_map = _frozen(vertex_map)
        self.evidence = TriangulationEvidence(
            route=f"delaunay_{dimension}d",
            status=MeshcoreStatus.OK,
            input_point_count=count,
            vertex_count=count - duplicates - redundant,
            duplicate_count=duplicates,
            redundant_count=redundant,
            steiner_count=0,
            simplex_count=simplices.shape[0],
            minimum_angle_degrees=(
                _minimum_angle_degrees(point_array, simplices)
                if dimension == 2
                else math.nan
            ),
            content={
                "points": array_tree_fingerprint(point_array),
                "simplices": array_tree_fingerprint(simplices),
            },
            provider=provider_,
        )

    @property
    def dimension(self) -> int:
        return self.points.shape[1]


@final
class ConstrainedDelaunayTriangulation(StrictModule, NonTrainableState):
    """Constrained Delaunay mesh and per-vertex source-edge ancestry."""

    points: np.ndarray
    triangles: np.ndarray
    segment_ids: np.ndarray
    constraint_sources: np.ndarray
    constraint_parents: np.ndarray
    constraint_ratios: np.ndarray
    input_point_count: int = eqx.field(static=True)
    evidence: TriangulationEvidence

    def __init__(
        self,
        points: object,
        segments: object,
        /,
        *,
        holes: object | None = None,
        keep_convex_hull: bool = False,
        min_angle: float = 0.0,
        max_area: float = math.inf,
    ) -> None:
        point_array = _point_array(points, "points", (2,))
        native = constrained_delaunay_2d(
            point_array,
            segments,
            holes=holes,
            keep_convex_hull=keep_convex_hull,
            min_angle=min_angle,
            max_area=max_area,
        )
        mesh_points = native.points
        triangles = native.triangles
        segment_ids = native.cell_segments
        sources = native.constraint_sources
        parents = native.constraint_parents
        ratios = native.constraint_ratios
        count = point_array.shape[0]
        used = np.unique(triangles)
        self.points = _frozen(mesh_points)
        self.triangles = _frozen(triangles)
        self.segment_ids = _frozen(segment_ids)
        self.constraint_sources = _frozen(sources)
        self.constraint_parents = _frozen(parents)
        self.constraint_ratios = _frozen(ratios)
        self.input_point_count = count
        self.evidence = TriangulationEvidence(
            route="constrained_delaunay_2d",
            status=native.status,
            input_point_count=count,
            vertex_count=used.size,
            duplicate_count=count - np.unique(point_array, axis=0).shape[0],
            redundant_count=0,
            steiner_count=mesh_points.shape[0] - count,
            simplex_count=triangles.shape[0],
            minimum_angle_degrees=_minimum_angle_degrees(mesh_points, triangles),
            content={
                "points": array_tree_fingerprint(mesh_points),
                "triangles": array_tree_fingerprint(triangles),
                "segment_ids": array_tree_fingerprint(segment_ids),
                "constraint_sources": array_tree_fingerprint(sources),
                "constraint_parents": array_tree_fingerprint(parents),
                "constraint_ratios": array_tree_fingerprint(ratios),
            },
        )


# ------------------------------------------------------------------ quality


# Normalized volume-length ratio at or below which a simplex has no usable
# measure (floating-point flat simplices of cocircular/cospherical ties).
_DEGENERATE_QUALITY = 1e-12


def _simplex_quality(
    points: np.ndarray, simplices: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Measures and normalized volume-length ratios ``|T| / v_d(l_rms)``."""
    dimension = points.shape[1]
    corners = points[simplices]
    measures = np.abs(
        np.linalg.det(np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2))
    ) / math.factorial(dimension)
    first, second = np.triu_indices(dimension + 1, k=1)
    squared = np.sum((corners[:, first] - corners[:, second]) ** 2, axis=-1)
    # Measure of the regular d-simplex whose edge is the RMS edge length.
    regular = (
        np.mean(squared, axis=1) ** (dimension / 2)
        / math.factorial(dimension)
        * math.sqrt((dimension + 1) / 2**dimension)
    )
    quality = np.divide(
        measures, regular, out=np.zeros_like(measures), where=regular > 0.0
    )
    return measures, quality


def _facet_neighbors(simplices: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of simplices that share a facet."""
    count, width = simplices.shape
    facets = np.sort(
        np.concatenate([np.delete(simplices, k, axis=1) for k in range(width)]), axis=1
    )
    owners = np.tile(np.arange(count), width)
    order = np.lexsort(facets.T[::-1])
    ordered = facets[order]
    shared = np.flatnonzero(np.all(ordered[1:] == ordered[:-1], axis=1))
    return owners[order][shared], owners[order][shared + 1]


def _facet_components(
    count: int, first: np.ndarray, second: np.ndarray, members: np.ndarray, /
) -> tuple[np.ndarray, int]:
    """Facet-connected component labels and the component count of ``members``."""
    inside = members[first] & members[second]
    graph = coo_matrix(
        (np.ones(np.count_nonzero(inside)), (first[inside], second[inside])),
        shape=(count, count),
    )
    _, labels = connected_components(graph, directed=False)
    return labels, np.unique(labels[members]).size


def _restorations(
    simplices: np.ndarray,
    quality: np.ndarray,
    retained: np.ndarray,
    usable: np.ndarray,
    neighbors: tuple[np.ndarray, np.ndarray],
    components: int,
    /,
) -> np.ndarray:
    """Excluded usable simplices to restore in one round (empty when complete).

    Uncovered vertices first receive their best incident simplex; once every
    vertex is covered, every component but the largest grows by its
    facet-adjacent excluded simplices until the count matches the input.
    """
    covered = np.zeros(int(simplices.max()) + 1, dtype=np.bool_)
    covered[simplices[retained]] = True
    candidates = np.flatnonzero(usable & ~retained)
    vertices = simplices[candidates].reshape(-1)
    owners = np.repeat(candidates, simplices.shape[1])
    open_ = ~covered[vertices]
    restore = np.zeros(simplices.shape[0], dtype=np.bool_)
    if np.any(open_):
        vertices, owners = vertices[open_], owners[open_]
        order = np.lexsort((-quality[owners], vertices))
        first = np.unique(vertices[order], return_index=True)[1]
        restore[owners[order][first]] = True
        return restore
    first, second = neighbors
    labels, count = _facet_components(simplices.shape[0], first, second, retained)
    if count <= components:
        return restore
    values, sizes = np.unique(labels[retained], return_counts=True)
    largest = values[np.argmax(sizes)]
    for inner, outer in ((first, second), (second, first)):
        grow = (
            retained[inner]
            & (labels[inner] != largest)
            & usable[outer]
            & ~retained[outer]
        )
        restore[outer[grow]] = True
    return restore


@final
class SimplexQualityEvidence(StrictModule, NonTrainableState):
    """Threshold and counts of a quality-screened simplicial subcomplex."""

    minimum_quality: float = eqx.field(static=True)
    simplex_count: int = eqx.field(static=True)
    degenerate_count: int = eqx.field(static=True)
    excluded_count: int = eqx.field(static=True)
    restored_count: int = eqx.field(static=True)
    excluded_measure_fraction: float = eqx.field(static=True)
    minimum_retained_quality: float = eqx.field(static=True)


@final
class SimplexQualitySubcomplex(StrictModule, NonTrainableState):
    """Quality-screened subcomplex of a simplicial triangulation.

    The quality of a simplex is its normalized volume-length ratio
    ``|T| / v_d(l_rms)`` (1 for the regular simplex, 0 when flat), with
    ``l_rms`` the root-mean-square edge length and ``v_d(l)`` the measure of
    the regular d-simplex of edge ``l``. Simplices of quality at most 1e-12
    carry no usable measure and are never retained (``degenerate_count``).
    Simplices below ``minimum_quality`` (3-D slivers, caps and needles) are
    excluded, except that excluded usable simplices are restored, best first,
    while a vertex of a usable simplex would be left uncovered or the retained
    simplices would split into more facet-connected components than the
    usable ones form. The result therefore covers every such vertex and is
    facet-connected exactly when the usable input is. ``retained`` marks the
    retained input rows (``simplices`` lists them in input order); the
    evidence's ``excluded_measure_fraction`` is the share of the usable
    measure carried by the excluded simplices.
    """

    simplices: np.ndarray
    quality: np.ndarray
    retained: np.ndarray
    evidence: SimplexQualityEvidence

    def __init__(
        self, points: object, simplices: object, /, *, minimum_quality: float
    ) -> None:
        point_array = _point_array(points, "points", (2, 3))
        dimension = point_array.shape[1]
        simplex_array = np.asarray(simplices)
        if not np.issubdtype(simplex_array.dtype, np.integer):
            raise TypeError("simplices must be an integer array.")
        if (
            simplex_array.ndim != 2
            or simplex_array.shape[1] != dimension + 1
            or simplex_array.shape[0] == 0
        ):
            raise ValueError("simplices must have shape (n, dimension + 1) with n >= 1.")
        if np.any(simplex_array < 0) or np.any(simplex_array >= point_array.shape[0]):
            raise ValueError("simplices must index the points.")
        threshold = float(minimum_quality)
        if not math.isfinite(threshold) or not 0.0 <= threshold < 1.0:
            raise ValueError("minimum_quality must lie in [0, 1).")
        simplex_array = simplex_array.astype(np.int64)
        measures, quality = _simplex_quality(point_array, simplex_array)
        usable = quality > _DEGENERATE_QUALITY
        if not np.any(usable):
            raise ValueError("No simplex carries a usable measure.")
        retained = usable & (quality >= threshold)
        neighbors = _facet_neighbors(simplex_array)
        _, components = _facet_components(simplex_array.shape[0], *neighbors, usable)
        excluded = np.count_nonzero(usable & ~retained)
        # Each round restores at least one simplex or ends the loop.
        while np.any(
            restore := _restorations(
                simplex_array, quality, retained, usable, neighbors, components
            )
        ):
            retained = retained | restore
        dropped = usable & ~retained
        self.simplices = _frozen(simplex_array[retained].astype(np.int32))
        self.quality = _frozen(quality)
        self.retained = _frozen(retained)
        self.evidence = SimplexQualityEvidence(
            minimum_quality=threshold,
            simplex_count=simplex_array.shape[0],
            # NumPy count scalars are converted once into static metadata.
            degenerate_count=int(np.count_nonzero(~usable)),
            excluded_count=int(np.count_nonzero(dropped)),
            restored_count=int(excluded - np.count_nonzero(dropped)),
            excluded_measure_fraction=float(
                np.sum(measures[dropped]) / np.sum(measures[usable])
            ),
            minimum_retained_quality=float(np.min(quality[retained])),
        )


# ------------------------------------------------------------------ diagrams


@final
class DiagramCells(StrictModule, NonTrainableState):
    """Convex cells as polygon/polyhedron CSR with measures and centroids.

    Cell ``i`` owns vertex rows ``cell_vertex_offsets[i]:cell_vertex_offsets[i+1]``
    and faces ``cell_face_offsets[i]:cell_face_offsets[i+1]``.  Face ``f`` lists
    global vertex rows ``face_vertices[face_vertex_offsets[f]:face_vertex_offsets
    [f+1]]`` counterclockwise seen from outside (2D faces are the directed cell
    edges).  ``face_labels`` hold the neighboring generator index (>= 0) or
    ``-(1 + boundary)`` with boundary ``2 axis + side`` for box sides and
    ``2 dimension + k`` for convex-domain halfspace ``k``.  Empty cells have no
    vertices, zero measure, and NaN centroids.
    """

    vertices: np.ndarray
    cell_vertex_offsets: np.ndarray
    cell_face_offsets: np.ndarray
    face_vertex_offsets: np.ndarray
    face_vertices: np.ndarray
    face_labels: np.ndarray
    measures: np.ndarray
    centroids: np.ndarray

    def __init__(
        self,
        vertices: np.ndarray,
        cell_vertex_offsets: np.ndarray,
        cell_face_offsets: np.ndarray,
        face_vertex_offsets: np.ndarray,
        face_vertices: np.ndarray,
        face_labels: np.ndarray,
        measures: np.ndarray,
        centroids: np.ndarray,
    ) -> None:
        cell_count = measures.shape[0]
        if cell_vertex_offsets.shape != (cell_count + 1,) or cell_face_offsets.shape != (
            cell_count + 1,
        ):
            raise ValueError("Cell offsets must have shape (cells + 1,).")
        if face_vertex_offsets.shape != (face_labels.shape[0] + 1,):
            raise ValueError("Face offsets must have shape (faces + 1,).")
        if centroids.shape != (cell_count, vertices.shape[1]):
            raise ValueError("Centroids must have shape (cells, dimension).")
        self.vertices = _frozen(vertices)
        self.cell_vertex_offsets = _frozen(cell_vertex_offsets)
        self.cell_face_offsets = _frozen(cell_face_offsets)
        self.face_vertex_offsets = _frozen(face_vertex_offsets)
        self.face_vertices = _frozen(face_vertices)
        self.face_labels = _frozen(face_labels)
        self.measures = _frozen(measures)
        self.centroids = _frozen(centroids)

    @property
    def cell_count(self) -> int:
        return self.measures.shape[0]


def _ragged_order(counts: np.ndarray, order: np.ndarray, /) -> np.ndarray:
    """Flat indices that reorder ragged segments of ``counts`` into ``order``."""

    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    selected = counts[order]
    total = int(np.sum(selected))
    within = np.arange(total, dtype=np.int64) - np.repeat(
        np.concatenate(([0], np.cumsum(selected)[:-1])).astype(np.int64), selected
    )
    return np.repeat(starts[order], selected) + within


def _offsets(counts: np.ndarray, /) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(counts))).astype(np.int64)


class _Planes:
    """Halfspace CSR per cell with global face labels."""

    __slots__ = ("labels", "normals", "offsets", "values")

    def __init__(
        self,
        offsets: np.ndarray,
        normals: np.ndarray,
        values: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        self.offsets = offsets
        self.normals = normals
        self.values = values
        self.labels = labels


def _cell_planes(
    points: np.ndarray,
    weights: np.ndarray | None,
    neighbors: np.ndarray,
    domain_normals: np.ndarray,
    domain_offsets: np.ndarray,
    active: np.ndarray,
    /,
) -> _Planes:
    """Bisector halfspaces towards neighbors plus the domain halfspaces.

    The (power) bisector of ``i`` towards ``j`` is ``(p_j - p_i) . x <=
    (p_j - p_i) . (p_i + p_j) / 2 - (w_j - w_i) / 2``; the reverse direction
    evaluates to the exact negation, so neighboring cells share one plane.
    """

    count, dimension = points.shape
    directed = np.concatenate((neighbors, neighbors[:, ::-1]), axis=0)
    order = np.lexsort((directed[:, 1], directed[:, 0]))
    directed = directed[order]
    owner = directed[:, 0]
    other = directed[:, 1]
    normal = points[other] - points[owner]
    midpoint = 0.5 * (points[owner] + points[other])
    value = np.sum(normal * midpoint, axis=1)
    if weights is not None:
        value = value - 0.5 * (weights[other] - weights[owner])
    neighbor_counts = np.bincount(owner, minlength=count).astype(np.int64)
    domain_count = domain_normals.shape[0]
    counts = np.where(active, neighbor_counts + domain_count, 0)
    offsets = _offsets(counts)
    total = int(offsets[-1])
    normals = np.zeros((total, dimension), dtype=np.float64)
    values = np.zeros((total,), dtype=np.float64)
    labels = np.zeros((total,), dtype=np.int32)
    keep = active[owner]
    neighbor_starts = _offsets(neighbor_counts)
    local = np.arange(owner.shape[0], dtype=np.int64) - neighbor_starts[owner]
    rows = offsets[owner[keep]] + local[keep]
    normals[rows] = normal[keep]
    values[rows] = value[keep]
    labels[rows] = other[keep].astype(np.int32)
    if domain_count:
        cells = np.flatnonzero(active)
        base = offsets[cells] + neighbor_counts[cells]
        rows = (base[:, None] + np.arange(domain_count)[None, :]).reshape((-1,))
        normals[rows] = np.tile(domain_normals, (cells.size, 1))
        values[rows] = np.tile(domain_offsets, cells.size)
        labels[rows] = np.tile(
            -(1 + 2 * dimension + np.arange(domain_count, dtype=np.int32)), cells.size
        )
    return _Planes(offsets, normals, values, labels)


def _clip_chunk(
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    planes: _Planes,
    cells: np.ndarray,
    /,
) -> tuple[np.ndarray, ...]:
    """Clip one chunk of cells; returns ragged per-cell vertices and faces."""

    dimension = box_lower.shape[0]
    counts = (planes.offsets[cells + 1] - planes.offsets[cells]).astype(np.int64)
    width = max(1, int(np.max(counts, initial=0)))
    total = int(np.sum(counts))
    row = np.repeat(np.arange(cells.size, dtype=np.int64), counts)
    column = np.arange(total, dtype=np.int64) - np.repeat(_offsets(counts)[:-1], counts)
    source = np.repeat(planes.offsets[cells], counts) + column
    normals = np.zeros((cells.size, width, dimension), dtype=np.float64)
    values = np.zeros((cells.size, width), dtype=np.float64)
    normals[row, column] = planes.normals[source]
    values[row, column] = planes.values[source]
    label_table = np.zeros((cells.size, width), dtype=np.int32)
    label_table[row, column] = planes.labels[source]
    if dimension == 2:
        vertices, edge_labels, vertex_counts, measure, moment, status = (
            clip_box_halfplanes(box_lower, box_upper, normals, values, counts)
        )
        _raise_for_items(status, "VoronoiDiagram")
        mask = np.arange(vertices.shape[1])[None, :] < vertex_counts[:, None]
        flat_vertices = vertices[mask]
        local = edge_labels[mask]
        cell_rows = np.repeat(np.arange(cells.size), vertex_counts)
        face_labels = np.where(
            local >= 0, label_table[cell_rows, np.maximum(local, 0)], local
        ).astype(np.int32)
        position = np.arange(flat_vertices.shape[0]) - np.repeat(
            _offsets(vertex_counts)[:-1], vertex_counts
        )
        following = np.where(
            position + 1 < np.repeat(vertex_counts, vertex_counts), position + 1, 0
        )
        face_local = np.stack((position, following), axis=1).reshape((-1,))
        face_sizes = np.full(flat_vertices.shape[0], 2, dtype=np.int64)
        face_counts = vertex_counts.astype(np.int64)
        return (
            vertex_counts.astype(np.int64),
            flat_vertices,
            face_counts,
            face_sizes,
            face_labels,
            face_local.astype(np.int64),
            measure,
            moment,
        )
    (
        vertices,
        vertex_counts,
        face_offsets,
        face_label_table,
        face_vertices,
        face_counts,
        measure,
        moment,
        status,
    ) = clip_box_halfspaces(box_lower, box_upper, normals, values, counts)
    _raise_for_items(status, "VoronoiDiagram")
    vertex_mask = np.arange(vertices.shape[1])[None, :] < vertex_counts[:, None]
    face_mask = np.arange(face_label_table.shape[1])[None, :] < face_counts[:, None]
    local = face_label_table[face_mask]
    cell_rows = np.repeat(np.arange(cells.size), face_counts)
    face_labels = np.where(
        local >= 0, label_table[cell_rows, np.maximum(local, 0)], local
    ).astype(np.int32)
    face_sizes = np.diff(face_offsets, axis=1)[face_mask].astype(np.int64)
    used = face_offsets[np.arange(cells.size), face_counts]
    incidence_mask = np.arange(face_vertices.shape[1])[None, :] < used[:, None]
    return (
        vertex_counts.astype(np.int64),
        vertices[vertex_mask],
        face_counts.astype(np.int64),
        face_sizes,
        face_labels,
        face_vertices[incidence_mask].astype(np.int64),
        measure,
        moment,
    )


def _empty_diagram_part(
    inactive: np.ndarray, dimension: int, /
) -> tuple[np.ndarray, ...]:
    empty = np.zeros((inactive.size,), dtype=np.int64)
    return (
        empty,
        np.zeros((0, dimension), dtype=np.float64),
        empty.copy(),
        np.zeros((0,), dtype=np.int64),
        np.zeros((0,), dtype=np.int32),
        np.zeros((0,), dtype=np.int64),
        np.zeros((inactive.size,), dtype=np.float64),
        np.zeros((inactive.size, dimension), dtype=np.float64),
    )


def _assemble_diagram_cells(
    count: int,
    dimension: int,
    cell_batches: list[np.ndarray],
    parts: list[tuple[np.ndarray, ...]],
    /,
) -> DiagramCells:
    cell_ids = np.concatenate(cell_batches)
    order = np.argsort(cell_ids, kind="stable")
    vertex_counts = np.concatenate([part[0] for part in parts])
    vertices = np.concatenate([part[1] for part in parts]).reshape((-1, dimension))
    face_counts = np.concatenate([part[2] for part in parts])
    face_sizes = np.concatenate([part[3] for part in parts])
    face_labels = np.concatenate([part[4] for part in parts])
    face_local = np.concatenate([part[5] for part in parts])
    measures = np.concatenate([part[6] for part in parts])
    moments = np.concatenate([part[7] for part in parts]).reshape((-1, dimension))
    vertex_index = _ragged_order(vertex_counts, order)
    face_index = _ragged_order(face_counts, order)
    incidence_index = _ragged_order(face_sizes, face_index)
    vertex_counts_ordered = vertex_counts[order]
    face_counts_ordered = face_counts[order]
    cell_vertex_offsets = _offsets(vertex_counts_ordered)
    cell_face_offsets = _offsets(face_counts_ordered)
    ordered_face_sizes = face_sizes[face_index]
    face_cells = np.repeat(np.arange(count, dtype=np.int64), face_counts_ordered)
    incidence_cells = np.repeat(face_cells, ordered_face_sizes)
    face_vertices = cell_vertex_offsets[incidence_cells] + face_local[incidence_index]
    measures_ordered = measures[order]
    moments_ordered = moments[order]
    centroids = np.full((count, dimension), np.nan, dtype=np.float64)
    positive = measures_ordered > 0.0
    centroids[positive] = moments_ordered[positive] / measures_ordered[positive, None]
    return DiagramCells(
        vertices[vertex_index],
        cell_vertex_offsets,
        cell_face_offsets,
        _offsets(ordered_face_sizes),
        face_vertices.astype(np.int64),
        face_labels[face_index],
        measures_ordered,
        centroids,
    )


def _diagram_cells(
    box_lower: np.ndarray, box_upper: np.ndarray, planes: _Planes, active: np.ndarray, /
) -> DiagramCells:
    count = planes.offsets.shape[0] - 1
    dimension = box_lower.shape[0]
    active_cells = np.flatnonzero(active)
    cell_batches: list[np.ndarray] = []
    parts: list[tuple[np.ndarray, ...]] = []
    for cell in active_cells:
        batch = np.asarray((cell,), dtype=np.int64)
        cell_batches.append(batch)
        parts.append(_clip_chunk(box_lower, box_upper, planes, batch))
    inactive = np.flatnonzero(~active)
    cell_batches.append(inactive)
    parts.append(_empty_diagram_part(inactive, dimension))
    return _assemble_diagram_cells(count, dimension, cell_batches, parts)


def _diagram_cells_all_pairs(
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    points: np.ndarray,
    weights: np.ndarray | None,
    sites: np.ndarray,
    domain_normals: np.ndarray,
    domain_offsets: np.ndarray,
    active: np.ndarray,
    /,
) -> DiagramCells:
    """Stream every degenerate-site bisector without a dense pair table."""

    count, dimension = points.shape
    site_rows = sites
    one_active = np.zeros((count,), dtype=np.bool_)
    cell_batches: list[np.ndarray] = []
    parts: list[tuple[np.ndarray, ...]] = []
    for cell in site_rows:
        others = site_rows[site_rows != cell]
        neighbors = np.empty((others.size, 2), dtype=np.int64)
        neighbors[:, 0] = cell
        neighbors[:, 1] = others
        one_active[cell] = True
        planes = _cell_planes(
            points, weights, neighbors, domain_normals, domain_offsets, one_active
        )
        batch = np.asarray((cell,), dtype=np.int64)
        cell_batches.append(batch)
        parts.append(_clip_chunk(box_lower, box_upper, planes, batch))
        one_active[cell] = False
    inactive = np.flatnonzero(~active)
    cell_batches.append(inactive)
    parts.append(_empty_diagram_part(inactive, dimension))
    return _assemble_diagram_cells(count, dimension, cell_batches, parts)


def _domain(
    dimension: int,
    box_lower: object,
    box_upper: object,
    domain_normals: object | None,
    domain_offsets: object | None,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lower = np.asarray(box_lower, dtype=np.float64)
    upper = np.asarray(box_upper, dtype=np.float64)
    if lower.shape != (dimension,) or upper.shape != (dimension,):
        raise ValueError(f"box bounds must have shape ({dimension},).")
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        raise ValueError("box bounds must be finite.")
    if not np.all(lower < upper):
        raise ValueError("box_lower must be strictly below box_upper.")
    if (domain_normals is None) != (domain_offsets is None):
        raise ValueError("domain_normals and domain_offsets must be given together.")
    if domain_normals is None:
        return (
            lower,
            upper,
            np.zeros((0, dimension), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    normals = _point_array(domain_normals, "domain_normals", (dimension,))
    offsets = np.asarray(domain_offsets, dtype=np.float64)
    if offsets.shape != (normals.shape[0],) or not np.all(np.isfinite(offsets)):
        raise ValueError("domain_offsets must be a finite (k,) array.")
    if np.any(np.all(normals == 0.0, axis=1)):
        raise ValueError("domain_normals must be nonzero.")
    return lower, upper, normals, offsets


@final
class VoronoiDiagram(StrictModule, NonTrainableState):
    """Bounded Voronoi cells clipped to a box and optional convex domain.

    Full-dimensional generators use their exact Delaunay dual. Degenerate
    generator sets stream every required pairwise bisector without a dense
    pair table.
    """

    points: np.ndarray
    cells: DiagramCells
    dual: DelaunayTriangulation | None
    evidence: TriangulationEvidence

    def __init__(
        self,
        points: object,
        /,
        *,
        box_lower: object,
        box_upper: object,
        domain_normals: object | None = None,
        domain_offsets: object | None = None,
    ) -> None:
        point_array = _point_array(points, "points", (2, 3))
        count, dimension = point_array.shape
        lower, upper, normals, offsets = _domain(
            dimension, box_lower, box_upper, domain_normals, domain_offsets
        )
        if _spans_space(point_array):
            dual = DelaunayTriangulation(point_array)
            neighbors = _simplex_edges(dual.simplices)
            active = dual.vertex_map == np.arange(count)
            planes = _cell_planes(point_array, None, neighbors, normals, offsets, active)
            cells = _diagram_cells(lower, upper, planes, active)
            route = f"voronoi_{dimension}d"
        else:
            dual = None
            representative = np.unique(point_array, axis=0, return_index=True)[1]
            active = np.zeros(count, dtype=np.bool_)
            active[representative] = True
            candidates = np.sort(np.flatnonzero(active))
            cells = _diagram_cells_all_pairs(
                lower, upper, point_array, None, candidates, normals, offsets, active
            )
            route = f"voronoi_{dimension}d_all_pair_stream"
        self.points = point_array
        self.cells = cells
        self.dual = dual
        self.evidence = TriangulationEvidence(
            route=route,
            status=MeshcoreStatus.OK,
            input_point_count=count,
            vertex_count=int(np.count_nonzero(active)),
            duplicate_count=count - int(np.count_nonzero(active)),
            redundant_count=0,
            steiner_count=0,
            simplex_count=0 if dual is None else dual.simplices.shape[0],
            minimum_angle_degrees=math.nan,
            content={
                "points": array_tree_fingerprint(point_array),
                "box": [lower.tolist(), upper.tolist()],
                "domain": array_tree_fingerprint((normals, offsets)),
                "measures": array_tree_fingerprint(cells.measures),
            },
        )


@final
class PowerDiagram(StrictModule, NonTrainableState):
    """Bounded power (Laguerre) cells of weighted generators.

    Full-dimensional cells use the exact regular triangulation. Degenerate
    generator sets stream every required pairwise bisector without a dense
    pair table.
    """

    points: np.ndarray
    weights: np.ndarray
    cells: DiagramCells
    dual_simplices: np.ndarray | None
    dual_vertex_map: np.ndarray | None
    evidence: TriangulationEvidence

    def __init__(
        self,
        points: object,
        weights: object,
        /,
        *,
        box_lower: object,
        box_upper: object,
        domain_normals: object | None = None,
        domain_offsets: object | None = None,
    ) -> None:
        point_array = _point_array(points, "points", (2, 3))
        count, dimension = point_array.shape
        weight_array = np.asarray(weights)
        if not (
            np.issubdtype(weight_array.dtype, np.floating)
            or np.issubdtype(weight_array.dtype, np.integer)
        ) or np.issubdtype(weight_array.dtype, np.bool_):
            raise TypeError("weights must be a real floating or integer array.")
        if weight_array.shape != (count,) or not np.all(np.isfinite(weight_array)):
            raise ValueError("weights must be a finite (n,) array.")
        weight_array = np.array(weight_array, dtype=np.float64, copy=True)
        weight_array.setflags(write=False)
        lower, upper, normals, offsets = _domain(
            dimension, box_lower, box_upper, domain_normals, domain_offsets
        )
        if _spans_space(point_array):
            if dimension == 2:
                simplices, vertex_map = regular_2d(point_array, weight_array)
            else:
                simplices, vertex_map = regular_3d(
                    point_array, weight_array, parallelism=exact_kernel_parallelism()
                )
            neighbors = _simplex_edges(simplices)
            active = vertex_map == np.arange(count)
            dual_simplices: np.ndarray | None = _frozen(simplices)
            dual_vertex_map: np.ndarray | None = _frozen(vertex_map)
            route = f"power_{dimension}d"
            planes = _cell_planes(
                point_array, weight_array, neighbors, normals, offsets, active
            )
            cells = _diagram_cells(lower, upper, planes, active)
        else:
            # Coincident generators: the heaviest (then smallest index) owns the cell.
            order = np.lexsort((np.arange(count), -weight_array, *point_array.T[::-1]))
            ordered = point_array[order]
            first = np.ones(count, dtype=np.bool_)
            first[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
            active = np.zeros(count, dtype=np.bool_)
            active[order[first]] = True
            candidates = np.sort(np.flatnonzero(active))
            dual_simplices = None
            dual_vertex_map = None
            route = f"power_{dimension}d_all_pair_stream"
            cells = _diagram_cells_all_pairs(
                lower,
                upper,
                point_array,
                weight_array,
                candidates,
                normals,
                offsets,
                active,
            )
        self.points = point_array
        self.weights = weight_array
        self.cells = cells
        self.dual_simplices = dual_simplices
        self.dual_vertex_map = dual_vertex_map
        redundant = (
            0 if dual_vertex_map is None else int(np.count_nonzero(dual_vertex_map < 0))
        )
        self.evidence = TriangulationEvidence(
            route=route,
            status=MeshcoreStatus.OK,
            input_point_count=count,
            vertex_count=int(np.count_nonzero(active)),
            duplicate_count=count - int(np.count_nonzero(active)) - redundant,
            redundant_count=redundant,
            steiner_count=0,
            simplex_count=0 if dual_simplices is None else dual_simplices.shape[0],
            minimum_angle_degrees=math.nan,
            content={
                "points": array_tree_fingerprint(point_array),
                "weights": array_tree_fingerprint(weight_array),
                "box": [lower.tolist(), upper.tolist()],
                "domain": array_tree_fingerprint((normals, offsets)),
                "measures": array_tree_fingerprint(cells.measures),
            },
        )


__all__ = [
    "ConstrainedDelaunayTriangulation",
    "DelaunayTriangulation",
    "DiagramCells",
    "PowerDiagram",
    "SimplexQualityEvidence",
    "SimplexQualitySubcomplex",
    "TriangulationEvidence",
    "VoronoiDiagram",
]
