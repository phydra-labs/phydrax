#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Declared strata, exact polygon/polyhedral geometry, and retained root charts."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import chain, combinations
from math import isfinite
from typing import cast

import numpy as np
from numpy.typing import ArrayLike

from ..._exact_kernels import exact_kernel_parallelism
from ...discretization._cell_geometry import (
    CellGeometrySpec,
    PerCellRestrictedCellGeometryElement,
)
from ...discretization._cell_mesh import CellMesh
from ...discretization._coordinate_enclosure import (
    add,
    affine_map,
    BernsteinDomain,
    compose_expression,
    CoordinateSourceBank,
    evaluate_expression,
    Expression,
    expression_equal,
    normalize_pyramid_reference_expression,
    polynomial_bounds,
    pyramid_reference_to_box_arguments,
    RationalPolynomial,
    restricted_polynomial_bounds,
)
from ...discretization._exact_algebraic_geometry import ExactScalar, RadicalElement
from ...discretization._nested_reference import (
    nested_cell_reference_maps,
    validate_reference_cell_map_witnesses,
)
from ...discretization._nested_reference_types import ReferenceCellMapWitnesses
from ...discretization._periodic_topology import PeriodicMeshTopology
from ...discretization._reference_cell import reference_cell_topology
from .._boundary_degree_embedding import _face_trace_image_evidence
from .._embedding_cells import _cell_expressions, EmbeddingCell, UnsupportedEmbeddingMap
from .._exact_polyhedral_geometry import (
    _cross3,
    _dot3,
    _sub3,
    determinant3,
    Point2,
    Point3,
    point_in_triangle3,
    point_on_segment2,
    point_on_segment3,
    segment_contact_points3,
    tetrahedron_contact_points,
    triangle_contact_points2,
    triangle_contact_points3,
)
from .._mapped_embedding import prove_mapped_cell_injective
from .._planar_chain_embedding import (
    point_in_convex_planar_hull,
    polytope_face_triangles,
    triangulate_planar_polygon,
)


class _SingularReferenceFactorMap(ValueError):
    """Incident reference facets do not provide independent coordinates."""


def cell_global_ids(mesh: CellMesh, /) -> np.ndarray:
    """Return stable top-cell identities in canonical block order."""
    return np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    )


def _point2(point: tuple[ExactScalar, ...], /) -> Point2:
    if len(point) != 2:
        raise UnsupportedEmbeddingMap(
            "An exact planar simplex point must have two coordinates."
        )
    return point[0], point[1]


def _point3(point: tuple[ExactScalar, ...], /) -> Point3:
    if len(point) != 3:
        raise UnsupportedEmbeddingMap(
            "An exact spatial simplex point must have three coordinates."
        )
    return point[0], point[1], point[2]


def _triangle2(
    points: tuple[tuple[ExactScalar, ...], ...], /
) -> tuple[Point2, Point2, Point2]:
    if len(points) != 3:
        raise UnsupportedEmbeddingMap("Exact planar contact requires a triangle.")
    first, second, third = points
    return _point2(first), _point2(second), _point2(third)


def _triangle3(
    points: tuple[tuple[ExactScalar, ...], ...], /
) -> tuple[Point3, Point3, Point3]:
    if len(points) != 3:
        raise UnsupportedEmbeddingMap("Exact spatial contact requires a triangle.")
    first, second, third = points
    return _point3(first), _point3(second), _point3(third)


def _tetrahedron3(
    points: tuple[tuple[ExactScalar, ...], ...], /
) -> tuple[Point3, Point3, Point3, Point3]:
    if len(points) != 4:
        raise UnsupportedEmbeddingMap("Exact volume contact requires a tetrahedron.")
    first, second, third, fourth = points
    return _point3(first), _point3(second), _point3(third), _point3(fourth)


def _sign(value: ExactScalar, /) -> int:
    if isinstance(value, RadicalElement):
        return value.sign()
    return (value > 0) - (value < 0)


def _newell_normal(points: tuple[Point3, ...], /) -> Point3:
    """Return the exact area vector of a closed planar polygon loop."""
    components: list[ExactScalar] = [Fraction(0), Fraction(0), Fraction(0)]
    for start, stop in zip(points, (*points[1:], points[0]), strict=True):
        components[0] += (start[1] - stop[1]) * (start[2] + stop[2])
        components[1] += (start[2] - stop[2]) * (start[0] + stop[0])
        components[2] += (start[0] - stop[0]) * (start[1] + stop[1])
    return components[0], components[1], components[2]


def _local_strata(cell: EmbeddingCell, /) -> tuple[frozenset[int], ...]:
    result: set[frozenset[int]] = {
        frozenset((identifier,)) for identifier in cell.vertex_ids
    }
    if cell.dimension == 1:
        return tuple(result)
    if cell.kind in ("polygon", "polyhedron"):
        for face in cell.facet_routes:
            ids = tuple(cell.vertex_ids[index] for index in face)
            result.add(frozenset(ids))
            if cell.dimension == 3:
                result.update(
                    frozenset((ids[index], ids[(index + 1) % len(ids)]))
                    for index in range(len(ids))
                )
        return tuple(result)
    topology = reference_cell_topology(cell.kind)
    for degree in range(cell.dimension):
        for row in topology.entities[degree]:
            result.add(frozenset(cell.vertex_ids[int(index)] for index in row))
    return tuple(result)


def _point_in_declared_stratum(
    point: tuple[ExactScalar, ...],
    shared_ids: tuple[int, ...],
    points_by_id: dict[int, tuple[ExactScalar, ...]],
    /,
) -> bool:
    if len(shared_ids) == 1:
        vertex = points_by_id[shared_ids[0]]
        # Planar contacts are computed in R3 with z = 0.
        if len(vertex) == 2 and len(point) == 3:
            if point[2] != 0:
                return False
            point = point[0], point[1]
        return point == vertex
    vertices = tuple(points_by_id[identifier] for identifier in shared_ids)
    dimension = len(vertices[0])
    if any(len(vertex) != dimension for vertex in vertices):
        raise ValueError("Shared vertices do not have a common ambient dimension.")
    if dimension == 2:
        if len(point) == 3:
            if point[2] != 0:
                return False
            point = point[0], point[1]
        if len(point) != 2:
            raise ValueError(
                "Exact contact point does not match the planar shared stratum."
            )
        planar_point = _point2(point)
        planar_vertices = tuple(_point2(vertex) for vertex in vertices)
        if len(planar_vertices) == 2:
            return point_on_segment2(planar_point, planar_vertices[0], planar_vertices[1])
        return point_in_convex_planar_hull(planar_point, planar_vertices)
    if dimension == 3:
        if len(point) != 3:
            raise ValueError(
                "Exact contact point does not match the spatial shared stratum."
            )
        spatial_point = _point3(point)
        spatial_vertices = tuple(_point3(vertex) for vertex in vertices)
        if len(spatial_vertices) == 2:
            return point_on_segment3(
                spatial_point, spatial_vertices[0], spatial_vertices[1]
            )
        if len(spatial_vertices) > 3 and _noncoplanar(spatial_vertices):
            # A non-planar shared face, given as its loop, is its exact
            # vertex-average fan (``polytope_face_triangles``).
            return any(
                point_in_triangle3(spatial_point, triangle)
                for triangle in polytope_face_triangles(spatial_vertices)
            )
        return point_in_convex_planar_hull(spatial_point, spatial_vertices)
    raise ValueError(
        "Exact shared-stratum membership requires ambient dimension two or three."
    )


def _noncoplanar(points: tuple[Point3, ...], /) -> bool:
    origin = points[0]
    for second, third in combinations(points[1:], 2):
        normal = _cross3(_sub3(second, origin), _sub3(third, origin))
        if any(_sign(value) for value in normal):
            return any(_sign(_dot3(normal, _sub3(point, origin))) for point in points)
    return False


def _shared_face_union(
    first: EmbeddingCell,
    second: EmbeddingCell,
    common: frozenset[int],
    /,
) -> tuple[tuple[int, ...], ...] | None:
    """Return the faces of ``first`` that are also faces of ``second`` inside ``common``.

    The shared stratum must be exactly their vertex union; otherwise ``None``.
    """
    if first.kind != "polyhedron" or second.kind != "polyhedron":
        return None
    second_faces = {
        frozenset(second.vertex_ids[index] for index in face)
        for face in second.facet_routes
    }
    faces = tuple(
        loop
        for loop in (
            tuple(first.vertex_ids[index] for index in face)
            for face in first.facet_routes
        )
        if frozenset(loop) <= common and frozenset(loop) in second_faces
    )
    if not faces or frozenset(chain.from_iterable(faces)) != common:
        return None
    return faces


def _convex_planar_face_union(
    faces: tuple[tuple[int, ...], ...],
    point_by_id: dict[int, tuple[ExactScalar, ...]],
    /,
) -> bool | None:
    """Decide whether coplanar oriented faces tile one convex polygon exactly.

    The union boundary is the set of directed face edges without a reversed
    partner; it must close into one loop that never turns against the common
    face normal. ``None`` means the exact decision was not available.
    """
    points: dict[int, tuple[Fraction, Fraction, Fraction]] = {}
    for identifier in chain.from_iterable(faces):
        point = point_by_id[identifier]
        if len(point) != 3:
            return None
        x, y, z = point
        if (
            not isinstance(x, Fraction)
            or not isinstance(y, Fraction)
            or not isinstance(z, Fraction)
        ):
            return None
        points[identifier] = (x, y, z)

    def cross(
        left: tuple[Fraction, Fraction, Fraction],
        right: tuple[Fraction, Fraction, Fraction],
        /,
    ) -> tuple[Fraction, Fraction, Fraction]:
        return (
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        )

    def difference(
        left: tuple[Fraction, Fraction, Fraction],
        right: tuple[Fraction, Fraction, Fraction],
        /,
    ) -> tuple[Fraction, Fraction, Fraction]:
        return left[0] - right[0], left[1] - right[1], left[2] - right[2]

    def dot(
        left: tuple[Fraction, Fraction, Fraction],
        right: tuple[Fraction, Fraction, Fraction],
        /,
    ) -> Fraction:
        return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]

    def area_vector(face: tuple[int, ...], /) -> tuple[Fraction, Fraction, Fraction]:
        total = (Fraction(0), Fraction(0), Fraction(0))
        for start, stop in zip(face, (*face[1:], face[0]), strict=True):
            term = cross(points[start], points[stop])
            total = (total[0] + term[0], total[1] + term[1], total[2] + term[2])
        return total

    # Face loops carry their own storage order; orient every face with the
    # first face's normal before reading the union boundary.
    reference_normal = area_vector(faces[0])
    if reference_normal == (0, 0, 0):
        return False
    oriented: list[tuple[int, ...]] = []
    for face in faces:
        face_normal = area_vector(face)
        alignment = dot(face_normal, reference_normal)
        if alignment == 0:
            return False
        oriented.append(face if alignment > 0 else face[::-1])
    normal = reference_normal
    directed: set[tuple[int, int]] = set()
    for face in oriented:
        for start, stop in zip(face, (*face[1:], face[0]), strict=True):
            if (start, stop) in directed:
                return False
            directed.add((start, stop))
    origin = next(iter(points.values()))
    if any(dot(difference(point, origin), normal) != 0 for point in points.values()):
        return False
    boundary = {start: stop for start, stop in directed if (stop, start) not in directed}
    if len(boundary) < 3 or len(set(boundary.values())) != len(boundary):
        return False
    start = min(boundary)
    loop = [start]
    while (successor := boundary[loop[-1]]) != start:
        if successor in loop or successor not in boundary:
            return False
        loop.append(successor)
    if len(loop) != len(boundary):
        return False
    for index, vertex in enumerate(loop):
        previous = points[loop[index - 1]]
        following = points[loop[(index + 1) % len(loop)]]
        turn = cross(
            difference(points[vertex], previous), difference(following, points[vertex])
        )
        if dot(turn, normal) < 0:
            return False
    # Every turn is forward; the fan from one corner then has no backward
    # triangle exactly when the boundary winds once (a star loop does not).
    origin_point = points[loop[0]]
    for current, following in zip(loop[1:-1], loop[2:], strict=True):
        fan = cross(
            difference(points[current], origin_point),
            difference(points[following], origin_point),
        )
        if dot(fan, normal) < 0:
            return False
    return True


def _off_hull_plane(
    points: tuple[tuple[ExactScalar, ...], ...],
    vertices: tuple[tuple[ExactScalar, ...], ...],
    /,
) -> bool:
    """Whether some spatial point lies off the plane of coplanar ``vertices``."""
    if any(len(point) != 3 for point in (*points, *vertices)):
        return False
    spatial = tuple(_point3(vertex) for vertex in vertices)
    if _noncoplanar(spatial):
        return False
    return any(_noncoplanar((*spatial, _point3(point))) for point in points)


def _shared_edge_chain(
    first: EmbeddingCell,
    second: EmbeddingCell,
    common: frozenset[int],
    points_by_id: dict[int, tuple[ExactScalar, ...]],
    /,
) -> tuple[int, int] | None:
    """Prove that shared polyhedral edges tile one straight, connected segment."""
    if first.kind != "polyhedron" or second.kind != "polyhedron":
        return None
    edges = tuple(
        edge
        for edge in set(_local_strata(first)).intersection(_local_strata(second))
        if len(edge) == 2 and edge <= common
    )
    if not edges or frozenset(chain.from_iterable(edges)) != common:
        return None
    origin = points_by_id[min(common)]
    axis = next(
        (
            dimension
            for dimension in range(len(origin))
            if any(
                points_by_id[identifier][dimension] != origin[dimension]
                for identifier in common
            )
        ),
        None,
    )
    if axis is None:
        return None
    ordered = sorted(
        tuple(sorted((points_by_id[identifier][axis], identifier) for identifier in edge))
        for edge in edges
    )
    if any(edge[0][0] >= edge[1][0] for edge in ordered):
        return None
    # Geometric coincidence does not join distinct declared vertex identities.
    if any(
        first_edge[1][1] != second_edge[0][1]
        for first_edge, second_edge in zip(ordered, ordered[1:])
    ):
        return None
    endpoints = ordered[0][0][1], ordered[-1][1][1]
    if not all(
        _point_in_declared_stratum(points_by_id[identifier], endpoints, points_by_id)
        for identifier in common
    ):
        return None
    return endpoints


class _DeclaredStratum:
    """The exact shared stratum of one cell pair as convex pieces, prepared once.

    ``hulls`` are vertex-identifier sets decided by their convex hull (shared
    vertices, shared edges, convex shared faces, a straight shared edge chain
    or a proved convex face union); ``triangles`` are the exact triangles of
    the other shared faces as both cells triangulate them. The exact
    intersection of two convex pieces is the hull of its vertices, so a
    contact is declared only when one convex piece holds all of its vertices.
    """

    __slots__ = ("_hulls", "_points_by_id", "_triangles", "_undecided")

    def __init__(
        self,
        hulls: tuple[tuple[int, ...], ...],
        triangles: tuple[tuple[Point3, Point3, Point3], ...],
        points_by_id: dict[int, tuple[ExactScalar, ...]],
        /,
        *,
        undecided: bool = False,
    ) -> None:
        self._hulls = hulls
        self._triangles = triangles
        self._points_by_id = points_by_id
        self._undecided = undecided

    def contains(self, points: tuple[tuple[ExactScalar, ...], ...], /) -> bool | None:
        """Whether one convex piece holds every point; ``None`` when none is
        proved to and some piece, or the stratum itself, was undecided."""
        undecided = self._undecided
        for hull in self._hulls:
            try:
                if len(hull) > 2 and _off_hull_plane(
                    points, tuple(self._points_by_id[vertex] for vertex in hull)
                ):
                    # A coplanar convex face holds no point off its plane.
                    continue
                if all(
                    _point_in_declared_stratum(point, hull, self._points_by_id)
                    for point in points
                ):
                    return True
            except (ValueError, ZeroDivisionError):
                undecided = True
        if self._triangles:
            try:
                spatial = tuple(_point3(point) for point in points)
            except UnsupportedEmbeddingMap:
                return None
            for triangle in self._triangles:
                try:
                    if all(
                        point in triangle or point_in_triangle3(point, triangle)
                        for point in spatial
                    ):
                        return True
                except (ValueError, ZeroDivisionError):
                    undecided = True
        return None if undecided else False


def _face_loops(
    cell: EmbeddingCell, ids: tuple[int, ...], /
) -> tuple[tuple[int, ...], ...]:
    """The cell's face loops as vertex identifiers."""
    return tuple(tuple(ids[index] for index in route) for route in cell.facet_routes)


def _shared_loops(
    loops: tuple[tuple[int, ...], ...], common: frozenset[int], /
) -> dict[frozenset[int], tuple[int, ...]]:
    """Face loops with at least three vertices, all within ``common``."""
    shared: dict[frozenset[int], tuple[int, ...]] = {}
    for loop in loops:
        key = frozenset(loop)
        if len(key) > 2 and key <= common:
            shared.setdefault(key, loop)
    return shared


def _loop_edges(
    loops: Iterable[tuple[int, ...]], common: frozenset[int], /
) -> set[frozenset[int]]:
    """Edges of the loops with both endpoints in ``common``."""
    return {
        edge
        for loop in loops
        for index in range(len(loop))
        if (edge := frozenset((loop[index], loop[(index + 1) % len(loop)]))) <= common
        and len(edge) == 2
    }


def _declared_stratum(
    first: EmbeddingCell,
    second: EmbeddingCell,
    first_ids: tuple[int, ...],
    second_ids: tuple[int, ...],
    /,
) -> _DeclaredStratum | bool | None:
    """The declared shared stratum of a cell pair, or the verdict on every
    nonempty contact when it has none: ``False`` (undeclared) or ``None``."""
    shared = tuple(sorted(set(first_ids).intersection(second_ids)))
    if not shared:
        return False
    common = frozenset(shared)
    point_by_id = dict(zip(first_ids, first.corner_images, strict=True))
    if any(identifier not in point_by_id for identifier in shared):
        return False
    if (
        first.dimension != 3
        or second.dimension != 3
        or any(len(point_by_id[identifier]) != 3 for identifier in shared)
    ):
        return _planar_declared_stratum(first, second, shared, point_by_id)
    # Every shared vertex, every edge and face both cells declare within the
    # shared set, each a closed set both cells contain.
    first_faces = _face_loops(first, first_ids)
    second_faces = _face_loops(second, second_ids)
    first_loops = _shared_loops(first_faces, common)
    second_loops = _shared_loops(second_faces, common)
    faces = tuple(key for key in first_loops if key in second_loops)
    edges = _loop_edges(first_faces, common) & _loop_edges(second_faces, common)
    hulls: list[tuple[int, ...]] = [(identifier,) for identifier in shared]
    hulls.extend(sorted(tuple(sorted(edge)) for edge in edges))
    triangles: list[tuple[Point3, Point3, Point3]] = []
    undecided = False
    for key in faces:
        loop = first_loops[key]
        if len(loop) > 3 and _convex_planar_face_union((loop,), point_by_id) is True:
            hulls.append(loop)
            continue
        # A triangle, or a non-convex or non-planar face, is exactly the
        # triangles each cell assigns it (``polytope_face_triangles``).
        for cell_loop in (loop, second_loops[key]):
            try:
                triangles.extend(
                    polytope_face_triangles(
                        tuple(_point3(point_by_id[vertex]) for vertex in cell_loop)
                    )
                )
            except (ValueError, ZeroDivisionError):
                undecided = True
    if common not in _local_strata(first) or common not in _local_strata(second):
        edge_chain = _shared_edge_chain(first, second, common, point_by_id)
        if edge_chain is not None:
            hulls.append(edge_chain)
        else:
            # Split interfaces are declared through their complete convex face
            # union, never the hull of disconnected shared vertices.
            union = _shared_face_union(first, second, common)
            if union is not None:
                convex = _convex_planar_face_union(union, point_by_id)
                if convex is True:
                    hulls.append(shared)
                elif convex is None:
                    undecided = True
    return _DeclaredStratum(
        tuple(hulls), tuple(triangles), point_by_id, undecided=undecided
    )


def _planar_declared_stratum(
    first: EmbeddingCell,
    second: EmbeddingCell,
    shared: tuple[int, ...],
    point_by_id: dict[int, tuple[ExactScalar, ...]],
    /,
) -> _DeclaredStratum | bool | None:
    """The one shared stratum of a lower-dimensional or planar cell pair."""
    common = frozenset(shared)
    if common not in _local_strata(first) or common not in _local_strata(second):
        edge_chain = _shared_edge_chain(first, second, common, point_by_id)
        if edge_chain is not None:
            shared = edge_chain
        else:
            faces = _shared_face_union(first, second, common)
            if faces is None:
                return False
            convex = _convex_planar_face_union(faces, point_by_id)
            if convex is not True:
                return None
    return _DeclaredStratum((shared,), (), point_by_id)


def _contact_is_declared(
    first: EmbeddingCell,
    second: EmbeddingCell,
    points: tuple[tuple[ExactScalar, ...], ...],
    first_ids: tuple[int, ...],
    second_ids: tuple[int, ...],
    /,
) -> bool | None:
    if not points:
        return True
    stratum = _declared_stratum(first, second, first_ids, second_ids)
    if not isinstance(stratum, _DeclaredStratum):
        return stratum
    return stratum.contains(points)


def _common_corner_keys(
    first: tuple[tuple[int, ...], ...], second: tuple[tuple[int, ...], ...], /
) -> list[tuple[int, ...]]:
    """Row-major per piece pair, its sorted common corner ids (``-1`` padded).

    Equal keys name equal sets; corners are interned point identities.
    """
    left = np.asarray(first, dtype=np.int64)
    right = np.asarray(second, dtype=np.int64)
    member = np.any(left[:, None, :, None] == right[None, :, None, :], axis=3)
    common = np.sort(np.where(member, left[:, None, :], -1), axis=2)
    return list(map(tuple, common.reshape((-1, left.shape[1])).tolist()))


class _PairStratum:
    """`_contact_is_declared` of one cell pair, its stratum prepared on first use."""

    __slots__ = ("_first", "_second", "_stratum")

    def __init__(self, first: EmbeddingCell, second: EmbeddingCell, /) -> None:
        self._first = first
        self._second = second
        self._stratum: list[_DeclaredStratum | bool | None] = []

    def declared(self, points: tuple[tuple[ExactScalar, ...], ...], /) -> bool | None:
        if not points:
            return True
        if not self._stratum:
            self._stratum.append(
                _declared_stratum(
                    self._first,
                    self._second,
                    self._first.vertex_ids,
                    self._second.vertex_ids,
                )
            )
        stratum = self._stratum[0]
        if not isinstance(stratum, _DeclaredStratum):
            return stratum
        return stratum.contains(points)


def _polygon_cycle(cell: EmbeddingCell, /) -> tuple[int, ...]:
    adjacency: dict[int, list[int]] = defaultdict(list)
    for edge in cell.facet_routes:
        if len(edge) != 2:
            raise UnsupportedEmbeddingMap(
                "A polygon boundary edge has invalid incidence."
            )
        first, second = edge
        adjacency[first].append(second)
        adjacency[second].append(first)
    if len(adjacency) != len(cell.corner_images) or any(
        len(values) != 2 for values in adjacency.values()
    ):
        raise UnsupportedEmbeddingMap(
            "Polygon edges do not form one closed boundary loop."
        )
    start = 0
    cycle = [start]
    previous = -1
    current = start
    while True:
        next_vertex = next(
            (value for value in adjacency[current] if value != previous), None
        )
        if next_vertex is None:
            raise UnsupportedEmbeddingMap(
                "Polygon edge incidence does not close into a loop."
            )
        if next_vertex == start:
            break
        if next_vertex in cycle:
            raise UnsupportedEmbeddingMap(
                "Polygon edge incidence contains multiple loops."
            )
        cycle.append(next_vertex)
        previous, current = current, next_vertex
    if len(cycle) != len(cell.corner_images):
        raise UnsupportedEmbeddingMap(
            "Polygon boundary does not cover every cell vertex."
        )
    return tuple(cycle)


def _polygon_triangles(cell: EmbeddingCell, /) -> tuple[tuple[int, ...], ...]:
    if cell.dimension != 2:
        raise UnsupportedEmbeddingMap(
            "Polygon triangulation requires a two-dimensional cell."
        )
    cycle = _polygon_cycle(cell)
    if len(cycle) == 3:
        return (cycle,)
    points = tuple(cell.corner_images[index] for index in cycle)
    return tuple(
        tuple(cycle[index] for index in triangle)
        for triangle in triangulate_planar_polygon(points)
    )


def _volume_tetrahedra(
    cell: EmbeddingCell, /
) -> tuple[tuple[Point3, Point3, Point3, Point3], ...]:
    if cell.dimension != 3 or any(len(point) != 3 for point in cell.corner_images):
        raise UnsupportedEmbeddingMap(
            "Exact volume contact requires a three-dimensional cell in R3."
        )
    if cell.kind in ("tetrahedron", "simplex:3"):
        return (_tetrahedron3(cell.corner_images),)
    points = tuple(_point3(point) for point in cell.corner_images)
    triangles = _oriented_face_triangles(cell, points)
    # The star point lies strictly inside every face triangle's plane (one
    # plane per planar face, one per fan triangle of a non-planar face).
    planes = tuple(_face_plane(triangle) for triangle in triangles)
    center = _star_center(points, planes)
    if center is None:
        raise UnsupportedEmbeddingMap(
            "Polytope face planes do not admit an exact strictly interior star point."
        )
    if _star_ray_degree(center, tuple(triangles)) != 1:
        raise UnsupportedEmbeddingMap(
            "The polytope boundary does not wrap its star point exactly once."
        )
    return tuple((center, *triangle) for triangle in triangles)


_STAR_DECOMPOSITION_REFUSALS = (
    "",
    "A linear polytope has no exact face triangulation.",
    "A polytope face has invalid vertex incidence.",
    "Polytope boundary is not a closed two-manifold face complex.",
    "Polytope boundary faces are not coherently orientable.",
    "A polytope boundary encloses zero exact volume.",
    "A polyhedron face loop has a zero exact area vector.",
    "A non-planar polyhedron face folds its vertex-average fan.",
    "A polygon must have at least three distinct exact vertices.",
    "Planar polygon is exactly degenerate.",
    "Polygon vertices are not exactly coplanar.",
    "A planar polygon has zero exact area.",
    "Polygon boundary self-intersects or self-touches.",
    "No exact simple-polygon ear is available for triangulation.",
    "Polygon triangulation produced a degenerate final triangle.",
    "The polytope boundary does not wrap its star point exactly once.",
    "A non-planar polyhedron face loop winds more than once about its center.",
)


def _native_volume_tetrahedra(
    cells: Sequence[EmbeddingCell], /
) -> list[tuple[tuple[Point3, Point3, Point3, Point3], ...] | str | None]:
    """`_volume_tetrahedra` of non-simplex cells by the native exact proof.

    Each entry is the identical exact decomposition, the identical refusal
    message, or ``None`` when the native proof leaves the cell (or a corner is
    not rational) to the rational one.
    """
    from ..._meshcore import (
        common_denominator_rows,
        meshcore_available,
        polyhedral_star_decomposition,
    )

    results: list[tuple[tuple[Point3, Point3, Point3, Point3], ...] | str | None] = [
        None for _ in cells
    ]
    if not cells or not meshcore_available():
        return results
    rows: list[int] = []
    integers: list[int] = []
    scales: list[int] = []
    face_integers: list[int] = []
    point_offsets = [0]
    cell_faces = [0]
    face_offsets = [0]
    face_values: list[int] = []
    for row, cell in enumerate(cells):
        count = len(cell.corner_images)
        integer_rows = (
            common_denominator_rows(cell.corner_images)
            if all(len(point) == 3 for point in cell.corner_images)
            else None
        )
        if integer_rows is None or any(
            index < 0 or index >= count for route in cell.facet_routes for index in route
        ):
            continue
        face_rows: list[int] = []
        for route in cell.facet_routes:
            # Each face is decided again over its own vertices' denominator.
            local_rows = common_denominator_rows(
                tuple(cell.corner_images[index] for index in route)
            )
            if local_rows is None:
                break
            face_rows.extend(local_rows[0])
        else:
            rows.append(row)
            integers.extend(integer_rows[0])
            scales.append(integer_rows[1])
            face_integers.extend(face_rows)
            point_offsets.append(point_offsets[-1] + count)
            for route in cell.facet_routes:
                face_values.extend(route)
                face_offsets.append(len(face_values))
            cell_faces.append(len(face_offsets) - 1)
    if not rows:
        return results
    codes, face_reversed, triangle_offsets, triangle_counts, triangles = (
        polyhedral_star_decomposition(
            np.asarray(point_offsets, dtype=np.int64),
            integers + scales,
            face_integers,
            np.asarray(cell_faces, dtype=np.int64),
            np.asarray(face_offsets, dtype=np.int64),
            np.asarray(face_values, dtype=np.int64),
            parallelism=exact_kernel_parallelism(),
        )
    )
    for local, row in enumerate(rows):
        code = int(codes[local])
        if code < 0:
            continue
        if code:
            results[row] = _STAR_DECOMPOSITION_REFUSALS[code]
            continue
        cell = cells[row]
        corner_points = tuple(_point3(point) for point in cell.corner_images)
        center = _vertex_centroid(corner_points)
        first_face = cell_faces[local]
        faces = tuple(
            tuple(corner_points[index] for index in (route[::-1] if flip else route))
            for route, flip in zip(
                cell.facet_routes,
                face_reversed[first_face : cell_faces[local + 1]].tolist(),
                strict=True,
            )
        )
        start = int(triangle_offsets[local])
        rows_of_cell = triangles[start : start + int(triangle_counts[local])].tolist()
        # Local index -1 is a fan face's apex: its outward loop is extended by
        # its exact vertex average.
        fan_faces = {face for face, first, _, _ in rows_of_cell if first < 0}
        faces = tuple(
            (*loop, _vertex_centroid(loop)) if face in fan_faces else loop
            for face, loop in enumerate(faces)
        )
        results[row] = tuple(
            (center, faces[face][first], faces[face][second], faces[face][third])
            for face, first, second, third in rows_of_cell
        )
    return results


def _oriented_face_triangles(
    cell: EmbeddingCell, points: tuple[Point3, ...], /
) -> tuple[tuple[Point3, Point3, Point3], ...]:
    """Outward face triangles over a closed oriented edge cycle.

    Face loops are oriented coherently, each oriented loop is triangulated
    (``polytope_face_triangles``), and when the exact enclosed volume is
    negative every loop is reversed and triangulated again: a face's triangles
    are always those of its outward loop.
    """
    routes = cell.facet_routes
    if not routes:
        raise UnsupportedEmbeddingMap(
            "A linear polytope has no exact face triangulation."
        )
    edge_faces: dict[frozenset[int], list[tuple[int, int]]] = defaultdict(list)
    for face_index, route in enumerate(routes):
        if len(route) < 3 or len(set(route)) != len(route):
            raise UnsupportedEmbeddingMap("A polytope face has invalid vertex incidence.")
        for start, stop in zip(route, (*route[1:], route[0]), strict=True):
            edge_faces[frozenset((start, stop))].append((face_index, start))
    if any(len(incident) != 2 for incident in edge_faces.values()):
        raise UnsupportedEmbeddingMap(
            "Polytope boundary is not a closed two-manifold face complex."
        )
    # Two coherently oriented faces traverse their shared edge from opposite
    # endpoints, so equal starting endpoints flip the neighbor's orientation.
    reversed_face: dict[int, bool] = {}
    for root in range(len(routes)):
        if root in reversed_face:
            continue
        reversed_face[root] = False
        queue = deque((root,))
        while queue:
            current = queue.popleft()
            route = routes[current]
            for start, stop in zip(route, (*route[1:], route[0]), strict=True):
                for neighbor, neighbor_start in edge_faces[frozenset((start, stop))]:
                    if neighbor == current:
                        continue
                    flipped = reversed_face[current] ^ (neighbor_start == start)
                    if neighbor not in reversed_face:
                        reversed_face[neighbor] = flipped
                        queue.append(neighbor)
                    elif reversed_face[neighbor] != flipped:
                        raise UnsupportedEmbeddingMap(
                            "Polytope boundary faces are not coherently orientable."
                        )

    def loop_triangles(flip_all: bool, /) -> list[tuple[Point3, Point3, Point3]]:
        triangles: list[tuple[Point3, Point3, Point3]] = []
        for index, route in enumerate(routes):
            loop = route[::-1] if reversed_face[index] ^ flip_all else route
            try:
                triangles.extend(
                    polytope_face_triangles(tuple(points[vertex] for vertex in loop))
                )
            except ValueError as error:
                raise UnsupportedEmbeddingMap(str(error)) from error
        return triangles

    triangles = loop_triangles(False)
    origin = points[0]
    sign = _sign(
        sum((determinant3(origin, *triangle) for triangle in triangles), Fraction(0))
    )
    if sign == 0:
        raise UnsupportedEmbeddingMap("A polytope boundary encloses zero exact volume.")
    return tuple(triangles if sign > 0 else loop_triangles(True))


def _face_plane(points: tuple[Point3, ...], /) -> tuple[Point3, ExactScalar]:
    """Return the exact outward plane ``normal . x = offset`` of an oriented loop."""
    # Published faces may carry collinear vertices, so the plane normal is the
    # exact Newell area vector rather than one corner cross product.
    normal = _newell_normal(points)
    if not any(_sign(component) for component in normal):
        raise UnsupportedEmbeddingMap("A polytope face has zero exact area.")
    offset = _dot3(normal, points[0])
    if any(_sign(_dot3(normal, point) - offset) for point in points):
        raise UnsupportedEmbeddingMap("A polytope face is not exactly planar.")
    return normal, offset


def _strictly_inside(
    point: Point3, planes: tuple[tuple[Point3, ExactScalar], ...], /
) -> bool:
    return all(_sign(_dot3(normal, point) - offset) < 0 for normal, offset in planes)


def _vertex_centroid(points: tuple[Point3, ...] | list[Point3], /) -> Point3:
    count = len(points)
    return (
        sum((point[0] for point in points), Fraction(0)) / count,
        sum((point[1] for point in points), Fraction(0)) / count,
        sum((point[2] for point in points), Fraction(0)) / count,
    )


def _star_center(
    points: tuple[Point3, ...], planes: tuple[tuple[Point3, ExactScalar], ...], /
) -> Point3 | None:
    """Return an exact point strictly inside every outward face plane.

    The vertex centroid is tried first. Otherwise the kernel polytope is
    enumerated from face-plane triples; its vertex centroid is interior exactly
    when the kernel is full-dimensional.
    """
    centroid = _vertex_centroid(points)
    if _strictly_inside(centroid, planes):
        return centroid
    unique: dict[tuple[ExactScalar, ...], tuple[Point3, ExactScalar]] = {}
    for normal, offset in planes:
        pivot = next(abs(value) for value in normal if _sign(value))
        unique.setdefault(
            tuple(value / pivot for value in (*normal, offset)), (normal, offset)
        )
    kernel_planes = tuple(unique.values())
    kernel_vertices: list[Point3] = []
    for first, second, third in combinations(kernel_planes, 3):
        rows = (first[0], second[0], third[0])
        determinant = _dot3(rows[0], _cross3(rows[1], rows[2]))
        if not _sign(determinant):
            continue
        # Cramer's rule: x = (d1 (n2 x n3) + d2 (n3 x n1) + d3 (n1 x n2)) / det.
        terms = (
            (first[1], _cross3(rows[1], rows[2])),
            (second[1], _cross3(rows[2], rows[0])),
            (third[1], _cross3(rows[0], rows[1])),
        )
        vertex: Point3 = (
            sum((offset * vector[0] for offset, vector in terms), Fraction(0))
            / determinant,
            sum((offset * vector[1] for offset, vector in terms), Fraction(0))
            / determinant,
            sum((offset * vector[2] for offset, vector in terms), Fraction(0))
            / determinant,
        )
        if vertex not in kernel_vertices and all(
            _sign(_dot3(normal, vertex) - offset) <= 0 for normal, offset in kernel_planes
        ):
            kernel_vertices.append(vertex)
    if len(kernel_vertices) < 4:
        return None
    kernel_centroid = _vertex_centroid(kernel_vertices)
    return kernel_centroid if _strictly_inside(kernel_centroid, planes) else None


def _star_ray_degree(
    center: Point3, triangles: tuple[tuple[Point3, Point3, Point3], ...], /
) -> int | None:
    """Count exact boundary crossings of one generic ray from ``center``.

    With ``center`` strictly inside every outward face plane, each oriented
    triangle spans a positive cone, so the radial projection of the closed
    boundary is an orientation-preserving branched cover of the sphere whose
    degree is this count; degree one makes the cones an exact tiling.
    """
    for exponent in range(8 * len(triangles) + 1):
        direction: Point3 = (
            Fraction(1),
            Fraction(exponent),
            Fraction(exponent * exponent + 1),
        )
        crossings = 0
        generic = True
        for triangle in triangles:
            first, second, third = triangle
            normal = _cross3(_sub3(second, first), _sub3(third, first))
            denominator = _dot3(normal, direction)
            if _sign(denominator) <= 0:
                continue
            parameter = _dot3(normal, _sub3(first, center)) / denominator
            hit: Point3 = (
                center[0] + parameter * direction[0],
                center[1] + parameter * direction[1],
                center[2] + parameter * direction[2],
            )
            if not point_in_triangle3(hit, triangle):
                continue
            if any(
                point_on_segment3(hit, triangle[left], triangle[right])
                for left, right in ((0, 1), (1, 2), (2, 0))
            ):
                generic = False
                break
            crossings += 1
        if generic:
            return crossings
    return None


def _cell_simplices(
    cell: EmbeddingCell, /
) -> tuple[tuple[tuple[ExactScalar, ...], ...], ...]:
    if not cell.affine and cell.coordinates:
        raise UnsupportedEmbeddingMap(
            "A curved map does not have an exact affine simplex decomposition."
        )
    if cell.dimension == 1:
        if len(cell.corner_images) != 2:
            raise UnsupportedEmbeddingMap(
                "An interval map requires two exact endpoint images."
            )
        return ((cell.corner_images[0], cell.corner_images[1]),)
    if cell.dimension == 2:
        return tuple(
            tuple(cell.corner_images[index] for index in triangle)
            for triangle in _polygon_triangles(cell)
        )
    if cell.dimension == 3:
        return _volume_tetrahedra(cell)
    raise UnsupportedEmbeddingMap(
        "Global embedding supports cell dimensions one through three."
    )


def _point_shadow(point: Point3, /) -> tuple[float, float, float] | None:
    if not all(isinstance(value, Fraction) for value in point):
        return None
    try:
        shadow = (float(point[0]), float(point[1]), float(point[2]))
    except OverflowError:
        return None
    return shadow if all(isfinite(value) for value in shadow) else None


def _orientation_sign(
    points: tuple[Point3, ...],
    shadows: tuple[tuple[float, float, float] | None, ...],
    /,
) -> int:
    """Return the exact sign of `determinant3`, deciding it in binary64 if safe.

    Correctly rounded rational corners keep the binary64 triple product within
    a few tens of unit roundoffs of its permanent; a shadow beyond ``1e-9``
    times that permanent therefore has the exact sign.
    """
    first, second, third, fourth = shadows[0], shadows[1], shadows[2], shadows[3]
    if first is not None and second is not None and third is not None:
        if fourth is not None:
            u = [right - left for left, right in zip(first, second, strict=True)]
            v = [right - left for left, right in zip(first, third, strict=True)]
            w = [right - left for left, right in zip(first, fourth, strict=True)]
            su = [
                abs(left) + abs(right) for left, right in zip(first, second, strict=True)
            ]
            sv = [
                abs(left) + abs(right) for left, right in zip(first, third, strict=True)
            ]
            sw = [
                abs(left) + abs(right) for left, right in zip(first, fourth, strict=True)
            ]
            value = (
                (u[1] * v[2] - u[2] * v[1]) * w[0]
                + (u[2] * v[0] - u[0] * v[2]) * w[1]
                + (u[0] * v[1] - u[1] * v[0]) * w[2]
            )
            bound = (
                1e-9
                * (
                    (su[1] * sv[2] + su[2] * sv[1]) * sw[0]
                    + (su[2] * sv[0] + su[0] * sv[2]) * sw[1]
                    + (su[0] * sv[1] + su[1] * sv[0]) * sw[2]
                )
                + 1e-300
            )
            if isfinite(value) and isfinite(bound):
                if value > bound:
                    return 1
                if value < -bound:
                    return -1
    return _sign(determinant3(points[0], points[1], points[2], points[3]))


def _plane_side_shared_contacts(
    first: tuple[tuple[ExactScalar, ...], ...],
    second: tuple[tuple[ExactScalar, ...], ...],
    dimension: int,
    ambient: int,
    /,
) -> tuple[tuple[ExactScalar, ...], ...] | None:
    """Return the exact contact of two spatial triangles meeting only at shared corners.

    If every corner of one triangle that is not a corner of the other lies
    strictly on one side of the other's plane, that triangle meets the plane
    exactly in the hull of the shared corners, which lies in both triangles. The
    contact is then that hull, whose vertices are the shared corners. Returns
    ``None`` when this exact orientation test does not apply.
    """
    if dimension != 2 or ambient != 3 or len(first) != 3 or len(second) != 3:
        return None
    left = tuple(_point3(point) for point in first)
    right = tuple(_point3(point) for point in second)
    shared = tuple(point for point in left if point in right)
    if (
        len(shared) == 3
        or not _distinct_triangle_corners(left)
        or not _distinct_triangle_corners(right)
    ):
        return None
    left_shadow = tuple(_point_shadow(point) for point in left)
    right_shadow = tuple(_point_shadow(point) for point in right)
    for plane, plane_shadow, other, other_shadow in (
        (left, left_shadow, right, right_shadow),
        (right, right_shadow, left, left_shadow),
    ):
        sides = {
            _orientation_sign((*plane, point), (*plane_shadow, shadow))
            for point, shadow in zip(other, other_shadow, strict=True)
            if point not in shared
        }
        # A nonzero side proves the plane triangle nondegenerate; the other
        # triangle must be too, as the full contact route requires.
        if (
            len(sides) == 1
            and 0 not in sides
            and any(
                _orientation_sign((*other, point), (*other_shadow, shadow))
                for point, shadow in zip(plane, plane_shadow, strict=True)
            )
        ):
            return shared
    return None


def _distinct_triangle_corners(points: tuple[Point3, ...], /) -> bool:
    return points[0] != points[1] and points[0] != points[2] and points[1] != points[2]


def _piece_contacts(
    first: tuple[tuple[ExactScalar, ...], ...],
    second: tuple[tuple[ExactScalar, ...], ...],
    dimension: int,
    ambient: int,
    /,
) -> tuple[tuple[ExactScalar, ...], ...]:
    if dimension == 1:
        if len(first) != 2 or len(second) != 2:
            raise UnsupportedEmbeddingMap(
                "Exact segment contact requires two endpoints per cell."
            )
        first_start, first_end = first
        second_start, second_end = second
        if ambient == 2:
            first_start2, first_end2 = _point2(first_start), _point2(first_end)
            second_start2, second_end2 = _point2(second_start), _point2(second_end)
            return segment_contact_points3(
                (first_start2[0], first_start2[1], Fraction(0)),
                (first_end2[0], first_end2[1], Fraction(0)),
                (second_start2[0], second_start2[1], Fraction(0)),
                (second_end2[0], second_end2[1], Fraction(0)),
            )
        if ambient == 3:
            return segment_contact_points3(
                _point3(first_start),
                _point3(first_end),
                _point3(second_start),
                _point3(second_end),
            )
        raise ValueError(
            "Exact segment contacts require an ambient dimension of two or three."
        )
    if dimension == 2 and ambient == 2:
        return triangle_contact_points2(_triangle2(first), _triangle2(second))
    if dimension == 2 and ambient == 3:
        return triangle_contact_points3(_triangle3(first), _triangle3(second))
    if dimension == 3 and ambient == 3:
        return tetrahedron_contact_points(_tetrahedron3(first), _tetrahedron3(second))
    raise ValueError("Exact cell contact route is unavailable for these dimensions.")


def _junction_ids(mesh: CellMesh, values: ArrayLike | None, /) -> tuple[int, ...]:
    if values is None:
        return ()
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise TypeError("junction_vertices must be a one-dimensional integer array.")
    if raw.size == 0:
        return ()
    if raw.dtype.kind not in "iu":
        raise TypeError("junction_vertices must contain integer IDs.")
    requested = tuple(int(value) for value in raw.tolist())
    if any(value < 0 for value in requested):
        raise ValueError("junction vertex IDs must be nonnegative.")
    if len(set(requested)) != len(requested):
        raise ValueError("junction_vertices must contain unique global IDs.")
    present = set(
        int(value) for value in np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    )
    if not set(requested) <= present:
        raise ValueError("junction_vertices must name current mesh vertices.")
    return tuple(sorted(requested))


def _periodic_input(
    mesh: CellMesh, periodic: PeriodicMeshTopology | None, /
) -> PeriodicMeshTopology | None:
    current = mesh.periodic_topology
    if periodic is not None and not isinstance(periodic, PeriodicMeshTopology):
        raise TypeError("periodic must be PeriodicMeshTopology or None.")
    selected = current if periodic is None else periodic
    if selected is not current:
        if current is None or selected is None:
            raise ValueError(
                "periodic must be the quotient descriptor bound to this mesh."
            )
    if selected is not None:
        selected.require_lifted(mesh.topology, mesh.topology_id, mesh.blocks)
        selected.require_coordinates(mesh.coordinates)
    return selected


@dataclass(frozen=True, slots=True)
class _RootChart:
    source_geometry_id: str
    source_topology_id: str
    source_cell_id: int
    source_cell_kind: str
    arguments: tuple[Expression, ...]
    coordinates: tuple[Expression, ...]
    reference_cell: EmbeddingCell
    chart_cell: EmbeddingCell | None
    injective: bool
    # Root-cell vertex IDs in root reference order, when the restriction
    # source declares the parent cell's complete vertex support.
    source_vertex_ids: tuple[int, ...] | None = None


def _reference_domain(kind: str) -> BernsteinDomain | None:
    if kind in ("interval", "triangle", "tetrahedron") or kind.startswith("simplex:"):
        return "simplex"
    if kind == "prism":
        return "prism"
    if kind in ("quadrilateral", "hexahedron") or kind.startswith("tensor:"):
        return "box"
    return None


def _exact_reference_vertices(kind: str) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(Fraction(float(value)) for value in point)
        for point in reference_cell_topology(kind).vertices
    )


def _full_column_rank(matrix: tuple[tuple[ExactScalar, ...], ...], /) -> bool:
    if not matrix or not matrix[0]:
        return False
    rows = [list(row) for row in matrix]
    columns = len(rows[0])
    if any(len(row) != columns for row in rows):
        return False
    pivot_row = 0
    for column in range(columns):
        selected = next(
            (row for row in range(pivot_row, len(rows)) if rows[row][column] != 0),
            None,
        )
        if selected is None:
            continue
        rows[pivot_row], rows[selected] = rows[selected], rows[pivot_row]
        pivot = rows[pivot_row][column]
        for row in range(pivot_row + 1, len(rows)):
            if rows[row][column] == 0:
                continue
            ratio = rows[row][column] / pivot
            for index in range(column, columns):
                rows[row][index] -= ratio * rows[pivot_row][index]
        pivot_row += 1
        if pivot_row == len(rows):
            break
    return pivot_row == columns


def _standard_simplex_corners(dimension: int, /) -> tuple[tuple[Fraction, ...], ...]:
    return ((Fraction(0),) * dimension,) + tuple(
        tuple(Fraction(axis == index) for axis in range(dimension))
        for index in range(dimension)
    )


def _image_bounds(
    expression: Expression, domain: BernsteinDomain, dimension: int, /
) -> tuple[float, float]:
    if domain == "simplex":
        bounds = restricted_polynomial_bounds(
            expression, _standard_simplex_corners(dimension)
        )
        if all(isfinite(value) for value in bounds):
            return bounds
    return polynomial_bounds(expression, domain, dimension)


def _root_reference_cell(
    kind: str, coordinates: tuple[Expression, ...], global_id: int, /
) -> EmbeddingCell | None:
    domain = _reference_domain(kind)
    topology = reference_cell_topology(kind)
    if domain is None or topology.dimension < 1:
        return None
    references = _exact_reference_vertices(kind)
    if any(
        len(expression) > 0
        and any(len(index) != topology.dimension for index in expression)
        for expression in coordinates
        if not isinstance(expression, RationalPolynomial)
    ):
        return None
    try:
        corners = tuple(
            tuple(evaluate_expression(expression, point) for expression in coordinates)
            for point in references
        )
        bounds = tuple(
            _image_bounds(expression, domain, topology.dimension)
            for expression in coordinates
        )
    except (ValueError, ZeroDivisionError):
        return None
    return EmbeddingCell(
        global_id,
        "root-reference",
        0,
        kind,
        topology.dimension,
        domain,
        tuple(range(len(references))),
        tuple(range(len(references))),
        references,
        coordinates,
        corners,
        None,
        None,
        tuple(value[0] for value in bounds),
        tuple(value[1] for value in bounds),
        tuple(
            tuple(int(index) for index in face)
            for face in topology.entities[topology.dimension - 1]
        ),
    )


def _root_map_injective(cell: EmbeddingCell, /) -> bool:
    dimension = cell.dimension
    try:
        affine = affine_map(cell.coordinates, dimension)
    except (ValueError, ZeroDivisionError):
        affine = None
    if affine is not None and _full_column_rank(affine[1]):
        return True
    try:
        return prove_mapped_cell_injective(cell) is not None
    except (ValueError, ZeroDivisionError):
        return False


def _affine_chart_cell(
    cell: EmbeddingCell, arguments: tuple[Expression, ...], /
) -> EmbeddingCell | None:
    try:
        affine = affine_map(arguments, cell.dimension)
    except (ValueError, ZeroDivisionError):
        return None
    if affine is None:
        return None
    try:
        corners = tuple(
            tuple(evaluate_expression(expression, point) for expression in arguments)
            for point in cell.reference_vertices
        )
        proof_arguments = tuple(
            _proof_polynomial(cell, expression) for expression in arguments
        )
        if len(proof_arguments) != len(arguments) or any(
            expression is None for expression in proof_arguments
        ):
            return None
        bounds = tuple(
            _image_bounds(expression, cell.proof_domain, cell.dimension)
            for expression in proof_arguments
            if expression is not None
        )
    except (ValueError, ZeroDivisionError):
        return None
    return EmbeddingCell(
        cell.global_id,
        cell.block_name,
        cell.local_index,
        cell.kind,
        cell.dimension,
        cell.domain,
        cell.vertex_indices,
        cell.vertex_ids,
        cell.reference_vertices,
        arguments,
        corners,
        affine[0],
        affine[1],
        tuple(value[0] for value in bounds),
        tuple(value[1] for value in bounds),
        cell.facet_routes,
    )


def _simplex_edge_off_chord(
    arguments: tuple[Expression, ...],
    references: tuple[tuple[Fraction, ...], ...],
    corners: tuple[tuple[ExactScalar, ...], ...],
    /,
) -> bool:
    """Whether a spatial simplex chart maps an edge midpoint off its corner chord.

    Such an edge image is not the straight corner segment, so neither face
    through it has its corner polygon as image and the chart has no
    planar-faced representation. Only exact rational images decide; any other
    chart is left to the per-face proofs.
    """
    if any(type(value) is not Fraction for corner in corners for value in corner):
        return False
    for first in range(len(references)):
        for second in range(first + 1, len(references)):
            midpoint = tuple(
                (left + right) / 2
                for left, right in zip(references[first], references[second], strict=True)
            )
            image = tuple(
                evaluate_expression(expression, midpoint) for expression in arguments
            )
            if any(type(value) is not Fraction for value in image):
                return False
            chord = tuple(
                end - start
                for start, end in zip(corners[first], corners[second], strict=True)
            )
            offset = tuple(
                value - start for start, value in zip(corners[first], image, strict=True)
            )
            if (
                chord[1] * offset[2] != chord[2] * offset[1]
                or chord[2] * offset[0] != chord[0] * offset[2]
                or chord[0] * offset[1] != chord[1] * offset[0]
            ):
                return True
    return False


def _planar_faced_chart_cell(
    cell: EmbeddingCell,
    arguments: tuple[Expression, ...],
    /,
    *,
    physical_map_injective: bool = False,
) -> EmbeddingCell | None:
    """Represent a non-affine restriction chart by its exact planar-faced image.

    An injective chart whose every face trace is exactly its planar injective
    corner polygon maps the closed reference cell onto the solid bounded by those
    polygons. The chart image is therefore the vertex-defined polytope with the
    chart corner images and the reference face loops, which the exact star
    decomposition then tiles for contact comparison in root coordinates.
    """
    if (
        cell.dimension != 3
        or cell.pyramid_normalizations is not None
        or not cell.facet_routes
        or len(arguments) != 3
        or any(not isinstance(expression, dict) for expression in arguments)
    ):
        return None
    try:
        corners = (
            cell.corner_images
            if arguments is cell.coordinates
            else tuple(
                tuple(evaluate_expression(expression, point) for expression in arguments)
                for point in cell.reference_vertices
            )
        )
        if cell.domain == "simplex" and _simplex_edge_off_chord(
            arguments, cell.reference_vertices, corners
        ):
            return None
        # This inexpensive exact rejection does not replace the whole-map
        # injectivity and face-trace image proofs below.
        for face in cell.facet_routes:
            _face_plane(tuple(_point3(corners[index]) for index in face))
        if arguments is cell.coordinates:
            # The physical chart's Bernstein image bounds are already prepared.
            image_lower, image_upper = cell.image_lower, cell.image_upper
        else:
            bounds = tuple(
                polynomial_bounds(
                    expression, cast(BernsteinDomain, cell.domain), cell.dimension
                )
                for expression in arguments
            )
            image_lower = tuple(value[0] for value in bounds)
            image_upper = tuple(value[1] for value in bounds)
        chart = EmbeddingCell(
            cell.global_id,
            cell.block_name,
            cell.local_index,
            cell.kind,
            cell.dimension,
            cell.domain,
            cell.vertex_indices,
            cell.vertex_ids,
            cell.reference_vertices,
            arguments,
            corners,
            None,
            None,
            image_lower,
            image_upper,
            cell.facet_routes,
        )
        if not (physical_map_injective and arguments is cell.coordinates) and (
            prove_mapped_cell_injective(chart) is None
        ):
            return None
        for face in cell.facet_routes:
            if (
                _face_trace_image_evidence(
                    chart,
                    tuple(cell.vertex_ids[index] for index in face),
                    tuple(_point3(corners[index]) for index in face),
                )
                is None
            ):
                return None
    except (TypeError, ValueError, ZeroDivisionError, UnsupportedEmbeddingMap):
        return None
    return replace(chart, coordinate_expressions=())


def _inverse_affine_arguments(
    arguments: tuple[Expression, ...], dimension: int, /
) -> tuple[Expression, ...] | None:
    affine = affine_map(arguments, dimension)
    if affine is None:
        return None
    offset, matrix = affine
    if (
        len(offset) != dimension
        or len(matrix) != dimension
        or any(len(row) != dimension for row in matrix)
        or not _full_column_rank(matrix)
    ):
        return None
    augmented = [
        list(row) + [Fraction(int(row_index == column)) for column in range(dimension)]
        for row_index, row in enumerate(matrix)
    ]
    for column in range(dimension):
        selected = next(
            (row for row in range(column, dimension) if augmented[row][column] != 0),
            None,
        )
        if selected is None:
            return None
        augmented[column], augmented[selected] = (
            augmented[selected],
            augmented[column],
        )
        pivot = augmented[column][column]
        augmented[column] = [value / pivot for value in augmented[column]]
        for row in range(dimension):
            if row == column or augmented[row][column] == 0:
                continue
            factor = augmented[row][column]
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(
                    augmented[row], augmented[column], strict=True
                )
            ]
    inverse = tuple(tuple(row[dimension:]) for row in augmented)
    zero = (0,) * dimension
    result = []
    for row in range(dimension):
        value: Expression = {
            zero: -sum(
                (inverse[row][column] * offset[column] for column in range(dimension)),
                Fraction(0),
            )
        }
        for column in range(dimension):
            coefficient = inverse[row][column]
            if coefficient:
                exponent = tuple(int(index == column) for index in range(dimension))
                value = add(value, {exponent: coefficient})
        result.append(value)
    return tuple(result)


def _block_root_chart_rows(
    cell_kind: str,
    cell_count: int,
    element: object,
    witness: ReferenceCellMapWitnesses | None,
    parent_cell_ids: np.ndarray,
    /,
) -> tuple[tuple[int, int, str, tuple[Expression, ...]], ...]:
    """Return ``(row, root cell ID, root kind, chart)`` for one block's cells.

    Charts come from the restriction witness; a per-cell restricted element
    without a witness carries its own exact root charts.
    """
    if witness is None:
        if not isinstance(element, PerCellRestrictedCellGeometryElement):
            return ()
        try:
            return tuple(
                (
                    row,
                    int(element.source_cell_ids[row]),
                    element.source_element.cell_kind,
                    tuple(element.chart_arguments(row)),
                )
                for row in range(cell_count)
            )
        except (IndexError, TypeError, ValueError):
            return ()
    try:
        validate_reference_cell_map_witnesses(witness)
        maps = nested_cell_reference_maps(witness)
    except (TypeError, ValueError, ZeroDivisionError):
        return ()
    if (
        witness.target_cell_kind != cell_kind
        or not np.array_equal(
            np.asarray(witness.target_cell_ids, dtype=np.int64),
            np.arange(cell_count, dtype=np.int64),
        )
        or not np.array_equal(
            np.asarray(witness.source_cell_ids, dtype=np.int64), parent_cell_ids
        )
    ):
        return ()
    maps_by_target = {value.target_cell_id: value for value in maps}
    rows: list[tuple[int, int, str, tuple[Expression, ...]]] = []
    for row in range(cell_count):
        chart = maps_by_target.get(row)
        if (
            chart is None
            or chart.source_cell_id != int(parent_cell_ids[row])
            or chart.arguments is None
        ):
            continue
        arguments = cast(tuple[Expression, ...], tuple(chart.arguments))
        if isinstance(element, PerCellRestrictedCellGeometryElement):
            try:
                element_arguments = element.chart_arguments(row)
            except (IndexError, TypeError, ValueError):
                continue
            # A witness into the root cell's own (possibly curved) reference
            # may differ from the element's flattened chart. An invertible
            # affine witness is still authoritative: the root map is then
            # recovered as the cell map composed with its inverse.
            if (
                len(arguments) != len(element_arguments)
                or not all(
                    expression_equal(first, second)
                    for first, second in zip(arguments, element_arguments, strict=True)
                )
            ) and _inverse_affine_arguments(arguments, len(arguments)) is None:
                continue
        rows.append((row, chart.source_cell_id, chart.source_cell_kind, arguments))
    return tuple(rows)


def _retained_root_charts(
    mesh: CellMesh, geometry: CellGeometrySpec, cells: tuple[EmbeddingCell, ...], /
) -> tuple[_RootChart | None, ...]:
    """Revalidate source-cell charts and their exact physical compositions."""
    source = geometry.restriction_source
    if source is None:
        return tuple(None for _ in cells)
    try:
        elements, routes, _ = geometry.resolve(mesh)
    except (ValueError, TypeError, IndexError):
        return tuple(None for _ in cells)
    coefficient_bank: CoordinateSourceBank | None = None
    chart_witnesses = dict(
        zip(source.block_names, source.parent_reference_maps, strict=True)
    )
    parent_ids = dict(
        zip(
            source.block_names,
            (np.asarray(value, dtype=np.int64) for value in source.parent_cell_ids),
            strict=True,
        )
    )
    parent_vertices = dict(zip(source.block_names, source.parent_vertex_ids, strict=True))
    cells_by_row = {
        (cell.block_name, cell.local_index): index for index, cell in enumerate(cells)
    }
    result: list[_RootChart | None] = [None] * len(cells)
    root_proofs: dict[tuple[int, str], tuple[tuple[Expression, ...], bool]] = {}
    for block, element, block_route in zip(mesh.blocks, elements, routes, strict=True):
        row_charts = _block_root_chart_rows(
            block.cell_kind,
            block.cell_count,
            element,
            chart_witnesses.get(block.name),
            parent_ids[block.name],
        )
        for row, source_cell_id, source_cell_kind, arguments in row_charts:
            cell_index = cells_by_row.get((block.name, row))
            if (
                cell_index is None
                or int(block.global_ids[row]) != cells[cell_index].global_id
            ):
                continue
            cell = cells[cell_index]
            inverse = _inverse_affine_arguments(arguments, cell.dimension)
            try:
                element_arguments = (
                    tuple(element.chart_arguments(row))
                    if isinstance(element, PerCellRestrictedCellGeometryElement)
                    else None
                )
                same_element_chart = (
                    element_arguments is not None
                    and len(element_arguments) == len(arguments)
                    and all(
                        expression_equal(first, second)
                        for first, second in zip(
                            element_arguments, arguments, strict=True
                        )
                    )
                )
                if (
                    isinstance(element, PerCellRestrictedCellGeometryElement)
                    and same_element_chart
                ):
                    if coefficient_bank is None:
                        coefficient_bank = tuple(geometry.source_coordinates())
                    root_coordinates = _cell_expressions(
                        element.source_element,
                        tuple(
                            coefficient_bank[int(index)]
                            for index in np.asarray(block_route, dtype=np.int64)[row]
                        ),
                        row,
                    )
                elif inverse is not None:
                    root_coordinates = tuple(
                        compose_expression(expression, inverse)
                        for expression in cell.coordinates
                    )
                else:
                    continue
                composed = tuple(
                    compose_expression(expression, arguments)
                    for expression in root_coordinates
                )
                if len(composed) != len(cell.coordinates) or not all(
                    expression_equal(first, second)
                    for first, second in zip(cell.coordinates, composed, strict=True)
                ):
                    continue
            except (TypeError, ValueError, ZeroDivisionError, UnsupportedEmbeddingMap):
                continue
            root_cell = _root_reference_cell(
                source_cell_kind, root_coordinates, source_cell_id
            )
            if root_cell is None:
                continue
            root_key = (source_cell_id, source_cell_kind)
            cached = root_proofs.get(root_key)
            if (
                cached is not None
                and len(cached[0]) == len(root_coordinates)
                and all(
                    expression_equal(first, second)
                    for first, second in zip(cached[0], root_coordinates, strict=True)
                )
            ):
                root_injective = cached[1]
            else:
                root_injective = _root_map_injective(root_cell)
                root_proofs[root_key] = (root_coordinates, root_injective)
            root_vertex_ids = tuple(
                int(value)
                for value in np.asarray(parent_vertices[block.name], dtype=np.int64)[
                    row
                ].tolist()
            )
            result[cell_index] = _RootChart(
                source.source_geometry_id,
                source.source_topology_id,
                source_cell_id,
                source_cell_kind,
                arguments,
                root_coordinates,
                root_cell,
                _affine_chart_cell(cell, arguments)
                if inverse is not None
                else _planar_faced_chart_cell(cell, arguments),
                root_injective,
                root_vertex_ids
                if len(root_vertex_ids) == len(root_cell.reference_vertices)
                and min(root_vertex_ids) >= 0
                else None,
            )
    return tuple(result)


def _proof_polynomial(
    cell: EmbeddingCell,
    expression: Expression,
    /,
) -> Expression | None:
    if cell.pyramid_normalizations is None:
        return None if cell.kind == "pyramid" else expression
    arguments = cell.pyramid_reference_arguments
    if (
        arguments is None
        or len(arguments) != 3
        or any(
            normalization.apex_trace is None or normalization.apex_value is None
            for normalization in cell.pyramid_normalizations
        )
        or not all(
            expression_equal(actual, expected)
            for actual, expected in zip(
                arguments,
                pyramid_reference_to_box_arguments(),
                strict=True,
            )
        )
    ):
        return None
    normalization = normalize_pyramid_reference_expression(expression)
    if normalization.apex_trace is None or normalization.apex_value is None:
        return None
    return normalization.expression
