#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact oriented-boundary and shell-degree proofs for volume-cell maps."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, pairwise
from math import lcm
from typing import assert_never, cast, Literal

import numpy as np

from .._bvh import bvh_overlap_pairs_host, prepare_bvh
from .._fingerprint import canonical_fingerprint
from ..discretization._cell_complex import (
    IntervalConnectivity,
    PolygonalConnectivity,
    PolyhedralConnectivity,
    TetrahedralConnectivity,
)
from ..discretization._cell_mesh import CellMesh, SimplicialConnectivity
from ..discretization._coordinate_enclosure import (
    affine_map,
    bernstein_coefficients,
    compose_expression,
    constant,
    derivative,
    evaluate_expression,
    linear_combinations,
    polynomial_bounds,
    scale,
    subtract,
)
from ..discretization._exact_algebraic_geometry import (
    exact_sum,
    ExactScalar,
    RadicalElement,
)
from ..discretization._hexahedral import HexahedralConnectivity
from ..discretization._reference_cell import reference_cell_topology
from ._batch_boundary_traces import (
    batch_simplex_face_equal,
    IntegerPrograms,
    quadratic_face_class,
    QuadraticBanks,
    SimplexMaps,
)
from ._embedding_cells import EmbeddingCell
from ._exact_polyhedral_geometry import (
    _cross3,
    _dot3,
    _sign,
    _sub3,
    determinant3,
    Point3,
    point_in_triangle3,
    point_on_segment3,
    triangle_contact_points3,
)
from ._integer_triangle_contact import (
    contact_at_point,
    contact_on_segment,
    integer_triangle,
    integer_triangle_contacts,
    IntegerTriangle,
)
from ._mapped_embedding import (
    _determinant,
    _strict_positive_controls,
    prove_mapped_cell_injective,
)
from ._planar_chain_embedding import polytope_face_routes
from ._restricted_embedding import (
    _trace_arguments,
    rational_simplex_trace_values,
    restriction_trace_equal,
    TracePointValues,
)


type BoundaryStatus = Literal["certified", "violated", "unresolved"]

# Trace lattice points one boundary proof retains (three exact scalars each).
_TRACE_VALUE_POINTS = 1 << 17
# At most this many per-cell banks, plus the current 256-facet group.
_QUADRATIC_BANKS = 30000


@dataclass(frozen=True, slots=True)
class BoundaryFinding:
    check: str
    entity_ids: tuple[int, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class BoundaryTriangle:
    parent_face: int
    facet_id: int
    vertex_ids: tuple[int, int, int]
    points: tuple[Point3, Point3, Point3]
    shell: int = -1


@dataclass(frozen=True, slots=True)
class BoundaryFace:
    facet_id: int
    vertex_ids: tuple[int, ...]
    points: tuple[Point3, ...]
    triangles: tuple[BoundaryTriangle, ...]
    map_evidence: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OrientedBoundary:
    status: BoundaryStatus
    faces: tuple[BoundaryFace, ...]
    triangles: tuple[BoundaryTriangle, ...]
    shell_face_indices: tuple[tuple[int, ...], ...]
    shell_signed_measures: tuple[ExactScalar, ...]
    shell_degrees: tuple[int, ...]
    boundary_degree_one: bool
    findings: tuple[BoundaryFinding, ...]
    # One connected volume complex whose exterior facets form one closed
    # manifold shell with canceling, exactly equal interior traces; it states
    # nothing about whether the exterior images are embedded.
    single_shell_topology: bool = False
    # Rows of the cells that own an exterior facet.
    exterior_cells: tuple[int, ...] = ()


def _loop_relation(first: tuple[int, ...], second: tuple[int, ...]) -> int | None:
    if len(first) != len(second) or set(first) != set(second):
        return None
    count = len(first)
    for shift in range(count):
        if second == first[shift:] + first[:shift]:
            return 1
    reversed_first = tuple(reversed(first))
    for shift in range(count):
        if second == reversed_first[shift:] + reversed_first[:shift]:
            return -1
    return None


def _native_face_routes(
    loops: Sequence[tuple[tuple[ExactScalar, ...], ...]], /
) -> list[tuple[tuple[int, int, int], ...] | None]:
    """`triangulate_planar_polygon` of rational face loops by the native proof.

    Each entry is the identical triangulation, or ``None`` when meshcore is
    unavailable, a coordinate is not rational or the native proof refuses
    the loop (the rational proof then states the refusal).
    """
    from .._meshcore import (
        common_denominator_rows,
        face_triangulation,
        meshcore_available,
    )

    routes: list[tuple[tuple[int, int, int], ...] | None] = [None for _ in loops]
    if not loops or not meshcore_available():
        return routes
    rows: list[int] = []
    offsets = [0]
    integers: list[int] = []
    for row, loop in enumerate(loops):
        integer_rows = common_denominator_rows(loop)
        if integer_rows is None:
            continue
        rows.append(row)
        integers.extend(integer_rows[0])
        offsets.append(offsets[-1] + len(loop))
    if not rows:
        return routes
    codes, triangle_offsets, triangles = face_triangulation(
        np.asarray(offsets, dtype=np.int64), integers
    )
    for local, row in enumerate(rows):
        if codes[local]:
            continue
        block = triangles[triangle_offsets[local] : triangle_offsets[local + 1]].tolist()
        routes[row] = tuple((first, second, third) for first, second, third in block)
    return routes


def _canonical_face_triangles(
    facet_id: int,
    vertex_ids: tuple[int, ...],
    points: tuple[Point3, ...],
    /,
    *,
    vertex_defined: bool = False,
    routes: tuple[tuple[int, int, int], ...] | None = None,
) -> tuple[BoundaryTriangle, ...]:
    """Oriented triangles of one exterior face.

    ``routes``, for a vertex-defined face, is its `triangulate_planar_polygon`
    triangulation already proved by `_native_face_routes`.
    """
    if len(points) != len(vertex_ids):
        raise ValueError("Boundary face points must align with their vertex identities.")
    if len(vertex_ids) == 3:
        return (
            BoundaryTriangle(
                -1,
                facet_id,
                (vertex_ids[0], vertex_ids[1], vertex_ids[2]),
                (points[0], points[1], points[2]),
            ),
        )
    if vertex_defined:
        # A vertex-defined polyhedral face is the exact triangles of its loop:
        # the ear triangulation of a planar loop (which may carry collinear
        # vertices; ``routes`` when `_native_face_routes` proved it), else the
        # fan from its exact vertex average, which takes the synthetic vertex
        # identifier -2 - facet_id (vertex identifiers are nonnegative).
        planar_routes = routes if routes is not None else polytope_face_routes(points)
        if planar_routes is None:
            if facet_id < 0 or min(vertex_ids) < 0:
                raise ValueError(
                    "A fan face requires nonnegative facet and vertex identifiers."
                )
            center_id = -2 - facet_id
            count = len(vertex_ids)
            center: Point3 = (
                sum((point[0] for point in points), Fraction(0)) / count,
                sum((point[1] for point in points), Fraction(0)) / count,
                sum((point[2] for point in points), Fraction(0)) / count,
            )
            return tuple(
                BoundaryTriangle(
                    -1,
                    facet_id,
                    (center_id, vertex_ids[index], vertex_ids[(index + 1) % count]),
                    (center, points[index], points[(index + 1) % count]),
                )
                for index in range(count)
            )
        routes = planar_routes
    elif len(vertex_ids) != 4:
        raise ValueError(
            "Exact affine boundary route supports triangular and quadrilateral facets."
        )
    else:
        first_diagonal = tuple(sorted((vertex_ids[0], vertex_ids[2])))
        second_diagonal = tuple(sorted((vertex_ids[1], vertex_ids[3])))
        routes = (
            ((0, 1, 2), (0, 2, 3))
            if first_diagonal <= second_diagonal
            else ((0, 1, 3), (1, 2, 3))
        )
    return tuple(
        BoundaryTriangle(
            -1,
            facet_id,
            (vertex_ids[route[0]], vertex_ids[route[1]], vertex_ids[route[2]]),
            (points[route[0]], points[route[1]], points[route[2]]),
        )
        for route in routes
    )


def _connectivity_face_rows(mesh: CellMesh) -> tuple[tuple[int, ...], ...]:
    match mesh.connectivity:
        case TetrahedralConnectivity() | HexahedralConnectivity() as connectivity:
            return tuple(
                tuple(int(value) for value in row)
                for row in np.asarray(connectivity.faces)
            )
        case SimplicialConnectivity() as connectivity:
            if len(connectivity.entities) <= 2:
                raise ValueError(
                    "Mesh connectivity does not retain canonical facet rows."
                )
            return tuple(
                tuple(int(value) for value in row)
                for row in np.asarray(connectivity.entities[2])
            )
        case PolyhedralConnectivity() as connectivity:
            offsets_ = np.asarray(connectivity.face_vertex_offsets, dtype=np.int64)
            values_ = np.asarray(connectivity.face_vertex_values, dtype=np.int64)
            return tuple(
                tuple(int(value) for value in values_[start:stop])
                for start, stop in pairwise(offsets_)
            )
        case IntervalConnectivity() | PolygonalConnectivity():
            raise ValueError("Mesh connectivity does not retain canonical facet rows.")
        case unreachable:
            assert_never(unreachable)


def _facet_identity_map(mesh: CellMesh) -> dict[frozenset[int], int]:
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    rows = _connectivity_face_rows(mesh)
    face_ids = np.asarray(mesh.topology.entity_sets[2].entity_ids, dtype=np.int64)
    if len(rows) != face_ids.size:
        raise ValueError(
            "Canonical facet rows do not align with their declared identities."
        )
    return {
        frozenset(int(vertex_ids[index]) for index in row): int(identifier)
        for row, identifier in zip(rows, face_ids, strict=True)
    }


def _cell_facets(cell: EmbeddingCell) -> tuple[tuple[int, ...], ...]:
    if cell.dimension != 3:
        raise ValueError("Boundary-degree cells must have topological dimension three.")
    if cell.kind == "polyhedron":
        return cell.facet_routes
    return reference_cell_topology(cell.kind).entities[2]


def _shell_components(
    faces: tuple[BoundaryFace, ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, int], ...]]:
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for face_index, face in enumerate(faces):
        closed_loop = (*face.vertex_ids[1:], face.vertex_ids[0])
        for left, right in zip(face.vertex_ids, closed_loop, strict=True):
            edge = (left, right) if left < right else (right, left)
            edge_faces[edge].append(face_index)
    bad = tuple(
        sorted(edge for edge, incident in edge_faces.items() if len(incident) != 2)
    )
    if bad:
        return (), bad
    adjacency: list[set[int]] = [set() for _ in faces]
    for incident in edge_faces.values():
        first, second = incident
        adjacency[first].add(second)
        adjacency[second].add(first)
    labels = [-1] * len(faces)
    components: list[tuple[int, ...]] = []
    for root in range(len(faces)):
        if labels[root] >= 0:
            continue
        label = len(components)
        queue = deque((root,))
        labels[root] = label
        component = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in adjacency[current]:
                if labels[neighbor] < 0:
                    labels[neighbor] = label
                    queue.append(neighbor)
        components.append(tuple(sorted(component)))
    return tuple(components), ()


def _face_cone_volume6(face: BoundaryFace, /) -> ExactScalar:
    """Six times the signed volume of the cone of a face's triangles at the origin."""
    values = [
        value
        for triangle in face.triangles
        for point in triangle.points
        for value in point
    ]
    rational = [value for value in values if isinstance(value, Fraction)]
    if len(rational) != len(values):
        origin: Point3 = (Fraction(0), Fraction(0), Fraction(0))
        return exact_sum(
            determinant3(origin, *triangle.points) for triangle in face.triangles
        )
    # Integer coordinates D x over the face's common denominator D, nine per
    # triangle.
    denominator = lcm(*(value.denominator for value in rational))
    integers = [
        value.numerator * (denominator // value.denominator) for value in rational
    ]
    total = 0
    for start in range(0, len(integers), 9):
        ax, ay, az, bx, by, bz, cx, cy, cz = integers[start : start + 9]
        total += (
            ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
        )
    return Fraction(total, denominator**3)


def _shell_measure(faces: tuple[BoundaryFace, ...], /) -> ExactScalar:
    return exact_sum(_face_cone_volume6(face) for face in faces) / 6


def _ray_winding(
    query: Point3,
    triangles: tuple[BoundaryTriangle, ...],
    /,
) -> tuple[int, bool]:
    """Return exact oriented ray winding with a finite generic-direction theorem."""
    if not triangles:
        return 0, True
    for exponent in range(8 * len(triangles) + 1):
        direction: Point3 = (
            Fraction(1),
            Fraction(exponent),
            Fraction(exponent * exponent + 1),
        )
        crossings = 0
        generic = True
        for triangle in triangles:
            first, second, third = triangle.points
            normal = _cross3(_sub3(second, first), _sub3(third, first))
            denominator = _dot3(normal, direction)
            if not denominator:
                generic = False
                break
            parameter = _dot3(normal, _sub3(first, query)) / denominator
            if parameter <= 0:
                continue
            hit_x, hit_y, hit_z = (
                query[axis] + parameter * direction[axis] for axis in range(3)
            )
            hit = (hit_x, hit_y, hit_z)
            if not point_in_triangle3(hit, triangle.points):
                continue
            if any(
                point_on_segment3(hit, triangle.points[left], triangle.points[right])
                for left, right in ((0, 1), (1, 2), (2, 0))
            ):
                generic = False
                break
            crossings += _sign(denominator)
        if generic:
            return crossings, True
    return 0, False


def _radial_face_evidence(
    face: BoundaryFace, cell: EmbeddingCell, center: Point3, /
) -> tuple[str, str] | None:
    arguments = _trace_arguments(cell, face.vertex_ids)
    if len(cell.coordinates) != 3 or len(face.points) != 3:
        return None
    if arguments is None:
        return None
    offsets = tuple(
        subtract(compose_expression(expression, arguments), constant(center[axis], 2))
        for axis, expression in enumerate(cell.coordinates)
    )
    polynomials = tuple(value for value in offsets if isinstance(value, dict))
    if len(polynomials) != 3:
        return None
    first, second, third = face.points
    normal = _cross3(_sub3(second, first), _sub3(third, first))
    if _dot3(normal, _sub3(first, center)) <= 0:
        return None
    # Both the chord and mapped trace remain strictly above this plane through
    # the center, so their pointwise linear homotopy avoids the center.
    hemisphere = _strict_positive_controls(
        linear_combinations(polynomials, (normal,))[0], "simplex", 2
    )
    if hemisphere is None:
        return None
    angular = _strict_positive_controls(
        _determinant(
            (
                polynomials,
                tuple(derivative(value, 0) for value in polynomials),
                tuple(derivative(value, 1) for value in polynomials),
            )
        ),
        "simplex",
        2,
    )
    return None if angular is None else (hemisphere, angular)


def prove_radial_boundary(
    boundary: OrientedBoundary, cells: tuple[EmbeddingCell, ...], /
) -> tuple[str, ...] | None:
    """Prove an embedded shell by degree-one radial projection of the actual traces.

    Every closed chart has a locally invertible radial projection with positive
    orientation. There are finitely many preimages of a ray, isolated even at
    seams and vertices by the local inverses on their incident charts. Each
    preimage has positive local degree: take an interior point of any incident
    chart arbitrarily near it and count preimages of a nearby regular value
    in an isolating neighborhood. Each contributes +1. The homotopy to the
    chord shell gives degree one, so all rays have precisely one preimage.
    """
    if not boundary.single_shell_topology or not boundary.faces:
        return None
    if any(len(face.vertex_ids) != 3 for face in boundary.faces):
        return None
    vertices = {
        identifier: point
        for face in boundary.faces
        for identifier, point in zip(face.vertex_ids, face.points, strict=True)
    }
    count = len(vertices)
    points = tuple(vertices.values())
    center: Point3 = (
        exact_sum(point[0] for point in points) / count,
        exact_sum(point[1] for point in points) / count,
        exact_sum(point[2] for point in points) / count,
    )
    exterior = {frozenset(face.vertex_ids) for face in boundary.faces}
    owner = {
        key: cell
        for row in boundary.exterior_cells
        for cell in (cells[row],)
        for face in _cell_facets(cell)
        if (key := frozenset(cell.vertex_ids[index] for index in face)) in exterior
    }
    values = [
        f"radial-center:{tuple(_exact_scalar_identity(value) for value in center)}",
    ]
    for face in boundary.faces:
        cell = owner.get(frozenset(face.vertex_ids))
        if cell is None:
            return None
        controls = _radial_face_evidence(face, cell, center)
        if controls is None:
            return None
        hemisphere, angular = controls
        values.append(
            f"radial-facet:{face.facet_id}:hemisphere:{hemisphere}:angular:{angular}"
        )
    winding, decided = _ray_winding(center, boundary.triangles)
    if not decided or winding != 1:
        return None
    return (*values, "radial-chord-winding:1")


def _edge(left: int, right: int, /) -> tuple[int, int]:
    return (left, right) if left < right else (right, left)


def _loop_has_edge(loop: tuple[int, ...], left: int, right: int, /) -> bool:
    return any(
        _edge(loop[index], loop[(index + 1) % len(loop)]) == _edge(left, right)
        for index in range(len(loop))
    )


def _face_trace_is_affine(cell: EmbeddingCell, vertex_ids: tuple[int, ...], /) -> bool:
    if len(vertex_ids) not in (3, 4):
        return False
    if cell.affine:
        try:
            points = tuple(
                cell.corner_images[cell.vertex_ids.index(identifier)]
                for identifier in vertex_ids
            )
            if any(len(point) != 3 for point in points):
                return False
            first = (points[0][0], points[0][1], points[0][2])
            second = (points[1][0], points[1][1], points[1][2])
            third = (points[2][0], points[2][1], points[2][2])
        except (IndexError, ValueError):
            return False
        return any(_cross3(_sub3(second, first), _sub3(third, first)))
    if not cell.coordinates:
        return False
    arguments = _trace_arguments(cell, vertex_ids)
    if arguments is None:
        return False
    try:
        trace = tuple(
            compose_expression(expression, arguments) for expression in cell.coordinates
        )
        affine = affine_map(trace, 2)
    except (TypeError, ValueError, ZeroDivisionError):
        return False
    if affine is None:
        return False
    _, matrix = affine
    if len(matrix) != 3 or any(len(row) != 2 for row in matrix):
        return False
    first = (matrix[0][0], matrix[1][0], matrix[2][0])
    second = (matrix[0][1], matrix[1][1], matrix[2][1])
    return any(_cross3(first, second))


def _exact_scalar_identity(value: ExactScalar, /) -> tuple[object, ...]:
    if isinstance(value, Fraction):
        return ("rational", value.numerator, value.denominator)
    if isinstance(value, RadicalElement):
        return (
            "radical",
            tuple(
                (radicand, coefficient.numerator, coefficient.denominator)
                for radicand, coefficient in value.terms
            ),
        )
    raise TypeError(f"Unsupported boundary-face scalar {type(value).__name__}.")


def _vertex_defined_face_evidence(
    points: tuple[Point3, ...], /
) -> tuple[str, ...] | None:
    """Prove a vertex-defined face loop is exactly planar with nonzero area, or
    a non-planar loop whose vertex-average fan does not fold."""
    normal: Point3 = (Fraction(0), Fraction(0), Fraction(0))
    for start, stop in zip(points, (*points[1:], points[0]), strict=True):
        term = _cross3(start, stop)
        normal = (normal[0] + term[0], normal[1] + term[1], normal[2] + term[2])
    if not any(_sign(value) for value in normal):
        return None
    offset = _dot3(normal, points[0])
    if any(_sign(_dot3(normal, point) - offset) for point in points):
        try:
            polytope_face_routes(points)
        except ValueError:
            return None
        return ("exact-vertex-defined-fan-face",)
    return (
        "exact-vertex-defined-planar-face",
        f"plane:{tuple(_exact_scalar_identity(value) for value in normal)}:"
        f"offset:{_exact_scalar_identity(offset)}",
    )


def _simplex_face_trace_class(
    cell: EmbeddingCell,
    vertex_ids: tuple[int, ...],
    points: tuple[Point3, ...],
    point_values: TracePointValues | None,
    /,
) -> Literal["affine", "nonplanar", "undecided"]:
    """Classify a rational simplex cell's triangular face trace by exact values.

    The trace is a polynomial of bounded total degree, determined by its values
    on the principal lattice of that degree. It is affine exactly when every
    lattice value is the matching barycentric combination of the corner
    images, and it leaves the corner plane as soon as one lattice value does.
    A planar trace that is not affine, and any other cell, stays undecided.
    """
    if cell.affine or len(vertex_ids) != 3 or len(points) != 3:
        return "undecided"
    lattice = rational_simplex_trace_values(cell, vertex_ids, point_values=point_values)
    if lattice is None:
        return "undecided"
    order, rows = lattice
    if any(len(value) != 3 for _, value in rows):
        return "undecided"
    if all(
        all(
            order * value[axis]
            == sum(
                (
                    weight * point[axis]
                    for weight, point in zip(weights, points, strict=True)
                ),
                Fraction(0),
            )
            for axis in range(3)
        )
        for weights, value in rows
    ):
        return "affine"
    plane = _cross3(_sub3(points[1], points[0]), _sub3(points[2], points[0]))
    if not any(plane):
        return "undecided"
    offset = _dot3(plane, points[0])
    if any(_dot3(plane, (value[0], value[1], value[2])) != offset for _, value in rows):
        return "nonplanar"
    return "undecided"


def _monotone_planar_edge_trace(
    cell: EmbeddingCell,
    left: int,
    right: int,
    left_point: Point3,
    right_point: Point3,
    /,
) -> str | None:
    """Prove the edge trace traverses its corner segment exactly once."""
    edge_arguments = _trace_arguments(cell, (left, right))
    if edge_arguments is None:
        return None
    edge_trace = tuple(
        compose_expression(expression, edge_arguments) for expression in cell.coordinates
    )
    if len(edge_trace) != 3 or any(
        not isinstance(expression, dict) for expression in edge_trace
    ):
        return None
    edge_polynomials = tuple(
        cast(dict[tuple[int, ...], ExactScalar], expression) for expression in edge_trace
    )
    edge_start: Point3 = cast(
        Point3,
        tuple(
            evaluate_expression(expression, (Fraction(0),))
            for expression in edge_polynomials
        ),
    )
    edge_end: Point3 = cast(
        Point3,
        tuple(
            evaluate_expression(expression, (Fraction(1),))
            for expression in edge_polynomials
        ),
    )
    if not (
        (edge_start == left_point and edge_end == right_point)
        or (edge_start == right_point and edge_end == left_point)
    ):
        return None
    direction = _sub3(edge_end, edge_start)
    length_squared = _dot3(direction, direction)
    if not length_squared:
        return None
    differences = tuple(
        subtract(expression, constant(edge_start[axis], 1))
        for axis, expression in enumerate(edge_polynomials)
    )
    if any(not isinstance(expression, dict) for expression in differences):
        return None
    difference_polynomials = tuple(expression for expression in differences)
    numerator = linear_combinations(difference_polynomials, (direction,))[0]
    parameter = scale(numerator, Fraction(1) / length_squared)
    if not isinstance(parameter, dict):
        return None
    if (
        evaluate_expression(parameter, (Fraction(0),)) != 0
        or evaluate_expression(parameter, (Fraction(1),)) != 1
    ):
        return None
    for axis in range(3):
        line_residual = subtract(
            difference_polynomials[axis], scale(parameter, direction[axis])
        )
        if not isinstance(line_residual, dict) or line_residual:
            return None
    derivative_controls = bernstein_coefficients(derivative(parameter, 0), "box", 1)
    if not derivative_controls or any(_sign(value) <= 0 for value in derivative_controls):
        return None
    return (
        f"edge:{left}:{right}:strict-parameter-controls:"
        f"{tuple(_exact_scalar_identity(value) for value in derivative_controls)}"
    )


def _face_trace_image_evidence(
    cell: EmbeddingCell,
    vertex_ids: tuple[int, ...],
    points: tuple[Point3, ...],
    /,
    *,
    point_values: TracePointValues | None = None,
    simplex_maps: SimplexMaps | None = None,
    quadratic_banks: QuadraticBanks | None = None,
) -> tuple[str, ...] | None:
    """Prove a face image is its exact planar corner polygon.

    ``point_values`` shares exact lattice values of live cells between calls.
    """
    quadratic_class = quadratic_face_class(
        cell,
        vertex_ids,
        points,
        {} if simplex_maps is None else simplex_maps,
        {} if quadratic_banks is None else quadratic_banks,
    )
    if quadratic_class == "affine":
        return ("exact-affine-face-image",)
    if quadratic_class in ("nonplanar", "degenerate"):
        return None
    match _simplex_face_trace_class(cell, vertex_ids, points, point_values):
        case "affine":
            # An affine trace is its corner triangle when that is nondegenerate.
            normal = _cross3(_sub3(points[1], points[0]), _sub3(points[2], points[0]))
            return ("exact-affine-face-image",) if any(normal) else None
        case "nonplanar":
            return None
        case "undecided":
            pass
    if _face_trace_is_affine(cell, vertex_ids):
        return ("exact-affine-face-image",)
    if cell.kind == "polyhedron" and not cell.coordinates:
        # A vertex-defined face is by definition its corner polygon; only its
        # exact planarity and nonzero area remain to be proved.
        return _vertex_defined_face_evidence(points)
    if (
        len(vertex_ids) not in (3, 4)
        or cell.pyramid_normalizations is not None
        or not cell.coordinates
    ):
        return None
    face_kind = "triangle" if len(vertex_ids) == 3 else "quadrilateral"
    domain = "simplex" if face_kind == "triangle" else "box"
    arguments = _trace_arguments(cell, vertex_ids)
    if arguments is None:
        return None
    try:
        trace = tuple(
            compose_expression(expression, arguments) for expression in cell.coordinates
        )
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if len(trace) != 3 or any(not isinstance(expression, dict) for expression in trace):
        return None
    trace_polynomials = tuple(
        cast(dict[tuple[int, ...], ExactScalar], expression) for expression in trace
    )
    if len(points) != len(vertex_ids):
        return None
    plane: tuple[ExactScalar, ExactScalar, ExactScalar] | None = None
    for first, second, third in combinations(range(len(points)), 3):
        candidate = _cross3(
            _sub3(points[second], points[first]),
            _sub3(points[third], points[first]),
        )
        if any(candidate):
            plane = candidate
            break
    if plane is None:
        return None
    offset = _dot3(plane, points[0])
    plane_expression = linear_combinations(trace_polynomials, (plane,))[0]
    plane_residual = subtract(plane_expression, constant(offset, 2))
    if not isinstance(plane_residual, dict) or plane_residual:
        return None
    if len(points) == 4:
        drop_axis = next(index for index, value in enumerate(plane) if value)
        projected_axes = tuple(index for index in range(3) if index != drop_axis)
        turns = tuple(
            (
                points[(index + 1) % 4][projected_axes[0]]
                - points[index][projected_axes[0]]
            )
            * (
                points[(index + 2) % 4][projected_axes[1]]
                - points[(index + 1) % 4][projected_axes[1]]
            )
            - (
                points[(index + 1) % 4][projected_axes[1]]
                - points[index][projected_axes[1]]
            )
            * (
                points[(index + 2) % 4][projected_axes[0]]
                - points[(index + 1) % 4][projected_axes[0]]
            )
            for index in range(4)
        )
        if not all(_sign(value) == _sign(turns[0]) and value for value in turns):
            return None
    image_points = {
        identifier: point for identifier, point in zip(vertex_ids, points, strict=True)
    }
    edge_evidence: list[str] = []
    for left, right in zip(vertex_ids, (*vertex_ids[1:], vertex_ids[0]), strict=True):
        edge = _monotone_planar_edge_trace(
            cell, left, right, image_points[left], image_points[right]
        )
        if edge is None:
            return None
        edge_evidence.append(edge)
    topology = reference_cell_topology(face_kind)
    face_references = tuple(
        tuple(Fraction(float(value)) for value in row) for row in topology.vertices
    )
    face_corner_images = tuple(
        tuple(evaluate_expression(expression, point) for expression in trace_polynomials)
        for point in face_references
    )
    bounds = tuple(
        polynomial_bounds(expression, domain, 2) for expression in trace_polynomials
    )
    face_cell = EmbeddingCell(
        cell.global_id,
        cell.block_name,
        cell.local_index,
        face_kind,
        2,
        domain,
        tuple(range(len(vertex_ids))),
        vertex_ids,
        face_references,
        trace_polynomials,
        face_corner_images,
        None,
        None,
        tuple(lower for lower, _ in bounds),
        tuple(upper for _, upper in bounds),
        tuple(tuple(int(index) for index in route) for route in topology.entities[1]),
    )
    injectivity = prove_mapped_cell_injective(face_cell)
    if injectivity is None:
        return None
    trace_identity = canonical_fingerprint(
        {
            "kind": "planar-boundary-face-trace",
            "vertex_ids": vertex_ids,
            "coordinates": tuple(
                tuple(
                    (tuple(exponent), _exact_scalar_identity(coefficient))
                    for exponent, coefficient in sorted(expression.items())
                )
                for expression in trace_polynomials
            ),
        }
    )
    return (
        "exact-planar-injective-face-image",
        f"trace:{trace_identity}",
        f"plane:{tuple(_exact_scalar_identity(value) for value in plane)}:"
        f"offset:{_exact_scalar_identity(offset)}",
        f"projection_rows:{injectivity.projection_rows}:"
        f"matrix:{tuple(tuple(_exact_scalar_identity(value) for value in row) for row in injectivity.projection_matrix)}:"
        f"control_digests:{injectivity.principal_minor_controls}",
        *edge_evidence,
    )


def _vertex_images(
    cells: tuple[EmbeddingCell, ...], /
) -> tuple[dict[int, Point3], tuple[int, ...]]:
    images: dict[int, Point3] = {}
    mismatched: set[int] = set()
    for cell in cells:
        for identifier, point in zip(cell.vertex_ids, cell.corner_images, strict=True):
            if len(point) != 3:
                mismatched.add(identifier)
                continue
            image = (point[0], point[1], point[2])
            previous = images.setdefault(identifier, image)
            if previous != image:
                mismatched.add(identifier)
    return images, tuple(sorted(mismatched))


def _cycle_from_edges(edges: tuple[tuple[int, int], ...], /) -> tuple[int, ...] | None:
    adjacency: dict[int, list[int]] = defaultdict(list)
    for left, right in edges:
        if left == right:
            return None
        adjacency[left].append(right)
        adjacency[right].append(left)
    if len(adjacency) < 3 or any(len(neighbors) != 2 for neighbors in adjacency.values()):
        return None
    start = min(adjacency)
    cycle = [start]
    previous: int | None = None
    current = start
    while True:
        neighbors = adjacency[current]
        next_vertex = neighbors[0] if neighbors[0] != previous else neighbors[1]
        if next_vertex == start:
            break
        if next_vertex in cycle:
            return None
        cycle.append(next_vertex)
        previous, current = current, next_vertex
    return tuple(cycle) if len(cycle) == len(adjacency) else None


def _connected_components(adjacency: tuple[set[int], ...], /) -> int:
    labels = [-1] * len(adjacency)
    count = 0
    for root in range(len(adjacency)):
        if labels[root] >= 0:
            continue
        labels[root] = count
        queue = deque((root,))
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if labels[neighbor] < 0:
                    labels[neighbor] = count
                    queue.append(neighbor)
        count += 1
    return count


def _surface_link_is_manifold(polygons: tuple[tuple[int, ...], ...], /) -> bool:
    if not polygons or any(
        len(polygon) < 3 or len(set(polygon)) != len(polygon) for polygon in polygons
    ):
        return False
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for face_index, polygon in enumerate(polygons):
        for index, left in enumerate(polygon):
            edge_faces[_edge(left, polygon[(index + 1) % len(polygon)])].append(
                face_index
            )
    if any(len(incident) not in (1, 2) for incident in edge_faces.values()):
        return False
    face_adjacency: list[set[int]] = [set() for _ in polygons]
    for incident in edge_faces.values():
        if len(incident) == 2:
            first, second = incident
            face_adjacency[first].add(second)
            face_adjacency[second].add(first)
    if _connected_components(tuple(face_adjacency)) != 1:
        return False
    boundary_edges = tuple(
        edge for edge, incident in edge_faces.items() if len(incident) == 1
    )
    vertices = {vertex for polygon in polygons for vertex in polygon}
    euler_characteristic = len(vertices) - len(edge_faces) + len(polygons)
    if not boundary_edges:
        return euler_characteristic == 2
    return _cycle_from_edges(boundary_edges) is not None and euler_characteristic == 1


def _batched_tetrahedron_links(
    cells: tuple[EmbeddingCell, ...],
    cell_faces: tuple[tuple[tuple[int, ...], ...], ...],
    /,
) -> Iterator[tuple[tuple[int, ...], ...] | None]:
    """Compute valid tetrahedron corner-link cycles in bounded integer batches."""
    for start in range(0, len(cells), 256):
        group = cells[start : start + 256]
        faces_group = cell_faces[start : start + 256]
        eligible = tuple(
            position
            for position, (cell, faces) in enumerate(zip(group, faces_group, strict=True))
            if len(cell.vertex_ids) == 4
            and len(set(cell.vertex_ids)) == 4
            and all(
                -(1 << 63) <= identifier < (1 << 63) for identifier in cell.vertex_ids
            )
            and len(faces) == 4
            and all(len(face) == 3 and len(set(face)) == 3 for face in faces)
            and len({frozenset(face) for face in faces}) == 4
            and all(set(face) <= set(cell.vertex_ids) for face in faces)
        )
        prepared: dict[int, tuple[tuple[int, ...], ...]] = {}
        if eligible:
            vertices = np.asarray(
                [group[index].vertex_ids for index in eligible], dtype=np.int64
            )
            rows = np.asarray([faces_group[index] for index in eligible], dtype=np.int64)
            previous = np.roll(rows, 1, axis=2).reshape(len(eligible), -1)
            following = np.roll(rows, -1, axis=2).reshape(len(eligible), -1)
            flat = rows.reshape(len(eligible), -1)
            positions = np.arange(len(eligible))
            cycles = np.empty((len(eligible), 4, 3), dtype=np.int64)
            maximum = np.iinfo(np.int64).max
            for corner in range(4):
                vertex = vertices[:, corner]
                other_vertices = vertices != vertex[:, None]
                first = np.min(np.where(other_vertices, vertices, maximum), axis=1)
                incident = (flat == vertex[:, None]) & (
                    (previous == first[:, None]) | (following == first[:, None])
                )
                first_edge = np.argmax(incident, axis=1)
                before = previous[positions, first_edge]
                after = following[positions, first_edge]
                second = np.where(before == first, after, before)
                remaining = (
                    other_vertices
                    & (vertices != first[:, None])
                    & (vertices != second[:, None])
                )
                third = np.min(np.where(remaining, vertices, maximum), axis=1)
                cycles[:, corner] = np.stack((first, second, third), axis=1)
            for position, row in zip(eligible, cycles.tolist(), strict=True):
                prepared[position] = tuple(tuple(cycle) for cycle in row)
        for position in range(len(group)):
            yield prepared.get(position)


def _volume_topology_findings(
    cells: tuple[EmbeddingCell, ...],
    cell_faces: tuple[tuple[tuple[int, ...], ...], ...],
    occurrences: dict[
        frozenset[int], list[tuple[int, tuple[int, ...], tuple[Point3, ...]]]
    ],
    /,
) -> tuple[list[BoundaryFinding], int]:
    findings: list[BoundaryFinding] = []
    cell_adjacency: list[set[int]] = [set() for _ in cells]
    for incident in occurrences.values():
        if len(incident) == 2:
            first, second = incident[0][0], incident[1][0]
            cell_adjacency[first].add(second)
            cell_adjacency[second].add(first)
    component_count = _connected_components(tuple(cell_adjacency))
    del cell_adjacency
    canonical_facets = {key: key for key in occurrences}

    vertex_link_faces: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    edge_link_cells: dict[
        tuple[int, int], list[tuple[frozenset[int], frozenset[int]]]
    ] = defaultdict(list)
    for cell, faces, batched_cycles in zip(
        cells, cell_faces, _batched_tetrahedron_links(cells, cell_faces), strict=True
    ):
        face_keys = tuple(canonical_facets[frozenset(face)] for face in faces)
        for identifier in set(cell.vertex_ids):
            if batched_cycles is None:
                vertex_link_edges: list[tuple[int, int]] = []
                for face in faces:
                    if identifier not in face:
                        continue
                    position = face.index(identifier)
                    vertex_link_edges.append(
                        (
                            face[(position - 1) % len(face)],
                            face[(position + 1) % len(face)],
                        )
                    )
                cycle = _cycle_from_edges(tuple(vertex_link_edges))
            else:
                cycle = batched_cycles[cell.vertex_ids.index(identifier)]
            if cycle is None:
                findings.append(
                    BoundaryFinding(
                        "nonmanifold_volume_vertex_link",
                        (identifier,),
                        "The cellwise link at this volume vertex is not one polygonal cycle.",
                    )
                )
                continue
            vertex_link_faces[identifier].append(cycle)
        cell_edges = {
            _edge(left, face[(index + 1) % len(face)])
            for face in faces
            for index, left in enumerate(face)
        }
        for edge in cell_edges:
            incident_faces = tuple(
                face_key
                for face_key in face_keys
                if edge[0] in face_key and edge[1] in face_key
            )
            if len(incident_faces) != 2:
                findings.append(
                    BoundaryFinding(
                        "nonmanifold_volume_edge_link",
                        edge,
                        "Each volume-cell edge must meet exactly two cell facets.",
                    )
                )
                continue
            edge_link_cells[edge].append((incident_faces[0], incident_faces[1]))

    del canonical_facets
    for identifier, polygons in vertex_link_faces.items():
        if not _surface_link_is_manifold(tuple(polygons)):
            findings.append(
                BoundaryFinding(
                    "nonmanifold_volume_vertex_link",
                    (identifier,),
                    "The exact volume-vertex link is not one disk or sphere.",
                )
            )
    del vertex_link_faces
    for edge, edge_ring in edge_link_cells.items():
        adjacency: dict[frozenset[int], list[frozenset[int]]] = defaultdict(list)
        for first, second in edge_ring:
            adjacency[first].append(second)
            adjacency[second].append(first)
        nodes = set(adjacency)
        if not nodes:
            continue
        boundary_nodes = {
            face_key for face_key in nodes if len(occurrences.get(face_key, ())) == 1
        }
        degrees = tuple(len(adjacency[node]) for node in nodes)
        path_or_cycle = (
            all(degree == 2 for degree in degrees)
            if not boundary_nodes
            else (
                len(boundary_nodes) == 2
                and all(
                    len(adjacency[node]) == (1 if node in boundary_nodes else 2)
                    for node in nodes
                )
            )
        )
        reached = {next(iter(nodes))}
        queue = deque(reached)
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if neighbor not in reached:
                    reached.add(neighbor)
                    queue.append(neighbor)
        if not path_or_cycle or reached != nodes:
            findings.append(
                BoundaryFinding(
                    "nonmanifold_volume_edge_link",
                    edge,
                    "The exact link of this volume edge is not one interval or circle.",
                )
            )
    return findings, component_count


def _boundary_vertex_links_are_manifold(
    faces: tuple[BoundaryFace, ...], /
) -> tuple[int, ...]:
    link_edges: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for face in faces:
        for position, identifier in enumerate(face.vertex_ids):
            link_edges[identifier].append(
                (
                    face.vertex_ids[position - 1],
                    face.vertex_ids[(position + 1) % len(face.vertex_ids)],
                )
            )
    return tuple(
        identifier
        for identifier, edges in link_edges.items()
        if _cycle_from_edges(tuple(edges)) is None
    )


type _Interval = tuple[np.ndarray, np.ndarray]


def _outward_coordinate(value: ExactScalar, /) -> tuple[float, float]:
    """Binary64 enclosure of one exact coordinate.

    `float` is correctly rounded for both exact scalar kinds, so one ulp on each side
    encloses the value; exactly representable rationals keep a point interval.
    """
    rounded = float(value)
    if isinstance(value, Fraction) and value == rounded:
        return rounded, rounded
    return float(np.nextafter(rounded, -np.inf)), float(np.nextafter(rounded, np.inf))


def _interval_sub(first: _Interval, second: _Interval, /) -> _Interval:
    return (
        np.nextafter(first[0] - second[1], -np.inf),
        np.nextafter(first[1] - second[0], np.inf),
    )


def _interval_add(first: _Interval, second: _Interval, /) -> _Interval:
    return (
        np.nextafter(first[0] + second[0], -np.inf),
        np.nextafter(first[1] + second[1], np.inf),
    )


def _interval_mul(first: _Interval, second: _Interval, /) -> _Interval:
    products = (
        first[0] * second[0],
        first[0] * second[1],
        first[1] * second[0],
        first[1] * second[1],
    )
    return (
        np.nextafter(np.minimum.reduce(products), -np.inf),
        np.nextafter(np.maximum.reduce(products), np.inf),
    )


def _interval_axis(value: _Interval, axis: int, /) -> _Interval:
    return value[0][..., axis], value[1][..., axis]


def _interval_cross(first: _Interval, second: _Interval, /) -> _Interval:
    components = tuple(
        _interval_sub(
            _interval_mul(
                _interval_axis(first, (axis + 1) % 3),
                _interval_axis(second, (axis + 2) % 3),
            ),
            _interval_mul(
                _interval_axis(first, (axis + 2) % 3),
                _interval_axis(second, (axis + 1) % 3),
            ),
        )
        for axis in range(3)
    )
    return (
        np.stack([component[0] for component in components], axis=-1),
        np.stack([component[1] for component in components], axis=-1),
    )


def _interval_dot(first: _Interval, second: _Interval, /) -> _Interval:
    total = _interval_mul(_interval_axis(first, 0), _interval_axis(second, 0))
    for axis in (1, 2):
        total = _interval_add(
            total,
            _interval_mul(_interval_axis(first, axis), _interval_axis(second, axis)),
        )
    return total


def _certified_sign(value: _Interval, /) -> np.ndarray:
    """+1 or -1 where the enclosure excludes zero, 0 where the sign is undecided."""
    return np.where(value[0] > 0, 1, np.where(value[1] < 0, -1, 0))


def _rows(value: _Interval, rows: np.ndarray, vertex: np.ndarray, /) -> _Interval:
    return value[0][rows, vertex], value[1][rows, vertex]


def _strictly_one_side(signs: np.ndarray, mask: np.ndarray, /) -> np.ndarray:
    """Every masked vertex has the same certified strict sign (and one is masked)."""
    return (
        np.all((signs > 0) | ~mask, axis=1) | np.all((signs < 0) | ~mask, axis=1)
    ) & np.any(mask, axis=1)


def _off_plane(
    points: _Interval,
    normals: _Interval,
    plane_rows: np.ndarray,
    point_rows: np.ndarray,
    point_mask: np.ndarray,
    /,
) -> np.ndarray:
    """Masked vertices of `point_rows` lie strictly on one side of `plane_rows`' plane."""
    count = plane_rows.shape[0]
    origin = _rows(points, plane_rows, np.zeros((count,), dtype=np.int64))
    normal = (normals[0][plane_rows], normals[1][plane_rows])
    signs = np.stack(
        [
            _certified_sign(
                _interval_dot(
                    normal,
                    _interval_sub(
                        _rows(points, point_rows, np.full((count,), vertex)), origin
                    ),
                )
            )
            for vertex in range(3)
        ],
        axis=1,
    )
    return _strictly_one_side(signs, point_mask)


def _apex_edge_separates(
    points: _Interval,
    normals: _Interval,
    rows: np.ndarray,
    apex: np.ndarray,
    other_rows: np.ndarray,
    other_apex: np.ndarray,
    /,
) -> np.ndarray:
    """A plane through a shared apex and an edge of `rows` separates the triangles.

    The plane contains the apex, the edge direction `d` and the triangle normal `n`
    (normal `n x d`).  The triangle of `rows` lies in one closed half-space and meets
    the plane in that edge; if both free vertices of the other triangle are strictly
    on the opposite side, the closed triangles meet exactly at the apex.
    """
    vertex = _rows(points, rows, apex)
    normal = (normals[0][rows], normals[1][rows])
    free = tuple(
        _interval_sub(_rows(points, other_rows, (other_apex + shift) % 3), vertex)
        for shift in (1, 2)
    )
    separated = np.zeros((rows.shape[0],), dtype=np.bool_)
    for shift in (1, 2):
        edge = _interval_sub(_rows(points, rows, (apex + shift) % 3), vertex)
        opposite = _interval_sub(_rows(points, rows, (apex + 3 - shift) % 3), vertex)
        plane = _interval_cross(normal, edge)
        own = _certified_sign(_interval_dot(plane, opposite))
        others = tuple(_certified_sign(_interval_dot(plane, row)) for row in free)
        separated |= (own != 0) & (others[0] == -own) & (others[1] == -own)
    return separated


def _common_edge_opens(
    points: _Interval,
    first_rows: np.ndarray,
    second_rows: np.ndarray,
    first_shared: np.ndarray,
    second_shared: np.ndarray,
    /,
) -> np.ndarray:
    """Edge-adjacent triangles whose free vertices lie on opposite sides of the edge.

    With `u, w` the common edge and `a, b` the free vertices, a certified negative
    `((w-u) x (a-u)) . ((w-u) x (b-u))` excludes the coplanar fold, the only way two
    edge-sharing triangles can meet beyond their common edge.
    """
    free_first = np.argmin(first_shared, axis=1)
    start = (free_first + 1) % 3
    origin = _rows(points, first_rows, start)
    edge = _interval_sub(_rows(points, first_rows, (free_first + 2) % 3), origin)
    first_free = _interval_sub(_rows(points, first_rows, free_first), origin)
    second_free = _interval_sub(
        _rows(points, second_rows, np.argmin(second_shared, axis=1)), origin
    )
    product = _interval_dot(
        _interval_cross(edge, first_free), _interval_cross(edge, second_free)
    )
    return product[1] < 0


def _triangle_enclosures(
    triangles: tuple[BoundaryTriangle, ...],
    vertex_images: dict[int, Point3],
    /,
) -> tuple[_Interval, _Interval, np.ndarray] | None:
    """Binary64 vertex enclosures, normals and the per-triangle filter admission.

    A triangle is admitted to the filter when its normal enclosure excludes zero
    (nondegenerate) and every vertex coordinate equals its declared vertex image,
    so shared vertex identifiers denote one exact point.  `None` when a coordinate
    has no finite binary64 enclosure.
    """
    cache: dict[ExactScalar, tuple[float, float]] = {}
    lower = np.empty((len(triangles), 3, 3), dtype=np.float64)
    upper = np.empty((len(triangles), 3, 3), dtype=np.float64)
    admitted = np.ones((len(triangles),), dtype=np.bool_)
    try:
        for row, triangle in enumerate(triangles):
            for vertex, (identifier, point) in enumerate(
                zip(triangle.vertex_ids, triangle.points, strict=True)
            ):
                if vertex_images.get(identifier) != point:
                    admitted[row] = False
                for axis, value in enumerate(point):
                    bounds = cache.get(value)
                    if bounds is None:
                        bounds = cache[value] = _outward_coordinate(value)
                    lower[row, vertex, axis], upper[row, vertex, axis] = bounds
    except OverflowError:
        return None
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        return None
    points = (lower, upper)
    normals = _interval_cross(
        _interval_sub((lower[:, 1], upper[:, 1]), (lower[:, 0], upper[:, 0])),
        _interval_sub((lower[:, 2], upper[:, 2]), (lower[:, 0], upper[:, 0])),
    )
    admitted &= np.any(_certified_sign(normals) != 0, axis=1)
    return points, normals, admitted


def _undecided_contact_pairs(
    faces: tuple[BoundaryFace, ...],
    triangles: tuple[BoundaryTriangle, ...],
    vertex_images: dict[int, Point3],
    /,
) -> Iterator[tuple[int, int]]:
    """Ordered triangle pairs whose contact finding needs the exact predicate.

    Pairs absent from the binary64 broad phase have disjoint exact boxes.  Among the
    candidates, a pair is cleared only when outward-rounded predicates prove the
    exact contact set is empty or exactly the declared common vertex or edge, which
    are the pairs for which the exact scan records no finding.
    """
    count = len(triangles)
    enclosures = _triangle_enclosures(triangles, vertex_images) if count > 1 else None
    if enclosures is None:
        yield from combinations(range(count), 2)
        return
    points, normals, admitted = enclosures
    tree = prepare_bvh(points[0].min(axis=1), points[1].max(axis=1), dtype=np.float64)
    first, second = bvh_overlap_pairs_host(tree, tree, include_touching=True)
    ordered = first < second
    first, second = first[ordered], second[ordered]
    vertex_ids = np.asarray(
        [triangle.vertex_ids for triangle in triangles], dtype=np.int64
    )
    equal = vertex_ids[first][:, :, None] == vertex_ids[second][:, None, :]
    first_shared, second_shared = np.any(equal, axis=2), np.any(equal, axis=1)
    shared = first_shared.sum(axis=1)
    cleared = np.zeros(first.shape, dtype=np.bool_)
    candidate = admitted[first] & admitted[second] & (shared < 3)
    rows = np.flatnonzero(candidate)
    cleared[rows] = _off_plane(
        points, normals, first[rows], second[rows], ~second_shared[rows]
    ) | _off_plane(points, normals, second[rows], first[rows], ~first_shared[rows])

    apex_rows = rows[(shared[rows] == 1) & ~cleared[rows]]
    first_apex = np.argmax(first_shared[apex_rows], axis=1)
    second_apex = np.argmax(second_shared[apex_rows], axis=1)
    cleared[apex_rows] = _apex_edge_separates(
        points, normals, first[apex_rows], first_apex, second[apex_rows], second_apex
    ) | _apex_edge_separates(
        points, normals, second[apex_rows], second_apex, first[apex_rows], first_apex
    )

    edge_rows = rows[(shared[rows] == 2) & ~cleared[rows]]
    cleared[edge_rows] = _common_edge_opens(
        points,
        first[edge_rows],
        second[edge_rows],
        first_shared[edge_rows],
        second_shared[edge_rows],
    )
    # Edge-sharing pairs are admissible only along a declared common face edge.
    for row in np.flatnonzero(cleared & (shared == 2)):
        left_triangle, right_triangle = triangles[first[row]], triangles[second[row]]
        if left_triangle.parent_face == right_triangle.parent_face:
            continue
        left, right = sorted(
            set(left_triangle.vertex_ids).intersection(right_triangle.vertex_ids)
        )
        cleared[row] = _loop_has_edge(
            faces[left_triangle.parent_face].vertex_ids, left, right
        ) and _loop_has_edge(faces[right_triangle.parent_face].vertex_ids, left, right)
    for row in np.flatnonzero(~cleared):
        yield int(first[row]), int(second[row])


def _exact_triangle_contact_finding(
    faces: tuple[BoundaryFace, ...],
    first: BoundaryTriangle,
    second: BoundaryTriangle,
    vertex_images: dict[int, Point3],
    /,
) -> BoundaryFinding | None:
    if any(
        max(point[axis] for point in first.points)
        < min(point[axis] for point in second.points)
        or max(point[axis] for point in second.points)
        < min(point[axis] for point in first.points)
        for axis in range(3)
    ):
        return None
    try:
        contacts = triangle_contact_points3(first.points, second.points)
    except ValueError as error:
        return BoundaryFinding(
            "degenerate_boundary_triangle",
            tuple(sorted((first.facet_id, second.facet_id))),
            str(error),
        )
    if not contacts:
        return None
    shared = set(first.vertex_ids).intersection(second.vertex_ids)
    allowed = False
    if first.parent_face == second.parent_face and len(shared) == 2:
        allowed = True
    elif len(shared) == 1:
        allowed = True
    elif len(shared) == 2:
        left, right = tuple(sorted(shared))
        first_face = faces[first.parent_face].vertex_ids
        second_face = faces[second.parent_face].vertex_ids
        allowed = _loop_has_edge(first_face, left, right) and _loop_has_edge(
            second_face, left, right
        )
    if allowed and len(shared) == 1:
        identifier = next(iter(shared))
        allowed = identifier in vertex_images and all(
            point == vertex_images[identifier] for point in contacts
        )
    elif allowed and len(shared) == 2:
        identifiers = tuple(sorted(shared))
        if all(identifier in vertex_images for identifier in identifiers):
            left, right = (vertex_images[identifier] for identifier in identifiers)
            allowed = all(point_on_segment3(point, left, right) for point in contacts)
        else:
            allowed = False
    else:
        allowed = False
    if allowed:
        return None
    return BoundaryFinding(
        "exterior_boundary_self_contact",
        tuple(sorted((first.facet_id, second.facet_id))),
        "Exact exterior triangles intersect beyond their declared common vertex or edge.",
    )


def _integer_triangle_contact_finding(
    faces: tuple[BoundaryFace, ...],
    first: BoundaryTriangle,
    second: BoundaryTriangle,
    vertex_images: dict[int, Point3],
    first_integer: IntegerTriangle | None,
    second_integer: IntegerTriangle | None,
    /,
) -> BoundaryFinding | None:
    shared = set(first.vertex_ids).intersection(second.vertex_ids)
    if (
        first_integer is None
        or second_integer is None
        or any(
            not isinstance(value, Fraction)
            for identifier in shared
            if identifier in vertex_images
            for value in vertex_images[identifier]
        )
    ):
        return _exact_triangle_contact_finding(faces, first, second, vertex_images)
    degenerate, contacts, scale = integer_triangle_contacts(first_integer, second_integer)
    if degenerate:
        return BoundaryFinding(
            "degenerate_boundary_triangle",
            tuple(sorted((first.facet_id, second.facet_id))),
            "Triangle contact requires nondegenerate exact triangle images.",
        )
    if not contacts:
        return None
    allowed = False
    if first.parent_face == second.parent_face and len(shared) == 2:
        allowed = True
    elif len(shared) == 1:
        allowed = True
    elif len(shared) == 2:
        left, right = sorted(shared)
        allowed = _loop_has_edge(faces[first.parent_face].vertex_ids, left, right) and (
            _loop_has_edge(faces[second.parent_face].vertex_ids, left, right)
        )
    if allowed and len(shared) == 1:
        identifier = next(iter(shared))
        allowed = identifier in vertex_images and all(
            contact_at_point(point, scale, vertex_images[identifier])
            for point in contacts
        )
    elif allowed and len(shared) == 2:
        left, right = sorted(shared)
        allowed = (
            left in vertex_images
            and right in vertex_images
            and all(
                contact_on_segment(
                    point, scale, vertex_images[left], vertex_images[right]
                )
                for point in contacts
            )
        )
    else:
        allowed = False
    if allowed:
        return None
    return BoundaryFinding(
        "exterior_boundary_self_contact",
        tuple(sorted((first.facet_id, second.facet_id))),
        "Exact exterior triangles intersect beyond their declared common vertex or edge.",
    )


def _boundary_triangle_contacts(
    faces: tuple[BoundaryFace, ...],
    triangles: tuple[BoundaryTriangle, ...],
    vertex_images: dict[int, Point3],
    /,
) -> list[BoundaryFinding]:
    """Exact pairwise exterior contacts in ascending triangle-pair order.

    The binary64 filter only removes pairs whose exact finding is provably absent;
    every remaining pair runs the exact rational predicate.
    """
    findings: list[BoundaryFinding] = []
    integer_triangles = tuple(integer_triangle(triangle.points) for triangle in triangles)
    for first_index, second_index in _undecided_contact_pairs(
        faces, triangles, vertex_images
    ):
        finding = _integer_triangle_contact_finding(
            faces,
            triangles[first_index],
            triangles[second_index],
            vertex_images,
            integer_triangles[first_index],
            integer_triangles[second_index],
        )
        if finding is not None:
            findings.append(finding)
    return findings


type _FacetOccurrences = dict[
    frozenset[int], list[tuple[int, tuple[int, ...], tuple[Point3, ...]]]
]


def _batch_boundary_trace_decisions(
    cells: tuple[EmbeddingCell, ...],
    occurrences: _FacetOccurrences,
    facet_ids: dict[frozenset[int], int],
    /,
) -> tuple[
    dict[frozenset[int], bool | None],
    dict[frozenset[int], tuple[str, ...] | None],
    TracePointValues,
]:
    """Reuse bounded proof banks while screening shared traces and exterior images."""
    # Exact lattice values of the cells' traces, shared by a cell's facets.
    trace_values: TracePointValues = {}
    facet_items = tuple(
        (key, incident)
        for key, incident in occurrences.items()
        if len(incident) in (1, 2) and key in facet_ids
    )
    batched_traces: dict[frozenset[int], bool | None] = {}
    simplex_maps: SimplexMaps = {}
    integer_programs: IntegerPrograms = {}
    quadratic_banks: QuadraticBanks = {}
    exterior_evidence: dict[frozenset[int], tuple[str, ...] | None] = {}
    for start in range(0, len(facet_items), 256):
        group = facet_items[start : start + 256]
        requests = tuple(
            (
                cells[incident[0][0]],
                cells[incident[-1][0]],
                tuple(sorted(key)),
            )
            for key, incident in group
        )
        decisions = batch_simplex_face_equal(
            requests, trace_values, simplex_maps, integer_programs, quadratic_banks
        )
        batched_traces.update(
            (key, decision)
            for (key, incident), decision in zip(group, decisions, strict=True)
            if len(incident) == 2
        )
        for key, incident in group:
            if len(incident) == 1:
                cell_index, vertex_ids, points = incident[0]
                exterior_evidence[key] = _face_trace_image_evidence(
                    cells[cell_index],
                    vertex_ids,
                    points,
                    point_values=trace_values,
                    simplex_maps=simplex_maps,
                    quadratic_banks=quadratic_banks,
                )
        if len(trace_values) > _TRACE_VALUE_POINTS:
            trace_values.clear()
        if len(quadratic_banks) > _QUADRATIC_BANKS:
            quadratic_banks.clear()
    return batched_traces, exterior_evidence, trace_values


def _assemble_boundary_faces(
    cells: tuple[EmbeddingCell, ...],
    occurrences: _FacetOccurrences,
    facet_ids: dict[frozenset[int], int],
    findings: list[BoundaryFinding],
    /,
) -> tuple[tuple[BoundaryFace, ...], set[int]]:
    """Prove and assemble the facets in source occurrence order."""
    faces: list[BoundaryFace] = []
    exterior_cells: set[int] = set()
    batched_traces, exterior_evidence, trace_values = _batch_boundary_trace_decisions(
        cells, occurrences, facet_ids
    )
    # Exterior polyhedral faces beyond triangles, triangulated in one native call.
    polyhedral_loops = {
        key: incident[0][2]
        for key, incident in occurrences.items()
        if len(incident) == 1
        and key in facet_ids
        and len(incident[0][1]) > 3
        and cells[incident[0][0]].kind == "polyhedron"
    }
    native_routes = dict(
        zip(
            polyhedral_loops,
            _native_face_routes(list(polyhedral_loops.values())),
            strict=True,
        )
    )
    for key, incident in occurrences.items():
        facet_id = facet_ids.get(key)
        if facet_id is None:
            findings.append(
                BoundaryFinding(
                    "missing_facet_identity",
                    (),
                    "A cell face has no matching declared topology facet.",
                )
            )
            continue
        if len(incident) > 2:
            findings.append(
                BoundaryFinding(
                    "nonmanifold_facet",
                    (facet_id,),
                    "More than two volume cells share a facet.",
                )
            )
            continue
        if len(incident) == 2:
            relation = _loop_relation(incident[0][1], incident[1][1])
            if relation != -1:
                findings.append(
                    BoundaryFinding(
                        "inconsistent_facet_orientation",
                        (facet_id,),
                        "Interior facet orientations do not cancel.",
                    )
                )
            first_index, second_index = incident[0][0], incident[1][0]
            if len(trace_values) > _TRACE_VALUE_POINTS:
                trace_values.clear()
            trace = batched_traces[key]
            if trace is None:
                trace = restriction_trace_equal(
                    cells[first_index],
                    cells[second_index],
                    tuple(sorted(key)),
                    point_values=trace_values,
                )
            if trace is False:
                findings.append(
                    BoundaryFinding(
                        "mismatched_interior_trace",
                        (facet_id,),
                        "Exact coordinate maps disagree on an interior facet.",
                    )
                )
            elif trace is None:
                findings.append(
                    BoundaryFinding(
                        "interior_trace_unresolved",
                        (facet_id,),
                        "No exact whole-facet coordinate-map equality proof is available.",
                    )
                )
            continue
        cell_index, vertex_ids, points = incident[0]
        exterior_cells.add(cell_index)
        map_evidence = exterior_evidence[key]
        if map_evidence is None:
            findings.append(
                BoundaryFinding(
                    "nonaffine_exterior_facet",
                    (facet_id,),
                    "The exact exterior image is not proved affine or planar-injective.",
                )
            )
        try:
            triangles = _canonical_face_triangles(
                facet_id,
                vertex_ids,
                points,
                vertex_defined=cells[cell_index].kind == "polyhedron",
                routes=native_routes.get(key),
            )
        except ValueError as error:
            findings.append(
                BoundaryFinding("unsupported_boundary_facet", (facet_id,), str(error))
            )
            continue
        faces.append(
            BoundaryFace(
                facet_id,
                vertex_ids,
                points,
                triangles,
                () if map_evidence is None else map_evidence,
            )
        )
    return tuple(faces), exterior_cells


def _prove_boundary_shells(
    face_tuple: tuple[BoundaryFace, ...],
    vertex_images: dict[int, Point3],
    volume_component_count: int,
    findings: list[BoundaryFinding],
    /,
) -> tuple[
    tuple[BoundaryTriangle, ...],
    tuple[tuple[int, ...], ...],
    tuple[ExactScalar, ...],
    list[int],
    bool,
]:
    """Prove closed shell topology and exact exterior degree before status."""

    if not face_tuple:
        findings.append(
            BoundaryFinding(
                "boundary_empty",
                (),
                "A bounded embedded volume complex requires a nonempty closed boundary.",
            )
        )
    components, bad_edges = _shell_components(face_tuple)
    if bad_edges:
        findings.append(
            BoundaryFinding(
                "nonmanifold_boundary_ridge",
                (),
                "Boundary ridges do not have exactly two incident facets.",
            )
        )
    bad_boundary_vertices = _boundary_vertex_links_are_manifold(face_tuple)
    if bad_boundary_vertices:
        findings.append(
            BoundaryFinding(
                "nonmanifold_boundary_vertex_link",
                bad_boundary_vertices,
                "The exterior boundary link at this vertex is not one cycle.",
            )
        )
    planar_embedded_exterior = not any(
        finding.check in ("nonaffine_exterior_facet", "unsupported_boundary_facet")
        for finding in findings
    )
    degree_topology_blockers = {
        "boundary_empty",
        "boundary_facet_preparation",
        "boundary_vertex_image_mismatch",
        "curved_volume_boundary",
        "inconsistent_facet_orientation",
        "interior_trace_unresolved",
        "missing_facet_identity",
        "mismatched_interior_trace",
        "nonaffine_exterior_facet",
        "nonmanifold_boundary_ridge",
        "nonmanifold_boundary_vertex_link",
        "nonmanifold_facet",
        "nonmanifold_volume_edge_link",
        "nonmanifold_volume_vertex_link",
        "unsupported_boundary_facet",
    }
    degree_topology_available = planar_embedded_exterior and not any(
        finding.check in degree_topology_blockers for finding in findings
    )
    single_shell_topology = (
        volume_component_count == 1
        and len(components) == 1
        and not any(
            finding.check in degree_topology_blockers - {"nonaffine_exterior_facet"}
            for finding in findings
        )
    )
    shell_measures = (
        tuple(
            _shell_measure(tuple(face_tuple[index] for index in shell))
            for shell in components
        )
        if degree_topology_available
        else ()
    )
    if degree_topology_available:
        for shell_index, measure in enumerate(shell_measures):
            if not measure:
                findings.append(
                    BoundaryFinding(
                        "degenerate_boundary_shell",
                        tuple(
                            face_tuple[index].facet_id
                            for index in components[shell_index]
                        ),
                        "An embedded closed shell must have nonzero oriented volume.",
                    )
                )

    triangles = tuple(
        BoundaryTriangle(
            face_index,
            triangle.facet_id,
            triangle.vertex_ids,
            triangle.points,
            shell_index,
        )
        for shell_index, shell in enumerate(components)
        for face_index in shell
        for triangle in face_tuple[face_index].triangles
    )
    if planar_embedded_exterior:
        # Fan centers are vertices of their face's triangles only.
        contact_images = dict(vertex_images)
        for triangle in triangles:
            for identifier, point in zip(
                triangle.vertex_ids, triangle.points, strict=True
            ):
                if identifier < 0:
                    contact_images[identifier] = point
        findings.extend(
            _boundary_triangle_contacts(face_tuple, triangles, contact_images)
        )
    degree_geometry_available = degree_topology_available and not any(
        finding.check
        in (
            "degenerate_boundary_shell",
            "degenerate_boundary_triangle",
            "exterior_boundary_self_contact",
        )
        for finding in findings
    )
    degrees: list[int] = []
    if degree_geometry_available:
        for shell_index, shell in enumerate(components):
            query = face_tuple[shell[0]].points[0]
            other = tuple(
                triangle for triangle in triangles if triangle.shell != shell_index
            )
            winding, decided = _ray_winding(query, other)
            if not decided:
                findings.append(
                    BoundaryFinding(
                        "boundary_degree_ray_unresolved",
                        tuple(face_tuple[index].facet_id for index in shell),
                        "No exact general ray direction was certified.",
                    )
                )
                continue
            orientation = _sign(shell_measures[shell_index])
            exterior_degree = winding + (1 if orientation > 0 else 0) - 1
            degrees.append(exterior_degree)
            if exterior_degree != 0:
                findings.append(
                    BoundaryFinding(
                        "boundary_degree",
                        tuple(face_tuple[index].facet_id for index in shell),
                        f"Exterior degree is {exterior_degree}, not zero.",
                    )
                )
    return triangles, components, shell_measures, degrees, single_shell_topology


def build_oriented_boundary(
    mesh: CellMesh, cells: tuple[EmbeddingCell, ...], /
) -> OrientedBoundary:
    """Certify exact affine exterior traces and their oriented shell degree."""
    findings: list[BoundaryFinding] = []
    if mesh.topological_dimension != 3 or mesh.ambient_dimension != 3:
        finding = BoundaryFinding(
            "boundary_degree_dimension",
            (),
            "Boundary degree requires a full-dimensional 3-D complex.",
        )
        return OrientedBoundary("unresolved", (), (), (), (), (), False, (finding,))
    if not cells or any(cell.dimension != 3 for cell in cells):
        finding = BoundaryFinding(
            "curved_volume_boundary",
            tuple(cell.global_id for cell in cells),
            "The exact source complex is not a nonempty full-dimensional cell complex.",
        )
        return OrientedBoundary("unresolved", (), (), (), (), (), False, (finding,))
    vertex_images, mismatched_vertices = _vertex_images(cells)
    try:
        facet_ids = _facet_identity_map(mesh)
        occurrences: _FacetOccurrences = defaultdict(list)
        cell_faces_list: list[tuple[tuple[int, ...], ...]] = []
        for cell_index, cell in enumerate(cells):
            spatial_corners = (
                tuple(vertex_images[identifier] for identifier in cell.vertex_ids)
                if not mismatched_vertices
                else tuple(
                    (point[0], point[1], point[2])
                    for point in cell.corner_images
                    if len(point) == 3
                )
            )
            if len(spatial_corners) != len(cell.corner_images):
                raise ValueError("A volume facet has non-spatial corner images.")
            cell_faces = []
            for route in _cell_facets(cell):
                ids = tuple(cell.vertex_ids[index] for index in route)
                points = tuple(spatial_corners[index] for index in route)
                if len(points) != len(ids):
                    raise ValueError("A volume facet has non-spatial corner images.")
                cell_faces.append(ids)
                occurrences[frozenset(ids)].append((cell_index, ids, points))
            cell_faces_list.append(tuple(cell_faces))
    except (IndexError, KeyError, ValueError) as error:
        finding = BoundaryFinding("boundary_facet_preparation", (), str(error))
        return OrientedBoundary("unresolved", (), (), (), (), (), False, (finding,))

    if mismatched_vertices:
        findings.append(
            BoundaryFinding(
                "boundary_vertex_image_mismatch",
                mismatched_vertices,
                "A shared global vertex has different exact mapped coordinates.",
            )
        )

    face_tuple, exterior_cells = _assemble_boundary_faces(
        cells, occurrences, facet_ids, findings
    )
    cell_faces = tuple(cell_faces_list)
    topology_findings, volume_component_count = _volume_topology_findings(
        cells, cell_faces, occurrences
    )
    del occurrences, cell_faces, cell_faces_list, facet_ids
    findings.extend(topology_findings)
    triangles, components, shell_measures, degrees, single_shell_topology = (
        _prove_boundary_shells(
            face_tuple, vertex_images, volume_component_count, findings
        )
    )

    unresolved_checks = {
        "boundary_degree_dimension",
        "boundary_degree_ray_unresolved",
        "boundary_empty",
        "boundary_facet_preparation",
        "curved_volume_boundary",
        "interior_trace_unresolved",
        "missing_facet_identity",
        "nonaffine_exterior_facet",
        "nonmanifold_boundary_ridge",
        "nonmanifold_boundary_vertex_link",
        "nonmanifold_volume_edge_link",
        "nonmanifold_volume_vertex_link",
        "unsupported_boundary_facet",
    }
    violated = any(finding.check not in unresolved_checks for finding in findings)
    status: BoundaryStatus = (
        "violated" if violated else "unresolved" if findings else "certified"
    )
    boundary_degree_one = (
        status == "certified"
        and volume_component_count == 1
        and len(components) == 1
        and len(shell_measures) == 1
        and shell_measures[0] > 0
        and tuple(degrees) == (0,)
    )
    return OrientedBoundary(
        status,
        face_tuple,
        triangles,
        components,
        shell_measures,
        tuple(degrees),
        boundary_degree_one,
        tuple(findings),
        single_shell_topology,
        tuple(sorted(exterior_cells)),
    )


__all__ = [
    "BoundaryFace",
    "BoundaryFinding",
    "BoundaryStatus",
    "BoundaryTriangle",
    "OrientedBoundary",
    "build_oriented_boundary",
]
