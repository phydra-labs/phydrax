#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact affine, quadratic, residual, and Markowitz separation proofs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import gcd, lcm
from typing import cast, Literal

import numpy as np
from numpy.typing import NDArray

from ...discretization._cell_geometry import _coordinate_coefficient_identity
from ...discretization._coordinate_enclosure import (
    add,
    affine_map,
    axes,
    bernstein_coefficients,
    bernstein_degree,
    BernsteinDomain,
    coefficient_endpoint,
    compose_expression,
    constant,
    derivative,
    evaluate_expression,
    ExactScalar as CoordinateExactScalar,
    Expression,
    expression_equal,
    linear_combinations,
    multiply,
    polynomial_bounds,
    RationalPolynomial,
    scale,
    subtract,
)
from ...discretization._exact_algebraic_geometry import ExactScalar
from ...discretization._reference_cell import reference_cell_topology
from ...linalg._exact import factor_exact_sparse, solve_exact
from .._embedding_cells import EmbeddingCell, UnsupportedEmbeddingMap
from .._embedding_state import MeshCertificateFinding
from .._exact_polyhedral_geometry import (
    _cross3,
    _dot3,
    _segment_plane_points,
    _sub3,
    contact_is_declared,
    determinant3,
    Point3,
    point_in_tetrahedron,
    point_in_triangle3,
    point_on_segment3,
    segment_contact_points3,
    triangle_contact_points3,
)
from .._mapped_embedding import prove_mapped_cell_injective
from .._restricted_embedding import (
    _affine_arguments,
    _trace_arguments,
    restriction_trace_equal,
)
from .._separating_normals import (
    admit_all,
    CellShadow,
    NormalScreen,
    orthogonal_screen,
    screened_candidate_planes,
    shadow_bound,
    strict_separation_planes,
    unique_projective_normals,
)
from .._stratum_subdivision import (
    StratumSubdivisionCache,
    subdivided_stratum_separation,
)
from ._strata import (
    _cell_simplices,
    _contact_is_declared,
    _exact_reference_vertices,
    _image_bounds,
    _piece_contacts,
    _point3,
    _point_in_declared_stratum,
    _proof_polynomial,
    _reference_domain,
    _RootChart,
    _sign,
    _SingularReferenceFactorMap,
)


def _same_root_map(first: _RootChart, second: _RootChart, /) -> bool:
    return (
        first.source_geometry_id == second.source_geometry_id
        and first.source_topology_id == second.source_topology_id
        and first.source_cell_id == second.source_cell_id
        and first.source_cell_kind == second.source_cell_kind
        and len(first.coordinates) == len(second.coordinates)
        and all(
            expression_equal(left, right)
            for left, right in zip(first.coordinates, second.coordinates, strict=True)
        )
    )


def _one_dimensional_contacts(
    first: tuple[tuple[ExactScalar, ...], ...],
    second: tuple[tuple[ExactScalar, ...], ...],
    /,
) -> tuple[tuple[ExactScalar, ...], ...]:
    if len(first) != 2 or len(second) != 2:
        raise UnsupportedEmbeddingMap(
            "Exact interval contact requires two endpoints per chart."
        )
    lower = max(min(first[0][0], first[1][0]), min(second[0][0], second[1][0]))
    upper = min(max(first[0][0], first[1][0]), max(second[0][0], second[1][0]))
    if lower > upper:
        return ()
    if lower == upper:
        return ((lower,),)
    return ((lower,), (upper,))


def _root_contact_is_declared(
    first: EmbeddingCell,
    second: EmbeddingCell,
    points: tuple[tuple[ExactScalar, ...], ...],
    /,
) -> bool | None:
    if first.dimension != 1:
        return _contact_is_declared(
            first, second, points, first.vertex_ids, second.vertex_ids
        )
    if not points:
        return True
    shared = tuple(sorted(set(first.vertex_ids).intersection(second.vertex_ids)))
    if len(shared) != 1:
        return False
    first_point = first.corner_images[first.vertex_ids.index(shared[0])]
    second_point = second.corner_images[second.vertex_ids.index(shared[0])]
    if first_point != second_point:
        return False
    return all(point == first_point for point in points)


def _cartesian_chart_contact(
    first: EmbeddingCell, second: EmbeddingCell, /
) -> Literal["declared", "outside", "unresolved"] | None:
    """Decide contact of two exact affine Cartesian hexahedral chart images."""
    boxes = []
    for cell in (first, second):
        if (
            cell.kind != "hexahedron"
            or cell.dimension != 3
            or not cell.affine
            or len(cell.corner_images) != 8
            or any(len(point) != 3 for point in cell.corner_images)
        ):
            return None
        axes_values = tuple(
            tuple(sorted({point[axis] for point in cell.corner_images}))
            for axis in range(3)
        )
        if any(len(values) != 2 for values in axes_values) or set(
            cell.corner_images
        ) != set(product(*axes_values)):
            return None
        boxes.append(axes_values)
    first_by_id = dict(zip(first.vertex_ids, first.corner_images, strict=True))
    second_by_id = dict(zip(second.vertex_ids, second.corner_images, strict=True))
    if any(
        first_by_id[key] != second_by_id[key]
        for key in first_by_id.keys() & second_by_id.keys()
    ):
        return None
    limits = tuple(
        (max(left[0], right[0]), min(left[1], right[1]))
        for left, right in zip(boxes[0], boxes[1], strict=True)
    )
    if any(lower > upper for lower, upper in limits):
        return "declared"
    corners = tuple(product(*(tuple(dict.fromkeys(pair)) for pair in limits)))
    declared = _root_contact_is_declared(first, second, corners)
    return "unresolved" if declared is None else "declared" if declared else "outside"


def _root_chart_contact(
    first: _RootChart, second: _RootChart, /
) -> Literal["declared", "outside", "unresolved"] | None:
    if not (
        first.injective
        and second.injective
        and _same_root_map(first, second)
        and first.chart_cell is not None
        and second.chart_cell is not None
    ):
        return None
    first_cell, second_cell = first.chart_cell, second.chart_cell
    if first_cell.dimension != second_cell.dimension or len(first.coordinates) != len(
        second.coordinates
    ):
        return None
    box_contact = _cartesian_chart_contact(first_cell, second_cell)
    if box_contact is not None:
        return box_contact
    try:
        first_pieces = _cell_simplices(first_cell)
        second_pieces = _cell_simplices(second_cell)
    except (ValueError, ZeroDivisionError, UnsupportedEmbeddingMap):
        return None
    unresolved = False
    for left in first_pieces:
        for right in second_pieces:
            try:
                contacts = (
                    _one_dimensional_contacts(left, right)
                    if first_cell.dimension == 1
                    else _piece_contacts(
                        left,
                        right,
                        first_cell.dimension,
                        len(first_cell.corner_images[0]),
                    )
                )
                declared = _root_contact_is_declared(first_cell, second_cell, contacts)
            except (ValueError, ZeroDivisionError, UnsupportedEmbeddingMap):
                unresolved = True
                continue
            if declared is None:
                unresolved = True
            elif not declared:
                return "outside"
    return "unresolved" if unresolved else "declared"


def _root_facet_trace(
    root: _RootChart, shared_roots: tuple[int, ...], /
) -> dict[int, Point3] | None:
    """Map an affine simplex chart's corners on a shared root facet.

    Points are barycentric weights over ``shared_roots``, a coordinate on the
    facet common to both incident roots. ``None`` means a corner leaves the
    root reference simplex, so the restriction premise fails.
    """
    cell = root.chart_cell
    vertex_ids = root.source_vertex_ids
    if cell is None or vertex_ids is None:
        return None
    opposite = next(
        local for local, vertex in enumerate(vertex_ids) if vertex not in shared_roots
    )
    trace: dict[int, Point3] = {}
    for vertex_id, corner in zip(cell.vertex_ids, cell.corner_images, strict=True):
        if not all(isinstance(value, Fraction) for value in corner):
            return None
        coordinates = cast(tuple[Fraction, ...], corner)
        weights = (1 - sum(coordinates, Fraction(0)), *coordinates)
        if any(weight < 0 for weight in weights):
            return None
        if weights[opposite] == 0:
            by_root = dict(zip(vertex_ids, weights, strict=True))
            trace[vertex_id] = (
                by_root[shared_roots[0]],
                by_root[shared_roots[1]],
                by_root[shared_roots[2]],
            )
    return trace


def _coplanar_hull_contacts(
    first: tuple[Point3, ...], second: tuple[Point3, ...], /
) -> tuple[Point3, ...]:
    """Exact vertices of the intersection of two coplanar point/segment/triangle hulls."""
    if len(first) > len(second):
        first, second = second, first
    if len(first) == 1:
        point = first[0]
        inside = (
            point == second[0]
            if len(second) == 1
            else point_on_segment3(point, second[0], second[1])
            if len(second) == 2
            else point_in_triangle3(point, (second[0], second[1], second[2]))
        )
        return (point,) if inside else ()
    if len(first) == 2 and len(second) == 2:
        return segment_contact_points3(first[0], first[1], second[0], second[1])
    if len(first) == 2:
        triangle = (second[0], second[1], second[2])
        points = {point for point in first if point_in_triangle3(point, triangle)}
        for start, end in ((0, 1), (1, 2), (2, 0)):
            points.update(
                segment_contact_points3(
                    first[0], first[1], triangle[start], triangle[end]
                )
            )
        return tuple(points)
    return triangle_contact_points3(
        (first[0], first[1], first[2]), (second[0], second[1], second[2])
    )


def _adjacent_root_contact(
    first: _RootChart,
    second: _RootChart,
    separated_roots: dict[tuple[int, int], bool],
    /,
) -> Literal["declared", "outside"] | None:
    """Decide contact of affine restrictions of two facet-adjacent simplex roots.

    Injective roots proved to lie strictly on opposite sides of their shared
    facet, with equal exact facet traces, meet only in that facet's image. An
    affine chart inside its root simplex meets the facet exactly in the hull of
    its corners on it, so the physical contact is the injective facet image of
    the intersection of the two corner hulls in shared facet coordinates.
    """
    if (
        first.source_cell_id == second.source_cell_id
        or first.source_geometry_id != second.source_geometry_id
        or first.source_topology_id != second.source_topology_id
        or not (first.injective and second.injective)
        or first.source_vertex_ids is None
        or second.source_vertex_ids is None
        or first.chart_cell is None
        or second.chart_cell is None
        or first.chart_cell.affine_matrix is None
        or second.chart_cell.affine_matrix is None
        or first.reference_cell.dimension != 3
        or second.reference_cell.dimension != 3
        or _reference_domain(first.source_cell_kind) != "simplex"
        or _reference_domain(second.source_cell_kind) != "simplex"
    ):
        return None
    shared_roots = tuple(
        sorted(set(first.source_vertex_ids) & set(second.source_vertex_ids))
    )
    if len(shared_roots) != 3:
        return None
    pair = (
        min(first.source_cell_id, second.source_cell_id),
        max(first.source_cell_id, second.source_cell_id),
    )
    separated = separated_roots.get(pair)
    if separated is None:
        try:
            separated = (
                _shared_curved_facet_separation(
                    replace(
                        first.reference_cell,
                        vertex_ids=first.source_vertex_ids,
                        owning_mesh_id=None,
                        owning_geometry_id=None,
                    ),
                    replace(
                        second.reference_cell,
                        vertex_ids=second.source_vertex_ids,
                        owning_mesh_id=None,
                        owning_geometry_id=None,
                    ),
                    shared_roots,
                )
                is not None
            )
        except (ValueError, ZeroDivisionError, UnsupportedEmbeddingMap):
            separated = False
        separated_roots[pair] = separated
    if not separated:
        return None
    first_trace = _root_facet_trace(first, shared_roots)
    second_trace = _root_facet_trace(second, shared_roots)
    if first_trace is None or second_trace is None:
        return None
    shared_targets = tuple(
        sorted(set(first.chart_cell.vertex_ids) & set(second.chart_cell.vertex_ids))
    )
    if any(
        vertex not in first_trace
        or vertex not in second_trace
        or first_trace[vertex] != second_trace[vertex]
        for vertex in shared_targets
    ):
        return "outside"
    if not first_trace or not second_trace:
        return "declared"
    try:
        contacts = _coplanar_hull_contacts(
            tuple(first_trace.values()), tuple(second_trace.values())
        )
        if not contacts:
            return "declared"
        if not shared_targets:
            return "outside"
        points_by_id: dict[int, tuple[ExactScalar, ...]] = {
            vertex: first_trace[vertex] for vertex in shared_targets
        }
        declared = all(
            _point_in_declared_stratum(point, shared_targets, points_by_id)
            for point in contacts
        )
    except (ValueError, ZeroDivisionError, UnsupportedEmbeddingMap):
        return None
    return "declared" if declared else "outside"


def _projected_expression(
    cell: EmbeddingCell,
    normal: tuple[ExactScalar, ...],
    offset: ExactScalar,
    /,
) -> Expression:
    return subtract(
        linear_combinations(cell.coordinates, (normal,))[0],
        constant(offset, cell.dimension),
    )


def _bilinear_quad_triangle_contact_is_declared(
    quad_points: np.ndarray,
    quad_ids: np.ndarray,
    triangle_points: np.ndarray,
    triangle_ids: np.ndarray,
    /,
    *,
    sliding_side: bool = False,
) -> bool:
    """Prove a bilinear face meets a wall plane only in an allowed stratum.

    Its signed plane distance is bilinear, with the four corner distances as
    Bernstein controls.  A one-sided patch can touch the plane only in the
    convex hull of its zero controls.  Exact intersection of that hull with
    the triangle is an overapproximation, never a triangulation of the patch.
    When those planes do not separate, the entire bilinear image is contained
    in the tetrahedral convex hull of its controls.  For noncoplanar controls,
    intersect that hull exactly with the triangle and accept only if every
    vertex of the intersection lies in the declared shared stratum.
    """
    quad = tuple(
        _point3(tuple(Fraction(float(value)) for value in row)) for row in quad_points
    )
    triangle_rows = tuple(
        _point3(tuple(Fraction(float(value)) for value in row)) for row in triangle_points
    )
    if len(quad) != 4 or len(triangle_rows) != 3:
        raise ValueError("Bilinear contact needs a quad and a triangle.")
    triangle = (triangle_rows[0], triangle_rows[1], triangle_rows[2])
    normal = _cross3(_sub3(triangle[1], triangle[0]), _sub3(triangle[2], triangle[0]))
    if not any(normal):
        return False
    wall_signs = tuple(_sign(_dot3(normal, _sub3(point, triangle[0]))) for point in quad)
    candidates = []
    if not (
        any(sign > 0 for sign in wall_signs) and any(sign < 0 for sign in wall_signs)
    ):
        if sliding_side:
            return True
        candidates.append(wall_signs)
    for first, second, opposite in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        edge_normal = _cross3(normal, _sub3(triangle[second], triangle[first]))
        inside = _sign(_dot3(edge_normal, _sub3(triangle[opposite], triangle[first])))
        if not inside:
            continue
        signs = tuple(
            _sign(_dot3(edge_normal, _sub3(point, triangle[first]))) for point in quad
        )
        if all(sign * inside <= 0 for sign in signs):
            candidates.append(signs)
    quad_keys = tuple(map(int, quad_ids))
    triangle_keys = tuple(map(int, triangle_ids))
    points_by_id = dict(zip(quad_keys, quad, strict=True))
    for signs in candidates:
        zero = tuple(point for point, sign in zip(quad, signs, strict=True) if sign == 0)
        if not zero:
            return True
        contacts: set[Point3] = {
            point for point in zero if point_in_triangle3(point, triangle)
        }
        for first, second in combinations(zero, 2):
            contacts.update(_segment_plane_points(first, second, triangle))
        for triple in combinations(zero, 3):
            if any(_cross3(_sub3(triple[1], triple[0]), _sub3(triple[2], triple[0]))):
                contacts.update(triangle_contact_points3(triple, triangle))
        if sliding_side or contact_is_declared(
            tuple(contacts), quad_keys, triangle_keys, points_by_id
        ):
            return True
    if determinant3(*quad):
        # A triangle/tetrahedron intersection is a convex polygon (possibly
        # empty or degenerate). Its vertices are triangle vertices in the
        # tetrahedron or intersections with tetrahedral faces. The existing
        # exact simplex predicates enumerate both, including coplanar edges.
        contacts = {point for point in triangle if point_in_tetrahedron(point, quad)}
        for route in ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)):
            face = (quad[route[0]], quad[route[1]], quad[route[2]])
            contacts.update(triangle_contact_points3(face, triangle))
        if contact_is_declared(tuple(contacts), quad_keys, triangle_keys, points_by_id):
            return True
    return False


def _exact_image_box_separation(
    first: EmbeddingCell,
    second: EmbeddingCell,
    /,
    *,
    second_translation: tuple[ExactScalar, ...] | None = None,
) -> bool:
    """Retry only when interval excess can hide an exact box separation.

    Each inner endpoint brackets the corresponding exact control extremum
    from inside. Degree elevation only tightens the exact Bernstein hull, so
    if those inner hulls overlap, the original exact boxes also overlap.
    """
    if first.image_inner_bounds is None and second.image_inner_bounds is None:
        return False

    def inner(
        cell: EmbeddingCell, axis: int, translation: tuple[ExactScalar, ...] | None, /
    ) -> tuple[float, float]:
        if cell.image_inner_bounds is None:
            return cell.image_lower[axis], cell.image_upper[axis]
        lower, upper = cell.image_inner_bounds[axis]
        if translation is None:
            return lower, upper
        return (
            coefficient_endpoint(Fraction(lower) + translation[axis], upper=True),
            coefficient_endpoint(Fraction(upper) + translation[axis], upper=False),
        )

    for axis in range(len(first.image_lower)):
        first_inner = inner(first, axis, None)
        second_inner = inner(second, axis, second_translation)
        if first_inner[1] >= second_inner[0] and second_inner[1] >= first_inner[0]:
            continue
        first_exact = (
            (first.image_lower[axis], first.image_upper[axis])
            if first.image_inner_bounds is None
            else polynomial_bounds(
                first.proof_coordinates[axis], first.proof_domain, first.dimension
            )
        )
        second_exact = (
            (second.image_lower[axis], second.image_upper[axis])
            if second.image_inner_bounds is None
            else polynomial_bounds(
                second.proof_coordinates[axis], second.proof_domain, second.dimension
            )
        )
        if first_exact[1] < second_exact[0] or second_exact[1] < first_exact[0]:
            return True
    return False


def _strict_image_separation(
    first: EmbeddingCell,
    second: EmbeddingCell,
    shadows: dict[int, CellShadow | None],
    /,
) -> bool:
    if (
        not first.coordinates
        or not second.coordinates
        or len(first.corner_images[0]) != len(second.corner_images[0])
    ):
        return False
    # Screened planes have provably overlapping outward projections; the
    # outcome is whether any candidate plane separates, so neither screening
    # nor the order of the surviving planes changes it.
    for normal in strict_separation_planes(first, second, shadows):
        if not any(_sign(value) for value in normal):
            continue
        try:
            first_expression = linear_combinations(first.proof_coordinates, (normal,))[0]
            second_expression = linear_combinations(second.proof_coordinates, (normal,))[
                0
            ]
            if first.proof_domain == "simplex" or second.proof_domain == "simplex":
                first_range = _image_bounds(
                    first_expression, first.proof_domain, first.dimension
                )
                second_range = _image_bounds(
                    second_expression, second.proof_domain, second.dimension
                )
                if first_range[1] < second_range[0] or second_range[1] < first_range[0]:
                    return True
            first_range = polynomial_bounds(
                first_expression, first.proof_domain, first.dimension
            )
            second_range = polynomial_bounds(
                second_expression, second.proof_domain, second.dimension
            )
        except (ValueError, ZeroDivisionError):
            continue
        if first_range[1] < second_range[0] or second_range[1] < first_range[0]:
            return True
    return False


def _solve_affine_values(
    points: tuple[tuple[Fraction, ...], ...],
    values: tuple[Fraction, ...],
    /,
) -> tuple[Fraction, ...] | None:
    if not points or len(points) != len(values):
        return None
    dimension = len(points[0])
    rows = [
        [Fraction(1), *point, value] for point, value in zip(points, values, strict=True)
    ]
    if any(len(point) != dimension for point in points):
        return None
    pivot_row = 0
    for column in range(dimension + 1):
        selected = next(
            (row for row in range(pivot_row, len(rows)) if rows[row][column]),
            None,
        )
        if selected is None:
            return None
        rows[pivot_row], rows[selected] = rows[selected], rows[pivot_row]
        pivot = rows[pivot_row][column]
        rows[pivot_row] = [value / pivot for value in rows[pivot_row]]
        for row in range(len(rows)):
            if row == pivot_row or not rows[row][column]:
                continue
            factor = rows[row][column]
            rows[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(rows[row], rows[pivot_row], strict=True)
            ]
        pivot_row += 1
    if any(not any(row[: dimension + 1]) and row[-1] for row in rows):
        return None
    coefficients = [Fraction(0) for _ in range(dimension + 1)]
    for row in rows:
        pivot = next(
            (column for column, value in enumerate(row[: dimension + 1]) if value),
            None,
        )
        if pivot is not None:
            coefficients[pivot] = row[-1]
    if any(
        coefficients[0]
        + sum(
            (
                coefficient * point[axis]
                for axis, coefficient in enumerate(coefficients[1:])
            ),
            Fraction(0),
        )
        != value
        for point, value in zip(points, values, strict=True)
    ):
        return None
    return tuple(coefficients)


def _reference_facet_factor(
    cell: EmbeddingCell, shared_ids: tuple[int, ...], /
) -> dict[tuple[int, ...], Fraction] | None:
    dimension = cell.dimension
    face_indices = next(
        (
            tuple(face)
            for face in cell.facet_routes
            if {cell.vertex_ids[index] for index in face} == set(shared_ids)
        ),
        None,
    )
    if face_indices is None:
        return None
    items = _reference_face_factor(cell.reference_vertices, face_indices, dimension)
    return None if items is None else dict(items)


@cache
def _reference_face_factor(
    reference_vertices: tuple[tuple[Fraction, ...], ...],
    face_indices: tuple[int, ...],
    dimension: int,
    /,
) -> tuple[tuple[tuple[int, ...], Fraction], ...] | None:
    """Return the affine reference factor vanishing on one face, once per face."""
    values = tuple(
        Fraction(0 if index in face_indices else 1)
        for index in range(len(reference_vertices))
    )
    coefficients = _solve_affine_values(reference_vertices, values)
    if coefficients is None:
        return None
    factor: dict[tuple[int, ...], Fraction] = {}
    zero = (0,) * dimension
    if coefficients[0]:
        factor[zero] = coefficients[0]
    for axis, coefficient in enumerate(coefficients[1:]):
        if coefficient:
            exponent = tuple(int(index == axis) for index in range(dimension))
            factor[exponent] = coefficient
    return tuple(factor.items()) or None


def _reference_edge_factors(
    cell: EmbeddingCell, shared_ids: tuple[int, ...], /
) -> (
    tuple[
        dict[tuple[int, ...], Fraction],
        dict[tuple[int, ...], Fraction],
    ]
    | None
):
    """Return the two nonnegative reference-face factors that define an edge."""
    if len(shared_ids) != 2:
        return None
    try:
        shared_vertices = {cell.vertex_ids.index(identifier) for identifier in shared_ids}
    except ValueError:
        return None
    common_vertices = set(range(len(cell.vertex_ids)))
    factors: list[dict[tuple[int, ...], Fraction]] = []
    for face in cell.facet_routes:
        face_vertices = set(face)
        if not shared_vertices <= face_vertices:
            continue
        face_ids = tuple(cell.vertex_ids[index] for index in face)
        factor = _reference_facet_factor(cell, face_ids)
        if factor is None:
            return None
        factors.append(factor)
        common_vertices.intersection_update(face_vertices)
    if len(factors) != 2 or common_vertices != shared_vertices:
        return None
    return factors[0], factors[1]


def _reference_vertex_factors(
    cell: EmbeddingCell, vertex_id: int, /
) -> (
    tuple[
        dict[tuple[int, ...], Fraction],
        dict[tuple[int, ...], Fraction],
        dict[tuple[int, ...], Fraction],
    ]
    | None
):
    if cell.dimension != 3:
        return None
    try:
        shared_vertex = cell.vertex_ids.index(vertex_id)
    except ValueError:
        return None
    common_vertices = set(range(len(cell.vertex_ids)))
    factors: list[dict[tuple[int, ...], Fraction]] = []
    for face in cell.facet_routes:
        face_vertices = set(face)
        if shared_vertex not in face_vertices:
            continue
        face_ids = tuple(cell.vertex_ids[index] for index in face)
        factor = _reference_facet_factor(cell, face_ids)
        if factor is None:
            return None
        factors.append(factor)
        common_vertices.intersection_update(face_vertices)
    if len(factors) != 3 or common_vertices != {shared_vertex}:
        return None
    return factors[0], factors[1], factors[2]


def _divide_by_linear_factor(
    polynomial: Mapping[tuple[int, ...], ExactScalar],
    factor: Mapping[tuple[int, ...], ExactScalar],
    /,
) -> (
    tuple[
        dict[tuple[int, ...], ExactScalar],
        dict[tuple[int, ...], ExactScalar],
    ]
    | None
):
    if not factor:
        return None
    dimension = len(next(iter(factor)))
    axis = next(
        (
            index
            for index in range(dimension)
            if factor.get(tuple(int(item == index) for item in range(dimension)), 0)
        ),
        None,
    )
    if axis is None:
        return None
    leading = factor[tuple(int(index == axis) for index in range(dimension))]
    remainder = dict(polynomial)
    quotient: dict[tuple[int, ...], ExactScalar] = {}
    while True:
        degree = max((index[axis] for index in remainder), default=0)
        if degree == 0:
            break
        quotient_term = {
            tuple(
                value - int(index == axis)
                for value, index in zip(exponent, range(dimension), strict=True)
            ): coefficient / leading
            for exponent, coefficient in remainder.items()
            if exponent[axis] == degree
        }
        quotient = add(quotient, quotient_term)
        remainder = subtract(remainder, multiply(quotient_term, factor))
    return quotient, remainder


def _strict_control_sign(
    polynomial: Mapping[tuple[int, ...], ExactScalar],
    domain: BernsteinDomain,
    dimension: int,
    /,
) -> int | None:
    controls = bernstein_coefficients(polynomial, domain, dimension)
    if controls and all(_sign(value) > 0 for value in controls):
        return 1
    if controls and all(_sign(value) < 0 for value in controls):
        return -1
    return None


def _nonnegative_control_sign(
    polynomial: Mapping[tuple[int, ...], ExactScalar],
    domain: BernsteinDomain,
    dimension: int,
    /,
) -> tuple[int, bool] | None:
    """Prove a weak polynomial sign and whether its exact controls are strict."""
    return _nonnegative_signs(
        tuple(
            _sign(value)
            for value in bernstein_coefficients(polynomial, domain, dimension)
        )
    )


def _nonnegative_signs(signs: tuple[int, ...], /) -> tuple[int, bool] | None:
    """Return the weak sign of exact controls and whether every one is strict."""
    if not signs:
        return None
    if all(value >= 0 for value in signs):
        if not any(signs):
            return 0, False
        return 1, all(value > 0 for value in signs)
    if all(value <= 0 for value in signs):
        if not any(signs):
            return 0, False
        return -1, all(value < 0 for value in signs)
    return None


def _stratum_side_sign(
    cell: EmbeddingCell,
    residual: Expression,
    factor: dict[tuple[int, ...], Fraction],
    /,
) -> int | None:
    if isinstance(residual, RationalPolynomial):
        numerator = dict(residual.numerator)
        denominator = dict(residual.denominator)
    else:
        numerator = dict(residual)
        denominator = constant(1, cell.dimension)
    proof_denominator = _proof_polynomial(cell, denominator)
    if not isinstance(proof_denominator, dict):
        return None
    domain = cell.proof_domain
    denominator_sign = _strict_control_sign(proof_denominator, domain, cell.dimension)
    if denominator_sign is None:
        return None
    while numerator:
        proof_numerator = _proof_polynomial(cell, numerator)
        if not isinstance(proof_numerator, dict):
            return None
        sign = _strict_control_sign(proof_numerator, domain, cell.dimension)
        if sign is not None:
            return sign * denominator_sign
        division = _divide_by_linear_factor(numerator, factor)
        if division is None:
            return None
        numerator, remainder = division
        if remainder:
            return None
    return None


def _edge_residual_side_sign(
    cell: EmbeddingCell,
    residual: Expression,
    first_factor: dict[tuple[int, ...], Fraction],
    second_factor: dict[tuple[int, ...], Fraction],
    /,
) -> tuple[int, bool] | None:
    """Certify residual sign via exact two-facet quotient controls."""
    if isinstance(residual, RationalPolynomial):
        numerator = dict(residual.numerator)
        denominator = dict(residual.denominator)
    else:
        numerator = dict(residual)
        denominator = constant(1, cell.dimension)
    proof_denominator = _proof_polynomial(cell, denominator)
    if not isinstance(proof_denominator, dict):
        return None
    domain = cell.proof_domain
    denominator_sign = _strict_control_sign(proof_denominator, domain, cell.dimension)
    if denominator_sign is None:
        return None
    for first, second in (
        (first_factor, second_factor),
        (second_factor, first_factor),
    ):
        first_axis = next(
            (
                axis
                for axis in range(cell.dimension)
                if first.get(tuple(int(index == axis) for index in range(cell.dimension)))
            ),
            None,
        )
        if first_axis is None:
            continue
        first_exponent = tuple(
            int(index == first_axis) for index in range(cell.dimension)
        )
        alpha = second.get(first_exponent, Fraction(0)) / first[first_exponent]
        restricted_second = subtract(second, scale(first, alpha))
        if not isinstance(restricted_second, dict) or not restricted_second:
            continue
        first_division = _divide_by_linear_factor(numerator, first)
        if first_division is None:
            continue
        first_quotient, remainder = first_division
        second_division = _divide_by_linear_factor(remainder, restricted_second)
        if second_division is None:
            continue
        second_quotient, residual_remainder = second_division
        if residual_remainder:
            continue
        adjusted_first = subtract(first_quotient, scale(second_quotient, alpha))
        if not isinstance(adjusted_first, dict):
            continue
        proof_first = _proof_polynomial(cell, adjusted_first)
        proof_second = _proof_polynomial(cell, second_quotient)
        if not isinstance(proof_first, dict) or not isinstance(proof_second, dict):
            continue
        first_result = _nonnegative_control_sign(proof_first, domain, cell.dimension)
        second_result = _nonnegative_control_sign(proof_second, domain, cell.dimension)
        if first_result is None or second_result is None:
            continue
        directions = tuple(
            direction for direction, _ in (first_result, second_result) if direction
        )
        if not directions or any(value != directions[0] for value in directions[1:]):
            continue
        return (
            directions[0] * denominator_sign,
            first_result[1] and second_result[1],
        )
    return None


class _ComposedMonomials:
    """Exact composition through one fixed polynomial argument map.

    Composition is linear in the composed polynomial, so each monomial image is
    formed once and every later polynomial is the exact linear combination of
    cached images.
    """

    __slots__ = ("_arguments", "_images")

    def __init__(
        self, arguments: tuple[Mapping[tuple[int, ...], ExactScalar], ...], /
    ) -> None:
        self._arguments = arguments
        self._images: dict[tuple[int, ...], dict[tuple[int, ...], ExactScalar]] = {}

    def compose(
        self, polynomial: Mapping[tuple[int, ...], ExactScalar], /
    ) -> dict[tuple[int, ...], ExactScalar]:
        result: dict[tuple[int, ...], ExactScalar] = {}
        for exponent, coefficient in polynomial.items():
            image = self._images.get(exponent)
            if image is None:
                composed = compose_expression({exponent: Fraction(1)}, self._arguments)
                if not isinstance(composed, dict):
                    raise ValueError("Polynomial arguments composed to a rational map.")
                image = composed
                self._images[exponent] = image
            for target, value in image.items():
                result[target] = result.get(target, Fraction(0)) + coefficient * value
        return {target: value for target, value in result.items() if value}


def _factor_quotients(
    transformed: Mapping[tuple[int, ...], ExactScalar], dimension: int, /
) -> list[dict[tuple[int, ...], ExactScalar]]:
    """Split the nonconstant part as ``sum(t_axis * quotient_axis)``.

    Each monomial is assigned to its first factor coordinate with a positive
    power; this projection is linear in ``transformed``.
    """
    quotients: list[dict[tuple[int, ...], ExactScalar]] = [{} for _ in range(dimension)]
    for exponent, coefficient in transformed.items():
        axis = next((index for index, power in enumerate(exponent) if power), None)
        if axis is None:
            continue
        quotient_exponent = tuple(
            power - int(index == axis) for index, power in enumerate(exponent)
        )
        quotients[axis] = add(quotients[axis], {quotient_exponent: coefficient})
    return quotients


@dataclass(frozen=True, slots=True)
class _VertexLinearResidual:
    """Exact residual quotients of one cell corner as linear maps of a normal.

    For the residual ``n . x - n . corner`` every step of the corner side
    proof before Bernstein conversion is linear in ``n``: ``constants`` are the
    coordinate components' constant terms in facet factor coordinates, and
    ``rows[axis][component]`` their reference quotients. ``controls`` holds the
    exact Bernstein controls of each row at the per-axis common ``degrees``;
    the controls of ``n @ rows`` at that degree are ``n @ controls``.

    ``scaled`` holds, per axis for rational rows, the monomial exponents and
    the row coefficients and controls times one positive common denominator.
    Signs of their integer combinations with a positive integer multiple of a
    rational normal are the signs of the exact combinations.
    """

    constants: tuple[ExactScalar, ...]
    rows: tuple[tuple[dict[tuple[int, ...], ExactScalar], ...], ...]
    degrees: tuple[tuple[int, ...], ...]
    controls: tuple[tuple[tuple[ExactScalar, ...], ...], ...]
    scaled: (
        tuple[
            tuple[
                tuple[tuple[int, ...], ...],
                tuple[tuple[int, ...], ...],
                tuple[tuple[int, ...], ...],
            ],
            ...,
        ]
        | None
    )


_ONE = Fraction(1)


def _scaled_axis(
    rows: tuple[dict[tuple[int, ...], ExactScalar], ...],
    controls: tuple[tuple[ExactScalar, ...], ...],
    /,
) -> (
    tuple[
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, ...], ...],
    ]
    | None
):
    coefficients = _rationals(tuple(value for row in rows for value in row.values()))
    scaled_controls = tuple(_rationals(row) for row in controls)
    if coefficients is None or any(row is None for row in scaled_controls):
        return None
    scale_ = lcm(
        *(value.denominator for value in coefficients),
        *(value.denominator for row in scaled_controls if row for value in row),
    )
    exponents = tuple(sorted({exponent for row in rows for exponent in row}))

    def integer(value: ExactScalar, /) -> int:
        return (cast(Fraction, value) * scale_).numerator

    return (
        exponents,
        tuple(
            tuple(integer(row.get(exponent, Fraction(0))) for exponent in exponents)
            for row in rows
        ),
        tuple(tuple(integer(value) for value in row) for row in controls),
    )


def _rationals(values: tuple[ExactScalar, ...], /) -> tuple[Fraction, ...] | None:
    """Return the values when every one is rational."""
    result: list[Fraction] = []
    for value in values:
        if not isinstance(value, Fraction):
            return None
        result.append(value)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class _VertexResidualFrame:
    """Coordinates of one cell corner given by its three incident facet factors.

    ``to_factor_coordinates`` rewrites reference polynomials in the facet
    factor coordinates (the exact inverse affine map); ``to_reference`` maps
    factor-coordinate polynomials back to reference coordinates. Both depend
    only on the cell and corner, so every candidate separating normal reuses
    them.

    ``screen`` holds, per factor quotient, binary64 shadows of the exact
    Bernstein controls of each coordinate component's quotient, elevated to
    one common degree (rows: components, columns: controls). The quotient
    controls for a normal ``n`` are ``n @ rows`` exactly at that degree, and
    elevated controls are convex combinations of the least-degree controls the
    exact proof uses. A normal whose shadow controls have a sign beyond a
    rigorous rounding bound therefore fails the exact strict proof and is
    skipped without changing which normal the exact proof accepts first.
    ``linear`` holds the same quotients exactly for polynomial coordinates.
    """

    to_factor_coordinates: _ComposedMonomials
    to_reference: _ComposedMonomials
    screen: tuple[tuple[NDArray[np.float64], NDArray[np.float64]], ...] | None
    linear: _VertexLinearResidual | None


def _vertex_residual_rows(
    cell: EmbeddingCell,
    to_factor_coordinates: _ComposedMonomials,
    to_reference: _ComposedMonomials,
    /,
) -> (
    tuple[
        tuple[tuple[NDArray[np.float64], NDArray[np.float64]], ...] | None,
        _VertexLinearResidual,
    ]
    | None
):
    dimension = cell.dimension
    components = cell.coordinates
    if (
        cell.pyramid_normalizations is not None
        or cell.kind == "pyramid"
        or len(components) != 3
        or not all(isinstance(component, dict) for component in components)
    ):
        return None
    domain = cell.proof_domain
    zero = (0,) * dimension
    constants: list[ExactScalar] = []
    rows_by_axis: list[list[dict[tuple[int, ...], ExactScalar]]] = [
        [] for _ in range(dimension)
    ]
    for component in components:
        transformed = to_factor_coordinates.compose(cast(dict, component))
        constants.append(transformed.get(zero, Fraction(0)))
        quotients = _factor_quotients(transformed, dimension)
        for axis, quotient in enumerate(quotients):
            rows_by_axis[axis].append(to_reference.compose(quotient))
    screen: list[tuple[NDArray[np.float64], NDArray[np.float64]]] | None = []
    common_degrees: list[tuple[int, ...]] = []
    exact_controls: list[tuple[tuple[ExactScalar, ...], ...]] = []
    for rows in rows_by_axis:
        degrees = tuple(bernstein_degree(row, domain, dimension) for row in rows)
        degree = tuple(max(values) for values in zip(*degrees, strict=True))
        controls = tuple(
            bernstein_coefficients(row, domain, dimension, degree=degree) for row in rows
        )
        common_degrees.append(degree)
        exact_controls.append(controls)
        if screen is None:
            continue
        shadows = np.asarray(
            tuple(tuple(float(value) for value in row) for row in controls),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(shadows)):
            screen = None
            continue
        screen.append((shadows, np.abs(shadows)))
    axis_rows = tuple(tuple(rows) for rows in rows_by_axis)
    axis_controls = tuple(exact_controls)
    scaled_axes = tuple(
        _scaled_axis(rows, controls)
        for rows, controls in zip(axis_rows, axis_controls, strict=True)
    )
    linear = _VertexLinearResidual(
        tuple(constants),
        axis_rows,
        tuple(common_degrees),
        axis_controls,
        None
        if any(axis is None for axis in scaled_axes)
        else tuple(axis for axis in scaled_axes if axis is not None),
    )
    return None if screen is None else tuple(screen), linear


def _integer_direction(normal: tuple[ExactScalar, ...], /) -> tuple[int, ...] | None:
    """Return a positive integer multiple of a rational vector."""
    values = _rationals(normal)
    if values is None:
        return None
    scale_ = lcm(*(value.denominator for value in values))
    return tuple((value * scale_).numerator for value in values)


def _linear_axis_controls(
    normal: tuple[ExactScalar, ...],
    rows: tuple[dict[tuple[int, ...], ExactScalar], ...],
    degree: tuple[int, ...],
    controls: tuple[tuple[ExactScalar, ...], ...],
    domain: BernsteinDomain,
    dimension: int,
    /,
) -> tuple[ExactScalar, ...]:
    combined: dict[tuple[int, ...], ExactScalar] = {}
    for value, row in zip(normal, rows, strict=True):
        if not _sign(value):
            continue
        for exponent, coefficient in row.items():
            combined[exponent] = combined.get(exponent, Fraction(0)) + value * coefficient
    polynomial = {
        exponent: coefficient
        for exponent, coefficient in combined.items()
        if _sign(coefficient)
    }
    if bernstein_degree(polynomial, domain, dimension) != degree:
        return bernstein_coefficients(polynomial, domain, dimension)
    return tuple(
        sum(
            (
                value * row[index]
                for value, row in zip(normal, controls, strict=True)
                if _sign(value)
            ),
            Fraction(0),
        )
        for index in range(len(controls[0]))
    )


def _vertex_linear_side_sign(
    linear: _VertexLinearResidual,
    normal: tuple[ExactScalar, ...],
    offset: ExactScalar,
    domain: BernsteinDomain,
    dimension: int,
    /,
) -> tuple[int, bool] | None:
    """Decide `_vertex_residual_side_sign` of ``n . x - offset`` from linear rows.

    The quotient polynomials and, at the common degree, their controls are the
    exact linear images of the cached rows, so every sign equals the one the
    composed residual yields; a lower least degree recomputes its controls.
    Rational normals combine the integer-scaled rows, which preserves signs.
    """
    constant_term = (
        sum(
            (value * term for value, term in zip(normal, linear.constants, strict=True)),
            Fraction(0),
        )
        - offset
    )
    if _sign(constant_term):
        return None
    direction = None if linear.scaled is None else _integer_direction(normal)
    verified: list[tuple[int, bool]] = []
    for axis, (rows, degree, controls) in enumerate(
        zip(linear.rows, linear.degrees, linear.controls, strict=True)
    ):
        signs: tuple[int, ...] | None = None
        if direction is not None and linear.scaled is not None:
            exponents, coefficients, scaled_controls = linear.scaled[axis]
            support = {
                exponent: _ONE
                for index, exponent in enumerate(exponents)
                if sum(
                    weight * row[index]
                    for weight, row in zip(direction, coefficients, strict=True)
                )
            }
            if bernstein_degree(support, domain, dimension) == degree:
                totals = (
                    sum(
                        weight * row[index]
                        for weight, row in zip(direction, scaled_controls, strict=True)
                    )
                    for index in range(len(scaled_controls[0]))
                )
                signs = tuple((total > 0) - (total < 0) for total in totals)
        if signs is None:
            signs = tuple(
                _sign(value)
                for value in _linear_axis_controls(
                    normal, rows, degree, controls, domain, dimension
                )
            )
        result = _nonnegative_signs(signs)
        if result is None:
            return None
        verified.append(result)
    directions = tuple(result[0] for result in verified if result[0])
    if not directions or any(value != directions[0] for value in directions[1:]):
        return None
    return directions[0], all(result[1] for result in verified)


def _screened_sides(
    screen: tuple[tuple[NDArray[np.float64], NDArray[np.float64]], ...],
    normals: NDArray[np.float64],
    magnitude: NDArray[np.float64],
    /,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return, per normal row, whether a strict positive/negative side survives.

    A side is excluded only when some shadow control has the opposite sign
    beyond a rigorous bound on the rounding of the normal (its envelope
    ``magnitude``), the controls and the three-term dot product; nonfinite
    rows exclude nothing.
    """
    positive = np.ones((normals.shape[0],), dtype=np.bool_)
    negative = np.ones((normals.shape[0],), dtype=np.bool_)
    for shadows, absolute in screen:
        values = normals @ shadows
        bound = shadow_bound(magnitude, absolute)
        undecided = ~(np.isfinite(values) & np.isfinite(bound)).all(axis=1)
        positive &= undecided | (values > -bound).all(axis=1)
        negative &= undecided | (values < bound).all(axis=1)
    return positive, negative


def _vertex_side_screen(
    first: _VertexResidualFrame, second: _VertexResidualFrame, /
) -> NormalScreen:
    """Admit every normal for which opposite strict sides are not excluded."""
    first_screen, second_screen = first.screen, second.screen
    if first_screen is None or second_screen is None:
        return admit_all

    def screen(
        normals: NDArray[np.float64], magnitude: NDArray[np.float64], /
    ) -> NDArray[np.bool_]:
        if normals.shape[1] != 3:
            return np.ones(normals.shape[0], dtype=np.bool_)
        first_positive, first_negative = _screened_sides(first_screen, normals, magnitude)
        second_positive, second_negative = _screened_sides(
            second_screen, normals, magnitude
        )
        return (first_positive & second_negative) | (first_negative & second_positive)

    return screen


def _vertex_residual_frame(
    cell: EmbeddingCell, vertex_id: int, /
) -> _VertexResidualFrame | None:
    factors = _reference_vertex_factors(cell, vertex_id)
    if factors is None:
        return None
    maps = _vertex_factor_maps(
        tuple(tuple(factor.items()) for factor in factors), cell.dimension
    )
    if maps is None:
        return None
    to_factor_coordinates, to_reference = maps
    try:
        prepared = _vertex_residual_rows(cell, to_factor_coordinates, to_reference)
    except (ArithmeticError, OverflowError, TypeError, ValueError):
        prepared = None
    screen, linear = (None, None) if prepared is None else prepared
    return _VertexResidualFrame(to_factor_coordinates, to_reference, screen, linear)


@cache
def _vertex_factor_maps(
    factor_items: tuple[tuple[tuple[tuple[int, ...], Fraction], ...], ...],
    dimension: int,
    /,
) -> tuple[_ComposedMonomials, _ComposedMonomials] | None:
    """Return the exact facet-factor coordinate maps of one reference corner.

    The maps depend only on the reference factors, so every cell corner with
    the same factors shares them and their memoized monomial images.
    """
    factors = tuple(dict(items) for items in factor_items)
    factor_expressions: tuple[Expression, ...] = tuple(
        scale(factor, Fraction(1)) for factor in factors
    )
    try:
        affine_factors = affine_map(factor_expressions, dimension)
        if affine_factors is None:
            return None
        offsets, matrix = affine_factors
        identity: tuple[tuple[ExactScalar, ...], ...] = tuple(
            tuple(Fraction(int(row == column)) for column in range(dimension))
            for row in range(dimension)
        )
        inverse = solve_exact(
            matrix,
            identity,
            singular_error=_SingularReferenceFactorMap,
        )
    except (_SingularReferenceFactorMap, ValueError, ZeroDivisionError):
        return None
    shifted_variables = tuple(
        subtract(variable, constant(offset, dimension))
        for variable, offset in zip(axes(dimension), offsets, strict=True)
    )
    inverse_arguments = linear_combinations(shifted_variables, inverse)
    return _ComposedMonomials(inverse_arguments), _ComposedMonomials(factors)


def _vertex_residual_side_sign(
    cell: EmbeddingCell,
    residual: Expression,
    frame: _VertexResidualFrame,
    /,
) -> tuple[int, bool] | None:
    if isinstance(residual, RationalPolynomial):
        numerator = dict(residual.numerator)
        denominator = dict(residual.denominator)
    else:
        numerator = dict(residual)
        denominator = constant(1, cell.dimension)
    proof_denominator = _proof_polynomial(cell, denominator)
    if not isinstance(proof_denominator, dict):
        return None
    domain = cell.proof_domain
    denominator_sign = _strict_control_sign(proof_denominator, domain, cell.dimension)
    if denominator_sign is None:
        return None
    dimension = cell.dimension
    transformed = frame.to_factor_coordinates.compose(numerator)
    zero = (0,) * dimension
    if transformed.get(zero, Fraction(0)):
        return None
    quotients = _factor_quotients(transformed, dimension)
    reference_quotients = tuple(
        frame.to_reference.compose(quotient) for quotient in quotients
    )
    proof_coefficients = tuple(
        _proof_polynomial(cell, expression) for expression in reference_quotients
    )
    if any(not isinstance(expression, dict) for expression in proof_coefficients):
        return None
    results = tuple(
        _nonnegative_control_sign(expression, domain, dimension)
        for expression in proof_coefficients
        if isinstance(expression, dict)
    )
    verified: list[tuple[int, bool]] = []
    for result in results:
        if result is None:
            return None
        verified.append(result)
    directions = tuple(result[0] for result in verified if result[0])
    if not directions or any(value != directions[0] for value in directions[1:]):
        return None
    return directions[0] * denominator_sign, all(result[1] for result in verified)


# A Mersenne prime: full column rank of the reduced matrix proves full rank
# over the rationals, since a nonzero maximal minor modulo p is nonzero.
_RANK_PRIME = (1 << 61) - 1


def _full_column_rank_modulo_prime(
    rows: Sequence[Mapping[int, ExactScalar]], columns: int, /
) -> bool:
    """Whether the rational sparse matrix provably has full column rank.

    `False` only means the modular test did not prove it (radical entries,
    denominators divisible by the prime, or rank lost modulo the prime).
    """
    if len(rows) < columns:
        return False
    reduced: list[dict[int, int]] = []
    for row in rows:
        entries: dict[int, int] = {}
        for column, value in row.items():
            if not isinstance(value, Fraction) or value.denominator % _RANK_PRIME == 0:
                return False
            residue = (
                value.numerator * pow(value.denominator, -1, _RANK_PRIME)
            ) % _RANK_PRIME
            if residue:
                entries[column] = residue
        if entries:
            reduced.append(entries)
    for column in range(columns):
        pivot = next((index for index, row in enumerate(reduced) if column in row), None)
        if pivot is None:
            return False
        pivot_row = reduced.pop(pivot)
        inverse = pow(pivot_row[column], -1, _RANK_PRIME)
        for index, row in enumerate(reduced):
            factor = row.get(column)
            if factor is None:
                continue
            scale_ = factor * inverse % _RANK_PRIME
            updated = dict(row)
            for key, value in pivot_row.items():
                residue = (updated.get(key, 0) - scale_ * value) % _RANK_PRIME
                if residue:
                    updated[key] = residue
                else:
                    updated.pop(key, None)
            reduced[index] = updated
    return True


def _rational_markowitz_nullspace(
    rows: Sequence[Mapping[int, ExactScalar]], columns: int, /
) -> tuple[Fraction, ...] | Literal[False] | None:
    """The canonical nullspace vector of `factor_exact_sparse` for nullity one.

    Replays its deterministic Markowitz pivot selection on content-reduced
    integer rows. Each integer row is a nonzero multiple of the rational row it
    replaces, so every exact zero pattern, pivot and therefore the free column
    agree; the nullspace vector with that free entry one is unique. `False`
    when the rank is not `columns - 1`, `None` for non-rational entries.
    """
    integer_rows: list[dict[int, int]] = []
    for row in rows:
        rationals = {
            column: value for column, value in row.items() if isinstance(value, Fraction)
        }
        if len(rationals) != len(row):
            return None
        common = lcm(*(value.denominator for value in rationals.values()))
        integer_rows.append(
            {
                column: value.numerator * (common // value.denominator)
                for column, value in rationals.items()
                if value
            }
        )
    row_count = len(integer_rows)
    row_ids = list(range(row_count))
    remaining = set(range(columns))
    pivot_columns: list[int] = []
    pivot_row = 0
    while pivot_row < row_count:
        row_degrees: dict[int, int] = {}
        incidence: dict[int, list[int]] = defaultdict(list)
        for index in range(pivot_row, row_count):
            degree = 0
            for key in integer_rows[index]:
                if key in remaining:
                    degree += 1
                    incidence[key].append(index)
            row_degrees[index] = degree
        best: tuple[tuple[int, int, int, int, int], int, int] | None = None
        for column, incident in incidence.items():
            column_degree = len(incident)
            for index in incident:
                row_degree = row_degrees[index]
                candidate = (
                    (
                        (row_degree - 1) * (column_degree - 1),
                        row_degree,
                        column_degree,
                        column,
                        row_ids[index],
                    ),
                    column,
                    index,
                )
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            break
        _, column, selected = best
        remaining.remove(column)
        integer_rows[pivot_row], integer_rows[selected] = (
            integer_rows[selected],
            integer_rows[pivot_row],
        )
        row_ids[pivot_row], row_ids[selected] = row_ids[selected], row_ids[pivot_row]
        pivot = integer_rows[pivot_row]
        divisor = pivot[column]
        for index in range(pivot_row + 1, row_count):
            other = integer_rows[index]
            factor = other.get(column)
            if factor is None:
                continue
            reduced = {}
            for key in set(other) | set(pivot):
                value = divisor * other.get(key, 0) - factor * pivot.get(key, 0)
                if value:
                    reduced[key] = value
            content = gcd(*reduced.values()) if reduced else 1
            integer_rows[index] = (
                {key: value // content for key, value in reduced.items()}
                if content > 1
                else reduced
            )
        pivot_columns.append(column)
        pivot_row += 1
    if len(pivot_columns) != columns - 1:
        return False
    free_column = next(column for column in range(columns) if column in remaining)
    vector = [Fraction(0) for _ in range(columns)]
    vector[free_column] = Fraction(1)
    for index in range(len(pivot_columns) - 1, -1, -1):
        column = pivot_columns[index]
        row = integer_rows[index]
        vector[column] = (
            Fraction(
                -sum(
                    (value * vector[key] for key, value in row.items() if key != column),
                    Fraction(0),
                )
            )
            / row[column]
        )
    return tuple(vector)


def _implicit_facet_relation(
    trace: tuple[Expression, ...], /
) -> dict[tuple[int, ...], ExactScalar] | None:
    coordinates = tuple(
        expression for expression in trace if isinstance(expression, dict)
    )
    if len(coordinates) != 3 or any(
        len(exponent) != 2 for expression in coordinates for exponent in expression
    ):
        return None
    degree = max(
        (sum(exponent) for expression in coordinates for exponent in expression),
        default=0,
    )
    if degree == 0:
        return None
    degree_u = max(
        (exponent[0] for expression in coordinates for exponent in expression),
        default=0,
    )
    degree_v = max(
        (exponent[1] for expression in coordinates for exponent in expression),
        default=0,
    )
    relation_degree_bound = degree * degree
    if degree_u and degree_v:
        relation_degree_bound = min(relation_degree_bound, 2 * degree_u * degree_v)
    # Each monomial image is the image of a lower monomial times one coordinate,
    # formed once across every relation degree.
    images: dict[tuple[int, int, int], dict[tuple[int, ...], ExactScalar]] = {
        (0, 0, 0): {(0, 0): Fraction(1)}
    }

    def image(exponent: tuple[int, int, int], /) -> dict[tuple[int, ...], ExactScalar]:
        value = images.get(exponent)
        if value is None:
            axis = next(index for index, power_ in enumerate(exponent) if power_)
            lower = list(exponent)
            lower[axis] -= 1
            value = multiply(image((lower[0], lower[1], lower[2])), coordinates[axis])
            images[exponent] = value
        return value

    for relation_degree in range(1, relation_degree_bound + 1):
        monomials = tuple(
            (first, second, third)
            for first, second, third in product(range(relation_degree + 1), repeat=3)
            if first + second + third <= relation_degree
        )
        parameter_polynomials = tuple(image(exponent) for exponent in monomials)
        parameter_exponents = tuple(
            sorted(
                {
                    exponent
                    for expression in parameter_polynomials
                    for exponent in expression
                }
            )
        )
        if not parameter_exponents:
            return None
        rows = tuple(
            {
                column: coefficient
                for column, expression in enumerate(parameter_polynomials)
                if (coefficient := expression.get(parameter_exponent, Fraction(0)))
            }
            for parameter_exponent in parameter_exponents
        )
        if _full_column_rank_modulo_prime(rows, len(monomials)):
            continue
        integer_nullspace = _rational_markowitz_nullspace(rows, len(monomials))
        if integer_nullspace is None:
            factorization = factor_exact_sparse(rows, len(monomials))
            if factorization.evidence.rank != len(monomials) - 1:
                continue
            nullspace = factorization.nullspace_basis()
            if len(nullspace) != 1:
                continue
            vector = nullspace[0]
        elif integer_nullspace is False:
            continue
        else:
            vector = integer_nullspace
        # The composed relation's coefficient at each parameter exponent is that
        # row's product with the relation coefficients.
        if any(
            sum(
                (coefficient * vector[column] for column, coefficient in row.items()),
                Fraction(0),
            )
            for row in rows
        ):
            continue
        return {
            exponent: coefficient
            for exponent, coefficient in zip(monomials, vector, strict=True)
            if coefficient
        }
    return None


def _facet_residual_side_sign(
    cell: EmbeddingCell,
    residual: Expression,
    factor: dict[tuple[int, ...], Fraction],
    /,
) -> tuple[int, bool] | None:
    if isinstance(residual, RationalPolynomial):
        numerator = dict(residual.numerator)
        denominator = dict(residual.denominator)
    else:
        numerator = dict(residual)
        denominator = constant(1, cell.dimension)
    proof_denominator = _proof_polynomial(cell, denominator)
    if not isinstance(proof_denominator, dict):
        return None
    domain = cell.proof_domain
    denominator_sign = _strict_control_sign(proof_denominator, domain, cell.dimension)
    if denominator_sign is None:
        return None
    while numerator:
        division = _divide_by_linear_factor(numerator, factor)
        if division is None:
            return None
        quotient, remainder = division
        if remainder or not quotient:
            return None
        proof_quotient = _proof_polynomial(cell, quotient)
        if not isinstance(proof_quotient, dict):
            return None
        sign = _strict_control_sign(proof_quotient, domain, cell.dimension)
        if sign is not None:
            return sign * denominator_sign, True
        numerator = quotient
    return None


def _interior_residual_signs(
    cell: EmbeddingCell, relation: Mapping[tuple[int, ...], ExactScalar], /
) -> frozenset[int] | None:
    """Exact signs of ``relation(cell map)`` at fixed interior reference points.

    The facet factor is positive inside the reference cell, so a strict residual
    side sign proven by `_facet_residual_side_sign` equals the residual's sign at
    every interior point. `None` when a point evaluation is undefined or the
    proof polynomial is not the reference map itself.
    """
    if cell.pyramid_normalizations is not None or cell.kind == "pyramid":
        return None
    references = cell.reference_vertices
    count = len(references)
    center = tuple(
        sum((reference[axis] for reference in references), Fraction(0)) / count
        for axis in range(cell.dimension)
    )
    points = (
        center,
        *(
            tuple(
                (center[axis] + 3 * reference[axis]) / 4 for axis in range(cell.dimension)
            )
            for reference in references
        ),
    )
    signs: set[int] = set()
    try:
        for point in points:
            image = tuple(
                evaluate_expression(expression, point) for expression in cell.coordinates
            )
            signs.add(_sign(evaluate_expression(relation, image)))
    except (ValueError, ZeroDivisionError):
        return None
    return frozenset(signs)


def _shared_curved_facet_separation(
    first: EmbeddingCell,
    second: EmbeddingCell,
    shared_ids: tuple[int, ...],
    /,
) -> tuple[dict[tuple[int, ...], ExactScalar], int, int] | None:
    if (
        first.dimension != 3
        or second.dimension != 3
        or len(shared_ids) not in (3, 4)
        or len(first.coordinates) != 3
        or len(second.coordinates) != 3
    ):
        return None
    ordered_ids = next(
        (
            tuple(first.vertex_ids[index] for index in face)
            for face in first.facet_routes
            if {first.vertex_ids[index] for index in face} == set(shared_ids)
        ),
        None,
    )
    if ordered_ids is None or not any(
        {second.vertex_ids[index] for index in face} == set(shared_ids)
        for face in second.facet_routes
    ):
        return None
    first_factor = _reference_facet_factor(first, shared_ids)
    second_factor = _reference_facet_factor(second, shared_ids)
    first_arguments = _trace_arguments(first, ordered_ids)
    second_arguments = _trace_arguments(second, ordered_ids)
    if (
        first_factor is None
        or second_factor is None
        or first_arguments is None
        or second_arguments is None
    ):
        return None
    first_trace = tuple(
        compose_expression(expression, first_arguments)
        for expression in first.coordinates
    )
    second_trace = tuple(
        compose_expression(expression, second_arguments)
        for expression in second.coordinates
    )
    if not all(
        expression_equal(left, right)
        for left, right in zip(first_trace, second_trace, strict=True)
    ):
        return None
    relation = _implicit_facet_relation(first_trace)
    if relation is None:
        return None
    # Opposite strict sides require each residual to keep one nonzero sign inside
    # its cell and the two signs to differ; exact interior samples refute that
    # without composing the relation through either cell map.
    first_samples = _interior_residual_signs(first, relation)
    second_samples = _interior_residual_signs(second, relation)
    if (
        first_samples is not None
        and second_samples is not None
        and (
            len(first_samples) != 1
            or len(second_samples) != 1
            or 0 in first_samples
            or 0 in second_samples
            or first_samples == second_samples
        )
    ):
        return None
    try:
        first_sign = _facet_residual_side_sign(
            first,
            compose_expression(relation, first.coordinates),
            first_factor,
        )
        second_sign = _facet_residual_side_sign(
            second,
            compose_expression(relation, second.coordinates),
            second_factor,
        )
    except (ValueError, ZeroDivisionError):
        return None
    if (
        first_sign is None
        or second_sign is None
        or first_sign[0] != -second_sign[0]
        or not first_sign[1]
        or not second_sign[1]
    ):
        return None
    return relation, first_sign[0], second_sign[0]


def _facet_plane_normal(
    directions: tuple[tuple[ExactScalar, ...], ...], ambient: int, /
) -> tuple[ExactScalar, ...] | None:
    """Return a normal of the hyperplane spanned by corner directions, if any."""
    if ambient == 2:
        return next(
            ((-value[1], value[0]) for value in directions if any(map(_sign, value))),
            None,
        )
    if ambient != 3:
        return None
    for left, right in combinations(directions, 2):
        normal = (
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        )
        if any(_sign(value) for value in normal):
            return normal
    return None


def _shared_facet_separation(
    first: EmbeddingCell,
    second: EmbeddingCell,
    shared_ids: tuple[int, ...],
    shadows: dict[int, CellShadow | None],
    /,
) -> bool:
    if not shared_ids or not first.coordinates or not second.coordinates:
        return False
    ordered_ids = next(
        (
            tuple(first.vertex_ids[index] for index in face)
            for face in first.facet_routes
            if {first.vertex_ids[index] for index in face} == set(shared_ids)
        ),
        None,
    )
    first_facet = _reference_facet_factor(first, shared_ids)
    second_facet = _reference_facet_factor(second, shared_ids)
    if (
        ordered_ids is None
        or first_facet is None
        or second_facet is None
        or not any(
            {second.vertex_ids[index] for index in face} == set(shared_ids)
            for face in second.facet_routes
        )
    ):
        return False
    common_point = first.corner_images[first.vertex_ids.index(min(shared_ids))]
    ambient = len(common_point)
    first_args = _trace_arguments(first, ordered_ids)
    second_args = _trace_arguments(second, ordered_ids)
    if first_args is None or second_args is None:
        return False
    # A separating plane must contain the exact facet trace, hence every facet
    # corner. Corners spanning a hyperplane fix the only such plane, which is
    # among the candidates as the normal of two corner differences; otherwise
    # candidates that cannot contain every corner are screened out.
    directions = tuple(
        tuple(point[axis] - common_point[axis] for axis in range(ambient))
        for point in (
            first.corner_images[first.vertex_ids.index(identifier)]
            for identifier in ordered_ids
        )
    )
    plane = _facet_plane_normal(directions, ambient)
    if plane is None:
        planes = screened_candidate_planes(
            first, second, shadows, orthogonal_screen(directions)
        )
    elif any(
        _sign(sum((plane[axis] * value[axis] for axis in range(ambient)), Fraction(0)))
        for value in directions
    ):
        return False
    else:
        planes = unique_projective_normals((plane,))
    for normal in planes:
        if len(normal) != ambient or not any(_sign(value) for value in normal):
            continue
        offset = sum(
            (normal[axis] * common_point[axis] for axis in range(ambient)),
            Fraction(0),
        )
        try:
            first_trace = compose_expression(
                _projected_expression(first, normal, offset), first_args
            )
            second_trace = compose_expression(
                _projected_expression(second, normal, offset), second_args
            )
            if not expression_equal(first_trace, {}) or not expression_equal(
                second_trace, {}
            ):
                continue
            first_sign = _stratum_side_sign(
                first,
                _projected_expression(first, normal, offset),
                first_facet,
            )
            second_sign = _stratum_side_sign(
                second,
                _projected_expression(second, normal, offset),
                second_facet,
            )
        except (ValueError, ZeroDivisionError):
            continue
        if first_sign is not None and second_sign == -first_sign:
            return True
    return False


def _shared_edge_separation(
    first: EmbeddingCell,
    second: EmbeddingCell,
    shared_ids: tuple[int, ...],
    shadows: dict[int, CellShadow | None],
    /,
) -> tuple[tuple[ExactScalar, ...], int, int, bool, bool] | None:
    if (
        first.dimension != 3
        or second.dimension != 3
        or len(shared_ids) != 2
        or not first.coordinates
        or not second.coordinates
        or not first.corner_images
        or not second.corner_images
        or len(first.corner_images[0]) != 3
        or len(second.corner_images[0]) != 3
    ):
        return None
    first_factors = _reference_edge_factors(first, shared_ids)
    second_factors = _reference_edge_factors(second, shared_ids)
    if first_factors is None or second_factors is None:
        return None
    ordered_ids = tuple(sorted(shared_ids))
    first_arguments = _trace_arguments(first, ordered_ids)
    second_arguments = _trace_arguments(second, ordered_ids)
    if first_arguments is None or second_arguments is None:
        return None
    common_point = first.corner_images[first.vertex_ids.index(ordered_ids[0])]
    edge_end = first.corner_images[first.vertex_ids.index(ordered_ids[1])]
    edge_direction = tuple(edge_end[axis] - common_point[axis] for axis in range(3))
    if not any(_sign(value) for value in edge_direction):
        return None
    first_trace = tuple(
        compose_expression(expression, first_arguments)
        for expression in first.coordinates
    )
    curve_polynomials = tuple(
        expression for expression in first_trace if isinstance(expression, dict)
    )
    if len(curve_polynomials) != 3:
        return None
    curve_degree = max(
        (exponent[0] for expression in curve_polynomials for exponent in expression),
        default=0,
    )
    curve_directions = tuple(
        tuple(expression.get((degree,), Fraction(0)) for expression in curve_polynomials)
        for degree in range(1, curve_degree + 1)
    )
    # Two independent polynomial coefficients determine the only plane that
    # can contain the complete edge trace.  Do not enumerate cell candidates
    # in that case: each admissible normal must be parallel to this one.
    trace_normal = None
    for left, right in combinations(curve_directions, 2):
        normal = (
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        )
        if any(_sign(value) for value in normal):
            trace_normal = normal
            break
    if trace_normal is not None:
        if any(
            _sign(
                sum(
                    (trace_normal[axis] * direction[axis] for axis in range(3)),
                    Fraction(0),
                )
            )
            for direction in curve_directions
        ):
            return None
        normals = unique_projective_normals((trace_normal,))
    else:
        # A straight edge leaves a family of planes; screen the candidates
        # against its exact direction before attempting full-polynomial proofs.
        normals = screened_candidate_planes(
            first, second, shadows, orthogonal_screen((edge_direction,))
        )
    # Normals only propose a plane; exact traces and full-polynomial signs prove it.
    for normal in normals:
        if (
            len(normal) != 3
            or not any(_sign(value) for value in normal)
            or sum(
                (normal[axis] * edge_direction[axis] for axis in range(3)),
                Fraction(0),
            )
            != 0
        ):
            continue
        offset = sum(
            (normal[axis] * common_point[axis] for axis in range(3)),
            Fraction(0),
        )
        first_projection = _projected_expression(first, normal, offset)
        second_projection = _projected_expression(second, normal, offset)
        try:
            if not expression_equal(
                compose_expression(first_projection, first_arguments), {}
            ) or not expression_equal(
                compose_expression(second_projection, second_arguments), {}
            ):
                continue
            first_sign = _edge_residual_side_sign(
                first, first_projection, first_factors[0], first_factors[1]
            )
            second_sign = _edge_residual_side_sign(
                second, second_projection, second_factors[0], second_factors[1]
            )
        except (ValueError, ZeroDivisionError):
            continue
        if first_sign is not None and second_sign is not None:
            first_direction, first_strict = first_sign
            second_direction, second_strict = second_sign
            if first_direction == -second_direction and first_strict and second_strict:
                return (
                    normal,
                    first_direction,
                    second_direction,
                    first_strict,
                    second_strict,
                )
    return None


def _physical_linear_form(
    coefficients: tuple[
        CoordinateExactScalar, CoordinateExactScalar, CoordinateExactScalar
    ],
    /,
) -> dict[tuple[int, ...], CoordinateExactScalar]:
    return {
        tuple(int(index == axis) for index in range(3)): coefficient
        for axis, coefficient in enumerate(coefficients)
        if coefficient
    }


def _line_image_residuals(
    origin: tuple[CoordinateExactScalar, ...],
    direction: tuple[CoordinateExactScalar, ...],
    /,
) -> (
    tuple[
        dict[tuple[int, ...], CoordinateExactScalar],
        dict[tuple[int, ...], CoordinateExactScalar],
    ]
    | None
):
    """Two independent exact planes through a nonconstant spatial line."""
    axis = min(range(3), key=lambda index: abs(float(direction[index])))
    unit = tuple(Fraction(int(index == axis)) for index in range(3))
    first_normal = (
        direction[1] * unit[2] - direction[2] * unit[1],
        direction[2] * unit[0] - direction[0] * unit[2],
        direction[0] * unit[1] - direction[1] * unit[0],
    )
    second_normal = (
        direction[1] * first_normal[2] - direction[2] * first_normal[1],
        direction[2] * first_normal[0] - direction[0] * first_normal[2],
        direction[0] * first_normal[1] - direction[1] * first_normal[0],
    )
    residuals: list[dict[tuple[int, ...], CoordinateExactScalar]] = []
    for normal in (first_normal, second_normal):
        if not any(_sign(value) for value in normal):
            return None
        residuals.append(
            subtract(
                _physical_linear_form(normal),
                constant(
                    sum(
                        (normal[index] * origin[index] for index in range(3)),
                        Fraction(0),
                    ),
                    3,
                ),
            )
        )
    return residuals[0], residuals[1]


def _quadratic_edge_residuals(
    trace: tuple[Expression, ...], /, *, allow_line_image: bool = False
) -> (
    tuple[
        dict[tuple[int, ...], CoordinateExactScalar],
        dict[tuple[int, ...], CoordinateExactScalar],
    ]
    | None
):
    coordinates = tuple(
        expression for expression in trace if isinstance(expression, dict)
    )
    if len(coordinates) != 3 or any(
        len(exponent) != 1 for expression in coordinates for exponent in expression
    ):
        return None
    degree = max(
        (exponent[0] for expression in coordinates for exponent in expression),
        default=0,
    )
    if degree != 2:
        return None
    first_coordinate, second_coordinate, third_coordinate = coordinates
    offset: tuple[
        CoordinateExactScalar,
        CoordinateExactScalar,
        CoordinateExactScalar,
    ] = (
        first_coordinate.get((0,), Fraction(0)),
        second_coordinate.get((0,), Fraction(0)),
        third_coordinate.get((0,), Fraction(0)),
    )
    tangent: tuple[
        CoordinateExactScalar,
        CoordinateExactScalar,
        CoordinateExactScalar,
    ] = (
        first_coordinate.get((1,), Fraction(0)),
        second_coordinate.get((1,), Fraction(0)),
        third_coordinate.get((1,), Fraction(0)),
    )
    curvature: tuple[
        CoordinateExactScalar,
        CoordinateExactScalar,
        CoordinateExactScalar,
    ] = (
        first_coordinate.get((2,), Fraction(0)),
        second_coordinate.get((2,), Fraction(0)),
        third_coordinate.get((2,), Fraction(0)),
    )
    normal: tuple[
        CoordinateExactScalar,
        CoordinateExactScalar,
        CoordinateExactScalar,
    ] = (
        tangent[1] * curvature[2] - tangent[2] * curvature[1],
        tangent[2] * curvature[0] - tangent[0] * curvature[2],
        tangent[0] * curvature[1] - tangent[1] * curvature[0],
    )
    if not any(_sign(value) for value in normal):
        if not allow_line_image:
            return None
        # Collinear coefficients give a line image even when its parameter is
        # genuinely quadratic. Keep that parameter; only the exact locus is used.
        direction = tangent if any(_sign(value) for value in tangent) else curvature
        return _line_image_residuals(offset, direction)
    curvature_squared = sum((value * value for value in curvature), Fraction(0))
    if not _sign(curvature_squared):
        return None
    projection = (
        sum(
            (first * second for first, second in zip(tangent, curvature, strict=True)),
            Fraction(0),
        )
        / curvature_squared
    )
    linear_parameter: tuple[
        CoordinateExactScalar,
        CoordinateExactScalar,
        CoordinateExactScalar,
    ] = (
        tangent[0] - projection * curvature[0],
        tangent[1] - projection * curvature[1],
        tangent[2] - projection * curvature[2],
    )
    parameter_slope = sum(
        (first * second for first, second in zip(linear_parameter, tangent, strict=True)),
        Fraction(0),
    )
    if not _sign(parameter_slope):
        return None
    parameter_offset = sum(
        (first * second for first, second in zip(linear_parameter, offset, strict=True)),
        Fraction(0),
    )
    curve_axis = curvature
    curve_constant = sum(
        (first * second for first, second in zip(curve_axis, offset, strict=True)),
        Fraction(0),
    )
    curve_linear = sum(
        (first * second for first, second in zip(curve_axis, tangent, strict=True)),
        Fraction(0),
    )
    curve_quadratic = sum(
        (first * second for first, second in zip(curve_axis, curvature, strict=True)),
        Fraction(0),
    )
    normal_residual = subtract(
        _physical_linear_form(normal),
        constant(
            sum(
                (first * second for first, second in zip(normal, offset, strict=True)),
                Fraction(0),
            ),
            3,
        ),
    )
    parameter_residual = subtract(
        _physical_linear_form(linear_parameter),
        constant(parameter_offset, 3),
    )
    curve_residual = subtract(
        _physical_linear_form(curve_axis),
        constant(curve_constant, 3),
    )
    curve_residual = subtract(
        curve_residual,
        scale(parameter_residual, curve_linear / parameter_slope),
    )
    curve_residual = subtract(
        curve_residual,
        scale(
            multiply(parameter_residual, parameter_residual),
            curve_quadratic / (parameter_slope * parameter_slope),
        ),
    )
    if not isinstance(normal_residual, dict) or not isinstance(curve_residual, dict):
        return None
    return normal_residual, curve_residual


def _edge_factor_quotients(
    polynomial: Mapping[tuple[int, ...], CoordinateExactScalar],
    first_factor: Mapping[tuple[int, ...], CoordinateExactScalar],
    second_factor: Mapping[tuple[int, ...], CoordinateExactScalar],
    dimension: int,
    /,
) -> (
    tuple[
        dict[tuple[int, ...], CoordinateExactScalar],
        dict[tuple[int, ...], CoordinateExactScalar],
    ]
    | None
):
    first_axis = next(
        (
            axis
            for axis in range(dimension)
            if first_factor.get(
                tuple(int(index == axis) for index in range(dimension)), Fraction(0)
            )
        ),
        None,
    )
    if first_axis is None:
        return None
    first_exponent = tuple(int(index == first_axis) for index in range(dimension))
    alpha = second_factor.get(first_exponent, Fraction(0)) / first_factor[first_exponent]
    restricted_second = subtract(second_factor, scale(first_factor, alpha))
    if not isinstance(restricted_second, dict) or not restricted_second:
        return None
    first_division = _divide_by_linear_factor(polynomial, first_factor)
    if first_division is None:
        return None
    first_quotient, remainder = first_division
    second_division = _divide_by_linear_factor(remainder, restricted_second)
    if second_division is None:
        return None
    second_quotient, residual_remainder = second_division
    if residual_remainder:
        return None
    adjusted_first = subtract(first_quotient, scale(second_quotient, alpha))
    if not isinstance(adjusted_first, dict):
        return None
    return adjusted_first, second_quotient


def _bernstein_control_range(
    polynomial: Mapping[tuple[int, ...], CoordinateExactScalar],
    domain: BernsteinDomain,
    dimension: int,
    /,
) -> tuple[CoordinateExactScalar, CoordinateExactScalar]:
    controls = bernstein_coefficients(polynomial, domain, dimension)
    if not controls:
        return Fraction(0), Fraction(0)
    lower = controls[0]
    upper = controls[0]
    for value in controls[1:]:
        if _sign(value - lower) < 0:
            lower = value
        if _sign(value - upper) > 0:
            upper = value
    return lower, upper


def _strict_two_variable_solution(
    constraints: tuple[tuple[CoordinateExactScalar, CoordinateExactScalar], ...],
    /,
) -> tuple[CoordinateExactScalar, CoordinateExactScalar] | None:
    for second in (Fraction(1), Fraction(-1)):
        lower: list[CoordinateExactScalar] = []
        upper: list[CoordinateExactScalar] = []
        feasible = True
        for first_coefficient, second_coefficient in constraints:
            first_sign = _sign(first_coefficient)
            if first_sign > 0:
                lower.append(-second_coefficient * second / first_coefficient)
            elif first_sign < 0:
                upper.append(-second_coefficient * second / first_coefficient)
            elif _sign(second_coefficient * second) <= 0:
                feasible = False
                break
        if not feasible:
            continue
        lower_bound: CoordinateExactScalar | None = lower[0] if lower else None
        if lower_bound is not None:
            for value in lower[1:]:
                if _sign(value - lower_bound) > 0:
                    lower_bound = value
        upper_bound: CoordinateExactScalar | None = upper[0] if upper else None
        if upper_bound is not None:
            for value in upper[1:]:
                if _sign(upper_bound - value) > 0:
                    upper_bound = value
        if (
            lower_bound is not None
            and upper_bound is not None
            and _sign(upper_bound - lower_bound) <= 0
        ):
            continue
        first = (
            (lower_bound + upper_bound) / 2
            if lower_bound is not None and upper_bound is not None
            else lower_bound + 1
            if lower_bound is not None
            else upper_bound - 1
            if upper_bound is not None
            else Fraction(0)
        )
        if all(
            _sign(first_coefficient * first + second_coefficient * second) > 0
            for first_coefficient, second_coefficient in constraints
        ):
            return first, second
    for first in (Fraction(1), Fraction(-1)):
        if all(
            _sign(first_coefficient * first) > 0
            for first_coefficient, _second_coefficient in constraints
        ):
            return first, Fraction(0)
    return None


def _edge_cone_control_vectors(
    first_quotients: tuple[
        dict[tuple[int, ...], CoordinateExactScalar],
        dict[tuple[int, ...], CoordinateExactScalar],
    ],
    second_quotients: tuple[
        dict[tuple[int, ...], CoordinateExactScalar],
        dict[tuple[int, ...], CoordinateExactScalar],
    ],
    cell: EmbeddingCell,
    denominator_sign: int,
    /,
) -> (
    tuple[
        tuple[tuple[CoordinateExactScalar, CoordinateExactScalar], ...],
        tuple[str, ...],
    ]
    | None
):
    domain = cell.proof_domain
    vectors: list[tuple[ExactScalar, ExactScalar]] = []
    ranges: list[str] = []
    for factor_index in range(2):
        first_polynomial = _proof_polynomial(cell, first_quotients[factor_index])
        second_polynomial = _proof_polynomial(cell, second_quotients[factor_index])
        if not isinstance(first_polynomial, dict) or not isinstance(
            second_polynomial, dict
        ):
            return None
        first_range = _bernstein_control_range(first_polynomial, domain, cell.dimension)
        second_range = _bernstein_control_range(second_polynomial, domain, cell.dimension)
        if denominator_sign < 0:
            first_range = -first_range[1], -first_range[0]
            second_range = -second_range[1], -second_range[0]
        ranges.append(
            f"factor:{factor_index}:controls:"
            f"{tuple(_coordinate_coefficient_identity(value) for value in first_range)},"
            f"{tuple(_coordinate_coefficient_identity(value) for value in second_range)}"
        )
        vectors.extend(product(first_range, second_range))
    return tuple(vectors), tuple(ranges)


def _shared_edge_cone_separation(
    first: EmbeddingCell,
    second: EmbeddingCell,
    shared_ids: tuple[int, ...],
    /,
) -> tuple[str, ...] | None:
    if (
        first.dimension != 3
        or second.dimension != 3
        or len(shared_ids) != 2
        or len(first.coordinates) != 3
        or len(second.coordinates) != 3
    ):
        return None
    first_factors = _reference_edge_factors(first, shared_ids)
    second_factors = _reference_edge_factors(second, shared_ids)
    ordered_ids = tuple(sorted(shared_ids))
    first_arguments = _trace_arguments(first, ordered_ids)
    second_arguments = _trace_arguments(second, ordered_ids)
    if (
        first_factors is None
        or second_factors is None
        or first_arguments is None
        or second_arguments is None
    ):
        return None
    first_trace = tuple(
        compose_expression(expression, first_arguments)
        for expression in first.coordinates
    )
    second_trace = tuple(
        compose_expression(expression, second_arguments)
        for expression in second.coordinates
    )
    if not all(
        expression_equal(left, right)
        for left, right in zip(first_trace, second_trace, strict=True)
    ):
        return None
    physical_residuals = _quadratic_edge_residuals(first_trace)
    if physical_residuals is None:
        return None

    cell_data: list[
        tuple[
            tuple[
                tuple[tuple[CoordinateExactScalar, CoordinateExactScalar], ...],
                tuple[str, ...],
            ]
            | None,
            tuple[
                tuple[tuple[CoordinateExactScalar, CoordinateExactScalar], ...],
                tuple[str, ...],
            ]
            | None,
        ]
    ] = []
    for cell, factors in ((first, first_factors), (second, second_factors)):
        residual_parts: list[
            tuple[
                dict[tuple[int, ...], CoordinateExactScalar],
                dict[tuple[int, ...], CoordinateExactScalar],
            ]
        ] = []
        for residual in physical_residuals:
            composed = compose_expression(residual, cell.coordinates)
            if isinstance(composed, RationalPolynomial):
                numerator = dict(composed.numerator)
                denominator = dict(composed.denominator)
            elif isinstance(composed, dict):
                numerator = dict(composed)
                denominator = constant(1, cell.dimension)
            else:
                return None
            residual_parts.append((numerator, denominator))
        common_denominator = multiply(residual_parts[0][1], residual_parts[1][1])
        if not isinstance(common_denominator, dict):
            return None
        proof_denominator = _proof_polynomial(cell, common_denominator)
        if not isinstance(proof_denominator, dict):
            return None
        domain = cell.proof_domain
        denominator_sign = _strict_control_sign(proof_denominator, domain, cell.dimension)
        if denominator_sign is None:
            return None
        first_common_numerator = multiply(residual_parts[0][0], residual_parts[1][1])
        second_common_numerator = multiply(residual_parts[1][0], residual_parts[0][1])
        if not isinstance(first_common_numerator, dict) or not isinstance(
            second_common_numerator, dict
        ):
            return None
        common_numerators = first_common_numerator, second_common_numerator
        order_data: list[
            tuple[
                tuple[tuple[ExactScalar, ExactScalar], ...],
                tuple[str, ...],
            ]
            | None
        ] = []
        for factor_order in (factors, (factors[1], factors[0])):
            first_quotients = _edge_factor_quotients(
                common_numerators[0], factor_order[0], factor_order[1], cell.dimension
            )
            second_quotients = _edge_factor_quotients(
                common_numerators[1], factor_order[0], factor_order[1], cell.dimension
            )
            if first_quotients is None or second_quotients is None:
                order_data.append(None)
                continue
            order_data.append(
                _edge_cone_control_vectors(
                    first_quotients,
                    second_quotients,
                    cell,
                    denominator_sign,
                )
            )
        cell_data.append((order_data[0], order_data[1]))

    for first_order in range(2):
        first_data = cell_data[0][first_order]
        if first_data is None:
            continue
        for second_order in range(2):
            second_data = cell_data[1][second_order]
            if second_data is None:
                continue
            first_vectors, first_ranges = first_data
            second_vectors, second_ranges = second_data
            for first_direction in (1, -1):
                constraints = tuple(
                    (first_direction * first, first_direction * second)
                    for first, second in first_vectors
                ) + tuple(
                    (-first_direction * first, -first_direction * second)
                    for first, second in second_vectors
                )
                separator = _strict_two_variable_solution(constraints)
                if separator is None:
                    continue
                trace_values = tuple(
                    (exponent, _coordinate_coefficient_identity(value))
                    for expression in first_trace
                    if isinstance(expression, dict)
                    for exponent, value in sorted(expression.items())
                )
                residual_values = tuple(
                    tuple(
                        (exponent, _coordinate_coefficient_identity(value))
                        for exponent, value in sorted(residual.items())
                    )
                    for residual in physical_residuals
                )
                return (
                    f"trace:{trace_values}",
                    f"implicit_edge_residuals:{residual_values}",
                    f"separator:{tuple(_coordinate_coefficient_identity(value) for value in separator)}:"
                    f"sides:{first_direction},{-first_direction}",
                    f"factor_orders:{first_order},{second_order}",
                    f"first_control_ranges:{first_ranges}",
                    f"second_control_ranges:{second_ranges}",
                )
    return None


def _shared_vertex_separation(
    first: EmbeddingCell,
    second: EmbeddingCell,
    shared_ids: tuple[int, ...],
    frames: dict[tuple[int, int], _VertexResidualFrame | None],
    shadows: dict[int, CellShadow | None],
    /,
) -> tuple[tuple[ExactScalar, ...], int, int, bool, bool] | None:
    """Find a plane through one shared corner with the two cells on opposite sides.

    ``frames`` caches each cell corner's facet-factor coordinates by cell and
    vertex ID for the duration of one proof; the residual for each candidate
    normal is then a linear combination of cached monomial images.
    """
    if (
        first.dimension != 3
        or second.dimension != 3
        or len(shared_ids) != 1
        or not first.coordinates
        or not second.coordinates
        or not first.corner_images
        or not second.corner_images
        or len(first.corner_images[0]) != 3
        or len(second.corner_images[0]) != 3
    ):
        return None
    vertex_id = shared_ids[0]
    try:
        first_vertex = first.vertex_ids.index(vertex_id)
        second_vertex = second.vertex_ids.index(vertex_id)
    except ValueError:
        return None
    common_point = first.corner_images[first_vertex]
    if second.corner_images[second_vertex] != common_point:
        return None

    def frame(cell: EmbeddingCell, /) -> _VertexResidualFrame | None:
        key = (id(cell), vertex_id)
        if key not in frames:
            frames[key] = _vertex_residual_frame(cell, vertex_id)
        return frames[key]

    first_frame = frame(first)
    second_frame = frame(second)
    if first_frame is None or second_frame is None:
        return None
    # A screened-out plane fails the exact strict proof, so the first accepted
    # plane is unchanged.
    for normal in screened_candidate_planes(
        first, second, shadows, _vertex_side_screen(first_frame, second_frame)
    ):
        witness = _vertex_normal_witness(
            first, second, normal, common_point, first_frame, second_frame
        )
        if witness is not None:
            return witness
    return None


def _vertex_normal_witness(
    first: EmbeddingCell,
    second: EmbeddingCell,
    normal: tuple[ExactScalar, ...],
    common_point: tuple[ExactScalar, ...],
    first_frame: _VertexResidualFrame,
    second_frame: _VertexResidualFrame,
    /,
) -> tuple[tuple[ExactScalar, ...], int, int, bool, bool] | None:
    if len(normal) != 3 or not any(_sign(value) for value in normal):
        return None
    offset = sum(
        (normal[axis] * common_point[axis] for axis in range(3)),
        Fraction(0),
    )

    def side(
        cell: EmbeddingCell, frame: _VertexResidualFrame, /
    ) -> tuple[int, bool] | None:
        if frame.linear is not None:
            return _vertex_linear_side_sign(
                frame.linear, normal, offset, cell.proof_domain, cell.dimension
            )
        return _vertex_residual_side_sign(
            cell, _projected_expression(cell, normal, offset), frame
        )

    try:
        first_sign = side(first, first_frame)
        if first_sign is None or not first_sign[1]:
            return None
        second_sign = side(second, second_frame)
    except (ValueError, ZeroDivisionError):
        return None
    if second_sign is None:
        return None
    first_direction, first_strict = first_sign
    second_direction, second_strict = second_sign
    if first_direction == -second_direction and first_strict and second_strict:
        return (
            normal,
            first_direction,
            second_direction,
            first_strict,
            second_strict,
        )
    return None


def _shared_vertex_findings(
    cells: tuple[EmbeddingCell, ...],
    /,
) -> list[MeshCertificateFinding]:
    incidents: dict[int, tuple[ExactScalar, ...]] = {}
    findings = []
    for cell in cells:
        for identifier, point in zip(cell.vertex_ids, cell.corner_images, strict=True):
            previous = incidents.get(identifier)
            if previous is not None and previous != point:
                findings.append(
                    MeshCertificateFinding(
                        "shared_vertex_trace",
                        "violated",
                        "cell",
                        (cell.global_id,),
                        detail=f"Cell vertex {identifier} has conflicting exact source images.",
                    )
                )
            else:
                incidents[identifier] = point
    return findings


def _stratum_residuals(
    cell: EmbeddingCell,
    shared_ids: tuple[int, ...],
    /,
    *,
    allow_line_image: bool = False,
) -> tuple[Expression, ...] | None:
    """Physical polynomials vanishing on the exact image of a shared stratum.

    A vertex uses its three coordinate offsets, a straight edge two planes
    through it, and a quadratic edge its plane and in-plane conic residual. Each
    zero set contains the stratum image; ``None`` when no exact residual is
    available (faces are proved by `glued_face_monotone`).
    Quadratic line images are optional for the late contact fallback, preserving
    already completed proof routes and their exact witnesses.
    """
    if not shared_ids:
        return ()
    ambient = len(cell.coordinates)
    if ambient not in (2, 3) or not cell.corner_images:
        return None
    if len(shared_ids) == 1:
        point = cell.corner_images[cell.vertex_ids.index(shared_ids[0])]
        if len(point) != ambient:
            return None
        return tuple(
            subtract(
                {tuple(int(index == axis) for index in range(ambient)): Fraction(1)},
                constant(point[axis], ambient),
            )
            for axis in range(ambient)
        )
    if len(shared_ids) == 2:
        if ambient != 3:
            return None
        arguments = _trace_arguments(cell, shared_ids)
        if arguments is None:
            return None
        trace = tuple(
            compose_expression(expression, arguments) for expression in cell.coordinates
        )
        if any(not isinstance(expression, dict) for expression in trace):
            return None
        degree = max(
            (
                exponent[0]
                for expression in trace
                if isinstance(expression, dict)
                for exponent in expression
            ),
            default=0,
        )
        if degree == 2:
            return _quadratic_edge_residuals(trace, allow_line_image=allow_line_image)
        if degree != 1:
            return None
        origin = tuple(
            cast(dict[tuple[int, ...], CoordinateExactScalar], expression).get(
                (0,), Fraction(0)
            )
            for expression in trace
        )
        direction = tuple(
            cast(dict[tuple[int, ...], CoordinateExactScalar], expression).get(
                (1,), Fraction(0)
            )
            for expression in trace
        )
        return _line_image_residuals(origin, direction)
    return None


def _straight_planar_polygon(
    cell: EmbeddingCell,
    pieces: tuple[tuple[tuple[ExactScalar, ...], ...], ...] | None,
    /,
) -> tuple[EmbeddingCell, tuple[tuple[tuple[ExactScalar, ...], ...], ...]] | None:
    """Represent an injective planar cell with straight edges by its corner polygon.

    An injective map of a planar reference polygon whose every edge trace is
    affine maps the cell onto the region bounded by its corner polygon, so its
    exact contacts are those of the polygon's triangles.
    """
    if cell.affine or not cell.coordinates:
        return None if pieces is None else (cell, pieces)
    if (
        cell.dimension != 2
        or not cell.corner_images
        or len(cell.corner_images[0]) != 2
        or not cell.facet_routes
    ):
        return None
    try:
        for edge in cell.facet_routes:
            arguments = _trace_arguments(
                cell, tuple(cell.vertex_ids[index] for index in edge)
            )
            if arguments is None:
                return None
            trace = tuple(
                compose_expression(expression, arguments)
                for expression in cell.coordinates
            )
            if affine_map(trace, 1) is None:
                return None
        if prove_mapped_cell_injective(cell) is None:
            return None
        polygon = replace(
            cell,
            coordinate_expressions=(),
            owning_mesh_id=None,
            owning_geometry_id=None,
        )
        return polygon, _cell_simplices(polygon)
    except (TypeError, ValueError, ZeroDivisionError, UnsupportedEmbeddingMap):
        return None


def _prism_shared_facet_boundary_separation(
    first: EmbeddingCell,
    second: EmbeddingCell,
    shared_ids: tuple[int, ...],
    /,
    *,
    first_injective: bool,
    second_injective: bool,
) -> tuple[int, int] | None:
    """Exclude contact outside a matched prism facet by its complete boundary.

    The caller has independently proved both closed cell maps injective. Their
    common facet must agree exactly, their inward derivatives must be on
    opposite sides, and every pair of nonshared boundary triangles must meet
    only in a declared part of the common facet. The two embedded balls then
    have disjoint interiors and meet only in that facet. Quadrilateral boundary
    maps are restricted to reference triangles, not replaced by planar faces.
    """
    if (
        not first_injective
        or not second_injective
        or len(shared_ids) != 4
        or any(
            cell.kind != "prism"
            or cell.dimension != 3
            or len(cell.coordinates) != 3
            or len(set(cell.vertex_ids)) != 6
            or any(not isinstance(expression, dict) for expression in cell.coordinates)
            for cell in (first, second)
        )
    ):
        return None
    canonical_faces = {
        frozenset(int(index) for index in route): tuple(int(index) for index in route)
        for route in reference_cell_topology("prism").entities[2]
    }
    for cell in (first, second):
        if (
            cell.reference_vertices != _exact_reference_vertices("prism")
            or len(cell.facet_routes) != len(canonical_faces)
            or {frozenset(face) for face in cell.facet_routes} != set(canonical_faces)
        ):
            return None
        for face in cell.facet_routes:
            canonical = canonical_faces[frozenset(face)]
            if not any(
                face
                == tuple(
                    canonical[(start + direction * step) % len(face)]
                    for step in range(len(face))
                )
                for start in range(len(face))
                for direction in (1, -1)
            ):
                return None
    shared = set(shared_ids)
    if restriction_trace_equal(first, second, shared_ids) is not True:
        return None
    faces = tuple(
        next(
            (
                face
                for face in cell.facet_routes
                if {cell.vertex_ids[index] for index in face} == shared and len(face) == 4
            ),
            None,
        )
        for cell in (first, second)
    )
    if any(face is None for face in faces):
        return None
    first_face = cast(tuple[int, ...], faces[0])
    ordered = tuple(first.vertex_ids[index] for index in first_face)
    try:
        arguments = _trace_arguments(first, ordered)
        if arguments is None:
            return None
        trace = tuple(
            compose_expression(expression, arguments) for expression in first.coordinates
        )
        if any(not isinstance(expression, dict) for expression in trace):
            return None
        center2 = (Fraction(1, 2), Fraction(1, 2))
        tangents = tuple(
            tuple(
                evaluate_expression(derivative(expression, axis), center2)
                for expression in trace
            )
            for axis in range(2)
        )
        normal = _cross3(_point3(tangents[0]), _point3(tangents[1]))
        if not any(_sign(value) for value in normal):
            return None
        sides: list[int] = []
        for cell in (first, second):
            face_points = [
                point
                for identifier, point in zip(
                    cell.vertex_ids, cell.reference_vertices, strict=True
                )
                if identifier in shared
            ]
            other_points = [
                point
                for identifier, point in zip(
                    cell.vertex_ids, cell.reference_vertices, strict=True
                )
                if identifier not in shared
            ]
            if len(face_points) != 4 or len(other_points) != 2:
                return None
            center = tuple(
                sum((point[axis] for point in face_points), Fraction(0)) / 4
                for axis in range(3)
            )
            inside = tuple(
                sum((point[axis] for point in other_points), Fraction(0)) / 2
                for axis in range(3)
            )
            direction = tuple(inside[axis] - center[axis] for axis in range(3))
            physical_direction = tuple(
                sum(
                    (
                        evaluate_expression(derivative(expression, axis), center)
                        * direction[axis]
                        for axis in range(3)
                    ),
                    Fraction(0),
                )
                for expression in cell.coordinates
            )
            sides.append(_sign(_dot3(normal, _point3(physical_direction))))
        if not sides[0] or sides[0] != -sides[1]:
            return None

        references = (
            (Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(0)),
            (Fraction(0), Fraction(1)),
        )

        def boundary_triangles(
            cell: EmbeddingCell, side: int
        ) -> tuple[EmbeddingCell, ...] | None:
            result: list[EmbeddingCell] = []
            for face in cell.facet_routes:
                if {cell.vertex_ids[index] for index in face} == shared:
                    continue
                if len(face) not in (3, 4):
                    return None
                triangles = ((0, 1, 2),) if len(face) == 3 else ((0, 1, 2), (0, 2, 3))
                for triangle in triangles:
                    local = tuple(face[index] for index in triangle)
                    identifiers = tuple(cell.vertex_ids[index] for index in local)
                    lifted = _affine_arguments(
                        tuple(cell.reference_vertices[index] for index in local)
                    )
                    coordinates = tuple(
                        compose_expression(expression, lifted)
                        for expression in cell.coordinates
                    )
                    if any(
                        not isinstance(expression, dict) for expression in coordinates
                    ):
                        return None
                    corners = tuple(
                        tuple(
                            evaluate_expression(expression, point)
                            for expression in coordinates
                        )
                        for point in references
                    )
                    bounds = tuple(
                        polynomial_bounds(expression, "simplex", 2)
                        for expression in coordinates
                    )
                    result.append(
                        EmbeddingCell(
                            side * 100 + len(result),
                            "prism-boundary",
                            len(result),
                            "triangle",
                            2,
                            "simplex",
                            (0, 1, 2),
                            identifiers,
                            references,
                            coordinates,
                            corners,
                            None,
                            None,
                            tuple(bound[0] for bound in bounds),
                            tuple(bound[1] for bound in bounds),
                            ((0, 1), (1, 2), (2, 0)),
                        )
                    )
            return tuple(result) if len(result) == 6 else None

        first_boundary = boundary_triangles(first, 0)
        second_boundary = boundary_triangles(second, 1)
        if first_boundary is None or second_boundary is None:
            return None
        cones = hulls = 0
        for left in first_boundary:
            for right in second_boundary:
                common = tuple(sorted(set(left.vertex_ids) & set(right.vertex_ids)))
                if not set(common) <= shared or len(common) > 2:
                    return None
                if restriction_trace_equal(left, right, common) is not True:
                    return None
                residuals = _stratum_residuals(left, common)
                if residuals is None:
                    return None
                separated = subdivided_stratum_separation(
                    left, right, common, residuals, StratumSubdivisionCache()
                )
                if separated is None:
                    return None
                cones += separated[0]
                hulls += separated[1]
        return cones, hulls
    except (ArithmeticError, IndexError, KeyError, TypeError, ValueError):
        return None
