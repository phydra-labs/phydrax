#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Chart, facet, correspondence, and triangle-partition extraction for fidelity proofs."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from fractions import Fraction
from typing import (
    cast,
    TYPE_CHECKING,
)

import numpy as np
from jax.typing import ArrayLike

from ...discretization._cell_geometry import CellGeometrySpec, ScalarCoordinateElement
from ...discretization._cell_geometry_validity import cell_geometry_id
from ...discretization._cell_mesh import CellBlock, CellMesh, PolyhedralBlock
from ...discretization._coordinate_enclosure import (
    coordinate_map_expressions,
    evaluate_expression,
    ExactScalar,
    Polynomial,
    RationalPolynomial,
)
from ...discretization._exact_algebraic_geometry import coefficient_endpoint
from ...discretization._reference_cell import reference_cell_topology
from ...discretization._surface_chart_records import (
    _exact_chart_from_tokens,
    SurfaceChartWitness,
)
from ...linalg._hermitian_spectral import fraction_sqrt_interval
from .._domain_boundary import (
    exact_plane_chart,
    MeshingDomainBoundarySource,
)
from .._meshing_domain import SourcePreparation
from .._planar_chain_embedding import polytope_face_triangles
from .._planar_primitives import (
    area2 as _polygon_area2,
    box_overlap_pairs,
    integer_interiors_separated,
    integer_polygon,
    intersection as _polygon_intersection,
    polygon_boxes,
    signed_area2 as _polygon_signed_area2,
    triangle_pair_separation,
)
from .._source_boundary_records import (
    _fractions_from_chart_tokens,
    SourceBoundaryChartWitness,
    SourceBoundaryPointWitness,
    SourceBoundaryQuery,
)


if TYPE_CHECKING:
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource


from ...discretization._exact_algebraic_geometry import RadicalElement


Point2 = tuple[Fraction, Fraction]

ExactPoint2 = tuple[ExactScalar, ExactScalar]

Triangle2 = tuple[Point2, Point2, Point2]

Point3 = tuple[Fraction, Fraction, Fraction]

type ExactPoint3 = tuple[ExactScalar, ExactScalar, ExactScalar]

Triangle3 = tuple[Point3, Point3, Point3]

type _RootCellKey = tuple[int, int, int, int]

type _RootPointKey = tuple[int, int, int]

type _RootEdgeKey = tuple[_RootPointKey, _RootPointKey]

type _ImplicitTriangleKey = tuple[
    _RootCellKey, tuple[_RootEdgeKey, _RootEdgeKey, _RootEdgeKey]
]


def _root_edge_key(points: np.ndarray, /) -> _RootEdgeKey:
    if points.shape != (2, 3):
        raise ValueError(
            "Implicit root edge keys require two three-dimensional endpoints."
        )
    return (
        (int(points[0, 0]), int(points[0, 1]), int(points[0, 2])),
        (int(points[1, 0]), int(points[1, 1]), int(points[1, 2])),
    )


def _affine_triangle_arguments(triangle: Triangle2, /) -> tuple[Polynomial, Polynomial]:
    arguments: list[Polynomial] = []
    for axis in range(2):
        polynomial: Polynomial = {}
        polynomial[(0, 0)] = triangle[0][axis]
        polynomial[(1, 0)] = triangle[1][axis] - triangle[0][axis]
        polynomial[(0, 1)] = triangle[2][axis] - triangle[0][axis]
        arguments.append(polynomial)
    return arguments[0], arguments[1]


def _affine_volume_triangle_arguments(
    triangle: Triangle3, /
) -> tuple[Polynomial, Polynomial, Polynomial]:
    arguments: list[Polynomial] = []
    for axis in range(3):
        polynomial: Polynomial = {
            (0, 0): triangle[0][axis],
            (1, 0): triangle[1][axis] - triangle[0][axis],
            (0, 1): triangle[2][axis] - triangle[0][axis],
        }
        arguments.append(polynomial)
    return arguments[0], arguments[1], arguments[2]


def _exact_triangle2(points: tuple[tuple[Fraction, ...], ...], /) -> Triangle2:
    if len(points) != 3 or any(len(point) != 2 for point in points):
        raise ValueError("Exact surface charts must have three two-dimensional corners.")
    return (
        (Fraction(points[0][0]), Fraction(points[0][1])),
        (Fraction(points[1][0]), Fraction(points[1][1])),
        (Fraction(points[2][0]), Fraction(points[2][1])),
    )


def _exact_triangle3(points: tuple[tuple[Fraction, ...], ...], /) -> Triangle3:
    if len(points) != 3 or any(len(point) != 3 for point in points):
        raise ValueError(
            "Exact volume-boundary charts require three 3-D parent-reference corners."
        )
    return (
        (Fraction(points[0][0]), Fraction(points[0][1]), Fraction(points[0][2])),
        (Fraction(points[1][0]), Fraction(points[1][1]), Fraction(points[1][2])),
        (Fraction(points[2][0]), Fraction(points[2][1]), Fraction(points[2][2])),
    )


def _integer_vector(values: ArrayLike, /) -> tuple[int, ...]:
    array = np.asarray(values)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("Witness identity banks must be one-dimensional integer arrays.")
    return tuple(int(array[row]) for row in range(array.size))


def _chart_orientation_vector(witness: SourceBoundaryChartWitness, /) -> tuple[int, ...]:
    orientations = np.asarray(witness.orientations)
    if (
        orientations.ndim != 1
        or not np.issubdtype(orientations.dtype, np.integer)
        or orientations.size != len(witness.source_chart_ids)
    ):
        raise ValueError(
            "Chart witness orientation bank must align with its source charts."
        )
    return tuple(int(orientations[row]) for row in range(orientations.size))


def _area2(polygon: tuple[Point2, ...], /) -> Fraction:
    return _polygon_signed_area2(polygon) / 2


def _screened_intersection_areas(
    first: tuple[Triangle2, ...],
    second: tuple[Triangle2, ...],
    /,
    *,
    self_pairs: bool,
) -> Iterator[tuple[int, int, Fraction]]:
    """Exact intersection areas of every box-meeting pair, in row order.

    Disjoint closed boxes have zero intersection area. The binary64 interval
    screen decides the exact edge-line separation test for whole pair blocks;
    separated pairs have zero area, provably overlapping pairs clip directly,
    and only undecided pairs run the exact separation test first.
    """
    first_boxes = polygon_boxes(first)
    second_boxes = first_boxes if first is second else polygon_boxes(second)
    pairs = box_overlap_pairs(
        len(first),
        len(second),
        first_boxes,
        second_boxes,
        self_pairs=self_pairs,
    )
    decisions = triangle_pair_separation(first, second, pairs)
    first_integers = tuple(map(integer_polygon, first)) if np.any(decisions < 0) else ()
    second_integers = (
        first_integers
        if first is second
        else tuple(map(integer_polygon, second))
        if first_integers
        else ()
    )
    for (left, right), decision in zip(pairs.tolist(), decisions.tolist(), strict=True):
        if decision == 1:
            yield left, right, Fraction(0)
        elif decision == 0:
            yield (
                left,
                right,
                _polygon_area2(_polygon_intersection(first[left], second[right])) / 2,
            )
        elif integer_interiors_separated(first_integers[left], second_integers[right]):
            yield left, right, Fraction(0)
        else:
            yield (
                left,
                right,
                _polygon_area2(_polygon_intersection(first[left], second[right])) / 2,
            )


# Below this many pieces the fixed binary64 screen setup costs more than the
# exact pair tests it saves (measured on captured hybrid partition banks).
_SCREENED_PARTITION_MIN_PIECES = 17


def _partition_intersection_areas(
    first: tuple[Triangle2, ...],
    second: tuple[Triangle2, ...],
    /,
    *,
    self_pairs: bool,
) -> Iterator[tuple[int, int, Fraction]]:
    """Exact intersection areas of candidate pairs in row order; self pairs have left < right."""
    if len(first) >= _SCREENED_PARTITION_MIN_PIECES:
        yield from _screened_intersection_areas(first, second, self_pairs=self_pairs)
        return
    first_integers = tuple(map(integer_polygon, first))
    second_integers = (
        first_integers if first is second else tuple(map(integer_polygon, second))
    )
    for left, triangle in enumerate(first):
        for right in range(left + 1 if self_pairs else 0, len(second)):
            if integer_interiors_separated(first_integers[left], second_integers[right]):
                yield left, right, Fraction(0)
            else:
                yield (
                    left,
                    right,
                    _polygon_area2(_polygon_intersection(triangle, second[right])) / 2,
                )


def _same_triangle_chain_boundary(
    first: tuple[Triangle2, ...],
    second: tuple[Triangle2, ...],
    /,
    *,
    first_areas: tuple[Fraction, ...] | None = None,
    second_areas: tuple[Fraction, ...] | None = None,
) -> bool:
    """Compare exact oriented boundaries, allowing collinear edge subdivision.

    Each nondegenerate triangle is oriented positively. A directed edge adds
    signed endpoint events on its exact supporting line; equal event banks
    therefore mean equal boundary currents, including coincident partial edges.
    Equal compactly supported planar 2-chains then have equal multiplicity
    almost everywhere. The caller independently checks both partitions for
    positive-area overlap.
    """
    rows: list[Triangle2] = []
    orientations: list[int] = []
    for triangles, areas, chain_sign in (
        (first, first_areas, 1),
        (second, second_areas, -1),
    ):
        if areas is None:
            areas = tuple(_area2(triangle) for triangle in triangles)
        for triangle, area in zip(triangles, areas, strict=True):
            if area:
                rows.append(triangle)
                orientations.append(chain_sign if area > 0 else -chain_sign)
    if not rows:
        return True
    points = tuple(sorted({point for triangle in rows for point in triangle}))
    point_ids = {point: index for index, point in enumerate(points)}
    vertices = np.fromiter(
        (point_ids[point] for triangle in rows for point in triangle),
        dtype=np.int64,
        count=3 * len(rows),
    ).reshape((-1, 3))
    starts = vertices.reshape(-1)
    ends = vertices[:, (1, 2, 0)].reshape(-1)
    weights = np.repeat(np.asarray(orientations, dtype=np.int64), 3)
    weights = np.where(starts < ends, weights, -weights)
    lower = np.minimum(starts, ends)
    upper = np.maximum(starts, ends)
    order = np.lexsort((upper, lower))
    lower, upper, weights = lower[order], upper[order], weights[order]
    first_rows = np.flatnonzero(
        np.r_[True, (lower[1:] != lower[:-1]) | (upper[1:] != upper[:-1])]
    )
    totals = np.add.reduceat(weights, first_rows)
    edges = (
        (points[int(lower[row])], points[int(upper[row])], int(total))
        for row, total in zip(first_rows, totals, strict=True)
        if total and lower[row] != upper[row]
    )
    events: dict[tuple[bool, Fraction, Fraction, Fraction], int] = {}
    for start, stop, direction in edges:
        dx = stop[0] - start[0]
        dy = stop[1] - start[1]
        if dx:
            slope = dy / dx
            line = (False, slope, start[1] - slope * start[0])
            lower_position, upper_position = start[0], stop[0]
        else:
            line = (True, start[0], Fraction(0))
            lower_position, upper_position = start[1], stop[1]
        for position, delta in (
            (lower_position, direction),
            (upper_position, -direction),
        ):
            key = (*line, position)
            events[key] = events.get(key, 0) + delta
    return not any(events.values())


def _surface_source_chart_rows(
    source: MeshingDomainBoundarySource,
    witness: SourceBoundaryChartWitness,
    /,
) -> tuple[np.ndarray, tuple[Triangle2, ...], frozenset[int]]:
    """Patch rows, exact chart triangles, and the patches charted in their plane.

    A row's chart is its patch's authored chart, or the `exact_plane_chart` of a
    patch proved planar; every row of one patch uses the same chart.
    """
    if (
        witness.chart_dimension != 2
        or witness.source_id != source.source_id
        or witness.source_revision != source.source_revision
        or witness.source_query_id != source.source_scope_id
    ):
        raise ValueError(
            "Source surface witness changes its chart dimension, source, or query scope."
        )
    domain = source.domain
    patch_rows = np.empty((len(witness.source_entity_ids),), dtype=np.int64)
    plane_by_patch: dict[int, bool] = {}
    plane_chart_ids: dict[int, str | None] = {}
    resolved_charts: dict[tuple[str, str, tuple[str, ...]], tuple[int, bool]] = {}
    for row, (chart_id, entity_id, occurrence) in enumerate(
        zip(
            witness.source_chart_ids,
            witness.source_entity_ids,
            witness.occurrence_paths,
            strict=True,
        )
    ):
        key = (chart_id, entity_id, occurrence)
        resolved = resolved_charts.get(key)
        if resolved is None:
            patch = domain.resolve_entity_id(2, entity_id, occurrence_path=occurrence)
            if (
                patch not in source.patches
                or domain.entity_id(2, patch) != entity_id
                or domain.source_occurrences[2][patch] != occurrence
            ):
                raise ValueError(
                    "Source surface witness changes its authored chart or occurrence."
                )
            if chart_id == entity_id:
                plane = False
            else:
                if patch not in plane_chart_ids:
                    plane_chart = exact_plane_chart(domain, patch)
                    plane_chart_ids[patch] = (
                        None if plane_chart is None else plane_chart.chart_id
                    )
                if chart_id != plane_chart_ids[patch]:
                    raise ValueError(
                        "Source surface witness changes its authored chart or occurrence."
                    )
                plane = True
            resolved_charts[key] = (patch, plane)
        else:
            patch, plane = resolved
        if plane_by_patch.setdefault(patch, plane) != plane:
            raise ValueError("Source surface witness mixes charts of one source patch.")
        patch_rows[row] = patch
    return (
        patch_rows,
        tuple(_exact_triangle2(chart) for chart in witness.source_parameter_charts()),
        frozenset(patch for patch, plane in plane_by_patch.items() if plane),
    )


def _surface_query_root(source: SourceBoundaryQuery, /) -> MeshingDomainBoundarySource:
    if isinstance(source, MeshingDomainBoundarySource):
        return source
    from .._surface_source_support import SurfaceNativeRestrictionBoundarySource

    if isinstance(source, SurfaceNativeRestrictionBoundarySource):
        return source.root
    raise TypeError("Surface fidelity requires a retained MeshingDomain source query.")


def _surface_chart_witness_root(
    source: SourceBoundaryQuery,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    /,
) -> MeshingDomainBoundarySource | None:
    """Return the current domain authority of a surface chart witness source."""
    from ...meshing._surface_boundary_sources import SurfaceChartBoundarySource
    from .._surface_source_support import SurfaceNativeRestrictionBoundarySource

    if isinstance(source, MeshingDomainBoundarySource):
        source.require_current()
        return source
    if isinstance(source, SurfaceNativeRestrictionBoundarySource):
        source.require_current()
        return source.root
    if isinstance(source, SurfaceChartBoundarySource) and isinstance(
        source.root, MeshingDomainBoundarySource
    ):
        # A chart-deformation query answers boundary queries through its domain root,
        # so that root is the authority; the query must still bind this target map.
        source.require_target_binding(mesh, geometry)
        return source.root
    return None


def _preparation_for_chart_root(
    source: SourceBoundaryQuery,
    root: MeshingDomainBoundarySource,
    preparation: SourcePreparation | None,
    /,
) -> SourcePreparation:
    """Reprepare an explicitly retained support domain for its distinct query root."""
    if preparation is not None and preparation.domain is not root.domain:
        from ...meshing._surface_boundary_sources import SurfaceChartBoundarySource
        from .._surface_source_support import SurfaceNativeRestrictionBoundarySource
        from ..reconstruction._boundary import ReconstructedTriangleBoundarySource

        if (
            isinstance(
                source,
                (SurfaceChartBoundarySource, SurfaceNativeRestrictionBoundarySource),
            )
            and preparation.domain is source.domain
        ):
            return SourcePreparation(root.domain)
        if (
            isinstance(source, ReconstructedTriangleBoundarySource)
            and preparation.domain is source.source.meshing_domain
        ):
            return SourcePreparation(root.domain)
    return SourcePreparation.of(root.domain, preparation)


def _validate_surface_root_mesh_bindings(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SurfaceChartWitness,
    /,
) -> None:
    from .._surface_source_support import SurfaceNativeRestrictionBoundarySource

    if isinstance(source, SurfaceNativeRestrictionBoundarySource):
        source.support.prove_native_restrictions(mesh, geometry, chart_witness=witness)
        return
    geometry_id = cell_geometry_id(geometry)
    target_cell_ids = _integer_vector(witness.cell_global_ids)
    if len(target_cell_ids) != len(witness.root_mesh_cell_bindings):
        raise ValueError(
            "Surface root-cell bindings must align with chart target-cell identities."
        )
    for row, binding in enumerate(witness.root_mesh_cell_bindings):
        if binding is None:
            continue
        if (
            binding.root_geometry_id != geometry_id
            or binding.root_topology_id != mesh.topology_id
            or binding.root_cell_global_id != target_cell_ids[row]
        ):
            raise ValueError(
                "Surface chart root-cell binding differs from the exact target root mesh."
            )


def _query_source_corner_rows(source: MeshingDomainBoundarySource, /) -> frozenset[int]:
    domain = source.domain
    from .._meshing_domain import PatchCurveUse, PatchPoleUse

    corners: set[int] = set()
    for patch_row in source.patches:
        for loop in domain.patches[patch_row].loops:
            for use in loop:
                if isinstance(use, PatchPoleUse):
                    corners.add(int(use.corner))
                elif isinstance(use, PatchCurveUse):
                    curve = domain.curves[use.curve]
                    corners.update((int(curve.start), int(curve.end)))
                else:
                    raise TypeError(
                        "MeshingDomain trim contains an unsupported source corner authority."
                    )
    return frozenset(corners)


def _exact_affine_target_charts(
    source: MeshingDomainBoundarySource,
    witness_ids: tuple[int, ...],
    witness_patches: tuple[int, ...],
    original_charts: tuple[Triangle2, ...],
    target_corners: dict[int, tuple[tuple[ExactScalar, ...], ...]],
    selected_cells: set[int],
    /,
) -> tuple[Triangle2, ...] | None:
    """Invert actual affine target corners, requiring exact source-plane membership."""
    from .._source_interpolation import exact_surface_coordinate_expressions

    frames: dict[
        int,
        tuple[
            tuple[Fraction, ...],
            tuple[Fraction, ...],
            tuple[Fraction, ...],
            int,
            int,
            Fraction,
        ],
    ] = {}
    result: list[Triangle2] = []
    for cell_id, patch, original in zip(
        witness_ids, witness_patches, original_charts, strict=True
    ):
        if cell_id not in selected_cells:
            result.append(original)
            continue
        frame = frames.get(patch)
        if frame is None:
            expressions = exact_surface_coordinate_expressions(
                source.domain.patches[patch].surface
            )
            if (
                expressions is None
                or len(expressions) != 3
                or any(
                    any(
                        sum(power) > 1 and value != 0
                        for power, value in expression.items()
                    )
                    or any(
                        not isinstance(value, (Fraction, int))
                        for value in expression.values()
                    )
                    for expression in expressions
                )
            ):
                return None
            # The complete coefficient bank passed the rational-kind check above.
            origin = tuple(
                Fraction(cast(Fraction | int, value.get((0, 0), 0)))
                for value in expressions
            )
            first = tuple(
                Fraction(cast(Fraction | int, value.get((1, 0), 0)))
                for value in expressions
            )
            second = tuple(
                Fraction(cast(Fraction | int, value.get((0, 1), 0)))
                for value in expressions
            )
            axes = next(
                (
                    (i, j, first[i] * second[j] - first[j] * second[i])
                    for i, j in ((0, 1), (0, 2), (1, 2))
                    if first[i] * second[j] != first[j] * second[i]
                ),
                None,
            )
            if axes is None:
                return None
            frame = (origin, first, second, *axes)
            frames[patch] = frame
        corners = target_corners.get(cell_id)
        if corners is None or len(corners) != 3:
            return None
        origin, first, second, i, j, determinant = frame
        points: list[Point2] = []
        for corner in corners:
            if len(corner) != 3 or any(
                not isinstance(value, (Fraction, int)) for value in corner
            ):
                return None
            delta = tuple(
                Fraction(cast(Fraction | int, value)) - origin[axis]
                for axis, value in enumerate(corner)
            )
            u = (delta[i] * second[j] - delta[j] * second[i]) / determinant
            v = (first[i] * delta[j] - first[j] * delta[i]) / determinant
            if any(
                origin[axis] + u * first[axis] + v * second[axis] != corner[axis]
                for axis in range(3)
            ):
                return None
            points.append((u, v))
        result.append((points[0], points[1], points[2]))
    return tuple(result)


def reprove_actual_planar_chart_rows(charts: object, /) -> tuple[Triangle2, ...] | None:
    """Reprove a source atlas using its actual immutable planar coordinate map.

    Returned rows follow the original atlas cell order; the atlas itself is not
    changed. A consumer publishing these rows must fingerprint its own derived
    witness and retain the original source/domain authority independently.
    """
    from .._source_interpolation import (
        exact_affine_boundary_source,
        exact_surface_coordinate_expressions,
    )
    from .._surface_source_support import (
        SurfaceSourceCharts,
        validate_surface_source_pieces,
    )
    from ._deviation_bounds import _curved_trim_lens_caps
    from ._witness_validation import _chart_point_tables, _partition_findings

    if not isinstance(charts, SurfaceSourceCharts):
        raise TypeError("Actual planar chart reproof requires SurfaceSourceCharts.")
    charts.require_root(charts.mesh, charts.geometry)
    source = charts.boundary_source
    if not exact_affine_boundary_source(source):
        return None
    for patch in source.patches:
        expressions = exact_surface_coordinate_expressions(
            source.domain.patches[patch].surface
        )
        if expressions is None or any(
            not isinstance(value, (Fraction, int))
            for expression in expressions
            for value in expression.values()
        ):
            return None
    witness = charts.chart_witness
    selected = tuple(sorted(set(int(value) for value in np.asarray(witness.patches))))
    if not selected or not set(selected).issubset(source.patches):
        raise ValueError("Surface chart rows do not belong to their source scope.")
    if selected != source.patches:
        # The wall may select a strict subset of the retained whole boundary.
        # Prove complete trim coverage on precisely those original source patches.
        source = MeshingDomainBoundarySource(
            source.domain,
            selected,
            resolution=source.resolution,
            validated=source.validated_domain,
        )
    preparation = SourcePreparation(source.domain)
    _validate_surface_root_mesh_bindings(charts.mesh, charts.geometry, source, witness)
    renewed = SurfaceChartWitness(
        geometry_id=witness.geometry_id,
        topology_id=witness.topology_id,
        domain_id=witness.domain_id,
        cell_kind=witness.cell_kind,
        cell_global_ids=np.asarray(witness.cell_global_ids),
        patches=np.asarray(witness.patches),
        charts=np.asarray(witness.charts),
        chart_rational_tokens=witness.chart_rational_tokens,
        source_root_cell_ids=np.asarray(witness.source_root_cell_ids),
        source_piece_ids=witness.source_piece_ids,
        geometry_entity_ids=witness.geometry_entity_ids,
        occurrence_paths=witness.occurrence_paths,
        root_mesh_cell_bindings=witness.root_mesh_cell_bindings,
    )
    if renewed.witness_id != witness.witness_id:
        raise ValueError(
            "Surface chart witness identity does not reproduce its current arrays."
        )
    validate_surface_source_pieces(
        source.domain,
        np.asarray(witness.patches),
        np.asarray(witness.charts),
        np.asarray(witness.source_root_cell_ids),
        witness.source_piece_ids,
        exact_charts=tuple(
            _exact_chart_from_tokens(witness.chart_rational_tokens, row)
            for row in range(len(witness.source_piece_ids))
        ),
        cell_kind=witness.cell_kind,
    )
    _chart_point_tables(source, witness, charts.mesh, charts.geometry)
    ids = tuple(
        int(value) for value in np.asarray(witness.cell_global_ids, dtype=np.int64)
    )
    patches = tuple(int(value) for value in np.asarray(witness.patches, dtype=np.int64))
    original = tuple(
        _exact_triangle2(_exact_chart_from_tokens(witness.chart_rational_tokens, row))
        for row in range(len(ids))
    )
    target_corners: dict[int, tuple[tuple[ExactScalar, ...], ...]] = {}
    elements, routes, _ = charts.geometry.resolve(charts.mesh)
    coefficients = tuple(charts.geometry.source_coordinates())
    reference = (
        (Fraction(0), Fraction(0)),
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1)),
    )
    try:
        for block, element, route in zip(
            charts.mesh.blocks, elements, routes, strict=True
        ):
            if not isinstance(block, CellBlock) or block.cell_kind != "triangle":
                return None
            if not isinstance(element, ScalarCoordinateElement):
                return None
            for row, cell_id in enumerate(np.asarray(block.global_ids, dtype=np.int64)):
                local = tuple(
                    coefficients[int(index)] for index in np.asarray(route[row])
                )
                expressions = coordinate_map_expressions(element, local, cell_row=row)
                if len(expressions) != 3 or any(
                    not isinstance(expression, dict)
                    or any(
                        sum(power) > 1 and value != 0
                        for power, value in expression.items()
                    )
                    for expression in expressions
                ):
                    return None
                target_corners[int(cell_id)] = tuple(
                    tuple(
                        evaluate_expression(expression, point)
                        for expression in expressions
                    )
                    for point in reference
                )
                if any(
                    not isinstance(value, (Fraction, int))
                    for point in target_corners[int(cell_id)]
                    for value in point
                ):
                    return None
        actual = _exact_affine_target_charts(
            source, ids, patches, original, target_corners, set(ids)
        )
        if actual is None:
            raise ValueError(
                "Actual planar chart corners do not lie on their source planes."
            )
        if any(
            _area2(first) * _area2(second) <= 0
            for first, second in zip(original, actual, strict=True)
        ):
            raise ValueError("Actual planar charts change source-cell orientation.")

        def oriented(rows: tuple[Triangle2, ...]) -> tuple[Triangle2, ...]:
            return tuple(
                row
                if source.domain.patches[patch].orientation * _area2(row) > 0
                else (row[0], row[2], row[1])
                for patch, row in zip(patches, rows, strict=True)
            )

        original_partition = oriented(original)
        actual_partition = oriented(actual)

        if _partition_findings(
            source,
            witness,
            preparation,
            checked_current=True,
            exact_target_charts=original_partition,
        ):
            return None
        if _partition_findings(
            source,
            witness,
            preparation,
            checked_current=True,
            exact_target_charts=actual_partition,
        ):
            raise ValueError(
                "Actual planar charts do not reproduce the complete source partition."
            )
        # Partition triangles alone describe a chordal trim approximation.
        # A derived exact atlas is admissible only if its omitted pole and
        # curved-trim regions have independently proved zero physical extent.
        for patch in source.patches:
            patch_rows = tuple(
                (cell_id, chart)
                for cell_id, row_patch, chart in zip(
                    ids, patches, actual_partition, strict=True
                )
                if row_patch == patch
            )
            patch_charts = tuple(chart for _, chart in patch_rows)
            if source.collapsed_pole_slivers(patch, patch_charts):
                return None
            _, lenses = source._trim_partition_reference_unchecked(
                patch, patch_charts, preparation
            )
            if lenses:
                caps = _curved_trim_lens_caps(
                    source.domain.patches[patch].surface, patch_rows, lenses, preparation
                )
                if any(value != 0 for value in caps.values()):
                    return None
        validate_surface_source_pieces(
            source.domain,
            np.asarray(witness.patches),
            np.asarray(
                [[[float(value) for value in point] for point in row] for row in actual]
            ),
            np.asarray(witness.source_root_cell_ids),
            witness.source_piece_ids,
            exact_charts=actual,
            cell_kind="triangle",
        )
    except NotImplementedError:
        return None
    actual_by_id = dict(zip(ids, actual, strict=True))
    return tuple(actual_by_id[int(value)] for value in charts.cell_global_ids)


def _poly_is_affine(value: Polynomial | RationalPolynomial, /) -> bool:
    return isinstance(value, dict) and all(sum(power) <= 1 for power in value)


def _cell_global_rows(
    mesh: CellMesh, /
) -> dict[int, tuple[int, int, CellBlock | PolyhedralBlock]]:
    return {
        int(identifier): (block_index, row, block)
        for block_index, block in enumerate(mesh.blocks)
        for row, identifier in enumerate(np.asarray(block.global_ids, dtype=np.int64))
    }


def _cell_rows_for_ids(
    mesh: CellMesh, identifiers: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve cell IDs in bulk, leaving missing rows marked with ``-1``."""
    banks = tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    all_ids = np.concatenate(banks) if banks else np.empty(0, dtype=np.int64)
    if not all_ids.size:
        missing = np.full(identifiers.shape, -1, dtype=np.int64)
        return all_ids, missing, missing.copy()
    blocks = np.concatenate(
        tuple(
            np.full(bank.size, index, dtype=np.int64) for index, bank in enumerate(banks)
        )
    )
    rows = np.concatenate(tuple(np.arange(bank.size, dtype=np.int64) for bank in banks))
    order = np.argsort(all_ids, kind="stable")
    sorted_ids = all_ids[order]
    positions = np.searchsorted(sorted_ids, identifiers)
    valid = positions < sorted_ids.size
    safe = np.minimum(positions, sorted_ids.size - 1)
    valid &= sorted_ids[safe] == identifiers
    selected = order[safe]
    return (
        all_ids,
        np.where(valid, blocks[selected], -1),
        np.where(valid, rows[selected], -1),
    )


def _curve_target_chart_rows(
    mesh: CellMesh,
    witness: SourceBoundaryChartWitness,
    /,
) -> tuple[tuple[int, int], ...]:
    from ...discretization._cell_complex import (
        PolygonalConnectivity,
        PolyhedralConnectivity,
        TetrahedralConnectivity,
    )
    from ...discretization._cell_mesh import SimplicialConnectivity
    from ...discretization._hexahedral import HexahedralConnectivity

    cells = _cell_global_rows(mesh)
    parent_id_values = np.asarray(witness.cell_global_ids, dtype=np.int64)
    target_id_values = np.asarray(witness.entity_global_ids, dtype=np.int64)
    local_entity_values = np.asarray(witness.local_entity_indices, dtype=np.int64)
    if (
        parent_id_values.ndim != 1
        or target_id_values.shape != parent_id_values.shape
        or local_entity_values.shape != parent_id_values.shape
        or parent_id_values.size != len(witness.source_chart_ids)
    ):
        raise ValueError("Curve target witness row identities are malformed.")
    parent_ids = tuple(int(parent_id_values[row]) for row in range(parent_id_values.size))
    target_ids = tuple(int(target_id_values[row]) for row in range(target_id_values.size))
    local_entities = tuple(
        int(local_entity_values[row]) for row in range(local_entity_values.size)
    )
    references = tuple(
        _fractions_from_chart_tokens(witness.target_reference_rational_tokens, row)
        for row in range(len(witness.source_chart_ids))
    )
    if len(set(zip(target_ids, witness.source_chart_ids, strict=True))) != len(
        target_ids
    ):
        raise ValueError(
            "Curve source chart witness repeats one target-edge/source-chart map."
        )
    if witness.reference_dimension != mesh.topological_dimension:
        raise ValueError(
            "Curve target chart references must use parent-cell coordinates."
        )
    edge_lookup: dict[tuple[int, int], int] = {}
    if mesh.topological_dimension > 1:
        connectivity = mesh.connectivity
        if isinstance(connectivity, SimplicialConnectivity):
            edge_vertices = np.asarray(connectivity.entities[1], dtype=np.int64)
        elif isinstance(
            connectivity,
            (
                PolygonalConnectivity,
                PolyhedralConnectivity,
                TetrahedralConnectivity,
                HexahedralConnectivity,
            ),
        ):
            edge_vertices = np.asarray(connectivity.edges, dtype=np.int64)
        else:
            raise TypeError("Cell mesh connectivity has no certified local edge routes.")
        edge_ids = np.asarray(mesh.entity_set(1).entity_ids, dtype=np.int64)
        vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
        if edge_vertices.shape != (edge_ids.size, 2):
            raise ValueError(
                "Cell mesh edge routes do not align with the entity identity bank."
            )
        for edge_row in range(edge_vertices.shape[0]):
            first_vertex = int(vertex_ids[int(edge_vertices[edge_row, 0])])
            second_vertex = int(vertex_ids[int(edge_vertices[edge_row, 1])])
            edge_lookup[
                (min(first_vertex, second_vertex), max(first_vertex, second_vertex))
            ] = int(edge_ids[edge_row])
    output: list[tuple[int, int]] = []
    for row in range(len(parent_ids)):
        parent_id = parent_ids[row]
        entity_id = target_ids[row]
        local_entity = local_entities[row]
        found = cells.get(parent_id)
        if found is None:
            raise ValueError(
                "Curve source chart witness names an absent parent mesh cell."
            )
        block_index, cell_row, block = found
        if not isinstance(block, CellBlock):
            raise TypeError(
                "Curve chart ancestry requires standard reference-cell blocks."
            )
        target_reference = references[row]
        if mesh.topological_dimension == 1:
            if (
                local_entity != -1
                or entity_id != parent_id
                or block.cell_kind != "interval"
            ):
                raise ValueError(
                    "One-dimensional curve charts must bind interval target cells."
                )
            interval_vertices = np.asarray(
                reference_cell_topology("interval").vertices, dtype=np.float64
            )
            expected = (
                (Fraction.from_float(float(interval_vertices[0, 0])),),
                (Fraction.from_float(float(interval_vertices[1, 0])),),
            )
        else:
            if local_entity < 0:
                raise ValueError(
                    "A curve chart on a higher-dimensional mesh requires a local edge route."
                )
            topology = reference_cell_topology(block.cell_kind)
            edges = topology.entities[1]
            if local_entity >= len(edges):
                raise ValueError(
                    "Curve chart witness names an absent local parent-cell edge."
                )
            edge = edges[int(local_entity)]
            reference_vertices_array = np.asarray(topology.vertices, dtype=np.float64)
            reference_vertices: tuple[tuple[Fraction, ...], ...] = tuple(
                tuple(
                    Fraction.from_float(float(reference_vertices_array[vertex, axis]))
                    for axis in range(reference_vertices_array.shape[1])
                )
                for vertex in range(reference_vertices_array.shape[0])
            )
            expected = tuple(reference_vertices[int(index)] for index in edge)
            cell_vertices = np.asarray(block.vertices, dtype=np.int64)[cell_row]
            first_vertex = int(mesh.vertex_global_ids[int(cell_vertices[int(edge[0])])])
            second_vertex = int(mesh.vertex_global_ids[int(cell_vertices[int(edge[1])])])
            global_edge = (
                min(first_vertex, second_vertex),
                max(first_vertex, second_vertex),
            )
            if edge_lookup.get(global_edge) != entity_id:
                raise ValueError(
                    "Curve chart witness changes its actual mesh-edge ancestry."
                )
        if set(target_reference) != set(expected):
            raise ValueError(
                "Curve chart reference endpoints do not cover the complete target edge."
            )
        target_orientation = 1 if target_reference == expected else -1
        parameter = _fractions_from_chart_tokens(
            witness.source_parameter_rational_tokens, row
        )
        source_orientation = 1 if parameter[1][0] > parameter[0][0] else -1
        if int(witness.orientations[row]) != source_orientation * target_orientation:
            raise ValueError(
                "Curve chart orientation contradicts its exact target/source edge map."
            )
        output.append((block_index, cell_row))
    return tuple(output)


def _target_vertex_exact_coordinates(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    vertex_global_ids: ArrayLike,
    /,
) -> tuple[tuple[ExactScalar, ...], ...]:
    requested_vertex_ids = np.asarray(vertex_global_ids, dtype=np.int64)
    if requested_vertex_ids.ndim != 1:
        raise ValueError("Target vertex IDs must form a one-dimensional global-ID bank.")
    if mesh.blocks and all(isinstance(block, PolyhedralBlock) for block in mesh.blocks):
        exact_vertices = _polyhedral_vertex_source_coordinates(mesh, geometry)
        output: list[tuple[ExactScalar, ...]] = []
        for row in range(requested_vertex_ids.size):
            identifier = int(requested_vertex_ids[row])
            point = exact_vertices.get(identifier)
            if point is None:
                raise ValueError(
                    "Source witness names an absent target polyhedral vertex."
                )
            output.append(point)
        return tuple(output)
    vertex_ids = _integer_vector(mesh.vertex_global_ids)
    vertex_rows = {identifier: row for row, identifier in enumerate(vertex_ids)}
    elements, routes, _ = geometry.resolve(mesh)
    coefficients = tuple(geometry.source_coordinates())
    mesh_coordinates = np.asarray(mesh.coordinates, dtype=np.float64)
    from ...discretization._cell_geometry import CellVertexGeometryElement

    # One sorted incidence index per block: each requested vertex visits only
    # its incident (cell, position) slots instead of scanning every cell.
    block_incidences: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for block in mesh.blocks:
        connectivity = np.asarray(block.vertices, dtype=np.int64)
        flat = connectivity.reshape(-1)
        order = np.argsort(flat, kind="stable")
        block_incidences.append((connectivity, flat[order], order))
    target_points: list[tuple[ExactScalar, ...]] = []
    for request_row in range(requested_vertex_ids.size):
        vertex_id = requested_vertex_ids[request_row]
        local_vertex = vertex_rows.get(int(vertex_id))
        if local_vertex is None:
            raise ValueError("Source witness names an absent target mesh vertex.")
        incident: list[tuple[ExactScalar, ...]] = []
        for block_index, block in enumerate(mesh.blocks):
            connectivity, sorted_vertices, order = block_incidences[block_index]
            first = int(np.searchsorted(sorted_vertices, local_vertex, side="left"))
            last = int(np.searchsorted(sorted_vertices, local_vertex, side="right"))
            if first == last:
                continue
            slots = tuple(
                divmod(int(slot), connectivity.shape[1]) for slot in order[first:last]
            )
            if isinstance(block, PolyhedralBlock):
                element = elements[block_index]
                if not isinstance(element, CellVertexGeometryElement):
                    raise TypeError(
                        "Polyhedral target vertices require vertex-coordinate maps."
                    )
                route = np.asarray(routes[block_index], dtype=np.int64)
                if route.shape != connectivity.shape:
                    raise ValueError(
                        "Polyhedral target vertex routes must align with block vertices."
                    )
                for cell_row, position in slots:
                    coefficient_row = int(route[cell_row, position])
                    if coefficient_row < 0 or coefficient_row >= len(coefficients):
                        raise ValueError(
                            "Polyhedral target vertex route names no source coordinate."
                        )
                    exact_point = tuple(coefficients[coefficient_row])
                    if len(exact_point) != mesh.ambient_dimension:
                        raise ValueError(
                            "Polyhedral target vertex map has the wrong ambient dimension."
                        )
                    if any(
                        not (
                            coefficient_endpoint(value, upper=False)
                            <= float(mesh_coordinates[local_vertex, axis])
                            <= coefficient_endpoint(value, upper=True)
                        )
                        for axis, value in enumerate(exact_point)
                    ):
                        raise ValueError(
                            "Polyhedral target vertex differs from its exact coordinate route."
                        )
                    incident.append(exact_point)
                continue
            if not isinstance(block, CellBlock):
                raise TypeError(
                    "Target vertex maps require standard or polyhedral cell blocks."
                )
            topology = reference_cell_topology(block.cell_kind)
            route = np.asarray(routes[block_index], dtype=np.int64)
            reference_vertices = np.asarray(topology.vertices, dtype=np.float64)
            for cell_row, position in slots:
                reference_vertex = tuple(
                    Fraction(float(reference_vertices[position, axis]))
                    for axis in range(reference_vertices.shape[1])
                )
                local_coordinates = tuple(
                    coefficients[int(route[cell_row, route_index])]
                    for route_index in range(route.shape[1])
                )
                element = elements[block_index]
                if not isinstance(element, ScalarCoordinateElement):
                    raise TypeError(
                        "Target vertex maps require a scalar coordinate element."
                    )
                expressions = coordinate_map_expressions(
                    element, local_coordinates, cell_row=cell_row
                )
                if len(expressions) != mesh.ambient_dimension:
                    raise ValueError(
                        "Target coordinate map dimension differs from its witness source."
                    )
                incident.append(
                    tuple(
                        evaluate_expression(expression, reference_vertex)
                        for expression in expressions
                    )
                )
        if not incident:
            raise ValueError(
                "Source witness target vertex has no incident mapped mesh cell."
            )
        target = incident[0]
        if any(candidate != target for candidate in incident[1:]):
            raise ValueError(
                "Incident CellGeometrySpec maps do not define one exact target vertex point."
            )
        target_points.append(target)
    return tuple(target_points)


def _source_point_correspondences(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryPointWitness,
    /,
) -> tuple[
    tuple[int, ...],
    tuple[tuple[tuple[ExactScalar, ...], tuple[ExactScalar, ...]], ...],
    tuple[tuple[ExactScalar, ...], ...],
]:
    from .._curve_boundary import ParametricCurveBoundarySource
    from .._mapped_reference_boundary import MappedReferenceBoundarySource
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource
    from .._surface_source_support import SurfaceNativeRestrictionBoundarySource
    from ..reconstruction._boundary import ReconstructedTriangleBoundarySource

    domain_query: MeshingDomainBoundarySource | None = None
    mapped_query: MappedReferenceBoundarySource | None = None
    pwl_query: PiecewiseLinearBoundarySource | None = None
    curve_query: ParametricCurveBoundarySource | None = None
    if isinstance(source, MeshingDomainBoundarySource):
        domain_query = source
        query_id = source.source_scope_id
        source.require_current()
    elif isinstance(source, SurfaceNativeRestrictionBoundarySource):
        domain_query = source.root
        query_id = source.source_scope_id
        source.require_current()
    elif isinstance(source, ReconstructedTriangleBoundarySource):
        from .. import _source_fidelity as _fidelity_facade

        domain_query = _fidelity_facade._reconstructed_domain_query(source)
        query_id = domain_query.source_scope_id
        domain_query.require_current()
    elif isinstance(source, ParametricCurveBoundarySource):
        curve_query = source
        query_id = source.query_id
        source.require_current()
    elif isinstance(source, MappedReferenceBoundarySource):
        mapped_query = source
        query_id = source.query_id
        source.require_current()
    elif isinstance(source, PiecewiseLinearBoundarySource):
        if source.entity_dimension != 0:
            raise TypeError(
                "PWL point witnesses require a zero-dimensional boundary query."
            )
        pwl_query = source
        query_id = source.query_id
        source.require_current()
    else:
        raise TypeError(
            "Source point witnesses require retained domain, reconstructed, surface restriction, parametric-curve, mapped-root, or PWL point authority."
        )
    if (
        witness.mesh_id != mesh.mesh_id
        or witness.geometry_id != cell_geometry_id(geometry)
        or witness.topology_id != mesh.topology_id
        or witness.source_id != source.source_id
        or witness.source_revision != source.source_revision
        or witness.source_query_id != query_id
    ):
        raise ValueError(
            "Source point witness is bound to different source, query, mesh, or geometry operands."
        )
    renewed = SourceBoundaryPointWitness(
        mesh_id=witness.mesh_id,
        geometry_id=witness.geometry_id,
        topology_id=witness.topology_id,
        source_id=witness.source_id,
        source_revision=witness.source_revision,
        source_query_id=witness.source_query_id,
        vertex_global_ids=np.asarray(witness.vertex_global_ids),
        source_entity_ids=witness.source_entity_ids,
        occurrence_paths=witness.occurrence_paths,
    )
    if renewed.witness_id != witness.witness_id:
        raise ValueError(
            "Source point witness identity does not reproduce its current arrays."
        )

    source_rows: list[int] = []
    source_points: list[tuple[tuple[ExactScalar, ...], tuple[ExactScalar, ...]]] = []
    if domain_query is not None:
        domain = domain_query.domain
        covered_corners = _query_source_corner_rows(domain_query)
        for entity_id, occurrence in zip(
            witness.source_entity_ids, witness.occurrence_paths, strict=True
        ):
            source_row = domain.resolve_entity_id(
                0, entity_id, occurrence_path=occurrence
            )
            if source_row not in covered_corners:
                raise ValueError(
                    "Source point witness names a corner outside its retained source query scope."
                )
            source_rows.append(source_row)
            source_points.append(domain.source_corner_point_bounds(source_row))
    elif pwl_query is not None:
        witness_keys = tuple(
            zip(witness.source_entity_ids, witness.occurrence_paths, strict=True)
        )
        query_keys = pwl_query.selected_source_keys(0)
        if len(witness_keys) != len(query_keys) or set(witness_keys) != set(query_keys):
            raise ValueError("PWL point witness omits or adds a selected source vertex.")
        for entity_id, occurrence in zip(
            witness.source_entity_ids, witness.occurrence_paths, strict=True
        ):
            source_row = pwl_query.source_row_for_entity_key(0, (entity_id, occurrence))
            point = pwl_query.point_coordinates(entity_id, occurrence)
            source_rows.append(int(pwl_query.source_rows[source_row]))
            source_points.append((point, point))
    elif mapped_query is not None:
        authority = mapped_query.authority
        complex_ = authority.complex
        source_vertex_ids = np.asarray(complex_.vertex_entity_ids, dtype=np.int64)
        source_paths = tuple(tuple(path) for path in complex_.vertex_occurrence_paths)
        root_vertex_ids = np.asarray(
            authority.root_relation.vertex_root_global_ids, dtype=np.int64
        )
        if (
            len(source_paths) != source_vertex_ids.size
            or root_vertex_ids.shape != source_vertex_ids.shape
        ):
            raise ValueError(
                "Mapped PLC point identities and root ancestry banks are misaligned."
            )
        source_keys = tuple(
            authority.source_entity_key_for_scope(0, int(identifier))
            for identifier in source_vertex_ids
        )
        if any(key[1] != source_paths[row] for row, key in enumerate(source_keys)):
            raise ValueError(
                "Mapped PLC point keys change their authored occurrence paths."
            )
        requested_keys = tuple(
            zip(witness.source_entity_ids, witness.occurrence_paths, strict=True)
        )
        if len(set(requested_keys)) != len(requested_keys):
            raise ValueError("Mapped source point witness repeats an authored point key.")
        mapped_rows: list[int] = []
        for key in requested_keys:
            matches = tuple(
                row for row, source_key in enumerate(source_keys) if source_key == key
            )
            if len(matches) != 1:
                raise ValueError(
                    "Mapped source point key is absent or ambiguous in the retained PLC vertex bank."
                )
            mapped_rows.append(matches[0])
        source_coordinates = _target_vertex_exact_coordinates(
            mapped_query.domain.reference_mesh,
            mapped_query.domain.source_geometry,
            root_vertex_ids[np.asarray(mapped_rows, dtype=np.int64)],
        )
        for source_row, point in zip(mapped_rows, source_coordinates, strict=True):
            source_rows.append(source_row)
            source_points.append((point, point))
    elif curve_query is not None:
        query_keys = tuple(
            zip(
                curve_query.point_entity_ids,
                curve_query.point_occurrence_paths,
                strict=True,
            )
        )
        for entity_id, occurrence in zip(
            witness.source_entity_ids, witness.occurrence_paths, strict=True
        ):
            try:
                source_row = query_keys.index((entity_id, occurrence))
            except ValueError as error:
                raise ValueError(
                    "Source point witness names an endpoint absent from its curve query."
                ) from error
            lower_values, upper_values = curve_query.source_point_bounds(
                entity_id, occurrence
            )
            lower_array = np.asarray(lower_values, dtype=np.float64)
            upper_array = np.asarray(upper_values, dtype=np.float64)
            if (
                lower_array.shape != (curve_query.ambient_dimension,)
                or upper_array.shape != lower_array.shape
                or np.any(~np.isfinite(lower_array))
                or np.any(~np.isfinite(upper_array))
                or np.any(lower_array > upper_array)
            ):
                raise ValueError(
                    "Curve query endpoint has no finite ordered source-point enclosure."
                )
            source_rows.append(source_row)
            source_points.append(
                (
                    tuple(Fraction.from_float(float(value)) for value in lower_array),
                    tuple(Fraction.from_float(float(value)) for value in upper_array),
                )
            )
    else:
        raise TypeError("Source point witness has no resolved source query authority.")
    target_points = _target_vertex_exact_coordinates(
        mesh, geometry, witness.vertex_global_ids
    )
    return tuple(source_rows), tuple(source_points), target_points


def _volume_boundary_facet_lookup(
    mesh: CellMesh, /
) -> dict[tuple[int, int], tuple[int, bool]]:
    from ...discretization._cell_complex import (
        PolyhedralConnectivity,
        TetrahedralConnectivity,
    )
    from ...discretization._cell_mesh import SimplicialConnectivity
    from ...discretization._hexahedral import HexahedralConnectivity

    if mesh.topological_dimension != 3:
        raise ValueError("Volume source charts require a three-dimensional cell mesh.")
    connectivity = mesh.connectivity
    cell_ids = np.asarray(mesh.entity_set(3).entity_ids, dtype=np.int64)
    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    boundary = np.asarray(mesh.boundary_masks[2], dtype=np.bool_)
    if isinstance(
        connectivity,
        (TetrahedralConnectivity, HexahedralConnectivity, SimplicialConnectivity),
    ):
        if (
            isinstance(connectivity, SimplicialConnectivity)
            and connectivity.dimension != 3
        ):
            raise ValueError("Simplicial volume fidelity requires tetrahedral cells.")
        from ...meshing.providers._native_plc_geometry import volume_cell_entity_rows

        _, local_face_rows = volume_cell_entity_rows(mesh, cell_ids)
        if (
            local_face_rows.ndim != 2
            or local_face_rows.shape[0] != cell_ids.size
            or np.any(local_face_rows < 0)
            or np.any(local_face_rows >= face_ids.size)
        ):
            raise ValueError(
                "Canonical volume cell faces do not bind the target face identity bank."
            )
        width = local_face_rows.shape[1]
        keys = zip(
            np.repeat(cell_ids, width).tolist(),
            np.tile(np.arange(width, dtype=np.int64), cell_ids.size).tolist(),
            strict=True,
        )
        values = zip(
            face_ids[local_face_rows].reshape(-1).tolist(),
            boundary[local_face_rows].reshape(-1).tolist(),
            strict=True,
        )
        return dict(zip(keys, values, strict=True))
    if isinstance(connectivity, PolyhedralConnectivity):
        if not np.array_equal(np.asarray(connectivity.cell_global_ids), cell_ids):
            raise ValueError("Polyhedral connectivity changes canonical volume cell IDs.")
        connectivity_face_ids = np.asarray(connectivity.face_global_ids, dtype=np.int64)
        if not np.array_equal(connectivity_face_ids, face_ids):
            raise ValueError(
                "Polyhedral connectivity changes canonical boundary face IDs."
            )
        owners = np.asarray(connectivity.face_owner, dtype=np.int64)
        owner_local = np.asarray(connectivity.face_owner_local, dtype=np.int64)
        neighbors = np.asarray(connectivity.face_neighbor, dtype=np.int64)
        neighbor_local = np.asarray(connectivity.face_neighbor_local, dtype=np.int64)
        routes: dict[tuple[int, int], tuple[int, bool]] = {}
        for face_row, (owner, local) in enumerate(zip(owners, owner_local, strict=True)):
            routes[(int(cell_ids[owner]), int(local))] = (
                int(face_ids[face_row]),
                bool(boundary[face_row]),
            )
            neighbor = int(neighbors[face_row])
            if neighbor >= 0:
                routes[(int(cell_ids[neighbor]), int(neighbor_local[face_row]))] = (
                    int(face_ids[face_row]),
                    bool(boundary[face_row]),
                )
        return routes
    raise TypeError("Cell mesh connectivity has no certified local volume-facet routes.")


def _polyhedral_vertex_source_coordinates(
    mesh: CellMesh, geometry: CellGeometrySpec, /
) -> dict[int, ExactPoint3]:
    from ...discretization._cell_geometry import CellVertexGeometryElement

    if mesh.topological_dimension != 3 or mesh.ambient_dimension != 3:
        raise ValueError(
            "Polyhedral target coordinates require a volume mesh in three-space."
        )
    elements, routes, _ = geometry.resolve(mesh)
    if any(not isinstance(element, CellVertexGeometryElement) for element in elements):
        raise TypeError(
            "Polyhedral source coordinates require vertex-defined CellGeometrySpec maps."
        )
    coefficients = tuple(geometry.source_coordinates())
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    mesh_coordinates = np.asarray(mesh.coordinates, dtype=np.float64)
    result: dict[int, ExactPoint3] = {}
    for block_index, block in enumerate(mesh.blocks):
        if not isinstance(block, PolyhedralBlock):
            raise TypeError("Polyhedral source coordinates require polyhedron blocks.")
        cells = np.asarray(block.vertices, dtype=np.int64)
        routes_ = np.asarray(routes[block_index], dtype=np.int64)
        if routes_.shape != cells.shape:
            raise ValueError(
                "Polyhedral CellGeometrySpec routes must map every cell vertex."
            )
        for cell_row in range(cells.shape[0]):
            row = cells[cell_row]
            for local_vertex in range(row.shape[0]):
                vertex_row = int(row[local_vertex])
                coefficient_row = int(routes_[cell_row, local_vertex])
                if coefficient_row < 0 or coefficient_row >= len(coefficients):
                    raise ValueError(
                        "A polyhedral vertex route names no source coordinate."
                    )
                exact_values = tuple(coefficients[coefficient_row])
                if len(exact_values) != 3:
                    raise ValueError(
                        "Polyhedral target vertices must lie in three-space."
                    )
                exact_point: ExactPoint3 = (
                    exact_values[0],
                    exact_values[1],
                    exact_values[2],
                )
                for axis in range(3):
                    value = exact_point[axis]
                    if not (
                        coefficient_endpoint(value, upper=False)
                        <= float(mesh_coordinates[vertex_row, axis])
                        <= coefficient_endpoint(value, upper=True)
                    ):
                        raise ValueError(
                            "A polyhedral mesh vertex is not the represented CellGeometrySpec source-map point."
                        )
                identifier = int(vertex_ids[vertex_row])
                previous = result.setdefault(identifier, exact_point)
                if previous != exact_point:
                    raise ValueError(
                        "Incident polyhedral CellGeometrySpec maps disagree at a shared vertex."
                    )
    return result


def polyhedral_face_triangle_vertex_ids(
    mesh: CellMesh, geometry: CellGeometrySpec, /
) -> tuple[tuple[int, tuple[int, int, int]], ...]:
    """Return exact-source-validated triangle rows for actual polyhedral faces."""
    return _polyhedral_face_triangle_vertex_ids(mesh, geometry, None)


def _polyhedral_face_triangle_vertex_ids(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    facets: dict[tuple[int, int], tuple[int, bool]] | None,
    /,
) -> tuple[tuple[int, tuple[int, int, int]], ...]:
    """Triangulate after reusing any facet lookup already validated for this call."""
    from ...discretization._cell_complex import PolyhedralConnectivity
    from ...discretization._polyhedral_locator import _triangulate_face

    if (
        mesh.topological_dimension != 3
        or mesh.ambient_dimension != 3
        or any(block.cell_kind != "polyhedron" for block in mesh.blocks)
        or not isinstance(mesh.connectivity, PolyhedralConnectivity)
    ):
        raise TypeError(
            "Polyhedral face triangulations require a three-dimensional PolyhedralConnectivity mesh."
        )
    exact_vertex_coordinates = _polyhedral_vertex_source_coordinates(mesh, geometry)
    if facets is None:
        _volume_boundary_facet_lookup(mesh)
    connectivity = mesh.connectivity
    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    face_offsets = np.asarray(connectivity.face_vertex_offsets, dtype=np.int64)
    face_values = np.asarray(connectivity.face_vertex_values, dtype=np.int64)
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    coordinates = np.asarray(mesh.coordinates, dtype=np.float64)
    if face_offsets.shape != (face_ids.size + 1,):
        raise ValueError("Polyhedral face loops do not align with target face entities.")

    def sign(value: ExactScalar, /) -> int:
        if isinstance(value, RadicalElement):
            return value.sign()
        return int(value > 0) - int(value < 0)

    def orient2(
        first: ExactPoint2,
        second: ExactPoint2,
        third: ExactPoint2,
        /,
    ) -> ExactScalar:
        return (second[0] - first[0]) * (third[1] - first[1]) - (second[1] - first[1]) * (
            third[0] - first[0]
        )

    def cross3(
        first: ExactPoint3,
        second: ExactPoint3,
        /,
    ) -> ExactPoint3:
        return (
            first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0],
        )

    def on_segment(
        first: ExactPoint2,
        second: ExactPoint2,
        point: ExactPoint2,
        /,
    ) -> bool:
        return min(first[0], second[0]) <= point[0] <= max(first[0], second[0]) and min(
            first[1], second[1]
        ) <= point[1] <= max(first[1], second[1])

    def intersects(
        first: ExactPoint2,
        second: ExactPoint2,
        third: ExactPoint2,
        fourth: ExactPoint2,
        /,
    ) -> bool:
        first_side = sign(orient2(first, second, third))
        second_side = sign(orient2(first, second, fourth))
        third_side = sign(orient2(third, fourth, first))
        fourth_side = sign(orient2(third, fourth, second))
        if first_side * second_side < 0 and third_side * fourth_side < 0:
            return True
        return (
            (first_side == 0 and on_segment(first, second, third))
            or (second_side == 0 and on_segment(first, second, fourth))
            or (third_side == 0 and on_segment(third, fourth, first))
            or (fourth_side == 0 and on_segment(third, fourth, second))
        )

    output: list[tuple[int, tuple[int, int, int]]] = []
    for face_row, face_id_raw in enumerate(face_ids):
        face_id = int(face_id_raw)
        loop = face_values[face_offsets[face_row] : face_offsets[face_row + 1]]
        if loop.ndim != 1 or loop.size < 3 or np.unique(loop).size != loop.size:
            raise ValueError("Polyhedral faces require unique ordered vertex loops.")
        points = tuple(
            exact_vertex_coordinates[int(vertex_ids[int(vertex)])] for vertex in loop
        )
        origin = points[0]
        normal: tuple[ExactScalar, ExactScalar, ExactScalar] | None = None
        for first in range(1, len(points) - 1):
            for second in range(first + 1, len(points)):
                first_vector: ExactPoint3 = (
                    points[first][0] - origin[0],
                    points[first][1] - origin[1],
                    points[first][2] - origin[2],
                )
                second_vector: ExactPoint3 = (
                    points[second][0] - origin[0],
                    points[second][1] - origin[1],
                    points[second][2] - origin[2],
                )
                candidate = cross3(first_vector, second_vector)
                if any(sign(value) for value in candidate):
                    normal = candidate
                    break
            if normal is not None:
                break
        if normal is None:
            raise ValueError("Polyhedral face source map is degenerate.")
        if any(
            sign(
                sum(
                    (normal[axis] * (point[axis] - origin[axis]) for axis in range(3)),
                    Fraction(0),
                )
            )
            for point in points
        ):
            raise ValueError(
                "Polyhedral face source-map vertices are not exactly coplanar."
            )
        dropped_axis = next(axis for axis, value in enumerate(normal) if sign(value))
        kept_axes = tuple(axis for axis in range(3) if axis != dropped_axis)
        projected: tuple[ExactPoint2, ...] = tuple(
            (point[kept_axes[0]], point[kept_axes[1]]) for point in points
        )
        polygon_area: ExactScalar = sum(
            (
                projected[index][0] * projected[(index + 1) % len(projected)][1]
                - projected[(index + 1) % len(projected)][0] * projected[index][1]
                for index in range(len(projected))
            ),
            Fraction(0),
        )
        polygon_sign = sign(polygon_area)
        if not polygon_sign:
            raise ValueError("Polyhedral face source-map projection is degenerate.")

        local_triangles = _triangulate_face(coordinates, loop)
        triangle_ids_list: list[tuple[int, int, int]] = []
        for triangle in local_triangles:
            if len(triangle) != 3:
                raise ValueError("Polyhedral face triangulation must contain triangles.")
            triangle_ids_list.append(
                (
                    int(vertex_ids[int(triangle[0])]),
                    int(vertex_ids[int(triangle[1])]),
                    int(vertex_ids[int(triangle[2])]),
                )
            )
        triangle_ids = tuple(triangle_ids_list)
        projected_by_id: dict[int, ExactPoint2] = {
            int(vertex_ids[int(local_vertex)]): projected[index]
            for index, local_vertex in enumerate(loop)
        }
        loop_ids = tuple(int(vertex_ids[int(vertex)]) for vertex in loop)
        edge_uses: dict[tuple[int, int], list[tuple[int, int]]] = {}
        triangle_area: ExactScalar = Fraction(0)
        for triangle in triangle_ids:
            triangle_points: tuple[ExactPoint2, ExactPoint2, ExactPoint2] = (
                projected_by_id[triangle[0]],
                projected_by_id[triangle[1]],
                projected_by_id[triangle[2]],
            )
            area = orient2(*triangle_points)
            if sign(area) != polygon_sign:
                raise ValueError(
                    "Polyhedral face triangulation orientation changes under its exact source map."
                )
            triangle_area += area
            for first, second in zip(
                triangle, (triangle[1], triangle[2], triangle[0]), strict=True
            ):
                edge_key = (min(first, second), max(first, second))
                edge_uses.setdefault(edge_key, []).append((first, second))
        if triangle_area != polygon_area:
            raise ValueError(
                "Polyhedral target triangles do not partition the exact CellGeometrySpec face."
            )
        boundary_edges = {
            tuple(sorted((first, second))): (first, second)
            for first, second in zip(loop_ids, (*loop_ids[1:], loop_ids[0]), strict=True)
        }
        for edge, oriented in edge_uses.items():
            if edge in boundary_edges:
                if oriented != [boundary_edges[edge]]:
                    raise ValueError(
                        "Polyhedral target triangles change the actual face boundary chain."
                    )
            elif len(oriented) != 2 or oriented[0] != oriented[1][::-1]:
                raise ValueError(
                    "Polyhedral target triangulation has an unpaired internal edge."
                )
        segments = tuple(edge_uses)
        for index, first_edge in enumerate(segments):
            for second_edge in segments[index + 1 :]:
                if set(first_edge) & set(second_edge):
                    continue
                if intersects(
                    projected_by_id[first_edge[0]],
                    projected_by_id[first_edge[1]],
                    projected_by_id[second_edge[0]],
                    projected_by_id[second_edge[1]],
                ):
                    raise ValueError(
                        "Polyhedral target triangulation has crossing face edges."
                    )
        output.extend((face_id, triangle) for triangle in triangle_ids)
    return tuple(output)


def _target_boundary_triangles(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    /,
) -> tuple[tuple[int, ...], tuple[Triangle3, ...]]:
    if mesh.topological_dimension != 3 or mesh.ambient_dimension != 3:
        raise ValueError(
            "Source distance evidence requires a three-dimensional volume mesh."
        )
    cells = _cell_global_rows(mesh)
    facet_routes = _volume_boundary_facet_lookup(mesh)
    elements, routes, _ = geometry.resolve(mesh)
    coefficients = tuple(geometry.source_coordinates())
    points_by_facet: dict[int, Triangle3] = {}
    for (cell_id, local_facet), (facet_id, boundary) in facet_routes.items():
        if not boundary:
            continue
        found = cells.get(cell_id)
        if found is None:
            raise ValueError("Target exterior facet names an absent volume cell.")
        block_index, cell_row, block = found
        if not isinstance(block, CellBlock):
            raise TypeError(
                "Source distance evidence requires standard reference-cell geometry."
            )
        topology = reference_cell_topology(block.cell_kind)
        face_routes = topology.entities[2]
        if local_facet < 0 or local_facet >= len(face_routes):
            raise ValueError("Target exterior facet leaves its reference volume cell.")
        local_vertices = face_routes[local_facet]
        if len(local_vertices) != 3:
            raise ValueError(
                "Source distance evidence currently requires triangular exterior facets."
            )
        route = np.asarray(routes[block_index][cell_row], dtype=np.int64)
        local = tuple(
            coefficients[int(route[route_index])] for route_index in range(route.shape[0])
        )
        element = elements[block_index]
        if not isinstance(element, ScalarCoordinateElement):
            raise TypeError(
                "Source distance evidence requires a scalar coordinate map element."
            )
        expressions = coordinate_map_expressions(element, local, cell_row=cell_row)
        if len(expressions) != 3 or not all(
            _poly_is_affine(value) for value in expressions
        ):
            raise ValueError(
                "Source distance evidence requires exact affine target facet maps."
            )
        reference_vertices = np.asarray(topology.vertices, dtype=np.float64)
        triangle_points: list[Point3] = []
        for local_vertex in local_vertices:
            arguments = tuple(
                Fraction(float(reference_vertices[int(local_vertex), axis]))
                for axis in range(reference_vertices.shape[1])
            )
            image = tuple(
                evaluate_expression(expression, arguments) for expression in expressions
            )
            if len(image) != 3:
                raise ValueError("Target facet map must take values in three-space.")
            first, second, third = image
            if (
                not isinstance(first, Fraction)
                or not isinstance(second, Fraction)
                or not isinstance(third, Fraction)
            ):
                raise ValueError(
                    "Source distance target triangles must have rational exact coordinates."
                )
            triangle_point: Point3 = (first, second, third)
            triangle_points.append(triangle_point)
        triangle: Triangle3 = (
            triangle_points[0],
            triangle_points[1],
            triangle_points[2],
        )
        if int(facet_id) in points_by_facet:
            raise ValueError("Target exterior face identity appears more than once.")
        points_by_facet[int(facet_id)] = triangle
    if not points_by_facet:
        raise ValueError(
            "Source distance evidence requires a nonempty target exterior surface."
        )
    facet_ids = tuple(sorted(points_by_facet))
    return facet_ids, tuple(points_by_facet[facet_id] for facet_id in facet_ids)


def _triangle_centroid_balls(
    triangles: tuple[Triangle3, ...], /
) -> tuple[list[Point3], list[Fraction]]:
    """Exact centroids and rational upper radii of balls containing each triangle."""
    centers: list[Point3] = []
    radii: list[Fraction] = []
    for triangle in triangles:
        center = (
            sum((point[0] for point in triangle), Fraction(0)) / 3,
            sum((point[1] for point in triangle), Fraction(0)) / 3,
            sum((point[2] for point in triangle), Fraction(0)) / 3,
        )
        centers.append(center)
        radii.append(
            max(
                fraction_sqrt_interval(
                    sum(
                        ((point[axis] - center[axis]) ** 2 for axis in range(3)),
                        Fraction(0),
                    )
                )[1]
                for point in triangle
            )
        )
    return centers, radii


def _outward_boundary_surface(
    mesh: CellMesh, triangle_values: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """The target's exterior tetrahedron faces as one outward indexed surface.

    Each face is oriented away from its tetrahedron's fourth vertex; the faces
    must realize exactly the exterior facet triangles ``triangle_values``.
    """
    cells = []
    for block in mesh.blocks:
        rows = np.asarray(block.vertices, dtype=np.int64)
        if not isinstance(block, CellBlock) or rows.ndim != 2 or rows.shape[1] != 4:
            raise ValueError(
                "Analytic distance evidence requires a tetrahedral target mesh."
            )
        cells.append(rows)
    tetrahedra = np.concatenate(cells, axis=0)
    coordinates = np.asarray(mesh.coordinates, dtype=np.float64)
    corners = coordinates[tetrahedra]
    edges = corners[:, 1:] - corners[:, :1]
    positive = np.linalg.det(edges) > 0.0
    oriented = np.where(positive[:, None], tetrahedra, tetrahedra[:, (1, 0, 2, 3)])
    faces = oriented[:, ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))].reshape((-1, 3))
    _, first, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    boundary = faces[np.sort(first[counts == 1])]
    used, compact = np.unique(boundary, return_inverse=True)
    vertices = coordinates[used]
    surface = compact.reshape(boundary.shape)

    def canonical(triangles: np.ndarray, /) -> np.ndarray:
        corners = triangles.reshape((-1, 3, 3))
        order = np.lexsort((corners[..., 2], corners[..., 1], corners[..., 0]), axis=-1)
        rows = np.take_along_axis(corners, order[..., None], axis=1).reshape((-1, 9))
        return rows[np.lexsort(rows.T[::-1])]

    if surface.shape[0] != triangle_values.shape[0] or not np.array_equal(
        canonical(vertices[surface]), canonical(triangle_values)
    ):
        raise ValueError(
            "Target exterior tetrahedron faces do not realize the exterior facets."
        )
    return vertices, surface


def _exact_point_shadows(points: Sequence[ExactPoint3], /) -> tuple[np.ndarray, float]:
    """Lower binary64 endpoints of exact points and the largest endpoint gap."""
    lower = np.asarray(
        [
            [coefficient_endpoint(value, upper=False) for value in point]
            for point in points
        ],
        dtype=np.float64,
    )
    upper = np.asarray(
        [
            [coefficient_endpoint(value, upper=True) for value in point]
            for point in points
        ],
        dtype=np.float64,
    )
    return lower, float(np.max(upper - lower))


def _exterior_target_triangles(
    mesh: CellMesh, geometry: CellGeometrySpec, /
) -> tuple[tuple[int, ...], np.ndarray, float]:
    """Exterior facet IDs, binary64 shadows (n, 3, 3) of their exact triangles,
    and a bound of every shadow vertex's distance to its exact point.

    A polyhedral mesh's exterior faces are the exact triangles
    ``polytope_face_triangles`` assigns them: the polygon of a planar face,
    the fan from the vertex average of a non-planar one.
    """
    if any(isinstance(block, PolyhedralBlock) for block in mesh.blocks):
        from ...discretization._cell_complex import PolyhedralConnectivity

        connectivity = mesh.connectivity
        if not isinstance(connectivity, PolyhedralConnectivity):
            raise TypeError("Polyhedral blocks require a PolyhedralConnectivity mesh.")
        offsets = np.asarray(connectivity.face_vertex_offsets, dtype=np.int64)
        values = np.asarray(connectivity.face_vertex_values, dtype=np.int64)
        face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
        rows = np.flatnonzero(np.asarray(mesh.boundary_masks[2], dtype=np.bool_))
        if not rows.size:
            raise ValueError("Source distance evidence requires an exterior surface.")
        exact = _polyhedral_vertex_source_coordinates(mesh, geometry)
        vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
        points: list[ExactPoint3] = []
        for row in rows.tolist():
            loop = vertex_ids[values[offsets[row] : offsets[row + 1]]].tolist()
            for triangle in polytope_face_triangles(
                tuple(exact[vertex] for vertex in loop)
            ):
                points.extend(triangle)
        shadows, gap = _exact_point_shadows(points)
        return (
            tuple(sorted(face_ids[rows].tolist())),
            shadows.reshape((-1, 3, 3)),
            2.0 * gap,
        )
    facet_ids, triangles = _target_boundary_triangles(mesh, geometry)
    shadows, gap = _exact_point_shadows(
        [point for triangle in triangles for point in triangle]
    )
    return facet_ids, shadows.reshape((-1, 3, 3)), 2.0 * gap


def _face_reference_chart(
    cell_kind: str,
    local_facet: int,
    target_vertices: tuple[tuple[Fraction, ...], ...],
    /,
) -> tuple[tuple[Triangle2, ...], tuple[Triangle2, ...]]:
    topology = reference_cell_topology(cell_kind)
    faces = topology.entities[2]
    if local_facet < 0 or local_facet >= len(faces):
        raise ValueError("A source chart witness names an absent local reference facet.")
    face_indices = faces[local_facet]
    if len(face_indices) not in (3, 4):
        raise ValueError(
            "Only triangular or quadrilateral volume facets have a chart witness."
        )
    reference_vertices_array = np.asarray(topology.vertices, dtype=np.float64)
    reference_vertices: tuple[tuple[Fraction, ...], ...] = tuple(
        tuple(
            Fraction.from_float(float(reference_vertices_array[vertex, axis]))
            for axis in range(reference_vertices_array.shape[1])
        )
        for vertex in range(reference_vertices_array.shape[0])
    )
    face_points = tuple(reference_vertices[int(index)] for index in face_indices)
    origin = face_points[0]
    first = tuple(face_points[1][axis] - origin[axis] for axis in range(3))
    second_point = face_points[2] if len(face_indices) == 3 else face_points[3]
    second = tuple(second_point[axis] - origin[axis] for axis in range(3))
    if len(face_indices) == 4 and any(
        face_points[2][axis] != origin[axis] + first[axis] + second[axis]
        for axis in range(3)
    ):
        raise ValueError(
            "Quadrilateral reference facets must be exact affine parallelograms."
        )
    coordinate_pair = next(
        (
            (left, right)
            for left in range(3)
            for right in range(left + 1, 3)
            if first[left] * second[right] - first[right] * second[left] != 0
        ),
        None,
    )
    if coordinate_pair is None:
        raise ValueError("Reference facet has a singular exact chart basis.")
    left, right = coordinate_pair
    scale = math.lcm(
        *(value.denominator for point in (origin, first, second) for value in point),
        *(value.denominator for point in target_vertices for value in point),
    )
    origin_int = tuple(value.numerator * (scale // value.denominator) for value in origin)
    first_int = tuple(value.numerator * (scale // value.denominator) for value in first)
    second_int = tuple(value.numerator * (scale // value.denominator) for value in second)
    determinant = (
        first_int[left] * second_int[right] - first_int[right] * second_int[left]
    )
    remaining = 3 - left - right
    mapped: list[Point2] = []
    for point in target_vertices:
        point_int = tuple(
            value.numerator * (scale // value.denominator) for value in point
        )
        offset = tuple(point_int[axis] - origin_int[axis] for axis in range(3))
        first_numerator = (
            offset[left] * second_int[right] - offset[right] * second_int[left]
        )
        second_numerator = (
            first_int[left] * offset[right] - first_int[right] * offset[left]
        )
        if (
            offset[remaining] * determinant
            != first_numerator * first_int[remaining]
            + second_numerator * second_int[remaining]
        ):
            raise ValueError(
                "Target reference chart leaves its actual local reference facet."
            )
        mapped.append(
            (
                Fraction(first_numerator, determinant),
                Fraction(second_numerator, determinant),
            )
        )
    domain: tuple[Triangle2, ...]
    if len(face_indices) == 3:
        domain = (
            (
                (Fraction(0), Fraction(0)),
                (Fraction(1), Fraction(0)),
                (Fraction(0), Fraction(1)),
            ),
        )
    else:
        domain = (
            (
                (Fraction(0), Fraction(0)),
                (Fraction(1), Fraction(0)),
                (Fraction(1), Fraction(1)),
            ),
            (
                (Fraction(0), Fraction(0)),
                (Fraction(1), Fraction(1)),
                (Fraction(0), Fraction(1)),
            ),
        )
    if len(mapped) != 3:
        raise ValueError("Target reference facet chart requires one exact triangle.")
    source_triangle: Triangle2 = (mapped[0], mapped[1], mapped[2])
    return (source_triangle,), domain


def _is_scoped_internal_core_source(source: object, /) -> bool:
    """Recognize only the independently reconstructed original core authority."""
    from .._mapped_reference_boundary import MappedReferenceBoundarySource

    if not isinstance(source, MappedReferenceBoundarySource):
        return False
    authority = source.authority
    if type(authority).__module__ != "phydrax.meshing._layer_core_facet_authority":
        return False
    from ...meshing._layer_core_facet_authority import MappedCoreFacetAuthority

    return type(authority) is MappedCoreFacetAuthority


def _require_reference_chart_partition(
    triangles: tuple[Triangle2, ...],
    domain: tuple[Triangle2, ...],
    /,
    *,
    require_complete: bool = True,
) -> None:
    if not triangles or any(_area2(triangle) == 0 for triangle in triangles):
        raise ValueError("Target reference chart pieces must be nondegenerate triangles.")
    # Pieces that are exactly the domain's own triangles (equal exact vertex
    # sets, any orientation) partition it: every caller's domain triangles are
    # nondegenerate and interior-disjoint.
    pieces = sorted(tuple(sorted(triangle)) for triangle in triangles)
    if pieces == sorted(tuple(sorted(triangle)) for triangle in domain) and len(
        set(pieces)
    ) == len(pieces):
        return
    # Box-disjoint pairs have zero intersection area; large banks screen whole
    # pair blocks before the same exact separation and clipping.
    covered_areas = [Fraction(0) for _ in triangles]
    for row, _, area in _partition_intersection_areas(
        triangles, domain, self_pairs=False
    ):
        covered_areas[row] += area
    for triangle, covered_area in zip(triangles, covered_areas, strict=True):
        if covered_area != abs(_area2(triangle)):
            raise ValueError("Target reference chart piece leaves its complete facet.")
    if any(
        area > 0
        for _, _, area in _partition_intersection_areas(
            triangles, triangles, self_pairs=True
        )
    ):
        raise ValueError("Target reference chart pieces have positive-measure overlap.")
    if require_complete and sum(
        (abs(_area2(triangle)) for triangle in triangles), Fraction(0)
    ) != sum((abs(_area2(triangle)) for triangle in domain), Fraction(0)):
        raise ValueError("Target reference chart pieces omit part of their mesh facet.")


def _polyhedral_surface_target_chart_rows(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    witness: SourceBoundaryChartWitness,
    cells: dict[int, tuple[int, int, CellBlock | PolyhedralBlock]],
    facets: dict[tuple[int, int], tuple[int, bool]],
    /,
    *,
    full_source: bool,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[Triangle2, ...],
    tuple[int, ...],
]:

    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    face_row_by_id = {int(value): row for row, value in enumerate(face_ids)}
    expected_lists: dict[int, list[tuple[int, int, int]]] = {
        int(value): [] for value in face_ids
    }
    for face_id, triangle in _polyhedral_face_triangle_vertex_ids(mesh, geometry, facets):
        expected_lists[face_id].append(triangle)
    expected_triangles = {
        face_id: tuple(triangles) for face_id, triangles in expected_lists.items()
    }
    if full_source:
        exterior_ids = {
            facet_id for facet_id, is_exterior in facets.values() if is_exterior
        }
        witnessed_ids = set(_integer_vector(witness.entity_global_ids))
        if not exterior_ids <= witnessed_ids:
            raise ValueError(
                "Full-source polyhedral chart witness must bind every exterior target facet."
            )

    target_triangles = np.asarray(witness.target_face_vertex_global_ids, dtype=np.int64)
    target_reference = np.asarray(witness.target_reference_vertices, dtype=np.float64)
    standard = (
        (Fraction(0), Fraction(0)),
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1)),
    )
    if target_triangles.shape != (
        len(witness.source_chart_ids),
        3,
    ) or target_reference.shape != (len(witness.source_chart_ids), 3, 2):
        raise ValueError(
            "Polyhedral chart rows require target triangle IDs and 2D face charts."
        )
    reference_rows = tuple(
        _exact_triangle2(
            _fractions_from_chart_tokens(witness.target_reference_rational_tokens, row)
        )
        for row in range(len(witness.source_chart_ids))
    )
    parent_triangles_by_face: dict[int, dict[tuple[int, int, int], list[Triangle2]]] = {}
    side_by_face: dict[int, tuple[int, int]] = {}
    target_rows: list[tuple[int, int]] = []
    for row, (cell_id, facet_id, local_facet) in enumerate(
        zip(
            np.asarray(witness.cell_global_ids, dtype=np.int64),
            np.asarray(witness.entity_global_ids, dtype=np.int64),
            np.asarray(witness.local_entity_indices, dtype=np.int64),
            strict=True,
        )
    ):
        found = cells.get(int(cell_id))
        actual = facets.get((int(cell_id), int(local_facet)))
        if (
            found is None
            or actual is None
            or actual[0] != int(facet_id)
            or int(facet_id) not in face_row_by_id
        ):
            raise ValueError(
                "Polyhedral chart witness changes an actual target face/cell incidence."
            )
        side = (int(cell_id), int(local_facet))
        previous_side = side_by_face.setdefault(int(facet_id), side)
        if previous_side != side:
            raise ValueError(
                "Each polyhedral face must use one consistent incident-cell side."
            )
        parent_triangle = (
            int(target_triangles[row, 0]),
            int(target_triangles[row, 1]),
            int(target_triangles[row, 2]),
        )
        if parent_triangle not in expected_triangles[int(facet_id)]:
            raise ValueError(
                "Polyhedral target triangle is not in the canonical actual face triangulation."
            )
        parent_triangles_by_face.setdefault(int(facet_id), {}).setdefault(
            parent_triangle, []
        ).append(reference_rows[row])
        target_rows.append((found[0], found[1]))
    for facet_id, parent_pieces in parent_triangles_by_face.items():
        if set(parent_pieces) != set(expected_triangles[facet_id]):
            raise ValueError(
                "Polyhedral source chart rows omit an actual target face triangle."
            )
        for pieces in parent_pieces.values():
            _require_reference_chart_partition(tuple(pieces), (standard,))
    return (
        tuple(target_rows),
        reference_rows,
        tuple(1 if _area2(triangle) > 0 else -1 for triangle in reference_rows),
    )


def _surface_target_chart_rows(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: MeshingDomainBoundarySource | None,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    full_source: bool | None = None,
    partial_target: bool = False,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[Triangle2, ...],
    tuple[int, ...],
]:
    if mesh.ambient_dimension != 3 or witness.chart_dimension != 2:
        raise ValueError(
            "Surface chart fidelity requires two-dimensional charts in three-space."
        )
    cell_ids = _integer_vector(witness.cell_global_ids)
    entities = np.asarray(witness.entity_global_ids, dtype=np.int64)
    local_entities = np.asarray(witness.local_entity_indices, dtype=np.int64)
    count = len(witness.source_chart_ids)
    if (
        len(cell_ids) != count
        or entities.shape != (count,)
        or local_entities.shape != (count,)
    ):
        raise ValueError(
            "Surface chart target identity rows must align with source chart rows."
        )
    all_cell_ids, block_rows, local_rows = _cell_rows_for_ids(
        mesh, np.asarray(cell_ids, dtype=np.int64)
    )
    if full_source is None:
        full_source = source is None or set(source.patches) == set(
            range(len(source.domain.patches))
        )
    if mesh.topological_dimension == 2:
        if witness.reference_dimension != 2 or np.any(local_entities != -1):
            raise ValueError(
                "Surface target charts must bind top-dimensional reference cells."
            )
        if not np.array_equal(entities, np.asarray(cell_ids, dtype=np.int64)):
            raise ValueError(
                "Surface target chart entities must equal their global cell IDs."
            )
        if full_source and set(cell_ids) != set(all_cell_ids.tolist()):
            raise ValueError(
                "Full-source surface chart witness must bind every target cell."
            )
        exact_rows: dict[tuple[tuple[tuple[int, int], ...], ...], Triangle2] = {}
        reference_list: list[Triangle2] = []
        for row, tokens in enumerate(witness.target_reference_rational_tokens):
            triangle = exact_rows.get(tokens)
            if triangle is None:
                triangle = _exact_triangle2(
                    _fractions_from_chart_tokens(
                        witness.target_reference_rational_tokens, row
                    )
                )
                exact_rows[tokens] = triangle
            reference_list.append(triangle)
        reference_triangles = tuple(reference_list)
        by_cell: dict[int, list[Triangle2]] = {}
        unique_cells = len(set(cell_ids)) == count
        for row in range(count):
            cell_id = cell_ids[row]
            block_index = int(block_rows[row])
            if block_index < 0:
                raise ValueError("Surface chart witness names an absent target cell.")
            if mesh.blocks[block_index].cell_kind != "triangle":
                raise ValueError(
                    "Surface source charts currently require triangle target cells."
                )
            if not unique_cells:
                by_cell.setdefault(cell_id, []).append(reference_triangles[row])
        standard: Triangle2 = (
            (Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(0)),
            (Fraction(0), Fraction(1)),
        )
        if unique_cells:
            for triangle in dict.fromkeys(reference_triangles):
                _require_reference_chart_partition((triangle,), (standard,))
        else:
            for triangles in by_cell.values():
                _require_reference_chart_partition(tuple(triangles), (standard,))
        orientations = {
            triangle: 1 if _area2(triangle) > 0 else -1
            for triangle in dict.fromkeys(reference_triangles)
        }
        return (
            tuple(zip(block_rows.tolist(), local_rows.tolist(), strict=True)),
            reference_triangles,
            tuple(orientations[triangle] for triangle in reference_triangles),
        )

    if mesh.topological_dimension != 3:
        raise ValueError(
            "Surface chart fidelity supports two-dimensional targets and volume boundaries."
        )
    facets = _volume_boundary_facet_lookup(mesh)
    polyhedral = np.asarray(witness.target_face_vertex_global_ids).size != 0
    if polyhedral:
        if witness.reference_dimension != 2:
            raise ValueError(
                "Polyhedral face charts use their explicit two-dimensional face coordinates."
            )
        return _polyhedral_surface_target_chart_rows(
            mesh,
            geometry,
            witness,
            _cell_global_rows(mesh),
            facets,
            full_source=full_source,
        )
    if witness.reference_dimension != 3:
        raise ValueError(
            "Standard volume-boundary charts retain three-dimensional parent-reference corners."
        )
    if any(
        block.cell_kind == "polyhedron" and np.any(block_rows == index)
        for index, block in enumerate(mesh.blocks)
    ):
        raise ValueError(
            "A polyhedral volume chart witness requires explicit target face triangle ancestry."
        )
    if full_source:
        boundary_ids = {
            identifier for identifier, boundary in facets.values() if boundary
        }
        target_entity_ids = {int(entities[row]) for row in range(entities.size)}
        if not boundary_ids <= target_entity_ids:
            raise ValueError(
                "Full-source volume chart witness must bind every exterior target facet."
            )

    exact_rows: dict[tuple[tuple[tuple[int, int], ...], ...], Triangle3] = {}
    parent_reference_triangles: list[Triangle3] = []
    for row in range(count):
        tokens = witness.target_reference_rational_tokens[row]
        triangle = exact_rows.get(tokens)
        if triangle is None:
            triangle = _exact_triangle3(
                _fractions_from_chart_tokens(
                    witness.target_reference_rational_tokens, row
                )
            )
            exact_rows[tokens] = triangle
        parent_reference_triangles.append(triangle)
    grouped: dict[tuple[int, int], list[Triangle2]] = {}
    domains: dict[tuple[int, int], tuple[Triangle2, ...]] = {}
    reference_rows: list[Triangle2] = []
    cell_rows: list[tuple[int, int]] = []
    orientation_signs: list[int] = []
    facet_conflicts = np.zeros(count, dtype=np.bool_)
    if count:
        order = np.argsort(entities, kind="stable")
        sorted_entities = entities[order]
        starts = np.r_[True, sorted_entities[1:] != sorted_entities[:-1]]
        first = np.maximum.accumulate(np.where(starts, np.arange(count), 0))
        first_rows = order[first]
        row_cells = np.asarray(cell_ids, dtype=np.int64)
        facet_conflicts[order] = (row_cells[order] != row_cells[first_rows]) | (
            local_entities[order] != local_entities[first_rows]
        )
    face_charts: dict[
        tuple[str, int, Triangle3], tuple[tuple[Triangle2, ...], tuple[Triangle2, ...]]
    ] = {}
    chart_orientations: dict[Triangle2, int] = {}
    for row in range(count):
        cell_id = cell_ids[row]
        local_entity = int(local_entities[row])
        entity_id = int(entities[row])
        block_index = int(block_rows[row])
        cell_row = int(local_rows[row])
        actual = facets.get((cell_id, local_entity))
        if block_index < 0 or actual is None or actual[0] != entity_id:
            raise ValueError(
                "Volume chart witness changes an actual target facet ancestry."
            )
        if facet_conflicts[row]:
            raise ValueError(
                "Each volume target facet must use one consistent incident-cell side."
            )
        block = mesh.blocks[block_index]
        if not isinstance(block, CellBlock):
            raise TypeError(
                "Standard volume-boundary charts require reference-cell blocks."
            )
        chart_key = (block.cell_kind, local_entity, parent_reference_triangles[row])
        face_chart = face_charts.get(chart_key)
        if face_chart is None:
            face_chart = _face_reference_chart(*chart_key)
            face_charts[chart_key] = face_chart
        target_charts, domain = face_chart
        if len(target_charts) != 1:
            raise ValueError("A volume chart row must map one parent-reference triangle.")
        target_chart = target_charts[0]
        key = (cell_id, local_entity)
        grouped.setdefault(key, []).append(target_chart)
        domains[key] = domain
        reference_rows.append(target_chart)
        cell_rows.append((block_index, cell_row))
        orientation = chart_orientations.get(target_chart)
        if orientation is None:
            orientation = 1 if _area2(target_chart) > 0 else -1
            chart_orientations[target_chart] = orientation
        orientation_signs.append(orientation)
    checked_partitions: set[tuple[tuple[Triangle2, ...], tuple[Triangle2, ...]]] = set()
    for key, triangles in grouped.items():
        partition = (tuple(triangles), domains[key])
        if partition not in checked_partitions:
            _require_reference_chart_partition(
                *partition, require_complete=not partial_target
            )
            checked_partitions.add(partition)
    return tuple(cell_rows), tuple(reference_rows), tuple(orientation_signs)
