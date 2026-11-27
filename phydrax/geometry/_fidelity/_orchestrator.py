#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Top-level continuous source-fidelity certification orchestration."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from ...discretization._cell_geometry import CellGeometrySpec, ScalarCoordinateElement
from ...discretization._cell_mesh import CellBlock, CellMesh
from ...discretization._coordinate_enclosure import (
    coordinate_map_expressions,
    evaluate_expression,
    ExactScalar,
)
from ...discretization._exact_algebraic_geometry import coefficient_endpoint
from ...discretization._reference_cell import reference_cell_topology
from ...discretization._surface_chart_records import (
    _exact_chart_from_tokens,
    SurfaceChartWitness,
)
from .._domain_boundary import CurvedTrimLens, MeshingDomainBoundarySource
from .._embedding_state import MeshCertificateFinding
from .._interval_enclosure import IntervalExtensionError
from .._mesh_certificates import MeshCertificateBinding
from .._meshing_domain import SourcePreparation
from .._rational import fraction_endpoint
from .._source_boundary_records import (
    SourceBoundaryChartCover,
    SourceBoundaryChartWitness,
    SourceBoundaryDistanceWitness,
    SourceBoundaryFaceImageWitness,
    SourceBoundaryPointWitness,
    SourceBoundaryQuery,
    SurfaceEnvelopeDistanceWitness,
)
from .._source_fidelity_certificate import (
    SourceFidelityCertificate,
    SourceFidelityWitness,
)
from ..brep._patches import AbstractSurfacePatch
from ._certifiers import (
    _certify_curve_chart_fidelity,
    _certify_distance_witness_fidelity,
    _certify_domain_surface_chart_fidelity,
    _certify_face_image_fidelity,
    _certify_mapped_root_chart_fidelity,
    _certify_piecewise_linear_curve_fidelity,
    _certify_piecewise_linear_surface_fidelity,
    _certify_reconstructed_chart_fidelity,
    _certify_source_point_fidelity,
    _certify_surface_envelope_fidelity,
    _unresolved_fidelity,
)
from ._chart_extraction import (
    _exact_affine_target_charts,
    _exact_triangle2,
    _integer_vector,
    _poly_is_affine,
    _preparation_for_chart_root,
    _surface_chart_witness_root,
    _surface_query_root,
    Point2,
    Triangle2,
)
from ._deviation_bounds import (
    _box_gap_upper,
    _curved_trim_lens_caps,
    _DerivativeCache,
    _distance_upper,
    _exact_surface_point_from_expressions,
    _normal_deviation_for_cell,
    _triangle_physical_normal,
)
from ._witness_validation import (
    _chart_point_tables,
    _partition_findings,
    ValidatedSourceFidelityWitness,
)


if TYPE_CHECKING:
    from ..._interpolation._bspline_extraction import PreparedSourceSpans
    from ..implicit._chart_restriction import (
        ImplicitChartPremise,
        ValidatedImplicitChartParent,
    )
    from ..implicit._source_charts import (
        _ImplicitChartHandoff,
        AdaptiveImplicitRootChartMap,
    )


type _TargetCornerMap = dict[int, tuple[tuple[ExactScalar, ...], ...]]
type _PatchEnclosureBundle = tuple[
    tuple[object, ...] | None,
    list[tuple[tuple[ExactScalar, ...], ...] | None],
    np.ndarray | None,
    list[tuple[np.ndarray, np.ndarray] | None],
    dict[int, Fraction],
    tuple[CurvedTrimLens, ...],
    dict[int, Fraction],
]


def _validate_fidelity_request(
    source: SourceBoundaryQuery,
    tolerance: float,
    maximum_normal_deviation: float | None,
    witness: SourceFidelityWitness | ValidatedSourceFidelityWitness | None,
    root_charts: AdaptiveImplicitRootChartMap | None,
    /,
) -> tuple[
    ValidatedSourceFidelityWitness | None,
    SourceFidelityWitness | None,
    float,
    float | None,
]:
    validated = None
    unpacked_witness: SourceFidelityWitness | None
    if isinstance(witness, ValidatedSourceFidelityWitness):
        validated = witness
        unpacked_witness = validated.witness
    else:
        unpacked_witness = witness
    if root_charts is not None:
        from ..implicit._adaptive_discovery import AdaptiveImplicitBoundarySource
        from ..implicit._source_charts import _AdaptiveImplicitBoundaryCarrier

        if (
            not isinstance(unpacked_witness, SourceBoundaryChartWitness)
            or unpacked_witness.chart_dimension != 2
            or not isinstance(
                source,
                (AdaptiveImplicitBoundarySource, _AdaptiveImplicitBoundaryCarrier),
            )
        ):
            raise ValueError(
                "Prepared implicit root charts require an adaptive implicit source "
                "and a face chart witness."
            )
    tolerance_ = float(tolerance)
    if not math.isfinite(tolerance_) or tolerance_ < 0.0:
        raise ValueError("source fidelity tolerance must be finite and nonnegative.")
    normal_limit = (
        None if maximum_normal_deviation is None else float(maximum_normal_deviation)
    )
    if normal_limit is not None and (
        not math.isfinite(normal_limit) or normal_limit < 0.0 or normal_limit > math.pi
    ):
        raise ValueError("maximum_normal_deviation must be None or radians in [0, pi].")
    if not isinstance(source, SourceBoundaryQuery):
        raise TypeError(
            "source must implement the immutable SourceBoundaryQuery contract."
        )
    return validated, unpacked_witness, tolerance_, normal_limit


def _dispatch_boundary_chart_witness(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    validated: ValidatedSourceFidelityWitness | None,
    root_charts: AdaptiveImplicitRootChartMap | None,
    root_chart_handoff: _ImplicitChartHandoff | None,
    preparation: SourcePreparation | None,
    chart_parent: ImplicitChartPremise | None,
    validated_chart_parent: ValidatedImplicitChartParent | None,
) -> SourceFidelityCertificate:
    from .._affine_plc_boundary import AffinePlcBoundarySource
    from .._mapped_reference_boundary import MappedReferenceBoundarySource
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource
    from ..reconstruction._boundary import ReconstructedTriangleBoundarySource

    if isinstance(source, (PiecewiseLinearBoundarySource, AffinePlcBoundarySource)):
        if witness.chart_dimension == 1:
            return _certify_piecewise_linear_curve_fidelity(
                mesh,
                geometry,
                source,
                witness,
                tolerance=tolerance,
                maximum_normal_deviation=maximum_normal_deviation,
                validated=validated,
            )
        if witness.chart_dimension == 2:
            return _certify_piecewise_linear_surface_fidelity(
                mesh,
                geometry,
                source,
                witness,
                tolerance=tolerance,
                maximum_normal_deviation=maximum_normal_deviation,
                validated=validated,
            )
        raise ValueError("PWL chart fidelity supports only edge and face strata.")
    if isinstance(source, MappedReferenceBoundarySource):
        return _certify_mapped_root_chart_fidelity(
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            validated=validated,
        )
    if witness.chart_dimension == 1:
        return _certify_curve_chart_fidelity(
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            validated=validated,
        )
    if witness.chart_dimension == 2:
        try:
            _surface_query_root(source)
        except TypeError:
            pass
        else:
            return _certify_domain_surface_chart_fidelity(
                mesh,
                geometry,
                source,
                witness,
                tolerance=tolerance,
                maximum_normal_deviation=maximum_normal_deviation,
                validated=validated,
                preparation=preparation,
            )
    if witness.chart_dimension == 2 and isinstance(
        source, ReconstructedTriangleBoundarySource
    ):
        return _certify_reconstructed_chart_fidelity(
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
        )
    if witness.chart_dimension == 2:
        from ..implicit._adaptive_discovery import AdaptiveImplicitBoundarySource
        from ..implicit._source_charts import (
            _AdaptiveImplicitBoundaryCarrier as _ChartCarrier,
            certify_adaptive_implicit_charts,
        )

        if isinstance(source, AdaptiveImplicitBoundarySource) or isinstance(
            source, _ChartCarrier
        ):
            return certify_adaptive_implicit_charts(
                mesh,
                geometry,
                source,
                witness if validated is None else validated,
                tolerance=tolerance,
                maximum_normal_deviation=maximum_normal_deviation,
                root_charts=root_charts,
                _handoff=root_chart_handoff,
                chart_parent=chart_parent,
                validated_chart_parent=validated_chart_parent,
            )
    return _unresolved_fidelity(
        mesh,
        geometry,
        source,
        tolerance=tolerance,
        maximum_normal_deviation=maximum_normal_deviation,
        witness=witness,
        coverage=None,
        findings=(
            MeshCertificateFinding(
                "source_fidelity_witness",
                "unresolved",
                "mesh",
                detail="The source boundary chart authority has no supported continuous evaluator.",
            ),
        ),
    )


def _dispatch_non_surface_chart_witness(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceFidelityWitness | None,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    validated: ValidatedSourceFidelityWitness | None,
    root_charts: AdaptiveImplicitRootChartMap | None,
    root_chart_handoff: _ImplicitChartHandoff | None,
    preparation: SourcePreparation | None,
    chart_parent: ImplicitChartPremise | None,
    validated_chart_parent: ValidatedImplicitChartParent | None,
) -> SourceFidelityCertificate | None:
    if isinstance(witness, SourceBoundaryDistanceWitness):
        return _certify_distance_witness_fidelity(
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
        )
    if isinstance(witness, SurfaceEnvelopeDistanceWitness):
        return _certify_surface_envelope_fidelity(
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            validated=validated,
        )
    if isinstance(witness, SourceBoundaryPointWitness):
        return _certify_source_point_fidelity(
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
        )
    if isinstance(witness, SourceBoundaryFaceImageWitness):
        return _certify_face_image_fidelity(
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            validated=validated,
            preparation=preparation,
        )
    if isinstance(witness, SourceBoundaryChartWitness):
        return _dispatch_boundary_chart_witness(
            mesh,
            geometry,
            source,
            witness,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            validated=validated,
            root_charts=root_charts,
            root_chart_handoff=root_chart_handoff,
            preparation=preparation,
            chart_parent=chart_parent,
            validated_chart_parent=validated_chart_parent,
        )
    return None


def _certify_quadrilateral_surface_chart_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    domain_source: MeshingDomainBoundarySource,
    witness: SurfaceChartWitness,
    preparation: SourcePreparation,
    coverage: SourceBoundaryChartCover,
    cell_ids: tuple[int, ...],
    patch_ids: tuple[int, ...],
    occurrence_paths: tuple[tuple[str, ...], ...],
    findings: list[MeshCertificateFinding],
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
) -> SourceFidelityCertificate:
    from .._domain_boundary import _rooted_patch_chart_junctions
    from .._surface_source_support import (
        SurfaceNativeRestrictionBoundarySource,
        SurfaceSourceRootAtlas,
    )

    try:
        uncertain_junction = any(
            junction.lower != junction.upper
            for patch in domain_source.patches
            for loop in _rooted_patch_chart_junctions(
                domain_source.domain, patch, preparation
            )
            for junction in loop
        )
    except (ArithmeticError, NotImplementedError, TypeError, ValueError):
        uncertain_junction = True
    if uncertain_junction:
        findings.append(
            MeshCertificateFinding(
                "source_chart_root_junction",
                "unresolved",
                "source_facet",
                detail="Exact quadrilateral fidelity requires exact trim junctions.",
            )
        )

    if not isinstance(source, SurfaceNativeRestrictionBoundarySource) or not isinstance(
        source.support.original, SurfaceSourceRootAtlas
    ):
        findings.append(
            MeshCertificateFinding(
                "source_chart_target_map",
                "unresolved",
                "mesh",
                detail="Exact quadrilateral fidelity requires a retained spline-root restriction proof.",
            )
        )
    else:
        try:
            source.support.prove_native_restrictions(
                mesh, geometry, chart_witness=witness
            )
        except (ArithmeticError, TypeError, ValueError, IndexError) as error:
            findings.append(
                MeshCertificateFinding(
                    "source_chart_target_map",
                    "unresolved",
                    "mesh",
                    detail=f"Exact quadrilateral source-map identity failed: {error}",
                )
            )
    if maximum_normal_deviation is not None:
        findings.append(
            MeshCertificateFinding(
                "source_chart_normal",
                "unresolved",
                "mesh",
                detail="Exact quadrilateral normal-deviation certification is unavailable.",
            )
        )
    if findings:
        return _unresolved_fidelity(
            mesh,
            geometry,
            source,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            witness=witness,
            coverage=coverage,
            findings=tuple(findings),
        )
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        None,
        np.zeros((len(cell_ids), 2), dtype=np.float64),
        0.0,
        0.0,
        0.0,
        0.0,
        None,
        None,
        cell_ids,
        patch_ids,
        occurrence_paths,
        witness,
        coverage,
        (),
    )


def _extract_affine_triangle_target_corners(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    selected_cells: set[int],
    findings: list[MeshCertificateFinding],
    /,
) -> _TargetCornerMap:
    elements, routes, _ = geometry.resolve(mesh)
    coefficients = tuple(geometry.source_coordinates())
    target_corners: _TargetCornerMap = {}
    reference_vertices = tuple(
        tuple(Fraction(float(value)) for value in point)
        for point in np.asarray(reference_cell_topology("triangle").vertices)
    )
    for block, element, route in zip(mesh.blocks, elements, routes, strict=True):
        if not isinstance(block, CellBlock) or block.cell_kind != "triangle":
            findings.append(
                MeshCertificateFinding(
                    "source_chart_target_map",
                    "unresolved",
                    "mesh",
                    detail="Continuous surface fidelity requires triangle target blocks.",
                )
            )
            continue
        if not isinstance(element, ScalarCoordinateElement):
            findings.append(
                MeshCertificateFinding(
                    "source_chart_target_map",
                    "unresolved",
                    "cell",
                    _integer_vector(block.global_ids),
                    detail="Continuous surface fidelity requires scalar coordinate elements.",
                )
            )
            continue
        route_rows = np.asarray(route, dtype=np.int64)
        block_cell_ids = np.asarray(block.global_ids, dtype=np.int64)
        for row_index in range(route_rows.shape[0]):
            row = route_rows[row_index]
            cell_id = int(block_cell_ids[row_index])
            if cell_id not in selected_cells:
                continue
            local = tuple(
                coefficients[int(row[route_index])] for route_index in range(row.shape[0])
            )
            expressions = coordinate_map_expressions(element, local, cell_row=row_index)
            if (
                block.cell_kind != "triangle"
                or len(expressions) != 3
                or not all(_poly_is_affine(expression) for expression in expressions)
            ):
                findings.append(
                    MeshCertificateFinding(
                        "source_chart_target_map",
                        "unresolved",
                        "cell",
                        (cell_id,),
                        detail="Continuous fidelity requires an exact affine target triangle map.",
                    )
                )
                continue
            target_corners[cell_id] = tuple(
                tuple(
                    evaluate_expression(expression, point) for expression in expressions
                )
                for point in reference_vertices
            )
    return target_corners


def _group_surface_chart_rows_by_patch(
    domain_source: MeshingDomainBoundarySource,
    witness: SurfaceChartWitness,
    preparation: SourcePreparation,
    target_corners: _TargetCornerMap,
    selected_cells: set[int],
    tolerance: float,
    /,
) -> dict[int, list[tuple[int, Triangle2]]]:
    witness_cell_ids = np.asarray(witness.cell_global_ids, dtype=np.int64)
    witness_patch_ids = np.asarray(witness.patches, dtype=np.int64)
    if witness_cell_ids.ndim != 1 or witness_patch_ids.shape != witness_cell_ids.shape:
        raise ValueError(
            "Surface chart witness rows do not align with actual target cells."
        )
    witness_ids = tuple(
        int(witness_cell_ids[row]) for row in range(witness_cell_ids.size)
    )
    witness_patches = tuple(
        int(witness_patch_ids[row]) for row in range(witness_patch_ids.size)
    )
    witness_charts = tuple(
        _exact_triangle2(_exact_chart_from_tokens(witness.chart_rational_tokens, row))
        for row in range(len(witness_ids))
    )
    if tolerance == 0.0 and domain_source.domain.accuracy == "exact_represented":
        # A planar target can cover the exact source set even when its actual
        # binary coordinates differ tangentially from the producer's UVs.
        # Reconstruct actual UVs from the target map and independently replay
        # the complete source-trim partition before using those coordinates.
        try:
            actual_charts = _exact_affine_target_charts(
                domain_source,
                witness_ids,
                witness_patches,
                witness_charts,
                target_corners,
                selected_cells,
            )
            if actual_charts is not None and not _partition_findings(
                domain_source,
                witness,
                preparation,
                checked_current=True,
                exact_target_charts=actual_charts,
            ):
                witness_charts = actual_charts
        except (ArithmeticError, FloatingPointError, TypeError, ValueError, IndexError):
            # The ordinary proof remains authoritative if exact inversion or
            # partition is unavailable; do not weaken its existing findings.
            pass
    by_patch: dict[int, list[tuple[int, Triangle2]]] = {}
    for cell_id, patch, chart in zip(
        witness_ids, witness_patches, witness_charts, strict=True
    ):
        if cell_id in selected_cells:
            by_patch.setdefault(patch, []).append((cell_id, _exact_triangle2(chart)))
    return by_patch


def _compute_patch_corner_intervals(
    surface: AbstractSurfacePatch,
    chart_rows: list[tuple[int, Triangle2]],
    exact_points_by_row: list[tuple[tuple[ExactScalar, ...], ...] | None],
    spans: PreparedSourceSpans | None,
    preparation: SourcePreparation,
    /,
) -> list[tuple[np.ndarray, np.ndarray] | None]:
    from .._meshing_domain import _outward_surface_parameter_box
    from .._source_interpolation import (
        _exact_rational_surface_point_bounds,
        _fraction_float_interval,
    )

    # Adjacent cells share corners; each source corner box is computed once.
    corner_boxes: dict[Point2, np.ndarray] = {}
    source_intervals_by_row: list[tuple[np.ndarray, np.ndarray] | None] = []
    for chart_row, (_, chart) in enumerate(chart_rows):
        if exact_points_by_row[chart_row] is not None:
            source_intervals_by_row.append(None)
            continue
        point_lower = np.empty((3, 3), dtype=np.float64)
        point_upper = np.empty_like(point_lower)
        for corner, uv in enumerate(chart):
            point_box = corner_boxes.get(uv)
            if point_box is None:
                exact_box = (
                    _exact_rational_surface_point_bounds(spans, uv)
                    if spans is not None
                    else None
                )
                if exact_box is not None:
                    point_box = np.asarray(
                        (
                            tuple(
                                fraction_endpoint(value[0], upper=False)
                                for value in exact_box
                            ),
                            tuple(
                                fraction_endpoint(value[1], upper=True)
                                for value in exact_box
                            ),
                        ),
                        dtype=np.float64,
                    )
                else:
                    u_bounds = _fraction_float_interval(uv[0])
                    v_bounds = _fraction_float_interval(uv[1])
                    parameter_box = _outward_surface_parameter_box(
                        surface,
                        (u_bounds[0], v_bounds[0]),
                        (u_bounds[1], v_bounds[1]),
                    )
                    point_box = preparation.surface_box(surface, parameter_box)
                if (
                    point_box.shape != (2, 3)
                    or np.any(~np.isfinite(point_box))
                    or np.any(point_box[0] > point_box[1])
                ):
                    raise ValueError(
                        "Source chart corner has no finite ordered physical point box."
                    )
                corner_boxes[uv] = point_box
            point_lower[corner] = point_box[0]
            point_upper[corner] = point_box[1]
        source_intervals_by_row.append((point_lower, point_upper))
    return source_intervals_by_row


def _validate_patch_enclosures(
    chart_count: int,
    exact_points_by_row: list[tuple[tuple[ExactScalar, ...], ...] | None],
    interpolation: np.ndarray | None,
    source_intervals_by_row: list[tuple[np.ndarray, np.ndarray] | None],
    /,
) -> bool:
    if (
        len(source_intervals_by_row) != chart_count
        or len(exact_points_by_row) != chart_count
    ):
        return False
    if interpolation is not None and (
        interpolation.shape != (chart_count,) or np.any(~np.isfinite(interpolation))
    ):
        return False
    for interval in source_intervals_by_row:
        if interval is None:
            continue
        lower, upper = interval
        if (
            lower.shape != (3, 3)
            or upper.shape != (3, 3)
            or np.any(~np.isfinite(lower))
            or np.any(~np.isfinite(upper))
            or np.any(lower > upper)
        ):
            return False
    return True


def _prepare_patch_surface_enclosures(
    domain_source: MeshingDomainBoundarySource,
    patch: int,
    surface: AbstractSurfacePatch,
    chart_rows: list[tuple[int, Triangle2]],
    preparation: SourcePreparation,
    derivatives: _DerivativeCache,
    findings: list[MeshCertificateFinding],
    /,
) -> _PatchEnclosureBundle | None:
    from .._source_interpolation import (
        _exact_surface_interpolation_bound,
        _exact_surface_map_is_rational_affine,
        exact_surface_coordinate_expressions,
    )

    try:
        try:
            exact_surface_map = exact_surface_coordinate_expressions(surface)
        except (ArithmeticError, FloatingPointError, TypeError, ValueError):
            exact_surface_map = None
        exact_points_by_row: list[tuple[tuple[ExactScalar, ...], ...] | None] = []
        for _, chart in chart_rows:
            if exact_surface_map is None:
                exact_points_by_row.append(None)
                continue
            point_0 = _exact_surface_point_from_expressions(exact_surface_map, chart[0])
            point_1 = _exact_surface_point_from_expressions(exact_surface_map, chart[1])
            point_2 = _exact_surface_point_from_expressions(exact_surface_map, chart[2])
            exact_points_by_row.append(
                None
                if point_0 is None or point_1 is None or point_2 is None
                else (point_0, point_1, point_2)
            )
        spans = (
            None if exact_surface_map is not None else derivatives.patch_spans(surface)
        )
        # Generic carriers are bounded after the endpoint errors fix each row's budget.
        interpolation: np.ndarray | None = None
        if exact_surface_map is not None:
            # The exact affine interpolant has identically zero residual.
            interpolation = (
                np.zeros(len(chart_rows), dtype=np.float64)
                if _exact_surface_map_is_rational_affine(exact_surface_map)
                else np.asarray(
                    [
                        _exact_surface_interpolation_bound(exact_surface_map, chart)
                        for _, chart in chart_rows
                    ],
                    dtype=np.float64,
                )
            )
        elif spans is not None:
            from .._meshing_domain import _spline_interpolation_bound_from_enclosures

            interpolation = np.asarray(
                [
                    _spline_interpolation_bound_from_enclosures(
                        chart, derivatives.span_enclosures(patch, spans, chart)
                    )
                    for _, chart in chart_rows
                ],
                dtype=np.float64,
            )
        source_intervals_by_row = _compute_patch_corner_intervals(
            surface, chart_rows, exact_points_by_row, spans, preparation
        )
        # A sliver's source image stays within its cap bound of the owner's
        # pole corner, whose target image is bounded by the endpoint error.
        sliver_caps: dict[int, Fraction] = {}
        target_charts = tuple(chart for _, chart in chart_rows)
        slivers = domain_source.collapsed_pole_slivers(patch, target_charts)
        for owner_row, sliver in slivers:
            owner = chart_rows[owner_row][0]
            sliver_caps[owner] = max(
                sliver_caps.get(owner, Fraction(0)),
                domain_source.pole_sliver_cap_bound(
                    patch, sliver, preparation=preparation
                ),
            )
        # Target charts follow a curved trim by chords. A chart point between a
        # chord and its arc is within the lens bound of both, so the directed
        # distances of every cell meeting the lens box grow by its surface image.
        # Currentness was validated once above, before the per-patch loop.
        _, lenses = domain_source._trim_partition_reference_unchecked(
            patch,
            (*target_charts, *(sliver for _, sliver in slivers)),
            preparation,
        )
        lens_caps = _curved_trim_lens_caps(
            surface, chart_rows, lenses, preparation, settle_zero=False
        )
    except (
        ArithmeticError,
        FloatingPointError,
        IntervalExtensionError,
        NotImplementedError,
        TypeError,
        ValueError,
    ) as error:
        findings.append(
            MeshCertificateFinding(
                "source_chart_interpolation",
                "unresolved",
                "source_facet",
                (patch,),
                detail=f"Continuous source interpolation enclosure is unavailable: {error}",
            )
        )
        return None
    if not _validate_patch_enclosures(
        len(chart_rows), exact_points_by_row, interpolation, source_intervals_by_row
    ):
        findings.append(
            MeshCertificateFinding(
                "source_chart_interpolation",
                "unresolved",
                "source_facet",
                (patch,),
                detail="Source interval enclosure has invalid shape or nonfinite endpoints.",
            )
        )
        return None
    return (
        exact_surface_map,
        exact_points_by_row,
        interpolation,
        source_intervals_by_row,
        sliver_caps,
        lenses,
        lens_caps,
    )


def _compute_patch_endpoint_errors(
    patch: int,
    chart_rows: list[tuple[int, Triangle2]],
    target_corners: _TargetCornerMap,
    exact_points_by_row: list[tuple[tuple[ExactScalar, ...], ...] | None],
    source_intervals_by_row: list[tuple[np.ndarray, np.ndarray] | None],
    findings: list[MeshCertificateFinding],
    /,
) -> dict[int, Fraction]:
    endpoint_errors: dict[int, Fraction] = {}
    for chart_row, (cell_id, _) in enumerate(chart_rows):
        corners = target_corners.get(cell_id)
        if corners is None:
            continue
        endpoint_error = Fraction(0)
        exact_source_points = exact_points_by_row[chart_row]
        if exact_source_points is None:
            source_interval = source_intervals_by_row[chart_row]
            if source_interval is None:
                findings.append(
                    MeshCertificateFinding(
                        "source_chart_interpolation",
                        "unresolved",
                        "source_facet",
                        (patch,),
                        detail="A source chart corner has no exact map or interval enclosure.",
                    )
                )
                continue
            source_point_lower, source_point_upper = source_interval
            for corner in range(3):
                component_errors = tuple(
                    _box_gap_upper(
                        float(source_point_lower[corner, axis]),
                        float(source_point_upper[corner, axis]),
                        corners[corner][axis],
                    )
                    for axis in range(3)
                )
                endpoint_error = max(endpoint_error, _distance_upper(component_errors))
        else:
            endpoint_error = max(
                (
                    _distance_upper(
                        tuple(
                            max(
                                abs(
                                    Fraction(
                                        coefficient_endpoint(
                                            target - source_value, upper=True
                                        )
                                    )
                                ),
                                abs(
                                    Fraction(
                                        coefficient_endpoint(
                                            target - source_value, upper=False
                                        )
                                    )
                                ),
                            )
                            for target, source_value in zip(
                                corners[corner],
                                exact_source_points[corner],
                                strict=True,
                            )
                        )
                    )
                    for corner in range(3)
                ),
                default=Fraction(0),
            )
        endpoint_errors[chart_row] = endpoint_error
    return endpoint_errors


def _resolve_patch_interpolation_and_lens_caps(
    domain_source: MeshingDomainBoundarySource,
    patch: int,
    surface: AbstractSurfacePatch,
    chart_rows: list[tuple[int, Triangle2]],
    preparation: SourcePreparation,
    exact_surface_map: tuple[object, ...] | None,
    interpolation: np.ndarray | None,
    endpoint_errors: dict[int, Fraction],
    sliver_caps: dict[int, Fraction],
    lenses: tuple[CurvedTrimLens, ...],
    lens_caps: dict[int, Fraction],
    tolerance: float,
    findings: list[MeshCertificateFinding],
    /,
) -> tuple[dict[int, Fraction], dict[int, Fraction]] | None:
    interpolation_bounds: dict[int, Fraction]
    if interpolation is not None:
        interpolation_bounds = {
            chart_row: Fraction(float(interpolation[chart_row]))
            for chart_row in endpoint_errors
        }
    else:
        budget_rows = tuple(endpoint_errors)
        try:
            adaptive_bounds = domain_source.domain.adaptive_interpolation_bounds(
                patch,
                tuple(chart_rows[chart_row][1] for chart_row in budget_rows),
                tuple(
                    Fraction(tolerance)
                    - endpoint_errors[chart_row]
                    - lens_caps.get(chart_rows[chart_row][0], Fraction(0))
                    for chart_row in budget_rows
                ),
                preparation=preparation,
            )
        except (
            ArithmeticError,
            FloatingPointError,
            IntervalExtensionError,
            NotImplementedError,
            TypeError,
            ValueError,
        ) as error:
            findings.append(
                MeshCertificateFinding(
                    "source_chart_interpolation",
                    "unresolved",
                    "source_facet",
                    (patch,),
                    detail=f"Continuous source interpolation enclosure is unavailable: {error}",
                )
            )
            return None
        interpolation_bounds = {}
        for chart_row, bound in zip(budget_rows, adaptive_bounds, strict=True):
            if bound is not None:
                interpolation_bounds[chart_row] = bound
        if len(interpolation_bounds) != len(budget_rows):
            findings.append(
                MeshCertificateFinding(
                    "source_chart_interpolation",
                    "unresolved",
                    "source_facet",
                    (patch,),
                    detail="Source interval enclosure has invalid shape or nonfinite endpoints.",
                )
            )
            return None
    if (
        exact_surface_map is not None
        and lens_caps
        and any(
            max(
                interpolation_bounds[chart_row] + endpoint_error,
                sliver_caps.get(chart_rows[chart_row][0], Fraction(0)) + endpoint_error,
            )
            + lens_caps.get(chart_rows[chart_row][0], Fraction(0))
            > Fraction(tolerance)
            for chart_row, endpoint_error in endpoint_errors.items()
        )
    ):
        try:
            exact_lens_caps = _curved_trim_lens_caps(
                surface, chart_rows, lenses, preparation, composed=True
            )
        except (
            ArithmeticError,
            FloatingPointError,
            IntervalExtensionError,
            NotImplementedError,
            TypeError,
            ValueError,
        ):
            exact_lens_caps = lens_caps
        lens_caps = {
            cell_id: min(cap, exact_lens_caps.get(cell_id, Fraction(0)))
            for cell_id, cap in lens_caps.items()
        }
    return interpolation_bounds, lens_caps


def _accumulate_patch_fidelity_bounds(
    domain_source: MeshingDomainBoundarySource,
    patch: int,
    chart_rows: list[tuple[int, Triangle2]],
    target_corners: _TargetCornerMap,
    endpoint_errors: dict[int, Fraction],
    interpolation_bounds: dict[int, Fraction],
    sliver_caps: dict[int, Fraction],
    lens_caps: dict[int, Fraction],
    row_for_id: dict[int, int],
    deviation_bounds: np.ndarray,
    normal_bounds: np.ndarray | None,
    derivatives: _DerivativeCache,
    tolerance: float,
    maximum_normal_deviation: float | None,
    findings: list[MeshCertificateFinding],
    /,
) -> tuple[Fraction, Fraction, Fraction]:
    mesh_to_source_upper = Fraction(0)
    source_to_mesh_upper = Fraction(0)
    normal_lower_max = Fraction(0)
    for chart_row, endpoint_error in endpoint_errors.items():
        cell_id, chart = chart_rows[chart_row]
        corners = target_corners[cell_id]
        deviation = interpolation_bounds[chart_row] + endpoint_error
        cap = sliver_caps.get(cell_id)
        if cap is not None:
            deviation = max(deviation, cap + endpoint_error)
        deviation += lens_caps.get(cell_id, Fraction(0))
        output_row = row_for_id[cell_id]
        deviation_upper = fraction_endpoint(deviation, upper=True, saturate=True)
        deviation_bounds[output_row] = (0.0, deviation_upper)
        mesh_to_source_upper = max(mesh_to_source_upper, deviation)
        source_to_mesh_upper = max(source_to_mesh_upper, deviation)
        if deviation > Fraction(tolerance):
            findings.append(
                MeshCertificateFinding(
                    "source_fidelity_tolerance",
                    "unresolved",
                    "cell",
                    (cell_id,),
                    detail="The continuous directed deviation upper bound exceeds the requested tolerance.",
                )
            )
        if maximum_normal_deviation is None or normal_bounds is None:
            continue
        target_cross = _triangle_physical_normal(corners)
        try:
            normal_evidence = _normal_deviation_for_cell(
                domain_source.domain,
                patch,
                chart,
                target_cross,
                derivatives,
                Fraction.from_float(maximum_normal_deviation),
            )
        except (IntervalExtensionError, TypeError, ValueError, FloatingPointError):
            normal_evidence = None
        if normal_evidence is None:
            findings.append(
                MeshCertificateFinding(
                    "normal_deviation_range",
                    "unresolved",
                    "cell",
                    (cell_id,),
                    detail="Source or actual target normal range is singular or unresolved.",
                )
            )
            continue
        normal_lower, normal_upper = normal_evidence
        normal_lower_max = max(normal_lower_max, normal_lower)
        normal_bounds[output_row] = fraction_endpoint(
            normal_upper, upper=True, saturate=True
        )
        if normal_lower > Fraction(maximum_normal_deviation):
            findings.append(
                MeshCertificateFinding(
                    "normal_deviation_limit",
                    "violated",
                    "cell",
                    (cell_id,),
                    detail="A certified pointwise normal-deviation lower bound exceeds the request.",
                )
            )
        elif normal_upper > Fraction(maximum_normal_deviation):
            findings.append(
                MeshCertificateFinding(
                    "normal_deviation_limit",
                    "unresolved",
                    "cell",
                    (cell_id,),
                    detail="The continuous normal-deviation upper bound exceeds the request.",
                )
            )
    return mesh_to_source_upper, source_to_mesh_upper, normal_lower_max


type _SurfaceChartPremise = tuple[
    MeshingDomainBoundarySource,
    SurfaceChartWitness,
    SourcePreparation,
    SourceBoundaryChartCover,
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[str, ...], ...],
    list[MeshCertificateFinding],
]


def _prepare_surface_chart_premise(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceFidelityWitness | None,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    validated: ValidatedSourceFidelityWitness | None,
    preparation: SourcePreparation | None,
) -> _SurfaceChartPremise | SourceFidelityCertificate:
    if witness is None:
        return _unresolved_fidelity(
            mesh,
            geometry,
            source,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            witness=None,
            coverage=None,
            findings=(
                MeshCertificateFinding(
                    "source_fidelity_witness",
                    "unresolved",
                    "mesh",
                    detail="Continuous source fidelity requires one source-bound fidelity witness.",
                ),
            ),
        )
    if not isinstance(witness, SurfaceChartWitness):
        raise TypeError(
            "witness must be a member of the exported SourceFidelityWitness union."
        )
    domain_source = _surface_chart_witness_root(source, mesh, geometry)
    if domain_source is None:
        return _unresolved_fidelity(
            mesh,
            geometry,
            source,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            witness=witness,
            coverage=None,
            findings=(
                MeshCertificateFinding(
                    "source_fidelity_witness",
                    "unresolved",
                    "mesh",
                    detail="The surface chart witness has no matching authoritative domain source.",
                ),
            ),
        )
    prepared = _preparation_for_chart_root(source, domain_source, preparation)
    coverage = domain_source.boundary_chart_cover(preparation=prepared)
    findings = list(coverage.findings)
    if not coverage.complete or coverage.semantics != "certified" or findings:
        findings.append(
            MeshCertificateFinding(
                "source_boundary_cover",
                "unresolved",
                "source_facet",
                detail="Independent source boundary chart coverage is not complete and certified.",
            )
        )
    try:
        if (
            validated is not None
            and validated.binds(mesh, geometry, source)
            and validated.witness is witness
            and validated.partition_findings is not None
        ):
            findings.extend(validated.partition_findings)
        else:
            findings.extend(_partition_findings(domain_source, witness, prepared))
        _, cell_ids, patch_ids, occurrence_paths = _chart_point_tables(
            domain_source, witness, mesh, geometry
        )
    except (TypeError, ValueError, IndexError) as error:
        findings.append(
            MeshCertificateFinding(
                "source_chart_identity",
                "unresolved",
                "mesh",
                detail=f"Exact source chart coverage is unavailable: {error}",
            )
        )
        return _unresolved_fidelity(
            mesh,
            geometry,
            source,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
            witness=witness,
            coverage=coverage,
            findings=tuple(findings),
        )
    if mesh.topological_dimension != 2 or mesh.ambient_dimension != 3:
        findings.append(
            MeshCertificateFinding(
                "source_chart_dimension",
                "unresolved",
                "mesh",
                detail="Surface chart fidelity requires a two-dimensional mesh in three-space.",
            )
        )
    return (
        domain_source,
        witness,
        prepared,
        coverage,
        cell_ids,
        patch_ids,
        occurrence_paths,
        findings,
    )


def _certify_surface_chart_witness_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceFidelityWitness | None,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    validated: ValidatedSourceFidelityWitness | None,
    preparation: SourcePreparation | None,
) -> SourceFidelityCertificate:
    premise = _prepare_surface_chart_premise(
        mesh,
        geometry,
        source,
        witness,
        tolerance=tolerance,
        maximum_normal_deviation=maximum_normal_deviation,
        validated=validated,
        preparation=preparation,
    )
    if isinstance(premise, SourceFidelityCertificate):
        return premise
    (
        domain_source,
        surface_witness,
        prepared,
        coverage,
        cell_ids,
        patch_ids,
        occurrence_paths,
        findings,
    ) = premise
    if surface_witness.cell_kind == "quadrilateral":
        return _certify_quadrilateral_surface_chart_fidelity(
            mesh,
            geometry,
            source,
            domain_source,
            surface_witness,
            prepared,
            coverage,
            cell_ids,
            patch_ids,
            occurrence_paths,
            findings,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
        )
    selected_cells = set(cell_ids)
    target_corners = _extract_affine_triangle_target_corners(
        mesh, geometry, selected_cells, findings
    )
    cell_count = len(cell_ids)
    row_for_id = {identifier: row for row, identifier in enumerate(cell_ids)}
    deviation_bounds = np.zeros((cell_count, 2), dtype=np.float64)
    deviation_bounds[:, 1] = np.inf
    normal_bounds = (
        None
        if maximum_normal_deviation is None
        else np.full((cell_count,), np.inf, dtype=np.float64)
    )
    normal_lower_max = Fraction(0)
    derivatives = _DerivativeCache(prepared)
    mesh_to_source_upper = Fraction(0)
    source_to_mesh_upper = Fraction(0)
    by_patch = _group_surface_chart_rows_by_patch(
        domain_source,
        surface_witness,
        prepared,
        target_corners,
        selected_cells,
        tolerance,
    )
    for patch, chart_rows in by_patch.items():
        surface = domain_source.domain.patches[patch].surface
        enclosures = _prepare_patch_surface_enclosures(
            domain_source, patch, surface, chart_rows, prepared, derivatives, findings
        )
        if enclosures is None:
            continue
        (
            exact_surface_map,
            exact_points_by_row,
            interpolation,
            source_intervals_by_row,
            sliver_caps,
            lenses,
            lens_caps,
        ) = enclosures
        endpoint_errors = _compute_patch_endpoint_errors(
            patch,
            chart_rows,
            target_corners,
            exact_points_by_row,
            source_intervals_by_row,
            findings,
        )
        resolved = _resolve_patch_interpolation_and_lens_caps(
            domain_source,
            patch,
            surface,
            chart_rows,
            prepared,
            exact_surface_map,
            interpolation,
            endpoint_errors,
            sliver_caps,
            lenses,
            lens_caps,
            tolerance,
            findings,
        )
        if resolved is None:
            continue
        interpolation_bounds, lens_caps = resolved
        patch_m2s, patch_s2m, patch_normal_lower = _accumulate_patch_fidelity_bounds(
            domain_source,
            patch,
            chart_rows,
            target_corners,
            endpoint_errors,
            interpolation_bounds,
            sliver_caps,
            lens_caps,
            row_for_id,
            deviation_bounds,
            normal_bounds,
            derivatives,
            tolerance,
            maximum_normal_deviation,
            findings,
        )
        mesh_to_source_upper = max(mesh_to_source_upper, patch_m2s)
        source_to_mesh_upper = max(source_to_mesh_upper, patch_s2m)
        normal_lower_max = max(normal_lower_max, patch_normal_lower)
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        deviation_bounds,
        0.0,
        fraction_endpoint(mesh_to_source_upper, upper=True, saturate=True),
        0.0,
        fraction_endpoint(source_to_mesh_upper, upper=True, saturate=True),
        normal_bounds,
        None
        if maximum_normal_deviation is None
        else fraction_endpoint(normal_lower_max, upper=False, saturate=True),
        cell_ids,
        patch_ids,
        occurrence_paths,
        surface_witness,
        coverage,
        tuple(findings),
    )


def certify_source_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None = None,
    witness: SourceFidelityWitness | ValidatedSourceFidelityWitness | None = None,
    root_charts: AdaptiveImplicitRootChartMap | None = None,
    _root_chart_handoff: _ImplicitChartHandoff | None = None,
    preparation: SourcePreparation | None = None,
    chart_parent: ImplicitChartPremise | None = None,
    validated_chart_parent: ValidatedImplicitChartParent | None = None,
) -> SourceFidelityCertificate:
    """Certify continuous physical source fidelity from one typed witness.

    ``root_charts`` passes adaptive implicit root charts the caller already
    prepared for exactly this request; other sources and witnesses refuse it.
    ``chart_parent`` offers the adaptive implicit chart route a certified
    parent certificate (identity reuse and the chart-restriction theorem);
    other routes prove from scratch.
    A :class:`ValidatedSourceFidelityWitness` for exactly these operands is not
    validated again. ``preparation`` is the caller's `SourcePreparation` of the
    meshing domain behind a domain boundary source; without one the domain is
    prepared for this certification alone.
    """
    validated, unpacked_witness, tolerance_, normal_limit = _validate_fidelity_request(
        source,
        tolerance,
        maximum_normal_deviation,
        witness,
        root_charts,
    )
    dispatched = _dispatch_non_surface_chart_witness(
        mesh,
        geometry,
        source,
        unpacked_witness,
        tolerance=tolerance_,
        maximum_normal_deviation=normal_limit,
        validated=validated,
        root_charts=root_charts,
        root_chart_handoff=_root_chart_handoff,
        preparation=preparation,
        chart_parent=chart_parent,
        validated_chart_parent=validated_chart_parent,
    )
    if dispatched is not None:
        return dispatched
    return _certify_surface_chart_witness_fidelity(
        mesh,
        geometry,
        source,
        unpacked_witness,
        tolerance=tolerance_,
        maximum_normal_deviation=normal_limit,
        validated=validated,
        preparation=preparation,
    )
