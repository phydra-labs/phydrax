#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Deviation, normal-angle, lens-cap, and distance-witness bounds for fidelity proofs."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from itertools import product
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from ..._live_proofs import live_content_fingerprint, LiveProofLedger
from ...discretization._cell_geometry import CellGeometrySpec
from ...discretization._cell_geometry_validity import cell_geometry_id
from ...discretization._cell_mesh import CellMesh
from ...discretization._coordinate_enclosure import (
    compose_expression,
    derivative,
    evaluate_expression,
    ExactScalar,
    Polynomial,
    polynomial_bounds,
    PreparedSimplexPolynomial,
    RationalPolynomial,
    restricted_polynomial_batch_bounds,
    restricted_polynomial_bounds,
)
from ...discretization._exact_algebraic_geometry import coefficient_endpoint
from ...linalg._hermitian_spectral import fraction_sqrt_interval
from .._domain_boundary import (
    CurvedTrimLens,
)
from .._interval_enclosure import (
    Interval,
    interval_acos,
    interval_asin,
    interval_cos,
    interval_sin,
    IntervalExtensionError,
    PreparedIntervalFunction,
)
from .._meshing_domain import MeshingDomain, SourcePreparation
from .._planar_primitives import (
    box_overlap_pairs,
    polygon_boxes,
)
from .._rational import (
    fraction_down,
    fraction_endpoint,
    fraction_up,
    rational_vector,
)
from .._source_boundary_records import (
    SourceBoundaryDistanceWitness,
    SourceBoundaryQuery,
)
from ..brep._patches import (
    AbstractSurfacePatch,
    CircleCurve,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
)


if TYPE_CHECKING:
    from ..._interpolation._bspline_extraction import (
        PreparedSourceSpans,
        RationalBSplineSurfaceHessianEnclosure,
        RationalBSplineSurfaceSpan,
    )
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource
    from ..implicit._analytic_profile import ZeroSetReverseProof


from ._chart_extraction import (
    _affine_triangle_arguments,
    _exterior_target_triangles,
    _integer_vector,
    _outward_boundary_surface,
    _target_boundary_triangles,
    _triangle_centroid_balls,
    Point2,
    Triangle2,
)


def _box_gap_lower(
    source_lower: float,
    source_upper: float,
    target: ExactScalar,
    /,
) -> Fraction:
    target_lower = Fraction(coefficient_endpoint(target, upper=False))
    target_upper = Fraction(coefficient_endpoint(target, upper=True))
    source_low = Fraction(float(source_lower))
    source_high = Fraction(float(source_upper))
    return max(Fraction(0), source_low - target_upper, target_lower - source_high)


def _box_gap_upper(
    source_lower: float,
    source_upper: float,
    target: ExactScalar,
    /,
) -> Fraction:
    target_lower = Fraction(coefficient_endpoint(target, upper=False))
    target_upper = Fraction(coefficient_endpoint(target, upper=True))
    source_low = Fraction(float(source_lower))
    source_high = Fraction(float(source_upper))
    return max(abs(target_lower - source_high), abs(target_upper - source_low))


def _distance_lower(components: tuple[Fraction, ...], /) -> Fraction:
    return fraction_sqrt_interval(
        sum((value * value for value in components), Fraction(0))
    )[0]


def _distance_upper(components: tuple[Fraction, ...], /) -> Fraction:
    return fraction_sqrt_interval(
        sum((value * value for value in components), Fraction(0))
    )[1]


def _interval_product(
    first: tuple[Fraction, Fraction], second: tuple[Fraction, Fraction], /
) -> tuple[Fraction, Fraction]:
    products = tuple(a * b for a in first for b in second)
    return min(products), max(products)


def _interval_difference(
    first: tuple[Fraction, Fraction], second: tuple[Fraction, Fraction], /
) -> tuple[Fraction, Fraction]:
    return first[0] - second[1], first[1] - second[0]


def _normal_cross_interval(
    jacobian_lower: np.ndarray,
    jacobian_upper: np.ndarray,
    orientation: int,
    /,
) -> tuple[tuple[Fraction, Fraction], ...]:
    columns = tuple(
        tuple(
            (
                Fraction(float(jacobian_lower[row, column])),
                Fraction(float(jacobian_upper[row, column])),
            )
            for row in range(3)
        )
        for column in range(2)
    )
    first, second = columns
    components = (
        _interval_difference(
            _interval_product(first[1], second[2]), _interval_product(first[2], second[1])
        ),
        _interval_difference(
            _interval_product(first[2], second[0]), _interval_product(first[0], second[2])
        ),
        _interval_difference(
            _interval_product(first[0], second[1]), _interval_product(first[1], second[0])
        ),
    )
    if orientation < 0:
        return tuple((-upper, -lower) for lower, upper in components)
    return components


def _normal_cosine_interval_bounds(
    first_cross: tuple[tuple[Fraction, Fraction], ...],
    second_cross: tuple[tuple[Fraction, Fraction], ...],
    /,
) -> tuple[Fraction, Fraction] | None:
    dot_lower = Fraction(0)
    dot_upper = Fraction(0)
    first_minimum = []
    first_maximum = []
    second_minimum = []
    second_maximum = []
    for (first_low, first_high), (second_low, second_high) in zip(
        first_cross, second_cross, strict=True
    ):
        product = _interval_product((first_low, first_high), (second_low, second_high))
        dot_lower += product[0]
        dot_upper += product[1]
        first_minimum.append(
            Fraction(0)
            if first_low <= 0 <= first_high
            else min(abs(first_low), abs(first_high))
        )
        first_maximum.append(max(abs(first_low), abs(first_high)))
        second_minimum.append(
            Fraction(0)
            if second_low <= 0 <= second_high
            else min(abs(second_low), abs(second_high))
        )
        second_maximum.append(max(abs(second_low), abs(second_high)))
    first_norm_lower = _distance_lower(tuple(first_minimum))
    first_norm_upper = _distance_upper(tuple(first_maximum))
    second_norm_lower = _distance_lower(tuple(second_minimum))
    second_norm_upper = _distance_upper(tuple(second_maximum))
    if min(first_norm_lower, second_norm_lower) <= 0:
        return None
    cosine_lower = (
        dot_lower / (first_norm_upper * second_norm_upper)
        if dot_lower >= 0
        else dot_lower / (first_norm_lower * second_norm_lower)
    )
    cosine_upper = (
        dot_upper / (first_norm_lower * second_norm_lower)
        if dot_upper >= 0
        else dot_upper / (first_norm_upper * second_norm_upper)
    )
    return max(Fraction(-1), cosine_lower), min(Fraction(1), cosine_upper)


def _normal_cosine_bounds(
    source_cross: tuple[tuple[Fraction, Fraction], ...],
    target_cross: tuple[ExactScalar, ExactScalar, ExactScalar],
    /,
) -> tuple[Fraction, Fraction] | None:
    target_intervals = tuple(
        (
            Fraction(coefficient_endpoint(value, upper=False)),
            Fraction(coefficient_endpoint(value, upper=True)),
        )
        for value in target_cross
    )
    return _normal_cosine_interval_bounds(source_cross, target_intervals)


def _acos_lower(cosine_upper: Fraction, /) -> Fraction:
    """Outward lower bound of ``acos`` at a cosine upper bound (acos decreases)."""
    if cosine_upper >= 1:
        return Fraction(0)
    point = np.float64(max(fraction_up(cosine_upper), -1.0))
    return Fraction(float(interval_acos((point, point))[0]))


def _acos_upper(cosine_lower: Fraction, /) -> Fraction:
    """Outward upper bound of ``acos`` at a cosine lower bound (acos decreases)."""
    if cosine_lower >= 1:
        return Fraction(0)
    point = np.float64(max(fraction_down(cosine_lower), -1.0))
    return Fraction(float(interval_acos((point, point))[1]))


def _asin_upper(sine_upper: Fraction, /) -> Fraction:
    """Outward upper bound of ``asin`` at a sine upper bound in ``[0, 1]``."""
    if sine_upper <= 0:
        return Fraction(0)
    point = np.float64(min(fraction_up(sine_upper), 1.0))
    return Fraction(float(interval_asin((point, point))[1]))


def _normal_angle_upper(
    source_cross: tuple[tuple[Fraction, Fraction], ...],
    target_cross: tuple[ExactScalar, ExactScalar, ExactScalar],
    cosine_lower: Fraction,
    /,
) -> Fraction:
    """Upper normal angle from the cosine and, when acute, the sine bound.

    The cosine of interval normals loses ``O(h)`` to independently maximized
    norms, so ``acos`` alone is ``O(sqrt(h))`` on a curved cell. With a positive
    dot product the angle is acute and ``sin θ <= |S x t| / (|S| |t|)`` from the
    interval cross product is first order in the cell's tangent range.
    """
    upper = _acos_upper(cosine_lower)
    if cosine_lower <= 0:
        return upper
    target = tuple(
        (
            Fraction(coefficient_endpoint(value, upper=False)),
            Fraction(coefficient_endpoint(value, upper=True)),
        )
        for value in target_cross
    )
    cross = (
        _interval_difference(
            _interval_product(source_cross[1], target[2]),
            _interval_product(source_cross[2], target[1]),
        ),
        _interval_difference(
            _interval_product(source_cross[2], target[0]),
            _interval_product(source_cross[0], target[2]),
        ),
        _interval_difference(
            _interval_product(source_cross[0], target[1]),
            _interval_product(source_cross[1], target[0]),
        ),
    )

    def norm_lower(intervals: tuple[tuple[Fraction, Fraction], ...], /) -> Fraction:
        return _distance_lower(
            tuple(
                Fraction(0) if low <= 0 <= high else min(abs(low), abs(high))
                for low, high in intervals
            )
        )

    source_norm = norm_lower(source_cross)
    target_norm = norm_lower(target)
    if source_norm <= 0 or target_norm <= 0:
        return upper
    cross_norm = _distance_upper(tuple(max(abs(low), abs(high)) for low, high in cross))
    sine_upper = min(Fraction(1), cross_norm / (source_norm * target_norm))
    return min(upper, _asin_upper(sine_upper))


# Outcomes hold only the three exact distance bounds and the proof of the
# profile-to-mesh bound, never operands.
type _AnalyticDistanceEvidence = tuple[
    Fraction, Fraction, Fraction, "ZeroSetReverseProof"
]

_ANALYTIC_DISTANCE_EVIDENCE: LiveProofLedger[_AnalyticDistanceEvidence] = (
    LiveProofLedger()
)


def _analytic_profile_distance_evidence(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryDistanceWitness,
    /,
) -> _AnalyticDistanceEvidence:
    """Mesh-to-profile lower/upper and profile-to-mesh upper distance bounds.

    The mesh-to-profile bounds come from the profile's certified distance
    enclosures; the profile-to-mesh bound, with the proof that holds it, from
    the native zero-set certificate of the exterior surface at the witness's
    reverse tolerance. The bounds are always replayed on the canonical
    reconstruction of the profile, whose identities must equal the given
    profile's. Witness validation, the fidelity certificate and the
    tubular-projection coverage premise all need them for the same mesh, map
    and witness; evidence this process completed for those live, unchanged
    operands and that profile identity is not recomputed.
    """
    from ..implicit._analytic_profile import AnalyticImplicitProfile
    from ..implicit._tubular_projection_coverage import _canonical_analytic_profile

    if not isinstance(source, AnalyticImplicitProfile):
        raise TypeError(
            "A distance-only analytic witness requires AnalyticImplicitProfile authority."
        )
    operands = (mesh, geometry, witness)
    parameters = (
        source.source_id,
        source.source_revision,
        source.profile_id,
        source.domain_id,
    )
    evidence = _ANALYTIC_DISTANCE_EVIDENCE.find(operands, parameters=parameters)
    if evidence is None:
        from .. import _source_fidelity as _fidelity_facade

        fingerprint = live_content_fingerprint(operands)
        evidence = _fidelity_facade._replayed_analytic_profile_distance_evidence(
            mesh, geometry, _canonical_analytic_profile(source), witness
        )
        _ANALYTIC_DISTANCE_EVIDENCE.record(
            operands, fingerprint, evidence, parameters=parameters
        )
    return evidence


def _replayed_analytic_profile_distance_evidence(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryDistanceWitness,
    /,
) -> _AnalyticDistanceEvidence:
    from ..implicit._analytic_profile import AnalyticImplicitProfile

    if not isinstance(source, AnalyticImplicitProfile):
        raise TypeError(
            "A distance-only analytic witness requires AnalyticImplicitProfile authority."
        )
    source.validate_source_integrity()
    if (
        witness.mesh_id != mesh.mesh_id
        or witness.geometry_id != cell_geometry_id(geometry)
        or witness.topology_id != mesh.topology_id
        or witness.source_id != source.source_id
        or witness.source_revision != source.source_revision
        or witness.source_query_id != source.profile_id
    ):
        raise ValueError(
            "Analytic source distance witness is bound to different profile, mesh, or geometry inputs."
        )
    renewed = SourceBoundaryDistanceWitness(
        mesh_id=witness.mesh_id,
        geometry_id=witness.geometry_id,
        topology_id=witness.topology_id,
        source_id=witness.source_id,
        source_revision=witness.source_revision,
        source_query_id=witness.source_query_id,
        reverse_tolerance=witness.reverse_tolerance,
        target_facet_global_ids=np.asarray(witness.target_facet_global_ids),
    )
    if renewed.witness_id != witness.witness_id:
        raise ValueError(
            "Analytic source distance witness identity does not reproduce its target extent."
        )
    target_facet_ids, target_triangles = _target_boundary_triangles(mesh, geometry)
    if set(target_facet_ids) != set(_integer_vector(witness.target_facet_global_ids)):
        raise ValueError(
            "Analytic distance witness must bind every target exterior facet exactly once."
        )

    centers, radii = _triangle_centroid_balls(target_triangles)
    center_values = np.asarray(
        [[float(value) for value in center] for center in centers], dtype=np.float64
    )
    if np.any(~np.isfinite(center_values)):
        raise ValueError("Target facet center is outside finite source-query resolution.")
    distances = source.boundary_distance(center_values)
    if (
        distances.semantics != "certified"
        or distances.lower.shape != (len(centers),)
        or distances.upper.shape != distances.lower.shape
        or np.any(~np.isfinite(distances.lower))
        or np.any(~np.isfinite(distances.upper))
        or np.any(distances.lower < 0.0)
        or np.any(distances.upper < distances.lower)
    ):
        raise ValueError(
            "Analytic profile does not provide certified physical distance enclosures."
        )
    # The profile's second-order triangle bound applies to triangles whose
    # rational vertices are exactly binary64; the centroid ball bounds the rest.
    triangle_values = np.asarray(
        [
            [[float(value) for value in vertex] for vertex in triangle]
            for triangle in target_triangles
        ],
        dtype=np.float64,
    ).reshape((-1, 3, 3))
    exact_rows = [
        all(
            Fraction.from_float(float(triangle_values[row, corner, axis])) == value
            for corner, vertex in enumerate(triangle)
            for axis, value in enumerate(vertex)
        )
        for row, triangle in enumerate(target_triangles)
    ]
    second_order = source.triangle_distance_upper(
        np.where(np.asarray(exact_rows)[:, None, None], triangle_values, 0.0)
    )
    mesh_lower = Fraction(0)
    mesh_upper = Fraction(0)
    for row, center in enumerate(centers):
        rounding = fraction_sqrt_interval(
            sum(
                (
                    (Fraction.from_float(float(center_values[row, axis])) - center[axis])
                    ** 2
                    for axis in range(3)
                ),
                Fraction(0),
            )
        )[1]
        distance_lower = Fraction.from_float(float(distances.lower[row]))
        distance_upper = Fraction.from_float(float(distances.upper[row]))
        mesh_lower = max(
            mesh_lower, max(Fraction(0), distance_lower - rounding - radii[row])
        )
        facet_upper = distance_upper + rounding + radii[row]
        if exact_rows[row]:
            facet_upper = min(facet_upper, Fraction.from_float(float(second_order[row])))
        mesh_upper = max(mesh_upper, facet_upper)

    if not all(exact_rows):
        raise ValueError(
            "Analytic distance evidence requires target facets with exactly binary64 vertices."
        )
    vertices, faces = _outward_boundary_surface(mesh, triangle_values)
    reverse, proof = source.certify_zero_set_cover(
        vertices, faces, witness.reverse_tolerance
    )
    return mesh_lower, mesh_upper, Fraction.from_float(reverse), proof


# Outcomes hold only the three exact distance bounds, never operands.
type _PiecewiseLinearDistanceEvidence = tuple[Fraction, Fraction, Fraction]

_PIECEWISE_LINEAR_DISTANCE_EVIDENCE: LiveProofLedger[_PiecewiseLinearDistanceEvidence] = (
    LiveProofLedger()
)

# Allowance of the binary64 distance evaluations, relative to the coordinate
# scale: far above their few-ulp error.
_DISTANCE_ROUNDING = 2.0**-40


def _piecewise_linear_distance_evidence(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryDistanceWitness,
    /,
) -> _PiecewiseLinearDistanceEvidence:
    """Target-to-PLC lower/upper and PLC-to-target upper distance bounds.

    The target is the mesh's exterior surface (its exact facets), the source
    the exterior facets of a declared binary64 PWL domain. Evidence this
    process completed for the same live, unchanged operands and source
    identity is not recomputed.
    """
    from .._domain_coverage import PiecewiseLinearDomain
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource

    if not isinstance(source, PiecewiseLinearBoundarySource) or not isinstance(
        source.domain, PiecewiseLinearDomain
    ):
        raise TypeError(
            "A distance-only PWL witness requires a declared PiecewiseLinearDomain source."
        )
    if source.entity_dimension != 2 or not source.is_full_scope:
        raise ValueError("A distance-only PWL witness binds the complete facet stratum.")
    operands = (mesh, geometry, witness)
    parameters = (source.source_id, source.source_revision, source.source_query_id)
    evidence = _PIECEWISE_LINEAR_DISTANCE_EVIDENCE.find(operands, parameters=parameters)
    if evidence is None:
        fingerprint = live_content_fingerprint(operands)
        evidence = _computed_piecewise_linear_distance_evidence(
            mesh, geometry, source, witness
        )
        _PIECEWISE_LINEAR_DISTANCE_EVIDENCE.record(
            operands, fingerprint, evidence, parameters=parameters
        )
    return evidence


def _computed_piecewise_linear_distance_evidence(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: PiecewiseLinearBoundarySource,
    witness: SourceBoundaryDistanceWitness,
    /,
) -> _PiecewiseLinearDistanceEvidence:
    from .._triangle_surface_distance import directed_distance_bounds

    source.require_current()
    if (
        witness.mesh_id != mesh.mesh_id
        or witness.geometry_id != cell_geometry_id(geometry)
        or witness.topology_id != mesh.topology_id
        or witness.source_id != source.source_id
        or witness.source_revision != source.source_revision
        or witness.source_query_id != source.source_query_id
    ):
        raise ValueError(
            "PWL source distance witness is bound to different source, mesh, or geometry inputs."
        )
    renewed = SourceBoundaryDistanceWitness(
        mesh_id=witness.mesh_id,
        geometry_id=witness.geometry_id,
        topology_id=witness.topology_id,
        source_id=witness.source_id,
        source_revision=witness.source_revision,
        source_query_id=witness.source_query_id,
        reverse_tolerance=witness.reverse_tolerance,
        target_facet_global_ids=np.asarray(witness.target_facet_global_ids),
    )
    if renewed.witness_id != witness.witness_id:
        raise ValueError(
            "PWL source distance witness identity does not reproduce its target extent."
        )
    facet_ids, targets, gap = _exterior_target_triangles(mesh, geometry)
    if set(facet_ids) != set(_integer_vector(witness.target_facet_global_ids)):
        raise ValueError(
            "PWL distance witness must bind every target exterior facet exactly once."
        )
    domain = source.domain
    rows = np.asarray(source.source_rows, dtype=np.int64)
    facets = np.asarray(domain.facets, dtype=np.int64)[rows]
    exterior = np.any(np.asarray(domain.facet_regions, dtype=np.int64)[rows] < 0, axis=1)
    if not np.any(exterior):
        raise ValueError("The PWL source has no exterior facet.")
    vertices = np.asarray(domain.vertices, dtype=np.float64)
    surface = facets[exterior]
    mesh_lower, mesh_upper = directed_distance_bounds(targets, vertices, surface)
    _, source_upper = directed_distance_bounds(
        vertices[surface],
        targets.reshape((-1, 3)),
        np.arange(3 * targets.shape[0], dtype=np.int64).reshape((-1, 3)),
    )
    points = np.concatenate(
        (vertices[surface].reshape((-1, 3)), targets.reshape((-1, 3)))
    )
    scale = float(np.max(np.abs(points)) + np.max(np.ptp(points, axis=0)))
    allowance = Fraction.from_float(_DISTANCE_ROUNDING * scale) + Fraction.from_float(gap)
    return (
        max(Fraction(0), Fraction.from_float(mesh_lower) - allowance),
        Fraction.from_float(mesh_upper) + allowance,
        Fraction.from_float(source_upper) + allowance,
    )


def _distance_witness_evidence(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryDistanceWitness,
    /,
) -> _PiecewiseLinearDistanceEvidence:
    """Distance bounds of a distance-only witness: target-to-source lower and
    upper, source-to-target upper; PWL sources bound both directions directly,
    analytic profiles through their zero-set certificate."""
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource

    if isinstance(source, PiecewiseLinearBoundarySource):
        return _piecewise_linear_distance_evidence(mesh, geometry, source, witness)
    mesh_lower, mesh_upper, source_upper, _ = _analytic_profile_distance_evidence(
        mesh, geometry, source, witness
    )
    return mesh_lower, mesh_upper, source_upper


def _exact_surface_point_from_expressions(
    expressions: tuple[Polynomial, ...], uv: Point2, /
) -> tuple[ExactScalar, ExactScalar, ExactScalar] | None:
    try:
        point = tuple(evaluate_expression(expression, uv) for expression in expressions)
    except (ArithmeticError, FloatingPointError, TypeError, ValueError):
        return None
    if len(point) != 3:
        return None
    return point[0], point[1], point[2]


def _exact_surface_point(
    surface: AbstractSurfacePatch, uv: Point2, /
) -> tuple[ExactScalar, ExactScalar, ExactScalar] | None:
    if isinstance(surface, PlanePatch):
        origin = rational_vector(np.asarray(surface.origin))
        first = rational_vector(np.asarray(surface.first_axis))
        second = rational_vector(np.asarray(surface.second_axis))
        return (
            origin[0] + uv[0] * first[0] + uv[1] * second[0],
            origin[1] + uv[0] * first[1] + uv[1] * second[1],
            origin[2] + uv[0] * first[2] + uv[1] * second[2],
        )
    from .._source_interpolation import exact_surface_coordinate_expressions

    try:
        expressions = exact_surface_coordinate_expressions(surface)
    except (ArithmeticError, FloatingPointError, TypeError, ValueError):
        return None
    if expressions is None:
        return None
    return _exact_surface_point_from_expressions(expressions, uv)


def _triangle_physical_normal(
    corners: tuple[tuple[ExactScalar, ...], ...], /
) -> tuple[ExactScalar, ExactScalar, ExactScalar]:
    first = tuple(corners[1][axis] - corners[0][axis] for axis in range(3))
    second = tuple(corners[2][axis] - corners[0][axis] for axis in range(3))
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _plane_normal_deviation(
    surface: AbstractSurfacePatch,
    orientation: int,
    uv_triangle: Triangle2,
    target_cross: tuple[ExactScalar, ExactScalar, ExactScalar],
    /,
) -> tuple[Fraction, Fraction] | None:
    if not isinstance(surface, PlanePatch):
        return None
    exact_points = tuple(_exact_surface_point(surface, point) for point in uv_triangle)
    if any(point is None for point in exact_points):
        return None
    return _plane_axes_normal_deviation(
        rational_vector(np.asarray(surface.first_axis)),
        rational_vector(np.asarray(surface.second_axis)),
        orientation,
        target_cross,
    )


def _plane_axes_normal_deviation(
    first: tuple[Fraction, ...],
    second: tuple[Fraction, ...],
    orientation: int,
    target_cross: tuple[ExactScalar, ExactScalar, ExactScalar],
    /,
) -> tuple[Fraction, Fraction] | None:
    """Normal deviation from the oriented normal of exact plane chart axes."""
    source_cross = (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )
    if orientation < 0:
        source_cross = tuple(-value for value in source_cross)
    parallel = (
        source_cross[1] * target_cross[2] - source_cross[2] * target_cross[1],
        source_cross[2] * target_cross[0] - source_cross[0] * target_cross[2],
        source_cross[0] * target_cross[1] - source_cross[1] * target_cross[0],
    )
    dot = sum(
        (source_cross[axis] * target_cross[axis] for axis in range(3)),
        Fraction(0),
    )
    if all(value == 0 for value in parallel):
        if dot > 0:
            return Fraction(0), Fraction(0)
        if dot < 0:
            return Fraction(math.pi), Fraction(float(np.nextafter(math.pi, math.inf)))
    cosine = _normal_cosine_bounds(
        tuple(
            (
                Fraction(coefficient_endpoint(value, upper=False)),
                Fraction(coefficient_endpoint(value, upper=True)),
            )
            for value in source_cross
        ),
        target_cross,
    )
    if cosine is None:
        return None
    if cosine[0] == cosine[1] == 1:
        return Fraction(0), Fraction(0)
    return _acos_lower(cosine[1]), _acos_upper(cosine[0])


def _exact_surface_jacobian_bounds(
    expressions: tuple[Polynomial | RationalPolynomial, ...],
    uv_triangle: Triangle2,
    *,
    composed: bool = False,
    prepared: tuple[tuple[PreparedSimplexPolynomial, ...], ...] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Bound exact surface derivatives, optionally using exact composition."""
    arguments = _affine_triangle_arguments(uv_triangle) if composed else None
    lower = np.empty((3, 2), dtype=np.float64)
    upper = np.empty_like(lower)
    for physical_axis, expression in enumerate(expressions):
        for parameter in range(2):
            if arguments is None:
                tangent = (
                    prepared[physical_axis][parameter]
                    if prepared is not None
                    else derivative(expression, parameter)
                )
                low, high = restricted_polynomial_bounds(tangent, uv_triangle)
            else:
                low, high = polynomial_bounds(
                    compose_expression(derivative(expression, parameter), arguments),
                    "simplex",
                    2,
                )
            if not math.isfinite(low) or not math.isfinite(high) or low > high:
                return None
            lower[physical_axis, parameter] = low
            upper[physical_axis, parameter] = high
    return lower, upper


def _surface_jacobian_bounds(
    surface: AbstractSurfacePatch,
    uv_triangle: Triangle2,
    preparation: SourcePreparation,
    /,
    *,
    composed: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Enclose the physical Jacobian columns of a source surface on a chart triangle."""
    from .._source_interpolation import (
        _has_analytic_source_program,
        _has_unexpanded_exact_surface_carrier,
        exact_surface_coordinate_expressions,
    )

    exact_surface = exact_surface_coordinate_expressions(surface)
    if exact_surface is not None:
        bounds = _exact_surface_jacobian_bounds(
            exact_surface, uv_triangle, composed=composed
        )
        if bounds is None and not composed:
            bounds = _exact_surface_jacobian_bounds(
                exact_surface, uv_triangle, composed=True
            )
        return bounds
    spans = preparation.surface_spans(surface)
    if spans is not None:
        from .._meshing_domain import _span_enclosures_for_chart

        enclosures = _span_enclosures_for_chart(spans, uv_triangle)
        if not enclosures or any(not value.positive_denominator for value in enclosures):
            return None
        bounds = (
            tuple(value.du_bounds for value in enclosures),
            tuple(value.dv_bounds for value in enclosures),
        )
        lower = np.empty((3, 2), dtype=np.float64)
        upper = np.empty_like(lower)
        for parameter, columns in enumerate(bounds):
            for physical_axis in range(3):
                lower[physical_axis, parameter] = fraction_endpoint(
                    min(column[physical_axis][0] for column in columns), upper=False
                )
                upper[physical_axis, parameter] = fraction_endpoint(
                    max(column[physical_axis][1] for column in columns), upper=True
                )
        return lower, upper
    if _has_unexpanded_exact_surface_carrier(
        surface
    ) and not _has_analytic_source_program(surface):
        return None
    box_lower, box_upper = _surface_jacobian_box(uv_triangle)
    if np.any(~np.isfinite(box_lower)) or np.any(~np.isfinite(box_upper)):
        return None
    jacobian = preparation.derivative_program(surface, 1)
    low, high = jacobian.evaluate(box_lower.reshape((1, 2)), box_upper.reshape((1, 2)))
    if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
        return None
    return np.asarray(low[0], dtype=np.float64), np.asarray(high[0], dtype=np.float64)


def _surface_jacobian_box(uv_triangle: Triangle2, /) -> tuple[np.ndarray, np.ndarray]:
    chart_lower = tuple(min(point[axis] for point in uv_triangle) for axis in range(2))
    chart_upper = tuple(max(point[axis] for point in uv_triangle) for axis in range(2))
    return (
        np.asarray(
            tuple(fraction_endpoint(value, upper=False) for value in chart_lower),
            dtype=np.float64,
        ),
        np.asarray(
            tuple(fraction_endpoint(value, upper=True) for value in chart_upper),
            dtype=np.float64,
        ),
    )


type _PatchDerivativeSource = (
    PreparedSourceSpans[RationalBSplineSurfaceSpan] | PreparedIntervalFunction
)

type _TensorNet = tuple[tuple[ExactScalar, ...], ...]

type _IntervalNet = tuple[np.ndarray, np.ndarray]


class _DerivativeCache:
    """Per-certification exact span enclosures over the caller's source preparation.

    A spline cell's Bernstein restriction is the dominant exact cost; its
    enclosures serve both the interpolation and the normal bound of the cell.
    """

    __slots__ = ("enclosures", "normal_nets", "preparation", "surface_tangents")

    def __init__(self, preparation: SourcePreparation, /) -> None:
        self.preparation = preparation
        self.enclosures: dict[
            tuple[int, Triangle2], tuple[RationalBSplineSurfaceHessianEnclosure, ...]
        ] = {}
        self.normal_nets: dict[tuple[int, tuple[int, int]], _IntervalNet] = {}
        self.surface_tangents: dict[
            int, tuple[tuple[PreparedSimplexPolynomial, ...], ...]
        ] = {}

    def prepared_surface_tangents(
        self, patch: int, expressions: tuple[Polynomial | RationalPolynomial, ...], /
    ) -> tuple[tuple[PreparedSimplexPolynomial, ...], ...]:
        tangents = self.surface_tangents.get(patch)
        if tangents is None:
            tangents = tuple(
                tuple(
                    PreparedSimplexPolynomial(derivative(expression, parameter), 2)
                    for parameter in range(2)
                )
                for expression in expressions
            )
            self.surface_tangents[patch] = tangents
        return tangents

    def patch_spans(
        self, surface: AbstractSurfacePatch, /
    ) -> PreparedSourceSpans[RationalBSplineSurfaceSpan] | None:
        return self.preparation.surface_spans(surface)

    def source(self, surface: AbstractSurfacePatch, /) -> _PatchDerivativeSource:
        spans = self.preparation.surface_spans(surface)
        if spans is not None:
            return spans
        return self.preparation.derivative_program(surface, 1)

    def span_enclosures(
        self,
        patch: int,
        spans: PreparedSourceSpans[RationalBSplineSurfaceSpan],
        uv_triangle: Triangle2,
        /,
    ) -> tuple[RationalBSplineSurfaceHessianEnclosure, ...]:
        key = (patch, uv_triangle)
        enclosures = self.enclosures.get(key)
        if enclosures is None:
            from .._meshing_domain import _span_enclosures_for_chart

            enclosures = _span_enclosures_for_chart(spans, uv_triangle)
            self.enclosures[key] = enclosures
        return enclosures

    def span_normal_nets(
        self,
        patch: int,
        spans: PreparedSourceSpans[RationalBSplineSurfaceSpan],
        span_indices: tuple[int, int],
        /,
    ) -> _IntervalNet:
        """Stacked interval Bernstein net of ``N_u x N_v``, parallel to ``S_u x S_v``.

        A rational span's first derivatives are ``N_u / W**2`` and ``N_v / W**2``
        with ``W > 0``, so the polynomial cross product of the derivative
        numerators has the oriented normal direction everywhere on the span.
        """
        key = (patch, span_indices)
        nets = self.normal_nets.get(key)
        if nets is None:
            from ..._interpolation._bspline_extraction import (
                _interval_tensor_stack,
                _tensor_bernstein_linear_combination,
                _tensor_bernstein_product,
            )

            span = next(span for span in spans.spans if span.span_indices == span_indices)
            first, second = span._du_numerators, span._dv_numerators
            if len(first) != 3 or len(second) != 3:
                raise ValueError("Surface spline spans must map into three-space.")

            def component(left: int, right: int) -> _TensorNet:
                return _tensor_bernstein_linear_combination(
                    (
                        (
                            Fraction(1),
                            _tensor_bernstein_product(first[left], second[right]),
                        ),
                        (
                            Fraction(-1),
                            _tensor_bernstein_product(first[right], second[left]),
                        ),
                    )
                )

            nets = _interval_tensor_stack(
                (component(1, 2), component(2, 0), component(0, 1))
            )
            self.normal_nets[key] = nets
        return nets

    def span_normal_cone_cosine(
        self,
        patch: int,
        spans: PreparedSourceSpans[RationalBSplineSurfaceSpan],
        enclosures: tuple[RationalBSplineSurfaceHessianEnclosure, ...],
        orientation: int,
        target: tuple[tuple[Fraction, Fraction], ...],
        /,
    ) -> Fraction | None:
        """Lower cosine bound between the target normal and every source normal.

        On each span sub-box the normal direction is a convex combination of the
        restricted Bernstein control vectors. When every control vector makes
        an acute angle at most ``theta`` with the target, so does each convex
        combination: the set of such vectors is a convex cone.
        """
        from ..._interpolation._bspline_extraction import _interval_tensor_restrict

        cosine_lower: Fraction | None = None
        for enclosure in enclosures:
            nets = self.span_normal_nets(patch, spans, enclosure.span_indices)
            (span_lower_u, span_upper_u), (span_lower_v, span_upper_v) = (
                enclosure.span_parameter_bounds
            )
            (lower_u, upper_u), (lower_v, upper_v) = enclosure.parameter_bounds
            width_u = span_upper_u - span_lower_u
            width_v = span_upper_v - span_lower_v
            # Each restricted control vector lies in its outward interval box.
            lowers, uppers = _interval_tensor_restrict(
                nets,
                (lower_u - span_lower_u) / width_u,
                (upper_u - span_lower_u) / width_u,
                (lower_v - span_lower_v) / width_v,
                (upper_v - span_lower_v) / width_v,
            )
            if orientation < 0:
                lowers, uppers = -uppers, -lowers
            if not (np.all(np.isfinite(lowers)) and np.all(np.isfinite(uppers))):
                return None
            lowers, uppers = lowers.reshape((-1, 3)), uppers.reshape((-1, 3))
            for row in _cone_cosine_candidates(lowers, uppers, target):
                intervals = tuple(
                    (Fraction(float(low)), Fraction(float(high)))
                    for low, high in zip(lowers[row], uppers[row], strict=True)
                )
                cosine = _normal_cosine_interval_bounds(intervals, target)
                if cosine is None or cosine[0] <= 0:
                    return None
                if cosine_lower is None or cosine[0] < cosine_lower:
                    cosine_lower = cosine[0]
        return cosine_lower


# Binary64 evaluation of the cone cosine formula differs from its rational
# value by a few units of roundoff relative to the Cauchy-Schwarz scale one;
# this margin exceeds that error by many orders of magnitude.
_CONE_SCREEN_MARGIN = 1.0e-9

_CONE_SCREEN_NORM_FLOOR = 1.0e-150


def _cone_cosine_candidates(
    lowers: np.ndarray,
    uppers: np.ndarray,
    target: tuple[tuple[Fraction, Fraction], ...],
    /,
) -> np.ndarray:
    """Rows whose exact cone cosine can attain the minimum or refuse the cone.

    ``_normal_cosine_interval_bounds`` is evaluated for every control vector in
    binary64. Only rows within the screening margin of the smallest value, or
    whose norm or cosine is near zero, can decide the exact minimum or a
    refusal; those rows are re-evaluated exactly.
    """
    target_lower = np.asarray([float(low) for low, _ in target], dtype=np.float64)
    target_upper = np.asarray([float(high) for _, high in target], dtype=np.float64)
    products = np.stack(
        (
            lowers * target_lower,
            lowers * target_upper,
            uppers * target_lower,
            uppers * target_upper,
        )
    )
    dot_lower = np.sum(np.min(products, axis=0), axis=-1)

    def norms(low: np.ndarray, high: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
        magnitude_low = np.where(
            (low <= 0.0) & (high >= 0.0), 0.0, np.minimum(np.abs(low), np.abs(high))
        )
        magnitude_high = np.maximum(np.abs(low), np.abs(high))
        return (
            np.sqrt(np.sum(magnitude_low**2, axis=-1)),
            np.sqrt(np.sum(magnitude_high**2, axis=-1)),
        )

    source_low, source_high = norms(lowers, uppers)
    target_low, target_high = norms(target_lower, target_upper)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.where(
            dot_lower >= 0.0,
            dot_lower / (source_high * target_high),
            dot_lower / (source_low * target_low),
        )
    uncertain = (
        ~np.isfinite(cosine)
        | (source_low <= _CONE_SCREEN_NORM_FLOOR)
        | (cosine <= _CONE_SCREEN_MARGIN)
    )
    if np.all(uncertain):
        return np.arange(cosine.size)
    certain_minimum = np.min(cosine[~uncertain])
    return np.flatnonzero(uncertain | (cosine <= certain_minimum + _CONE_SCREEN_MARGIN))


def _span_jacobian_bounds(
    enclosures: tuple[RationalBSplineSurfaceHessianEnclosure, ...], /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Hull of exact span Jacobian bounds over every span the cell meets."""
    if not enclosures:
        return None
    lower = np.empty((len(enclosures[0].du_bounds), 2), dtype=np.float64)
    upper = np.empty_like(lower)
    for component in range(lower.shape[0]):
        for parameter in range(2):
            bounds = [
                (enclosure.du_bounds if parameter == 0 else enclosure.dv_bounds)[
                    component
                ]
                for enclosure in enclosures
            ]
            lower[component, parameter] = fraction_endpoint(
                min(bound[0] for bound in bounds), upper=False
            )
            upper[component, parameter] = fraction_endpoint(
                max(bound[1] for bound in bounds), upper=True
            )
    return lower, upper


type _FractionInterval = tuple[Fraction, Fraction]


def _interval_sum(*intervals: _FractionInterval) -> _FractionInterval:
    return (
        sum((value[0] for value in intervals), Fraction(0)),
        sum((value[1] for value in intervals), Fraction(0)),
    )


def _interval_scale(value: Fraction, interval: _FractionInterval, /) -> _FractionInterval:
    return _interval_product((value, value), interval)


def _interval_cross(
    first: tuple[_FractionInterval, ...], second: tuple[_FractionInterval, ...], /
) -> tuple[_FractionInterval, ...]:
    return tuple(
        _interval_difference(
            _interval_product(first[(axis + 1) % 3], second[(axis + 2) % 3]),
            _interval_product(first[(axis + 2) % 3], second[(axis + 1) % 3]),
        )
        for axis in range(3)
    )


def _trig_interval(
    function: Callable[[Interval], Interval],
    lower: float,
    upper: float,
    /,
) -> _FractionInterval:
    low, high = function((np.asarray(lower), np.asarray(upper)))
    return Fraction(float(low)), Fraction(float(high))


def _exact_cross(
    first: tuple[Fraction, ...], second: tuple[Fraction, ...], /
) -> tuple[Fraction, Fraction, Fraction]:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _exact_dot(first: tuple[Fraction, ...], second: tuple[Fraction, ...], /) -> Fraction:
    return sum((a * b for a, b in zip(first, second, strict=True)), Fraction(0))


def _sphere_normal_direction(
    surface: SpherePatch, lower: np.ndarray, upper: np.ndarray, /
) -> tuple[_FractionInterval, ...] | None:
    """Enclose a positive multiple of ``X_u x X_v`` over a sphere chart box.

    ``X_u = r cos(v) E'(u)`` and ``X_v = r T(u, v)`` with ``E = cos u f + sin u s``
    and ``T = -sin v E + cos v a``, so ``X_u x X_v = r^2 cos(v) E' x T``. On the
    latitude domain ``|v| <= 0.5 * pi`` (binary64, below the real ``pi / 2``)
    ``cos v > 0``, so ``E' x T`` has the oriented normal's direction, also at the
    poles where ``X_u`` vanishes.
    """
    radius = Fraction(float(np.asarray(surface.radius)))
    half_turn = Fraction(0.5 * math.pi)
    if radius == 0 or lower[1] < -half_turn or upper[1] > half_turn:
        return None
    first_axis, second_axis, axis = (
        rational_vector(np.asarray(value, dtype=np.float64))
        for value in (surface.first_axis, surface.second_axis, surface.axis)
    )
    cos_u = _trig_interval(interval_cos, lower[0], upper[0])
    sin_u = _trig_interval(interval_sin, lower[0], upper[0])
    cos_v = _trig_interval(interval_cos, lower[1], upper[1])
    sin_v = _trig_interval(interval_sin, lower[1], upper[1])
    equatorial = tuple(
        _interval_sum(
            _interval_scale(first_axis[index], cos_u),
            _interval_scale(second_axis[index], sin_u),
        )
        for index in range(3)
    )
    equatorial_derivative = tuple(
        _interval_sum(
            _interval_scale(-first_axis[index], sin_u),
            _interval_scale(second_axis[index], cos_u),
        )
        for index in range(3)
    )
    meridian = tuple(
        _interval_sum(
            _interval_product((-sin_v[1], -sin_v[0]), equatorial[index]),
            _interval_scale(axis[index], cos_v),
        )
        for index in range(3)
    )
    return _interval_cross(equatorial_derivative, meridian)


def _profile_meridian_sign(
    offset: Fraction,
    cosine_weight: Fraction,
    sine_weight: Fraction,
    lower: float,
    upper: float,
    /,
) -> int | None:
    """Sign of ``offset + cosine_weight cos t + sine_weight sin t`` inside ``[lower, upper]``.

    The sign is decided by its enclosure, or, when that contains zero, by a
    derivative enclosure excluding zero (at most one root) and endpoint
    enclosures of one sign: the function then vanishes at most at one end.
    """

    def value(first: float, last: float, /) -> _FractionInterval:
        return _interval_sum(
            (offset, offset),
            _interval_scale(cosine_weight, _trig_interval(interval_cos, first, last)),
            _interval_scale(sine_weight, _trig_interval(interval_sin, first, last)),
        )

    whole = value(lower, upper)
    if whole[0] > 0:
        return 1
    if whole[1] < 0:
        return -1
    slope = _interval_sum(
        _interval_scale(-cosine_weight, _trig_interval(interval_sin, lower, upper)),
        _interval_scale(sine_weight, _trig_interval(interval_cos, lower, upper)),
    )
    if slope[0] <= 0 <= slope[1]:
        return None
    ends = (value(lower, lower), value(upper, upper))
    if all(end[0] >= 0 for end in ends):
        return 1
    if all(end[1] <= 0 for end in ends):
        return -1
    return None


def _revolution_normal_direction(
    surface: RevolutionSurface, lower: np.ndarray, upper: np.ndarray, /
) -> tuple[_FractionInterval, ...] | None:
    """Enclose a positive multiple of ``X_u x X_v`` over a circle-revolution box.

    With an exactly unit axis ``a`` the Rodrigues map is a rotation ``R(u)``, so
    ``X_u = R(u)(a x q)``, ``X_v = R(u) q'`` for the profile offset ``q(t)``. A
    circle profile whose plane contains the axis keeps ``q`` in ``span(w, a)``
    with ``w = n x a`` (``n`` the circle-plane normal), and then
    ``X_u x X_v = (q . w) / |w|^2 R(u)((a . q') w - (w . q') a)``. The rotated
    profile normal stays regular on the axis where ``q . w`` vanishes; the sign
    of ``q . w`` inside the profile interval orients it.
    """
    profile = surface.curve
    if not isinstance(profile, CircleCurve):
        return None
    axis = rational_vector(np.asarray(surface.axis_direction, dtype=np.float64))
    if _exact_dot(axis, axis) != 1:
        return None
    origin = rational_vector(np.asarray(surface.axis_origin, dtype=np.float64))
    center, first_axis, second_axis = (
        rational_vector(np.asarray(value, dtype=np.float64))
        for value in (profile.center, profile.first_axis, profile.second_axis)
    )
    radius = Fraction(float(np.asarray(profile.radius)))
    offset = tuple(center[index] - origin[index] for index in range(3))
    plane_normal = _exact_cross(first_axis, second_axis)
    if (
        radius == 0
        or not any(plane_normal)
        or _exact_dot(plane_normal, axis) != 0
        or _exact_dot(plane_normal, offset) != 0
    ):
        return None
    meridian = _exact_cross(plane_normal, axis)
    sign = _profile_meridian_sign(
        _exact_dot(offset, meridian),
        radius * _exact_dot(first_axis, meridian),
        radius * _exact_dot(second_axis, meridian),
        float(lower[1]),
        float(upper[1]),
    )
    if sign is None:
        return None
    cos_t = _trig_interval(interval_cos, lower[1], upper[1])
    sin_t = _trig_interval(interval_sin, lower[1], upper[1])
    tangent = tuple(
        _interval_sum(
            _interval_scale(-radius * first_axis[index], sin_t),
            _interval_scale(radius * second_axis[index], cos_t),
        )
        for index in range(3)
    )
    tangent_axis = _interval_sum(
        *(_interval_scale(axis[index], tangent[index]) for index in range(3))
    )
    tangent_meridian = _interval_sum(
        *(_interval_scale(meridian[index], tangent[index]) for index in range(3))
    )
    binormal = _exact_cross(axis, meridian)
    cos_u = _trig_interval(interval_cos, lower[0], upper[0])
    sin_u = _trig_interval(interval_sin, lower[0], upper[0])
    direction = tuple(
        _interval_sum(
            _interval_product(
                tangent_axis,
                _interval_sum(
                    _interval_scale(meridian[index], cos_u),
                    _interval_scale(binormal[index], sin_u),
                ),
            ),
            _interval_scale(-axis[index], tangent_meridian),
        )
        for index in range(3)
    )
    if sign < 0:
        return tuple((-high, -low) for low, high in direction)
    return direction


def _closed_form_normal_deviation(
    surface: AbstractSurfacePatch,
    orientation: int,
    uv_triangle: Triangle2,
    target_cross: tuple[ExactScalar, ExactScalar, ExactScalar],
    limit: Fraction | None,
    /,
) -> tuple[Fraction, Fraction] | None:
    """Normal deviation from a closed-form normal direction of a revolution chart.

    The Jacobian cross product of sphere and revolution charts vanishes on the
    axis, so its interval enclosure loses the normal direction near a pole; the
    closed-form direction stays regular there. Other carriers return ``None``.

    A cell's bounding box encloses up to twice its area, and the box enclosure
    of the direction widens with it. While a piece's bound straddles ``limit``
    it is split at its edge midpoints into four exact chart triangles whose
    union is the piece, halving its box overestimate. Splitting stops when every
    piece is decided, when a piece's lower bound exceeds the limit (the cell's
    deviation then exceeds it), or when a piece's edge midpoints round onto
    its corners in binary64, so its chart box can no longer shrink.
    """
    from .._meshing_domain import _PlacedSurfacePatch

    # A placed chart X' = L X + b has X'_u x X'_v = cof(L) (X_u x X_v).
    cofactors: list[tuple[tuple[Fraction, ...], ...]] = []
    while isinstance(surface, _PlacedSurfacePatch):
        linear = tuple(
            rational_vector(np.asarray(row, dtype=np.float64))
            for row in np.asarray(surface.linear)
        )
        # Row r of cof(L) = det(L) L^-T is l_(r+1) x l_(r+2) for rows l of L.
        cofactors.append(
            tuple(
                _exact_cross(linear[(row + 1) % 3], linear[(row + 2) % 3])
                for row in range(3)
            )
        )
        surface = surface.source
    if not isinstance(surface, (SpherePatch, RevolutionSurface)):
        return None
    carrier = surface

    def bound(triangle: Triangle2, /) -> tuple[Fraction, Fraction] | None:
        lower = np.asarray(
            tuple(
                fraction_endpoint(min(point[axis] for point in triangle), upper=False)
                for axis in range(2)
            ),
            dtype=np.float64,
        )
        upper = np.asarray(
            tuple(
                fraction_endpoint(max(point[axis] for point in triangle), upper=True)
                for axis in range(2)
            ),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            return None
        direction = (
            _sphere_normal_direction(carrier, lower, upper)
            if isinstance(carrier, SpherePatch)
            else _revolution_normal_direction(carrier, lower, upper)
        )
        if direction is None:
            return None
        for cofactor in reversed(cofactors):
            direction = tuple(
                _interval_sum(
                    *(
                        _interval_scale(cofactor[row][column], direction[column])
                        for column in range(3)
                    )
                )
                for row in range(3)
            )
        source_cross = (
            direction
            if orientation > 0
            else tuple((-high, -low) for low, high in direction)
        )
        cosine = _normal_cosine_bounds(source_cross, target_cross)
        if cosine is None:
            return None
        return _acos_lower(cosine[1]), _normal_angle_upper(
            source_cross, target_cross, cosine[0]
        )

    def split(triangle: Triangle2, /) -> tuple[Triangle2, ...] | None:
        first, second, third = triangle

        def midpoint(start: Point2, end: Point2, /) -> Point2:
            return (start[0] + end[0]) / 2, (start[1] + end[1]) / 2

        near, middle, far = (
            midpoint(first, second),
            midpoint(second, third),
            midpoint(third, first),
        )
        if all(
            (float(point[0]), float(point[1]))
            in ((float(start[0]), float(start[1])), (float(end[0]), float(end[1])))
            for point, start, end in (
                (near, first, second),
                (middle, second, third),
                (far, third, first),
            )
        ):
            return None
        return (
            (first, near, far),
            (near, second, middle),
            (far, middle, third),
            (near, middle, far),
        )

    evidence = bound(uv_triangle)
    if evidence is None or limit is None or evidence[1] <= limit or evidence[0] > limit:
        return evidence
    # Every piece's lower bound is attained inside the cell; the cell's upper
    # bound is the largest over a partition of the cell into pieces.
    lower = evidence[0]
    settled_upper = Fraction(0)
    pending = [(uv_triangle, evidence)]
    while pending:
        following: list[tuple[Triangle2, tuple[Fraction, Fraction]]] = []
        for piece, piece_evidence in pending:
            children = split(piece)
            child_evidence = (
                None if children is None else tuple(bound(child) for child in children)
            )
            if children is None or child_evidence is None or None in child_evidence:
                settled_upper = max(settled_upper, piece_evidence[1])
                continue
            for child, child_bound in zip(children, child_evidence, strict=True):
                if child_bound is None:
                    raise RuntimeError(
                        "Validated child normal bound unexpectedly missing."
                    )
                lower = max(lower, child_bound[0])
                if child_bound[0] > limit:
                    return lower, evidence[1]
                if child_bound[1] <= limit:
                    settled_upper = max(settled_upper, child_bound[1])
                else:
                    following.append((child, child_bound))
        pending = following
    return lower, min(evidence[1], settled_upper)


def _normal_deviation_for_cell(
    domain: MeshingDomain,
    patch: int,
    uv_triangle: Triangle2,
    target_cross: tuple[ExactScalar, ExactScalar, ExactScalar],
    derivatives: _DerivativeCache,
    limit: Fraction | None = None,
    /,
) -> tuple[Fraction, Fraction] | None:
    """Enclose one cell's normal deviation; sources are cached per patch.

    Spline carriers use exact Bernstein Jacobian bounds of their extracted
    spans: a naive interval extension of the basis recursion does not shrink
    to the cell's actual tangent range. Closed-form revolution charts split a
    cell whose bound straddles ``limit`` until the bound decides it.
    """
    surface_patch = domain.patches[patch]
    exact_plane = _plane_normal_deviation(
        surface_patch.surface, surface_patch.orientation, uv_triangle, target_cross
    )
    if exact_plane is not None:
        return exact_plane
    surface = surface_patch.surface
    from .._source_interpolation import (
        _has_analytic_source_program,
        _has_unexpanded_exact_surface_carrier,
        exact_surface_coordinate_expressions,
    )

    # The closed-form route uses binary coefficients, unlike the source-bound
    # torus program and exact polynomial route below.
    unexpanded_exact = _has_unexpanded_exact_surface_carrier(surface)
    if not unexpanded_exact:
        closed_form = _closed_form_normal_deviation(
            surface,
            surface_patch.orientation,
            uv_triangle,
            target_cross,
            limit,
        )
        if closed_form is not None:
            return closed_form

    exact_surface = exact_surface_coordinate_expressions(surface)
    source: _PatchDerivativeSource | None = None
    enclosures: tuple[RationalBSplineSurfaceHessianEnclosure, ...] | None = None
    if exact_surface is not None:
        bounds = _exact_surface_jacobian_bounds(
            exact_surface,
            uv_triangle,
            prepared=derivatives.prepared_surface_tangents(patch, exact_surface),
        )
        if bounds is not None:
            low, high = bounds
            source_cross = _normal_cross_interval(low, high, surface_patch.orientation)
            cosine = _normal_cosine_bounds(source_cross, target_cross)
            if cosine is not None:
                angle = (
                    _acos_lower(cosine[1]),
                    _normal_angle_upper(source_cross, target_cross, cosine[0]),
                )
                if limit is None or angle[1] <= limit or angle[0] > limit:
                    return angle
        bounds = _exact_surface_jacobian_bounds(exact_surface, uv_triangle, composed=True)
        if bounds is None:
            return None
        low, high = bounds
    else:
        spans = derivatives.patch_spans(surface)
        if (
            unexpanded_exact
            and spans is None
            and not _has_analytic_source_program(surface)
        ):
            return None
        chart_lower = tuple(
            min(point[axis] for point in uv_triangle) for axis in range(2)
        )
        chart_upper = tuple(
            max(point[axis] for point in uv_triangle) for axis in range(2)
        )
        box_lower = np.asarray(
            tuple(fraction_endpoint(value, upper=False) for value in chart_lower),
            dtype=np.float64,
        )
        box_upper = np.asarray(
            tuple(fraction_endpoint(value, upper=True) for value in chart_upper),
            dtype=np.float64,
        )
        if np.any(~np.isfinite(box_lower)) or np.any(~np.isfinite(box_upper)):
            return None
        source = spans if spans is not None else derivatives.source(surface)
        if isinstance(source, PreparedIntervalFunction):
            bounds = source.evaluate(box_lower.reshape((1, 2)), box_upper.reshape((1, 2)))
            low, high = bounds[0][0], bounds[1][0]
        else:
            enclosures = derivatives.span_enclosures(patch, source, uv_triangle)
            jacobian = _span_jacobian_bounds(enclosures)
            if jacobian is None:
                return None
            low, high = jacobian
    if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
        return None
    source_cross = _normal_cross_interval(low, high, surface_patch.orientation)
    cosine = _normal_cosine_bounds(source_cross, target_cross)
    if (
        enclosures is None
        or source is None
        or isinstance(source, PreparedIntervalFunction)
    ):
        if cosine is None:
            return None
        return _acos_lower(cosine[1]), _normal_angle_upper(
            source_cross, target_cross, cosine[0]
        )
    # The componentwise Jacobian-box cross product decouples the tangent
    # components; the exact Bernstein normal cone keeps them coupled.
    cone_cosine = derivatives.span_normal_cone_cosine(
        patch,
        source,
        enclosures,
        surface_patch.orientation,
        tuple(
            (
                Fraction(coefficient_endpoint(value, upper=False)),
                Fraction(coefficient_endpoint(value, upper=True)),
            )
            for value in target_cross
        ),
    )
    if cosine is None and cone_cosine is None:
        return None
    lower = Fraction(0) if cosine is None else _acos_lower(cosine[1])
    upper = min(
        bound
        for bound in (
            None
            if cosine is None
            else _normal_angle_upper(source_cross, target_cross, cosine[0]),
            None if cone_cosine is None else _acos_upper(cone_cosine),
        )
        if bound is not None
    )
    return lower, upper


def _curved_trim_lens_box(
    surface: AbstractSurfacePatch, lens: CurvedTrimLens, /
) -> tuple[Point2, Point2] | None:
    widths = tuple(
        lens.parameter_bound if lens.lower[axis] == lens.upper[axis] else 0
        for axis in range(2)
    )
    lower = (lens.lower[0] - widths[0], lens.lower[1] - widths[1])
    upper = (lens.upper[0] + widths[0], lens.upper[1] + widths[1])
    domain = surface.parameter_domain
    if domain is not None:
        lower = (
            max(lower[0], Fraction.from_float(float(domain[0][0]))),
            max(lower[1], Fraction.from_float(float(domain[0][1]))),
        )
        upper = (
            min(upper[0], Fraction.from_float(float(domain[1][0]))),
            min(upper[1], Fraction.from_float(float(domain[1][1]))),
        )
    if lower[0] >= upper[0] or lower[1] >= upper[1]:
        return None
    return lower, upper


def _curved_trim_lens_cap(
    surface: AbstractSurfacePatch,
    lens: CurvedTrimLens,
    preparation: SourcePreparation,
    /,
    *,
    jacobians: tuple[tuple[np.ndarray, np.ndarray] | None, ...] | None = None,
    composed: bool = False,
) -> tuple[Fraction, Point2, Point2]:
    """Map a chart lens bound to physical distance using a Jacobian enclosure."""
    if lens.parameter_bound == 0:
        return Fraction(0), lens.lower, lens.upper
    box = _curved_trim_lens_box(surface, lens)
    if box is None:
        raise ValueError("A curved trim lens leaves the source parameter domain.")
    lower, upper = box
    norm_squared = Fraction(0)
    for index, triangle in enumerate(
        (
            (lower, (upper[0], lower[1]), upper),
            (lower, upper, (lower[0], upper[1])),
        )
    ):
        bounds = (
            _surface_jacobian_bounds(surface, triangle, preparation, composed=composed)
            if jacobians is None
            else jacobians[index]
        )
        if bounds is None:
            raise ValueError("A curved trim lens has no surface Jacobian enclosure.")
        magnitude = np.maximum(np.abs(bounds[0]), np.abs(bounds[1]))
        norm_squared = max(
            norm_squared,
            sum(
                (Fraction.from_float(float(value)) ** 2 for value in magnitude.flat),
                Fraction(0),
            ),
        )
    return fraction_sqrt_interval(norm_squared)[1] * lens.parameter_bound, lower, upper


def _curved_trim_lens_caps(
    surface: AbstractSurfacePatch,
    chart_rows: Sequence[tuple[int, Triangle2]],
    lenses: tuple[CurvedTrimLens, ...],
    preparation: SourcePreparation,
    /,
    *,
    composed: bool = False,
    settle_zero: bool = True,
) -> dict[int, Fraction]:
    """Bound the physical distance a curved-trim lens adds to each target cell."""
    caps: dict[int, Fraction] = {}
    from .._source_interpolation import (
        _has_analytic_source_program,
        _has_unexpanded_exact_surface_carrier,
        exact_surface_coordinate_expressions,
    )

    exact_surface = (
        exact_surface_coordinate_expressions(surface)
        if any(lens.parameter_bound != 0 for lens in lenses)
        else None
    )
    batched: dict[int, tuple[tuple[np.ndarray, np.ndarray] | None, ...]] = {}
    if not composed and exact_surface is not None:
        rows: list[tuple[int, Triangle2]] = []
        for index, lens in enumerate(lenses):
            if lens.parameter_bound == 0:
                continue
            box = _curved_trim_lens_box(surface, lens)
            if box is None:
                break
            lower, upper = box
            rows.extend(
                (
                    (index, (lower, (upper[0], lower[1]), upper)),
                    (index, (lower, upper, (lower[0], upper[1]))),
                )
            )
        if rows:
            corners = tuple(triangle for _, triangle in rows)
            lower_bounds = np.empty((len(rows), 3, 2), dtype=np.float64)
            upper_bounds = np.empty_like(lower_bounds)
            valid = np.ones(len(rows), dtype=np.bool_)
            for physical_axis, expression in enumerate(exact_surface):
                for parameter in range(2):
                    tangent = PreparedSimplexPolynomial(
                        derivative(expression, parameter), 2
                    )
                    for row, (low, high) in enumerate(
                        restricted_polynomial_batch_bounds(tangent, corners)
                    ):
                        if (
                            not math.isfinite(low)
                            or not math.isfinite(high)
                            or low > high
                        ):
                            valid[row] = False
                        lower_bounds[row, physical_axis, parameter] = low
                        upper_bounds[row, physical_axis, parameter] = high
            results: dict[int, list[tuple[np.ndarray, np.ndarray] | None]] = {}
            for row, (index, triangle) in enumerate(rows):
                bounds = (
                    (lower_bounds[row], upper_bounds[row])
                    if valid[row]
                    else _exact_surface_jacobian_bounds(
                        exact_surface, triangle, composed=True
                    )
                )
                results.setdefault(index, []).append(bounds)
            batched = {index: tuple(values) for index, values in results.items()}
    elif (
        any(lens.parameter_bound != 0 for lens in lenses)
        and exact_surface is None
        and preparation.surface_spans(surface) is None
        and (
            not _has_unexpanded_exact_surface_carrier(surface)
            or _has_analytic_source_program(surface)
        )
    ):
        rows: list[tuple[int, np.ndarray, np.ndarray]] = []
        for index, lens in enumerate(lenses):
            if lens.parameter_bound == 0:
                continue
            box = _curved_trim_lens_box(surface, lens)
            if box is None:
                break
            lower, upper = box
            triangles = (
                (lower, (upper[0], lower[1]), upper),
                (lower, upper, (lower[0], upper[1])),
            )
            for triangle in triangles:
                box_lower, box_upper = _surface_jacobian_box(triangle)
                rows.append((index, box_lower, box_upper))
        finite_rows = [
            (index, lower, upper)
            for index, lower, upper in rows
            if np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))
        ]
        results: dict[int, list[tuple[np.ndarray, np.ndarray] | None]] = {
            index: [] for index, _, _ in rows
        }
        evaluated: list[tuple[np.ndarray, np.ndarray] | None] = []
        if finite_rows:
            low, high = preparation.derivative_program(surface, 1).evaluate(
                np.stack([lower for _, lower, _ in finite_rows]),
                np.stack([upper for _, _, upper in finite_rows]),
            )
            evaluated = [
                (low[row], high[row])
                if np.all(np.isfinite(low[row])) and np.all(np.isfinite(high[row]))
                else None
                for row in range(low.shape[0])
            ]
        evaluated_rows = iter(evaluated)
        for index, lower, upper in rows:
            result = (
                next(evaluated_rows)
                if np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))
                else None
            )
            results[index].append(result)
        batched = {index: tuple(values) for index, values in results.items()}
    active = tuple(
        (cap, lower, upper)
        for index, lens in enumerate(lenses)
        for cap, lower, upper in (
            _curved_trim_lens_cap(
                surface,
                lens,
                preparation,
                jacobians=batched.get(index),
                composed=composed,
            ),
        )
        if cap
    )
    if not active or not chart_rows:
        return caps
    charts = tuple(chart for _, chart in chart_rows)
    lens_boxes = polygon_boxes(tuple((lower, upper) for _, lower, upper in active))
    chart_boxes = polygon_boxes(charts)
    if lens_boxes is None or chart_boxes is None:
        pairs = product(range(len(active)), range(len(charts)))
    else:
        pairs = (
            (int(lens_row), int(chart_row))
            for lens_row, chart_row in box_overlap_pairs(
                len(active), len(charts), lens_boxes, chart_boxes, self_pairs=False
            )
        )
    for lens_row, chart_row in pairs:
        cap, lower, upper = active[lens_row]
        cell_id, chart = chart_rows[chart_row]
        if all(
            min(point[axis] for point in chart) <= upper[axis]
            and max(point[axis] for point in chart) >= lower[axis]
            for axis in range(2)
        ):
            caps[cell_id] = max(caps.get(cell_id, Fraction(0)), cap)
    if (
        settle_zero
        and not composed
        and any(caps.values())
        and exact_surface_coordinate_expressions(surface) is not None
    ):
        try:
            exact_caps = _curved_trim_lens_caps(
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
            return caps
        return {
            cell_id: min(cap, exact_caps.get(cell_id, Fraction(0)))
            for cell_id, cap in caps.items()
        }
    return caps
