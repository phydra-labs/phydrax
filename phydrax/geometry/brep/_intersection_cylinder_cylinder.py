#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact and interval-certified quadric-quadric and cylinder-cylinder kernels."""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from typing import cast

import numpy as np

from ..._fingerprint import canonical_fingerprint
from .._rational import (
    binary64_dot,
    rational_cross,
    rational_dot,
    rational_vector,
)
from ._intersection import (
    _exact_unit_frame,
    _periodic_endpoint_deck_shift,
    _revolution_cylinder_view,
    _sphere_frame_valid,
    _sphere_region_parameters,
    _surface_branch_node_box,
    _unresolved_surface,
    ParametricIntersectionPoint,
    ParametricIntersectionPolicy,
    SurfaceIntersectionResult,
    UnresolvedParameterRegion,
)
from ._intersection_curve import (
    _DisjointOrthogonalCylinderFamily,
    _OrthogonalCylinderFamily,
    _SingularOrthogonalCylinderFamily,
    IntersectionCurve,
    orthogonal_cylinder_family,
    OrthogonalCylinderSeamCrossing,
    SurfacePairSystem,
    SurfaceRegion,
)
from ._intersection_kernel import krawczyk, KrawczykEvaluator
from ._patches import (
    CylinderPatch,
    SpherePatch,
)
from ._trim_helpers import period_scalar_bounds, PeriodOffset


def _exact_contact_point(
    first: SpherePatch, second: SpherePatch, /, *, external: bool
) -> tuple[Fraction, Fraction, Fraction] | None:
    center_a, center_b = (
        rational_vector(np.asarray(first.center)),
        rational_vector(np.asarray(second.center)),
    )
    radius_a, radius_b = (
        Fraction.from_float(float(first.radius)),
        Fraction.from_float(float(second.radius)),
    )
    delta = tuple(center_b[i] - center_a[i] for i in range(3))
    distance_squared = rational_dot(delta, delta)
    if external:
        denominator = radius_a + radius_b
        if denominator <= 0 or distance_squared != denominator * denominator:
            return None
        factor = radius_a / denominator
    else:
        denominator = radius_a - radius_b
        if denominator == 0 or distance_squared != denominator * denominator:
            return None
        factor = radius_a / denominator
    return (
        center_a[0] + factor * delta[0],
        center_a[1] + factor * delta[1],
        center_a[2] + factor * delta[2],
    )


def _sphere_sphere_contact(
    first: SurfaceRegion, second: SurfaceRegion, policy: ParametricIntersectionPolicy
) -> ParametricIntersectionPoint | None:
    a, b = first.patch, second.patch
    if not isinstance(a, SpherePatch) or not isinstance(b, SpherePatch):
        return None
    if not (_sphere_frame_valid(a) and _sphere_frame_valid(b)):
        return None
    center_a, center_b = (
        rational_vector(np.asarray(a.center)),
        rational_vector(np.asarray(b.center)),
    )
    radius_a, radius_b = (
        Fraction.from_float(float(a.radius)),
        Fraction.from_float(float(b.radius)),
    )
    delta = tuple(center_b[i] - center_a[i] for i in range(3))
    distance_squared = rational_dot(delta, delta)
    external = (radius_a + radius_b) > 0 and distance_squared == (
        radius_a + radius_b
    ) ** 2
    internal = radius_a != radius_b and distance_squared == (radius_a - radius_b) ** 2
    if not (external or internal):
        return None
    exact = _exact_contact_point(a, b, external=external)
    if exact is None:
        return None
    point = np.asarray(tuple(float(value) for value in exact), dtype=np.float64)
    uv_a = _sphere_region_parameters(a, exact, first)
    uv_b = _sphere_region_parameters(b, exact, second)
    if uv_a is None or uv_b is None:
        return None
    parameters = np.asarray((*uv_a, *uv_b), dtype=np.float64)
    lower = np.asarray(
        (*np.asarray(first.parameter_box[0]), *np.asarray(second.parameter_box[0])),
        dtype=np.float64,
    )
    upper = np.asarray(
        (*np.asarray(first.parameter_box[1]), *np.asarray(second.parameter_box[1])),
        dtype=np.float64,
    )
    root_id = canonical_fingerprint(
        {
            "kind": "sphere-sphere-exact-tangency",
            "first": first.identity_payload(),
            "second": second.identity_payload(),
            "point": tuple((value.numerator, value.denominator) for value in exact),
        }
    )
    return ParametricIntersectionPoint(
        kind="tangent_point",
        certificate="analytic-contact",
        parameters=parameters,
        parameter_lower=lower,
        parameter_upper=upper,
        point=point,
        point_exact=exact,
        gap_bound=0.0,
        condition_estimate=float("inf"),
        branch_count=0,
        root_id=root_id,
    )


def _cylinder_chart_point(
    first: CylinderPatch,
    second: CylinderPatch,
    n: np.ndarray,
    delta_n: float,
    delta_a: float,
    delta_b: float,
    phi: float,
    orientation: float,
    radius_first: float,
    radius_second: float,
    sign: int,
    parameter: float,
    first_angle_reference: float,
) -> np.ndarray:
    first_axis = np.asarray(first.axis, dtype=np.float64)
    second_axis = np.asarray(second.axis, dtype=np.float64)
    radial_b = second_axis
    theta = phi + orientation * parameter
    y = delta_n + radius_second * math.cos(theta)
    z = delta_a + radius_second * math.sin(theta)
    x = sign * math.sqrt(radius_first * radius_first - y * y)
    point = (
        np.asarray(first.origin, dtype=np.float64) + x * radial_b + y * n + z * first_axis
    )
    radial_first = point - np.asarray(first.origin, dtype=np.float64) - z * first_axis
    angle_first = math.atan2(
        float(binary64_dot(radial_first, np.asarray(first.second_axis))),
        float(binary64_dot(radial_first, np.asarray(first.first_axis))),
    )
    angle_first += math.tau * round((first_angle_reference - angle_first) / math.tau)
    height_second = float(
        binary64_dot(point - np.asarray(second.origin, dtype=np.float64), second_axis)
    )
    return np.asarray((angle_first, z, parameter, height_second), dtype=np.float64)


type _CylinderSegment = tuple[
    float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]
type _CylinderBounds = tuple[np.ndarray, np.ndarray]
type _SourceChart = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _prepare_proxy_cylinder_source_transport(
    source_regions: tuple[SurfaceRegion, SurfaceRegion] | None,
    source_slopes: tuple[Fraction, Fraction] | None,
    pair_preparation: Callable[
        [SurfacePairSystem, tuple[SurfaceRegion, SurfaceRegion] | None], KrawczykEvaluator
    ]
    | None,
    /,
) -> tuple[
    SurfacePairSystem | None,
    KrawczykEvaluator | None,
    np.ndarray | None,
    np.ndarray | None,
    Callable[[np.ndarray, np.ndarray], _CylinderBounds],
    Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], _SourceChart | None],
]:
    """Prepare and reprove proxy chart intervals on the actual authored source."""
    from ._intersection_curve import _prepare_pair

    source_pair = None
    source_prepared = None
    source_lower = source_upper = None
    if source_regions is not None and source_slopes is not None:
        source_pair = SurfacePairSystem(source_regions[0].patch, source_regions[1].patch)
        source_prepared = (
            _prepare_pair(source_pair, source_regions=source_regions)
            if pair_preparation is None
            else pair_preparation(source_pair, source_regions)
        )
        first_source_box = np.asarray(source_regions[0].parameter_box, dtype=np.float64)
        second_source_box = np.asarray(source_regions[1].parameter_box, dtype=np.float64)
        source_lower = np.concatenate((first_source_box[0], second_source_box[0]))
        source_upper = np.concatenate((first_source_box[1], second_source_box[1]))

    def source_point(point: np.ndarray, /) -> np.ndarray:
        result = point.copy()
        if source_slopes is not None:
            for axis, slope in ((1, source_slopes[0]), (3, source_slopes[1])):
                result[axis] = float(Fraction.from_float(float(point[axis])) / slope)
        return result

    def source_box(
        lower: np.ndarray, upper: np.ndarray, /
    ) -> tuple[np.ndarray, np.ndarray]:
        result_lower, result_upper = lower.copy(), upper.copy()
        if source_slopes is not None:
            from .._rational import fraction_down, fraction_up

            for axis, slope in ((1, source_slopes[0]), (3, source_slopes[1])):
                first_value = Fraction.from_float(float(lower[axis])) / slope
                last_value = Fraction.from_float(float(upper[axis])) / slope
                result_lower[axis] = fraction_down(min(first_value, last_value))
                result_upper[axis] = fraction_up(max(first_value, last_value))
        return result_lower, result_upper

    def source_bounds_admit(lower: np.ndarray, upper: np.ndarray, /) -> bool:
        if source_regions is None or source_lower is None or source_upper is None:
            return False
        for axis in range(4):
            if source_lower[axis] <= lower[axis] and upper[axis] <= source_upper[axis]:
                continue
            region_index, local_axis = divmod(axis, 2)
            patch = source_regions[region_index].patch
            period = patch.periods[local_axis]
            symbols = patch.native_period_symbols()
            if period is None or symbols[local_axis] != "two_pi":
                return False
            region_box = np.asarray(
                source_regions[region_index].parameter_box, dtype=np.float64
            )
            exact_span = Fraction.from_float(float(region_box[1, local_axis])) - (
                Fraction.from_float(float(region_box[0, local_axis]))
            )
            exact_period = Fraction.from_float(float(period))
            exact_width = Fraction.from_float(float(upper[axis])) - Fraction.from_float(
                float(lower[axis])
            )
            if exact_span != exact_period or exact_width > exact_period:
                return False
        return True

    def certify_source_chart(
        lower: np.ndarray,
        upper: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
        /,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        if source_prepared is None or source_lower is None or source_upper is None:
            return source_point(start), source_point(end), lower.copy(), upper.copy()
        chart_lower, chart_upper = source_box(lower, upper)
        chart_start, chart_end = source_point(start), source_point(end)
        if not source_bounds_admit(chart_lower, chart_upper):
            return None
        witness = krawczyk(
            source_prepared,
            chart_lower[None, :],
            chart_upper[None, :],
            parameter_axis=2,
        )
        if not (
            bool(witness.certified[0])
            and np.all(np.isfinite(witness.lower[0]))
            and np.all(np.isfinite(witness.upper[0]))
        ):
            return None
        if (
            np.any(chart_start < chart_lower)
            or np.any(chart_start > chart_upper)
            or np.any(chart_end < chart_lower)
            or np.any(chart_end > chart_upper)
        ):
            return None
        return chart_start, chart_end, chart_lower, chart_upper

    return (
        source_pair,
        source_prepared,
        source_lower,
        source_upper,
        source_box,
        certify_source_chart,
    )


def _orthogonal_cylinder_branch(
    first: SurfaceRegion,
    second: SurfaceRegion,
    sign: int,
    policy: ParametricIntersectionPolicy,
    /,
    *,
    source_regions: tuple[SurfaceRegion, SurfaceRegion] | None = None,
    source_slopes: tuple[Fraction, Fraction] | None = None,
    pair_preparation: Callable[
        [SurfacePairSystem, tuple[SurfaceRegion, SurfaceRegion] | None],
        KrawczykEvaluator,
    ]
    | None = None,
) -> tuple[IntersectionCurve | None, tuple[UnresolvedParameterRegion, ...]]:
    from ._intersection_curve import _prepare_pair

    a, b = first.patch, second.patch
    if not isinstance(a, CylinderPatch) or not isinstance(b, CylinderPatch):
        return None, ()
    frame_a = _exact_unit_frame(a.first_axis, a.second_axis, a.axis)
    frame_b = _exact_unit_frame(b.first_axis, b.second_axis, b.axis)
    if frame_a is None or frame_b is None:
        return None, ()
    aa, ae, axis_a = frame_a
    ba, be, axis_b = frame_b
    if rational_dot(axis_a, axis_b) != 0:
        return None, ()
    cross = (
        axis_a[1] * axis_b[2] - axis_a[2] * axis_b[1],
        axis_a[2] * axis_b[0] - axis_a[0] * axis_b[2],
        axis_a[0] * axis_b[1] - axis_a[1] * axis_b[0],
    )
    if rational_dot(cross, cross) != 1:
        return None, ()
    n = np.asarray(tuple(float(value) for value in cross), dtype=np.float64)
    first_axis = np.asarray(a.axis, dtype=np.float64)
    second_axis = np.asarray(b.axis, dtype=np.float64)
    radial_b = np.asarray(b.first_axis, dtype=np.float64)
    radial_b_second = np.asarray(b.second_axis, dtype=np.float64)
    phase = math.atan2(
        float(binary64_dot(radial_b, first_axis)), float(binary64_dot(radial_b, n))
    )
    orientation = (
        1.0
        if float(binary64_dot(np.cross(radial_b, radial_b_second), second_axis)) > 0.0
        else -1.0
    )
    radius_first, radius_second = float(a.radius), float(b.radius)
    if not (radius_first > 0.0 and radius_second > 0.0):
        return None, ()
    origin_delta = np.asarray(b.origin, dtype=np.float64) - np.asarray(
        a.origin, dtype=np.float64
    )
    exact_delta_n = rational_dot(rational_vector(origin_delta), rational_vector(n))
    exact_delta_a = rational_dot(
        rational_vector(origin_delta), rational_vector(first_axis)
    )
    exact_delta_b = rational_dot(
        rational_vector(origin_delta), rational_vector(second_axis)
    )
    if abs(exact_delta_n) + Fraction.from_float(radius_second) >= Fraction.from_float(
        radius_first
    ):
        return None, ()
    delta_n, delta_a, delta_b = (
        float(exact_delta_n),
        float(exact_delta_a),
        float(exact_delta_b),
    )
    first_box, second_box = (
        np.asarray(first.parameter_box),
        np.asarray(second.parameter_box),
    )
    if (
        a.native_period_symbols()[0] != "two_pi"
        or b.native_period_symbols()[0] != "two_pi"
    ):
        return None, ()
    period_a_value, period_b_value = a.periods[0], b.periods[0]
    if period_a_value is None or period_b_value is None:
        return None, ()
    period_a, period_b = float(period_a_value), float(period_b_value)
    first_period = Fraction.from_float(float(first_box[1, 0])) - Fraction.from_float(
        float(first_box[0, 0])
    )
    second_period = Fraction.from_float(float(second_box[1, 0])) - Fraction.from_float(
        float(second_box[0, 0])
    )
    if first_period != Fraction.from_float(
        period_a
    ) or second_period != Fraction.from_float(period_b):
        return None, ()
    u_lower, u_upper = float(second_box[0, 0]), float(second_box[1, 0])
    z_lower, z_upper = delta_a - radius_second, delta_a + radius_second
    x_min = math.sqrt(radius_first * radius_first - (abs(delta_n) + radius_second) ** 2)
    v2_lower, v2_upper = sorted((sign * x_min - delta_b, sign * radius_first - delta_b))
    if z_lower < float(first_box[0, 1]) or z_upper > float(first_box[1, 1]):
        return None, ()
    if v2_lower < float(second_box[0, 1]) or v2_upper > float(second_box[1, 1]):
        return None, ()
    if (source_regions is None) != (source_slopes is None):
        return None, ()
    if source_slopes is not None and any(slope == 0 for slope in source_slopes):
        return None, ()
    pair = SurfacePairSystem(a, b)
    prepared = (
        _prepare_pair(pair) if pair_preparation is None else pair_preparation(pair, None)
    )
    (
        source_pair,
        source_prepared,
        source_lower,
        source_upper,
        source_box,
        certify_source_chart,
    ) = _prepare_proxy_cylinder_source_transport(
        source_regions, source_slopes, pair_preparation
    )

    def chart_point(u: float, reference: float, /) -> np.ndarray:
        return _cylinder_chart_point(
            a,
            b,
            n,
            delta_n,
            delta_a,
            delta_b,
            phase,
            orientation,
            radius_first,
            radius_second,
            sign,
            u,
            reference,
        )

    segments, unresolved = _subdivide_proxy_cylinder_graph(
        u_lower,
        u_upper,
        float(np.asarray(first_box[0, 0])),
        phase,
        orientation,
        delta_n,
        radius_second,
        prepared,
        chart_point,
        certify_source_chart,
        source_box if source_regions is not None else None,
        policy,
    )

    if unresolved:
        return None, tuple(unresolved)
    return _attach_proxy_cylinder_branch_nodes(
        first,
        second,
        policy,
        pair,
        prepared,
        source_regions,
        source_pair,
        source_prepared,
        source_lower,
        source_upper,
        first_box,
        second_box,
        segments,
    )


def _subdivide_proxy_cylinder_graph(
    u_lower: float,
    u_upper: float,
    start_angle: float,
    phase: float,
    orientation: float,
    delta_n: float,
    radius_second: float,
    prepared: KrawczykEvaluator,
    chart_point: Callable[[float, float], np.ndarray],
    certify_source_chart: Callable[
        [np.ndarray, np.ndarray, np.ndarray, np.ndarray], _SourceChart | None
    ],
    source_box: Callable[[np.ndarray, np.ndarray], _CylinderBounds] | None,
    policy: ParametricIntersectionPolicy,
    /,
) -> tuple[list[_CylinderSegment], list[UnresolvedParameterRegion]]:
    """Split at trigonometric extrema, then certify each proxy and source chart."""
    starts: list[float] = [u_lower, u_upper]
    theta_start, theta_end = phase + orientation * u_lower, phase + orientation * u_upper
    theta_lo, theta_hi = sorted((theta_start, theta_end))
    first_multiple = math.floor(theta_lo / (math.pi / 2.0)) - 1
    last_multiple = math.ceil(theta_hi / (math.pi / 2.0)) + 1
    for multiple in range(first_multiple, last_multiple + 1):
        theta = multiple * (math.pi / 2.0)
        u = orientation * (theta - phase)
        if u_lower < u < u_upper:
            starts.append(u)
    if abs(delta_n) < radius_second:
        root_angle = math.acos(-delta_n / radius_second)
        for theta_base in (root_angle, -root_angle):
            low_k = math.floor((theta_lo - theta_base) / math.tau) - 1
            high_k = math.ceil((theta_hi - theta_base) / math.tau) + 1
            for winding in range(low_k, high_k + 1):
                theta = theta_base + winding * math.tau
                u = orientation * (theta - phase)
                if u_lower < u < u_upper:
                    starts.append(u)
    breakpoints = sorted(set(starts))
    pending = [
        (breakpoints[index], breakpoints[index + 1])
        for index in range(len(breakpoints) - 1)
    ]
    segments: list[_CylinderSegment] = []
    unresolved: list[UnresolvedParameterRegion] = []
    while pending:
        lo, hi = pending.pop()
        middle = lo + 0.5 * (hi - lo)
        reference = chart_point(middle, start_angle)[0]
        values = [lo, middle, hi]
        theta_l, theta_h = phase + orientation * lo, phase + orientation * hi
        theta_min, theta_max = sorted((theta_l, theta_h))
        for multiple in range(
            math.floor(theta_min / (math.pi / 2.0)) - 1,
            math.ceil(theta_max / (math.pi / 2.0)) + 2,
        ):
            u = orientation * (multiple * (math.pi / 2.0) - phase)
            if lo < u < hi:
                values.append(u)
        if abs(delta_n) < radius_second:
            angle = math.acos(-delta_n / radius_second)
            for base in (angle, -angle):
                for winding in range(
                    math.floor((theta_min - base) / math.tau) - 1,
                    math.ceil((theta_max - base) / math.tau) + 2,
                ):
                    u = orientation * (base + winding * math.tau - phase)
                    if lo < u < hi:
                        values.append(u)
        q_values = np.stack([chart_point(u, reference) for u in values])
        chart_lo, chart_hi = np.min(q_values, axis=0), np.max(q_values, axis=0)
        chart_lo[2], chart_hi[2] = lo, hi
        free = np.asarray((0, 1, 3))
        pad = np.maximum(
            0.2 * (chart_hi[free] - chart_lo[free]),
            128
            * np.finfo(np.float64).eps
            * (1 + np.maximum(np.abs(chart_lo[free]), np.abs(chart_hi[free]))),
        )
        chart_lo[free] -= pad
        chart_hi[free] += pad
        result = krawczyk(prepared, chart_lo[None], chart_hi[None], parameter_axis=2)
        if bool(result.certified[0]):
            q_lo = chart_point(lo, reference)
            q_hi = chart_point(hi, reference)
            source_chart = certify_source_chart(chart_lo, chart_hi, q_lo, q_hi)
            if source_chart is not None:
                chart_start, chart_end, chart_lower, chart_upper = source_chart
                segments.append(
                    (lo, hi, chart_start, chart_end, chart_lower, chart_upper)
                )
                continue
        physical_resolution = policy.relative_resolution * max(1.0, abs(hi - lo))
        if hi - lo <= physical_resolution or not lo < middle < hi:
            unresolved_lower, unresolved_upper = (
                source_box(chart_lo, chart_hi)
                if source_box is not None
                else (chart_lo, chart_hi)
            )
            unresolved.append(
                UnresolvedParameterRegion(
                    unresolved_lower, unresolved_upper, "resolution"
                )
            )
            continue
        pending.append((middle, hi))
        pending.append((lo, middle))
    return segments, unresolved


def _attach_proxy_cylinder_branch_nodes(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    pair: SurfacePairSystem,
    prepared: KrawczykEvaluator,
    source_regions: tuple[SurfaceRegion, SurfaceRegion] | None,
    source_pair: SurfacePairSystem | None,
    source_prepared: KrawczykEvaluator | None,
    source_lower: np.ndarray | None,
    source_upper: np.ndarray | None,
    first_box: np.ndarray,
    second_box: np.ndarray,
    segments: list[_CylinderSegment],
    /,
) -> tuple[IntersectionCurve | None, tuple[UnresolvedParameterRegion, ...]]:
    """Isolate source branch nodes and attach both adjacent deck images."""
    segments.sort(key=lambda value: value[0])
    node_values = [segments[0][0]] + [segment[1] for segment in segments]
    node_boxes: list[tuple[np.ndarray, np.ndarray]] = []
    pair_for_curve = pair if source_pair is None else source_pair
    curve_first = first if source_regions is None else source_regions[0]
    curve_second = second if source_regions is None else source_regions[1]
    for index, value in enumerate(node_values):
        reference = segments[0][2] if index == 0 else segments[index - 1][3]
        root_prepared = prepared if source_prepared is None else source_prepared
        root_box = _surface_branch_node_box(
            pair_for_curve,
            reference,
            2,
            value,
            policy,
            pair_prepared=root_prepared,
        )
        if root_box is None:
            unresolved_lower, unresolved_upper = (
                (source_lower, source_upper)
                if source_lower is not None and source_upper is not None
                else (reference - 1.0e-6, reference + 1.0e-6)
            )
            return None, (
                UnresolvedParameterRegion(
                    unresolved_lower, unresolved_upper, "resolution"
                ),
            )
        node_boxes.append(root_box)
    charts = list(segments)
    node_shifts = np.zeros((len(node_values), 2, 4), dtype=np.int32)
    source_patches = (curve_first.patch, curve_second.patch)
    for index, (root_lower, root_upper) in enumerate(node_boxes):
        endpoints = (
            (0, segments[index - 1][3]) if index > 0 else None,
            (1, segments[index][2]) if index < len(segments) else None,
        )
        for endpoint_data in endpoints:
            if endpoint_data is None:
                continue
            direction, endpoint = endpoint_data
            shifts = _periodic_endpoint_deck_shift(
                endpoint, root_lower, root_upper, source_patches
            )
            if shifts is None:
                unresolved_lower, unresolved_upper = (
                    (source_lower, source_upper)
                    if source_lower is not None and source_upper is not None
                    else (
                        np.concatenate((first_box[0], second_box[0])),
                        np.concatenate((first_box[1], second_box[1])),
                    )
                )
                return None, (
                    UnresolvedParameterRegion(
                        unresolved_lower, unresolved_upper, "continuation"
                    ),
                )
            node_shifts[index, direction] = shifts
    try:
        curve = IntersectionCurve(
            curve_first,
            curve_second,
            chart_axes=np.full((len(charts),), 2, dtype=np.int32),
            chart_start=np.stack([chart[2] for chart in charts]),
            chart_end=np.stack([chart[3] for chart in charts]),
            chart_lower=np.stack([chart[4] for chart in charts]),
            chart_upper=np.stack([chart[5] for chart in charts]),
            node_axes=np.full((len(node_values),), 2, dtype=np.int32),
            node_values=np.asarray(node_values),
            node_lower=np.stack([box[0] for box in node_boxes]),
            node_upper=np.stack([box[1] for box in node_boxes]),
            node_period_shifts=node_shifts,
            closed=True,
            start_kind="closed",
            end_kind="closed",
        )
    except ValueError:
        unresolved_lower, unresolved_upper = (
            (source_lower, source_upper)
            if source_lower is not None and source_upper is not None
            else (
                np.concatenate((first_box[0], second_box[0])),
                np.concatenate((first_box[1], second_box[1])),
            )
        )
        return None, (
            UnresolvedParameterRegion(unresolved_lower, unresolved_upper, "continuation"),
        )
    return curve, ()


def _orthogonal_equal_cylinder_singular(
    first: SurfaceRegion, second: SurfaceRegion, policy: ParametricIntersectionPolicy, /
) -> SurfaceIntersectionResult | None:
    a, b = first.patch, second.patch
    if not isinstance(a, CylinderPatch) or not isinstance(b, CylinderPatch):
        return None
    frame_a, frame_b = (
        _exact_unit_frame(a.first_axis, a.second_axis, a.axis),
        _exact_unit_frame(b.first_axis, b.second_axis, b.axis),
    )
    if frame_a is None or frame_b is None:
        return None
    _, _, axis_a = frame_a
    _, _, axis_b = frame_b
    if rational_dot(axis_a, axis_b) != 0:
        return None
    normal = (
        axis_a[1] * axis_b[2] - axis_a[2] * axis_b[1],
        axis_a[2] * axis_b[0] - axis_a[0] * axis_b[2],
        axis_a[0] * axis_b[1] - axis_a[1] * axis_b[0],
    )
    if rational_dot(normal, normal) != 1:
        return None
    radius_a, radius_b = (
        Fraction.from_float(float(a.radius)),
        Fraction.from_float(float(b.radius)),
    )
    if radius_a <= 0 or radius_a != radius_b:
        return None
    origin_delta = tuple(
        rational_vector(np.asarray(b.origin))[i]
        - rational_vector(np.asarray(a.origin))[i]
        for i in range(3)
    )
    delta_n, delta_a, delta_b = (
        rational_dot(origin_delta, normal),
        rational_dot(origin_delta, axis_a),
        rational_dot(origin_delta, axis_b),
    )
    if delta_n != 0:
        return None
    n = np.asarray(tuple(float(value) for value in normal), dtype=np.float64)
    origin = rational_vector(np.asarray(a.origin))
    axis = rational_vector(np.asarray(a.axis))
    frame_a1, frame_a2 = np.asarray(a.first_axis), np.asarray(a.second_axis)
    frame_b1, frame_b2 = np.asarray(b.first_axis), np.asarray(b.second_axis)
    events: list[ParametricIntersectionPoint] = []
    unresolved: list[UnresolvedParameterRegion] = []
    for sign in (-1, 1):
        exact = tuple(
            origin[i] + sign * radius_a * normal[i] + delta_a * axis[i] for i in range(3)
        )
        point = np.asarray(tuple(float(value) for value in exact), dtype=np.float64)
        radial = sign * float(radius_a) * n
        u1 = math.atan2(
            float(binary64_dot(radial, frame_a2)), float(binary64_dot(radial, frame_a1))
        )
        u2 = math.atan2(
            float(binary64_dot(radial, frame_b2)), float(binary64_dot(radial, frame_b1))
        )
        uv1 = _region_periodic_angle(u1, first, 0)
        uv2 = _region_periodic_angle(u2, second, 0)
        v1, v2 = float(delta_a), float(-delta_b)
        if uv1 is None or uv2 is None:
            continue
        if not (
            float(np.asarray(first.parameter_box[0, 1]))
            <= v1
            <= float(np.asarray(first.parameter_box[1, 1]))
            and float(np.asarray(second.parameter_box[0, 1]))
            <= v2
            <= float(np.asarray(second.parameter_box[1, 1]))
        ):
            continue
        parameters = np.asarray((uv1, v1, uv2, v2), dtype=np.float64)
        lower = np.asarray(
            (*np.asarray(first.parameter_box[0]), *np.asarray(second.parameter_box[0])),
            dtype=np.float64,
        )
        upper = np.asarray(
            (*np.asarray(first.parameter_box[1]), *np.asarray(second.parameter_box[1])),
            dtype=np.float64,
        )
        root_id = canonical_fingerprint(
            {
                "kind": "orthogonal-cylinder-singular-root",
                "first": first.identity_payload(),
                "second": second.identity_payload(),
                "point": tuple((value.numerator, value.denominator) for value in exact),
            }
        )
        events.append(
            ParametricIntersectionPoint(
                kind="singular_point",
                certificate="analytic-contact",
                parameters=parameters,
                parameter_lower=lower,
                parameter_upper=upper,
                point=point,
                point_exact=exact,
                gap_bound=0.0,
                condition_estimate=float("inf"),
                branch_count=4,
                root_id=root_id,
            )
        )
        radius = policy.relative_junction * np.maximum(upper - lower, 1.0)
        unresolved.append(
            UnresolvedParameterRegion(
                np.maximum(lower, parameters - radius),
                np.minimum(upper, parameters + radius),
                "singular",
            )
        )
    return (
        None
        if not events
        else SurfaceIntersectionResult(points=events, unresolved=unresolved)
    )


def _region_periodic_angle(
    value: float, region: SurfaceRegion, axis: int, /
) -> float | None:
    patch = region.patch
    symbol = patch.native_period_symbols()[axis]
    period = patch.periods[axis]
    lower = float(np.asarray(region.parameter_box[0, axis]))
    upper = float(np.asarray(region.parameter_box[1, axis]))
    if symbol == "two_pi" and period is not None and upper - lower == float(period):
        while value < lower:
            value += float(period)
        while value > upper:
            value -= float(period)
    return value if lower <= value <= upper else None


def _swap_intersection_curve_order(
    curve: IntersectionCurve, first: SurfaceRegion, second: SurfaceRegion, /
) -> IntersectionCurve:
    columns = np.asarray((2, 3, 0, 1), dtype=np.int64)
    axis_map = (2, 3, 0, 1)
    return IntersectionCurve(
        first,
        second,
        chart_axes=np.asarray(
            [axis_map[int(axis)] for axis in np.asarray(curve.chart_axes)], dtype=np.int32
        ),
        chart_start=np.asarray(curve.chart_start)[:, columns],
        chart_end=np.asarray(curve.chart_end)[:, columns],
        chart_lower=np.asarray(curve.chart_lower)[:, columns],
        chart_upper=np.asarray(curve.chart_upper)[:, columns],
        node_axes=np.asarray(
            [axis_map[int(axis)] for axis in np.asarray(curve.node_axes)], dtype=np.int32
        ),
        node_values=curve.node_values,
        node_lower=np.asarray(curve.node_lower)[:, columns],
        node_upper=np.asarray(curve.node_upper)[:, columns],
        node_period_shifts=np.asarray(curve.node_period_shifts)[:, :, columns],
        closed=curve.closed,
        start_kind=curve.start_kind,
        end_kind=curve.end_kind,
    )


def _orthogonal_cylinder_intersection(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
    *,
    source_regions: tuple[SurfaceRegion, SurfaceRegion] | None = None,
    source_slopes: tuple[Fraction, Fraction] | None = None,
) -> SurfaceIntersectionResult | None:
    if (source_regions is None) != (source_slopes is None):
        return None
    if not isinstance(first.patch, CylinderPatch) or not isinstance(
        second.patch, CylinderPatch
    ):
        return None
    singular = _orthogonal_equal_cylinder_singular(first, second, policy)
    if singular is not None:
        if source_regions is None:
            return singular
        return _unresolved_surface(source_regions[0], source_regions[1], "continuation")
    from ._intersection_curve import _prepare_pair

    pair_preparations: dict[
        tuple[int, int, int, int],
        tuple[
            SurfacePairSystem,
            tuple[SurfaceRegion, SurfaceRegion] | None,
            KrawczykEvaluator,
        ],
    ] = {}

    def prepare_pair(
        system: SurfacePairSystem,
        regions: tuple[SurfaceRegion, SurfaceRegion] | None,
        /,
    ) -> KrawczykEvaluator:
        first_region, second_region = (
            (0, 0) if regions is None else (id(regions[0]), id(regions[1]))
        )
        key = (
            id(system.first),
            id(system.second),
            first_region,
            second_region,
        )
        cached = pair_preparations.get(key)
        if cached is not None:
            cached_system, cached_regions, cached_prepared = cached
            if (
                cached_system.first is system.first
                and cached_system.second is system.second
                and (
                    (cached_regions is None and regions is None)
                    or (
                        cached_regions is not None
                        and regions is not None
                        and cached_regions[0] is regions[0]
                        and cached_regions[1] is regions[1]
                    )
                )
            ):
                return cached_prepared
        prepared = (
            _prepare_pair(system)
            if regions is None
            else _prepare_pair(system, source_regions=regions)
        )
        pair_preparations[key] = (system, regions, prepared)
        return prepared

    direct_curves = []
    direct_unresolved = []
    for sign in (-1, 1):
        curve, pending = _orthogonal_cylinder_branch(
            first,
            second,
            sign,
            policy,
            source_regions=source_regions,
            source_slopes=source_slopes,
            pair_preparation=prepare_pair,
        )
        if curve is not None:
            direct_curves.append(curve)
        direct_unresolved.extend(pending)
    if len(direct_curves) == 2 and not direct_unresolved:
        return SurfaceIntersectionResult(curves=direct_curves)
    reverse_curves = []
    reverse_unresolved = []
    reverse_regions = (
        None if source_regions is None else (source_regions[1], source_regions[0])
    )
    reverse_slopes = (
        None if source_slopes is None else (source_slopes[1], source_slopes[0])
    )
    for sign in (-1, 1):
        curve, pending = _orthogonal_cylinder_branch(
            second,
            first,
            sign,
            policy,
            source_regions=reverse_regions,
            source_slopes=reverse_slopes,
            pair_preparation=prepare_pair,
        )
        if curve is not None:
            reverse_curves.append(curve)
        reverse_unresolved.extend(pending)
    if len(reverse_curves) == 2 and not reverse_unresolved:
        source_first, source_second = (
            (first, second) if source_regions is None else source_regions
        )
        return SurfaceIntersectionResult(
            curves=tuple(
                _swap_intersection_curve_order(curve, source_first, source_second)
                for curve in reverse_curves
            )
        )
    unresolved_first, unresolved_second = (
        (first, second) if source_regions is None else source_regions
    )
    return _unresolved_surface(unresolved_first, unresolved_second, "continuation")


def _exact_cylinder_axis(
    region: SurfaceRegion, /
) -> (
    tuple[
        tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction], Fraction
    ]
    | None
):
    """Return the exact axis point, axis direction and radius of a circular cylinder."""
    patch = region.patch
    if not isinstance(patch, CylinderPatch):
        view = _revolution_cylinder_view(region)
        if view is None:
            return None
        patch = view[0].patch
        if not isinstance(patch, CylinderPatch):
            return None
    vectors = (
        patch.origin_exact,
        patch.axis_exact,
        patch.first_axis_exact,
        patch.second_axis_exact,
    )
    if any(
        vector is None
        or len(vector) != 3
        or not all(isinstance(value, Fraction) for value in vector)
        for vector in vectors
    ) or not isinstance(patch.radius_exact, Fraction):
        return None
    origin, axis, first_axis, second_axis = (
        cast(tuple[Fraction, Fraction, Fraction], vector) for vector in vectors
    )
    radius = patch.radius_exact
    # The section normal to the axis is a circle of the stated radius only for
    # an orthonormal radial frame orthogonal to the axis.
    if (
        radius <= 0
        or rational_dot(first_axis, first_axis) != 1
        or rational_dot(second_axis, second_axis) != 1
        or rational_dot(first_axis, second_axis) != 0
        or rational_dot(first_axis, axis) != 0
        or rational_dot(second_axis, axis) != 0
        or rational_dot(axis, axis) == 0
    ):
        return None
    return origin, axis, radius


def _parallel_cylinder_separation(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    """Prove two parallel circular cylinders disjoint from their exact axes.

    Parallel cylinders with axis distance ``d`` and radii ``r`` and ``s`` are
    disjoint exactly when ``d > r + s`` (separated) or ``d < |r - s|``
    (nested). Both comparisons are made on exact squared rationals, so the
    empty result is a proof for every parameter box of either cylinder.
    """
    del policy
    first_data = _exact_cylinder_axis(first)
    if first_data is None:
        return None
    second_data = _exact_cylinder_axis(second)
    if second_data is None:
        return None
    first_origin, axis, first_radius = first_data
    second_origin, second_axis, second_radius = second_data
    if any(rational_cross(axis, second_axis)):
        return None
    displacement = tuple(second_origin[index] - first_origin[index] for index in range(3))
    axial = rational_dot(displacement, axis) / rational_dot(axis, axis)
    radial = tuple(displacement[index] - axial * axis[index] for index in range(3))
    distance_squared = rational_dot(radial, radial)
    outer = (first_radius + second_radius) ** 2
    inner = (first_radius - second_radius) ** 2
    if distance_squared > outer or distance_squared < inner:
        return SurfaceIntersectionResult()
    return None


def _bound_cylinder_family_nodes(
    family: _OrthogonalCylinderFamily,
    branch_sign: int,
    layout: list[tuple[float, OrthogonalCylinderSeamCrossing | None]],
    node_references: list[float],
    node_values: np.ndarray,
    /,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]] | None:
    """Prove seam nodes and the closing deck image independently of chart assembly."""
    from ._intersection_curve import (
        orthogonal_cylinder_closing_root_bounds,
        orthogonal_cylinder_graph_bounds,
        orthogonal_cylinder_graph_point,
    )

    theta_axis = 2 * family.small_index
    node_lower: list[np.ndarray] = []
    node_upper: list[np.ndarray] = []
    node_points: list[np.ndarray] = []
    for node, (theta, crossing) in enumerate(layout):
        reference = node_references[node]
        point = orthogonal_cylinder_graph_point(family, theta, branch_sign, reference)
        theta_range = (
            (theta, theta)
            if crossing is None
            else (
                float(np.nextafter(np.nextafter(crossing.theta_lower, -np.inf), -np.inf)),
                float(np.nextafter(np.nextafter(crossing.theta_upper, np.inf), np.inf)),
            )
        )
        bounds = orthogonal_cylinder_graph_bounds(
            family, *theta_range, branch_sign, reference
        )
        if bounds is None or point is None:
            return None
        lower, upper = bounds[0].copy(), bounds[1].copy()
        if node == len(layout) - 1:
            closing = orthogonal_cylinder_closing_root_bounds(
                family, float(node_values[0]), branch_sign, reference
            )
            if closing is None:
                return None
            lower = np.minimum(lower, closing[0])
            upper = np.maximum(upper, closing[1])
        lower = np.minimum(np.nextafter(lower, -np.inf), point)
        upper = np.maximum(np.nextafter(upper, np.inf), point)
        if crossing is not None:
            lower[theta_axis], upper[theta_axis] = theta_range
        node_lower.append(lower)
        node_upper.append(upper)
        node_points.append(point)
    return node_lower, node_upper, node_points


def _cylinder_family_breakpoints(
    family: _OrthogonalCylinderFamily, theta_lower: float, theta_upper: float, /
) -> tuple[float, ...]:
    """Partition the closed form at normal/profile extrema and zero normal offset."""
    phase_n = math.atan2(
        float(family.small_normal_coefficients[1]),
        float(family.small_normal_coefficients[0]),
    )
    phase_a = math.atan2(
        float(family.small_large_axis_coefficients[1]),
        float(family.small_large_axis_coefficients[0]),
    )
    breakpoints = {theta_lower, theta_upper}

    def add_periodic(base: float, period: float, /) -> None:
        first_turn = math.floor((theta_lower - base) / period) - 1
        last_turn = math.ceil((theta_upper - base) / period) + 1
        for turn in range(first_turn, last_turn + 1):
            value = base + turn * period
            if theta_lower < value < theta_upper:
                breakpoints.add(value)

    add_periodic(phase_n, math.pi)
    add_periodic(phase_a, math.pi)
    if abs(family.delta_n) < family.small_radius:
        root_angle = math.acos(float(-family.delta_n / family.small_radius))
        for phase in (phase_n + root_angle, phase_n - root_angle):
            add_periodic(phase, math.tau)
    return tuple(sorted(breakpoints))


def _orthogonal_cylinder_family_intersection(
    family: _OrthogonalCylinderFamily, /
) -> SurfaceIntersectionResult:
    """Construct the exact two-loop analytic branch atlas for a cylinder family."""
    from ._intersection_curve import (
        IntersectionCurve,
        orthogonal_cylinder_graph_bounds,
        orthogonal_cylinder_seam_crossings,
    )

    regions = family.source_regions
    small_region = regions[family.small_index]
    small_box = np.asarray(small_region.parameter_box, dtype=np.float64)
    theta_lower, theta_upper = float(small_box[0, 0]), float(small_box[1, 0])
    ordered_breakpoints = _cylinder_family_breakpoints(family, theta_lower, theta_upper)
    if len(ordered_breakpoints) < 2:
        return _unresolved_surface(regions[0], regions[1], "continuation")

    large_angle_axis = 2 * family.large_index
    theta_axis = 2 * family.small_index
    source_patches = regions[0].patch, regions[1].patch
    large_box = np.asarray(regions[family.large_index].parameter_box, dtype=np.float64)
    large_lower, large_upper = float(large_box[0, 0]), float(large_box[1, 0])

    periods = np.asarray(
        tuple(
            0.0 if value is None else float(value)
            for value in (*source_patches[0].periods, *source_patches[1].periods)
        ),
        dtype=np.float64,
    )

    def sheet_reference(bounds: tuple[np.ndarray, np.ndarray], /) -> float:
        # The large angle is monotone on every chart: the breakpoints isolate
        # each extremum of the normal offset, and the large angle is monotone
        # in that offset on one branch. The chart midpoint therefore selects
        # the one authored large-source sheet that holds the whole chart.
        middle = 0.5 * float(bounds[0][large_angle_axis]) + 0.5 * float(
            bounds[1][large_angle_axis]
        )
        return middle - math.floor((middle - large_lower) / math.tau) * math.tau

    def meets_sheet(lower: np.ndarray, upper: np.ndarray, turn: int, /) -> bool:
        # A node seen through an exact deck turn must touch the authored large
        # sheet; otherwise its chart crosses a seam strictly inside.
        shift_lower, shift_upper = (
            period_scalar_bounds(PeriodOffset(Fraction(0), Fraction(turn)))
            if turn
            else (np.asarray(0.0), np.asarray(0.0))
        )
        return Fraction.from_float(float(lower[large_angle_axis])) + Fraction.from_float(
            float(shift_lower)
        ) <= Fraction.from_float(large_upper) and Fraction.from_float(
            float(upper[large_angle_axis])
        ) + Fraction.from_float(float(shift_upper)) >= Fraction.from_float(large_lower)

    curves = []
    for branch_sign in (-1, 1):
        crossings = orthogonal_cylinder_seam_crossings(family, branch_sign)
        if crossings is None:
            return _unresolved_surface(regions[0], regions[1], "continuation")
        start_on_seam = any(item.start for item in crossings)
        seam_crossings = tuple(item for item in crossings if not item.start)
        # A seam crossing becomes a node fixing the large angle at the exact
        # seam value; a float breakpoint that only represents the same closed
        # form is replaced by it.
        thetas = tuple(
            value
            for value in ordered_breakpoints
            if value in (theta_lower, theta_upper)
            or not any(
                item.theta_lower - 8.0 * math.ulp(value)
                <= value
                <= item.theta_upper + 8.0 * math.ulp(value)
                for item in seam_crossings
            )
        )
        layout: list[tuple[float, OrthogonalCylinderSeamCrossing | None]] = sorted(
            (
                *((value, None) for value in thetas),
                *(
                    (0.5 * item.theta_lower + 0.5 * item.theta_upper, item)
                    for item in seam_crossings
                ),
            ),
            key=lambda entry: entry[0],
        )
        chart_spans = tuple(
            (layout[index][0], layout[index + 1][0]) for index in range(len(layout) - 1)
        )
        chart_references = []
        for first, last in chart_spans:
            if not first < last:
                return _unresolved_surface(regions[0], regions[1], "continuation")
            bounds = orthogonal_cylinder_graph_bounds(
                family, first, last, branch_sign, 0.0
            )
            if bounds is None:
                return _unresolved_surface(regions[0], regions[1], "continuation")
            chart_references.append(sheet_reference(bounds))
        # Seam nodes take the sheet holding the exact seam value. Every other
        # node takes the sheet of the chart leaving it, and the closing node
        # that of the chart entering it. Seam crossings then appear as exact
        # per-node deck turns, and the closure turn of every source chart
        # follows from the start and closing nodes.
        node_references = [
            large_lower
            if crossing is not None or (node == 0 and start_on_seam)
            else chart_references[min(node, len(chart_spans) - 1)]
            for node, (_, crossing) in enumerate(layout)
        ]
        node_axes = np.asarray(
            [
                theta_axis if crossing is None else large_angle_axis
                for _, crossing in layout
            ],
            dtype=np.int32,
        )
        node_values = np.asarray(
            [theta if crossing is None else large_lower for theta, crossing in layout],
            dtype=np.float64,
        )
        nodes = _bound_cylinder_family_nodes(
            family, branch_sign, layout, node_references, node_values
        )
        if nodes is None:
            return _unresolved_surface(regions[0], regions[1], "continuation")
        node_lower, node_upper, node_points = nodes

        charts = []
        node_shifts = np.zeros((len(node_values), 2, 4), dtype=np.int32)
        for chart, (first, last) in enumerate(chart_spans):
            reference = chart_references[chart]
            bounds = orthogonal_cylinder_graph_bounds(
                family, first, last, branch_sign, reference
            )
            if bounds is None:
                return _unresolved_surface(regions[0], regions[1], "continuation")
            endpoints = []
            for node, direction in ((chart, 1), (chart + 1, 0)):
                turn = round((reference - node_references[node]) / math.tau)
                deck = np.zeros((4,), dtype=np.int32)
                deck[large_angle_axis] = turn
                point = node_points[node] + deck * periods
                shifts = _periodic_endpoint_deck_shift(
                    point, node_lower[node], node_upper[node], source_patches
                )
                if (
                    shifts is None
                    or np.any(shifts != deck)
                    or not meets_sheet(node_lower[node], node_upper[node], turn)
                ):
                    return _unresolved_surface(regions[0], regions[1], "continuation")
                node_shifts[node, direction] = shifts
                endpoints.append(point)
            start, end = endpoints
            lower = np.nextafter(np.minimum(bounds[0], np.minimum(start, end)), -np.inf)
            upper = np.nextafter(np.maximum(bounds[1], np.maximum(start, end)), np.inf)
            if np.any(lower >= upper):
                return _unresolved_surface(regions[0], regions[1], "continuation")
            charts.append((start, end, lower, upper))
        try:
            curve = IntersectionCurve(
                regions[0],
                regions[1],
                chart_axes=np.full((len(charts),), theta_axis, dtype=np.int32),
                chart_start=np.stack([item[0] for item in charts]),
                chart_end=np.stack([item[1] for item in charts]),
                chart_lower=np.stack([item[2] for item in charts]),
                chart_upper=np.stack([item[3] for item in charts]),
                node_axes=node_axes,
                node_values=node_values,
                node_lower=np.stack(node_lower),
                node_upper=np.stack(node_upper),
                node_period_shifts=node_shifts,
                closed=True,
                start_kind="closed",
                end_kind="closed",
            )
        except ValueError:
            return _unresolved_surface(regions[0], regions[1], "continuation")
        curves.append(curve)
    return SurfaceIntersectionResult(curves=curves)


def _revolution_cylinder_intersection(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    singular = _orthogonal_equal_cylinder_singular(first, second, policy)
    if singular is not None:
        return singular
    try:
        family = orthogonal_cylinder_family(first, second)
    except _DisjointOrthogonalCylinderFamily:
        return SurfaceIntersectionResult()
    except _SingularOrthogonalCylinderFamily:
        return _unresolved_surface(first, second, "singular")
    if family is not None:
        return _orthogonal_cylinder_family_intersection(family)
    first_view = _revolution_cylinder_view(first)
    second_view = _revolution_cylinder_view(second)
    if first_view is None or second_view is None:
        return None
    return _orthogonal_cylinder_intersection(
        first_view[0],
        second_view[0],
        policy,
        source_regions=(first, second),
        source_slopes=(first_view[1], second_view[1]),
    )


def _coaxial_radial_separation(first: object, second: object, /) -> bool:
    """Separate exact cylinder/torus supports by disjoint coaxial radial ranges.

    Cartesian boxes of concentric annuli overlap even when their surfaces
    cannot meet. This uses whole-support radial bounds, so it remains valid
    for every trim and does not infer separation from samples.
    """
    from ._patches import TorusPatch

    supports = []
    for patch in (first, second):
        if isinstance(patch, CylinderPatch):
            origin = patch.origin_exact
            lower = upper = patch.radius_exact
        elif isinstance(patch, TorusPatch):
            origin = patch.center_exact
            lower = max(Fraction(0), patch.major_radius_exact - patch.minor_radius_exact)
            upper = patch.major_radius_exact + patch.minor_radius_exact
        else:
            return False
        axis, radial, tangent = (
            patch.axis_exact,
            patch.first_axis_exact,
            patch.second_axis_exact,
        )
        if not all(
            isinstance(value, Fraction)
            for value in (*origin, *axis, *radial, *tangent, lower, upper)
        ):
            return False
        axis = cast(tuple[Fraction, ...], axis)
        radial = cast(tuple[Fraction, ...], radial)
        tangent = cast(tuple[Fraction, ...], tangent)
        if (
            rational_dot(axis, axis) != 1
            or rational_dot(radial, radial) != 1
            or rational_dot(tangent, tangent) != 1
            or rational_dot(axis, radial) != 0
            or rational_dot(axis, tangent) != 0
            or rational_dot(radial, tangent) != 0
        ):
            return False
        supports.append((origin, axis, lower, upper))
    origin, axis, lower, upper = supports[0]
    other_origin, other_axis, other_lower, other_upper = supports[1]
    if any(rational_cross(axis, other_axis)) or any(
        rational_cross(tuple(other_origin[i] - origin[i] for i in range(3)), axis)
    ):
        return False
    return upper < other_lower or other_upper < lower


__all__: list[str] = []
