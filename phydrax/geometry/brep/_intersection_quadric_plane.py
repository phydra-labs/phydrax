#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact and interval-certified plane and quadric-plane intersection kernels."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np

from ..._fingerprint import canonical_fingerprint
from ...discretization._exact_algebraic_geometry import (
    ExactScalar,
    RadicalElement,
    rational_coefficient,
)
from .._interval_enclosure import Interval
from .._rational import (
    rational_cross,
    rational_dot,
    rational_vector,
)
from ._intersection import (
    _angular_surface_branch,
    _exact_unit_frame,
    _exact_unit_frame_values,
    _plane_uv_affine,
    _plane_uv_affine_exact,
    _sphere_frame_valid,
    _sphere_region_parameters,
    _unresolved_surface,
    CoincidentParameterRegion,
    ParametricIntersectionPoint,
    ParametricIntersectionPolicy,
    SurfaceIntersectionResult,
    UnresolvedParameterRegion,
)
from ._intersection_curve import (
    IntersectionCurve,
    SurfacePairSystem,
    SurfaceRegion,
)
from ._intersection_kernel import krawczyk
from ._patches import (
    _combine_conic_parameter_roots,
    CircleCurve,
    ConicParameterRoot,
    CylinderPatch,
    EllipseCurve,
    PlaneCylinderSectionPCurve,
    PlanePatch,
    SpherePatch,
    TorusPatch,
)


def _coincident_planes(
    first: SurfaceRegion, second: SurfaceRegion, /
) -> CoincidentParameterRegion | Literal[False] | None:
    a, b = first.patch, second.patch
    if not isinstance(a, PlanePatch) or not isinstance(b, PlanePatch):
        raise TypeError("_coincident_planes requires two PlanePatch regions.")
    a1, a2 = (
        rational_vector(np.asarray(a.first_axis)),
        rational_vector(np.asarray(a.second_axis)),
    )
    b1, b2 = (
        rational_vector(np.asarray(b.first_axis)),
        rational_vector(np.asarray(b.second_axis)),
    )
    normal_a = (
        a1[1] * a2[2] - a1[2] * a2[1],
        a1[2] * a2[0] - a1[0] * a2[2],
        a1[0] * a2[1] - a1[1] * a2[0],
    )
    normal_b = (
        b1[1] * b2[2] - b1[2] * b2[1],
        b1[2] * b2[0] - b1[0] * b2[2],
        b1[0] * b2[1] - b1[1] * b2[0],
    )
    if all(value == 0 for value in normal_a) or all(value == 0 for value in normal_b):
        return None
    if any(
        normal_a[i] * normal_b[j] != normal_a[j] * normal_b[i]
        for i in range(3)
        for j in range(3)
    ):
        return None
    origin_a = rational_vector(np.asarray(a.origin))
    origin_b = rational_vector(np.asarray(b.origin))
    origin_delta = tuple(
        first_val - second_val
        for first_val, second_val in zip(origin_a, origin_b, strict=True)
    )
    if rational_dot(normal_b, origin_delta) != 0:
        return None
    g00, g01, g11 = rational_dot(b1, b1), rational_dot(b1, b2), rational_dot(b2, b2)
    determinant = g00 * g11 - g01 * g01
    if determinant == 0:
        return None
    matrix = []
    for axis in (a1, a2):
        rhs0, rhs1 = rational_dot(b1, axis), rational_dot(b2, axis)
        matrix.append(
            (
                (g11 * rhs0 - g01 * rhs1) / determinant,
                (g00 * rhs1 - g01 * rhs0) / determinant,
            )
        )
    matrix = [(matrix[0][0], matrix[1][0]), (matrix[0][1], matrix[1][1])]
    offset_rhs0 = rational_dot(b1, origin_delta)
    offset_rhs1 = rational_dot(b2, origin_delta)
    offset = (
        (g11 * offset_rhs0 - g01 * offset_rhs1) / determinant,
        (g00 * offset_rhs1 - g01 * offset_rhs0) / determinant,
    )
    lower = tuple(
        Fraction.from_float(float(value)) for value in np.asarray(first.parameter_box[0])
    )
    upper = tuple(
        Fraction.from_float(float(value)) for value in np.asarray(first.parameter_box[1])
    )
    second_lower = tuple(
        Fraction.from_float(float(value)) for value in np.asarray(second.parameter_box[0])
    )
    second_upper = tuple(
        Fraction.from_float(float(value)) for value in np.asarray(second.parameter_box[1])
    )
    polygon = [
        (lower[0], lower[1]),
        (upper[0], lower[1]),
        (upper[0], upper[1]),
        (lower[0], upper[1]),
    ]

    for axis in range(2):
        row = matrix[axis]

        # Keep the affine source image inside the second trim rectangle.
        def signed_value(point: tuple[Fraction, Fraction]) -> Fraction:
            return row[0] * point[0] + row[1] * point[1] + offset[axis]

        for bound, above in ((second_lower[axis], True), (second_upper[axis], False)):
            if not polygon:
                break
            result: list[tuple[Fraction, Fraction]] = []
            previous = polygon[-1]
            previous_raw = signed_value(previous) - bound
            previous_value = previous_raw if above else -previous_raw
            for current in polygon:
                current_raw = signed_value(current) - bound
                current_value = current_raw if above else -current_raw
                previous_inside, current_inside = previous_value >= 0, current_value >= 0
                if previous_inside != current_inside:
                    fraction = previous_value / (previous_value - current_value)
                    result.append(
                        (
                            previous[0] + fraction * (current[0] - previous[0]),
                            previous[1] + fraction * (current[1] - previous[1]),
                        )
                    )
                if current_inside:
                    result.append(current)
                previous, previous_value = current, current_value
            polygon = result
    if not polygon:
        return False
    first_box = tuple(
        (min(point[axis] for point in polygon), max(point[axis] for point in polygon))
        for axis in range(2)
    )
    second_points = [
        tuple(
            matrix[axis][0] * point[0] + matrix[axis][1] * point[1] + offset[axis]
            for axis in range(2)
        )
        for point in polygon
    ]
    second_box = tuple(
        (
            min(point[axis] for point in second_points),
            max(point[axis] for point in second_points),
        )
        for axis in range(2)
    )
    corners = {
        (first_box[0][0], first_box[1][0]),
        (first_box[0][1], first_box[1][0]),
        (first_box[0][1], first_box[1][1]),
        (first_box[0][0], first_box[1][1]),
    }
    full_rectangle = len(polygon) == 4 and set(polygon) == corners
    cell_lower = np.asarray(
        [
            tuple(float(value[0]) for value in first_box)
            + tuple(float(value[0]) for value in second_box)
        ]
    )
    cell_upper = np.asarray(
        [
            tuple(float(value[1]) for value in first_box)
            + tuple(float(value[1]) for value in second_box)
        ]
    )
    return CoincidentParameterRegion(
        cell_lower=cell_lower,
        cell_upper=cell_upper,
        partial=np.asarray([not full_rectangle]),
        distance_bound=0.0,
    )


def _plane_sphere_contact(
    first: SurfaceRegion, second: SurfaceRegion, policy: ParametricIntersectionPolicy
) -> ParametricIntersectionPoint | None:
    if isinstance(first.patch, PlanePatch) and isinstance(second.patch, SpherePatch):
        plane, sphere, plane_region, sphere_region = (
            first.patch,
            second.patch,
            first,
            second,
        )
        plane_first = True
    elif isinstance(first.patch, SpherePatch) and isinstance(second.patch, PlanePatch):
        plane, sphere, plane_region, sphere_region = (
            second.patch,
            first.patch,
            second,
            first,
        )
        plane_first = False
    else:
        return None
    if not _sphere_frame_valid(sphere):
        return None
    u, v = (
        rational_vector(np.asarray(plane.first_axis)),
        rational_vector(np.asarray(plane.second_axis)),
    )
    normal = (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )
    norm_squared = rational_dot(normal, normal)
    if norm_squared == 0:
        return None
    center = rational_vector(np.asarray(sphere.center))
    origin = rational_vector(np.asarray(plane.origin))
    radius = Fraction.from_float(float(sphere.radius))
    signed = rational_dot(tuple(center[i] - origin[i] for i in range(3)), normal)
    if signed * signed != radius * radius * norm_squared:
        return None
    exact = tuple(center[i] - signed * normal[i] / norm_squared for i in range(3))
    delta = tuple(exact[i] - origin[i] for i in range(3))
    g00, g01, g11 = rational_dot(u, u), rational_dot(u, v), rational_dot(v, v)
    determinant = g00 * g11 - g01 * g01
    if determinant == 0:
        return None
    rhs0, rhs1 = rational_dot(u, delta), rational_dot(v, delta)
    uv = (
        (g11 * rhs0 - g01 * rhs1) / determinant,
        (g00 * rhs1 - g01 * rhs0) / determinant,
    )
    plane_lower = tuple(
        Fraction.from_float(float(value))
        for value in np.asarray(plane_region.parameter_box[0])
    )
    plane_upper = tuple(
        Fraction.from_float(float(value))
        for value in np.asarray(plane_region.parameter_box[1])
    )
    if any(uv[i] < plane_lower[i] or uv[i] > plane_upper[i] for i in range(2)):
        return None
    point = np.asarray(tuple(float(value) for value in exact), dtype=np.float64)
    sphere_uv = _sphere_region_parameters(sphere, exact, sphere_region)
    if sphere_uv is None:
        return None
    params = np.asarray(
        (*uv, *sphere_uv) if plane_first else (*sphere_uv, *uv), dtype=np.float64
    )
    first_lower, second_lower = (
        np.asarray(first.parameter_box[0]),
        np.asarray(second.parameter_box[0]),
    )
    first_upper, second_upper = (
        np.asarray(first.parameter_box[1]),
        np.asarray(second.parameter_box[1]),
    )
    lower = np.asarray((*first_lower, *second_lower), dtype=np.float64)
    upper = np.asarray((*first_upper, *second_upper), dtype=np.float64)
    root_id = canonical_fingerprint(
        {
            "kind": "plane-sphere-exact-tangency",
            "first": first.identity_payload(),
            "second": second.identity_payload(),
            "point": tuple((value.numerator, value.denominator) for value in exact),
        }
    )
    return ParametricIntersectionPoint(
        kind="tangent_point",
        certificate="analytic-contact",
        parameters=params,
        parameter_lower=lower,
        parameter_upper=upper,
        point=point,
        point_exact=exact,
        gap_bound=0.0,
        condition_estimate=float("inf"),
        branch_count=0,
        root_id=root_id,
    )


def _certify_plane_plane_line(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    first_bounds: np.ndarray,
    second_bounds: np.ndarray,
    map_a: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]],
    map_b: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]],
    coupled: Callable[[Fraction], tuple[Fraction, ...]],
    world: Callable[[Fraction], tuple[Fraction, ...]],
    t_lower: Fraction,
    t_upper: Fraction,
    /,
) -> SurfaceIntersectionResult:
    """Certify the clipped affine trace, its isolated nodes and boundary roots."""
    from ._intersection_curve import _NodeSystem, _PreparedNode, _PreparedPair

    a, b = first.patch, second.patch

    domain_width = np.concatenate(
        (first_bounds[1] - first_bounds[0], second_bounds[1] - second_bounds[0])
    )
    slopes = tuple(float(value) for value in (*map_a[1], *map_b[1]))
    axis = int(
        np.argmax(
            np.abs(np.asarray(slopes))
            / np.maximum(domain_width, np.finfo(np.float64).tiny)
        )
    )
    if slopes[axis] == 0.0:
        return _unresolved_surface(first, second, "continuation")
    pair = SurfacePairSystem(a, b)
    prepared = _PreparedPair(pair)
    pending = [(t_lower, t_upper)]
    segments = []
    unresolved = []
    while pending:
        low_t, high_t = pending.pop()
        ql, qh = coupled(low_t), coupled(high_t)
        qlf, qhf = (
            np.asarray(tuple(float(value) for value in ql)),
            np.asarray(tuple(float(value) for value in qh)),
        )
        chart_low, chart_high = np.minimum(qlf, qhf), np.maximum(qlf, qhf)
        free = np.asarray([index for index in range(4) if index != axis], dtype=np.int64)
        pad = (
            128
            * np.finfo(np.float64).eps
            * (1 + np.maximum(np.abs(chart_low[free]), np.abs(chart_high[free])))
        )
        chart_low[free] -= pad
        chart_high[free] += pad
        chart_low[axis], chart_high[axis] = (
            min(qlf[axis], qhf[axis]),
            max(qlf[axis], qhf[axis]),
        )
        witness = krawczyk(
            prepared, chart_low[None], chart_high[None], parameter_axis=axis
        )
        if bool(witness.certified[0]):
            segments.append((low_t, high_t, qlf, qhf, chart_low, chart_high))
            continue
        middle = low_t + (high_t - low_t) / 2
        threshold = Fraction.from_float(
            policy.relative_resolution * max(1.0, float(high_t - low_t))
        )
        if high_t - low_t <= threshold or not low_t < middle < high_t:
            unresolved.append(
                UnresolvedParameterRegion(chart_low, chart_high, "resolution")
            )
            continue
        pending.append((middle, high_t))
        pending.append((low_t, middle))
    if unresolved:
        return SurfaceIntersectionResult(unresolved=unresolved)
    segments.sort(key=lambda value: value[0])
    node_ts = [segments[0][0]] + [segment[1] for segment in segments]
    node_values = np.asarray([float(coupled(value)[axis]) for value in node_ts])
    node_boxes = []
    for value, q_exact in zip(node_ts, (coupled(t) for t in node_ts), strict=True):
        q = np.asarray(tuple(float(component) for component in q_exact))
        system = _NodeSystem(pair, axis, float(q[axis]))
        isolated = _PreparedNode(system)
        radius = 128 * np.finfo(np.float64).eps * (1 + float(np.max(np.abs(q))))
        upper_radius = policy.relative_probe * (1 + float(np.max(np.abs(q))))
        root_box = None
        while radius <= upper_radius:
            low, high = q - radius, q + radius
            proof = krawczyk(isolated, low[None], high[None])
            if bool(proof.certified[0]):
                root_box = (low, high)
                break
            radius *= 2.0
        if root_box is None:
            return _unresolved_surface(first, second, "resolution")
        node_boxes.append(root_box)
    charts = segments
    curve = IntersectionCurve(
        first,
        second,
        chart_axes=np.full((len(charts),), axis, dtype=np.int32),
        chart_start=np.stack([item[2] for item in charts]),
        chart_end=np.stack([item[3] for item in charts]),
        chart_lower=np.stack([item[4] for item in charts]),
        chart_upper=np.stack([item[5] for item in charts]),
        node_axes=np.full((len(node_ts),), axis, dtype=np.int32),
        node_values=node_values,
        node_lower=np.stack([item[0] for item in node_boxes]),
        node_upper=np.stack([item[1] for item in node_boxes]),
        node_period_shifts=np.zeros((len(node_ts), 2, 4), dtype=np.int32),
        closed=False,
        start_kind="boundary",
        end_kind="boundary",
    )
    events = []
    for t, box in ((node_ts[0], node_boxes[0]), (node_ts[-1], node_boxes[-1])):
        params = coupled(t)
        point_exact = world(t)
        parameters = np.asarray(tuple(float(value) for value in params))
        point = np.asarray(tuple(float(value) for value in point_exact))
        root_id = canonical_fingerprint(
            {
                "kind": "plane-plane-boundary-root",
                "first": first.identity_payload(),
                "second": second.identity_payload(),
                "parameters": tuple((v.numerator, v.denominator) for v in params),
            }
        )
        events.append(
            ParametricIntersectionPoint(
                kind="crossing",
                certificate="analytic-contact",
                parameters=parameters,
                parameter_lower=box[0],
                parameter_upper=box[1],
                point=point,
                point_exact=point_exact,
                gap_bound=0.0,
                condition_estimate=1.0,
                root_id=root_id,
            )
        )
    return SurfaceIntersectionResult(curves=(curve,), points=events)


def _plane_plane_intersection(
    first: SurfaceRegion, second: SurfaceRegion, policy: ParametricIntersectionPolicy, /
) -> SurfaceIntersectionResult | None:
    from ...linalg._exact import solve_exact

    a, b = first.patch, second.patch
    if not isinstance(a, PlanePatch) or not isinstance(b, PlanePatch):
        return None
    a1, a2 = (
        rational_vector(np.asarray(a.first_axis)),
        rational_vector(np.asarray(a.second_axis)),
    )
    b1, b2 = (
        rational_vector(np.asarray(b.first_axis)),
        rational_vector(np.asarray(b.second_axis)),
    )
    normal_a = (
        a1[1] * a2[2] - a1[2] * a2[1],
        a1[2] * a2[0] - a1[0] * a2[2],
        a1[0] * a2[1] - a1[1] * a2[0],
    )
    normal_b = (
        b1[1] * b2[2] - b1[2] * b2[1],
        b1[2] * b2[0] - b1[0] * b2[2],
        b1[0] * b2[1] - b1[1] * b2[0],
    )
    if all(value == 0 for value in normal_a) or all(value == 0 for value in normal_b):
        return _unresolved_surface(first, second, "singular")
    direction = (
        normal_a[1] * normal_b[2] - normal_a[2] * normal_b[1],
        normal_a[2] * normal_b[0] - normal_a[0] * normal_b[2],
        normal_a[0] * normal_b[1] - normal_a[1] * normal_b[0],
    )
    origin_a, origin_b = (
        rational_vector(np.asarray(a.origin)),
        rational_vector(np.asarray(b.origin)),
    )
    if all(value == 0 for value in direction):
        origin_delta = tuple(
            first_val - second_val
            for first_val, second_val in zip(origin_a, origin_b, strict=True)
        )
        if rational_dot(normal_b, origin_delta) != 0:
            return SurfaceIntersectionResult()
        return None
    rhs = (
        rational_dot(normal_a, origin_a),
        rational_dot(normal_b, origin_b),
        Fraction(0),
    )
    try:
        point0 = tuple(
            row[0]
            for row in solve_exact(
                (normal_a, normal_b, direction), tuple((value,) for value in rhs)
            )
        )
    except ValueError:
        return None
    map_a = _plane_uv_affine(a, point0, direction)
    map_b = _plane_uv_affine(b, point0, direction)
    if map_a is None or map_b is None:
        return None
    map_a_source: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]] = map_a
    map_b_source: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]] = map_b
    first_bounds = np.asarray(first.parameter_box)
    second_bounds = np.asarray(second.parameter_box)
    interval: tuple[Fraction | None, Fraction | None] = (None, None)
    for mapping, box in ((map_a, first_bounds), (map_b, second_bounds)):
        offset, slope = mapping
        for axis in range(2):
            low, high = (
                Fraction.from_float(float(box[0, axis])),
                Fraction.from_float(float(box[1, axis])),
            )
            value, rate = offset[axis], slope[axis]
            if rate == 0:
                if not low <= value <= high:
                    return SurfaceIntersectionResult()
                continue
            ta, tb = (low - value) / rate, (high - value) / rate
            local_low, local_high = min(ta, tb), max(ta, tb)
            interval = (
                local_low if interval[0] is None else max(interval[0], local_low),
                local_high if interval[1] is None else min(interval[1], local_high),
            )
            if (
                interval[0] is not None
                and interval[1] is not None
                and interval[0] > interval[1]
            ):
                return SurfaceIntersectionResult()
    t_lower, t_upper = interval
    if t_lower is None or t_upper is None:
        return _unresolved_surface(first, second, "continuation")

    def coupled(t: Fraction, /) -> tuple[Fraction, ...]:
        uv_a = tuple(
            map_a_source[0][axis] + t * map_a_source[1][axis] for axis in range(2)
        )
        uv_b = tuple(
            map_b_source[0][axis] + t * map_b_source[1][axis] for axis in range(2)
        )
        return (*uv_a, *uv_b)

    def world(t: Fraction, /) -> tuple[Fraction, ...]:
        return tuple(point0[i] + t * direction[i] for i in range(3))

    if t_lower == t_upper:
        params = coupled(t_lower)
        point_exact = world(t_lower)
        parameters = np.asarray(tuple(float(value) for value in params))
        point = np.asarray(tuple(float(value) for value in point_exact))
        root_id = canonical_fingerprint(
            {
                "kind": "plane-plane-boundary-root",
                "first": first.identity_payload(),
                "second": second.identity_payload(),
                "parameters": tuple((v.numerator, v.denominator) for v in params),
            }
        )
        event = ParametricIntersectionPoint(
            kind="crossing",
            certificate="analytic-contact",
            parameters=parameters,
            parameter_lower=parameters,
            parameter_upper=parameters,
            point=point,
            point_exact=point_exact,
            gap_bound=0.0,
            condition_estimate=1.0,
            root_id=root_id,
        )
        return SurfaceIntersectionResult(points=(event,))

    return _certify_plane_plane_line(
        first,
        second,
        policy,
        first_bounds,
        second_bounds,
        map_a,
        map_b,
        coupled,
        world,
        t_lower,
        t_upper,
    )


def _certify_sphere_latitude_branch(
    first: SurfaceRegion,
    second: SurfaceRegion,
    sphere_region: SurfaceRegion,
    plane_first: bool,
    policy: ParametricIntersectionPolicy,
    theta_lower: float,
    theta_upper: float,
    height: Fraction,
    radius: Fraction,
    radius_interval: tuple[np.ndarray, np.ndarray],
    uv_center: tuple[Fraction, Fraction],
    uv_cosine: tuple[Fraction, Fraction],
    uv_sine: tuple[Fraction, Fraction],
    /,
) -> SurfaceIntersectionResult:
    """Enclose and certify a fixed latitude after complete planar trim admission."""
    from .._interval_enclosure import (
        interval_add,
        interval_cos,
        interval_multiply,
        interval_sin,
    )
    from .._rational import fraction_down, fraction_up

    latitude = math.asin(float(height / radius))
    latitude_domain = np.asarray(sphere_region.parameter_box, dtype=np.float64)[:, 1]
    chart_axis = 2 if plane_first else 0
    radius_midpoint = 0.5 * radius_interval[0] + 0.5 * radius_interval[1]

    def coupled(angle: float, /) -> np.ndarray:
        cosine, sine = math.cos(angle), math.sin(angle)
        plane_uv = tuple(
            float(uv_center[index])
            + radius_midpoint
            * (float(uv_cosine[index]) * cosine + float(uv_sine[index]) * sine)
            for index in range(2)
        )
        sphere_uv = (angle, latitude)
        return np.asarray(
            (*plane_uv, *sphere_uv) if plane_first else (*sphere_uv, *plane_uv),
            dtype=np.float64,
        )

    def chart_box(
        lower_angle: float,
        upper_angle: float,
        lower_latitude: float,
        upper_latitude: float,
        /,
    ) -> tuple[np.ndarray, np.ndarray]:
        cosine = interval_cos((np.asarray(lower_angle), np.asarray(upper_angle)))
        sine = interval_sin((np.asarray(lower_angle), np.asarray(upper_angle)))
        plane_lower = np.empty((2,), dtype=np.float64)
        plane_upper = np.empty((2,), dtype=np.float64)
        for index in range(2):
            center_bounds = (
                np.asarray(fraction_down(uv_center[index])),
                np.asarray(fraction_up(uv_center[index])),
            )
            cosine_term = interval_multiply(
                (
                    np.asarray(fraction_down(uv_cosine[index])),
                    np.asarray(fraction_up(uv_cosine[index])),
                ),
                interval_multiply(radius_interval, cosine),
            )
            sine_term = interval_multiply(
                (
                    np.asarray(fraction_down(uv_sine[index])),
                    np.asarray(fraction_up(uv_sine[index])),
                ),
                interval_multiply(radius_interval, sine),
            )
            bounds = interval_add(interval_add(center_bounds, cosine_term), sine_term)
            plane_lower[index], plane_upper[index] = float(bounds[0]), float(bounds[1])
        if plane_first:
            lower = np.asarray(
                (*plane_lower, lower_angle, lower_latitude), dtype=np.float64
            )
            upper = np.asarray(
                (*plane_upper, upper_angle, upper_latitude), dtype=np.float64
            )
        else:
            lower = np.asarray(
                (lower_angle, lower_latitude, *plane_lower), dtype=np.float64
            )
            upper = np.asarray(
                (upper_angle, upper_latitude, *plane_upper), dtype=np.float64
            )
        return lower, upper

    def build_curve(
        lower_latitude: float, upper_latitude: float, /
    ) -> IntersectionCurve | None:
        if not lower_latitude <= latitude <= upper_latitude:
            return None
        return _angular_surface_branch(
            first,
            second,
            chart_axis,
            theta_lower,
            theta_upper,
            policy,
            coupled,
            lambda lower, upper: chart_box(lower, upper, lower_latitude, upper_latitude),
        )

    initial_pad = max(
        policy.relative_resolution * max(1.0, abs(latitude)),
        64.0 * np.finfo(np.float64).eps * max(1.0, abs(latitude)),
    )
    maximum_pad = max(
        abs(latitude - float(latitude_domain[0])),
        abs(float(latitude_domain[1]) - latitude),
    )
    pad = initial_pad
    while True:
        lower_latitude = max(float(latitude_domain[0]), latitude - pad)
        upper_latitude = min(float(latitude_domain[1]), latitude + pad)
        curve = build_curve(lower_latitude, upper_latitude)
        if curve is not None:
            return SurfaceIntersectionResult(curves=(curve,))
        if pad >= maximum_pad:
            return _unresolved_surface(first, second, "resolution")
        next_pad = min(2.0 * pad, maximum_pad)
        if next_pad <= pad:
            return _unresolved_surface(first, second, "resolution")
        pad = next_pad


def _parallel_plane_sphere_circle(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    """Certify a complete regular circle when a plane is normal to a sphere axis."""
    if isinstance(first.patch, PlanePatch) and isinstance(second.patch, SpherePatch):
        plane, sphere, plane_region, sphere_region = (
            first.patch,
            second.patch,
            first,
            second,
        )
        plane_first = True
    elif isinstance(first.patch, SpherePatch) and isinstance(second.patch, PlanePatch):
        plane, sphere, plane_region, sphere_region = (
            second.patch,
            first.patch,
            second,
            first,
        )
        plane_first = False
    else:
        return None
    if not _sphere_frame_valid(sphere):
        return None

    from .._interval_enclosure import interval_add
    from .._rational import fraction_down, fraction_up
    from ._exact import square_root_interval

    plane_first_axis = rational_vector(np.asarray(plane.first_axis))
    plane_second_axis = rational_vector(np.asarray(plane.second_axis))
    plane_normal = (
        plane_first_axis[1] * plane_second_axis[2]
        - plane_first_axis[2] * plane_second_axis[1],
        plane_first_axis[2] * plane_second_axis[0]
        - plane_first_axis[0] * plane_second_axis[2],
        plane_first_axis[0] * plane_second_axis[1]
        - plane_first_axis[1] * plane_second_axis[0],
    )
    sphere_axis = rational_vector(np.asarray(sphere.axis))
    if all(value == 0 for value in plane_normal) or any(
        plane_normal[i] * sphere_axis[j] != plane_normal[j] * sphere_axis[i]
        for i in range(3)
        for j in range(3)
    ):
        return None
    sphere_center = rational_vector(np.asarray(sphere.center))
    plane_origin = rational_vector(np.asarray(plane.origin))
    height = rational_dot(
        tuple(plane_origin[i] - sphere_center[i] for i in range(3)), sphere_axis
    )
    radius = Fraction.from_float(float(sphere.radius))
    if radius <= 0:
        return None
    squared_radius = radius * radius - height * height
    if squared_radius < 0:
        return SurfaceIntersectionResult()
    if squared_radius == 0:
        contact = _plane_sphere_contact(first, second, policy)
        return (
            SurfaceIntersectionResult(points=(contact,))
            if contact is not None
            else SurfaceIntersectionResult()
        )

    theta_lower, theta_upper = (
        float(value) for value in np.asarray(sphere_region.parameter_box)[:, 0]
    )
    period = sphere.periods[0]
    if (
        sphere.native_period_symbols()[0] != "two_pi"
        or period is None
        or Fraction.from_float(theta_upper) - Fraction.from_float(theta_lower)
        != Fraction.from_float(float(period))
    ):
        return _unresolved_surface(first, second, "continuation")

    circle_center = tuple(sphere_center[i] + height * sphere_axis[i] for i in range(3))
    first_map = _plane_uv_affine(
        plane, circle_center, rational_vector(np.asarray(sphere.first_axis))
    )
    second_map = _plane_uv_affine(
        plane, circle_center, rational_vector(np.asarray(sphere.second_axis))
    )
    if first_map is None or second_map is None:
        return None
    uv_center, uv_cosine = first_map
    _, uv_sine = second_map
    radius_lower, radius_upper = square_root_interval(squared_radius)
    radius_interval = np.asarray(radius_lower), np.asarray(radius_upper)
    plane_box = np.asarray(plane_region.parameter_box, dtype=np.float64)
    for axis in range(2):
        amplitude_squared = squared_radius * (
            uv_cosine[axis] * uv_cosine[axis] + uv_sine[axis] * uv_sine[axis]
        )
        amplitude_lower, amplitude_upper = square_root_interval(amplitude_squared)
        center_bounds = (
            np.asarray(fraction_down(uv_center[axis])),
            np.asarray(fraction_up(uv_center[axis])),
        )
        lower_bounds = interval_add(
            center_bounds,
            (np.asarray(-amplitude_upper), np.asarray(-amplitude_lower)),
        )
        upper_bounds = interval_add(
            center_bounds,
            (np.asarray(amplitude_lower), np.asarray(amplitude_upper)),
        )
        lower_value, upper_value = float(lower_bounds[0]), float(upper_bounds[1])
        if upper_value < plane_box[0, axis] or lower_value > plane_box[1, axis]:
            return SurfaceIntersectionResult()
        if lower_value < plane_box[0, axis] or upper_value > plane_box[1, axis]:
            return _unresolved_surface(first, second, "continuation")

    return _certify_sphere_latitude_branch(
        first,
        second,
        sphere_region,
        plane_first,
        policy,
        theta_lower,
        theta_upper,
        height,
        radius,
        radius_interval,
        uv_center,
        uv_cosine,
        uv_sine,
    )


@dataclass(frozen=True, slots=True, eq=False)
class _PlaneCylinderAngularData:
    first: SurfaceRegion
    second: SurfaceRegion
    plane: PlanePatch
    cylinder: CylinderPatch
    plane_region: SurfaceRegion
    cylinder_region: SurfaceRegion
    plane_first: bool
    cylinder_origin: tuple[ExactScalar, ExactScalar, ExactScalar]
    cylinder_axis: tuple[ExactScalar, ExactScalar, ExactScalar]
    radial_first: tuple[ExactScalar, ExactScalar, ExactScalar]
    radial_second: tuple[ExactScalar, ExactScalar, ExactScalar]
    height_center: ExactScalar
    height_cosine: ExactScalar
    height_sine: ExactScalar
    uv_center: tuple[ExactScalar, ExactScalar]
    uv_cosine: tuple[ExactScalar, ExactScalar]
    uv_sine: tuple[ExactScalar, ExactScalar]
    theta_lower: float
    theta_upper: float
    closed: bool


def _prepare_plane_cylinder_angular_data(
    first: SurfaceRegion, second: SurfaceRegion, /
) -> _PlaneCylinderAngularData | None:
    if isinstance(first.patch, PlanePatch) and isinstance(second.patch, CylinderPatch):
        plane, cylinder, plane_region, cylinder_region = (
            first.patch,
            second.patch,
            first,
            second,
        )
        plane_first = True
    elif isinstance(first.patch, CylinderPatch) and isinstance(second.patch, PlanePatch):
        plane, cylinder, plane_region, cylinder_region = (
            second.patch,
            first.patch,
            second,
            first,
        )
        plane_first = False
    else:
        return None

    frame = _exact_unit_frame_values(
        cylinder.first_axis_exact,
        cylinder.second_axis_exact,
        rational_cross(cylinder.first_axis_exact, cylinder.second_axis_exact),
    )
    if frame is None:
        return None
    radial_first, radial_second, _ = frame
    # The cylinder axis is an authored parameter rate, not necessarily a unit
    # direction. Keep that rate in the coupled height and spatial lift.
    cylinder_axis = (
        cylinder.axis_exact[0],
        cylinder.axis_exact[1],
        cylinder.axis_exact[2],
    )
    plane_first_axis = rational_vector(np.asarray(plane.first_axis))
    plane_second_axis = rational_vector(np.asarray(plane.second_axis))
    plane_normal = (
        plane_first_axis[1] * plane_second_axis[2]
        - plane_first_axis[2] * plane_second_axis[1],
        plane_first_axis[2] * plane_second_axis[0]
        - plane_first_axis[0] * plane_second_axis[2],
        plane_first_axis[0] * plane_second_axis[1]
        - plane_first_axis[1] * plane_second_axis[0],
    )

    def exact_dot(
        left: tuple[ExactScalar, ...], right: tuple[ExactScalar, ...], /
    ) -> ExactScalar:
        return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))

    if (
        all(value == 0 for value in cylinder_axis)
        or exact_dot(radial_first, cylinder_axis) != 0
        or exact_dot(radial_second, cylinder_axis) != 0
    ):
        return None

    denominator = exact_dot(plane_normal, cylinder_axis)
    radius = cylinder.radius_exact
    if denominator == 0 or radius <= 0:
        return None
    cylinder_origin = (
        cylinder.origin_exact[0],
        cylinder.origin_exact[1],
        cylinder.origin_exact[2],
    )
    plane_origin = rational_vector(np.asarray(plane.origin))
    height_center = (
        exact_dot(
            plane_normal,
            tuple(plane_origin[index] - cylinder_origin[index] for index in range(3)),
        )
        / denominator
    )
    height_cosine = -radius * exact_dot(plane_normal, radial_first) / denominator
    height_sine = -radius * exact_dot(plane_normal, radial_second) / denominator
    world_center = tuple(
        cylinder_origin[index] + height_center * cylinder_axis[index]
        for index in range(3)
    )
    world_cosine = tuple(
        radius * radial_first[index] + height_cosine * cylinder_axis[index]
        for index in range(3)
    )
    world_sine = tuple(
        radius * radial_second[index] + height_sine * cylinder_axis[index]
        for index in range(3)
    )
    center_map = _plane_uv_affine_exact(plane, world_center, world_cosine)
    sine_map = _plane_uv_affine_exact(plane, world_center, world_sine)
    if center_map is None or sine_map is None:
        return None
    theta_lower, theta_upper = (
        float(value) for value in np.asarray(cylinder_region.parameter_box)[:, 0]
    )
    period = cylinder.periods[0]
    if cylinder.native_period_symbols()[0] != "two_pi" or period is None:
        return None
    angle_span = Fraction.from_float(theta_upper) - Fraction.from_float(theta_lower)
    period_span = Fraction.from_float(float(period))
    if angle_span <= 0 or angle_span > period_span:
        return None
    return _PlaneCylinderAngularData(
        first,
        second,
        plane,
        cylinder,
        plane_region,
        cylinder_region,
        plane_first,
        cylinder_origin,
        cylinder_axis,
        radial_first,
        radial_second,
        height_center,
        height_cosine,
        height_sine,
        center_map[0],
        center_map[1],
        sine_map[1],
        theta_lower,
        theta_upper,
        angle_span == period_span,
    )


@dataclass(frozen=True, slots=True, eq=False)
class PlaneCylinderConicSection:
    """Exact conic and coupled p-curves for a trimmed plane/cylinder section."""

    edge_curve: EllipseCurve
    plane_pcurve: PlaneCylinderSectionPCurve
    cylinder_pcurve: PlaneCylinderSectionPCurve
    parameter_range: tuple[float, float]
    endpoint_roots: tuple[ConicParameterRoot, ConicParameterRoot]


def _rotate_section_endpoint_roots(
    edge: EllipseCurve,
    cylinder_roots: tuple[ConicParameterRoot, ConicParameterRoot],
    phase_root: ConicParameterRoot | None,
    /,
) -> tuple[ConicParameterRoot, ConicParameterRoot] | None:
    """Move exact directions and native turns into the ellipse's principal frame."""
    try:
        roots: list[ConicParameterRoot] = []
        for cylinder_root in cylinder_roots:
            source_root = cylinder_root
            if phase_root is not None:
                combined = _combine_conic_parameter_roots(
                    cylinder_root, phase_root, subtract=True
                )
                if combined is None:
                    return None
                source_root = combined
            roots.append(
                ConicParameterRoot(
                    edge,
                    source_root.cosine_exact,
                    source_root.sine_exact,
                    turns=source_root.turns,
                )
            )
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    start, end = roots
    if (
        start.cosine_exact == end.cosine_exact and start.sine_exact == end.sine_exact
    ) or not start.parameter < end.parameter:
        return None
    return start, end


def _conic_section_fits_source_charts(data: _PlaneCylinderAngularData, /) -> bool:
    """Bound the complete rotated section against both authored trims."""
    height_range = _plane_cylinder_harmonic_interval(
        data.height_center,
        data.height_cosine,
        data.height_sine,
        data.theta_lower,
        data.theta_upper,
    )
    cylinder_bounds = np.asarray(data.cylinder_region.parameter_box, dtype=np.float64)
    if height_range[0] < cylinder_bounds[0, 1] or height_range[1] > cylinder_bounds[1, 1]:
        return False
    plane_bounds = np.asarray(data.plane_region.parameter_box, dtype=np.float64)
    for axis in range(2):
        uv_range = _plane_cylinder_harmonic_interval(
            data.uv_center[axis],
            data.uv_cosine[axis],
            data.uv_sine[axis],
            data.theta_lower,
            data.theta_upper,
        )
        if uv_range[0] < plane_bounds[0, axis] or uv_range[1] > plane_bounds[1, axis]:
            return False
    return True


def _torus_circle_plane_box(
    lower_angle: float,
    upper_angle: float,
    radius_interval: Interval,
    uv_center: tuple[Fraction, Fraction],
    uv_cosine: tuple[Fraction, Fraction],
    uv_sine: tuple[Fraction, Fraction],
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward enclosure of the planar image of one source angular box."""
    from .._interval_enclosure import (
        interval_add,
        interval_cos,
        interval_multiply,
        interval_sin,
    )
    from .._rational import fraction_down, fraction_up

    cosine = interval_cos((np.asarray(lower_angle), np.asarray(upper_angle)))
    sine = interval_sin((np.asarray(lower_angle), np.asarray(upper_angle)))
    uv_lower = np.empty((2,), dtype=np.float64)
    uv_upper = np.empty((2,), dtype=np.float64)
    for axis in range(2):
        center_bounds = (
            np.asarray(fraction_down(uv_center[axis])),
            np.asarray(fraction_up(uv_center[axis])),
        )
        cosine_coefficient = interval_multiply(
            radius_interval,
            (
                np.asarray(fraction_down(uv_cosine[axis])),
                np.asarray(fraction_up(uv_cosine[axis])),
            ),
        )
        sine_coefficient = interval_multiply(
            radius_interval,
            (
                np.asarray(fraction_down(uv_sine[axis])),
                np.asarray(fraction_up(uv_sine[axis])),
            ),
        )
        cosine_term = interval_multiply(cosine_coefficient, cosine)
        sine_term = interval_multiply(sine_coefficient, sine)
        bounds = interval_add(interval_add(center_bounds, cosine_term), sine_term)
        uv_lower[axis], uv_upper[axis] = float(bounds[0]), float(bounds[1])
    return uv_lower, uv_upper


def exact_plane_cylinder_conic_section(
    first: SurfaceRegion,
    second: SurfaceRegion,
    cylinder_angle_roots: tuple[ConicParameterRoot, ConicParameterRoot],
    /,
) -> PlaneCylinderConicSection | None:
    """Build exact ellipse carriers from exact cylinder-angle endpoint roots.

    The supplied roots must name the two endpoints of the cylinder region's
    native angular interval.  Their directions and turns, rather than rounded
    endpoint coordinates, define the resulting conic trim.
    """

    data = _prepare_plane_cylinder_angular_data(first, second)
    if (
        data is None
        or data.closed
        or not isinstance(cylinder_angle_roots, tuple)
        or len(cylinder_angle_roots) != 2
        or any(not isinstance(root, ConicParameterRoot) for root in cylinder_angle_roots)
    ):
        return None
    expected_circle = (
        (Fraction(0), Fraction(0), Fraction(0)),
        data.radial_first,
        data.radial_second,
        Fraction(1),
    )
    for root, parameter in zip(
        cylinder_angle_roots, (data.theta_lower, data.theta_upper), strict=True
    ):
        source = root.conic
        if (
            not isinstance(source, CircleCurve)
            or (
                source.center_exact,
                source.first_axis_exact,
                source.second_axis_exact,
                source.radius_exact,
            )
            != expected_circle
            or source.native_period_symbol() != "two_pi"
            or root.parameter != parameter
        ):
            return None

    height_squared = (
        data.height_cosine * data.height_cosine + data.height_sine * data.height_sine
    )
    radius_squared = data.cylinder.radius_exact * data.cylinder.radius_exact
    try:
        height_squared_rational = rational_coefficient(
            height_squared, role="plane-cylinder height harmonic norm"
        )
        radius_squared_rational = rational_coefficient(
            radius_squared, role="plane-cylinder radius squared"
        )
    except (TypeError, ValueError):
        return None
    if height_squared_rational < 0 or radius_squared_rational <= 0:
        return None
    phase_cosine: ExactScalar
    phase_sine: ExactScalar
    phase_root: ConicParameterRoot | None
    if height_squared_rational == 0:
        phase_cosine, phase_sine = Fraction(1), Fraction(0)
        height_amplitude: ExactScalar = Fraction(0)
        phase_root = None
    else:
        height_amplitude = RadicalElement.sqrt(height_squared_rational)
        phase_cosine = data.height_cosine / height_amplitude
        phase_sine = data.height_sine / height_amplitude
        unit_circle = CircleCurve(
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            1.0,
            center_exact=(Fraction(0), Fraction(0)),
            first_axis_exact=(Fraction(1), Fraction(0)),
            second_axis_exact=(Fraction(0), Fraction(1)),
            radius_exact=Fraction(1),
        )
        try:
            phase_root = ConicParameterRoot(
                unit_circle, phase_cosine, phase_sine, turns=0
            )
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return None

    def exact_dot(
        left: tuple[ExactScalar, ...], right: tuple[ExactScalar, ...], /
    ) -> ExactScalar:
        return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))

    world_center = tuple(
        data.cylinder_origin[axis] + data.height_center * data.cylinder_axis[axis]
        for axis in range(3)
    )
    world_cosine = tuple(
        data.cylinder.radius_exact * data.radial_first[axis]
        + data.height_cosine * data.cylinder_axis[axis]
        for axis in range(3)
    )
    world_sine = tuple(
        data.cylinder.radius_exact * data.radial_second[axis]
        + data.height_sine * data.cylinder_axis[axis]
        for axis in range(3)
    )
    principal_cosine = tuple(
        world_cosine[axis] * phase_cosine + world_sine[axis] * phase_sine
        for axis in range(3)
    )
    principal_sine = tuple(
        -world_cosine[axis] * phase_sine + world_sine[axis] * phase_cosine
        for axis in range(3)
    )
    first_radius_squared = exact_dot(principal_cosine, principal_cosine)
    second_radius_squared = exact_dot(principal_sine, principal_sine)
    if (
        exact_dot(principal_cosine, principal_sine) != 0
        or first_radius_squared
        != radius_squared
        + height_squared * exact_dot(data.cylinder_axis, data.cylinder_axis)
        or second_radius_squared != radius_squared
    ):
        return None
    try:
        first_radius_squared = rational_coefficient(
            first_radius_squared, role="plane-cylinder ellipse first radius squared"
        )
        second_radius_squared = rational_coefficient(
            second_radius_squared, role="plane-cylinder ellipse second radius squared"
        )
        first_radius = RadicalElement.sqrt(first_radius_squared)
        second_radius = RadicalElement.sqrt(second_radius_squared)
        first_axis = tuple(value / first_radius for value in principal_cosine)
        second_axis = tuple(value / second_radius for value in principal_sine)
        edge = EllipseCurve(
            tuple(float(value) for value in world_center),
            tuple(float(value) for value in first_axis),
            tuple(float(value) for value in second_axis),
            float(first_radius),
            float(second_radius),
            center_exact=world_center,
            first_axis_exact=first_axis,
            second_axis_exact=second_axis,
            first_radius_exact=first_radius,
            second_radius_exact=second_radius,
        )
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None

    first_uv_cosine = (
        data.uv_cosine[0] * phase_cosine + data.uv_sine[0] * phase_sine,
        data.uv_cosine[1] * phase_cosine + data.uv_sine[1] * phase_sine,
    )
    first_uv_sine = (
        -data.uv_cosine[0] * phase_sine + data.uv_sine[0] * phase_cosine,
        -data.uv_cosine[1] * phase_sine + data.uv_sine[1] * phase_cosine,
    )
    endpoint_roots = _rotate_section_endpoint_roots(
        edge, cylinder_angle_roots, phase_root
    )
    if endpoint_roots is None:
        return None
    start_root, end_root = endpoint_roots
    parameter_range = start_root.parameter, end_root.parameter

    try:
        plane_pcurve = PlaneCylinderSectionPCurve(
            data.uv_center,
            (Fraction(0), Fraction(0)),
            first_uv_cosine,
            first_uv_sine,
            parameter_range=parameter_range,
        )
        cylinder_pcurve = PlaneCylinderSectionPCurve(
            (Fraction(0), data.height_center),
            (Fraction(1), Fraction(0)),
            (Fraction(0), height_amplitude),
            (Fraction(0), Fraction(0)),
            parameter_range=parameter_range,
            angle_offset_root=phase_root,
        )
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None

    if not _conic_section_fits_source_charts(data):
        return None
    return PlaneCylinderConicSection(
        edge,
        plane_pcurve,
        cylinder_pcurve,
        parameter_range,
        (start_root, end_root),
    )


def _plane_cylinder_harmonic_interval(
    base: ExactScalar,
    cosine_coefficient: ExactScalar,
    sine_coefficient: ExactScalar,
    angle_lower: float,
    angle_upper: float,
    /,
) -> tuple[float, float]:
    from ...discretization._exact_algebraic_geometry import coefficient_interval
    from .._interval_enclosure import (
        interval_add,
        interval_cos,
        interval_multiply,
        interval_sin,
    )
    from .._rational import fraction_down, fraction_up

    def coefficient(value: ExactScalar, /) -> tuple[np.ndarray, np.ndarray]:
        lower, upper = coefficient_interval(value, bits=128)
        return np.asarray(fraction_down(lower)), np.asarray(fraction_up(upper))

    cosine = interval_cos((np.asarray(angle_lower), np.asarray(angle_upper)))
    sine = interval_sin((np.asarray(angle_lower), np.asarray(angle_upper)))
    cosine_term = interval_multiply(coefficient(cosine_coefficient), cosine)
    sine_term = interval_multiply(coefficient(sine_coefficient), sine)
    bounds = interval_add(interval_add(coefficient(base), cosine_term), sine_term)
    return float(bounds[0]), float(bounds[1])


def _plane_cylinder_angular_branch(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    data = _prepare_plane_cylinder_angular_data(first, second)
    if data is None:
        return None
    cylinder_bounds = np.asarray(data.cylinder_region.parameter_box, dtype=np.float64)
    height_range = _plane_cylinder_harmonic_interval(
        data.height_center,
        data.height_cosine,
        data.height_sine,
        data.theta_lower,
        data.theta_upper,
    )
    if height_range[1] < cylinder_bounds[0, 1] or height_range[0] > cylinder_bounds[1, 1]:
        return SurfaceIntersectionResult()
    if height_range[0] < cylinder_bounds[0, 1] or height_range[1] > cylinder_bounds[1, 1]:
        return _unresolved_surface(first, second, "continuation")
    plane_bounds = np.asarray(data.plane_region.parameter_box, dtype=np.float64)
    for axis in range(2):
        image_range = _plane_cylinder_harmonic_interval(
            data.uv_center[axis],
            data.uv_cosine[axis],
            data.uv_sine[axis],
            data.theta_lower,
            data.theta_upper,
        )
        if (
            image_range[1] < plane_bounds[0, axis]
            or image_range[0] > plane_bounds[1, axis]
        ):
            return SurfaceIntersectionResult()
        if (
            image_range[0] < plane_bounds[0, axis]
            or image_range[1] > plane_bounds[1, axis]
        ):
            return _unresolved_surface(first, second, "continuation")

    branch_data: _PlaneCylinderAngularData = data
    chart_axis = 2 if data.plane_first else 0

    def point_at(angle: float, /) -> np.ndarray:
        cosine, sine = math.cos(angle), math.sin(angle)
        plane_uv = tuple(
            float(branch_data.uv_center[index])
            + float(branch_data.uv_cosine[index]) * cosine
            + float(branch_data.uv_sine[index]) * sine
            for index in range(2)
        )
        height = (
            float(branch_data.height_center)
            + float(branch_data.height_cosine) * cosine
            + float(branch_data.height_sine) * sine
        )
        cylinder_uv = (angle, height)
        return np.asarray(
            (*plane_uv, *cylinder_uv)
            if branch_data.plane_first
            else (*cylinder_uv, *plane_uv),
            dtype=np.float64,
        )

    def box_for(
        lower_angle: float, upper_angle: float, /
    ) -> tuple[np.ndarray, np.ndarray]:
        plane_uv_bounds = tuple(
            _plane_cylinder_harmonic_interval(
                branch_data.uv_center[index],
                branch_data.uv_cosine[index],
                branch_data.uv_sine[index],
                lower_angle,
                upper_angle,
            )
            for index in range(2)
        )
        height_bounds = _plane_cylinder_harmonic_interval(
            branch_data.height_center,
            branch_data.height_cosine,
            branch_data.height_sine,
            lower_angle,
            upper_angle,
        )
        if branch_data.plane_first:
            lower = np.asarray(
                (
                    plane_uv_bounds[0][0],
                    plane_uv_bounds[1][0],
                    lower_angle,
                    height_bounds[0],
                ),
                dtype=np.float64,
            )
            upper = np.asarray(
                (
                    plane_uv_bounds[0][1],
                    plane_uv_bounds[1][1],
                    upper_angle,
                    height_bounds[1],
                ),
                dtype=np.float64,
            )
        else:
            lower = np.asarray(
                (
                    lower_angle,
                    height_bounds[0],
                    plane_uv_bounds[0][0],
                    plane_uv_bounds[1][0],
                ),
                dtype=np.float64,
            )
            upper = np.asarray(
                (
                    upper_angle,
                    height_bounds[1],
                    plane_uv_bounds[0][1],
                    plane_uv_bounds[1][1],
                ),
                dtype=np.float64,
            )
        return lower, upper

    endpoint_kind = "closed" if branch_data.closed else "boundary"
    curve = _angular_surface_branch(
        first,
        second,
        chart_axis,
        branch_data.theta_lower,
        branch_data.theta_upper,
        policy,
        point_at,
        box_for,
        closed=branch_data.closed,
        start_kind=endpoint_kind,
        end_kind=endpoint_kind,
    )
    return (
        SurfaceIntersectionResult(curves=(curve,))
        if curve is not None
        else _unresolved_surface(first, second, "resolution")
    )


def _torus_circle_plane_trim(
    plane_bounds: np.ndarray,
    radius_interval: Interval,
    uv_center: tuple[Fraction, Fraction],
    uv_cosine: tuple[Fraction, Fraction],
    uv_sine: tuple[Fraction, Fraction],
    /,
) -> Literal["disjoint", "partial", "contained"]:
    """Test whole-circle containment without treating a partial trim as empty."""
    from .._interval_enclosure import interval_add, interval_multiply
    from .._rational import fraction_down, fraction_up
    from ._exact import square_root_interval

    partial = False
    for axis in range(2):
        norm_interval = square_root_interval(
            uv_cosine[axis] * uv_cosine[axis] + uv_sine[axis] * uv_sine[axis]
        )
        amplitude = interval_multiply(
            radius_interval, (np.asarray(norm_interval[0]), np.asarray(norm_interval[1]))
        )
        center_bounds = (
            np.asarray(fraction_down(uv_center[axis])),
            np.asarray(fraction_up(uv_center[axis])),
        )
        image_lower = interval_add(
            center_bounds, (np.negative(amplitude[1]), np.negative(amplitude[0]))
        )
        image_upper = interval_add(center_bounds, amplitude)
        low, high = float(image_lower[0]), float(image_upper[1])
        if high < plane_bounds[0, axis] or low > plane_bounds[1, axis]:
            return "disjoint"
        if low < plane_bounds[0, axis] or high > plane_bounds[1, axis]:
            partial = True
    return "partial" if partial else "contained"


def _certify_torus_latitude_box(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    chart_axis: int,
    theta_range: tuple[float, float],
    branch_angle: float,
    tube_domain: np.ndarray,
    point_at: Callable[[float], np.ndarray],
    box_for: Callable[[float, float], tuple[np.ndarray, np.ndarray]],
    /,
) -> IntersectionCurve | None:
    """Find a certified fixed-tube chart width inside the authored support."""
    pad = max(
        policy.relative_resolution * max(1.0, abs(branch_angle)),
        64.0 * np.finfo(np.float64).eps * max(1.0, abs(branch_angle)),
    )
    maximum_pad = max(
        abs(branch_angle - float(tube_domain[0])),
        abs(float(tube_domain[1]) - branch_angle),
    )
    while True:
        lower_tube = max(float(tube_domain[0]), branch_angle - pad)
        upper_tube = min(float(tube_domain[1]), branch_angle + pad)
        if lower_tube <= branch_angle <= upper_tube:

            def branch_box(
                lower_angle: float, upper_angle: float, /
            ) -> tuple[np.ndarray, np.ndarray]:
                lower, upper = box_for(lower_angle, upper_angle)
                tube_index = chart_axis + 1
                lower[tube_index] = lower_tube
                upper[tube_index] = upper_tube
                return lower, upper

            curve = _angular_surface_branch(
                first, second, chart_axis, *theta_range, policy, point_at, branch_box
            )
            if curve is not None:
                return curve
        if pad >= maximum_pad:
            return None
        next_pad = min(2.0 * pad, maximum_pad)
        if next_pad <= pad:
            return None
        pad = next_pad


def _horizontal_torus_plane_circles(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    """Certify the two regular circles cut from an aligned ring torus."""
    if isinstance(first.patch, TorusPatch) and isinstance(second.patch, PlanePatch):
        torus, plane, torus_region, plane_region = (
            first.patch,
            second.patch,
            first,
            second,
        )
        torus_first = True
    elif isinstance(first.patch, PlanePatch) and isinstance(second.patch, TorusPatch):
        torus, plane, torus_region, plane_region = (
            second.patch,
            first.patch,
            second,
            first,
        )
        torus_first = False
    else:
        return None
    frame = _exact_unit_frame(torus.first_axis, torus.second_axis, torus.axis)
    if frame is None:
        return None

    from .._interval_enclosure import interval_add
    from .._rational import fraction_down, fraction_up
    from ._exact import square_root_interval

    first_axis, second_axis, torus_axis = frame
    plane_first_axis = rational_vector(np.asarray(plane.first_axis))
    plane_second_axis = rational_vector(np.asarray(plane.second_axis))
    plane_normal = (
        plane_first_axis[1] * plane_second_axis[2]
        - plane_first_axis[2] * plane_second_axis[1],
        plane_first_axis[2] * plane_second_axis[0]
        - plane_first_axis[0] * plane_second_axis[2],
        plane_first_axis[0] * plane_second_axis[1]
        - plane_first_axis[1] * plane_second_axis[0],
    )
    center = rational_vector(np.asarray(torus.center))
    plane_origin = rational_vector(np.asarray(plane.origin))
    if any(
        plane_normal[i] * torus_axis[j] != plane_normal[j] * torus_axis[i]
        for i in range(3)
        for j in range(3)
    ):
        return None
    if all(value == 0 for value in plane_normal):
        return None
    height = rational_dot(
        tuple(plane_origin[i] - center[i] for i in range(3)), torus_axis
    )
    major_radius = Fraction.from_float(float(torus.major_radius))
    minor_radius = Fraction.from_float(float(torus.minor_radius))
    if major_radius <= 0 or minor_radius <= 0:
        return None
    radial_squared = minor_radius * minor_radius - height * height
    if radial_squared < 0:
        return SurfaceIntersectionResult()
    if radial_squared == 0:
        return _unresolved_surface(first, second, "singular")

    theta_lower, theta_upper = (
        float(value) for value in np.asarray(torus_region.parameter_box)[:, 0]
    )
    period = torus.periods[0]
    tube_period = torus.periods[1]
    tube_lower, tube_upper = (
        float(value) for value in np.asarray(torus_region.parameter_box)[:, 1]
    )
    if (
        torus.native_period_symbols()[0] != "two_pi"
        or period is None
        or Fraction.from_float(theta_upper) - Fraction.from_float(theta_lower)
        != Fraction.from_float(float(period))
        or torus.native_period_symbols()[1] != "two_pi"
        or tube_period is None
        or Fraction.from_float(tube_upper) - Fraction.from_float(tube_lower)
        != Fraction.from_float(float(tube_period))
    ):
        return _unresolved_surface(first, second, "continuation")

    radial_interval = square_root_interval(radial_squared)
    radius_down, radius_up = fraction_down(major_radius), fraction_up(major_radius)
    tube_angle = math.asin(float(height / minor_radius))
    tube_domain = np.asarray((tube_lower, tube_upper), dtype=np.float64)
    center_circle = tuple(center[i] + height * torus_axis[i] for i in range(3))
    cosine_map = _plane_uv_affine(plane, center_circle, first_axis)
    sine_map = _plane_uv_affine(plane, center_circle, second_axis)
    if cosine_map is None or sine_map is None:
        return None
    uv_center, uv_cosine = cosine_map
    _, uv_sine = sine_map
    plane_bounds = np.asarray(plane_region.parameter_box, dtype=np.float64)
    curves: list[IntersectionCurve] = []

    for outer in (True, False):
        radius_interval = (
            interval_add(
                (np.asarray(radius_down), np.asarray(radius_up)),
                (np.asarray(radial_interval[0]), np.asarray(radial_interval[1])),
            )
            if outer
            else interval_add(
                (np.asarray(radius_down), np.asarray(radius_up)),
                (np.asarray(-radial_interval[1]), np.asarray(-radial_interval[0])),
            )
        )
        if float(radius_interval[0]) <= 0.0:
            return _unresolved_surface(first, second, "singular")
        trim_state = _torus_circle_plane_trim(
            plane_bounds, radius_interval, uv_center, uv_cosine, uv_sine
        )
        if trim_state == "disjoint":
            continue
        if trim_state == "partial":
            return _unresolved_surface(first, second, "continuation")

        branch_angle = tube_angle if outer else math.pi - tube_angle
        tube_period_value = float(tube_period)
        turns = math.ceil((tube_domain[0] - branch_angle) / tube_period_value)
        branch_angle += turns * tube_period_value
        if branch_angle > tube_domain[1]:
            branch_angle -= tube_period_value
        if branch_angle < tube_domain[0] or branch_angle > tube_domain[1]:
            return _unresolved_surface(first, second, "continuation")
        radius_midpoint = 0.5 * float(radius_interval[0]) + 0.5 * float(
            radius_interval[1]
        )
        chart_axis = 0 if torus_first else 2

        def point_at(angle: float, /) -> np.ndarray:
            cosine, sine = math.cos(angle), math.sin(angle)
            plane_uv = tuple(
                float(uv_center[index])
                + radius_midpoint
                * (float(uv_cosine[index]) * cosine + float(uv_sine[index]) * sine)
                for index in range(2)
            )
            torus_uv = (angle, branch_angle)
            return np.asarray(
                (*torus_uv, *plane_uv) if torus_first else (*plane_uv, *torus_uv),
                dtype=np.float64,
            )

        def box_for(
            lower_angle: float, upper_angle: float, /
        ) -> tuple[np.ndarray, np.ndarray]:
            uv_lower, uv_upper = _torus_circle_plane_box(
                lower_angle, upper_angle, radius_interval, uv_center, uv_cosine, uv_sine
            )
            torus_lower, torus_upper = (
                (lower_angle, branch_angle),
                (upper_angle, branch_angle),
            )
            return (
                np.asarray(
                    (*torus_lower, *uv_lower)
                    if torus_first
                    else (*uv_lower, *torus_lower),
                    dtype=np.float64,
                ),
                np.asarray(
                    (*torus_upper, *uv_upper)
                    if torus_first
                    else (*uv_upper, *torus_upper),
                    dtype=np.float64,
                ),
            )

        curve = _certify_torus_latitude_box(
            first,
            second,
            policy,
            chart_axis,
            (theta_lower, theta_upper),
            branch_angle,
            tube_domain,
            point_at,
            box_for,
        )
        if curve is None:
            return _unresolved_surface(first, second, "resolution")
        curves.append(curve)

    return SurfaceIntersectionResult(curves=curves)


__all__ = [
    "PlaneCylinderConicSection",
    "exact_plane_cylinder_conic_section",
]
