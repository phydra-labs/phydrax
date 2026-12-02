#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact and interval-certified revolution and ruled surface intersection kernels."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, cast, Literal

import numpy as np

from ..._fingerprint import canonical_fingerprint
from ...discretization._exact_algebraic_geometry import (
    coefficient_interval,
    ExactScalar,
    RadicalElement,
)
from .._rational import (
    binary64_matmul,
    fraction_down,
    fraction_up,
    rational_cross,
    rational_dot,
    rational_vector,
)
from ._bspline_ops import eval_surface_patch_host
from ._intersection import (
    _angular_surface_branch,
    _plane_chart_coordinates,
    _surface_branch_node_box,
    _unresolved_surface,
    ParametricIntersectionPoint,
    ParametricIntersectionPolicy,
    SurfaceIntersectionResult,
)
from ._intersection_curve import (
    IntersectionCurve,
    interval_context,
    SurfacePairSystem,
    SurfaceRegion,
)
from ._intersection_kernel import krawczyk
from ._intersection_quadric_plane import _plane_cylinder_harmonic_interval
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    ConicParameterRoot,
    CylinderPatch,
    PlanePatch,
    RuledSurface,
)


def _transverse_revolution_radial_axis(
    axis_origin: tuple[Fraction, ...],
    axis: tuple[Fraction, ...],
    profile_center: tuple[Fraction, ...],
    profile_first: tuple[Fraction, ...],
    profile_second: tuple[Fraction, ...],
    plane_normal: tuple[Fraction, Fraction, Fraction],
    /,
) -> tuple[Fraction, Fraction, Fraction] | None:
    """Prove a unit radial axis in the source meridian for a transverse plane."""
    profile_normal = rational_cross(profile_first, profile_second)
    if (
        rational_dot(axis, axis) != 1
        or rational_dot(profile_first, profile_first) != 1
        or rational_dot(profile_second, profile_second) != 1
        or rational_dot(profile_first, profile_second) != 0
        or rational_dot(axis, profile_normal) != 0
        or rational_dot(
            tuple(profile_center[index] - axis_origin[index] for index in range(3)),
            profile_normal,
        )
        != 0
        or all(value == 0 for value in plane_normal)
        or any(
            plane_normal[i] * axis[j] != plane_normal[j] * axis[i]
            for i in range(3)
            for j in range(3)
        )
    ):
        return None
    radial = rational_cross(axis, profile_normal)
    return radial if rational_dot(radial, radial) == 1 else None


def _place_revolution_profile_root(
    root: ConicParameterRoot, lower: float, upper: float, period: float, /
) -> tuple[ConicParameterRoot | None, bool]:
    """Select the fully enclosed root on the authored profile deck."""
    center = 0.5 * (lower + upper)
    nearest_turn = round((center - root.parameter) / period)
    candidates: list[ConicParameterRoot] = []
    partial = False
    for turns in (nearest_turn - 1, nearest_turn, nearest_turn + 1):
        candidate = ConicParameterRoot(
            root.conic, root.cosine_exact, root.sine_exact, turns=turns
        )
        candidate_lower, candidate_upper = candidate.parameter_enclosure()
        if candidate_upper < lower or candidate_lower > upper:
            continue
        if candidate_lower >= lower and candidate_upper <= upper:
            candidates.append(candidate)
        else:
            partial = True
    if not candidates:
        return None, partial
    return min(
        candidates, key=lambda candidate: abs(candidate.parameter - center)
    ), partial


def _revolution_plane_conic_circles(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    """Intersect a circle-profile revolution with a transverse plane exactly."""
    from ._patches import CircleCurve, RevolutionSurface

    if isinstance(first.patch, RevolutionSurface) and isinstance(
        second.patch, PlanePatch
    ):
        revolution, plane, revolution_region, plane_region = (
            first.patch,
            second.patch,
            first,
            second,
        )
        plane_is_first = False
    elif isinstance(first.patch, PlanePatch) and isinstance(
        second.patch, RevolutionSurface
    ):
        revolution, plane, revolution_region, plane_region = (
            second.patch,
            first.patch,
            second,
            first,
        )
        plane_is_first = True
    else:
        return None
    profile = revolution.curve
    if not isinstance(profile, CircleCurve) or profile.ambient_dimension != 3:
        return None

    from .._rational import rational_cross, rational_vector

    def exact_dot(
        first_vector: tuple[ExactScalar, ...], second_vector: tuple[ExactScalar, ...], /
    ) -> ExactScalar:
        return sum(
            (
                left * right
                for left, right in zip(first_vector, second_vector, strict=True)
            ),
            Fraction(0),
        )

    def fraction_vector(
        values: tuple[ExactScalar, ...], /
    ) -> tuple[Fraction, ...] | None:
        result: list[Fraction] = []
        for value in values:
            if not isinstance(value, Fraction):
                return None
            result.append(value)
        return tuple(result)

    profile_center = fraction_vector(profile.center_exact)
    profile_first = fraction_vector(profile.first_axis_exact)
    profile_second = fraction_vector(profile.second_axis_exact)
    if profile_center is None or profile_first is None or profile_second is None:
        return None
    if not isinstance(profile.radius_exact, Fraction) or profile.radius_exact <= 0:
        return None
    radius = profile.radius_exact

    axis_origin = rational_vector(np.asarray(revolution.axis_origin))
    axis = rational_vector(np.asarray(revolution.axis_direction))
    plane_origin = rational_vector(np.asarray(plane.origin))
    plane_first_axis = rational_vector(np.asarray(plane.first_axis))
    plane_second_axis = rational_vector(np.asarray(plane.second_axis))
    radial_axis = _transverse_revolution_radial_axis(
        axis_origin,
        axis,
        profile_center,
        profile_first,
        profile_second,
        rational_cross(plane_first_axis, plane_second_axis),
    )
    if radial_axis is None:
        return None

    height = rational_dot(
        tuple(plane_origin[index] - axis_origin[index] for index in range(3)), axis
    )
    profile_height = rational_dot(
        tuple(profile_center[index] - axis_origin[index] for index in range(3)), axis
    )
    offset = height - profile_height
    first_height = rational_dot(profile_first, axis)
    second_height = rational_dot(profile_second, axis)

    frame_norm = first_height * first_height + second_height * second_height
    if frame_norm == 0:
        return (
            SurfaceIntersectionResult()
            if offset != 0
            else _unresolved_surface(first, second, "singular")
        )
    ratio = offset / radius
    discriminant = Fraction(1) - ratio * ratio / frame_norm
    if discriminant < 0:
        return SurfaceIntersectionResult()
    if discriminant == 0:
        return _unresolved_surface(first, second, "singular")

    angle_lower, angle_upper = (
        float(value) for value in np.asarray(revolution_region.parameter_box)[:, 0]
    )
    angle_period = revolution.periods[0]
    if (
        revolution.native_period_symbols()[0] != "two_pi"
        or angle_period is None
        or Fraction.from_float(angle_upper) - Fraction.from_float(angle_lower)
        != Fraction.from_float(float(angle_period))
    ):
        return _unresolved_surface(first, second, "continuation")
    profile_period = profile.period
    if profile.native_period_symbol() != "two_pi" or profile_period is None:
        return _unresolved_surface(first, second, "continuation")
    profile_box = np.asarray(revolution_region.parameter_box, dtype=np.float64)
    profile_lower, profile_upper = float(profile_box[0, 1]), float(profile_box[1, 1])
    if Fraction.from_float(profile_upper) - Fraction.from_float(
        profile_lower
    ) > Fraction.from_float(float(profile_period)):
        return _unresolved_surface(first, second, "continuation")

    root_square = RadicalElement.sqrt(discriminant)
    frame_square = RadicalElement.sqrt(frame_norm)
    center_cosine = ratio * first_height / frame_norm
    center_sine = ratio * second_height / frame_norm
    curves: list[IntersectionCurve] = []
    unresolved_root = False

    for sign in (-1, 1):
        cosine_exact = center_cosine + sign * root_square * (
            -second_height / frame_square
        )
        sine_exact = center_sine + sign * root_square * (first_height / frame_square)
        try:
            source_root = ConicParameterRoot(profile, cosine_exact, sine_exact)
        except ValueError:
            return _unresolved_surface(first, second, "resolution")
        profile_root, partial_root = _place_revolution_profile_root(
            source_root, profile_lower, profile_upper, float(profile_period)
        )
        if profile_root is None:
            unresolved_root |= partial_root
            continue
        profile_root_lower, profile_root_upper = profile_root.parameter_enclosure()
        profile_point = profile_root.exact_point()
        relative_point = tuple(
            profile_point[index] - axis_origin[index] for index in range(3)
        )
        radial_vector = tuple(
            relative_point[index] - height * axis[index] for index in range(3)
        )
        radial_radius = exact_dot(radial_vector, radial_axis)
        if radial_radius == 0:
            return _unresolved_surface(first, second, "singular")
        if any(
            radial_vector[index] != radial_radius * radial_axis[index]
            for index in range(3)
        ):
            return None
        branch = _revolution_plane_isoline(
            first,
            second,
            policy,
            plane_is_first=plane_is_first,
            plane_region=plane_region,
            axis_origin=axis_origin,
            axis=axis,
            height=height,
            radial_vector=radial_vector,
            parameter=profile_root.parameter,
            parameter_enclosure=(profile_root_lower, profile_root_upper),
            profile_range=(profile_lower, profile_upper),
            angle_range=(angle_lower, angle_upper),
        )
        if branch is None:
            return None
        if isinstance(branch, SurfaceIntersectionResult):
            if branch.unresolved:
                return branch
            continue
        curves.append(branch)
    if unresolved_root:
        return _unresolved_surface(first, second, "continuation")
    return SurfaceIntersectionResult(curves=curves)


def _exact_harmonic_range(
    base: ExactScalar,
    cosine_coefficient: ExactScalar,
    sine_coefficient: ExactScalar,
    /,
) -> tuple[float, float] | None:
    """Enclose ``base + a cos t + b sin t`` over a full turn."""
    from .._interval_enclosure import interval_add
    from ._exact import square_root_interval

    squared_amplitude = (
        cosine_coefficient * cosine_coefficient + sine_coefficient * sine_coefficient
    )
    amplitude_bounds = coefficient_interval(squared_amplitude, bits=128)
    if amplitude_bounds[1] < 0:
        return None
    amplitude_lower = square_root_interval(max(Fraction(0), amplitude_bounds[0]))[0]
    amplitude_upper = square_root_interval(max(Fraction(0), amplitude_bounds[1]))[1]
    center_lower, center_upper = coefficient_interval(base, bits=128)
    center_bounds = (
        np.asarray(fraction_down(center_lower)),
        np.asarray(fraction_up(center_upper)),
    )
    lower_bounds = interval_add(
        center_bounds, (np.asarray(-amplitude_upper), np.asarray(-amplitude_lower))
    )
    upper_bounds = interval_add(
        center_bounds, (np.asarray(amplitude_lower), np.asarray(amplitude_upper))
    )
    return float(lower_bounds[0]), float(upper_bounds[1])


@dataclass(frozen=True, slots=True)
class _IsolineArc:
    """One arc of a plane circle inside a plane chart rectangle.

    Each end is a crossing of one rectangle edge: the chart coordinate
    ``*_axis`` equals the exact edge value ``*_value`` there, at an angle
    enclosed by ``[*_lower, *_upper]``. Each ``touches`` entry
    ``(angle, axis, value)`` is an interior tangency with an edge: the arc
    stays inside and meets the edge at the one node where chart coordinate
    ``axis`` (along the edge) has the exact value ``value``.
    """

    start_lower: float
    start_upper: float
    start_axis: int
    start_value: float
    end_lower: float
    end_upper: float
    end_axis: int
    end_value: float
    across_seam: bool = False
    touches: tuple[tuple[float, int, float], ...] = ()


def _edge_tangency(
    center: Sequence[ExactScalar],
    cosine: Sequence[ExactScalar],
    sine: Sequence[ExactScalar],
    bounds: np.ndarray,
    axis: int,
    edge: int,
    /,
) -> bool | tuple[Fraction, Fraction, Fraction]:
    """Decide a circle that reaches one rectangle edge line by a double root.

    ``c + a cos t + b sin t = e`` has a double root exactly when the rational
    discriminant ``a^2 + b^2 - (e - c)^2`` vanishes; the circle then touches
    the edge line once, at the unit direction ``(a, b) / (e - c)``, where the
    other chart coordinate is rational. Returns True when the circle never
    enters the chart there: a negative discriminant, a touch outside the edge,
    or one from the rectangle's exterior side (the circle's extreme coordinate
    is the edge value of a lower edge, or its least that of an upper edge).
    An interior touch strictly inside the edge returns its exact
    ``(cos t, sin t, other coordinate)``; anything else returns False.
    """
    other = 1 - axis
    values = (
        center[axis],
        cosine[axis],
        sine[axis],
        center[other],
        cosine[other],
        sine[other],
    )
    if not all(isinstance(item, Fraction) for item in values):
        return False
    c, a, b, other_center, other_cosine, other_sine = cast(tuple[Fraction, ...], values)
    gap = Fraction.from_float(float(bounds[edge, axis])) - c
    discriminant = a * a + b * b - gap * gap
    if discriminant < 0:
        return True
    if discriminant > 0 or gap == 0:
        return False
    # The double root has cos t = a / gap and sin t = b / gap exactly.
    touch = other_center + (other_cosine * a + other_sine * b) / gap
    other_lower = Fraction.from_float(float(bounds[0, other]))
    other_upper = Fraction.from_float(float(bounds[1, other]))
    if (gap > 0) == (edge == 0) or touch < other_lower or touch > other_upper:
        return True
    if touch == other_lower or touch == other_upper:
        return False
    return a / gap, b / gap, touch


def _isoline_rectangle_arcs(
    center: Sequence[ExactScalar],
    cosine: Sequence[ExactScalar],
    sine: Sequence[ExactScalar],
    bounds: np.ndarray,
    window_lower: float,
    /,
) -> tuple[_IsolineArc, ...] | Literal["full"] | None:
    """Split the circle ``center + cosine cos t + sine sin t`` by a chart rectangle.

    Edge crossings solve ``c + a cos t + b sin t = e`` in closed form and are
    enclosed at 80 digits; between consecutive crossings the circle stays on
    one side of every edge line, so one interior sample decides each arc.
    Returns ``"full"`` for a circle inside the rectangle, the inside arcs (an
    arc that passes the angle window's seam is marked), or ``None`` for a
    tangency or a corner crossing.
    """
    context = interval_context(80)

    def interval(value: ExactScalar, /) -> Any:
        lower, upper = coefficient_interval(value, bits=256)
        first = context.mpf(lower.numerator) / context.mpf(lower.denominator)
        last = context.mpf(upper.numerator) / context.mpf(upper.denominator)
        return context.mpf([first.a, last.b])

    centers = [interval(value) for value in center]
    cosines = [interval(value) for value in cosine]
    sines = [interval(value) for value in sine]
    two_pi = 2 * context.pi
    window = interval(Fraction.from_float(float(window_lower)))

    def side(angle: Any, /) -> int | None:
        # +1 strictly inside the rectangle, -1 strictly outside, None undecided.
        inside = True
        for axis in range(2):
            value = (
                centers[axis]
                + cosines[axis] * context.cos(angle)
                + sines[axis] * context.sin(angle)
            )
            lower = interval(Fraction.from_float(float(bounds[0, axis])))
            upper = interval(Fraction.from_float(float(bounds[1, axis])))
            if value.b < lower.a or value.a > upper.b:
                return -1
            if not (value.a > lower.b and value.b < upper.a):
                inside = False
        return 1 if inside else None

    events: list[tuple[Any, int, float]] = []
    touches: list[tuple[Any, int, float]] = []

    def in_window(angle: Any, /) -> Any | None:
        middle = 0.5 * float(angle.a) + 0.5 * float(angle.b)
        angle = angle - math.floor((middle - window_lower) / math.tau) * two_pi
        if not (window.b < angle.a and angle.b < (window + two_pi).a):
            return None
        return angle

    # A circle through a rectangle corner crosses both edges there at one
    # angle: the corner is one event, found exactly where (cos t, sin t)
    # solved from the corner is a rational unit vector.
    corners: list[tuple[Any, int, float]] = []
    coefficients = (*center, *cosine, *sine)
    if all(isinstance(value, Fraction) for value in coefficients):
        c0, c1, a0, a1, b0, b1 = cast(tuple[Fraction, ...], coefficients)
        determinant = a0 * b1 - a1 * b0
        if determinant == 0:
            return None
        for corner_u in (bounds[0, 0], bounds[1, 0]):
            for corner_v in (bounds[0, 1], bounds[1, 1]):
                du = Fraction.from_float(float(corner_u)) - c0
                dv = Fraction.from_float(float(corner_v)) - c1
                corner_cosine = (du * b1 - dv * b0) / determinant
                corner_sine = (a0 * dv - a1 * du) / determinant
                if corner_cosine**2 + corner_sine**2 != 1:
                    continue
                rates = (
                    b0 * corner_cosine - a0 * corner_sine,
                    b1 * corner_cosine - a1 * corner_sine,
                )
                # The node fixes the coordinate the circle crosses faster.
                fixed = 0 if abs(rates[0]) >= abs(rates[1]) else 1
                corner_angle = in_window(
                    context.atan2(interval(corner_sine), interval(corner_cosine))
                )
                if rates[fixed] == 0 or corner_angle is None:
                    return None
                corners.append((corner_angle, fixed, float((corner_u, corner_v)[fixed])))

    def at_corner(angle: Any, /) -> bool:
        return any(
            not (angle.b < corner[0].a or corner[0].b < angle.a) for corner in corners
        )

    for axis in range(2):
        amplitude = context.sqrt(cosines[axis] ** 2 + sines[axis] ** 2)
        if not amplitude.a > 0:
            return None
        phase = context.atan2(sines[axis], cosines[axis])
        for edge in range(2):
            value = float(bounds[edge, axis])
            ratio = (interval(Fraction.from_float(value)) - centers[axis]) / amplitude
            if ratio.b < -1 or ratio.a > 1:
                continue
            if not (-1 < ratio.a and ratio.b < 1):
                tangency = _edge_tangency(center, cosine, sine, bounds, axis, edge)
                if tangency is True:
                    continue
                if tangency is False:
                    return None
                touch_cosine, touch_sine, touch_value = tangency
                touch_angle = in_window(
                    context.atan2(interval(touch_sine), interval(touch_cosine))
                )
                if touch_angle is None or float(touch_value) != touch_value:
                    return None
                touches.append((touch_angle, 1 - axis, float(touch_value)))
                continue
            offset = context.atan2(context.sqrt(1 - ratio**2), ratio)
            for angle in (phase - offset, phase + offset):
                angle = in_window(angle)
                if angle is None:
                    return None
                if not at_corner(angle):
                    events.append((angle, axis, value))
    events.extend(corners)
    if not events:
        state = side(window + context.pi)
        if state is None or touches:
            return None
        return "full" if state > 0 else ()
    events.sort(key=lambda event: float(event[0].a))
    if any(
        not events[index][0].b < events[index + 1][0].a
        for index in range(len(events) - 1)
    ):
        return None
    arcs = []
    placed = 0
    for index, (start, start_axis, start_value) in enumerate(events):
        across_seam = index == len(events) - 1
        end, end_axis, end_value = events[(index + 1) % len(events)]
        stop = end + (two_pi if across_seam else 0)
        # Interior touches strictly inside this arc's angle span become nodes.
        arc_touches = []
        for touch_angle, touch_axis, touch_value in touches:
            for turn in (0, 1) if across_seam else (0,):
                shifted = touch_angle + turn * two_pi
                if start.b < shifted.a and shifted.b < stop.a:
                    middle = 0.5 * float(touch_angle.a) + 0.5 * float(touch_angle.b)
                    arc_touches.append((middle, touch_axis, touch_value))
                elif not (shifted.b < start.a or stop.b < shifted.a):
                    return None
        # The arc stays on one side of every edge line; only a tangent touch
        # can sit on a boundary, so further samples settle it.
        state = None
        for weight in (0.5, 0.381966, 0.618034, 0.25, 0.75):
            state = side(start + weight * (stop - start))
            if state is not None:
                break
        if state is None:
            return None
        if state < 0:
            if arc_touches:
                return None
            continue
        placed += len(arc_touches)
        arcs.append(
            _IsolineArc(
                float(np.nextafter(float(start.a), -np.inf)),
                float(np.nextafter(float(start.b), np.inf)),
                start_axis,
                start_value,
                float(np.nextafter(float(end.a), -np.inf)),
                float(np.nextafter(float(end.b), np.inf)),
                end_axis,
                end_value,
                across_seam,
                tuple(sorted(arc_touches)),
            )
        )
    if placed != len(touches):
        return None
    return tuple(arcs)


def _revolution_plane_isoline(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
    *,
    plane_is_first: bool,
    plane_region: SurfaceRegion,
    axis_origin: Sequence[Fraction],
    axis: Sequence[Fraction],
    height: Fraction,
    radial_vector: Sequence[ExactScalar],
    parameter: float,
    parameter_enclosure: tuple[float, float],
    profile_range: tuple[float, float],
    angle_range: tuple[float, float],
) -> IntersectionCurve | SurfaceIntersectionResult | None:
    """Certify one transverse-plane circle at a fixed revolution profile parameter.

    Returns the angular branch, an empty result when the circle misses the
    plane chart, an unresolved result, or None for unsupported coefficients.
    """
    plane = plane_region.patch
    if not isinstance(plane, PlanePatch):
        return None
    angle_lower, angle_upper = angle_range
    plane_bounds = np.asarray(plane_region.parameter_box, dtype=np.float64)
    tangent_axis = (
        axis[1] * radial_vector[2] - axis[2] * radial_vector[1],
        axis[2] * radial_vector[0] - axis[0] * radial_vector[2],
        axis[0] * radial_vector[1] - axis[1] * radial_vector[0],
    )
    circle_center = tuple(axis_origin[index] + height * axis[index] for index in range(3))
    uv_center = _plane_chart_coordinates(plane, circle_center, point=True)
    uv_cosine = _plane_chart_coordinates(plane, radial_vector, point=False)
    uv_sine = _plane_chart_coordinates(plane, tangent_axis, point=False)
    if uv_center is None or uv_cosine is None or uv_sine is None:
        return None
    uv_center_source: tuple[ExactScalar, ExactScalar] = uv_center
    uv_cosine_source: tuple[ExactScalar, ExactScalar] = uv_cosine
    uv_sine_source: tuple[ExactScalar, ExactScalar] = uv_sine

    for parameter_axis in range(2):
        image_range = _exact_harmonic_range(
            uv_center_source[parameter_axis],
            uv_cosine_source[parameter_axis],
            uv_sine_source[parameter_axis],
        )
        if image_range is None:
            return None
        if (
            image_range[1] < plane_bounds[0, parameter_axis]
            or image_range[0] > plane_bounds[1, parameter_axis]
        ):
            return SurfaceIntersectionResult()
    arcs = _isoline_rectangle_arcs(
        uv_center_source, uv_cosine_source, uv_sine_source, plane_bounds, angle_lower
    )
    if arcs is None:
        return _unresolved_surface(first, second, "continuation")
    if not arcs:
        return SurfaceIntersectionResult()
    return _certify_revolution_isoline_atlas(
        first,
        second,
        policy,
        plane_is_first,
        plane_region,
        plane_bounds,
        uv_center_source,
        uv_cosine_source,
        uv_sine_source,
        parameter,
        parameter_enclosure,
        profile_range,
        angle_range,
        arcs,
    )


def _certify_revolution_isoline_atlas(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    plane_is_first: bool,
    plane_region: SurfaceRegion,
    plane_bounds: np.ndarray,
    uv_center_source: tuple[ExactScalar, ExactScalar],
    uv_cosine_source: tuple[ExactScalar, ExactScalar],
    uv_sine_source: tuple[ExactScalar, ExactScalar],
    parameter: float,
    parameter_enclosure: tuple[float, float],
    profile_range: tuple[float, float],
    angle_range: tuple[float, float],
    arcs: tuple[_IsolineArc, ...] | Literal["full"],
    /,
) -> IntersectionCurve | SurfaceIntersectionResult:
    """Certify confined chart representatives and fixed trim roots for each arc."""
    profile_lower, profile_upper = profile_range
    angle_lower, angle_upper = angle_range
    parameter_lower, parameter_upper = parameter_enclosure

    chart_axis = 2 if plane_is_first else 0
    profile_chart_lower = parameter_lower
    profile_chart_upper = parameter_upper
    # A trimmed arc's chart boxes enclose the arc's own plane image; the whole
    # plane chart would make every enclosure of the arc cover the face.
    trimmed = False

    def point_at(angle: float, /) -> np.ndarray:
        cosine, sine = math.cos(angle), math.sin(angle)
        plane_uv = tuple(
            float(uv_center_source[index])
            + float(uv_cosine_source[index]) * cosine
            + float(uv_sine_source[index]) * sine
            for index in range(2)
        )
        revolution_uv = (angle, parameter)
        return np.asarray(
            (*plane_uv, *revolution_uv)
            if plane_is_first
            else (*revolution_uv, *plane_uv),
            dtype=np.float64,
        )

    def box_for(
        lower_angle: float, upper_angle: float, /
    ) -> tuple[np.ndarray, np.ndarray]:
        plane_lower = np.asarray(plane_region.parameter_box[0], dtype=np.float64)
        plane_upper = np.asarray(plane_region.parameter_box[1], dtype=np.float64)
        if trimmed:
            harmonic = [
                _plane_cylinder_harmonic_interval(
                    uv_center_source[index],
                    uv_cosine_source[index],
                    uv_sine_source[index],
                    lower_angle,
                    upper_angle,
                )
                for index in range(2)
            ]
            plane_lower = np.asarray([value[0] for value in harmonic])
            plane_upper = np.asarray([value[1] for value in harmonic])
        if plane_is_first:
            lower = np.asarray(
                (plane_lower[0], plane_lower[1], lower_angle, profile_chart_lower),
                dtype=np.float64,
            )
            upper = np.asarray(
                (plane_upper[0], plane_upper[1], upper_angle, profile_chart_upper),
                dtype=np.float64,
            )
        else:
            lower = np.asarray(
                (lower_angle, profile_chart_lower, plane_lower[0], plane_lower[1]),
                dtype=np.float64,
            )
            upper = np.asarray(
                (upper_angle, profile_chart_upper, plane_upper[0], plane_upper[1]),
                dtype=np.float64,
            )
        return lower, upper

    initial_pad = max(
        policy.relative_probe * max(1.0, abs(parameter)),
        128.0 * np.finfo(np.float64).eps * max(1.0, abs(parameter)),
    )
    maximum_pad = max(
        abs(parameter_lower - profile_lower),
        abs(profile_upper - parameter_upper),
    )
    plane_offset = 0 if plane_is_first else 2

    def inner_angle(angle: float, step: float, limit: float, /) -> float | None:
        # The float that represents a trim crossing lies on the arc's side, so
        # the chart endpoint stays inside the plane chart it is authored in;
        # the search ends only past the arc's other end.
        while True:
            angle = float(np.nextafter(angle, step))
            if (angle >= limit) if step > 0 else (angle <= limit):
                return None
            plane_uv = point_at(angle)[plane_offset : plane_offset + 2]
            if np.all(plane_uv >= plane_bounds[0]) and np.all(
                plane_uv <= plane_bounds[1]
            ):
                return angle

    def certified_branch(
        arc: _IsolineArc | None, /
    ) -> IntersectionCurve | SurfaceIntersectionResult:
        nonlocal profile_chart_lower, profile_chart_upper, trimmed
        trimmed = arc is not None
        end_nodes: tuple[tuple[int, float], tuple[int, float]] | None = None
        if arc is None:
            theta_lower, theta_upper = angle_lower, angle_upper
        else:
            start = inner_angle(
                arc.start_upper,
                np.inf,
                angle_upper if arc.across_seam else arc.end_lower,
            )
            end = inner_angle(
                arc.end_lower,
                -np.inf,
                angle_lower if arc.across_seam else arc.start_upper,
            )
            if (
                start is None
                or end is None
                or not (arc.across_seam or start < end)
                or (arc.across_seam and not (end < angle_upper and angle_lower < start))
            ):
                return _unresolved_surface(first, second, "continuation")
            theta_lower, theta_upper = start, end
            end_nodes = (
                (plane_offset + arc.start_axis, arc.start_value),
                (plane_offset + arc.end_axis, arc.end_value),
            )
        pad = initial_pad
        while True:
            profile_chart_lower = max(profile_lower, parameter_lower - pad)
            profile_chart_upper = min(profile_upper, parameter_upper + pad)
            curve = _angular_surface_branch(
                first,
                second,
                chart_axis,
                theta_lower,
                theta_upper,
                policy,
                point_at,
                box_for,
                closed=arc is None,
                start_kind="closed" if arc is None else "boundary",
                end_kind="closed" if arc is None else "boundary",
                end_nodes=end_nodes,
                interior_nodes=(
                    ()
                    if arc is None
                    else tuple(
                        (angle, plane_offset + axis, value)
                        for angle, axis, value in arc.touches
                    )
                ),
                seam=(
                    (angle_lower, angle_upper)
                    if arc is not None and arc.across_seam
                    else None
                ),
            )
            if curve is not None:
                return curve
            if pad >= maximum_pad:
                return _unresolved_surface(first, second, "resolution")
            next_pad = min(2.0 * pad, maximum_pad)
            if next_pad <= pad:
                return _unresolved_surface(first, second, "resolution")
            pad = next_pad

    if arcs == "full":
        return certified_branch(None)
    curves = []
    for arc in arcs:
        branch = certified_branch(arc)
        if isinstance(branch, SurfaceIntersectionResult):
            return branch
        curves.append(branch)
    return SurfaceIntersectionResult(curves=tuple(curves))


def _revolution_plane_line_circle(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    """Intersect a straight-profile revolution with a plane normal to its axis.

    The plane meets the profile line at one exact rational parameter, whose
    revolution isoline is the complete intersection circle.
    """
    from ._patches import ExactLineCurve, LineCurve, RevolutionSurface

    if isinstance(first.patch, RevolutionSurface) and isinstance(
        second.patch, PlanePatch
    ):
        revolution, plane = first.patch, second.patch
        revolution_region, plane_region, plane_is_first = first, second, False
    elif isinstance(first.patch, PlanePatch) and isinstance(
        second.patch, RevolutionSurface
    ):
        revolution, plane = second.patch, first.patch
        revolution_region, plane_region, plane_is_first = second, first, True
    else:
        return None
    profile = revolution.curve
    if isinstance(profile, LineCurve):
        origin_values, direction_values = profile.origin_exact, profile.direction_exact
    elif isinstance(profile, ExactLineCurve):
        origin_values = profile.first_exact
        direction_values = tuple(
            last - start
            for start, last in zip(profile.first_exact, profile.last_exact, strict=True)
        )
    else:
        return None
    if len(origin_values) != 3 or any(
        not isinstance(value, Fraction) for value in (*origin_values, *direction_values)
    ):
        return None
    origin = cast(tuple[Fraction, Fraction, Fraction], tuple(origin_values))
    direction = cast(tuple[Fraction, Fraction, Fraction], tuple(direction_values))
    axis_origin = rational_vector(np.asarray(revolution.axis_origin))
    axis = rational_vector(np.asarray(revolution.axis_direction))
    plane_origin = rational_vector(np.asarray(plane.origin))
    plane_normal = rational_cross(
        rational_vector(np.asarray(plane.first_axis)),
        rational_vector(np.asarray(plane.second_axis)),
    )
    if (
        rational_dot(axis, axis) != 1
        or all(value == 0 for value in plane_normal)
        or any(rational_cross(plane_normal, axis))
    ):
        return None
    height = rational_dot(
        tuple(plane_origin[index] - axis_origin[index] for index in range(3)), axis
    )
    rate = rational_dot(direction, axis)
    offset = height - rational_dot(
        tuple(origin[index] - axis_origin[index] for index in range(3)), axis
    )
    if rate == 0:
        return (
            SurfaceIntersectionResult()
            if offset != 0
            else _unresolved_surface(first, second, "singular")
        )
    box = np.asarray(revolution_region.parameter_box, dtype=np.float64)
    angle_lower, angle_upper = float(box[0, 0]), float(box[1, 0])
    period = revolution.periods[0]
    if (
        revolution.native_period_symbols()[0] != "two_pi"
        or period is None
        or Fraction.from_float(angle_upper) - Fraction.from_float(angle_lower)
        != Fraction.from_float(float(period))
    ):
        return _unresolved_surface(first, second, "continuation")
    profile_lower, profile_upper = float(box[0, 1]), float(box[1, 1])
    parameter = offset / rate
    if parameter < Fraction.from_float(profile_lower) or parameter > Fraction.from_float(
        profile_upper
    ):
        return SurfaceIntersectionResult()
    if parameter in (
        Fraction.from_float(profile_lower),
        Fraction.from_float(profile_upper),
    ):
        # A boundary isoline is a source edge, not an interior branch.
        return _unresolved_surface(first, second, "continuation")
    radial_vector = tuple(
        origin[index]
        + parameter * direction[index]
        - axis_origin[index]
        - height * axis[index]
        for index in range(3)
    )
    if all(value == 0 for value in radial_vector):
        return _unresolved_surface(first, second, "singular")
    branch = _revolution_plane_isoline(
        first,
        second,
        policy,
        plane_is_first=plane_is_first,
        plane_region=plane_region,
        axis_origin=axis_origin,
        axis=axis,
        height=height,
        radial_vector=radial_vector,
        parameter=float(parameter),
        parameter_enclosure=(fraction_down(parameter), fraction_up(parameter)),
        profile_range=(profile_lower, profile_upper),
        angle_range=(angle_lower, angle_upper),
    )
    if branch is None or isinstance(branch, SurfaceIntersectionResult):
        return branch
    return SurfaceIntersectionResult(curves=(branch,))


def _generator_on_chart_edge(
    line: tuple[ExactScalar, ExactScalar, ExactScalar],
    cylinder: tuple[Fraction, Fraction, Fraction],
    value: float,
    angle: Any,
    context: Any,
    /,
) -> bool:
    """Prove the generator at ``angle`` lies exactly on a plane chart edge.

    The generator's chart coordinate ``base + r cos t + s sin t`` equals the
    edge value and the plane equation ``a cos t + b sin t = h`` holds: two
    linear equations in ``(cos t, sin t)``. Their exact solution must be a
    unit vector whose angle is the generator's enclosed angle.
    """
    if not all(isinstance(item, Fraction) for item in line):
        return False
    base, radial, tangent = cast(tuple[Fraction, Fraction, Fraction], line)
    cosine_coefficient, sine_coefficient, offset = cylinder
    determinant = radial * sine_coefficient - tangent * cosine_coefficient
    if determinant == 0:
        return False
    target = Fraction.from_float(value) - base
    cosine = (target * sine_coefficient - tangent * offset) / determinant
    sine = (radial * offset - target * cosine_coefficient) / determinant
    if cosine * cosine + sine * sine != 1:
        return False

    def scalar(item: Fraction, /) -> Any:
        return context.mpf(item.numerator) / context.mpf(item.denominator)

    exact_angle = context.atan2(scalar(sine), scalar(cosine))
    turns = round(
        (0.5 * float(angle.a) + 0.5 * float(angle.b) - float(exact_angle.a)) / math.tau
    )
    exact_angle = exact_angle + turns * 2 * context.pi
    return bool(not (exact_angle.b < angle.a or angle.b < exact_angle.a))


type _GeneratorTrimBound = tuple[Any, int, float]


def _clip_revolution_generator(
    line_base: list[Any],
    uv_base: tuple[ExactScalar, ExactScalar],
    uv_radial: tuple[ExactScalar, ExactScalar],
    uv_tangent: tuple[ExactScalar, ExactScalar],
    uv_rate: tuple[ExactScalar, ExactScalar],
    harmonic: tuple[Fraction, Fraction, Fraction],
    plane_bounds: np.ndarray,
    angle: Any,
    context: Any,
    interval: Callable[[ExactScalar], Any],
    exact: Callable[[float], Any],
    profile_lower: float,
    profile_upper: float,
    chart_axis: int,
    plane_offset: int,
    /,
) -> (
    tuple[_GeneratorTrimBound, _GeneratorTrimBound, dict[int, float]]
    | Literal["outside"]
    | None
):
    """Isolate the uniquely binding lower and upper constraints on a generator."""
    lowers = [(exact(profile_lower), chart_axis, profile_lower)]
    uppers = [(exact(profile_upper), chart_axis, profile_upper)]
    outside = False
    on_edge: dict[int, float] = {}
    for index in range(2):
        rate = uv_rate[index]
        for edge in range(2):
            value = float(plane_bounds[edge, index])
            if rate == 0:
                gap = line_base[index] - exact(value)
                if gap.a <= 0 <= gap.b:
                    if _generator_on_chart_edge(
                        (uv_base[index], uv_radial[index], uv_tangent[index]),
                        harmonic,
                        value,
                        angle,
                        context,
                    ):
                        on_edge[index] = value
                        continue
                    return None
                if (gap.a > 0) == (edge == 1):
                    outside = True
                continue
            bound = (exact(value) - line_base[index]) / interval(rate)
            is_lower = (edge == 0) == (rate > 0)
            (lowers if is_lower else uppers).append((bound, plane_offset + index, value))
    if outside:
        return "outside"

    def binding(
        candidates: list[_GeneratorTrimBound], largest: bool, /
    ) -> _GeneratorTrimBound | None:
        ordered = sorted(candidates, key=lambda item: float(item[0].a), reverse=largest)
        first, second = ordered[0], ordered[1]
        separated = first[0].a > second[0].b if largest else first[0].b < second[0].a
        return first if separated else None

    start, stop = binding(lowers, True), binding(uppers, False)
    if start is None or stop is None:
        return None
    if stop[0].b < start[0].a:
        return "outside"
    if not start[0].b < stop[0].a:
        return None
    return start, stop, on_edge


def _revolution_plane_generator_lines(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    """Intersect a straight cylinder revolution with a plane parallel to its axis.

    The plane meets the cylinder in at most two generator lines at the angles
    solving ``a cos t + b sin t = h`` exactly (rational ``a``, ``b``, ``h``).
    Each line is affine in the profile parameter on the plane chart, so its
    trim against the plane rectangle and the profile range is decided by
    certified interval comparisons. A trimmed end fixes the exact coordinate
    of the edge it ends on: a plane chart edge value or a profile range end.
    """
    from ._patches import ExactLineCurve, LineCurve, RevolutionSurface

    if isinstance(first.patch, RevolutionSurface) and isinstance(
        second.patch, PlanePatch
    ):
        revolution, plane = first.patch, second.patch
        revolution_region, plane_region, plane_is_first = first, second, False
    elif isinstance(first.patch, PlanePatch) and isinstance(
        second.patch, RevolutionSurface
    ):
        revolution, plane = second.patch, first.patch
        revolution_region, plane_region, plane_is_first = second, first, True
    else:
        return None
    profile = revolution.curve
    if isinstance(profile, LineCurve):
        origin_values, direction_values = profile.origin_exact, profile.direction_exact
    elif isinstance(profile, ExactLineCurve):
        origin_values = profile.first_exact
        direction_values = tuple(
            last - start
            for start, last in zip(profile.first_exact, profile.last_exact, strict=True)
        )
    else:
        return None
    if len(origin_values) != 3 or any(
        not isinstance(value, Fraction) for value in (*origin_values, *direction_values)
    ):
        return None
    origin = cast(tuple[Fraction, Fraction, Fraction], tuple(origin_values))
    direction = cast(tuple[Fraction, Fraction, Fraction], tuple(direction_values))
    axis_origin = rational_vector(np.asarray(revolution.axis_origin))
    axis = rational_vector(np.asarray(revolution.axis_direction))
    plane_origin = rational_vector(np.asarray(plane.origin))
    plane_normal = rational_cross(
        rational_vector(np.asarray(plane.first_axis)),
        rational_vector(np.asarray(plane.second_axis)),
    )
    if (
        rational_dot(axis, axis) != 1
        or all(value == 0 for value in plane_normal)
        or rational_dot(plane_normal, axis) != 0
        or any(rational_cross(direction, axis))
        or all(value == 0 for value in direction)
    ):
        return None
    relative = tuple(origin[index] - axis_origin[index] for index in range(3))
    axial = rational_dot(relative, axis)
    radial = tuple(relative[index] - axial * axis[index] for index in range(3))
    if all(value == 0 for value in radial):
        return None
    tangent = rational_cross(axis, radial)
    box = np.asarray(revolution_region.parameter_box, dtype=np.float64)
    angle_lower, angle_upper = float(box[0, 0]), float(box[1, 0])
    profile_lower, profile_upper = float(box[0, 1]), float(box[1, 1])
    period = revolution.periods[0]
    if (
        revolution.native_period_symbols()[0] != "two_pi"
        or period is None
        or Fraction.from_float(angle_upper) - Fraction.from_float(angle_lower)
        != Fraction.from_float(float(period))
    ):
        return _unresolved_surface(first, second, "continuation")
    # The plane through ``plane_origin`` holds the axis direction, so only the
    # radial point ``cos t * radial + sin t * tangent`` decides incidence.
    cosine_coefficient = rational_dot(plane_normal, radial)
    sine_coefficient = rational_dot(plane_normal, tangent)
    offset = rational_dot(
        plane_normal,
        tuple(
            plane_origin[index] - axis_origin[index] - axial * axis[index]
            for index in range(3)
        ),
    )
    squared_amplitude = cosine_coefficient**2 + sine_coefficient**2
    if offset**2 > squared_amplitude:
        return SurfaceIntersectionResult()
    base_point = tuple(axis_origin[index] + axial * axis[index] for index in range(3))
    uv_base = _plane_chart_coordinates(plane, base_point, point=True)
    uv_radial = _plane_chart_coordinates(plane, radial, point=False)
    uv_tangent = _plane_chart_coordinates(plane, tangent, point=False)
    uv_rate = _plane_chart_coordinates(plane, direction, point=False)
    if uv_base is None or uv_radial is None or uv_tangent is None or uv_rate is None:
        return None
    plane_bounds = np.asarray(plane_region.parameter_box, dtype=np.float64)
    if offset**2 == squared_amplitude:
        return _tangent_generator_contact(
            first,
            second,
            revolution,
            plane_is_first,
            uv_base,
            uv_radial,
            uv_tangent,
            uv_rate,
            cosine_coefficient,
            sine_coefficient,
            offset,
            plane_bounds,
            profile_lower,
            profile_upper,
            angle_lower,
        )
    context = interval_context(80)

    def interval(value: ExactScalar, /) -> Any:
        lower, upper = coefficient_interval(value, bits=256)
        start = context.mpf(lower.numerator) / context.mpf(lower.denominator)
        stop = context.mpf(upper.numerator) / context.mpf(upper.denominator)
        return context.mpf([start.a, stop.b])

    def exact(value: float, /) -> Any:
        return interval(Fraction.from_float(value))

    amplitude = context.sqrt(interval(squared_amplitude))
    phase = context.atan2(interval(sine_coefficient), interval(cosine_coefficient))
    ratio = interval(offset) / amplitude
    half_width = context.atan2(context.sqrt(1 - ratio**2), ratio)
    window = exact(angle_lower)
    two_pi = 2 * context.pi
    revolution_offset = 2 if plane_is_first else 0
    plane_offset = 0 if plane_is_first else 2
    chart_axis = revolution_offset + 1
    curves = []
    for angle in (phase - half_width, phase + half_width):
        middle = 0.5 * float(angle.a) + 0.5 * float(angle.b)
        angle = angle - math.floor((middle - angle_lower) / math.tau) * two_pi
        if not (window.b < angle.a and angle.b < (window + two_pi).a):
            # A generator on the revolution seam is a source edge contact.
            return _unresolved_surface(first, second, "continuation")
        cosine, sine = context.cos(angle), context.sin(angle)
        line_base = [
            interval(uv_base[index])
            + interval(uv_radial[index]) * cosine
            + interval(uv_tangent[index]) * sine
            for index in range(2)
        ]
        trim = _clip_revolution_generator(
            line_base,
            uv_base,
            uv_radial,
            uv_tangent,
            uv_rate,
            (cosine_coefficient, sine_coefficient, offset),
            plane_bounds,
            angle,
            context,
            interval,
            exact,
            profile_lower,
            profile_upper,
            chart_axis,
            plane_offset,
        )
        if trim == "outside":
            continue
        if trim is None:
            return _unresolved_surface(first, second, "continuation")
        start, stop, on_edge = trim
        curve = _certify_revolution_generator(
            first,
            second,
            policy,
            plane_is_first,
            chart_axis,
            plane_offset,
            angle,
            line_base,
            uv_rate,
            on_edge,
            plane_bounds,
            profile_lower,
            profile_upper,
            start,
            stop,
        )
        if isinstance(curve, SurfaceIntersectionResult):
            return curve
        curves.append(curve)
    return SurfaceIntersectionResult(curves=tuple(curves))


def _certify_revolution_generator(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    plane_is_first: bool,
    chart_axis: int,
    plane_offset: int,
    angle: Any,
    line_base: list[Any],
    uv_rate: tuple[ExactScalar, ExactScalar],
    on_edge: dict[int, float],
    plane_bounds: np.ndarray,
    profile_lower: float,
    profile_upper: float,
    start: _GeneratorTrimBound,
    stop: _GeneratorTrimBound,
    /,
) -> IntersectionCurve | SurfaceIntersectionResult:
    angle_value = 0.5 * float(angle.a) + 0.5 * float(angle.b)
    # Chart boxes only need to contain the line and certify one root per
    # profile slice. The angle margin absorbs the Krawczyk coupling of the
    # constant angle to the chart's wide plane coordinates and the interval
    # spread of the source surfaces around the transcendental angle.
    margin = 2.0**-24 * max(1.0, abs(angle_value))
    angle_bounds = (
        float(np.nextafter(float(angle.a), -np.inf)) - margin,
        float(np.nextafter(float(angle.b), np.inf)) + margin,
    )
    base_bounds = [
        (
            float(np.nextafter(float(value.a), -np.inf)),
            float(np.nextafter(float(value.b), np.inf)),
        )
        for value in line_base
    ]
    rates = [float(uv_rate[index]) for index in range(2)]
    line_point: tuple[float, ...] = tuple(
        on_edge.get(index, 0.5 * (low + high))
        for index, (low, high) in enumerate(base_bounds)
    )

    def point_at(parameter: float, /) -> np.ndarray:
        plane_uv = tuple(
            line_point[index] + rates[index] * parameter for index in range(2)
        )
        revolution_uv = (angle_value, parameter)
        return np.asarray(
            (*plane_uv, *revolution_uv)
            if plane_is_first
            else (*revolution_uv, *plane_uv),
            dtype=np.float64,
        )

    def box_for(
        lower_parameter: float, upper_parameter: float, /
    ) -> tuple[np.ndarray, np.ndarray]:
        plane_lower, plane_upper = [], []
        for index in range(2):
            ends = [
                base_bounds[index][side] + rates[index] * parameter
                for side in range(2)
                for parameter in (lower_parameter, upper_parameter)
            ]
            # Plane coordinates move with the angle, and those that advance
            # with the profile parameter get the chart's own advance again
            # as slack: the Krawczyk image of a parameter chart overshoots
            # the exact image range by about that much.
            plane_margin = 2.0**-20 * max(1.0, abs(min(ends)), abs(max(ends))) + abs(
                rates[index]
            ) * (upper_parameter - lower_parameter)
            plane_lower.append(float(np.nextafter(min(ends) - plane_margin, -np.inf)))
            plane_upper.append(float(np.nextafter(max(ends) + plane_margin, np.inf)))
        revolution_lower = (angle_bounds[0], lower_parameter)
        revolution_upper = (angle_bounds[1], upper_parameter)
        if plane_is_first:
            return (
                np.asarray((*plane_lower, *revolution_lower), dtype=np.float64),
                np.asarray((*plane_upper, *revolution_upper), dtype=np.float64),
            )
        return (
            np.asarray((*revolution_lower, *plane_lower), dtype=np.float64),
            np.asarray((*revolution_upper, *plane_upper), dtype=np.float64),
        )

    def inner(
        bound: tuple[Any, int, float], step: float, limit: float, /
    ) -> float | None:
        # An exact profile end is its own representative; a plane edge
        # crossing is represented by the nearest float on the line's side,
        # searched up to the other end of the trimmed line.
        if bound[1] == chart_axis:
            return bound[2]
        parameter = float(bound[0].b if step > 0 else bound[0].a)
        while True:
            parameter = float(np.nextafter(parameter, step))
            if (parameter >= limit) if step > 0 else (parameter <= limit):
                return None
            plane_uv = point_at(parameter)[plane_offset : plane_offset + 2]
            if (
                np.all(plane_uv >= plane_bounds[0])
                and np.all(plane_uv <= plane_bounds[1])
                and profile_lower <= parameter <= profile_upper
            ):
                return parameter

    start_parameter = inner(start, np.inf, float(stop[0].b))
    stop_parameter = inner(stop, -np.inf, float(start[0].a))
    if (
        start_parameter is None
        or stop_parameter is None
        or not start_parameter < stop_parameter
    ):
        return _unresolved_surface(first, second, "continuation")
    curve = _angular_surface_branch(
        first,
        second,
        chart_axis,
        start_parameter,
        stop_parameter,
        policy,
        point_at,
        box_for,
        closed=False,
        start_kind="boundary",
        end_kind="boundary",
        end_nodes=((start[1], start[2]), (stop[1], stop[2])),
    )
    if curve is None:
        return _unresolved_surface(first, second, "resolution")
    return curve


type _AxialTrimConstraint = tuple[Fraction, Fraction, Fraction, int | None, float]


def _axial_trim_constraints(
    alpha: Fraction,
    beta: Fraction,
    gamma: Fraction,
    slope: Fraction,
    constant_uv: tuple[Fraction, ...],
    lift_uv: tuple[Fraction, ...],
    radial_uv: tuple[Fraction, Fraction],
    tangent_uv: tuple[Fraction, Fraction],
    plane_region: SurfaceRegion,
    box: np.ndarray,
    plane_is_first: bool,
    /,
) -> list[_AxialTrimConstraint]:
    """Encode the exact asymptote and endpoint trim inequalities."""
    sign = 1 if gamma > 0 else -1
    plane_bounds = np.asarray(plane_region.parameter_box, dtype=np.float64)
    revolution_offset = 0 if plane_is_first is False else 2
    plane_offset = 2 - revolution_offset
    profile_axis = revolution_offset + 1
    # Each tuple encodes a harmonic and the exact endpoint coordinate, if any.
    constraints: list[_AxialTrimConstraint] = [
        (sign * alpha, sign * beta, Fraction(0), None, 0.0)
    ]
    for index in range(2):
        for edge, orientation in ((0, 1), (1, -1)):
            value = float(plane_bounds[edge, index])
            gap = constant_uv[index] - Fraction.from_float(value)
            constraints.append(
                (
                    orientation * sign * (gap * alpha + gamma * radial_uv[index]),
                    orientation * sign * (gap * beta + gamma * tangent_uv[index]),
                    orientation * sign * gamma * lift_uv[index],
                    plane_offset + index,
                    value,
                )
            )
    for edge, orientation in ((0, 1), (1, -1)):
        value = float(box[edge, 1])
        bound = 1 + slope * Fraction.from_float(value)
        # v >= v_lower is s >= s_lower when the slope is positive.
        direction_sign = orientation * (1 if slope > 0 else -1)
        constraints.append(
            (
                -direction_sign * sign * bound * alpha,
                -direction_sign * sign * bound * beta,
                direction_sign * sign * gamma,
                profile_axis,
                value,
            )
        )
    return constraints


def _isolate_axial_trim_events(
    constraints: list[_AxialTrimConstraint],
    angle_lower: float,
    context: Any,
    interval: Callable[[Fraction], Any],
    /,
) -> tuple[
    list[tuple[Any, int | None, float]], Literal["singular", "continuation"] | None
]:
    """Isolate non-tangent trim crossings strictly within one native turn."""
    window = interval(Fraction.from_float(angle_lower))
    two_pi = 2 * context.pi
    events: list[tuple[Any, int | None, float]] = []
    for a, b, c, fixed, value in constraints:
        squared = a * a + b * b
        if squared == 0:
            if c == 0:
                return events, "singular"
            continue
        if c * c > squared:
            continue
        if c * c == squared:
            return events, "singular"
        phase = context.atan2(interval(b), interval(a))
        ratio = -interval(c) / context.sqrt(interval(squared))
        width = context.atan2(context.sqrt(1 - ratio**2), ratio)
        for angle in (phase - width, phase + width):
            middle = 0.5 * float(angle.a) + 0.5 * float(angle.b)
            placed = angle - math.floor((middle - angle_lower) / math.tau) * two_pi
            if not (window.b < placed.a and placed.b < (window + two_pi).a):
                return events, "continuation"
            events.append((placed, fixed, value))
    events.sort(key=lambda event: float(event[0].a))
    if any(
        not events[index][0].b < events[index + 1][0].a
        for index in range(len(events) - 1)
    ):
        return events, "continuation"
    return events, None


def _tangent_generator_contact(
    first: SurfaceRegion,
    second: SurfaceRegion,
    revolution: AbstractSurfacePatch,
    plane_is_first: bool,
    uv_base: tuple[ExactScalar, ExactScalar],
    uv_radial: tuple[ExactScalar, ExactScalar],
    uv_tangent: tuple[ExactScalar, ExactScalar],
    uv_rate: tuple[ExactScalar, ExactScalar],
    cosine_coefficient: Fraction,
    sine_coefficient: Fraction,
    offset: Fraction,
    plane_bounds: np.ndarray,
    profile_lower: float,
    profile_upper: float,
    angle_lower: float,
    /,
) -> SurfaceIntersectionResult:
    # A tangent plane touches along the one generator at the exact unit
    # direction (a, b) / h. Only a touch outside the trimmed plane chart
    # and profile range is proved empty here.
    touch = [
        uv_base[index]
        + (cosine_coefficient * uv_radial[index] + sine_coefficient * uv_tangent[index])
        / offset
        for index in range(2)
    ]
    touch_rates = [uv_rate[index] for index in range(2)]
    if not all(isinstance(value, Fraction) for value in (*touch, *touch_rates)):
        return _unresolved_surface(first, second, "singular")
    lowest = Fraction.from_float(profile_lower)
    highest = Fraction.from_float(profile_upper)
    for index in range(2):
        base = cast(Fraction, touch[index])
        rate = cast(Fraction, touch_rates[index])
        edge_lower = Fraction.from_float(float(plane_bounds[0, index]))
        edge_upper = Fraction.from_float(float(plane_bounds[1, index]))
        if rate == 0:
            if not edge_lower <= base <= edge_upper:
                return SurfaceIntersectionResult()
            continue
        ends = sorted(((edge_lower - base) / rate, (edge_upper - base) / rate))
        lowest, highest = max(lowest, ends[0]), min(highest, ends[1])
    if lowest > highest:
        return SurfaceIntersectionResult()
    # The cylinder lies on one side of its tangent plane, so the contact
    # never crosses material: it is a typed tangent-curve contact with the
    # exact touching generator, not a branch.
    cosine_value = cosine_coefficient / offset
    sine_value = sine_coefficient / offset
    touch_angle = math.atan2(float(sine_value), float(cosine_value))
    touch_angle += math.ceil((angle_lower - touch_angle) / math.tau) * math.tau
    segment = [lowest, highest]
    plane_points = [
        [
            float(cast(Fraction, touch[index]) + rate_value * value)
            for index, rate_value in enumerate(
                cast(Fraction, rate_item) for rate_item in touch_rates
            )
        ]
        for value in segment
    ]
    middle = [0.5 * (start + stop) for start, stop in zip(*plane_points, strict=True)]
    profile_middle = 0.5 * (float(lowest) + float(highest))
    revolution_values = (touch_angle, profile_middle)
    revolution_lower = (touch_angle, float(lowest))
    revolution_upper = (touch_angle, float(highest))
    plane_lower = [min(start, stop) for start, stop in zip(*plane_points, strict=True)]
    plane_upper = [max(start, stop) for start, stop in zip(*plane_points, strict=True)]

    def ordered(
        plane_part: Sequence[float], revolution_part: Sequence[float]
    ) -> np.ndarray:
        values = (
            (*plane_part, *revolution_part)
            if plane_is_first
            else (*revolution_part, *plane_part)
        )
        return np.asarray(values, dtype=np.float64)

    contact_point = eval_surface_patch_host(
        revolution,
        np.asarray((revolution_values,), dtype=np.float64),
    )[0]
    contact = ParametricIntersectionPoint(
        kind="tangent_curve",
        certificate="analytic-contact",
        parameters=ordered(middle, revolution_values),
        parameter_lower=np.nextafter(ordered(plane_lower, revolution_lower), -np.inf),
        parameter_upper=np.nextafter(ordered(plane_upper, revolution_upper), np.inf),
        point=contact_point,
        gap_bound=0.0,
        condition_estimate=float("inf"),
        branch_count=0,
        root_id=canonical_fingerprint(
            {
                "kind": "plane-cylinder-exact-tangent-generator",
                "first": first.identity_payload(),
                "second": second.identity_payload(),
                "direction": (
                    (cosine_value.numerator, cosine_value.denominator),
                    (sine_value.numerator, sine_value.denominator),
                ),
                "profile": (
                    (lowest.numerator, lowest.denominator),
                    (highest.numerator, highest.denominator),
                ),
            }
        ),
    )
    return SurfaceIntersectionResult(points=(contact,))


def _exact_ruled_cap_parameter(
    ruled: RuledSurface, plane: PlanePatch, /
) -> Fraction | None:
    from ...discretization._exact_algebraic_geometry import rational_coefficient
    from ._patches import ConicRootLinePCurve, SurfaceMappedCurve

    first_rail, second_rail = ruled.first, ruled.second
    if not isinstance(first_rail, SurfaceMappedCurve) or not isinstance(
        second_rail, SurfaceMappedCurve
    ):
        return None
    normal = rational_cross(
        rational_vector(np.asarray(plane.first_axis)),
        rational_vector(np.asarray(plane.second_axis)),
    )
    plane_origin = rational_vector(np.asarray(plane.origin))

    def dot(left: Sequence[ExactScalar], right: Sequence[ExactScalar], /) -> ExactScalar:
        return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))

    source_data = []
    for rail in (first_rail, second_rail):
        source, patch = rail.pcurve, rail.surface
        if not isinstance(patch, CylinderPatch) or not isinstance(
            source, ConicRootLinePCurve
        ):
            return None
        if (
            dot(normal, patch.first_axis_exact) != 0
            or dot(normal, patch.second_axis_exact) != 0
        ):
            return None
        speed = tuple(source.height_direction_exact * value for value in patch.axis_exact)
        origin = tuple(
            patch.origin_exact[axis]
            + source.height_origin_exact * patch.axis_exact[axis]
            - plane_origin[axis]
            for axis in range(3)
        )
        source_data.append((dot(normal, origin), dot(normal, speed)))
    if source_data[0][1] == 0 or source_data[0][1] != source_data[1][1]:
        return None
    try:
        source_parameter = rational_coefficient(
            -source_data[0][0] / source_data[0][1],
            role="ruled cap plane source parameter",
        )
        second_parameter = rational_coefficient(
            -source_data[1][0] / source_data[1][1],
            role="ruled cap plane source parameter",
        )
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return source_parameter if source_parameter == second_parameter else None


def _certify_axial_trim_arcs(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    chart_axis: int,
    angle_lower: float,
    angle_upper: float,
    events: list[tuple[Any, int | None, float]],
    context: Any,
    two_pi: Any,
    inside: Callable[[Any], bool | None],
    point_at: Callable[[float], np.ndarray],
    box_for: Callable[[float, float], tuple[np.ndarray, np.ndarray]],
    /,
) -> SurfaceIntersectionResult:
    """Resolve signs between isolated roots and certify the resulting trimmed charts."""

    def inner(angle: Any, step: float, limit: float, /) -> float | None:
        # The representative float of a trim crossing lies inside the arc,
        # searched up to the arc's other end.
        value = float(angle.b if step > 0 else angle.a)
        while True:
            value = float(np.nextafter(value, step))
            if (value >= limit) if step > 0 else (value <= limit):
                return None
            if inside(context.mpf(value)):
                return value

    curves = []
    for index, (start, start_fixed, start_value) in enumerate(events):
        across_seam = index == len(events) - 1
        end, end_fixed, end_value = events[(index + 1) % len(events)]
        stop = end + (two_pi if across_seam else 0)
        state = None
        for weight in (0.5, 0.381966, 0.618034, 0.25, 0.75):
            state = inside(start + weight * (stop - start))
            if state is not None:
                break
        if state is None:
            return _unresolved_surface(first, second, "continuation")
        if not state:
            continue
        if start_fixed is None or end_fixed is None:
            # The section leaves through the axis-parallel asymptote only
            # where the profile range is unbounded.
            return _unresolved_surface(first, second, "continuation")
        theta_lower = inner(start, np.inf, angle_upper if across_seam else float(end.b))
        theta_upper = inner(end, -np.inf, angle_lower if across_seam else float(start.a))
        if (
            theta_lower is None
            or theta_upper is None
            or not (across_seam or theta_lower < theta_upper)
        ):
            return _unresolved_surface(first, second, "continuation")
        curve = _angular_surface_branch(
            first,
            second,
            chart_axis,
            theta_lower,
            theta_upper,
            policy,
            point_at,
            box_for,
            closed=False,
            start_kind="boundary",
            end_kind="boundary",
            end_nodes=((start_fixed, start_value), (end_fixed, end_value)),
            seam=(angle_lower, angle_upper) if across_seam else None,
        )
        if curve is None:
            return _unresolved_surface(first, second, "resolution")
        curves.append(curve)
    return SurfaceIntersectionResult(curves=tuple(curves))


def _axial_section_chart_maps(
    alpha: Fraction,
    beta: Fraction,
    gamma: Fraction,
    slope: Fraction,
    constant_uv: tuple[Fraction, ...],
    lift_uv: tuple[Fraction, ...],
    radial_uv: tuple[Fraction, Fraction],
    tangent_uv: tuple[Fraction, Fraction],
    plane_is_first: bool,
    context: Any,
    interval: Callable[[Fraction], Any],
    /,
) -> tuple[
    Callable[[float], np.ndarray],
    Callable[[float, float], tuple[np.ndarray, np.ndarray]],
]:
    """Bind an exact conic section graph and its outward source chart image."""

    def scalars(cosine: Any, sine: Any, /) -> tuple[Any, Any, Any]:
        g = interval(alpha) * cosine + interval(beta) * sine
        s = interval(gamma) / g
        plane = tuple(
            interval(constant_uv[index])
            + s
            * (
                interval(lift_uv[index])
                + interval(radial_uv[index]) * cosine
                + interval(tangent_uv[index]) * sine
            )
            for index in range(2)
        )
        return plane[0], plane[1], (s - 1) / interval(slope)

    def point_at(angle: float, /) -> np.ndarray:
        values = scalars(context.cos(context.mpf(angle)), context.sin(context.mpf(angle)))
        plane_uv = (float(values[0].mid), float(values[1].mid))
        revolution_uv = (angle, float(values[2].mid))
        return np.asarray(
            (*plane_uv, *revolution_uv)
            if plane_is_first
            else (*revolution_uv, *plane_uv),
            dtype=np.float64,
        )

    def box_for(
        lower_angle: float, upper_angle: float, /
    ) -> tuple[np.ndarray, np.ndarray]:
        span = context.mpf([lower_angle, upper_angle])
        values = scalars(context.cos(span), context.sin(span))
        lows = [float(np.nextafter(float(value.a), -np.inf)) for value in values]
        highs = [float(np.nextafter(float(value.b), np.inf)) for value in values]
        plane_lower, plane_upper = lows[:2], highs[:2]
        revolution_lower = (lower_angle, lows[2])
        revolution_upper = (upper_angle, highs[2])
        if plane_is_first:
            return (
                np.asarray((*plane_lower, *revolution_lower), dtype=np.float64),
                np.asarray((*plane_upper, *revolution_upper), dtype=np.float64),
            )
        return (
            np.asarray((*revolution_lower, *plane_lower), dtype=np.float64),
            np.asarray((*revolution_upper, *plane_upper), dtype=np.float64),
        )

    return point_at, box_for


def _revolution_plane_axial_sections(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    """Intersect a straight slanted revolution (a cone) with a plane holding its axis direction.

    The cone point is ``O + (a0 + a1 v) k + s (cos t r + sin t (k x r))`` with
    ``s = 1 + l v``; on the plane ``s (alpha cos t + beta sin t) = gamma``. Off
    the axis (``gamma != 0``) the section is a graph ``s = gamma / g(t)`` over
    the angle, and every trim constraint (a plane chart edge value or a profile
    end) multiplied by ``g`` becomes an exact harmonic sign condition
    ``A cos t + B sin t + C``. Their roots split the angle circle; one
    interval sample per piece decides it, and each inside piece is an angular
    branch whose ends fix the exact coordinate of the constraint they meet.
    """
    from ._patches import ExactLineCurve, LineCurve, RevolutionSurface

    if isinstance(first.patch, RevolutionSurface) and isinstance(
        second.patch, PlanePatch
    ):
        revolution, plane = first.patch, second.patch
        revolution_region, plane_region, plane_is_first = first, second, False
    elif isinstance(first.patch, PlanePatch) and isinstance(
        second.patch, RevolutionSurface
    ):
        revolution, plane = second.patch, first.patch
        revolution_region, plane_region, plane_is_first = second, first, True
    else:
        return None
    profile = revolution.curve
    if isinstance(profile, LineCurve):
        origin_values, direction_values = profile.origin_exact, profile.direction_exact
    elif isinstance(profile, ExactLineCurve):
        origin_values = profile.first_exact
        direction_values = tuple(
            last - start
            for start, last in zip(profile.first_exact, profile.last_exact, strict=True)
        )
    else:
        return None
    if len(origin_values) != 3 or any(
        not isinstance(value, Fraction) for value in (*origin_values, *direction_values)
    ):
        return None
    origin = cast(tuple[Fraction, ...], tuple(origin_values))
    direction = cast(tuple[Fraction, ...], tuple(direction_values))
    axis_origin = rational_vector(np.asarray(revolution.axis_origin))
    axis = rational_vector(np.asarray(revolution.axis_direction))
    plane_origin = rational_vector(np.asarray(plane.origin))
    normal = rational_cross(
        rational_vector(np.asarray(plane.first_axis)),
        rational_vector(np.asarray(plane.second_axis)),
    )
    if (
        rational_dot(axis, axis) != 1
        or all(value == 0 for value in normal)
        or rational_dot(normal, axis) != 0
    ):
        return None
    relative = tuple(origin[index] - axis_origin[index] for index in range(3))
    axial_origin = rational_dot(relative, axis)
    axial_rate = rational_dot(direction, axis)
    radial = tuple(relative[index] - axial_origin * axis[index] for index in range(3))
    radial_rate = tuple(direction[index] - axial_rate * axis[index] for index in range(3))
    squared_radius = rational_dot(radial, radial)
    if squared_radius == 0:
        return None
    slope = rational_dot(radial_rate, radial) / squared_radius
    if slope == 0 or any(
        radial_rate[index] != slope * radial[index] for index in range(3)
    ):
        # An axial profile is a cylinder; a profile leaving its meridian
        # half-plane is not a cone of this form.
        return None
    tangent = rational_cross(axis, radial)
    alpha = rational_dot(normal, radial)
    beta = rational_dot(normal, tangent)
    gamma = rational_dot(
        normal, tuple(plane_origin[index] - axis_origin[index] for index in range(3))
    )
    box = np.asarray(revolution_region.parameter_box, dtype=np.float64)
    if gamma == 0 or any(
        1 + slope * Fraction.from_float(float(box[edge, 1])) <= 0 for edge in range(2)
    ):
        # A plane through the axis, or a face reaching the apex.
        return _unresolved_surface(first, second, "continuation")
    angle_lower, angle_upper = float(box[0, 0]), float(box[1, 0])
    period = revolution.periods[0]
    if (
        revolution.native_period_symbols()[0] != "two_pi"
        or period is None
        or Fraction.from_float(angle_upper) - Fraction.from_float(angle_lower)
        != Fraction.from_float(float(period))
    ):
        return _unresolved_surface(first, second, "continuation")
    uv_offset = _plane_chart_coordinates(
        plane,
        tuple(axis_origin[index] - plane_origin[index] for index in range(3)),
        point=False,
    )
    uv_axis = _plane_chart_coordinates(plane, axis, point=False)
    uv_radial = _plane_chart_coordinates(plane, radial, point=False)
    uv_tangent = _plane_chart_coordinates(plane, tangent, point=False)
    if (
        uv_offset is None
        or uv_axis is None
        or uv_radial is None
        or uv_tangent is None
        or not all(
            isinstance(value, Fraction)
            for value in (*uv_offset, *uv_axis, *uv_radial, *uv_tangent)
        )
    ):
        return None
    offset_uv = cast(tuple[Fraction, Fraction], uv_offset)
    axis_uv = cast(tuple[Fraction, Fraction], uv_axis)
    radial_uv = cast(tuple[Fraction, Fraction], uv_radial)
    tangent_uv = cast(tuple[Fraction, Fraction], uv_tangent)
    # uv_i = K_i + s (c_i + cos t radial_i + sin t tangent_i) with s = gamma / g.
    rise = axial_rate / slope
    constant_uv = tuple(
        offset_uv[index] + (axial_origin - rise) * axis_uv[index] for index in range(2)
    )
    lift_uv = tuple(rise * axis_uv[index] for index in range(2))
    chart_axis = 2 if plane_is_first else 0
    constraints = _axial_trim_constraints(
        alpha,
        beta,
        gamma,
        slope,
        constant_uv,
        lift_uv,
        radial_uv,
        tangent_uv,
        plane_region,
        box,
        plane_is_first,
    )
    context = interval_context(80)

    def interval(value: Fraction, /) -> Any:
        return context.mpf(value.numerator) / context.mpf(value.denominator)

    two_pi = 2 * context.pi
    events, refusal = _isolate_axial_trim_events(
        constraints, angle_lower, context, interval
    )
    if refusal is not None:
        return _unresolved_surface(first, second, refusal)

    def inside(angle: Any, /) -> bool | None:
        cosine, sine = context.cos(angle), context.sin(angle)
        decided = True
        for a, b, c, _, _ in constraints:
            value = interval(a) * cosine + interval(b) * sine + interval(c)
            if value.b < 0:
                return False
            if not value.a > 0:
                decided = False
        return True if decided else None

    point_at, box_for = _axial_section_chart_maps(
        alpha,
        beta,
        gamma,
        slope,
        constant_uv,
        lift_uv,
        radial_uv,
        tangent_uv,
        plane_is_first,
        context,
        interval,
    )

    return _certify_axial_trim_arcs(
        first,
        second,
        policy,
        chart_axis,
        angle_lower,
        angle_upper,
        events,
        context,
        two_pi,
        inside,
        point_at,
        box_for,
    )


def _intersect_meridian_lines(
    first_origin: tuple[Fraction, ...],
    first_direction: tuple[Fraction, ...],
    second_origin: tuple[Fraction, ...],
    second_direction: tuple[Fraction, ...],
    /,
) -> tuple[Fraction, Fraction, tuple[Fraction, ...]] | None:
    """Solve a nonsingular two-coordinate minor, then verify all three equations."""
    delta = tuple(second_origin[axis] - first_origin[axis] for axis in range(3))
    for first_axis in range(3):
        for second_axis in range(first_axis + 1, 3):
            determinant = (
                first_direction[first_axis] * -second_direction[second_axis]
                - first_direction[second_axis] * -second_direction[first_axis]
            )
            if determinant == 0:
                continue
            first_parameter = (
                delta[first_axis] * -second_direction[second_axis]
                - delta[second_axis] * -second_direction[first_axis]
            ) / determinant
            second_parameter = (
                first_direction[first_axis] * delta[second_axis]
                - first_direction[second_axis] * delta[first_axis]
            ) / determinant
            first_point = tuple(
                first_origin[axis] + first_parameter * first_direction[axis]
                for axis in range(3)
            )
            second_point = tuple(
                second_origin[axis] + second_parameter * second_direction[axis]
                for axis in range(3)
            )
            if first_point == second_point:
                return first_parameter, second_parameter, first_point
            return None
    return None


def _certify_coaxial_revolution_atlas(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    first_box: np.ndarray,
    profile_a: tuple[Fraction, ...],
    profile_b: tuple[Fraction, ...],
    branches: list[tuple[Fraction, Fraction, float]],
    /,
) -> SurfaceIntersectionResult:
    """Certify regular angular charts and their closing native deck."""
    from ._intersection_curve import _PreparedPair

    pair = SurfacePairSystem(first.patch, second.patch)

    prepared = _PreparedPair(pair)
    theta_lower = float(first_box[0, 0])
    theta_upper = float(first_box[1, 0])
    curves: list[IntersectionCurve] = []
    for parameter_a, parameter_b, phase in branches:
        radius_a = max(
            128.0 * np.finfo(np.float64).eps * (1.0 + abs(float(parameter_a))),
            min(
                policy.relative_probe,
                0.25 * float(profile_a[1] - profile_a[0]),
            ),
        )
        radius_b = max(
            128.0 * np.finfo(np.float64).eps * (1.0 + abs(float(parameter_b))),
            min(
                policy.relative_probe,
                0.25 * float(profile_b[1] - profile_b[0]),
            ),
        )
        resolution_margin = policy.relative_resolution * max(
            1.0, abs(theta_upper), abs(phase)
        )
        initial = [
            (
                theta_lower + (theta_upper - theta_lower) * index / 4.0,
                theta_lower + (theta_upper - theta_lower) * (index + 1) / 4.0,
            )
            for index in range(4)
        ]
        pending = list(initial)
        chart_data: list[
            tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        while pending:
            lower_angle, upper_angle = pending.pop()
            # The second angle follows the chart angle with unit slope, so a
            # Krawczyk image wider than the chart by O(width * profile radius)
            # fits a margin proportional to the chart, as in an angular branch;
            # a fixed resolution margin would force charts of that order.
            angle_margin = max(0.25 * (upper_angle - lower_angle), resolution_margin)
            start = np.asarray(
                (
                    lower_angle,
                    float(parameter_a),
                    lower_angle + phase,
                    float(parameter_b),
                ),
                dtype=np.float64,
            )
            end = np.asarray(
                (
                    upper_angle,
                    float(parameter_a),
                    upper_angle + phase,
                    float(parameter_b),
                ),
                dtype=np.float64,
            )
            lower = np.asarray(
                (
                    lower_angle,
                    float(parameter_a) - radius_a,
                    lower_angle + phase - angle_margin,
                    float(parameter_b) - radius_b,
                ),
                dtype=np.float64,
            )
            upper = np.asarray(
                (
                    upper_angle,
                    float(parameter_a) + radius_a,
                    upper_angle + phase + angle_margin,
                    float(parameter_b) + radius_b,
                ),
                dtype=np.float64,
            )
            witness = krawczyk(
                prepared,
                lower[None],
                upper[None],
                parameter_axis=0,
            )
            if bool(witness.certified[0]):
                chart_data.append((lower_angle, upper_angle, start, end, lower, upper))
                continue
            middle = lower_angle + 0.5 * (upper_angle - lower_angle)
            if not lower_angle < middle < upper_angle:
                return _unresolved_surface(first, second, "resolution")
            pending.append((lower_angle, middle))
            pending.append((middle, upper_angle))
        chart_data.sort(key=lambda item: item[0])
        nodes = [theta_lower] + [segment[1] for segment in chart_data[:-1]]
        nodes.append(theta_lower)
        node_lower: list[np.ndarray] = []
        node_upper: list[np.ndarray] = []
        for node_index, node in enumerate(nodes):
            reference_angle = theta_lower if node_index == len(nodes) - 1 else node
            reference = np.asarray(
                (
                    reference_angle,
                    float(parameter_a),
                    reference_angle + phase,
                    float(parameter_b),
                ),
                dtype=np.float64,
            )
            box = _surface_branch_node_box(pair, reference, 0, reference_angle, policy)
            if box is None:
                return _unresolved_surface(first, second, "resolution")
            node_lower.append(box[0])
            node_upper.append(box[1])
        node_shifts = np.zeros((len(nodes), 2, 4), dtype=np.int32)
        node_shifts[-1, 0, 0] = 1
        node_shifts[-1, 0, 2] = 1
        try:
            curves.append(
                IntersectionCurve(
                    first,
                    second,
                    chart_axes=np.zeros((len(chart_data),), dtype=np.int32),
                    chart_start=np.stack([item[2] for item in chart_data]),
                    chart_end=np.stack([item[3] for item in chart_data]),
                    chart_lower=np.stack([item[4] for item in chart_data]),
                    chart_upper=np.stack([item[5] for item in chart_data]),
                    node_axes=np.zeros((len(nodes),), dtype=np.int32),
                    node_values=np.asarray(nodes, dtype=np.float64),
                    node_lower=np.stack(node_lower),
                    node_upper=np.stack(node_upper),
                    node_period_shifts=node_shifts,
                    closed=True,
                    start_kind="closed",
                    end_kind="closed",
                )
            )
        except (ValueError, np.linalg.LinAlgError):
            return _unresolved_surface(first, second, "continuation")
    return SurfaceIntersectionResult(curves=curves)


def _coaxial_revolution_line_intersection(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    from ._patches import ExactLineCurve, LineCurve, RevolutionSurface

    if not isinstance(first.patch, RevolutionSurface) or not isinstance(
        second.patch, RevolutionSurface
    ):
        return None
    first_surface, second_surface = first.patch, second.patch
    if (
        first_surface.native_period_symbols()[0] != "two_pi"
        or second_surface.native_period_symbols()[0] != "two_pi"
        or first_surface.periods[0] is None
        or second_surface.periods[0] != first_surface.periods[0]
    ):
        return None
    first_box = np.asarray(first.parameter_box, dtype=np.float64)
    second_box = np.asarray(second.parameter_box, dtype=np.float64)
    period = Fraction.from_float(float(first_surface.periods[0]))
    if (
        Fraction.from_float(float(first_box[1, 0]))
        - Fraction.from_float(float(first_box[0, 0]))
        != period
        or Fraction.from_float(float(second_box[1, 0]))
        - Fraction.from_float(float(second_box[0, 0]))
        != period
        or Fraction.from_float(float(first_box[0, 0]))
        != Fraction.from_float(float(second_box[0, 0]))
    ):
        return None

    def profile_line(
        curve: AbstractCurve, /
    ) -> (
        tuple[
            tuple[Fraction, Fraction, Fraction],
            tuple[Fraction, Fraction, Fraction],
        ]
        | None
    ):
        if isinstance(curve, LineCurve):
            origin, direction = curve.origin_exact, curve.direction_exact
        elif isinstance(curve, ExactLineCurve):
            origin = curve.first_exact
            direction = tuple(
                last - first
                for first, last in zip(curve.first_exact, curve.last_exact, strict=True)
            )
        else:
            return None
        if (
            len(origin) != 3
            or len(direction) != 3
            or any(not isinstance(value, Fraction) for value in (*origin, *direction))
        ):
            return None
        return (
            cast(tuple[Fraction, Fraction, Fraction], tuple(origin)),
            cast(tuple[Fraction, Fraction, Fraction], tuple(direction)),
        )

    line_a, line_b = profile_line(first_surface.curve), profile_line(second_surface.curve)
    if line_a is None or line_b is None:
        return None
    origin_a, direction_a = line_a
    origin_b, direction_b = line_b
    axis_origin_values = rational_vector(np.asarray(first_surface.axis_origin))
    axis_values = rational_vector(np.asarray(first_surface.axis_direction))
    second_axis_origin = rational_vector(np.asarray(second_surface.axis_origin))
    second_axis = rational_vector(np.asarray(second_surface.axis_direction))
    if any(
        not isinstance(value, Fraction)
        for value in (
            *axis_origin_values,
            *axis_values,
            *second_axis_origin,
            *second_axis,
        )
    ):
        return None
    axis_origin = cast(tuple[Fraction, Fraction, Fraction], axis_origin_values)
    axis = cast(tuple[Fraction, Fraction, Fraction], axis_values)
    second_axis_origin = cast(tuple[Fraction, Fraction, Fraction], second_axis_origin)
    second_axis = cast(tuple[Fraction, Fraction, Fraction], second_axis)
    if (
        axis_origin != second_axis_origin
        or axis != second_axis
        or sum((value * value for value in axis), Fraction(0)) != 1
    ):
        return None

    def meridian_normal(
        origin: tuple[Fraction, Fraction, Fraction],
        direction: tuple[Fraction, Fraction, Fraction],
        /,
    ) -> tuple[Fraction, Fraction, Fraction] | None:
        relative = cast(
            tuple[Fraction, Fraction, Fraction],
            tuple(value - base for value, base in zip(origin, axis_origin, strict=True)),
        )
        axial = rational_dot(relative, axis)
        radial = cast(
            tuple[Fraction, Fraction, Fraction],
            tuple(relative[i] - axial * axis[i] for i in range(3)),
        )
        if not any(radial):
            axial_direction = rational_dot(direction, axis)
            radial = cast(
                tuple[Fraction, Fraction, Fraction],
                tuple(direction[i] - axial_direction * axis[i] for i in range(3)),
            )
        normal = rational_cross(axis, radial)
        if not any(normal):
            return None
        if rational_dot(normal, relative) != 0 or rational_dot(normal, direction) != 0:
            return None
        return normal

    normal_a = meridian_normal(origin_a, direction_a)
    normal_b = meridian_normal(origin_b, direction_b)
    if normal_a is None or normal_b is None or any(rational_cross(normal_a, normal_b)):
        return None

    def reflected_line(
        origin: tuple[Fraction, ...],
        direction: tuple[Fraction, ...],
        /,
    ) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
        relative = tuple(
            value - base for value, base in zip(origin, axis_origin, strict=True)
        )
        axial = rational_dot(relative, axis)
        reflected_origin = tuple(
            base + 2 * axial * axis[i] - relative[i] for i, base in enumerate(axis_origin)
        )
        axial_direction = rational_dot(direction, axis)
        reflected_direction = tuple(
            2 * axial_direction * axis[i] - direction[i] for i in range(3)
        )
        return reflected_origin, reflected_direction

    profile_a = tuple(
        Fraction.from_float(float(first_box[index, 1])) for index in range(2)
    )
    profile_b = tuple(
        Fraction.from_float(float(second_box[index, 1])) for index in range(2)
    )
    branches: list[tuple[Fraction, Fraction, float]] = []
    signatures: set[tuple[Fraction, Fraction]] = set()
    for sign in (1, -1):
        origin_b_, direction_b_ = (
            (origin_b, direction_b) if sign > 0 else reflected_line(origin_b, direction_b)
        )
        isolated = _intersect_meridian_lines(
            origin_a, direction_a, origin_b_, direction_b_
        )
        if isolated is None:
            continue
        parameter_a, parameter_b, point = isolated
        if not (
            profile_a[0] <= parameter_a <= profile_a[1]
            and profile_b[0] <= parameter_b <= profile_b[1]
        ):
            continue
        relative = tuple(point[index] - axis_origin[index] for index in range(3))
        height = rational_dot(relative, axis)
        radial = tuple(relative[index] - height * axis[index] for index in range(3))
        radius_squared = rational_dot(radial, radial)
        if radius_squared == 0:
            return _unresolved_surface(first, second, "singular")
        signature = radius_squared, height
        if signature in signatures:
            return _unresolved_surface(first, second, "singular")
        signatures.add(signature)
        branches.append((parameter_a, parameter_b, 0.0 if sign > 0 else math.pi))
    if not branches:
        return SurfaceIntersectionResult()

    return _certify_coaxial_revolution_atlas(
        first, second, policy, first_box, profile_a, profile_b, branches
    )


def _ruled_plane_cap_section(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:

    if isinstance(first.patch, RuledSurface) and isinstance(second.patch, PlanePatch):
        ruled_region, plane_region = first, second
        ruled_first = True
    elif isinstance(first.patch, PlanePatch) and isinstance(second.patch, RuledSurface):
        ruled_region, plane_region = second, first
        ruled_first = False
    else:
        return None
    ruled_patch, plane_patch = ruled_region.patch, plane_region.patch
    if not isinstance(ruled_patch, RuledSurface) or not isinstance(
        plane_patch, PlanePatch
    ):
        return None
    ruled, plane = ruled_patch, plane_patch
    source_parameter = _exact_ruled_cap_parameter(ruled, plane)
    if source_parameter is None:
        return None
    ruled_box = np.asarray(ruled_region.parameter_box, dtype=np.float64)
    source_lower = Fraction.from_float(float(ruled_box[0, 0]))
    source_upper = Fraction.from_float(float(ruled_box[1, 0]))
    if not source_lower <= source_parameter <= source_upper:
        return SurfaceIntersectionResult()
    first_v, last_v = float(ruled_box[0, 1]), float(ruled_box[1, 1])
    if not first_v < last_v:
        return None

    axes = np.column_stack(
        (
            np.asarray(plane.first_axis, dtype=np.float64),
            np.asarray(plane.second_axis, dtype=np.float64),
        )
    )
    gram = binary64_matmul(axes.T, axes)
    origin = np.asarray(plane.origin, dtype=np.float64)
    fixed = float(source_parameter)
    pair = SurfacePairSystem(first.patch, second.patch)
    from ._intersection_curve import (
        _exact_ruled_plane_pair_prepared,
        _PreparedPair,
    )

    prepared = _exact_ruled_plane_pair_prepared(first.patch, second.patch)
    if prepared is None:
        prepared = _PreparedPair(pair)
    chart_axis = 1 if ruled_first else 3
    parameter_cache: dict[float, np.ndarray] = {}

    def ensure_chart_parameters(values: tuple[float, ...], /) -> bool:
        missing = tuple(dict.fromkeys(v for v in values if v not in parameter_cache))
        if not missing:
            return True
        uv_query = np.asarray([(fixed, v) for v in missing], dtype=np.float64)
        points = eval_surface_patch_host(ruled, uv_query)
        rhs = binary64_matmul(axes.T, (points - origin[None, :]).T)
        try:
            plane_uv = np.asarray(np.linalg.solve(gram, rhs), dtype=np.float64).T
        except np.linalg.LinAlgError:
            return False
        if plane_uv.ndim != 2 or plane_uv.shape != (len(missing), 2):
            return False
        for row_idx, v in enumerate(missing):
            u_val = float(plane_uv[row_idx, 0])
            v_val = float(plane_uv[row_idx, 1])
            parameter_cache[v] = (
                np.asarray((fixed, v, u_val, v_val), dtype=np.float64)
                if ruled_first
                else np.asarray((u_val, v_val, fixed, v), dtype=np.float64)
            )
        return True

    if not ensure_chart_parameters((first_v, last_v)):
        return None

    pending = [(first_v, last_v)]
    charts: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    fixed_radius = max(
        policy.relative_resolution * max(1.0, abs(fixed)),
        128.0 * np.finfo(np.float64).eps * max(1.0, abs(fixed)),
    )
    fixed_box_lower = fixed - fixed_radius
    fixed_box_upper = fixed + fixed_radius
    while pending:
        start_v, end_v = pending.pop()
        if not ensure_chart_parameters((start_v, end_v)):
            return None
        start = parameter_cache[start_v]
        end = parameter_cache[end_v]
        uv_start = start[2:] if ruled_first else start[:2]
        uv_end = end[2:] if ruled_first else end[:2]
        scale = max(1.0, float(np.max(np.abs(uv_start))), float(np.max(np.abs(uv_end))))
        padding = max(
            policy.relative_resolution * scale,
            128.0 * np.finfo(np.float64).eps * scale,
        )
        uv_lower = np.minimum(uv_start, uv_end) - padding
        uv_upper = np.maximum(uv_start, uv_end) + padding
        if ruled_first:
            lower = np.asarray((fixed_box_lower, start_v, *uv_lower), dtype=np.float64)
            upper = np.asarray((fixed_box_upper, end_v, *uv_upper), dtype=np.float64)
        else:
            lower = np.asarray((*uv_lower, fixed_box_lower, start_v), dtype=np.float64)
            upper = np.asarray((*uv_upper, fixed_box_upper, end_v), dtype=np.float64)
        witness = krawczyk(
            prepared,
            lower[None],
            upper[None],
            parameter_axis=chart_axis,
        )
        if bool(witness.certified[0]):
            charts.append((start_v, end_v, start, end, lower, upper))
            continue
        middle = start_v + 0.5 * (end_v - start_v)
        if not start_v < middle < end_v:
            return _unresolved_surface(first, second, "resolution")
        pending.append((middle, end_v))
        pending.append((start_v, middle))
    charts.sort(key=lambda chart: chart[0])
    nodes = [first_v] + [chart[1] for chart in charts]
    if not ensure_chart_parameters(tuple(nodes)):
        return None
    node_lower: list[np.ndarray] = []
    node_upper: list[np.ndarray] = []
    for value in nodes:
        reference = parameter_cache[value]
        box = _surface_branch_node_box(pair, reference, chart_axis, value, policy)
        if box is None:
            return _unresolved_surface(first, second, "resolution")
        node_lower.append(box[0])
        node_upper.append(box[1])
    try:
        curve = IntersectionCurve(
            first,
            second,
            chart_axes=np.full((len(charts),), chart_axis, dtype=np.int32),
            chart_start=np.stack([chart[2] for chart in charts]),
            chart_end=np.stack([chart[3] for chart in charts]),
            chart_lower=np.stack([chart[4] for chart in charts]),
            chart_upper=np.stack([chart[5] for chart in charts]),
            node_axes=np.full((len(nodes),), chart_axis, dtype=np.int32),
            node_values=np.asarray(nodes, dtype=np.float64),
            node_lower=np.stack(node_lower),
            node_upper=np.stack(node_upper),
            node_period_shifts=np.zeros((len(nodes), 2, 4), dtype=np.int32),
            closed=False,
            start_kind="boundary",
            end_kind="boundary",
        )
    except (ValueError, np.linalg.LinAlgError):
        return _unresolved_surface(first, second, "continuation")
    return SurfaceIntersectionResult(curves=(curve,))


__all__: list[str] = []
