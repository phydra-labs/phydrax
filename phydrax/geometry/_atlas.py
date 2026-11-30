#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Sequence
from fractions import Fraction
from math import lcm
from typing import final, NamedTuple, Protocol, TYPE_CHECKING

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.typing import ArrayLike

from .._strict import StrictModule
from ..linalg import orthonormal_frame


if TYPE_CHECKING:
    from ._interval_enclosure import PreparedIntervalFunction
    from .brep._intersection_curve import _IntersectionCurveHostAtlas, IntersectionCurve


class _CurveTrimSegment(Protocol):
    def evaluate(self, parameters: Array, /) -> Array: ...

    def bounding_box(self, first: float, last: float, /) -> np.ndarray: ...

    def identity_payload(self, /) -> dict[str, object]: ...


class AbstractBoundaryMap(StrictModule):
    """Abstract batched map from uniform reference cells to a boundary."""

    @property
    @abstractmethod
    def num_charts(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def reference_dimension(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def ambient_dimension(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        raise NotImplementedError

    @abstractmethod
    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        raise NotImplementedError


@final
class TrimClassification(StrictModule):
    """Three-way host classification; unresolved is never treated as outside."""

    inside: Array
    boundary: Array
    resolved: Array

    def __init__(
        self, inside: ArrayLike, boundary: ArrayLike, resolved: ArrayLike
    ) -> None:
        inside_ = jnp.asarray(inside, dtype=jnp.bool_)
        boundary_ = jnp.asarray(boundary, dtype=jnp.bool_)
        resolved_ = jnp.asarray(resolved, dtype=jnp.bool_)
        if inside_.shape != boundary_.shape or inside_.shape != resolved_.shape:
            raise ValueError("Trim classification arrays must have matching shapes.")
        self.inside, self.boundary, self.resolved = inside_, boundary_, resolved_


class _IntegerPolygon(NamedTuple):
    scale: int
    vertices: tuple[tuple[int, int], ...]


def _prepare_polygon(
    vertices: tuple[tuple[Fraction, Fraction], ...], /
) -> _IntegerPolygon:
    scale = lcm(*(coordinate.denominator for vertex in vertices for coordinate in vertex))
    return _IntegerPolygon(
        scale,
        tuple(
            (
                x.numerator * (scale // x.denominator),
                y.numerator * (scale // y.denominator),
            )
            for x, y in vertices
        ),
    )


def _polygon_point_state(
    point: tuple[Fraction, Fraction], polygon: _IntegerPolygon, /
) -> tuple[bool, bool]:
    px, py = point
    denominator = lcm(px.denominator, py.denominator)
    x = px.numerator * (denominator // px.denominator) * polygon.scale
    y = py.numerator * (denominator // py.denominator) * polygon.scale
    vertices = polygon.vertices
    inside = False
    for start, end in zip(vertices, (*vertices[1:], vertices[0]), strict=True):
        x0, y0 = (coordinate * denominator for coordinate in start)
        x1, y1 = (coordinate * denominator for coordinate in end)
        cross = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
        if (
            cross == 0
            and min(x0, x1) <= x <= max(x0, x1)
            and min(y0, y1) <= y <= max(y0, y1)
        ):
            return False, True
        if (y0 > y) != (y1 > y) and (cross > 0) == (y1 > y0):
            inside = not inside
    return inside, False


type _AffineTrimSpan = tuple[
    tuple[Fraction, Fraction], tuple[Fraction, Fraction], Fraction, Fraction
]


def _affine_trim_span(segment: _CurveTrimSegment, /) -> _AffineTrimSpan | None:
    """Retain only an independently proved rational line and admitted parameter span."""
    from .brep._boolean_core import line_chart_coefficients
    from .brep._intersection_curve import CurveTrimSegment

    if not isinstance(segment, CurveTrimSegment):
        return None
    coefficients = line_chart_coefficients(segment.curve)
    if coefficients is None:
        return None
    origin, direction = coefficients
    if (
        len(origin) != 2
        or len(direction) != 2
        or not isinstance(origin[0], Fraction)
        or not isinstance(origin[1], Fraction)
    ):
        return None
    first = Fraction(
        segment.first
        if segment.first_root is None
        else segment.first_root.parameter_enclosure()[1]
    )
    last = Fraction(
        segment.last
        if segment.last_root is None
        else segment.last_root.parameter_enclosure()[0]
    )
    if first > last:
        return None
    return (origin[0], origin[1]), (direction[0], direction[1]), first, last


def _affine_trim_meets_box(span: _AffineTrimSpan, box: np.ndarray, /) -> bool:
    """Exact slab intersection of a guaranteed source subsegment and the query."""
    origin, direction, first, last = span
    for axis in range(2):
        lower = Fraction.from_float(float(box[0, axis]))
        upper = Fraction.from_float(float(box[1, axis]))
        if direction[axis] == 0:
            if not lower <= origin[axis] <= upper:
                return False
            continue
        start = (lower - origin[axis]) / direction[axis]
        stop = (upper - origin[axis]) / direction[axis]
        first = max(first, min(start, stop))
        last = min(last, max(start, stop))
        if first > last:
            return False
    return True


class _SegmentEnclosures:
    """Lazily refined enclosure tree of one trim segment within one classification.

    Subdivision is deterministic midpoint bisection of the unit interval, so
    every query of one classification call descends the same nodes; each node box
    and endpoint value is computed once per call and shared by its queries. The
    record is created by the classifying call and dropped with it.
    """

    __slots__ = (
        "affine_span",
        "boxes",
        "points",
        "segment",
        "point_program",
        "point_program_ready",
        "chart_programs",
        "intersection_atlases",
    )

    def __init__(
        self,
        segment: _CurveTrimSegment,
        intersection_atlases: dict[
            int, tuple[IntersectionCurve, _IntersectionCurveHostAtlas]
        ],
        /,
    ) -> None:
        self.segment = segment
        self.intersection_atlases = intersection_atlases
        self.boxes: dict[tuple[float, float], np.ndarray | None] = {}
        self.points: dict[float, np.ndarray | None] = {}
        self.point_program = None
        self.chart_programs: dict[int, PreparedIntervalFunction | None] = {}
        self.point_program_ready = False
        self.affine_span = _affine_trim_span(segment)


type _LoopEnclosures = tuple[tuple[_SegmentEnclosures, ...], ...]


class TrimEnclosures:
    """Enclosure trees of one trim domain's curve loops, shared by its queries.

    Prepared by `TrimDomain.prepare_enclosures` and passed explicitly to that
    domain's classifications, which require the trees to cover the very segments
    they classify against.
    """

    __slots__ = ("loops",)

    def __init__(self, loops: tuple[tuple[_CurveTrimSegment, ...], ...], /) -> None:
        intersection_atlases: dict[
            int, tuple[IntersectionCurve, _IntersectionCurveHostAtlas]
        ] = {}
        self.loops: _LoopEnclosures = tuple(
            tuple(_SegmentEnclosures(segment, intersection_atlases) for segment in loop)
            for loop in loops
        )

    def retain_coarse(self) -> None:
        """Discard adaptive nodes while retaining a fixed dyadic source prefix."""
        for loop in self.loops:
            for record in loop:
                record.boxes = {
                    key: value
                    for key, value in record.boxes.items()
                    if key[1] - key[0] >= 1.0 / 64.0
                }
                record.points = {
                    key: value
                    for key, value in record.points.items()
                    if (key * 64).is_integer()
                }

    def require_for(
        self, loops: tuple[tuple[_CurveTrimSegment, ...], ...], /
    ) -> _LoopEnclosures:
        if len(self.loops) != len(loops) or any(
            len(records) != len(loop)
            or any(
                record.segment is not segment
                for record, segment in zip(records, loop, strict=True)
            )
            for records, loop in zip(self.loops, loops, strict=True)
        ):
            raise ValueError("Trim enclosures were prepared for different trim segments.")
        return self.loops


def _turn_start_parameter(segment: _CurveTrimSegment, parameter: float, /) -> float:
    """Map the end of a self-closing whole native turn to its start parameter.

    Such a segment returns to its start point exactly; evaluating its end through
    the rounded binary64 turn would open the loop by the rounding of ``2 pi``.
    """
    from .brep._intersection import closes_native_turn
    from .brep._intersection_curve import CurveTrimSegment

    if not isinstance(segment, CurveTrimSegment):
        return parameter
    turn_end = 0.0 if segment.reversed else 1.0
    if parameter != turn_end or not closes_native_turn(
        segment.last_root, segment.first_root
    ):
        return parameter
    return 1.0 - turn_end


@eqx.filter_jit
def _evaluate_segment_point(segment: _CurveTrimSegment, parameter: ArrayLike, /) -> Array:
    return segment.evaluate(jnp.asarray(parameter))


def _compiled_trim_fallback_supported(segment: _CurveTrimSegment, /) -> bool:
    """Only trace carriers known not to read dynamic leaves on the host."""
    from .brep._intersection_curve import CurveTrimSegment
    from .brep._patches import (
        BSplineCurve,
        CircleCurve,
        EllipseCurve,
        ExactLineCurve,
        HyperbolaCurve,
        LineCurve,
        ParabolaCurve,
    )

    if not isinstance(segment, CurveTrimSegment) or type(segment) is not CurveTrimSegment:
        return False
    return type(segment.curve) in (
        BSplineCurve,
        CircleCurve,
        EllipseCurve,
        ExactLineCurve,
        HyperbolaCurve,
        LineCurve,
        ParabolaCurve,
    )


def _trim_fallback_point(segment: _CurveTrimSegment, parameter: float, /) -> np.ndarray:
    if _compiled_trim_fallback_supported(segment):
        return np.asarray(
            _evaluate_segment_point(segment, np.asarray(parameter)), dtype=np.float64
        )
    return np.asarray(
        segment.evaluate(jnp.asarray(parameter, dtype=jnp.float64)), dtype=np.float64
    )


def _trim_point_chart(segment: _CurveTrimSegment, parameter: float, /) -> int | None:
    """Select a proved interior chart; boundary-adjacent points stay eager."""
    from .brep._intersection_curve import CurveTrimSegment, IntersectionPCurve

    if (
        not isinstance(segment, CurveTrimSegment)
        or type(segment) is not CurveTrimSegment
        or type(segment.curve) is not IntersectionPCurve
    ):
        return None
    pcurve = segment.curve
    if pcurve.last <= int(pcurve.first) + 1.0:
        return None
    local = Fraction.from_float(parameter)
    if segment.reversed:
        local = 1 - local
    source = Fraction.from_float(segment.first) + local * Fraction.from_float(
        segment.last - segment.first
    )
    carrier = (
        Fraction.from_float(pcurve.first + pcurve.last) - source
        if pcurve.reversed
        else source
    )
    chart = min(carrier.numerator // carrier.denominator, pcurve.curve.num_charts - 1)
    if not 0 <= chart < pcurve.curve.num_charts:
        return None
    scale = max(
        1.0,
        abs(segment.first),
        abs(segment.last),
        abs(pcurve.first),
        abs(pcurve.last),
        abs(parameter),
    )
    margin = Fraction.from_float(16.0 * np.finfo(np.float64).eps * scale)
    if carrier - chart <= margin or chart + 1 - carrier <= margin:
        return None
    return chart


def _trim_chart_points(
    record: _SegmentEnclosures, query: np.ndarray, /
) -> tuple[np.ndarray, ...]:
    from .brep._host_program import evaluate_host_program, prepare_host_program
    from .brep._intersection_curve import CurveTrimSegment, IntersectionPCurve

    segment = record.segment
    if not isinstance(segment, CurveTrimSegment) or not isinstance(
        segment.curve, IntersectionPCurve
    ):
        raise RuntimeError("Fixed trim charts require an intersection p-curve.")
    result: list[np.ndarray | None] = [None] * len(query)
    groups: dict[int, list[int]] = {}
    for index, value in enumerate(query):
        chart = _trim_point_chart(segment, float(value[0]))
        if chart is None:
            result[index] = _trim_fallback_point(segment, float(value[0]))
        else:
            groups.setdefault(chart, []).append(index)
    for chart, indices in groups.items():
        if chart not in record.chart_programs:
            evaluate = segment.curve._chart_evaluator(chart)
            record.chart_programs[chart] = prepare_host_program(
                lambda value: evaluate(
                    jnp.asarray(segment.source_parameters(value[0]), dtype=jnp.float64)
                ),
                1,
            )
        program = record.chart_programs[chart]
        if program is None:
            for index in indices:
                result[index] = _trim_fallback_point(segment, float(query[index, 0]))
        else:
            values = evaluate_host_program(program, query[indices])
            for index, value in zip(indices, values, strict=True):
                result[index] = np.asarray(value, dtype=np.float64)
    if any(value is None for value in result):
        raise RuntimeError("Incomplete fixed-chart trim point evaluation.")
    return tuple(value for value in result if value is not None)


def _segment_points(
    record: _SegmentEnclosures, parameters: Sequence[float], /
) -> tuple[np.ndarray | None, ...]:
    from .brep._host_program import evaluate_host_program, prepare_host_program
    from .brep._intersection_curve import CurveTrimSegment, IntersectionPCurve

    points, segment = record.points, record.segment
    missing = tuple(dict.fromkeys(value for value in parameters if value not in points))
    if missing:
        if not record.point_program_ready:
            record.point_program = prepare_host_program(
                lambda value: segment.evaluate(value[0]), 1
            )
            record.point_program_ready = True
        query = np.asarray(
            [[_turn_start_parameter(segment, value)] for value in missing],
            dtype=np.float64,
        )
        if (
            record.point_program is None
            and isinstance(segment, CurveTrimSegment)
            and type(segment) is CurveTrimSegment
            and type(segment.curve) is IntersectionPCurve
        ):
            values = _trim_chart_points(record, query)
        elif record.point_program is None:
            values = tuple(
                _trim_fallback_point(segment, float(value[0])) for value in query
            )
        else:
            values = evaluate_host_program(record.point_program, query)
        for parameter, raw in zip(missing, values, strict=True):
            value = np.asarray(raw, dtype=np.float64).reshape(-1)
            if value.shape != (2,) or not np.all(np.isfinite(value)):
                points[parameter] = None
            else:
                value.setflags(write=False)
                points[parameter] = value
    return tuple(points[parameter] for parameter in parameters)


def _segment_point(record: _SegmentEnclosures, parameter: float, /) -> np.ndarray | None:
    return _segment_points(record, (parameter,))[0]


def _curve_segment_box(
    record: _SegmentEnclosures, first: float, last: float, /
) -> np.ndarray | None:
    boxes = record.boxes
    if (first, last) in boxes:
        return boxes[first, last]
    result = _compute_segment_box(record, first, last)
    if result is not None:
        result.setflags(write=False)
    boxes[first, last] = result
    return result


def _compute_segment_box(
    record: _SegmentEnclosures, first: float, last: float, /
) -> np.ndarray | None:
    from .brep._intersection_curve import (
        _IntersectionCurveHostAtlas,
        CurveTrimSegment,
        IntersectionPCurve,
    )

    try:
        segment = record.segment
        if (
            type(segment) is CurveTrimSegment
            and type(segment.curve) is IntersectionPCurve
        ):
            curve = segment.curve.curve
            entry = record.intersection_atlases.get(id(curve))
            if entry is None:
                atlas = _IntersectionCurveHostAtlas.from_curve(
                    curve, prepare_cylinder=True
                )
                record.intersection_atlases[id(curve)] = (curve, atlas)
            else:
                atlas = entry[1]
            box = np.asarray(
                segment._bounding_box(first, last, host_atlas=atlas), dtype=np.float64
            )
        else:
            box = np.asarray(segment.bounding_box(first, last), dtype=np.float64)
    except (AttributeError, NotImplementedError, TypeError, ValueError, RuntimeError):
        return None
    start, end = _segment_points(record, (first, last))
    if (
        start is None
        or end is None
        or box.shape != (2, 2)
        or not np.all(np.isfinite(box))
        or np.any(box[0] > box[1])
    ):
        return None
    return np.stack(
        (
            np.minimum(box[0], np.minimum(start, end)),
            np.maximum(box[1], np.maximum(start, end)),
        )
    )


def _boxes_disjoint(first: np.ndarray, second: np.ndarray, /) -> bool:
    return bool(np.any(first[1] < second[0]) or np.any(second[1] < first[0]))


def _box_misses_interior(first: np.ndarray, second: np.ndarray, /) -> bool:
    """Whether closed box ``first`` misses the open interior of ``second``."""
    return bool(np.any(first[1] <= second[0]) or np.any(second[1] <= first[0]))


type _ChordPiece = tuple[float, float, np.ndarray]


def _segment_chord_pieces(
    segment: _SegmentEnclosures, query_box: np.ndarray, /
) -> list[_ChordPiece] | None:
    """Order parameter pieces whose source boxes all avoid the query box."""
    # A source point in the query cannot admit a partition into boxes avoiding
    # that query. Prove this directly instead of bisecting down to machine spacing.
    if segment.affine_span is not None and _affine_trim_meets_box(
        segment.affine_span, query_box
    ):
        return None
    pending: list[tuple[float, float, np.ndarray | None]] = [(0.0, 1.0, None)]
    accepted: list[_ChordPiece] = []
    while pending:
        first, last, parent_box = pending.pop()
        box = _curve_segment_box(segment, first, last)
        if box is None:
            return None
        if _boxes_disjoint(box, query_box):
            accepted.append((first, last, box))
            continue
        if parent_box is not None and np.array_equal(box, parent_box):
            return None
        middle = first + 0.5 * (last - first)
        if middle <= first or middle >= last:
            return None
        left_box = _curve_segment_box(segment, first, middle)
        right_box = _curve_segment_box(segment, middle, last)
        if left_box is None or right_box is None:
            return None
        if (
            not _boxes_disjoint(left_box, query_box) and np.array_equal(left_box, box)
        ) or (
            not _boxes_disjoint(right_box, query_box) and np.array_equal(right_box, box)
        ):
            return None
        pending.append((middle, last, box))
        pending.append((first, middle, box))
    return accepted


def _split_terminal_piece(
    segment: _SegmentEnclosures,
    pieces: list[_ChordPiece],
    query_box: np.ndarray,
    index: int,
    /,
) -> bool:
    first, last, _ = pieces[index]
    middle = first + 0.5 * (last - first)
    if not first < middle < last:
        return False
    left = _curve_segment_box(segment, first, middle)
    right = _curve_segment_box(segment, middle, last)
    if (
        left is None
        or right is None
        or not _boxes_disjoint(left, query_box)
        or not _boxes_disjoint(right, query_box)
    ):
        return False
    position = index if index >= 0 else len(pieces) + index
    pieces[position : position + 1] = [(first, middle, left), (middle, last, right)]
    return True


def _junction_avoids_query(
    incoming: np.ndarray, outgoing: np.ndarray, query_box: np.ndarray, /
) -> bool | None:
    """Decide whether a junction gap between two numeric chord ends is admissible.

    Adjacent loop segments share one exact source root, contained in both end
    boxes. The gap chord and both true end arcs then lie in the hull of those
    boxes, so a hull avoiding the query preserves the winding parity. Disjoint
    end boxes cannot share that root and refuse the loop.
    """
    if _boxes_disjoint(incoming, outgoing):
        return None
    hull = np.stack(
        (np.minimum(incoming[0], outgoing[0]), np.maximum(incoming[1], outgoing[1]))
    )
    return _boxes_disjoint(hull, query_box)


def _curve_loop_chords(
    loop: tuple[_SegmentEnclosures, ...], query_box: np.ndarray, /
) -> tuple[tuple[Fraction, Fraction], ...] | None:
    pieces: list[list[_ChordPiece]] = []
    for segment in loop:
        accepted = _segment_chord_pieces(segment, query_box)
        if not accepted:
            return None
        pieces.append(accepted)
    count = len(loop)
    for index in range(count):
        previous = (index - 1) % count
        while True:
            incoming = pieces[previous][-1]
            outgoing = pieces[index][0]
            end = _segment_point(loop[previous], incoming[1])
            start = _segment_point(loop[index], outgoing[0])
            if end is None or start is None:
                return None
            if np.array_equal(end, start):
                break
            decision = _junction_avoids_query(incoming[2], outgoing[2], query_box)
            if decision is None:
                return None
            if decision:
                break
            split_incoming = _split_terminal_piece(
                loop[previous], pieces[previous], query_box, -1
            )
            split_outgoing = _split_terminal_piece(
                loop[index], pieces[index], query_box, 0
            )
            if not split_incoming and not split_outgoing:
                return None
    points: list[np.ndarray] = []
    for segment, accepted in zip(loop, pieces, strict=True):
        for first, last, _ in accepted:
            for parameter in (first, last):
                point = _segment_point(segment, parameter)
                if point is None:
                    return None
                if not points or not np.array_equal(points[-1], point):
                    points.append(point)
    if len(points) > 1 and np.array_equal(points[0], points[-1]):
        points.pop()
    # The chord polygon is homotopic to the source loop in the query complement,
    # so even a degenerate one or two vertex polygon carries the correct parity.
    return tuple(
        (Fraction.from_float(float(point[0])), Fraction.from_float(float(point[1])))
        for point in points
    )


class _CoarseChordPlan(NamedTuple):
    guards: tuple[np.ndarray, ...]
    polygon: _IntegerPolygon


def _coarse_chord_plan(
    loop: tuple[_SegmentEnclosures, ...], /
) -> _CoarseChordPlan | None:
    """Prepare the exact polygon selected when every full segment box misses."""
    boxes: list[np.ndarray] = []
    endpoints: list[tuple[np.ndarray, np.ndarray]] = []
    for segment in loop:
        box = _curve_segment_box(segment, 0.0, 1.0)
        first, last = _segment_points(segment, (0.0, 1.0))
        if box is None or first is None or last is None:
            return None
        boxes.append(box)
        endpoints.append((first, last))
    guards = list(boxes)
    for index, (start, _) in enumerate(endpoints):
        previous = (index - 1) % len(loop)
        end = endpoints[previous][1]
        if not np.array_equal(end, start):
            incoming, outgoing = boxes[previous], boxes[index]
            if _boxes_disjoint(incoming, outgoing):
                return None
            guards.append(
                np.stack(
                    (
                        np.minimum(incoming[0], outgoing[0]),
                        np.maximum(incoming[1], outgoing[1]),
                    )
                )
            )
    points: list[np.ndarray] = []
    for first, last in endpoints:
        for point in (first, last):
            if not points or not np.array_equal(points[-1], point):
                points.append(point)
    if len(points) > 1 and np.array_equal(points[0], points[-1]):
        points.pop()
    polygon = tuple(
        (Fraction.from_float(float(point[0])), Fraction.from_float(float(point[1])))
        for point in points
    )
    return _CoarseChordPlan(tuple(guards), _prepare_polygon(polygon))


def _curve_loops_point_state(
    loops: _LoopEnclosures,
    point: np.ndarray,
    /,
    *,
    coarse: dict[int, _CoarseChordPlan | None] | None = None,
) -> tuple[bool, bool, bool]:
    query_box = np.stack((point, point))
    states: list[bool] = []
    for loop in loops:
        key = id(loop)
        plan = None if coarse is None else coarse.get(key)
        if plan is not None and all(
            _boxes_disjoint(box, query_box) for box in plan.guards
        ):
            polygon = plan.polygon
        else:
            chords = _curve_loop_chords(loop, query_box)
            if chords is None:
                return False, False, False
            polygon = _prepare_polygon(chords)
            if coarse is not None and key not in coarse:
                coarse[key] = _coarse_chord_plan(loop)
        inside, boundary = _polygon_point_state(
            (
                Fraction.from_float(float(point[0])),
                Fraction.from_float(float(point[1])),
            ),
            polygon,
        )
        if boundary:
            return False, False, False
        states.append(inside)
    return bool(states and states[0] and not any(states[1:])), False, True


def _curve_loops_avoid_box(
    loops: _LoopEnclosures,
    box: np.ndarray,
    disjoint: Callable[[np.ndarray, np.ndarray], bool] = _boxes_disjoint,
    /,
) -> bool:
    for loop in loops:
        for segment in loop:
            pending: list[tuple[float, float, np.ndarray | None]] = [(0.0, 1.0, None)]
            while pending:
                first, last, parent_box = pending.pop()
                image = _curve_segment_box(segment, first, last)
                if image is None:
                    return False
                if disjoint(image, box):
                    continue
                if parent_box is not None and np.array_equal(image, parent_box):
                    return False
                middle = first + 0.5 * (last - first)
                if middle <= first or middle >= last:
                    return False
                left = _curve_segment_box(segment, first, middle)
                right = _curve_segment_box(segment, middle, last)
                if left is None or right is None:
                    return False
                if (not disjoint(left, box) and np.array_equal(left, image)) or (
                    not disjoint(right, box) and np.array_equal(right, image)
                ):
                    return False
                pending.append((middle, last, image))
                pending.append((first, middle, image))
    return True


@final
class TrimDomain(StrictModule):
    """One source trim domain: an oriented polygon or exact source curve loops."""

    outer: Array | None
    holes: tuple[Array, ...]
    curve_loops: tuple[tuple[_CurveTrimSegment, ...], ...]
    numeric_only: bool = eqx.field(static=True)

    def __init__(
        self,
        outer: npt.ArrayLike | None = None,
        holes: Sequence[npt.ArrayLike] = (),
        *,
        curve_loops: Sequence[Sequence[_CurveTrimSegment]] = (),
        _numeric_only: bool = False,
    ) -> None:
        if not isinstance(_numeric_only, bool):
            raise TypeError("_numeric_only must be bool.")
        loops = tuple(tuple(loop) for loop in curve_loops)
        if loops:
            from .brep._differentiable import _RealizedTrimSegment
            from .brep._intersection_curve import CurveTrimSegment

            if outer is not None or holes:
                raise ValueError(
                    "A TrimDomain must use either polygon loops or exact curve loops, not both."
                )
            if any(
                not loop
                or any(
                    not isinstance(segment, (CurveTrimSegment, _RealizedTrimSegment))
                    for segment in loop
                )
                for loop in loops
            ):
                raise TypeError(
                    "TrimDomain.curve_loops must contain nonempty trim-segment loops."
                )
            self.outer = None
            self.holes = ()
            self.curve_loops = loops
            self.numeric_only = _numeric_only or any(
                isinstance(segment, _RealizedTrimSegment)
                for loop in loops
                for segment in loop
            )
            return
        if outer is None:
            raise ValueError(
                "A TrimDomain requires a polygon outer loop or exact curve loops."
            )
        if _numeric_only:
            outer_ = jnp.asarray(outer, dtype=jnp.float64)
            holes_ = tuple(jnp.asarray(hole, dtype=jnp.float64) for hole in holes)
            if outer_.ndim != 2 or outer_.shape[1] != 2 or outer_.shape[0] < 3:
                raise ValueError("TrimDomain.outer must have shape (num_points >= 3, 2).")
            if any(
                hole.ndim != 2 or hole.shape[1] != 2 or hole.shape[0] < 3
                for hole in holes_
            ):
                raise ValueError("Every trim hole must have shape (num_points >= 3, 2).")
            outer_ = eqx.error_if(
                outer_,
                jnp.any(~jnp.isfinite(outer_)),
                "TrimDomain polygon coordinates must be finite.",
            )
            holes_ = tuple(
                eqx.error_if(
                    hole,
                    jnp.any(~jnp.isfinite(hole)),
                    "TrimDomain polygon coordinates must be finite.",
                )
                for hole in holes_
            )
            self.outer = outer_
            self.holes = holes_
            self.curve_loops = ()
            self.numeric_only = True
            return
        outer_host = np.asarray(outer, dtype=np.float64)
        hole_hosts = tuple(np.asarray(hole, dtype=np.float64) for hole in holes)
        if outer_host.ndim != 2 or outer_host.shape[1] != 2 or outer_host.shape[0] < 3:
            raise ValueError("TrimDomain.outer must have shape (num_points >= 3, 2).")
        if any(
            hole.ndim != 2 or hole.shape[1] != 2 or hole.shape[0] < 3
            for hole in hole_hosts
        ):
            raise ValueError("Every trim hole must have shape (num_points >= 3, 2).")
        if not np.all(np.isfinite(outer_host)) or any(
            not np.all(np.isfinite(hole)) for hole in hole_hosts
        ):
            raise ValueError("TrimDomain polygon coordinates must be finite.")
        self.outer = jnp.asarray(outer_host, dtype=jnp.float64)
        self.holes = tuple(jnp.asarray(hole, dtype=jnp.float64) for hole in hole_hosts)
        self.curve_loops = ()
        self.numeric_only = False

    @classmethod
    def from_curve_loops(
        cls, curve_loops: Sequence[Sequence[_CurveTrimSegment]], /
    ) -> TrimDomain:
        return cls(curve_loops=curve_loops)

    def identity_payload(self) -> dict[str, object]:
        if self.numeric_only:
            raise NotImplementedError(
                "A numeric trim realization has no exact source identity."
            )
        if self.curve_loops:
            from .brep._intersection_curve import CurveTrimSegment

            if any(
                not isinstance(segment, CurveTrimSegment)
                for loop in self.curve_loops
                for segment in loop
            ):
                raise NotImplementedError(
                    "A numeric trim realization has no exact source identity."
                )
            return {
                "kind": "source-curve-trim-domain",
                "curve_loops": tuple(
                    tuple(segment.identity_payload() for segment in loop)
                    for loop in self.curve_loops
                ),
            }
        return {"kind": "polygon-trim-domain", "outer": self.outer, "holes": self.holes}

    @staticmethod
    def _inside_loop(points: Array, loop: Array) -> Array:
        start = loop
        end = jnp.roll(loop, -1, axis=0)
        x = points[..., 0, None]
        y = points[..., 1, None]
        crossing = (start[:, 1] > y) != (end[:, 1] > y)
        intersection = (end[:, 0] - start[:, 0]) * (y - start[:, 1]) / jnp.where(
            end[:, 1] != start[:, 1],
            end[:, 1] - start[:, 1],
            1.0,
        ) + start[:, 0]
        return jnp.sum(crossing & (x < intersection), axis=-1) % 2 == 1

    def contains(self, reference: Array, /) -> Array:
        if self.curve_loops or self.outer is None:
            raise NotImplementedError(
                "Curve-backed TrimDomain membership requires certified host classification; no chord mask is authoritative."
            )
        reference_ = jnp.asarray(reference, dtype=jnp.float64)
        inside = self._inside_loop(reference_, self.outer)
        for hole in self.holes:
            inside &= ~self._inside_loop(reference_, hole)
        return inside

    def prepare_enclosures(self, /) -> TrimEnclosures:
        """Prepare enclosure trees shared by a sequence of classifications."""
        return TrimEnclosures(self.curve_loops)

    def _enclosure_loops(self, enclosures: TrimEnclosures | None, /) -> _LoopEnclosures:
        if enclosures is None:
            return TrimEnclosures(self.curve_loops).loops
        if not isinstance(enclosures, TrimEnclosures):
            raise TypeError("enclosures must be TrimEnclosures or None.")
        return enclosures.require_for(self.curve_loops)

    def classify(
        self, points: npt.ArrayLike, /, *, enclosures: TrimEnclosures | None = None
    ) -> TrimClassification:
        points_ = np.asarray(points, dtype=np.float64)
        if points_.ndim < 1 or points_.shape[-1] != 2 or not np.all(np.isfinite(points_)):
            raise ValueError(
                "TrimDomain.classify points must be finite with trailing dimension two."
            )
        leading = points_.shape[:-1]
        flat = points_.reshape((-1, 2))
        inside = np.zeros((flat.shape[0],), dtype=np.bool_)
        boundary = np.zeros_like(inside)
        resolved = np.zeros_like(inside)
        if self.curve_loops:
            loops = self._enclosure_loops(enclosures)
            for index, point in enumerate(flat):
                inside[index], boundary[index], resolved[index] = (
                    _curve_loops_point_state(loops, point)
                )
        else:
            if self.outer is None:
                raise RuntimeError(
                    "TrimDomain without curve_loops must retain an outer polygon."
                )
            polygon_loops = (self.outer, *self.holes)
            rational_loops = tuple(
                _prepare_polygon(
                    tuple(
                        (
                            Fraction.from_float(float(row[0])),
                            Fraction.from_float(float(row[1])),
                        )
                        for row in np.asarray(loop, dtype=np.float64)
                    )
                )
                for loop in polygon_loops
            )
            for index, point in enumerate(flat):
                query = (
                    Fraction.from_float(float(point[0])),
                    Fraction.from_float(float(point[1])),
                )
                states = tuple(
                    _polygon_point_state(query, loop) for loop in rational_loops
                )
                boundary[index] = any(on_boundary for _, on_boundary in states)
                if boundary[index]:
                    resolved[index] = True
                    continue
                inside[index] = bool(
                    states[0][0] and not any(state[0] for state in states[1:])
                )
                resolved[index] = True
        return TrimClassification(
            inside.reshape(leading), boundary.reshape(leading), resolved.reshape(leading)
        )

    def classify_boxes(
        self,
        boxes: npt.ArrayLike,
        /,
        *,
        interior: bool = False,
        enclosures: TrimEnclosures | None = None,
    ) -> TrimClassification:
        """Classify closed boxes, or with ``interior`` their open interiors.

        An open interior that no trim curve meets lies on one side of the trim,
        so trim curves running along its edges do not leave it undecided.
        ``enclosures`` from `prepare_enclosures` shares curve enclosure trees
        across calls.
        """
        boxes_ = np.asarray(boxes, dtype=np.float64)
        if (
            boxes_.ndim < 3
            or boxes_.shape[-2:] != (2, 2)
            or not np.all(np.isfinite(boxes_))
            or np.any(boxes_[..., 0, :] > boxes_[..., 1, :])
        ):
            raise ValueError(
                "TrimDomain.classify_boxes requires finite ordered (..., 2, 2) boxes."
            )
        disjoint = _box_misses_interior if interior else _boxes_disjoint
        leading = boxes_.shape[:-2]
        flat = boxes_.reshape((-1, 2, 2))
        inside = np.zeros((flat.shape[0],), dtype=np.bool_)
        boundary = np.zeros_like(inside)
        resolved = np.zeros_like(inside)
        loops = self._enclosure_loops(enclosures)
        for index, box in enumerate(flat):
            if self.curve_loops:
                clear = _curve_loops_avoid_box(loops, box, disjoint)
            else:
                if self.outer is None:
                    raise RuntimeError(
                        "TrimDomain without curve_loops must retain an outer polygon."
                    )
                clear = True
                for loop in (self.outer, *self.holes):
                    vertices = np.asarray(loop, dtype=np.float64)
                    for start, end in zip(
                        vertices, np.roll(vertices, -1, axis=0), strict=True
                    ):
                        segment_box = np.stack(
                            (np.minimum(start, end), np.maximum(start, end))
                        )
                        if not disjoint(segment_box, box):
                            clear = False
                            break
                    if not clear:
                        break
            if not clear:
                continue
            center = box[0] + 0.5 * (box[1] - box[0])
            if self.curve_loops:
                inside[index], boundary[index], resolved[index] = (
                    _curve_loops_point_state(loops, center)
                )
                continue
            decision = self.classify(center[None, :])
            if not bool(np.asarray(decision.resolved[0])):
                continue
            inside[index] = bool(np.asarray(decision.inside[0]))
            boundary[index] = bool(np.asarray(decision.boundary[0]))
            resolved[index] = True
        return TrimClassification(
            inside.reshape(leading), boundary.reshape(leading), resolved.reshape(leading)
        )


@final
class BoundaryFrame(StrictModule):
    """Physical chart frame evaluated at one or more reference points."""

    origin: Array
    tangents: Array
    normal: Array
    jacobian: Array
    rank: Array
    condition_estimate: Array
    regularity_margin: Array
    finite: Array
    regular: Array
    jacobian_consistent: Array

    def __init__(
        self,
        *,
        origin: Array,
        tangents: Array,
        normal: Array,
        jacobian: Array,
        rank: Array,
        condition_estimate: Array,
        regularity_margin: Array,
        finite: Array,
        regular: Array,
        jacobian_consistent: Array,
    ) -> None:
        self.origin = jnp.asarray(origin, dtype=jnp.float64)
        self.tangents = jnp.asarray(tangents, dtype=jnp.float64)
        self.normal = jnp.asarray(normal, dtype=jnp.float64)
        self.jacobian = jnp.asarray(jacobian, dtype=jnp.float64)
        self.rank = jnp.asarray(rank, dtype=jnp.int32)
        self.condition_estimate = jnp.asarray(condition_estimate, dtype=jnp.float64)
        self.regularity_margin = jnp.asarray(regularity_margin, dtype=jnp.float64)
        self.finite = jnp.asarray(finite, dtype=jnp.bool_)
        self.regular = jnp.asarray(regular, dtype=jnp.bool_)
        self.jacobian_consistent = jnp.asarray(
            jacobian_consistent,
            dtype=jnp.bool_,
        )


@final
class BoundaryAtlas(StrictModule):
    """Representation-independent collection of oriented boundary charts."""

    mapping: AbstractBoundaryMap
    source_entity_ids: Array
    source_id: str = eqx.field(static=True)
    physical_tags: tuple[str, ...] = eqx.field(static=True)
    orientation: Array
    seam_owner: Array
    trim_domains: tuple[TrimDomain | None, ...]

    def __init__(
        self,
        mapping: AbstractBoundaryMap,
        *,
        source_entity_ids: Array,
        source_id: str,
        physical_tags: Sequence[str] | None = None,
        orientation: Array | None = None,
        seam_owner: Array | None = None,
        trim_domains: Sequence[TrimDomain | None] | None = None,
    ) -> None:
        entity_ids = jnp.asarray(source_entity_ids, dtype=jnp.int32).reshape((-1,))
        if entity_ids.shape != (mapping.num_charts,):
            raise ValueError("source_entity_ids must contain one ID per boundary chart.")
        tags = (
            tuple("boundary" for _ in range(mapping.num_charts))
            if physical_tags is None
            else tuple(physical_tags)
        )
        if len(tags) != mapping.num_charts or any(not tag for tag in tags):
            raise ValueError("physical_tags must contain one non-empty tag per chart.")
        orientation_ = (
            jnp.ones((mapping.num_charts,), dtype=jnp.float64)
            if orientation is None
            else jnp.asarray(orientation, dtype=jnp.float64).reshape((-1,))
        )
        if orientation_.shape != (mapping.num_charts,):
            raise ValueError("orientation must contain one sign per chart.")
        if isinstance(orientation_, jax.core.Tracer):
            orientation_ = eqx.error_if(
                orientation_,
                jnp.any((orientation_ != 1.0) & (orientation_ != -1.0)),
                "orientation entries must be +1 or -1.",
            )
        else:
            orientation_host = np.asarray(orientation_)
            if np.any((orientation_host != 1.0) & (orientation_host != -1.0)):
                raise ValueError("orientation entries must be +1 or -1.")
        seam_owner_ = (
            jnp.ones((mapping.num_charts,), dtype=jnp.bool_)
            if seam_owner is None
            else jnp.asarray(seam_owner, dtype=jnp.bool_).reshape((-1,))
        )
        if seam_owner_.shape != (mapping.num_charts,):
            raise ValueError("seam_owner must contain one flag per chart.")
        trims = (
            tuple(None for _ in range(mapping.num_charts))
            if trim_domains is None
            else tuple(trim_domains)
        )
        if len(trims) != mapping.num_charts or any(
            trim is not None and not isinstance(trim, TrimDomain) for trim in trims
        ):
            raise ValueError(
                "trim_domains must contain one TrimDomain or None per chart."
            )
        if not source_id:
            raise ValueError("BoundaryAtlas.source_id must be non-empty.")
        self.mapping = mapping
        self.source_entity_ids = entity_ids
        self.source_id = source_id
        self.physical_tags = tags
        self.orientation = orientation_
        self.seam_owner = seam_owner_
        self.trim_domains = trims

    @property
    def num_charts(self) -> int:
        return self.mapping.num_charts

    @property
    def reference_dimension(self) -> int:
        return self.mapping.reference_dimension

    @property
    def ambient_dimension(self) -> int:
        return self.mapping.ambient_dimension

    def _validate_inputs(
        self, chart_indices: ArrayLike, reference: ArrayLike
    ) -> tuple[Array, Array]:
        indices = jnp.asarray(chart_indices, dtype=jnp.int32)
        reference_ = jnp.asarray(reference, dtype=jnp.float64)
        if reference_.shape[:-1] != indices.shape:
            raise ValueError("chart_indices must match reference leading dimensions.")
        if reference_.shape[-1] != self.reference_dimension:
            raise ValueError(
                f"reference must have trailing dimension {self.reference_dimension}."
            )
        return indices, reference_

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        indices, reference_ = self._validate_inputs(chart_indices, reference)
        return self.mapping.map(indices, reference_)

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        indices, reference_ = self._validate_inputs(chart_indices, reference)
        return self.mapping.jacobian(indices, reference_)

    def reference_mask(self, chart_indices: Array, reference: Array, /) -> Array:
        """Return whether reference points lie inside their charts' trim domains."""
        indices, reference_ = self._validate_inputs(chart_indices, reference)
        if self.reference_dimension != 2 or all(
            trim is None for trim in self.trim_domains
        ):
            return jnp.ones(indices.shape, dtype=jnp.bool_)
        flat_indices = indices.reshape((-1,))
        flat_reference = reference_.reshape((-1, self.reference_dimension))
        branches = tuple(
            (
                (lambda coordinate: jnp.asarray(True))
                if trim is None
                else (lambda coordinate, trim=trim: trim.contains(coordinate))
            )
            for trim in self.trim_domains
        )
        values = jax.vmap(
            lambda index, coordinate: jax.lax.switch(index, branches, coordinate)
        )(flat_indices, flat_reference)
        return values.reshape(indices.shape)

    def differential(self, chart_indices: Array, reference: Array, /) -> Array:
        """Return chart derivatives with shape ``(..., ambient_dim, reference_dimension)``."""
        indices, reference_ = self._validate_inputs(chart_indices, reference)
        leading = indices.shape
        flat_indices = indices.reshape((-1,))
        flat_reference = reference_.reshape((-1, self.reference_dimension))
        differential = jax.vmap(
            lambda index, coordinate: jax.jacfwd(
                lambda value: self.mapping.map(index, value)
            )(coordinate)
        )(flat_indices, flat_reference)
        return differential.reshape(
            (*leading, self.ambient_dimension, self.reference_dimension)
        )

    def frame(self, chart_indices: Array, reference: Array, /) -> BoundaryFrame:
        indices, reference_ = self._validate_inputs(chart_indices, reference)
        if self.reference_dimension + 1 != self.ambient_dimension:
            raise NotImplementedError(
                "BoundaryFrame represents codimension-one charts only."
            )
        origin = self.mapping.map(indices, reference_)
        differential = self.differential(indices, reference_)
        if self.reference_dimension == 1 and self.ambient_dimension == 2:
            tangent = differential[..., :, 0]
            tangent_norm = jnp.linalg.norm(tangent, axis=-1)
            tangent_unit = tangent / jnp.maximum(
                tangent_norm[..., None],
                jnp.finfo(tangent.dtype).tiny,
            )
            tangents = tangent_unit[..., None, :]
            normal = jnp.stack((tangent_unit[..., 1], -tangent_unit[..., 0]), axis=-1)
            singular_values = tangent_norm[..., None]
            derived_jacobian = tangent_norm
        elif self.reference_dimension == 2 and self.ambient_dimension == 3:
            first = differential[..., :, 0]
            second = differential[..., :, 1]
            first_norm = jnp.linalg.norm(first, axis=-1)
            first_unit = first / jnp.maximum(
                first_norm[..., None],
                jnp.finfo(first.dtype).tiny,
            )
            second_orthogonal = (
                second - jnp.sum(second * first_unit, axis=-1, keepdims=True) * first_unit
            )
            second_norm = jnp.linalg.norm(second_orthogonal, axis=-1)
            second_unit = second_orthogonal / jnp.maximum(
                second_norm[..., None],
                jnp.finfo(second.dtype).tiny,
            )
            tangents = jnp.stack((first_unit, second_unit), axis=-2)
            normal = jnp.cross(first_unit, second_unit)
            singular_values = jnp.stack((first_norm, second_norm), axis=-1)
            derived_jacobian = first_norm * second_norm
        else:
            orthogonal = orthonormal_frame(differential)
            tangents = jnp.swapaxes(orthogonal.tangents, -1, -2)
            normal = orthogonal.normal_basis[..., :, 0]
            singular_values = orthogonal.singular_values
            derived_jacobian = jnp.prod(singular_values, axis=-1)
        normal = normal * self.orientation[indices][..., None]
        jacobian = self.mapping.jacobian(indices, reference_)
        evidence_jacobian = jax.lax.stop_gradient(jacobian)
        evidence_derived = jax.lax.stop_gradient(derived_jacobian)
        evidence_singular = jax.lax.stop_gradient(singular_values)
        scale = jnp.maximum(
            jnp.maximum(jnp.abs(evidence_jacobian), jnp.abs(evidence_derived)),
            1.0,
        )
        tolerance = 256.0 * jnp.finfo(jacobian.dtype).eps * scale
        minimum_singular = jnp.min(evidence_singular, axis=-1)
        maximum_singular = jnp.max(evidence_singular, axis=-1)
        rank = jnp.sum(
            evidence_singular > tolerance[..., None],
            axis=-1,
            dtype=jnp.int32,
        )
        condition_estimate = maximum_singular / jnp.maximum(
            minimum_singular,
            jnp.finfo(maximum_singular.dtype).tiny,
        )
        regularity_margin = minimum_singular - tolerance
        jacobian_consistent = jnp.abs(evidence_jacobian - evidence_derived) <= tolerance
        finite = (
            jnp.all(
                jnp.isfinite(jax.lax.stop_gradient(differential)),
                axis=(-2, -1),
            )
            & jnp.all(
                jnp.isfinite(jax.lax.stop_gradient(tangents)),
                axis=(-2, -1),
            )
            & jnp.all(
                jnp.isfinite(jax.lax.stop_gradient(normal)),
                axis=-1,
            )
            & jnp.isfinite(evidence_jacobian)
        )
        regular = (
            (rank == self.reference_dimension)
            & finite
            & (evidence_jacobian > 0.0)
            & jacobian_consistent
        )
        return BoundaryFrame(
            origin=origin,
            tangents=tangents,
            normal=normal,
            jacobian=jacobian,
            rank=rank,
            condition_estimate=condition_estimate,
            regularity_margin=regularity_margin,
            finite=finite,
            regular=regular,
            jacobian_consistent=jacobian_consistent,
        )

    def select(
        self,
        *,
        entity_ids: Sequence[int] | None = None,
        tags: Sequence[str] | None = None,
    ) -> BoundaryAtlas:
        """Select charts by source entity ID and/or physical tag."""
        mask = np.ones((self.num_charts,), dtype=np.bool_)
        if entity_ids is not None:
            mask = mask & np.asarray(
                np.isin(
                    np.asarray(self.source_entity_ids),
                    np.asarray(tuple(entity_ids), dtype=np.int32),
                ),
                dtype=np.bool_,
            )
        if tags is not None:
            selected_tags = frozenset(tags)
            mask = mask & np.asarray(
                [tag in selected_tags for tag in self.physical_tags], dtype=np.bool_
            )
        chart_indices = np.flatnonzero(mask).astype(np.int32)
        if chart_indices.size == 0:
            raise ValueError("BoundaryAtlas selection contains no charts.")
        return BoundaryAtlas(
            _SelectedBoundaryMap(self.mapping, jnp.asarray(chart_indices)),
            source_entity_ids=self.source_entity_ids[chart_indices],
            source_id=self.source_id,
            physical_tags=tuple(self.physical_tags[index] for index in chart_indices),
            orientation=self.orientation[chart_indices],
            seam_owner=self.seam_owner[chart_indices],
            trim_domains=tuple(self.trim_domains[index] for index in chart_indices),
        )

    def translated(self, offset: Array, /) -> BoundaryAtlas:
        return BoundaryAtlas(
            _TranslatedBoundaryMap(self.mapping, offset),
            source_entity_ids=self.source_entity_ids,
            source_id=self.source_id,
            physical_tags=self.physical_tags,
            orientation=self.orientation,
            seam_owner=self.seam_owner,
            trim_domains=self.trim_domains,
        )


@final
class _SelectedBoundaryMap(AbstractBoundaryMap):
    base: AbstractBoundaryMap
    chart_indices: Array

    def __init__(self, base: AbstractBoundaryMap, chart_indices: Array) -> None:
        self.base = base
        self.chart_indices = jnp.asarray(chart_indices, dtype=jnp.int32).reshape((-1,))

    @property
    def num_charts(self) -> int:
        return self.chart_indices.shape[0]

    @property
    def reference_dimension(self) -> int:
        return self.base.reference_dimension

    @property
    def ambient_dimension(self) -> int:
        return self.base.ambient_dimension

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        return self.base.map(self.chart_indices[chart_indices], reference)

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        return self.base.jacobian(self.chart_indices[chart_indices], reference)


@final
class _TranslatedBoundaryMap(AbstractBoundaryMap):
    base: AbstractBoundaryMap
    offset: Array

    def __init__(self, base: AbstractBoundaryMap, offset: Array) -> None:
        offset_ = jnp.asarray(offset, dtype=jnp.float64).reshape((-1,))
        if offset_.shape != (base.ambient_dimension,):
            raise ValueError(
                f"Translation offset must have shape ({base.ambient_dimension},)."
            )
        self.base = base
        self.offset = offset_

    @property
    def num_charts(self) -> int:
        return self.base.num_charts

    @property
    def reference_dimension(self) -> int:
        return self.base.reference_dimension

    @property
    def ambient_dimension(self) -> int:
        return self.base.ambient_dimension

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        return self.base.map(chart_indices, reference) + self.offset

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        return self.base.jacobian(chart_indices, reference)


@final
class _CircleBoundaryMap(AbstractBoundaryMap):
    center: Array
    radius: Array

    def __init__(self, center: Array, radius: Array) -> None:
        self.center = jnp.asarray(center, dtype=jnp.float64).reshape((2,))
        self.radius = jnp.asarray(radius, dtype=jnp.float64).reshape(())

    @property
    def num_charts(self) -> int:
        return 4

    @property
    def reference_dimension(self) -> int:
        return 1

    @property
    def ambient_dimension(self) -> int:
        return 2

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        angle = 0.5 * jnp.pi * (chart_indices.astype(reference.dtype) + reference[..., 0])
        direction = jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1)
        center = jnp.reshape(self.center, (1,) * (direction.ndim - 1) + self.center.shape)
        return center + self.radius * direction

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        del chart_indices
        return jnp.broadcast_to(0.5 * jnp.pi * self.radius, reference.shape[:-1])


@final
class _SphereBoundaryMap(AbstractBoundaryMap):
    center: Array
    radius: Array

    def __init__(self, center: Array, radius: Array) -> None:
        self.center = jnp.asarray(center, dtype=jnp.float64).reshape((3,))
        self.radius = jnp.asarray(radius, dtype=jnp.float64).reshape(())

    @property
    def num_charts(self) -> int:
        return 2

    @property
    def reference_dimension(self) -> int:
        return 2

    @property
    def ambient_dimension(self) -> int:
        return 3

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        chart = chart_indices.astype(reference.dtype)
        first = reference[..., 0]
        second = reference[..., 1]
        square_first = jnp.where(chart == 0.0, first, 1.0 - second)
        square_second = jnp.where(chart == 0.0, second, first + second)
        azimuth = 2.0 * jnp.pi * square_first
        vertical = 1.0 - 2.0 * square_second
        radial = jnp.sqrt(jnp.maximum(1.0 - vertical * vertical, 0.0))
        direction = jnp.stack(
            (
                radial * jnp.cos(azimuth),
                radial * jnp.sin(azimuth),
                vertical,
            ),
            axis=-1,
        )
        center = jnp.reshape(self.center, (1,) * (direction.ndim - 1) + self.center.shape)
        return center + self.radius * direction

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        del chart_indices
        return jnp.broadcast_to(
            4.0 * jnp.pi * self.radius**2,
            reference.shape[:-1],
        )


@final
class _BoxBoundaryMap(AbstractBoundaryMap):
    origins: Array
    first_axes: Array
    second_axes: Array
    jacobians: Array

    def __init__(self, center: Array, size: Array) -> None:
        center_ = jnp.asarray(center, dtype=jnp.float64).reshape((3,))
        size_ = jnp.asarray(size, dtype=jnp.float64).reshape((3,))
        half = 0.5 * size_
        hx, hy, hz = half
        dx, dy, dz = size_
        self.origins = center_ + jnp.asarray(
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
            ]
        )
        self.first_axes = jnp.asarray(
            [
                [0.0, dy, 0.0],
                [0.0, dy, 0.0],
                [dx, 0.0, 0.0],
                [dx, 0.0, 0.0],
                [dx, 0.0, 0.0],
                [dx, 0.0, 0.0],
            ]
        )
        self.second_axes = jnp.asarray(
            [
                [0.0, 0.0, dz],
                [0.0, 0.0, dz],
                [0.0, 0.0, dz],
                [0.0, 0.0, dz],
                [0.0, dy, 0.0],
                [0.0, dy, 0.0],
            ]
        )
        self.jacobians = jnp.asarray(
            [dy * dz, dy * dz, dx * dz, dx * dz, dx * dy, dx * dy]
        )

    @property
    def num_charts(self) -> int:
        return 6

    @property
    def reference_dimension(self) -> int:
        return 2

    @property
    def ambient_dimension(self) -> int:
        return 3

    def map(self, chart_indices: Array, reference: Array, /) -> Array:
        origins = self.origins[chart_indices]
        first_axes = self.first_axes[chart_indices]
        second_axes = self.second_axes[chart_indices]
        return (
            origins + reference[..., :1] * first_axes + reference[..., 1:2] * second_axes
        )

    def jacobian(self, chart_indices: Array, reference: Array, /) -> Array:
        del reference
        return self.jacobians[chart_indices]


def circle_boundary_atlas(
    center: Array,
    radius: Array,
    /,
    *,
    source_id: str,
) -> BoundaryAtlas:
    return BoundaryAtlas(
        _CircleBoundaryMap(center, radius),
        source_entity_ids=jnp.zeros((4,), dtype=jnp.int32),
        source_id=source_id,
    )


def sphere_boundary_atlas(
    center: Array,
    radius: Array,
    /,
    *,
    source_id: str,
) -> BoundaryAtlas:
    triangle = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    return BoundaryAtlas(
        _SphereBoundaryMap(center, radius),
        source_entity_ids=jnp.asarray([0, 0], dtype=jnp.int32),
        orientation=-jnp.ones((2,), dtype=jnp.float64),
        source_id=source_id,
        trim_domains=(TrimDomain(triangle), TrimDomain(triangle)),
    )


def box_boundary_atlas(
    center: Array,
    size: Array,
    /,
    *,
    source_id: str,
) -> BoundaryAtlas:
    return BoundaryAtlas(
        _BoxBoundaryMap(center, size),
        orientation=jnp.asarray([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0]),
        physical_tags=("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"),
        source_entity_ids=jnp.arange(6, dtype=jnp.int32),
        source_id=source_id,
    )


BoundaryMap = AbstractBoundaryMap


__all__ = [
    "AbstractBoundaryMap",
    "TrimDomain",
    "BoundaryAtlas",
    "BoundaryFrame",
    "BoundaryMap",
]
