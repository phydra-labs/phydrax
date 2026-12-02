#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native interval-certified curve and surface intersection source roots."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from importlib import import_module
from typing import (
    Any,
    Callable,
    cast,
    final,
    Literal,
    Protocol,
    runtime_checkable,
    Sequence,
    TYPE_CHECKING,
    TypeAlias,
)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ...discretization._exact_algebraic_geometry import (
    coefficient_interval,
    coefficient_payload,
    ExactScalar,
    RadicalElement,
)
from ...typing import checked, parse
from .._interval_enclosure import (
    IntervalExtensionError,
    prepare_interval_function,
)
from .._rational import (
    binary64_dot,
    binary64_matmul,
    binary64_norm,
    fraction_down,
    fraction_up,
    rational_cross,
    rational_dot,
    rational_vector,
)
from ._bspline_ops import eval_bspline_curve_host, eval_surface_patch_host
from ._intersection_curve import (
    _UnresolvedChartEnclosure,
    CurveTrimSegment,
    IntersectionCurve,
    IntersectionEndpointKind,
    IntersectionPCurve,
    IntersectionSide,
    interval_context,
    SurfacePairSystem,
    SurfaceRegion,
)
from ._intersection_kernel import (
    IntervalEvaluator,
    krawczyk,
    KrawczykEvaluator,
    KrawczykResult,
)
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    CircleCurve,
    ConicParameterRoot,
    CylinderPatch,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
    SpherePatch,
)
from ._trim_helpers import period_offset, period_scalar_bounds, PeriodOffset


ParametricIntersectionKind: TypeAlias = Literal[
    "crossing", "tangent_point", "tangent_curve", "singular_point"
]
ParametricIntersectionCertificate: TypeAlias = Literal[
    "krawczyk", "tangency-krawczyk", "analytic-contact"
]
UnresolvedIntersectionReason: TypeAlias = Literal[
    "resolution", "singular", "continuation"
]


class _SourceEdgeLift(Protocol):
    """Structural source correspondence accepted by joint-root image proofs."""

    curve: AbstractCurve
    surface: AbstractSurfacePatch
    pcurve: AbstractCurve
    first: float
    last: float


@runtime_checkable
class _HasCurveBoundingBox(Protocol):
    def bounding_box(self, first: float, last: float, /) -> np.ndarray: ...


@runtime_checkable
class _HasIdentityPayload(Protocol):
    def identity_payload(self) -> dict[str, object]: ...


def _eval_curve_points_host(curve: AbstractCurve, params: np.ndarray, /) -> np.ndarray:
    """Fast host batch evaluation of curve points with shape ``(N, dim)``."""
    ts = np.asarray(params, dtype=np.float64).reshape((-1,))
    count = ts.shape[0]
    dim = curve.ambient_dimension
    if count == 0:
        return np.empty((0, dim), dtype=np.float64)
    if isinstance(curve, LineCurve):
        origin = np.asarray(curve.origin, dtype=np.float64)
        direction = np.asarray(curve.direction, dtype=np.float64)
        return origin[None, :] + ts[:, None] * direction[None, :]
    if isinstance(curve, ExactLineCurve):
        first = np.asarray(curve.first, dtype=np.float64)
        last = np.asarray(curve.last, dtype=np.float64)
        return first[None, :] + ts[:, None] * (last - first)[None, :]
    if isinstance(curve, CircleCurve):
        center = np.asarray(curve.center, dtype=np.float64)
        e1 = np.asarray(curve.first_axis, dtype=np.float64)
        e2 = np.asarray(curve.second_axis, dtype=np.float64)
        radius = float(curve.radius)
        return center[None, :] + radius * (
            np.cos(ts)[:, None] * e1[None, :] + np.sin(ts)[:, None] * e2[None, :]
        )
    if isinstance(curve, EllipseCurve):
        center = np.asarray(curve.center, dtype=np.float64)
        e1 = np.asarray(curve.first_axis, dtype=np.float64)
        e2 = np.asarray(curve.second_axis, dtype=np.float64)
        r1 = float(curve.first_radius)
        r2 = float(curve.second_radius)
        return (
            center[None, :]
            + (r1 * np.cos(ts))[:, None] * e1[None, :]
            + (r2 * np.sin(ts))[:, None] * e2[None, :]
        )
    if isinstance(curve, BSplineCurve):
        points, _ = eval_bspline_curve_host(
            np.asarray(curve.knots, dtype=np.float64),
            np.asarray(curve.control_points, dtype=np.float64),
            np.asarray(curve.weights, dtype=np.float64),
            curve.degree,
            ts,
            max_order=0,
        )
        return points
    return np.asarray(
        curve.evaluate(jnp.asarray(ts, dtype=jnp.float64)), dtype=np.float64
    ).reshape((count, dim))


@final
class ParametricIntersectionPolicy(StrictModule):
    """Physical coincidence/tangency and finite mathematical resolution controls."""

    relative_resolution: float = eqx.field(static=True)
    relative_probe: float = eqx.field(static=True)
    relative_coincidence: float = eqx.field(static=True)
    relative_tangency: float = eqx.field(static=True)
    relative_junction: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        relative_resolution: float = 1.0e-10,
        relative_probe: float = 1.0e-2,
        relative_coincidence: float = 1.0e-11,
        relative_tangency: float = 1.0e-10,
        relative_junction: float = 1.0e-3,
    ) -> None:
        values = (
            relative_resolution,
            relative_probe,
            relative_coincidence,
            relative_tangency,
            relative_junction,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError(
                "Intersection tolerances and resolution must be finite and positive."
            )
        if relative_resolution >= relative_probe:
            raise ValueError("relative_resolution must be smaller than relative_probe.")
        self.relative_resolution = float(relative_resolution)
        self.relative_probe = float(relative_probe)
        self.relative_coincidence = float(relative_coincidence)
        self.relative_tangency = float(relative_tangency)
        self.relative_junction = float(relative_junction)


@final
class ParametricIntersectionPoint(StrictModule):
    """A root equation plus isolating source-parameter box and rounded realization."""

    kind: ParametricIntersectionKind = eqx.field(static=True)
    certificate: ParametricIntersectionCertificate = eqx.field(static=True)
    parameters: Array
    parameter_lower: Array
    parameter_upper: Array
    point: Array
    point_exact: tuple[Fraction, ...] | None = eqx.field(static=True)
    gap_bound: float = eqx.field(static=True)
    condition_estimate: float = eqx.field(static=True)
    branch_count: int = eqx.field(static=True)
    root_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        kind: ParametricIntersectionKind,
        certificate: ParametricIntersectionCertificate,
        parameters: ArrayLike,
        parameter_lower: ArrayLike,
        parameter_upper: ArrayLike,
        point: ArrayLike,
        point_exact: tuple[Fraction, ...] | None = None,
        gap_bound: float,
        condition_estimate: float,
        branch_count: int = -1,
        root_id: str | None = None,
    ) -> None:
        params = np.asarray(parameters, dtype=np.float64)
        lower = np.asarray(parameter_lower, dtype=np.float64)
        upper = np.asarray(parameter_upper, dtype=np.float64)
        xyz = np.asarray(point, dtype=np.float64)
        if params.ndim != 1 or lower.shape != params.shape or upper.shape != params.shape:
            raise ValueError(
                "Intersection point parameters and isolating bounds must be aligned vectors."
            )
        if (
            np.any(~np.isfinite(params))
            or np.any(~np.isfinite(lower))
            or np.any(~np.isfinite(upper))
            or np.any(lower > upper)
        ):
            raise ValueError("Intersection point root boxes must be finite and ordered.")
        if xyz.ndim != 1 or not np.all(np.isfinite(xyz)):
            raise ValueError("Intersection point realization must be a finite vector.")
        exact_point = None if point_exact is None else tuple(point_exact)
        if exact_point is not None:
            if len(exact_point) != xyz.shape[0] or any(
                not isinstance(value, Fraction) for value in exact_point
            ):
                raise TypeError(
                    "point_exact must contain one Fraction per spatial coordinate."
                )
            exact_rounding = np.asarray(
                tuple(float(value) for value in exact_point), dtype=np.float64
            )
            if not np.array_equal(exact_rounding, xyz):
                raise ValueError(
                    "Rounded point must realize its exact Fraction source root."
                )
        if not math.isfinite(gap_bound) or gap_bound < 0 or branch_count < -1:
            raise ValueError("Intersection gap and branch count are invalid.")
        self.kind, self.certificate = kind, certificate
        self.parameters = jnp.asarray(params)
        self.parameter_lower = jnp.asarray(lower)
        self.parameter_upper = jnp.asarray(upper)
        self.point = jnp.asarray(xyz)
        self.point_exact = exact_point
        self.gap_bound = float(gap_bound)
        self.condition_estimate = float(condition_estimate)
        self.branch_count = int(branch_count)
        self.root_id = root_id or canonical_fingerprint(
            {
                "kind": "parametric-intersection-root",
                "parameters": tuple(float(value).hex() for value in params),
                "lower": tuple(float(value).hex() for value in lower),
                "upper": tuple(float(value).hex() for value in upper),
                "point_exact": None
                if exact_point is None
                else tuple((value.numerator, value.denominator) for value in exact_point),
            }
        )


@final
class CoincidentParameterRegion(StrictModule):
    """Certified parameter cells in which the source operands coincide."""

    cell_lower: Array
    cell_upper: Array
    partial: Array
    distance_bound: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        cell_lower: ArrayLike,
        cell_upper: ArrayLike,
        partial: ArrayLike,
        distance_bound: float,
    ) -> None:
        lower = np.asarray(cell_lower, dtype=np.float64)
        upper = np.asarray(cell_upper, dtype=np.float64)
        partial_ = np.asarray(partial, dtype=np.bool_)
        if (
            lower.ndim != 2
            or upper.shape != lower.shape
            or partial_.shape != (lower.shape[0],)
        ):
            raise ValueError("Coincident parameter cells must have aligned arrays.")
        if (
            np.any(~np.isfinite(lower))
            or np.any(~np.isfinite(upper))
            or np.any(lower > upper)
        ):
            raise ValueError("Coincident parameter cells must be finite and ordered.")
        if not math.isfinite(distance_bound) or distance_bound < 0.0:
            raise ValueError("Coincident distance bound must be finite and nonnegative.")
        self.cell_lower = jnp.asarray(lower)
        self.cell_upper = jnp.asarray(upper)
        self.partial = jnp.asarray(partial_)
        self.distance_bound = float(distance_bound)


@final
class UnresolvedParameterRegion(StrictModule):
    lower: Array
    upper: Array
    reason: UnresolvedIntersectionReason = eqx.field(static=True)

    def __init__(
        self, lower: ArrayLike, upper: ArrayLike, reason: UnresolvedIntersectionReason
    ) -> None:
        lo = np.asarray(lower, dtype=np.float64)
        hi = np.asarray(upper, dtype=np.float64)
        if (
            lo.ndim != 1
            or hi.shape != lo.shape
            or not np.all(np.isfinite(lo))
            or not np.all(np.isfinite(hi))
            or np.any(lo > hi)
        ):
            raise ValueError("Unresolved parameter boxes must be finite and ordered.")
        reason_ = parse(reason, UnresolvedIntersectionReason, "reason")
        self.lower, self.upper, self.reason = (
            jnp.asarray(lo),
            jnp.asarray(hi),
            reason_,
        )


@final
class CurveIntersectionResult(StrictModule):
    points: tuple[ParametricIntersectionPoint, ...]
    coincident: tuple[CoincidentParameterRegion, ...]
    unresolved: tuple[UnresolvedParameterRegion, ...]

    def __init__(
        self,
        points: Sequence[ParametricIntersectionPoint] = (),
        coincident: Sequence[CoincidentParameterRegion] = (),
        unresolved: Sequence[UnresolvedParameterRegion] = (),
    ) -> None:
        self.points, self.coincident, self.unresolved = (
            tuple(points),
            tuple(coincident),
            tuple(unresolved),
        )

    @property
    def complete(self) -> bool:
        return not self.unresolved and not any(
            np.any(region.partial) for region in self.coincident
        )


@final
class SurfaceIntersectionResult(StrictModule):
    curves: tuple[IntersectionCurve, ...]
    points: tuple[ParametricIntersectionPoint, ...]
    coincident: tuple[CoincidentParameterRegion, ...]
    unresolved: tuple[UnresolvedParameterRegion, ...]

    def __init__(
        self,
        curves: Sequence[IntersectionCurve] = (),
        points: Sequence[ParametricIntersectionPoint] = (),
        coincident: Sequence[CoincidentParameterRegion] = (),
        unresolved: Sequence[UnresolvedParameterRegion] = (),
    ) -> None:
        self.curves, self.points = tuple(curves), tuple(points)
        self.coincident, self.unresolved = tuple(coincident), tuple(unresolved)

    @property
    def complete(self) -> bool:
        return (
            not self.unresolved
            and not any(np.any(region.partial) for region in self.coincident)
            and all(
                curve.fully_certified
                and curve.start_kind != "uncertified"
                and curve.end_kind != "uncertified"
                for curve in self.curves
            )
        )


@final
class CurveRange(StrictModule):
    curve: AbstractCurve
    first: float = eqx.field(static=True)
    last: float = eqx.field(static=True)

    @checked
    def __init__(
        self, curve: AbstractCurve, first: float | None = None, last: float | None = None
    ) -> None:
        domain = curve.parameter_domain
        period = curve.period
        lower = (
            (domain[0] if domain is not None else 0.0) if first is None else float(first)
        )
        upper = (
            (
                domain[1]
                if domain is not None
                else (float(period) if period is not None else 1.0)
            )
            if last is None
            else float(last)
        )
        if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
            raise ValueError("CurveRange endpoints must be finite and nondecreasing.")
        if domain is not None and (lower < domain[0] or upper > domain[1]):
            raise ValueError("CurveRange must lie inside its source parameter domain.")
        self.curve, self.first, self.last = curve, lower, upper


def _curve_chart_affine(curve: AbstractCurve, /) -> tuple[Fraction, Fraction, int] | None:
    if isinstance(curve, IntersectionPCurve):
        if curve.reversed:
            return (
                Fraction(-1),
                Fraction.from_float(curve.first) + Fraction.from_float(curve.last),
                curve.curve.num_charts,
            )
        return Fraction(1), Fraction(0), curve.curve.num_charts
    if isinstance(curve, CurveTrimSegment):
        source = _curve_chart_affine(curve.curve)
        if source is None:
            return None
        inner_scale, inner_offset, count = source
        first, last = Fraction.from_float(curve.first), Fraction.from_float(curve.last)
        if curve.reversed:
            scale, offset = first - last, last
        else:
            scale, offset = last - first, first
        return inner_scale * scale, inner_scale * offset + inner_offset, count
    return None


def _curve_chart_intervals(
    curve: AbstractCurve, first: float, last: float, /
) -> tuple[tuple[float, float, int | None], ...] | None:
    affine = _curve_chart_affine(curve)
    if affine is None:
        return ((first, last, None),)
    scale, offset, count = affine
    if scale == 0:
        return None
    parameter_first = Fraction.from_float(float(first))
    parameter_last = Fraction.from_float(float(last))
    branch_first = scale * parameter_first + offset
    branch_last = scale * parameter_last + offset
    branch_lower, branch_upper = sorted((branch_first, branch_last))
    first_boundary = branch_lower.numerator // branch_lower.denominator + 1
    stop_boundary = math.ceil(branch_upper)
    cuts = [float(first), float(last)]
    for boundary in range(first_boundary, stop_boundary):
        parameter = (Fraction(boundary) - offset) / scale
        if parameter_first < parameter < parameter_last:
            numeric = float(parameter)
            if Fraction.from_float(numeric) != parameter:
                return None
            cuts.append(numeric)
    cuts.sort()
    segments: list[tuple[float, float, int | None]] = []
    for lower, upper in zip(cuts[:-1], cuts[1:], strict=True):
        middle = (Fraction.from_float(lower) + Fraction.from_float(upper)) / 2
        source_middle = scale * middle + offset
        chart = source_middle.numerator // source_middle.denominator
        if chart == count:
            chart -= 1
        source_ends = (
            scale * Fraction.from_float(lower) + offset,
            scale * Fraction.from_float(upper) + offset,
        )
        if (
            chart < 0
            or chart >= count
            or min(source_ends) < chart
            or max(source_ends) > chart + 1
        ):
            return None
        segments.append((lower, upper, int(chart)))
    return tuple(segments)


def _curve_value_on_chart(
    curve: AbstractCurve, parameter: ArrayLike, chart: int | None, /
) -> Array:
    parameter_ = jnp.asarray(parameter, dtype=jnp.float64)
    if chart is None:
        return curve.evaluate(parameter_)
    if isinstance(curve, IntersectionPCurve):
        return curve._evaluate_on_chart(parameter_, chart)
    if isinstance(curve, CurveTrimSegment):
        return _curve_value_on_chart(
            curve.curve, curve.source_parameters(parameter_), chart
        )
    raise ValueError("A fixed chart index requires a chart-bearing source curve.")


def _curve_chart_evaluator(
    curve: AbstractCurve, chart: int | None, /
) -> Callable[[Array], Array]:
    if isinstance(curve, CurveTrimSegment):
        source = _curve_chart_evaluator(curve.curve, chart)
        return lambda parameter: source(
            jnp.asarray(curve.source_parameters(parameter), dtype=jnp.float64)
        )
    if chart is None:
        return curve.evaluate
    if isinstance(curve, IntersectionPCurve):
        return curve._chart_evaluator(chart)
    raise ValueError("A fixed chart index requires a chart-bearing source curve.")


def _curve_chart_periods(
    curve: AbstractCurve, /
) -> tuple[tuple[float | None, float | None], tuple[str | None, str | None]] | None:
    if isinstance(curve, IntersectionPCurve):
        patch = (
            curve.curve.first.patch if curve.side == "first" else curve.curve.second.patch
        )
        return patch.periods, patch.native_period_symbols()
    if isinstance(curve, CurveTrimSegment):
        return _curve_chart_periods(curve.curve)
    return None


def _periodic_boxes_overlap(
    first_lower: float,
    first_upper: float,
    second_lower: float,
    second_upper: float,
    /,
) -> bool:
    first_lower_exact = Fraction.from_float(float(first_lower))
    first_upper_exact = Fraction.from_float(float(first_upper))
    second_lower_exact = Fraction.from_float(float(second_lower))
    second_upper_exact = Fraction.from_float(float(second_upper))
    period_lower, period_upper = period_scalar_bounds(
        PeriodOffset(Fraction(0), Fraction(1))
    )
    if (
        first_upper_exact - first_lower_exact >= period_upper
        or second_upper_exact - second_lower_exact >= period_upper
    ):
        return True
    difference_lower = second_lower_exact - first_upper_exact
    difference_upper = second_upper_exact - first_lower_exact
    shifts: list[int] = []
    if difference_upper >= 0:
        lower_shift = max(0, math.ceil(difference_lower / period_upper))
        upper_shift = math.floor(difference_upper / period_lower)
        shifts.extend(range(lower_shift, upper_shift + 1))
    if difference_lower <= 0:
        lower_shift = math.ceil(difference_lower / period_lower)
        upper_shift = min(-1, math.floor(difference_upper / period_upper))
        shifts.extend(range(lower_shift, upper_shift + 1))
    for shift in shifts:
        shift_lower, shift_upper = period_scalar_bounds(
            PeriodOffset(Fraction(0), Fraction(shift))
        )
        if (
            first_lower_exact + shift_lower <= second_upper_exact
            and second_lower_exact <= first_upper_exact + shift_upper
        ):
            return True
    return False


def _trim_chart_boxes_disjoint(
    first: AbstractCurve,
    first_lower: float,
    first_upper: float,
    second: AbstractCurve,
    second_lower: float,
    second_upper: float,
    source_patch: AbstractSurfacePatch | None,
    /,
) -> bool:
    try:
        first_box = np.asarray(
            first.bounding_box(first_lower, first_upper), dtype=np.float64
        )
        second_box = np.asarray(
            second.bounding_box(second_lower, second_upper), dtype=np.float64
        )
    except (NotImplementedError, IntervalExtensionError):
        return False
    if (
        first_box.shape != (2, 2)
        or second_box.shape != (2, 2)
        or not np.all(np.isfinite(first_box))
        or not np.all(np.isfinite(second_box))
    ):
        return False
    if source_patch is not None:
        periods = source_patch.periods
        symbols = source_patch.native_period_symbols()
    else:
        first_periods = _curve_chart_periods(first)
        second_periods = _curve_chart_periods(second)
        if first_periods is None and second_periods is None:
            return False
        periods = tuple(
            (
                first_periods[0][axis]
                if first_periods is not None
                else second_periods[0][axis]
                if second_periods is not None
                else None
            )
            for axis in range(2)
        )
        symbols = tuple(
            "two_pi"
            if (
                (first_periods is not None and first_periods[1][axis] == "two_pi")
                or (second_periods is not None and second_periods[1][axis] == "two_pi")
            )
            else None
            for axis in range(2)
        )
    for axis in range(2):
        if symbols[axis] == "two_pi" and periods[axis] is not None:
            if not _periodic_boxes_overlap(
                first_box[0, axis],
                first_box[1, axis],
                second_box[0, axis],
                second_box[1, axis],
            ):
                return True
        elif (
            first_box[1, axis] < second_box[0, axis]
            or second_box[1, axis] < first_box[0, axis]
        ):
            return True
    return False


@final
class _CurveSurfaceSourceBounds(StrictModule):
    """Source enclosures, distinct from curve and surface execution shadows."""

    curve: AbstractCurve
    surface: AbstractSurfacePatch
    derivative: bool = eqx.field(static=True)

    def __init__(
        self, curve: AbstractCurve, surface: AbstractSurfacePatch, derivative: bool, /
    ) -> None:
        if not isinstance(curve, AbstractCurve) or not isinstance(
            surface, AbstractSurfacePatch
        ):
            raise TypeError("Curve/surface bounds require native source carriers.")
        if not isinstance(derivative, bool):
            raise TypeError("The derivative role must be a bool.")
        if curve.ambient_dimension != 3:
            raise ValueError("Curve/surface bounds require a spatial curve.")
        self.curve, self.surface, self.derivative = curve, surface, derivative

    def evaluate(
        self, lower: np.ndarray, upper: np.ndarray, /
    ) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
        if lo.ndim != 2 or lo.shape[1] != 3 or hi.shape != lo.shape:
            raise ValueError("Curve/surface boxes require aligned (count, 3) arrays.")
        shape = (lo.shape[0], 3, 3) if self.derivative else (lo.shape[0], 3)
        result_lower = np.empty(shape, dtype=np.float64)
        result_upper = np.empty(shape, dtype=np.float64)
        from .._interval_enclosure import interval_subtract

        for row in range(lo.shape[0]):
            first, last = float(lo[row, 0]), float(hi[row, 0])
            box = np.stack((lo[row, 1:], hi[row, 1:]))
            if self.derivative:
                curve_lower, curve_upper = self.curve.derivative_bounds(first, last)
                surface_lower, surface_upper = self.surface.derivative_bounds(box)
                if (
                    np.shape(curve_lower) != (3,)
                    or np.shape(curve_upper) != (3,)
                    or np.shape(surface_lower) != (3, 2)
                    or np.shape(surface_upper) != (3, 2)
                ):
                    raise ValueError(
                        "Source derivative enclosures have incompatible shapes."
                    )
                result_lower[row, :, 0], result_upper[row, :, 0] = (
                    curve_lower,
                    curve_upper,
                )
                result_lower[row, :, 1:] = -surface_upper
                result_upper[row, :, 1:] = -surface_lower
            else:
                curve_box = np.asarray(
                    self.curve.bounding_box(first, last), dtype=np.float64
                )
                surface_box = np.asarray(self.surface.bounding_box(box), dtype=np.float64)
                if curve_box.shape != (2, 3) or surface_box.shape != (2, 3):
                    raise ValueError("Source point enclosures have incompatible shapes.")
                result_lower[row], result_upper[row] = interval_subtract(
                    (curve_box[0], curve_box[1]), (surface_box[0], surface_box[1])
                )
        if (
            not np.all(np.isfinite(result_lower))
            or not np.all(np.isfinite(result_upper))
            or np.any(result_lower > result_upper)
        ):
            raise ValueError("Source enclosures must be finite and ordered.")
        return result_lower, result_upper


@final
class _TrimSourceBounds(StrictModule):
    """Use native source enclosures, not the numerical solver inside a p-curve."""

    first: AbstractCurve
    second: AbstractCurve
    derivative: bool = eqx.field(static=True)
    charts: tuple[int | None, int | None] = eqx.field(static=True)
    constant_columns: tuple[bool, bool] = eqx.field(static=True)
    jacobian_lower: np.ndarray
    jacobian_upper: np.ndarray

    def __init__(
        self,
        first: AbstractCurve,
        second: AbstractCurve,
        derivative: bool,
        charts: tuple[int | None, int | None],
        /,
    ) -> None:
        from ._patches import _linear_pcurve_velocity

        velocities = _linear_pcurve_velocity(first), _linear_pcurve_velocity(second)
        lower = np.zeros((2, 2), dtype=np.float64)
        upper = np.zeros((2, 2), dtype=np.float64)
        for column, velocity in enumerate(velocities):
            if velocity is None:
                continue
            for axis, value in enumerate(velocity):
                first_bound, last_bound = coefficient_interval(
                    value if column == 0 else -value, bits=160
                )
                lower[axis, column] = fraction_down(first_bound)
                upper[axis, column] = fraction_up(last_bound)
        self.first, self.second, self.derivative = first, second, derivative
        self.charts = charts
        self.constant_columns = velocities[0] is not None, velocities[1] is not None
        self.jacobian_lower, self.jacobian_upper = lower, upper

    def evaluate(
        self, lower: np.ndarray, upper: np.ndarray, /
    ) -> tuple[np.ndarray, np.ndarray]:
        from .._interval_enclosure import interval_subtract
        from ._intersection_curve import _curve_source_bounds

        lo, hi = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
        if lo.ndim != 2 or lo.shape[1] != 2 or hi.shape != lo.shape:
            raise ValueError("Trim boxes require aligned (count, 2) arrays.")
        if self.derivative and all(self.constant_columns):
            shape = (lo.shape[0], 2, 2)
            return (
                np.broadcast_to(self.jacobian_lower, shape),
                np.broadcast_to(self.jacobian_upper, shape),
            )
        shape = (lo.shape[0], 2, 2) if self.derivative else (lo.shape[0], 2)
        result_lower = (
            np.broadcast_to(self.jacobian_lower, shape).copy()
            if self.derivative
            else np.empty(shape, dtype=np.float64)
        )
        result_upper = (
            np.broadcast_to(self.jacobian_upper, shape).copy()
            if self.derivative
            else np.empty_like(result_lower)
        )
        for row in range(lo.shape[0]):
            if self.derivative:
                for column, curve in enumerate((self.first, self.second)):
                    if self.constant_columns[column]:
                        continue
                    low, high = _curve_source_bounds(
                        curve,
                        float(lo[row, column]),
                        float(hi[row, column]),
                        derivative=True,
                        chart_index=self.charts[column],
                    )
                    if np.shape(low) != (2,) or np.shape(high) != (2,):
                        raise ValueError("Trim source derivatives must have shape (2,).")
                    result_lower[row, :, column] = low if column == 0 else -high
                    result_upper[row, :, column] = high if column == 0 else -low
                continue
            first = _curve_source_bounds(
                self.first,
                float(lo[row, 0]),
                float(hi[row, 0]),
                chart_index=self.charts[0],
            )
            second = _curve_source_bounds(
                self.second,
                float(lo[row, 1]),
                float(hi[row, 1]),
                chart_index=self.charts[1],
            )
            result_lower[row], result_upper[row] = interval_subtract(first, second)
        if (
            not np.all(np.isfinite(result_lower))
            or not np.all(np.isfinite(result_upper))
            or np.any(result_lower > result_upper)
        ):
            raise ValueError("Trim source enclosures must be finite and ordered.")
        return result_lower, result_upper


def _trim_source_enclosures(
    first: AbstractCurve,
    second: AbstractCurve,
    first_chart: int | None,
    second_chart: int | None,
    /,
) -> tuple[IntervalEvaluator | None, IntervalEvaluator | None]:
    from ._patches import _linear_pcurve_velocity

    if (
        first_chart is not None
        or second_chart is not None
        or (
            _linear_pcurve_velocity(first) is not None
            and _linear_pcurve_velocity(second) is not None
        )
    ):
        charts = first_chart, second_chart
        return _TrimSourceBounds(first, second, False, charts), _TrimSourceBounds(
            first, second, True, charts
        )
    return None, None


def _curve_surface_residual(
    curve: AbstractCurve, surface: AbstractSurfacePatch, values: Array, /
) -> Array:
    return curve.evaluate(values[0]) - surface.evaluate(values[1:])


@final
class _RootEquation(StrictModule):
    function: Callable[[Array], Array]
    dimension: int = eqx.field(static=True)
    value: IntervalEvaluator
    jacobian: IntervalEvaluator

    def __init__(
        self,
        function: Callable[[Array], Array],
        dimension: int,
        *,
        source_value: IntervalEvaluator | None = None,
        source_jacobian: IntervalEvaluator | None = None,
    ) -> None:
        self.function = function
        self.dimension = dimension
        self.value = (
            prepare_interval_function(function, dimension)
            if source_value is None
            else source_value
        )
        self.jacobian = (
            prepare_interval_function(jax.jacfwd(function), dimension)
            if source_jacobian is None
            else source_jacobian
        )

    def point_jacobians(self, points: np.ndarray, /) -> np.ndarray:
        values = jnp.asarray(points, dtype=jnp.float64)
        return np.asarray(jax.vmap(jax.jacfwd(self.function))(values), dtype=np.float64)


def _root_witness(
    system: _RootEquation, lower: ArrayLike, upper: ArrayLike, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if lo.shape != (system.dimension,) or hi.shape != lo.shape or np.any(lo >= hi):
        raise ValueError(
            "A root isolation box must have positive finite width in every parameter."
        )
    if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        raise ValueError("A root isolation box must be finite.")
    result = krawczyk(system, lo[None], hi[None])
    if not bool(result.certified[0]):
        raise ValueError("The source root box does not certify a unique regular root.")
    contracted_lower = np.maximum(lo, result.lower[0])
    contracted_upper = np.minimum(hi, result.upper[0])
    point = 0.5 * contracted_lower + 0.5 * contracted_upper
    return (
        point,
        contracted_lower,
        contracted_upper,
        result.preconditioner[0],
        float(result.contraction[0]),
    )


@final
class TrimIntersectionRoot(StrictModule):
    first: AbstractCurve
    second: AbstractCurve
    parameter_lower: Array
    parameter_upper: Array
    parameters: Array
    enclosure_lower: Array
    enclosure_upper: Array
    preconditioner: Array
    endpoint_witness: ConicRootLineEndpointWitness | None
    contraction: float = eqx.field(static=True)
    root_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        first: AbstractCurve,
        second: AbstractCurve,
        /,
        *,
        parameter_lower: ArrayLike,
        parameter_upper: ArrayLike,
        endpoint_witness: ConicRootLineEndpointWitness | None = None,
    ) -> None:
        if (
            first.ambient_dimension != second.ambient_dimension
            or first.ambient_dimension != 2
        ):
            raise ValueError("TrimIntersectionRoot requires two planar source curves.")
        lower_input = np.asarray(parameter_lower, dtype=np.float64)
        upper_input = np.asarray(parameter_upper, dtype=np.float64)
        first_segments = _curve_chart_intervals(
            first, float(lower_input[0]), float(upper_input[0])
        )
        second_segments = _curve_chart_intervals(
            second, float(lower_input[1]), float(upper_input[1])
        )
        if (
            first_segments is None
            or second_segments is None
            or len(first_segments) != 1
            or len(second_segments) != 1
        ):
            raise ValueError(
                "TrimIntersectionRoot bounds must remain inside one certified source chart."
            )
        first_chart, second_chart = first_segments[0][2], second_segments[0][2]
        if endpoint_witness is not None:
            if not isinstance(endpoint_witness, ConicRootLineEndpointWitness):
                raise TypeError(
                    "TrimIntersectionRoot.endpoint_witness must be a "
                    "ConicRootLineEndpointWitness or None."
                )
            if not endpoint_witness.binds_curves(first, second):
                raise ValueError(
                    "A conic endpoint witness must bind the exact trim operands."
                )
            witness_box = endpoint_witness.parameter_box()
            if np.any(lower_input > witness_box[0]) or np.any(
                upper_input < witness_box[1]
            ):
                raise ValueError(
                    "TrimIntersectionRoot bounds must enclose the analytic endpoint image."
                )

        def residual(values: Array) -> Array:
            return _curve_value_on_chart(
                first, values[0], first_chart
            ) - _curve_value_on_chart(second, values[1], second_chart)

        source_value, source_jacobian = _trim_source_enclosures(
            first, second, first_chart, second_chart
        )
        system = _RootEquation(
            residual,
            2,
            source_value=source_value,
            source_jacobian=source_jacobian,
        )
        params, contracted_lower, contracted_upper, preconditioner, contraction = (
            _root_witness(system, lower_input, upper_input)
        )
        self.first, self.second = first, second
        self.parameter_lower, self.parameter_upper = (
            jnp.asarray(lower_input),
            jnp.asarray(upper_input),
        )
        self.parameters, self.preconditioner = (
            jnp.asarray(params),
            jnp.asarray(preconditioner),
        )
        self.enclosure_lower, self.enclosure_upper = (
            jnp.asarray(contracted_lower),
            jnp.asarray(contracted_upper),
        )
        self.endpoint_witness = endpoint_witness
        self.contraction = contraction
        self.root_id = canonical_fingerprint(
            {
                "kind": "trim-intersection-root",
                "first": _curve_payload(first),
                "second": _curve_payload(second),
                "lower": _float_hex(lower_input),
                "upper": _float_hex(upper_input),
                "endpoint_witness": (
                    None
                    if endpoint_witness is None
                    else endpoint_witness.identity_payload()
                ),
            }
        )

    def parameter_enclosure(self) -> np.ndarray:
        """Return the Krawczyk-contracted enclosure of the unique root.

        ``parameter_lower``/``parameter_upper`` remain the authored isolation
        box that proves uniqueness and names the root; the contracted box is a
        deterministic function of that definition.
        """
        return np.stack(
            (np.asarray(self.enclosure_lower), np.asarray(self.enclosure_upper))
        )


@final
class CurveSurfaceIntersectionRoot(StrictModule):
    curve: AbstractCurve | IntersectionCurve
    surface: SurfaceRegion
    parameter_lower: Array
    parameter_upper: Array
    parameters: Array
    preconditioner: Array
    endpoint_witness: ConicRootLineEndpointWitness | None
    tangent_witness: ExactLineCylinderTangency | None
    contraction: float = eqx.field(static=True)
    root_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        curve: AbstractCurve | IntersectionCurve,
        surface: SurfaceRegion,
        /,
        *,
        parameter_lower: ArrayLike,
        parameter_upper: ArrayLike,
        endpoint_witness: ConicRootLineEndpointWitness | None = None,
        tangent_witness: ExactLineCylinderTangency | None = None,
    ) -> None:
        if curve.ambient_dimension != 3:
            raise ValueError(
                "CurveSurfaceIntersectionRoot.curve must be three-dimensional."
            )

        lower_input = np.asarray(parameter_lower, dtype=np.float64)
        upper_input = np.asarray(parameter_upper, dtype=np.float64)
        if tangent_witness is not None:
            # A double root has a singular Jacobian, so no Krawczyk contraction
            # exists: the exact zero discriminant proves the root and its
            # multiplicity, and makes it the only root on the whole edge line.
            if endpoint_witness is not None or not isinstance(curve, AbstractCurve):
                raise ValueError(
                    "A tangent root takes only its exact multiplicity witness."
                )
            replay = ExactLineCylinderTangency(curve, surface)
            box = replay.parameter_box()
            if (
                replay.parameter_exact != tangent_witness.parameter_exact
                or replay.profile_exact != tangent_witness.profile_exact
                or lower_input.shape != (3,)
                or upper_input.shape != (3,)
                or np.any(box[0] < lower_input)
                or np.any(box[1] > upper_input)
            ):
                raise ValueError(
                    "A tangent root box must contain its replayed exact double root."
                )
            params = 0.5 * box[0] + 0.5 * box[1]
            preconditioner = np.zeros((3, 3), dtype=np.float64)
            # No contraction certifies a double root (1 is not below 1).
            contraction = 1.0
        elif endpoint_witness is None:

            def residual(values: Array) -> Array:
                return curve.evaluate(values[0]) - surface.patch.evaluate(values[1:])

            system = _RootEquation(residual, 3)
            params, _, _, preconditioner, contraction = _root_witness(
                system, lower_input, upper_input
            )
        else:
            if not isinstance(curve, AbstractCurve):
                raise TypeError(
                    "A constructive endpoint requires a native spatial curve."
                )
            endpoint_witness.require_current()
            point_box = endpoint_witness.curve_surface_parameter_box(curve, surface)
            if (
                lower_input.shape != (3,)
                or upper_input.shape != (3,)
                or not np.all(np.isfinite(lower_input))
                or not np.all(np.isfinite(upper_input))
                or np.any(lower_input >= upper_input)
                or np.any(point_box[0] < lower_input)
                or np.any(point_box[1] > upper_input)
            ):
                raise ValueError(
                    "A spatial endpoint root needs a finite isolation box containing its source witness."
                )
            system = _RootEquation(
                eqx.Partial(_curve_surface_residual, curve, surface.patch),
                3,
                source_value=_CurveSurfaceSourceBounds(curve, surface.patch, False),
                source_jacobian=_CurveSurfaceSourceBounds(curve, surface.patch, True),
            )
            result = krawczyk(system, lower_input[None], upper_input[None])
            contraction = float(result.contraction[0])
            # Existence comes from the source construction, including a root on
            # a chart boundary. A strict contraction proves uniqueness there.
            if (
                bool(result.excluded[0])
                or not np.isfinite(contraction)
                or not contraction < 1.0
                or not np.all(np.isfinite(result.preconditioner[0]))
            ):
                raise ValueError(
                    "The constructive endpoint lacks a source-faithful uniqueness proof."
                )
            params = 0.5 * point_box[0] + 0.5 * point_box[1]
            preconditioner = result.preconditioner[0]
        self.curve, self.surface = curve, surface
        self.parameter_lower, self.parameter_upper = (
            jnp.asarray(lower_input),
            jnp.asarray(upper_input),
        )
        self.parameters, self.preconditioner = (
            jnp.asarray(params),
            jnp.asarray(preconditioner),
        )
        self.contraction = contraction
        self.endpoint_witness = endpoint_witness
        self.tangent_witness = tangent_witness
        identity: dict[str, object] = {
            "kind": "curve-surface-root",
            "curve": _curve_payload(curve),
            "surface": surface.identity_payload(),
            "lower": _float_hex(lower_input),
            "upper": _float_hex(upper_input),
            "endpoint_witness": (
                None if endpoint_witness is None else endpoint_witness.identity_payload()
            ),
        }
        if tangent_witness is not None:
            # Absent for every simple root, so existing identities are kept.
            identity["tangent_witness"] = tangent_witness.identity_payload()
        self.root_id = canonical_fingerprint(identity)

    @property
    def multiplicity(self) -> int:
        return 1 if self.tangent_witness is None else self.tangent_witness.multiplicity

    def parameter_enclosure(self) -> np.ndarray:
        if self.endpoint_witness is not None:
            return self.endpoint_witness.curve_surface_parameter_box(
                self.curve, self.surface
            )
        if self.tangent_witness is not None:
            return self.tangent_witness.parameter_box()
        return np.stack(
            (np.asarray(self.parameter_lower), np.asarray(self.parameter_upper))
        )


@final
class IntersectionCurvePointRoot(StrictModule):
    curve: IntersectionCurve
    parameter: float = eqx.field(static=True)
    parameters: Array
    parameter_lower: Array
    parameter_upper: Array
    root_id: str = eqx.field(static=True)
    point_id: str = eqx.field(static=True)

    @checked
    def __init__(self, curve: IntersectionCurve, parameter: float, /) -> None:
        if (
            not curve.fully_certified
            or not math.isfinite(parameter)
            or not 0.0 <= parameter <= curve.num_charts
        ):
            raise ValueError(
                "IntersectionCurvePointRoot requires a certified branch parameter in range."
            )
        self.curve, self.parameter = curve, float(parameter)
        self.parameters = self.parameter_lower = self.parameter_upper = jnp.asarray(
            [self.parameter]
        )
        phase = 0.0 if curve.closed and parameter == curve.num_charts else self.parameter
        self.root_id = canonical_fingerprint(
            {
                "kind": "intersection-curve-point-root",
                "branch": curve.branch_id,
                "parameter": self.parameter.hex(),
            }
        )
        self.point_id = canonical_fingerprint(
            {
                "kind": "intersection-curve-point",
                "branch": curve.branch_id,
                "phase": phase.hex(),
            }
        )

    def point_enclosure(self) -> np.ndarray:
        return np.asarray(self.curve.evaluate_coupled(jnp.asarray(self.parameter)).point)


@final
class TripleSurfaceIntersectionRoot(StrictModule):
    first: SurfaceRegion
    second: SurfaceRegion
    third: SurfaceRegion
    parameter_lower: Array
    parameter_upper: Array
    parameters: Array
    root_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        first: SurfaceRegion,
        second: SurfaceRegion,
        third: SurfaceRegion,
        /,
        *,
        parameter_lower: ArrayLike,
        parameter_upper: ArrayLike,
    ) -> None:
        def residual(values: Array) -> Array:
            a = first.patch.evaluate(values[:2])
            return jnp.concatenate(
                (
                    a - second.patch.evaluate(values[2:4]),
                    a - third.patch.evaluate(values[4:6]),
                )
            )

        system = _RootEquation(residual, 6)

        lower_input = np.asarray(parameter_lower, dtype=np.float64)
        upper_input = np.asarray(parameter_upper, dtype=np.float64)
        params, _, _, _, _ = _root_witness(system, lower_input, upper_input)
        self.first, self.second, self.third = first, second, third
        self.parameter_lower, self.parameter_upper = (
            jnp.asarray(lower_input),
            jnp.asarray(upper_input),
        )
        self.parameters = jnp.asarray(params)
        self.root_id = canonical_fingerprint(
            {
                "kind": "triple-surface-root",
                "sources": (
                    first.identity_payload(),
                    second.identity_payload(),
                    third.identity_payload(),
                ),
                "lower": _float_hex(lower_input),
                "upper": _float_hex(upper_input),
            }
        )

    def certifies_root(
        self,
        root: TrimIntersectionRoot
        | CurveSurfaceIntersectionRoot
        | TripleSurfaceIntersectionRoot,
        /,
        *,
        source_edge_lifts: Sequence[_SourceEdgeLift] = (),
    ) -> bool:
        """Prove that another isolated source event is this same joint root."""
        if root is self:
            return True
        if not isinstance(
            root,
            (
                TrimIntersectionRoot,
                CurveSurfaceIntersectionRoot,
                TripleSurfaceIntersectionRoot,
            ),
        ):
            return False
        image = _joint_root_parameter_image(
            root,
            (self.first, self.second, self.third),
            source_edge_lifts=source_edge_lifts,
        )
        if image is None:
            return False
        lower = np.asarray(self.parameter_lower, dtype=np.float64)
        upper = np.asarray(self.parameter_upper, dtype=np.float64)
        return bool(np.all(image[0] >= lower) and np.all(image[1] <= upper))


def _same_parameter_source(first: object, second: object, /) -> bool:
    if type(first) is not type(second):
        return False
    first_leaves, first_tree = jax.tree_util.tree_flatten(first)
    second_leaves, second_tree = jax.tree_util.tree_flatten(second)
    if first_tree != second_tree or len(first_leaves) != len(second_leaves):
        return False
    try:
        return all(
            np.array_equal(np.asarray(left), np.asarray(right))
            for left, right in zip(first_leaves, second_leaves, strict=True)
        )
    except (TypeError, ValueError):
        return False


def _float_fraction_interval(lower: Fraction, upper: Fraction, /) -> tuple[float, float]:
    low = float(lower)
    high = float(upper)
    if Fraction.from_float(low) > lower:
        low = math.nextafter(low, -math.inf)
    if Fraction.from_float(high) < upper:
        high = math.nextafter(high, math.inf)
    return low, high


def _affine_parameter_interval(
    lower: float,
    upper: float,
    scale: Fraction,
    offset: Fraction,
    /,
) -> tuple[float, float]:
    first = scale * Fraction.from_float(lower) + offset
    last = scale * Fraction.from_float(upper) + offset
    return _float_fraction_interval(min(first, last), max(first, last))


def _curve_parameter_box(
    curve: AbstractCurve,
    first: float,
    last: float,
    /,
) -> np.ndarray | None:
    if not (math.isfinite(first) and math.isfinite(last) and first <= last):
        return None
    if isinstance(curve, _HasCurveBoundingBox):
        try:
            box = np.asarray(curve.bounding_box(first, last), dtype=np.float64)
        except (NotImplementedError, TypeError, ValueError, RuntimeError):
            return None
    else:
        try:
            interval = prepare_interval_function(curve.evaluate, 1)
            lower, upper = interval.evaluate(
                np.asarray([[first]], dtype=np.float64),
                np.asarray([[last]], dtype=np.float64),
            )
            box = np.stack((np.asarray(lower)[0], np.asarray(upper)[0]))
        except (NotImplementedError, TypeError, ValueError, RuntimeError):
            return None
    if (
        box.ndim != 2
        or box.shape[0] != 2
        or not np.all(np.isfinite(box))
        or np.any(box[0] > box[1])
    ):
        return None
    return box


def _surface_slot(
    patch: AbstractSurfacePatch,
    regions: tuple[SurfaceRegion, SurfaceRegion, SurfaceRegion],
    /,
) -> int | None:
    matches = tuple(
        index
        for index, region in enumerate(regions)
        if _same_parameter_source(patch, region.patch)
    )
    return matches[0] if len(matches) == 1 else None


def _add_surface_image(
    images: list[np.ndarray | None],
    patch: AbstractSurfacePatch,
    box: np.ndarray,
    regions: tuple[SurfaceRegion, SurfaceRegion, SurfaceRegion],
    /,
) -> bool:
    slot = _surface_slot(patch, regions)
    if slot is None or box.shape != (2, 2):
        return False
    existing = images[slot]
    if existing is None:
        images[slot] = box
        return True
    lower = np.maximum(existing[0], box[0])
    upper = np.minimum(existing[1], box[1])
    if np.any(lower > upper):
        return False
    images[slot] = np.stack((lower, upper))
    return True


def _branch_surface_images(
    curve: IntersectionCurve,
    first: float,
    last: float,
    images: list[np.ndarray | None],
    regions: tuple[SurfaceRegion, SurfaceRegion, SurfaceRegion],
    /,
) -> bool:
    if not curve.fully_certified:
        return False
    for side, region in (("first", curve.first), ("second", curve.second)):
        pcurve = curve.p_curve(side)
        box = _curve_parameter_box(pcurve, first, last)
        if box is None or not _add_surface_image(images, region.patch, box, regions):
            return False
    return True


def _curve_surface_root_images(
    root: CurveSurfaceIntersectionRoot,
    images: list[np.ndarray | None],
    regions: tuple[SurfaceRegion, SurfaceRegion, SurfaceRegion],
    source_edge_lifts: Sequence[_SourceEdgeLift],
    /,
) -> bool:
    enclosure = root.parameter_enclosure()
    lower, upper = enclosure[0], enclosure[1]
    if lower.shape != (3,) or upper.shape != (3,):
        return False
    if isinstance(root.curve, IntersectionCurve):
        if not _branch_surface_images(
            root.curve, float(lower[0]), float(upper[0]), images, regions
        ):
            return False
    else:
        edge_first, edge_last = float(lower[0]), float(upper[0])
        lifted = False
        for lift in source_edge_lifts:
            if (
                not _same_parameter_source(root.curve, lift.curve)
                or edge_first < lift.first
                or edge_last > lift.last
            ):
                continue
            box = _curve_parameter_box(lift.pcurve, edge_first, edge_last)
            if box is None or not _add_surface_image(images, lift.surface, box, regions):
                return False
            lifted = True
        if not lifted:
            from ._correspondence import native_edge_pcurve

            for region in regions:
                pcurve = native_edge_pcurve(root.curve, region.patch)
                if pcurve is None:
                    continue
                box = _curve_parameter_box(pcurve, edge_first, edge_last)
                if box is None or not _add_surface_image(
                    images, region.patch, box, regions
                ):
                    return False
    surface_box = np.stack((lower[1:], upper[1:]))
    if not _add_surface_image(images, root.surface.patch, surface_box, regions):
        return False
    return True


def _trim_operand_surface_images(
    curve: AbstractCurve,
    first: float,
    last: float,
    images: list[np.ndarray | None],
    regions: tuple[SurfaceRegion, SurfaceRegion, SurfaceRegion],
    source_edge_lifts: Sequence[_SourceEdgeLift],
    /,
) -> bool:
    if isinstance(curve, CurveTrimSegment):
        scale = Fraction.from_float(curve.last) - Fraction.from_float(curve.first)
        offset = Fraction.from_float(curve.first)
        if curve.reversed:
            scale = -scale
            offset = Fraction.from_float(curve.last)
        first_, last_ = _affine_parameter_interval(first, last, scale, offset)
        return _trim_operand_surface_images(
            curve.curve, first_, last_, images, regions, source_edge_lifts
        )
    if isinstance(curve, IntersectionPCurve):
        if curve.reversed:
            scale = Fraction(-1)
            offset = Fraction.from_float(curve.first) + Fraction.from_float(curve.last)
            first, last = _affine_parameter_interval(first, last, scale, offset)
        if first < curve.first or last > curve.last:
            return False
        if not _branch_surface_images(curve.curve, first, last, images, regions):
            return False
        return True
    matching_lifts = tuple(
        lift
        for lift in source_edge_lifts
        if _same_parameter_source(curve, lift.pcurve)
        and lift.first <= first <= last <= lift.last
    )
    if not matching_lifts:
        return False
    found = False
    for source_lift in matching_lifts:
        for lift in source_edge_lifts:
            if (
                not _same_parameter_source(source_lift.curve, lift.curve)
                or first < lift.first
                or last > lift.last
                or _surface_slot(lift.surface, regions) is None
            ):
                continue
            box = _curve_parameter_box(lift.pcurve, first, last)
            if box is None or not _add_surface_image(images, lift.surface, box, regions):
                return False
            found = True
    return found


def _joint_root_parameter_image(
    root: TrimIntersectionRoot
    | CurveSurfaceIntersectionRoot
    | TripleSurfaceIntersectionRoot,
    regions: tuple[SurfaceRegion, SurfaceRegion, SurfaceRegion],
    /,
    *,
    source_edge_lifts: Sequence[_SourceEdgeLift] = (),
) -> np.ndarray | None:
    images: list[np.ndarray | None] = [None, None, None]
    match root:
        case TripleSurfaceIntersectionRoot():
            lower = np.asarray(root.parameter_lower, dtype=np.float64)
            upper = np.asarray(root.parameter_upper, dtype=np.float64)
            if lower.shape != (6,) or upper.shape != (6,):
                return None
            for index, region in enumerate((root.first, root.second, root.third)):
                if not _add_surface_image(
                    images,
                    region.patch,
                    np.stack(
                        (
                            lower[2 * index : 2 * index + 2],
                            upper[2 * index : 2 * index + 2],
                        )
                    ),
                    regions,
                ):
                    return None
        case CurveSurfaceIntersectionRoot():
            if not _curve_surface_root_images(root, images, regions, source_edge_lifts):
                return None
        case TrimIntersectionRoot():
            enclosure = root.parameter_enclosure()
            lower, upper = enclosure[0], enclosure[1]
            if lower.shape != (2,) or upper.shape != (2,):
                return None
            if not _trim_operand_surface_images(
                root.first,
                float(lower[0]),
                float(upper[0]),
                images,
                regions,
                source_edge_lifts,
            ):
                return None
            second_lower, second_upper = (
                (float(root.endpoint_witness.parameter_exact),) * 2
                if root.endpoint_witness is not None
                else (float(lower[1]), float(upper[1]))
            )
            if not _trim_operand_surface_images(
                root.second,
                second_lower,
                second_upper,
                images,
                regions,
                source_edge_lifts,
            ):
                return None
        case _:
            return None
    if any(image is None for image in images):
        return None
    concrete = tuple(image for image in images if image is not None)
    return np.stack(
        (
            np.concatenate(tuple(image[0] for image in concrete)),
            np.concatenate(tuple(image[1] for image in concrete)),
        )
    )


def _float_hex(values: ArrayLike, /) -> tuple[str, ...]:
    return tuple(
        float(value).hex() for value in np.asarray(values, dtype=np.float64).reshape(-1)
    )


def _curve_payload(
    curve: AbstractCurve | AbstractSurfacePatch | IntersectionCurve, /
) -> dict[str, object]:
    return (
        curve.identity_payload()
        if isinstance(curve, _HasIdentityPayload)
        else {
            "type": f"{type(curve).__module__}.{type(curve).__qualname__}",
            "arrays": array_tree_fingerprint(curve),
        }
    )


def _retained_conic_endpoint_lift(
    lifts: tuple[_SourceEdgeLift, ...],
    curve: AbstractCurve,
    patch: AbstractSurfacePatch,
    source_pcurve: AbstractCurve,
    source_interval: tuple[Fraction, Fraction],
    /,
) -> _SourceEdgeLift:
    """Select a source-identical lift covering the original witness interval."""
    from ._boolean_core import AffinePCurve, PeriodicPCurve
    from ._intersection_curve import CurveTrimSegment

    for lift in lifts:
        if not (
            _same_parameter_source(lift.curve, curve)
            and _same_parameter_source(lift.surface, patch)
        ):
            continue
        carrier = lift.pcurve
        lower, upper = Fraction.from_float(lift.first), Fraction.from_float(lift.last)
        while True:
            if isinstance(carrier, CurveTrimSegment):
                first, last = (
                    Fraction.from_float(carrier.first),
                    Fraction.from_float(carrier.last),
                )
                lower, upper = sorted(
                    first + (1 - value if carrier.reversed else value) * (last - first)
                    for value in (lower, upper)
                )
                carrier = carrier.curve
            elif isinstance(carrier, AffinePCurve):
                carrier = carrier.curve
            elif isinstance(carrier, PeriodicPCurve):
                carrier = carrier.source_curve
            else:
                break
        if (
            _same_parameter_source(carrier, source_pcurve)
            and lower <= source_interval[0]
            and source_interval[1] <= upper
        ):
            return lift
    raise ValueError(
        "The endpoint has no retained source-identical lift covering its authored interval."
    )


@final
class ConicRootLineEndpointWitness(StrictModule):
    """Source-bound proof for one endpoint of a rooted conic chart line."""

    source_curve: AbstractCurve
    source_pcurve: AbstractCurve
    source_region: SurfaceRegion
    parameter_exact: Fraction = eqx.field(static=True)
    source_interval: tuple[Fraction, Fraction] = eqx.field(static=True)
    trim_curve: AbstractCurve
    trim_interval: tuple[Fraction, Fraction] = eqx.field(static=True)
    line_parameter_lower: float = eqx.field(static=True)
    line_parameter_upper: float = eqx.field(static=True)
    source_uv_enclosure: Array
    trim_uv_enclosure: Array
    uv_enclosure: Array
    source_point_enclosure: Array
    surface_point_enclosure: Array
    point_enclosure: Array
    root_id: str = eqx.field(static=True)

    @staticmethod
    def _authored_endpoint_enclosures(
        source_curve: AbstractCurve,
        source_pcurve: AbstractCurve,
        source_region: SurfaceRegion,
        trim_curve: AbstractCurve,
        parameter_exact: Fraction,
        line_lower: float,
        line_upper: float,
        /,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        """Intersect independently rounded chart and physical endpoint bounds."""
        source_uv = np.asarray(
            source_pcurve.bounding_box(float(parameter_exact), float(parameter_exact)),
            dtype=np.float64,
        )
        trim_uv = np.asarray(
            trim_curve.bounding_box(float(line_lower), float(line_upper)),
            dtype=np.float64,
        )
        if (
            source_uv.shape != (2, 2)
            or trim_uv.shape != (2, 2)
            or not np.all(np.isfinite(source_uv))
            or not np.all(np.isfinite(trim_uv))
            or np.any(source_uv[0] > source_uv[1])
            or np.any(trim_uv[0] > trim_uv[1])
        ):
            raise ValueError(
                "The conic endpoint witness requires finite outward UV enclosures."
            )
        uv_lower = np.maximum(source_uv[0], trim_uv[0])
        uv_upper = np.minimum(source_uv[1], trim_uv[1])
        if np.any(uv_lower > uv_upper):
            raise ValueError(
                "The exact conic endpoint and affine trim line have disjoint UV enclosures."
            )
        region_box = np.asarray(source_region.parameter_box, dtype=np.float64)
        for axis in range(2):
            if uv_lower[axis] < uv_upper[axis]:
                continue
            value = uv_lower[axis]
            if value <= region_box[0, axis]:
                lower_axis = value
                upper_axis = np.nextafter(value, np.inf)
            elif value >= region_box[1, axis]:
                lower_axis = np.nextafter(value, -np.inf)
                upper_axis = value
            else:
                lower_axis = np.nextafter(value, -np.inf)
                upper_axis = np.nextafter(value, np.inf)
            uv_lower[axis] = max(lower_axis, region_box[0, axis])
            uv_upper[axis] = min(upper_axis, region_box[1, axis])
            if not uv_lower[axis] < uv_upper[axis]:
                raise ValueError(
                    "The conic endpoint has no positive-width source UV enclosure."
                )
        uv_box = np.stack((uv_lower, uv_upper))
        if np.any(uv_box[0] < region_box[0]) or np.any(uv_box[1] > region_box[1]):
            raise ValueError(
                "The conic endpoint UV enclosure lies outside its source region."
            )
        surface_point = np.asarray(
            source_region.patch.bounding_box(uv_box), dtype=np.float64
        )
        source_point = np.asarray(
            source_curve.bounding_box(float(parameter_exact), float(parameter_exact)),
            dtype=np.float64,
        )
        if (
            surface_point.shape != (2, 3)
            or source_point.shape != (2, 3)
            or not np.all(np.isfinite(surface_point))
            or not np.all(np.isfinite(source_point))
            or np.any(surface_point[0] > surface_point[1])
            or np.any(source_point[0] > source_point[1])
        ):
            raise ValueError(
                "The conic endpoint witness requires finite outward point enclosures."
            )
        point_lower = np.maximum(surface_point[0], source_point[0])
        point_upper = np.minimum(surface_point[1], source_point[1])
        if np.any(point_lower > point_upper):
            raise ValueError(
                "The source curve and source-region endpoint enclosures are disjoint."
            )
        return (
            source_uv,
            trim_uv,
            uv_box,
            source_point,
            surface_point,
            point_lower,
            point_upper,
        )

    @checked
    def __init__(
        self,
        source_curve: AbstractCurve,
        source_pcurve: AbstractCurve,
        source_region: SurfaceRegion,
        parameter_exact: Fraction,
        source_interval: tuple[Fraction, Fraction],
        trim_curve: AbstractCurve,
        trim_interval: tuple[Fraction, Fraction],
        /,
    ) -> None:
        from .._rational import fraction_down, fraction_up
        from ._correspondence import exact_source_lift
        from ._patches import (
            _validate_source_shadows,
            ConicRootLinePCurve,
            ExactLineCurve,
            LineCurve,
        )

        if source_curve.ambient_dimension != 3:
            raise ValueError("A conic endpoint source curve must be 3D.")
        if not isinstance(source_pcurve, ConicRootLinePCurve):
            raise TypeError("A conic endpoint witness requires a ConicRootLinePCurve.")
        if parameter_exact not in (Fraction(0), Fraction(1)):
            raise ValueError(
                "A conic endpoint witness parameter must be the exact endpoint 0 or 1."
            )

        def exact_interval(
            interval: tuple[Fraction, Fraction], name: str, /
        ) -> tuple[Fraction, Fraction]:
            if (
                not isinstance(interval, tuple)
                or len(interval) != 2
                or any(not isinstance(value, Fraction) for value in interval)
            ):
                raise TypeError(f"{name} must be an exact Fraction pair.")
            if interval[0] >= interval[1]:
                raise ValueError(f"{name} must be strictly increasing.")
            return interval

        source_interval_ = exact_interval(source_interval, "source_interval")
        trim_interval_ = exact_interval(trim_interval, "trim_interval")
        if parameter_exact not in source_interval_:
            raise ValueError(
                "The conic endpoint parameter must lie on the retained source interval."
            )

        def exact_domain(curve: AbstractCurve, name: str, /) -> tuple[Fraction, Fraction]:
            domain = curve.parameter_domain
            if domain is None:
                raise ValueError(f"{name} must declare its source parameter domain.")
            result = (
                Fraction.from_float(float(domain[0])),
                Fraction.from_float(float(domain[1])),
            )
            if result != source_interval_:
                raise ValueError(
                    f"{name} must retain the exact source interval identity."
                )
            return result

        exact_domain(source_curve, "source_curve")
        exact_domain(source_pcurve, "source_pcurve")
        if not isinstance(trim_curve, (LineCurve, ExactLineCurve)):
            raise TypeError(
                "A conic endpoint witness requires an exact affine trim line."
            )
        if trim_curve.ambient_dimension != 2:
            raise ValueError("The witnessed trim line must be planar.")
        trim_domain = trim_curve.parameter_domain
        if trim_domain is not None and (
            float(trim_interval_[0]) < trim_domain[0]
            or float(trim_interval_[1]) > trim_domain[1]
        ):
            raise ValueError(
                "The witnessed trim interval must lie in its source line domain."
            )
        _validate_source_shadows(source_curve, set())
        _validate_source_shadows(source_pcurve, set())
        _validate_source_shadows(source_region.patch, set())
        if not exact_source_lift(
            source_curve,
            source_pcurve,
            source_region,
            float(source_interval_[0]),
            float(source_interval_[1]),
        ):
            raise ValueError(
                "A conic endpoint witness requires an exact source-interval lift."
            )

        if isinstance(trim_curve, LineCurve):
            line_origin = trim_curve.origin_exact
            line_direction = trim_curve.direction_exact
        else:
            line_origin = trim_curve.first_exact
            line_direction = tuple(
                last - first
                for first, last in zip(
                    trim_curve.first_exact, trim_curve.last_exact, strict=True
                )
            )
        if (
            len(line_origin) != 2
            or len(line_direction) != 2
            or line_direction[0] == 0
            or line_direction[1] != 0
        ):
            raise ValueError(
                "The affine trim line must vary only in the conic angular coordinate."
            )
        height = (
            source_pcurve.height_origin_exact
            + source_pcurve.height_direction_exact * parameter_exact
        )
        if line_origin[1] != height:
            raise ValueError(
                "The trim line height must equal the exact rooted-line endpoint height."
            )

        shift_lower, shift_upper = coefficient_interval(
            source_pcurve.phase_shift_exact, bits=160
        )
        angular_lower = (
            Fraction.from_float(float(source_pcurve.root.parameter_lower)) + shift_lower
        )
        angular_upper = (
            Fraction.from_float(float(source_pcurve.root.parameter_upper)) + shift_upper
        )
        origin_lower, origin_upper = coefficient_interval(line_origin[0], bits=160)
        direction_lower, direction_upper = coefficient_interval(
            line_direction[0], bits=160
        )
        if direction_lower <= 0 <= direction_upper:
            raise ValueError("The trim line angular direction must be nonzero.")
        numerator = (
            angular_lower - origin_upper,
            angular_upper - origin_lower,
        )
        quotients = tuple(
            value / direction
            for value in numerator
            for direction in (direction_lower, direction_upper)
        )
        line_lower_exact, line_upper_exact = min(quotients), max(quotients)
        trim_first, trim_last = trim_interval_
        if line_lower_exact < trim_first or line_upper_exact > trim_last:
            raise ValueError(
                "The exact conic angular endpoint image lies outside the trim-line interval."
            )
        line_lower = fraction_down(line_lower_exact)
        line_upper = fraction_up(line_upper_exact)

        (
            source_uv,
            trim_uv,
            uv_box,
            source_point,
            surface_point,
            point_lower,
            point_upper,
        ) = self._authored_endpoint_enclosures(
            source_curve,
            source_pcurve,
            source_region,
            trim_curve,
            parameter_exact,
            line_lower,
            line_upper,
        )
        self.source_curve = source_curve
        self.source_pcurve = source_pcurve
        self.source_region = source_region
        self.parameter_exact = parameter_exact
        self.source_interval = source_interval_
        self.trim_curve = trim_curve
        self.trim_interval = trim_interval_
        self.line_parameter_lower, self.line_parameter_upper = (
            float(line_lower),
            float(line_upper),
        )
        self.source_uv_enclosure = jnp.asarray(source_uv)
        self.trim_uv_enclosure = jnp.asarray(trim_uv)
        self.uv_enclosure = jnp.asarray(uv_box)
        self.source_point_enclosure = jnp.asarray(source_point)
        self.surface_point_enclosure = jnp.asarray(surface_point)
        self.point_enclosure = jnp.asarray(np.stack((point_lower, point_upper)))
        self.root_id = canonical_fingerprint(self.identity_payload())

    def require_current(self, /) -> None:
        rebuilt = ConicRootLineEndpointWitness(
            self.source_curve,
            self.source_pcurve,
            self.source_region,
            self.parameter_exact,
            self.source_interval,
            self.trim_curve,
            self.trim_interval,
        )
        if (
            self.root_id != rebuilt.root_id
            or self.identity_payload() != rebuilt.identity_payload()
        ):
            raise ValueError(
                "The conic endpoint witness no longer matches its source proof."
            )

    def curve_surface_parameter_box(
        self,
        curve: AbstractCurve | IntersectionCurve,
        surface: SurfaceRegion,
        /,
    ) -> np.ndarray:
        """Prove the cap curve meets the selected ruled rail at this source endpoint."""
        from ._correspondence import exact_source_lift
        from ._patches import RuledSurface

        if not isinstance(curve, AbstractCurve) or not isinstance(
            surface.patch, RuledSurface
        ):
            raise TypeError(
                "A constructive spatial endpoint requires a native curve and ruled surface."
            )
        rails = (surface.patch.first, surface.patch.second)
        sides = tuple(
            side
            for side, rail in enumerate(rails)
            if _same_parameter_source(rail, self.source_curve)
        )
        if len(sides) != 1:
            raise ValueError(
                "The spatial endpoint must identify one exact ruled source rail."
            )
        if not exact_source_lift(
            curve,
            self.trim_curve,
            self.source_region,
            float(self.trim_interval[0]),
            float(self.trim_interval[1]),
        ):
            raise ValueError(
                "The spatial curve does not retain the witnessed angular source lift."
            )
        uv = np.asarray((float(self.parameter_exact), float(sides[0])), dtype=np.float64)
        region = np.asarray(surface.parameter_box, dtype=np.float64)
        if np.any(uv < region[0]) or np.any(uv > region[1]):
            raise ValueError(
                "The constructive endpoint lies outside the ruled source region."
            )
        return np.asarray(
            (
                (self.line_parameter_lower, uv[0], uv[1]),
                (self.line_parameter_upper, uv[0], uv[1]),
            ),
            dtype=np.float64,
        )

    def parameter_box(self, /) -> np.ndarray:
        return np.asarray(
            (
                (self.line_parameter_lower, float(self.parameter_exact)),
                (self.line_parameter_upper, float(self.parameter_exact)),
            ),
            dtype=np.float64,
        )

    def binds_curves(self, first: AbstractCurve, second: AbstractCurve, /) -> bool:
        return _curve_payload(first) == _curve_payload(
            self.trim_curve
        ) and _curve_payload(second) == _curve_payload(self.source_pcurve)

    def identity_payload(self, /) -> dict[str, object]:
        return {
            "kind": "conic-root-line-endpoint-witness",
            "source_curve": _curve_payload(self.source_curve),
            "source_pcurve": _curve_payload(self.source_pcurve),
            "source_region": self.source_region.identity_payload(),
            "parameter_exact": (
                self.parameter_exact.numerator,
                self.parameter_exact.denominator,
            ),
            "source_interval": tuple(
                (value.numerator, value.denominator) for value in self.source_interval
            ),
            "trim_curve": _curve_payload(self.trim_curve),
            "trim_interval": tuple(
                (value.numerator, value.denominator) for value in self.trim_interval
            ),
            "line_parameter_enclosure": (
                float(self.line_parameter_lower).hex(),
                float(self.line_parameter_upper).hex(),
            ),
            "source_uv_enclosure": _float_hex(self.source_uv_enclosure),
            "trim_uv_enclosure": _float_hex(self.trim_uv_enclosure),
            "uv_enclosure": _float_hex(self.uv_enclosure),
            "source_point_enclosure": _float_hex(self.source_point_enclosure),
            "surface_point_enclosure": _float_hex(self.surface_point_enclosure),
            "point_enclosure": _float_hex(self.point_enclosure),
        }

    def _require_rail_face_binding(
        self,
        curve: AbstractCurve,
        pcurve: AbstractCurve,
        region: SurfaceRegion,
        parameter: Fraction,
        endpoint: TrimRootEndpoint,
        lifts: tuple[_SourceEdgeLift, ...],
        /,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transport the exact rail endpoint through a proved second surface lift."""
        from ._correspondence import exact_source_lift
        from ._patches import _validate_source_shadows

        self.require_current()
        if (
            not isinstance(endpoint, TrimRootEndpoint)
            or not isinstance(endpoint.root, TrimIntersectionRoot)
            or endpoint.root.endpoint_witness is None
            or endpoint.root.endpoint_witness.identity_payload()
            != self.identity_payload()
            or not self.binds_curves(endpoint.root.first, endpoint.root.second)
            or endpoint.operand != "second"
            or endpoint.source_pcurve is None
            or endpoint.source_surface is None
            or not _same_parameter_source(endpoint.source_pcurve, pcurve)
            or not _same_parameter_source(endpoint.source_surface.patch, region.patch)
            or not _same_parameter_source(curve, self.source_curve)
        ):
            raise ValueError(
                "The cross-chart endpoint must retain the same exact spatial rail."
            )
        first, last = endpoint.parameter_enclosure()
        if (
            parameter != self.parameter_exact
            or Fraction.from_float(first) != self.parameter_exact
            or Fraction.from_float(last) != self.parameter_exact
        ):
            raise ValueError(
                "The cross-chart rail endpoint must retain its exact source parameter."
            )
        _retained_conic_endpoint_lift(
            lifts,
            curve,
            self.source_region.patch,
            self.source_pcurve,
            self.source_interval,
        )
        _validate_source_shadows(pcurve, set())
        _validate_source_shadows(region.patch, set())
        if not exact_source_lift(
            curve,
            pcurve,
            region,
            float(self.source_interval[0]),
            float(self.source_interval[1]),
        ):
            raise ValueError(
                "The current face lacks an exact full-range lift of the witnessed rail."
            )
        uv = np.asarray(pcurve.bounding_box(first, last), dtype=np.float64)
        domain = np.asarray(region.parameter_box, dtype=np.float64)
        if (
            uv.shape != (2, 2)
            or not np.all(np.isfinite(uv))
            or np.any(uv[0] > uv[1])
            or np.any(uv[0] < domain[0])
            or np.any(uv[1] > domain[1])
        ):
            raise ValueError(
                "The cross-chart endpoint lies outside the current face region."
            )
        boxes = (
            np.asarray(curve.bounding_box(first, last), dtype=np.float64),
            np.asarray(region.patch.bounding_box(uv), dtype=np.float64),
            np.asarray(self.point_enclosure, dtype=np.float64),
        )
        if any(
            box.shape != (2, 3) or not np.all(np.isfinite(box)) or np.any(box[0] > box[1])
            for box in boxes
        ):
            raise ValueError(
                "The rail endpoint needs finite ordered source point enclosures."
            )
        lower = np.maximum.reduce(tuple(box[0] for box in boxes))
        upper = np.minimum.reduce(tuple(box[1] for box in boxes))
        if np.any(lower > upper):
            raise ValueError(
                "The exact rail endpoint has inconsistent source enclosures."
            )
        return uv, np.stack((lower, upper))

    @staticmethod
    def _replay_current_endpoint_parameter(
        actual_pcurve: AbstractCurve,
        endpoint_pcurve: AbstractCurve,
        source_lift: _SourceEdgeLift,
        actual_endpoint_parameter: Fraction,
        endpoint_lower_exact: Fraction,
        endpoint_upper_exact: Fraction,
        /,
    ) -> tuple[
        AbstractCurve, Fraction, Fraction, Fraction, list[AffinePCurve | PeriodicPCurve]
    ]:
        """Prove both chart transports and replay the oriented scalar trim maps."""
        from ._boolean_core import AffinePCurve, PeriodicPCurve

        parameter = actual_endpoint_parameter
        carrier = actual_pcurve
        chart_wrappers: list[AffinePCurve | PeriodicPCurve] = []
        scalar_maps: list[tuple[Fraction, Fraction, bool]] = []
        while True:
            if isinstance(carrier, CurveTrimSegment):
                if not Fraction(0) <= parameter <= Fraction(1):
                    raise ValueError(
                        "A current trimmed p-curve endpoint lies outside its unit interval."
                    )
                first = Fraction.from_float(float(carrier.first))
                last = Fraction.from_float(float(carrier.last))
                scalar_maps.append((first, last, carrier.reversed))
                local = Fraction(1) - parameter if carrier.reversed else parameter
                parameter = first + local * (last - first)
                carrier = carrier.curve
            elif isinstance(carrier, AffinePCurve):
                chart_wrappers.append(carrier)
                carrier = carrier.curve
            elif isinstance(carrier, PeriodicPCurve):
                chart_wrappers.append(carrier)
                carrier = carrier.source_curve
            else:
                break

        source_carrier = endpoint_pcurve
        while isinstance(
            source_carrier, (CurveTrimSegment, AffinePCurve, PeriodicPCurve)
        ):
            source_carrier = (
                source_carrier.curve
                if isinstance(source_carrier, (CurveTrimSegment, AffinePCurve))
                else source_carrier.source_curve
            )
        if not _same_parameter_source(carrier, source_carrier):
            raise ValueError(
                "The current endpoint carrier is not an exact descendant of its source p-curve."
            )
        source_chart = endpoint_pcurve
        while isinstance(source_chart, CurveTrimSegment):
            source_chart = source_chart.curve
        actual_chart = actual_pcurve
        while isinstance(actual_chart, CurveTrimSegment):
            actual_chart = actual_chart.curve
        from ._boolean_core import pcurve_affine_correspondence

        try:
            chart_transport = pcurve_affine_correspondence(source_chart, actual_chart)
        except (ArithmeticError, TypeError, ValueError, NotImplementedError):
            chart_transport = None
        if chart_transport is None:
            raise ValueError(
                "The current p-curve has no exact affine/periodic source chart transport."
            )
        lift_chart = source_lift.pcurve
        while isinstance(lift_chart, CurveTrimSegment):
            lift_chart = lift_chart.curve
        try:
            lift_transport = pcurve_affine_correspondence(lift_chart, actual_chart)
        except (ArithmeticError, TypeError, ValueError, NotImplementedError):
            lift_transport = None
        if lift_transport is None:
            raise ValueError(
                "The whole-range source lift has no exact current p-curve chart transport."
            )

        def base_parameter(value: Fraction, /) -> Fraction:
            for first, last, reversed_ in scalar_maps:
                local = Fraction(1) - value if reversed_ else value
                value = first + local * (last - first)
            return value

        base_lower, base_upper = sorted(
            (
                base_parameter(endpoint_lower_exact),
                base_parameter(endpoint_upper_exact),
            )
        )
        lift_first = Fraction.from_float(float(source_lift.first))
        lift_last = Fraction.from_float(float(source_lift.last))
        lift_scalar_maps: list[tuple[Fraction, Fraction, bool]] = []
        lift_carrier = source_lift.pcurve
        while True:
            if isinstance(lift_carrier, CurveTrimSegment):
                first = Fraction.from_float(float(lift_carrier.first))
                last = Fraction.from_float(float(lift_carrier.last))
                lift_scalar_maps.append((first, last, lift_carrier.reversed))
                lift_carrier = lift_carrier.curve
            elif isinstance(lift_carrier, AffinePCurve):
                lift_carrier = lift_carrier.curve
            elif isinstance(lift_carrier, PeriodicPCurve):
                lift_carrier = lift_carrier.source_curve
            else:
                break

        def lift_parameter(value: Fraction, /) -> Fraction:
            for first, last, reversed_ in reversed(lift_scalar_maps):
                local = (value - first) / (last - first)
                value = Fraction(1) - local if reversed_ else local
            return value

        lift_lower, lift_upper = sorted(
            (lift_parameter(base_lower), lift_parameter(base_upper))
        )
        if lift_lower < lift_first or lift_upper > lift_last:
            raise ValueError(
                "The retained source lift does not cover the witnessed root enclosure."
            )
        return carrier, parameter, base_lower, base_upper, chart_wrappers

    def require_source_binding(
        self,
        actual_curve: AbstractCurve,
        actual_pcurve: AbstractCurve,
        actual_region: SurfaceRegion,
        actual_endpoint_parameter: Fraction,
        endpoint_binding: TrimRootEndpoint,
        /,
        *,
        source_lifts: tuple[_SourceEdgeLift, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate one endpoint against its authored and current source carriers.

        The retained source lift replays the witness interval; the model still
        checks current-segment incidence and face gaps independently.
        """
        from ._patches import (
            _validate_source_shadows,
            ConicRootLinePCurve,
        )
        from ._root_bindings import BRepCurveSurfaceLift

        if (
            not isinstance(actual_curve, AbstractCurve)
            or not isinstance(actual_pcurve, AbstractCurve)
            or not isinstance(actual_region, SurfaceRegion)
            or not isinstance(source_lifts, tuple)
            or not source_lifts
            or any(not isinstance(lift, BRepCurveSurfaceLift) for lift in source_lifts)
        ):
            raise TypeError(
                "A current source binding needs an edge, p-curve, region, "
                "and retained BRepCurveSurfaceLift tuple."
            )
        if not isinstance(actual_endpoint_parameter, Fraction):
            raise TypeError("The current endpoint parameter must be an exact Fraction.")
        if actual_curve.ambient_dimension != 3 or actual_pcurve.ambient_dimension != 2:
            raise ValueError(
                "A conic endpoint attachment requires a 3D edge and 2D p-curve."
            )
        if not _same_parameter_source(actual_region.patch, self.source_region.patch):
            return self._require_rail_face_binding(
                actual_curve,
                actual_pcurve,
                actual_region,
                actual_endpoint_parameter,
                endpoint_binding,
                source_lifts,
            )
        if (
            not isinstance(endpoint_binding, TrimRootEndpoint)
            or not isinstance(endpoint_binding.root, TrimIntersectionRoot)
            or endpoint_binding.root.endpoint_witness is None
            or endpoint_binding.root.endpoint_witness.root_id != self.root_id
            or not endpoint_binding.root.endpoint_witness.binds_curves(
                endpoint_binding.root.first, endpoint_binding.root.second
            )
            or endpoint_binding.source_pcurve is None
            or endpoint_binding.source_surface is None
            or not _same_parameter_source(
                endpoint_binding.source_surface.patch, self.source_region.patch
            )
        ):
            raise ValueError(
                "The current endpoint must retain this witness on its source face."
            )
        if not _same_parameter_source(actual_region.patch, self.source_region.patch):
            raise ValueError(
                "The current face does not retain the witnessed source surface."
            )
        if endpoint_binding.operand == "second":
            source_carrier = self.source_pcurve
            source_interval = self.source_interval
        else:
            source_carrier = self.trim_curve
            source_interval = self.trim_interval
        source_lift = _retained_conic_endpoint_lift(
            source_lifts,
            actual_curve,
            actual_region.patch,
            source_carrier,
            source_interval,
        )
        _validate_source_shadows(self.source_curve, set())
        _validate_source_shadows(self.source_pcurve, set())
        _validate_source_shadows(self.trim_curve, set())
        _validate_source_shadows(endpoint_binding.source_pcurve, set())
        _validate_source_shadows(source_lift.pcurve, set())
        _validate_source_shadows(actual_curve, set())
        _validate_source_shadows(actual_pcurve, set())
        _validate_source_shadows(actual_region.patch, set())
        if self.root_id != canonical_fingerprint(self.identity_payload()):
            raise ValueError(
                "The conic endpoint witness identity does not match its exact evidence."
            )
        endpoint_lower, endpoint_upper = endpoint_binding.parameter_enclosure()
        endpoint_witness = endpoint_binding.root.endpoint_witness
        if (
            endpoint_witness.identity_payload() != self.identity_payload()
            or endpoint_witness.root_id
            != canonical_fingerprint(endpoint_witness.identity_payload())
        ):
            raise ValueError(
                "The endpoint root no longer carries this exact source witness."
            )
        endpoint_lower_exact = Fraction.from_float(float(endpoint_lower))
        endpoint_upper_exact = Fraction.from_float(float(endpoint_upper))
        if not (
            endpoint_lower_exact <= actual_endpoint_parameter <= endpoint_upper_exact
        ):
            raise ValueError(
                "The current numeric endpoint lies outside its retained source-root enclosure."
            )

        carrier, parameter, base_lower, base_upper, chart_wrappers = (
            self._replay_current_endpoint_parameter(
                actual_pcurve,
                endpoint_binding.source_pcurve,
                source_lift,
                actual_endpoint_parameter,
                endpoint_lower_exact,
                endpoint_upper_exact,
            )
        )
        if endpoint_binding.operand == "second":
            if (
                not isinstance(carrier, ConicRootLinePCurve)
                or not _same_parameter_source(carrier, self.source_pcurve)
                or parameter != self.parameter_exact
                or base_lower != self.parameter_exact
                or base_upper != self.parameter_exact
                or not _same_parameter_source(actual_curve, self.source_curve)
            ):
                raise ValueError(
                    "The current source p-curve does not retain the exact rooted endpoint."
                )
            source_uv = np.asarray(self.source_uv_enclosure, dtype=np.float64)
        elif endpoint_binding.operand == "first":
            if (
                not _same_parameter_source(carrier, self.trim_curve)
                or base_lower > Fraction.from_float(self.line_parameter_lower)
                or base_upper < Fraction.from_float(self.line_parameter_upper)
            ):
                raise ValueError(
                    "The current affine trim line does not enclose the witnessed source endpoint."
                )
            source_uv = np.asarray(self.trim_uv_enclosure, dtype=np.float64)
        else:
            raise ValueError("A conic source endpoint must select a trim operand.")
        source_parameter_interval = (
            self.source_interval
            if endpoint_binding.operand == "second"
            else self.trim_interval
        )
        if not source_parameter_interval[0] <= parameter <= source_parameter_interval[1]:
            raise ValueError(
                "The current endpoint parameter lies outside the witnessed source interval."
            )

        return self._transport_current_endpoint_enclosures(
            actual_curve,
            actual_pcurve,
            actual_region,
            source_uv,
            chart_wrappers,
            endpoint_lower,
            endpoint_upper,
        )

    def _transport_current_endpoint_enclosures(
        self,
        actual_curve: AbstractCurve,
        actual_pcurve: AbstractCurve,
        actual_region: SurfaceRegion,
        source_uv: np.ndarray,
        chart_wrappers: list[AffinePCurve | PeriodicPCurve],
        endpoint_lower: float,
        endpoint_upper: float,
        /,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Carry the exact UV box through its deck before checking current images."""
        from ._boolean_core import AffinePCurve

        bounds = tuple(
            (
                Fraction.from_float(float(source_uv[0, axis])),
                Fraction.from_float(float(source_uv[1, axis])),
            )
            for axis in range(2)
        )
        for wrapper in reversed(chart_wrappers):
            if isinstance(wrapper, AffinePCurve):
                mapped: list[tuple[Fraction, Fraction]] = []
                for row in range(2):
                    lower, upper = wrapper.offset[row], wrapper.offset[row]
                    for column in range(2):
                        coefficient = wrapper.matrix[row][column]
                        first, last = bounds[column]
                        products = (coefficient * first, coefficient * last)
                        lower += min(products)
                        upper += max(products)
                    mapped.append((lower, upper))
                bounds = (mapped[0], mapped[1])
            else:
                if not _same_parameter_source(wrapper.patch, actual_region.patch):
                    raise ValueError(
                        "A native-period p-curve gauge must retain its declared source surface."
                    )
                shifted = list(bounds)
                for axis, turns in enumerate(wrapper.period_shifts):
                    if not turns:
                        continue
                    period = period_scalar_bounds(
                        PeriodOffset(Fraction(0), Fraction(turns))
                    )
                    shifted[axis] = (
                        shifted[axis][0] + Fraction.from_float(float(period[0])),
                        shifted[axis][1] + Fraction.from_float(float(period[1])),
                    )
                bounds = (shifted[0], shifted[1])
        mapped_uv = np.asarray(
            (
                tuple(fraction_down(lower) for lower, _ in bounds),
                tuple(fraction_up(upper) for _, upper in bounds),
            ),
            dtype=np.float64,
        )
        actual_uv = np.asarray(
            actual_pcurve.bounding_box(endpoint_lower, endpoint_upper),
            dtype=np.float64,
        )
        if (
            mapped_uv.shape != (2, 2)
            or actual_uv.shape != (2, 2)
            or not np.all(np.isfinite(mapped_uv))
            or not np.all(np.isfinite(actual_uv))
        ):
            raise ValueError(
                "The current endpoint has no finite outward p-curve enclosure."
            )
        uv_lower = np.maximum(mapped_uv[0], actual_uv[0])
        uv_upper = np.minimum(mapped_uv[1], actual_uv[1])
        if np.any(uv_lower > uv_upper):
            raise ValueError(
                "The exact source endpoint and current p-curve enclosures are disjoint."
            )
        region_box = np.asarray(actual_region.parameter_box, dtype=np.float64)
        for axis in range(2):
            if uv_lower[axis] < uv_upper[axis]:
                continue
            value = uv_lower[axis]
            if value <= region_box[0, axis]:
                lower_axis, upper_axis = value, np.nextafter(value, np.inf)
            elif value >= region_box[1, axis]:
                lower_axis, upper_axis = np.nextafter(value, -np.inf), value
            else:
                lower_axis = np.nextafter(value, -np.inf)
                upper_axis = np.nextafter(value, np.inf)
            uv_lower[axis] = max(lower_axis, region_box[0, axis])
            uv_upper[axis] = min(upper_axis, region_box[1, axis])
            if not uv_lower[axis] < uv_upper[axis]:
                raise ValueError(
                    "The current source region has no positive-width endpoint enclosure."
                )
        uv_box = np.stack((uv_lower, uv_upper))
        if np.any(uv_box[0] < region_box[0]) or np.any(uv_box[1] > region_box[1]):
            raise ValueError(
                "The witnessed endpoint enclosure lies outside the current face region."
            )
        surface_point = np.asarray(
            actual_region.patch.bounding_box(uv_box), dtype=np.float64
        )
        curve_point = np.asarray(
            actual_curve.bounding_box(endpoint_lower, endpoint_upper),
            dtype=np.float64,
        )
        source_point = np.asarray(self.point_enclosure, dtype=np.float64)
        if (
            surface_point.shape != (2, 3)
            or curve_point.shape != (2, 3)
            or source_point.shape != (2, 3)
            or not np.all(np.isfinite(surface_point))
            or not np.all(np.isfinite(curve_point))
            or not np.all(np.isfinite(source_point))
            or np.any(surface_point[0] > surface_point[1])
            or np.any(curve_point[0] > curve_point[1])
            or np.any(source_point[0] > source_point[1])
        ):
            raise ValueError(
                "The current endpoint does not have finite outward point enclosures."
            )
        point_lower = np.maximum(
            np.maximum(surface_point[0], curve_point[0]), source_point[0]
        )
        point_upper = np.minimum(
            np.minimum(surface_point[1], curve_point[1]), source_point[1]
        )
        if np.any(point_lower > point_upper):
            raise ValueError(
                "The current edge/face endpoint enclosures disagree with the witnessed source point."
            )
        return uv_box, np.stack((point_lower, point_upper))


@final
class TrimRootEndpoint(StrictModule):
    root: TrimIntersectionRoot | CurveSurfaceIntersectionRoot | IntersectionCurvePointRoot
    operand: IntersectionSide = eqx.field(static=True)
    affine_parameter_offset: float = eqx.field(static=True)
    affine_parameter_scale: float = eqx.field(static=True)
    affine_transforms: tuple[tuple[float, float], ...] = eqx.field(static=True)
    source_pcurve: AbstractCurve | IntersectionPCurve | None
    source_surface: SurfaceRegion | None

    @checked
    def __init__(
        self,
        root: TrimIntersectionRoot
        | CurveSurfaceIntersectionRoot
        | IntersectionCurvePointRoot,
        operand: IntersectionSide,
        /,
        *,
        affine_parameter_offset: float = 0.0,
        affine_parameter_scale: float = 1.0,
        affine_transforms: tuple[tuple[float, float], ...] = (),
        source_pcurve: AbstractCurve | IntersectionPCurve | None = None,
        source_surface: SurfaceRegion | None = None,
    ) -> None:
        operand_ = parse(operand, IntersectionSide, "operand")
        if (
            not math.isfinite(affine_parameter_offset)
            or not math.isfinite(affine_parameter_scale)
            or affine_parameter_scale == 0.0
        ):
            raise ValueError(
                "Trim root endpoint operand and affine transport must be valid."
            )
        if (source_pcurve is None) != (source_surface is None):
            raise ValueError(
                "A p-curve endpoint lift must specify both p-curve and supporting surface."
            )
        self.root, self.operand = root, operand_
        self.affine_parameter_offset, self.affine_parameter_scale = (
            float(affine_parameter_offset),
            float(affine_parameter_scale),
        )
        self.affine_transforms = tuple(
            (float(scale), float(offset)) for scale, offset in affine_transforms
        )
        self.source_pcurve, self.source_surface = source_pcurve, source_surface

    def parameter_enclosure(self) -> tuple[float, float]:
        if (
            isinstance(self.root, TrimIntersectionRoot)
            and self.root.endpoint_witness is not None
            and self.operand == "second"
            and _same_parameter_source(
                self.root.second, self.root.endpoint_witness.source_pcurve
            )
        ):
            lower = upper = float(self.root.endpoint_witness.parameter_exact)
        elif isinstance(self.root, IntersectionCurvePointRoot):
            lower = upper = self.root.parameter
        elif isinstance(self.root, TrimIntersectionRoot):
            column = 0 if self.operand == "first" else 1
            enclosure = self.root.parameter_enclosure()
            lower = float(enclosure[0, column])
            upper = float(enclosure[1, column])
        elif isinstance(self.root, CurveSurfaceIntersectionRoot):
            if self.operand != "first":
                raise ValueError(
                    "A curve-surface root has no scalar surface-operand parameter."
                )
            enclosure = self.root.parameter_enclosure()
            lower = float(enclosure[0, 0])
            upper = float(enclosure[1, 0])
        else:
            raise TypeError(
                "TrimRootEndpoint.root must define a scalar source parameter."
            )
        lower, upper = _affine_parameter_interval(
            lower,
            upper,
            Fraction.from_float(self.affine_parameter_scale),
            Fraction.from_float(self.affine_parameter_offset),
        )
        for scale, offset in self.affine_transforms:
            lower, upper = _affine_parameter_interval(
                lower,
                upper,
                Fraction.from_float(scale),
                Fraction.from_float(offset),
            )
        return lower, upper


def _cardinal_conic_angle_bounds(
    root: ConicParameterRoot, phase: Fraction = Fraction(0), turns: int = 0, /
) -> tuple[Fraction, Fraction] | None:
    """Directed rational bounds for a cardinal conic root in its source gauge."""
    cardinal = {
        (Fraction(1), Fraction(0)): Fraction(0),
        (Fraction(0), Fraction(1)): Fraction(1, 2),
        (Fraction(-1), Fraction(0)): Fraction(1),
        (Fraction(0), Fraction(-1)): Fraction(3, 2),
    }
    angle = cardinal.get((root.cosine_exact, root.sine_exact))
    if angle is None:
        return None
    coefficient = angle + 2 * (root.turns + turns)
    pi_lower = Fraction.from_float(float(np.nextafter(math.pi, -np.inf)))
    pi_upper = Fraction.from_float(float(np.nextafter(math.pi, np.inf)))
    values = phase + coefficient * pi_lower, phase + coefficient * pi_upper
    return min(values), max(values)


@final
class BranchRootEndpoint(StrictModule):
    root: CurveSurfaceIntersectionRoot | TripleSurfaceIntersectionRoot
    curve: IntersectionCurve
    chart: int = eqx.field(static=True)
    source_pcurve: AbstractCurve | None
    source_side: IntersectionSide | None = eqx.field(static=True)
    source_first: float | None = eqx.field(static=True)
    source_last: float | None = eqx.field(static=True)
    periodic_shifts: tuple[int, int, int, int] = eqx.field(static=True)
    affine_transforms: tuple[tuple[float, float], ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        root: CurveSurfaceIntersectionRoot | TripleSurfaceIntersectionRoot,
        curve: IntersectionCurve,
        chart: int,
        /,
        *,
        source_pcurve: AbstractCurve | None = None,
        source_side: IntersectionSide | None = None,
        source_first: float | None = None,
        source_last: float | None = None,
        periodic_shifts: tuple[int, int, int, int] = (0, 0, 0, 0),
        affine_transforms: tuple[tuple[float, float], ...] = (),
    ) -> None:
        source_side_ = (
            None
            if source_side is None
            else parse(source_side, IntersectionSide, "source_side")
        )
        if (
            not curve.fully_certified
            or type(chart) is not int
            or not 0 <= chart < curve.num_charts
        ):
            raise ValueError("Branch root endpoint must select a certified branch chart.")
        if len(periodic_shifts) != 4 or any(
            type(value) is not int for value in periodic_shifts
        ):
            raise ValueError(
                "Branch root periodic gauge must contain four integer shifts."
            )
        self.root, self.curve, self.chart = root, curve, chart
        self.source_pcurve, self.source_side = source_pcurve, source_side_
        self.source_first, self.source_last = source_first, source_last
        self.periodic_shifts = tuple(periodic_shifts)
        self.affine_transforms = tuple(
            (float(scale), float(offset)) for scale, offset in affine_transforms
        )

    def _chart_parameter_enclosure(self) -> tuple[float, float]:
        image = self.source_image()
        # Cardinal conic-root source lines have an exact angular coordinate in
        # Q + Q*pi. Their ordinary bounding box deliberately includes several
        # rounding ulps and may overlap an adjacent *distinct* fixed node.
        # Tighten only that coordinate, using the source root and chart gauge,
        # before mapping the chart axis to the branch scalar.
        from ._patches import ConicRootLinePCurve

        carrier, _ = self._source_pcurve_carrier()
        if (
            isinstance(carrier, ConicRootLinePCurve)
            and self.source_side is not None
            and isinstance(carrier.phase_shift_exact, Fraction)
        ):
            axis = 0 if self.source_side == "first" else 2
            bounds = _cardinal_conic_angle_bounds(
                carrier.root, carrier.phase_shift_exact, int(self.source_gauges()[axis])
            )
            if bounds is not None:
                image[0, axis] = max(image[0, axis], fraction_down(bounds[0]))
                image[1, axis] = min(image[1, axis], fraction_up(bounds[1]))
        chart_lower = np.asarray(self.curve.chart_lower[self.chart], dtype=np.float64)
        chart_upper = np.asarray(self.curve.chart_upper[self.chart], dtype=np.float64)
        if np.all(image[0] >= chart_lower) and np.all(image[1] <= chart_upper):
            if (
                isinstance(self.root, CurveSurfaceIntersectionRoot)
                and isinstance(self.root.curve, IntersectionCurve)
                and self.root.curve.branch_id == self.curve.branch_id
            ):
                lower = float(self.root.parameter_lower[0])
                upper = float(self.root.parameter_upper[0])
            else:
                axis = int(self.curve.chart_axes[self.chart])
                start = Fraction.from_float(
                    float(self.curve.chart_start[self.chart, axis])
                )
                end = Fraction.from_float(float(self.curve.chart_end[self.chart, axis]))
                advance = end - start
                if advance == 0:
                    raise ValueError(
                        "A branch source chart must have a nonzero parameter advance."
                    )
                q_lower = Fraction.from_float(float(image[0, axis]))
                q_upper = Fraction.from_float(float(image[1, axis]))
                values = (
                    Fraction(self.chart) + (q_lower - start) / advance,
                    Fraction(self.chart) + (q_upper - start) / advance,
                )
                lower, upper = _float_fraction_interval(min(values), max(values))
            if self.chart <= lower <= upper <= self.chart + 1:
                return lower, upper

        # A node isolation box may extend beyond either adjacent graph chart.
        # Its independent full-box uniqueness proof still identifies that node.
        for node in (self.chart, self.chart + 1):
            point_root = IntersectionCurvePointRoot(self.curve, float(node))
            if self.certifies_point_root(point_root):
                return float(node), float(node)
        raise ValueError(
            "A branch source endpoint image lies outside its selected chart."
        )

    def parameter_enclosure(self) -> tuple[float, float]:
        lower, upper = self._chart_parameter_enclosure()
        for scale, offset in self.affine_transforms:
            lower, upper = _affine_parameter_interval(
                lower,
                upper,
                Fraction.from_float(scale),
                Fraction.from_float(offset),
            )
        return lower, upper

    def _source_pcurve_carrier(self) -> tuple[AbstractCurve | None, np.ndarray]:
        """Split an integer native-period gauge off the source-edge p-curve.

        The root box is enclosed on the ungauged carrier, where an iso-parameter
        coordinate stays exact; the turns join the endpoint's sheet gauge.
        """
        from ._boolean_core import PeriodicPCurve

        turns = np.zeros((4,), dtype=np.int64)
        pcurve = self.source_pcurve
        if self.source_side is None:
            return pcurve, turns
        offset = 0 if self.source_side == "first" else 2
        while isinstance(pcurve, PeriodicPCurve):
            turns[offset : offset + 2] += np.asarray(pcurve.period_shifts, dtype=np.int64)
            pcurve = pcurve.source_curve
        return pcurve, turns

    def source_gauges(self) -> np.ndarray:
        """Return only explicit integer shifts on natively periodic chart axes."""
        shifts = np.asarray(self.periodic_shifts, dtype=np.int64)
        if isinstance(self.root, CurveSurfaceIntersectionRoot) and not isinstance(
            self.root.curve, IntersectionCurve
        ):
            shifts = shifts + self._source_pcurve_carrier()[1]
        symbols = (
            *self.curve.first.patch.native_period_symbols(),
            *self.curve.second.patch.native_period_symbols(),
        )
        if any(shift and symbols[axis] != "two_pi" for axis, shift in enumerate(shifts)):
            raise ValueError(
                "A branch source gauge requires a declared native two_pi axis."
            )
        return shifts.copy()

    def source_image(self, /, *, include_periodic_shifts: bool = True) -> np.ndarray:
        """Enclose the branch's two source charts from the endpoint root definition."""
        images: list[np.ndarray | None] = [None, None]
        if isinstance(self.root, TripleSurfaceIntersectionRoot):
            lower = np.asarray(self.root.parameter_lower, dtype=np.float64)
            upper = np.asarray(self.root.parameter_upper, dtype=np.float64)
            if lower.shape != (6,) or upper.shape != (6,):
                raise ValueError(
                    "A triple source endpoint needs a six-parameter isolation box."
                )
            source_regions = (self.root.first, self.root.second, self.root.third)
            for region_index, region in enumerate(source_regions):
                for target_index, target in enumerate(
                    (self.curve.first, self.curve.second)
                ):
                    if not _same_parameter_source(region.patch, target.patch):
                        continue
                    if images[target_index] is not None:
                        raise ValueError(
                            "A branch source endpoint has ambiguous patch identity."
                        )
                    images[target_index] = np.stack(
                        (
                            lower[2 * region_index : 2 * region_index + 2],
                            upper[2 * region_index : 2 * region_index + 2],
                        )
                    )
        elif isinstance(self.root, CurveSurfaceIntersectionRoot):
            enclosure = self.root.parameter_enclosure()
            lower, upper = enclosure[0], enclosure[1]
            if lower.shape != (3,) or upper.shape != (3,):
                raise ValueError(
                    "A curve-surface endpoint needs a three-parameter isolation box."
                )
            if isinstance(self.root.curve, IntersectionCurve):
                if not self.root.curve.fully_certified:
                    raise ValueError(
                        "A branch endpoint source curve must be fully certified."
                    )
                for target_index, target in enumerate(
                    (self.curve.first, self.curve.second)
                ):
                    side = next(
                        (
                            candidate
                            for candidate, region in (
                                ("first", self.root.curve.first),
                                ("second", self.root.curve.second),
                            )
                            if _same_parameter_source(region.patch, target.patch)
                        ),
                        None,
                    )
                    if side is None:
                        continue
                    box = _curve_parameter_box(
                        self.root.curve.p_curve(side), float(lower[0]), float(upper[0])
                    )
                    if box is None:
                        raise ValueError("A branch endpoint p-curve image is unresolved.")
                    images[target_index] = box
            else:
                if (
                    self.source_pcurve is None
                    or self.source_side is None
                    or self.source_first is None
                    or self.source_last is None
                ):
                    raise ValueError(
                        "A source-edge branch endpoint requires its exact coedge p-curve lift."
                    )
                source_index = 0 if self.source_side == "first" else 1
                opposite_index = 1 - source_index
                source_region = (self.curve.first, self.curve.second)[source_index]
                opposite_region = (self.curve.first, self.curve.second)[opposite_index]
                first, last = sorted((self.source_first, self.source_last))
                if float(lower[0]) < first or float(upper[0]) > last:
                    raise ValueError(
                        "A source-edge root must lie inside its lifted coedge range."
                    )
                from ._correspondence import exact_source_lift

                if not exact_source_lift(
                    self.root.curve,
                    self.source_pcurve,
                    source_region,
                    first,
                    last,
                ):
                    raise ValueError(
                        "A source-edge branch endpoint p-curve lift is not exact."
                    )
                if not _same_parameter_source(
                    self.root.surface.patch, opposite_region.patch
                ):
                    raise ValueError(
                        "A source-edge branch endpoint must bind the opposite branch face."
                    )
                carrier, _ = self._source_pcurve_carrier()
                if carrier is None:
                    raise ValueError(
                        "A source-edge branch endpoint requires its exact coedge p-curve lift."
                    )
                source_box = _curve_parameter_box(
                    carrier, float(lower[0]), float(upper[0])
                )
                if source_box is None:
                    raise ValueError(
                        "A source-edge branch endpoint p-curve image is unresolved."
                    )
                images[source_index] = source_box
                images[opposite_index] = np.stack((lower[1:], upper[1:]))
        else:
            raise TypeError("BranchRootEndpoint.root must be a source intersection root.")
        if any(image is None for image in images):
            raise ValueError("A branch source endpoint must bind both source charts.")
        concrete = tuple(image for image in images if image is not None)
        image = np.concatenate(concrete, axis=1)
        if include_periodic_shifts:
            from .._interval_enclosure import interval_add

            for axis, shift in enumerate(self.source_gauges()):
                if not shift:
                    continue
                period_lower, period_upper = period_scalar_bounds(
                    PeriodOffset(Fraction(0), Fraction(int(shift)))
                )
                lower, upper = interval_add(
                    (image[0, axis], image[1, axis]),
                    (period_lower, period_upper),
                )
                image[0, axis], image[1, axis] = lower, upper
        return image

    def certifies_point_root(self, point_root: IntersectionCurvePointRoot, /) -> bool:
        """Prove a source root is the isolated branch node using its fixed chart axis."""
        if (
            not isinstance(point_root, IntersectionCurvePointRoot)
            or point_root.curve.branch_id != self.curve.branch_id
            or not point_root.parameter.is_integer()
        ):
            return False
        point_node = int(point_root.parameter)
        image = self.source_image(include_periodic_shifts=False)
        for node in (self.chart, self.chart + 1):
            same_node = point_node == node or (
                self.curve.closed and {point_node, node} == {0, self.curve.num_charts}
            )
            if not same_node:
                continue
            shift_axis = 1 if node == self.chart else 0
            node_shifts = np.asarray(
                self.curve.node_period_shifts[node, shift_axis], dtype=np.int64
            )
            difference = self.source_gauges() - node_shifts
            frame = node
            if self.curve.closed and node == self.curve.num_charts:
                # The closing node is the start root seen through the closure
                # deck; compare in the start frame, whose fixed value is exact.
                closure = self.curve.closure_period_shifts()
                if np.any(closure):
                    difference = difference - closure
                    frame = 0
            transported = image
            if np.any(difference):
                lower, upper = self.curve.shift_parameter_bounds(difference)
                from .._interval_enclosure import interval_add

                transported = np.stack(interval_add((image[0], image[1]), (lower, upper)))
            fixed_axis = int(self.curve.node_axes[frame])
            fixed_value = float(self.curve.node_values[frame])
            node_lower = np.asarray(self.curve.node_lower[frame], dtype=np.float64)
            node_upper = np.asarray(self.curve.node_upper[frame], dtype=np.float64)
            if (
                transported[0, fixed_axis] == fixed_value
                and transported[1, fixed_axis] == fixed_value
            ):
                if np.all(transported[0] >= node_lower) and np.all(
                    transported[1] <= node_upper
                ):
                    return True
                if self._isolation_contains_node(transported, node_lower, node_upper):
                    return True
                continue
            # A node proved to lie exactly on another source coordinate shares
            # the source line's root when it sits inside that root's isolation.
            if any(
                axis != fixed_axis
                and transported[0, axis] == value
                and transported[1, axis] == value
                for axis, value in self.curve.node_exact_coordinates(frame)
            ) and self._isolation_contains_node(transported, node_lower, node_upper):
                return True
        return False

    def _isolation_contains_node(
        self, image: np.ndarray, node_lower: np.ndarray, node_upper: np.ndarray, /
    ) -> bool:
        """Identify a node lying strictly inside a source-line root isolation box.

        For a source edge with an affine p-curve, the strict image interior is
        covered by the edge itself. A node there lies on the edge and on the
        opposite surface within the Krawczyk box, so it is that unique root.
        """
        from ._boolean_core import PeriodicPCurve
        from ._patches import LineCurve

        if (
            not isinstance(self.root, CurveSurfaceIntersectionRoot)
            or isinstance(self.root.curve, IntersectionCurve)
            or self.source_side is None
        ):
            return False
        pcurve = self.source_pcurve
        while isinstance(pcurve, PeriodicPCurve):
            pcurve = pcurve.source_curve
        if not isinstance(pcurve, LineCurve):
            return False
        source_axes = (0, 1) if self.source_side == "first" else (2, 3)
        # Only an iso-parameter line fills the interior of its own image box.
        if all(image[0, axis] < image[1, axis] for axis in source_axes):
            return False
        for axis in range(4):
            degenerate = image[0, axis] == image[1, axis]
            if degenerate and axis in source_axes:
                # A constant affine coordinate is exact along the whole edge.
                if not node_lower[axis] <= image[0, axis] <= node_upper[axis]:
                    return False
                continue
            if not (
                image[0, axis] < node_lower[axis] and node_upper[axis] < image[1, axis]
            ):
                return False
        return True


@final
class NativePeriodEndpoint(StrictModule):
    curve: AbstractCurve | IntersectionCurve
    patch: AbstractSurfacePatch | None
    axis: int | None = eqx.field(static=True)
    rational: Fraction = eqx.field(static=True)
    turns: Fraction = eqx.field(static=True)

    @checked
    def __init__(
        self,
        curve: AbstractCurve | IntersectionCurve,
        patch: AbstractSurfacePatch | None = None,
        axis: int | None = None,
        /,
        *,
        rational: Fraction | int = 0,
        turns: Fraction | int = 1,
    ) -> None:
        if (
            not isinstance(rational, (Fraction, int))
            or isinstance(rational, bool)
            or not isinstance(turns, (Fraction, int))
            or isinstance(turns, bool)
        ):
            raise TypeError(
                "Native period coefficients must be exact rationals or integers."
            )
        if patch is None:
            if axis is not None:
                raise ValueError("A period axis requires its supporting patch.")
            period_symbol = curve.native_period_symbol()
            raw_period = curve.period
            domain = curve.parameter_domain
        else:
            if axis is None:
                raise ValueError("A surface period endpoint needs axis zero or one.")
            if type(axis) is not int or axis not in (0, 1):
                raise ValueError("A surface period endpoint needs axis zero or one.")
            period_symbol = patch.native_period_symbols()[axis]
            raw_period = patch.periods[axis]
            parameter_domain = patch.parameter_domain
            domain = (
                (parameter_domain[0][axis], parameter_domain[1][axis])
                if parameter_domain is not None
                else None
            )
        if period_symbol != "two_pi":
            raise ValueError(
                "NativePeriodEndpoint requires a source-declared mathematical 2pi period."
            )
        if raw_period is None:
            raise ValueError(
                "NativePeriodEndpoint source period must be finite and positive."
            )
        period = float(raw_period)
        if not math.isfinite(period) or period <= 0.0:
            raise ValueError(
                "NativePeriodEndpoint source period must be finite and positive."
            )
        if domain is None:
            domain = (0.0, period)
        exact_rational, exact_turns = Fraction(rational), Fraction(turns)
        low, high = period_scalar_bounds(period_offset(exact_rational, exact_turns))
        # A declared one-turn seam may start at any exact phase when the
        # authored source domain spans one complete native period.
        exact_domain_span = Fraction.from_float(float(domain[1])) - Fraction.from_float(
            float(domain[0])
        )
        period_lower, period_upper = period_scalar_bounds(
            period_offset(Fraction(0), Fraction(1))
        )
        full_period_end = abs(exact_turns) == 1 and Fraction.from_float(
            float(period_lower)
        ) <= exact_domain_span <= Fraction.from_float(float(period_upper))
        if not full_period_end and (
            float(low) < float(domain[0]) or float(high) > float(domain[1])
        ):
            raise ValueError(
                "NativePeriodEndpoint exact parameter must lie in its source period domain."
            )
        self.curve, self.patch, self.axis = curve, patch, axis
        self.rational, self.turns = Fraction(rational), Fraction(turns)

    @property
    def exact_parameter(self) -> Fraction | PeriodOffset:
        return period_offset(self.rational, self.turns)

    @property
    def parameter(self) -> float:
        return float(self.rational) + float(self.turns) * math.tau

    def parameter_enclosure(self) -> tuple[float, float]:
        lower, upper = period_scalar_bounds(self.exact_parameter)
        return float(lower), float(upper)


def closes_native_turn(end: object, start: object, /) -> bool:
    """Prove a self-closing use returns to its start after one native turn.

    Both endpoints bind one curve-owned period (no surface chart axis) with the
    same rational phase and turn counts one apart; the carrier's ``2 pi``
    periodicity then maps the two parameters to the same point exactly.
    """
    from ._carrier_pieces import carrier_payload

    return (
        isinstance(end, NativePeriodEndpoint)
        and isinstance(start, NativePeriodEndpoint)
        and end.patch is None
        and start.patch is None
        and end.rational == start.rational
        and abs(end.turns - start.turns) == 1
        and carrier_payload(end.curve) == carrier_payload(start.curve)
    )


@final
class ConicParameterEndpoint(StrictModule):
    """Exact conic-root endpoint on one unchanged edge or coedge carrier."""

    root: ConicParameterRoot
    carrier: AbstractCurve
    parameter_exact: Fraction | None = eqx.field(static=True)
    point_exact: tuple[ExactScalar, ExactScalar, ExactScalar] = eqx.field(static=True)
    root_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        root: ConicParameterRoot,
        carrier: AbstractCurve,
        parameter_exact: Fraction | None,
        point_exact: tuple[ExactScalar, ExactScalar, ExactScalar],
        /,
    ) -> None:
        if not isinstance(root, ConicParameterRoot) or root.conic.ambient_dimension != 3:
            raise TypeError(
                "ConicParameterEndpoint.root must define a 3D conic direction."
            )
        if not isinstance(carrier, AbstractCurve) or carrier.ambient_dimension not in (
            2,
            3,
        ):
            raise TypeError(
                "ConicParameterEndpoint.carrier must be a 2D p-curve or 3D edge carrier."
            )
        if parameter_exact is not None and not isinstance(parameter_exact, Fraction):
            raise TypeError(
                "ConicParameterEndpoint.parameter_exact must be a Fraction or None."
            )
        if len(point_exact) != 3 or any(
            not isinstance(value, (Fraction, RadicalElement)) for value in point_exact
        ):
            raise TypeError(
                "ConicParameterEndpoint.point_exact must contain three exact algebraic coordinates."
            )
        self.root, self.carrier = root, carrier
        self.parameter_exact, self.point_exact = parameter_exact, tuple(point_exact)
        self.root_id = canonical_fingerprint(self.identity_payload())

    def parameter_enclosure(self, /) -> tuple[float, float]:
        if self.parameter_exact is None:
            return self.root.parameter_enclosure()
        return _float_fraction_interval(self.parameter_exact, self.parameter_exact)

    def identity_payload(self, /) -> dict[str, object]:

        return {
            "kind": "conic-parameter-endpoint",
            "root": self.root.identity_payload(),
            "carrier": _curve_payload(self.carrier),
            "parameter_exact": None
            if self.parameter_exact is None
            else (self.parameter_exact.numerator, self.parameter_exact.denominator),
            "point_exact": tuple(
                coefficient_payload(value) for value in self.point_exact
            ),
        }


RootEndpoint: TypeAlias = (
    TrimRootEndpoint | BranchRootEndpoint | NativePeriodEndpoint | ConicParameterEndpoint
)


def _root_definition_payload(root: object, /) -> dict[str, object]:
    if isinstance(root, TrimIntersectionRoot):
        return {
            "kind": "trim-intersection-root",
            "first": _curve_payload(root.first),
            "second": _curve_payload(root.second),
            "parameter_lower": _float_hex(root.parameter_lower),
            "parameter_upper": _float_hex(root.parameter_upper),
            "endpoint_witness": (
                None
                if root.endpoint_witness is None
                else root.endpoint_witness.identity_payload()
            ),
        }
    if isinstance(root, CurveSurfaceIntersectionRoot):
        payload: dict[str, object] = {
            "kind": "curve-surface-root",
            "curve": _curve_payload(root.curve),
            "surface": root.surface.identity_payload(),
            "parameter_lower": _float_hex(root.parameter_lower),
            "parameter_upper": _float_hex(root.parameter_upper),
            "endpoint_witness": (
                None
                if root.endpoint_witness is None
                else root.endpoint_witness.identity_payload()
            ),
        }
        if root.tangent_witness is not None:
            payload["tangent_witness"] = root.tangent_witness.identity_payload()
        return payload
    if isinstance(root, IntersectionCurvePointRoot):
        return {
            "kind": "intersection-curve-point-root",
            "branch_id": root.curve.branch_id,
            "parameter": float(root.parameter).hex(),
        }
    if isinstance(root, TripleSurfaceIntersectionRoot):
        return {
            "kind": "triple-surface-root",
            "surfaces": (
                root.first.identity_payload(),
                root.second.identity_payload(),
                root.third.identity_payload(),
            ),
            "parameter_lower": _float_hex(root.parameter_lower),
            "parameter_upper": _float_hex(root.parameter_upper),
        }
    raise TypeError(f"Unsupported source root record: {type(root)!r}.")


def endpoint_root_payload(root: RootEndpoint, /) -> dict[str, object]:
    if isinstance(root, ConicParameterEndpoint):
        return root.identity_payload()
    if isinstance(root, NativePeriodEndpoint):
        return {
            "kind": "native-period-endpoint",
            "curve": _curve_payload(root.curve),
            "patch": None if root.patch is None else _curve_payload(root.patch),
            "axis": root.axis,
            "rational": (root.rational.numerator, root.rational.denominator),
            "turns": (root.turns.numerator, root.turns.denominator),
        }
    if isinstance(root, TrimRootEndpoint):
        return {
            "kind": "trim-root-endpoint",
            "root": _root_definition_payload(root.root),
            "operand": root.operand,
            "affine_parameter_offset": float(root.affine_parameter_offset).hex(),
            "affine_parameter_scale": float(root.affine_parameter_scale).hex(),
            "affine_transforms": tuple(
                (float(a).hex(), float(b).hex()) for a, b in root.affine_transforms
            ),
            "source_pcurve": None
            if root.source_pcurve is None
            else _curve_payload(root.source_pcurve),
            "source_surface": None
            if root.source_surface is None
            else root.source_surface.identity_payload(),
        }
    return {
        "kind": "branch-root-endpoint",
        "root": _root_definition_payload(root.root),
        "branch_id": root.curve.branch_id,
        "chart": root.chart,
        "source_pcurve": None
        if root.source_pcurve is None
        else _curve_payload(root.source_pcurve),
        "source_side": root.source_side,
        "source_first": None
        if root.source_first is None
        else float(root.source_first).hex(),
        "source_last": None
        if root.source_last is None
        else float(root.source_last).hex(),
        "periodic_shifts": root.periodic_shifts,
        "affine_transforms": tuple(
            (float(a).hex(), float(b).hex()) for a, b in root.affine_transforms
        ),
    }


def _unresolved_surface(
    first: SurfaceRegion,
    second: SurfaceRegion,
    reason: UnresolvedIntersectionReason = "continuation",
) -> SurfaceIntersectionResult:
    bounds = np.concatenate(
        (np.asarray(first.parameter_box), np.asarray(second.parameter_box)), axis=1
    )
    return SurfaceIntersectionResult(
        unresolved=(UnresolvedParameterRegion(bounds[0], bounds[1], reason),)
    )


def _sphere_frame_valid(sphere: SpherePatch, /) -> bool:
    axes = tuple(
        rational_vector(np.asarray(axis))
        for axis in (sphere.first_axis, sphere.second_axis, sphere.axis)
    )
    return all(rational_dot(axes[i], axes[i]) == 1 for i in range(3)) and all(
        rational_dot(axes[i], axes[j]) == 0 for i in range(3) for j in range(i + 1, 3)
    )


def _sphere_parameters(
    sphere: SpherePatch, point: tuple[Fraction, ...], /
) -> tuple[float, float]:
    center = rational_vector(np.asarray(sphere.center))
    radius = Fraction.from_float(float(sphere.radius))
    direction = tuple(float((point[i] - center[i]) / radius) for i in range(3))
    first = np.asarray(sphere.first_axis, dtype=np.float64)
    second = np.asarray(sphere.second_axis, dtype=np.float64)
    axis = np.asarray(sphere.axis, dtype=np.float64)
    vector = np.asarray(direction, dtype=np.float64)
    return math.atan2(
        float(binary64_dot(vector, second)), float(binary64_dot(vector, first))
    ), math.asin(float(np.clip(binary64_dot(vector, axis), -1.0, 1.0)))


def _sphere_region_parameters(
    sphere: SpherePatch, point: tuple[Fraction, ...], region: SurfaceRegion, /
) -> tuple[float, float] | None:
    values = list(_sphere_parameters(sphere, point))
    bounds = np.asarray(region.parameter_box, dtype=np.float64)
    for axis in range(2):
        lower, upper = float(bounds[0, axis]), float(bounds[1, axis])
        symbol = sphere.native_period_symbols()[axis]
        period = sphere.periods[axis]
        if symbol == "two_pi" and period is not None and upper - lower == float(period):
            while values[axis] < lower:
                values[axis] += float(period)
            while values[axis] > upper:
                values[axis] -= float(period)
        if values[axis] < lower or values[axis] > upper:
            return None
    return values[0], values[1]


def _contains_zero(lower: np.ndarray, upper: np.ndarray, /) -> bool:
    return bool(np.all((lower <= 0.0) & (upper >= 0.0)))


@dataclass(frozen=True, slots=True)
class _RootIsolation:
    roots: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]
    unresolved: tuple[UnresolvedParameterRegion, ...]


def _isolate_square_system(
    system: _RootEquation,
    lower: ArrayLike,
    upper: ArrayLike,
    domain_lower: ArrayLike,
    domain_upper: ArrayLike,
    policy: ParametricIntersectionPolicy,
    /,
) -> _RootIsolation:
    """Exhaustively exclude or uniquely isolate every square-system root."""
    initial_lower = np.asarray(lower, dtype=np.float64)
    initial_upper = np.asarray(upper, dtype=np.float64)
    domain_width = np.asarray(domain_upper, dtype=np.float64) - np.asarray(
        domain_lower, dtype=np.float64
    )
    pending = [(initial_lower, initial_upper)]
    roots: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    unresolved: list[UnresolvedParameterRegion] = []
    while pending:
        box_lower, box_upper = pending.pop()
        value_lower, value_upper = system.value.evaluate(box_lower[None], box_upper[None])
        if not _contains_zero(value_lower[0], value_upper[0]):
            continue
        witness = krawczyk(system, box_lower[None], box_upper[None])
        if bool(witness.excluded[0]):
            continue
        if bool(witness.certified[0]):
            isolated_lower = np.maximum(box_lower, witness.lower[0])
            isolated_upper = np.minimum(box_upper, witness.upper[0])
            point = 0.5 * isolated_lower + 0.5 * isolated_upper
            if not any(
                np.all(point >= old_lower) and np.all(point <= old_upper)
                for _, old_lower, old_upper, _ in roots
            ):
                roots.append(
                    (
                        point,
                        isolated_lower,
                        isolated_upper,
                        witness.preconditioner[0],
                    )
                )
            continue
        widths = box_upper - box_lower
        resolution = policy.relative_resolution * np.maximum(1.0, np.abs(domain_width))
        midpoint = box_lower + 0.5 * widths
        representable = (midpoint > box_lower) & (midpoint < box_upper)
        if np.any(widths <= resolution) or not np.all(representable):
            unresolved.append(
                UnresolvedParameterRegion(box_lower, box_upper, "resolution")
            )
            continue
        axis = int(
            np.argmax(
                widths / np.maximum(np.abs(domain_width), np.finfo(np.float64).tiny)
            )
        )
        left_upper = box_upper.copy()
        left_upper[axis] = midpoint[axis]
        right_lower = box_lower.copy()
        right_lower[axis] = midpoint[axis]
        pending.append((right_lower, box_upper.copy()))
        pending.append((box_lower.copy(), left_upper))
    roots.sort(key=lambda item: tuple(float(value) for value in item[0]))
    return _RootIsolation(tuple(roots), tuple(unresolved))


def intersect_trim_curves(
    first: CurveRange | AbstractCurve,
    second: CurveRange | AbstractCurve,
    /,
    *,
    policy: ParametricIntersectionPolicy | None = None,
    source_patch: AbstractSurfacePatch | None = None,
) -> CurveIntersectionResult:
    """Isolate all regular intersections of two planar source trim curves."""
    a = first if isinstance(first, CurveRange) else CurveRange(first)
    b = second if isinstance(second, CurveRange) else CurveRange(second)
    if a.curve.ambient_dimension != 2 or b.curve.ambient_dimension != 2:
        return CurveIntersectionResult(
            unresolved=(
                UnresolvedParameterRegion(
                    np.asarray((a.first, b.first)),
                    np.asarray((a.last, b.last)),
                    "continuation",
                ),
            )
        )
    if source_patch is not None and not isinstance(source_patch, AbstractSurfacePatch):
        raise TypeError("source_patch must be an AbstractSurfacePatch or None.")
    selected = ParametricIntersectionPolicy() if policy is None else policy
    first_segments = _curve_chart_intervals(a.curve, a.first, a.last)
    second_segments = _curve_chart_intervals(b.curve, b.first, b.last)
    if first_segments is None or second_segments is None:
        return CurveIntersectionResult(
            unresolved=(
                UnresolvedParameterRegion(
                    np.asarray((a.first, b.first)),
                    np.asarray((a.last, b.last)),
                    "continuation",
                ),
            )
        )
    domain_lower = np.asarray((a.first, b.first), dtype=np.float64)
    domain_upper = np.asarray((a.last, b.last), dtype=np.float64)
    root_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    unresolved: list[UnresolvedParameterRegion] = []
    for first_lower, first_upper, first_chart in first_segments:
        for second_lower, second_upper, second_chart in second_segments:
            if _trim_chart_boxes_disjoint(
                a.curve,
                first_lower,
                first_upper,
                b.curve,
                second_lower,
                second_upper,
                source_patch,
            ):
                continue

            first_value = _curve_chart_evaluator(a.curve, first_chart)
            second_value = _curve_chart_evaluator(b.curve, second_chart)

            def residual(parameters: Array) -> Array:
                return first_value(parameters[0]) - second_value(parameters[1])

            source_value, source_jacobian = _trim_source_enclosures(
                a.curve, b.curve, first_chart, second_chart
            )
            segment_lower = np.asarray((first_lower, second_lower), dtype=np.float64)
            segment_upper = np.asarray((first_upper, second_upper), dtype=np.float64)

            try:
                system = _RootEquation(
                    residual,
                    2,
                    source_value=source_value,
                    source_jacobian=source_jacobian,
                )
                isolated = _isolate_square_system(
                    system,
                    segment_lower,
                    segment_upper,
                    domain_lower,
                    domain_upper,
                    selected,
                )
            except (
                NotImplementedError,
                IntervalExtensionError,
                _UnresolvedChartEnclosure,
            ):
                unresolved.append(
                    UnresolvedParameterRegion(
                        segment_lower, segment_upper, "continuation"
                    )
                )
                continue
            root_records.extend(isolated.roots)
            unresolved.extend(isolated.unresolved)

    accepted: list[tuple[TrimIntersectionRoot, np.ndarray, np.ndarray, np.ndarray]] = []
    seen_roots: set[str] = set()
    for parameters, lower, upper, _ in root_records:
        try:
            root = TrimIntersectionRoot(
                a.curve,
                b.curve,
                parameter_lower=lower,
                parameter_upper=upper,
            )
        except ValueError:
            unresolved.append(UnresolvedParameterRegion(lower, upper, "continuation"))
            continue
        if root.root_id in seen_roots:
            continue
        seen_roots.add(root.root_id)
        accepted.append((root, parameters, lower, upper))
    points: list[ParametricIntersectionPoint] = []
    if accepted:
        param_batch = np.stack([item[1] for item in accepted], axis=0)
        a_points = _eval_curve_points_host(a.curve, param_batch[:, 0])
        b_points = _eval_curve_points_host(b.curve, param_batch[:, 1])
        for idx, (root, parameters, lower, upper) in enumerate(accepted):
            point = a_points[idx]
            gap = float(binary64_norm(point - b_points[idx]))
            points.append(
                ParametricIntersectionPoint(
                    kind="crossing",
                    certificate="krawczyk",
                    parameters=parameters,
                    parameter_lower=lower,
                    parameter_upper=upper,
                    point=point,
                    gap_bound=gap,
                    condition_estimate=1.0,
                    root_id=root.root_id,
                )
            )
    return CurveIntersectionResult(points, unresolved=tuple(unresolved))


@dataclass(frozen=True, slots=True)
class _LineCylinderQuadratic:
    """Exact rational data of a straight edge against a straight cylinder.

    The edge point ``origin + t * direction`` is on the cylinder exactly where
    ``quadratic t^2 + linear t + constant = 0``.
    """

    line_origin: tuple[Fraction, ...]
    line_direction: tuple[Fraction, ...]
    cylinder_origin: tuple[Fraction, ...]
    axis: tuple[Fraction, ...]
    first_axis: tuple[Fraction, ...]
    second_axis: tuple[Fraction, ...]
    profile_slope: Fraction
    quadratic: Fraction
    linear: Fraction
    constant: Fraction


def _line_cylinder_quadratic(
    curve: AbstractCurve, surface: SurfaceRegion, /
) -> _LineCylinderQuadratic | None:
    """Return the exact edge/cylinder quadratic, or None for other carriers."""
    from ._source_correspondence import _affine_curve_coefficients

    line = _affine_curve_coefficients(curve, (Fraction(0), Fraction(0), Fraction(0)))
    if line is None:
        return None
    view = _revolution_cylinder_view(surface)
    if view is None:
        return None
    cylinder_region, profile_slope = view
    cylinder_patch = cylinder_region.patch
    if not isinstance(cylinder_patch, CylinderPatch):
        return None
    cylinder = cylinder_patch
    if (
        surface.patch.periods[0] is None
        or surface.patch.native_period_symbols()[0] != "two_pi"
        or Fraction.from_float(float(surface.parameter_box[1, 0]))
        - Fraction.from_float(float(surface.parameter_box[0, 0]))
        != Fraction.from_float(float(surface.patch.periods[0]))
    ):
        return None
    line_origin, line_direction = line
    vectors = (
        line_origin,
        line_direction,
        cylinder.origin_exact,
        cylinder.axis_exact,
        cylinder.first_axis_exact,
        cylinder.second_axis_exact,
    )
    if (
        any(
            not all(isinstance(value, Fraction) for value in vector) for vector in vectors
        )
        or not isinstance(cylinder.radius_exact, Fraction)
        or not isinstance(profile_slope, Fraction)
    ):
        return None
    line_origin = cast(tuple[Fraction, ...], line_origin)
    line_direction = cast(tuple[Fraction, ...], line_direction)
    cylinder_origin = cast(tuple[Fraction, ...], cylinder.origin_exact)
    axis = cast(tuple[Fraction, ...], cylinder.axis_exact)
    radius = cylinder.radius_exact
    displacement = tuple(
        point - origin for point, origin in zip(line_origin, cylinder_origin, strict=True)
    )
    axial_offset = rational_dot(displacement, axis)
    axial_rate = rational_dot(line_direction, axis)
    radial_offset = tuple(
        value - axial_offset * direction
        for value, direction in zip(displacement, axis, strict=True)
    )
    radial_direction = tuple(
        value - axial_rate * direction
        for value, direction in zip(line_direction, axis, strict=True)
    )
    return _LineCylinderQuadratic(
        line_origin,
        line_direction,
        cylinder_origin,
        axis,
        cast(tuple[Fraction, ...], cylinder.first_axis_exact),
        cast(tuple[Fraction, ...], cylinder.second_axis_exact),
        profile_slope,
        rational_dot(radial_direction, radial_direction),
        2 * rational_dot(radial_offset, radial_direction),
        rational_dot(radial_offset, radial_offset) - radius * radius,
    )


def exact_surface_point_parameters(
    region: SurfaceRegion, point: Sequence[Fraction], /
) -> tuple[np.ndarray, tuple[Fraction | None, Fraction | None]] | None:
    """Enclose the chart parameters of an exact point proved to lie on a surface.

    A plane point has exact chart coordinates; a straight cylinder point has
    an exact profile parameter and an angle enclosed from its exact rational
    radial direction, mapped into the region's angle window. Returns the
    outward ``(2, 2)`` box and the exact coordinates (None for the angle), or
    None when the point is off the surface or the carrier is unsupported.
    """
    from .._rational import fraction_down, fraction_up

    patch = region.patch
    exact: tuple[Fraction | None, Fraction | None]
    if isinstance(patch, PlanePatch):
        axes = tuple(
            rational_vector(np.asarray(value))
            for value in (patch.origin, patch.first_axis, patch.second_axis)
        )
        chart = _plane_chart_coordinates(patch, tuple(point), point=True)
        if chart is None or not all(isinstance(value, Fraction) for value in chart):
            return None
        u, v = cast(tuple[Fraction, Fraction], chart)
        if any(
            axes[0][index] + u * axes[1][index] + v * axes[2][index] != point[index]
            for index in range(3)
        ):
            return None
        exact = u, v
        return (
            np.asarray(
                ((fraction_down(u), fraction_down(v)), (fraction_up(u), fraction_up(v))),
                dtype=np.float64,
            ),
            exact,
        )
    view = _revolution_cylinder_view(region)
    if view is None or not isinstance(view[0].patch, CylinderPatch):
        return None
    cylinder, slope = view[0].patch, view[1]
    vectors = (cylinder.origin_exact, cylinder.axis_exact)
    if not all(isinstance(value, Fraction) for vector in vectors for value in vector):
        return None
    origin, axis = cast(tuple[tuple[Fraction, ...], tuple[Fraction, ...]], vectors)
    relative = tuple(point[index] - origin[index] for index in range(3))
    axial = rational_dot(relative, axis)
    radial = tuple(relative[index] - axial * axis[index] for index in range(3))
    radius = cylinder.radius_exact
    if not isinstance(radius, Fraction) or rational_dot(radial, radial) != radius**2:
        return None
    cosine = _exact_dot(cylinder.first_axis_exact, radial) / radius
    sine = _exact_dot(cylinder.second_axis_exact, radial) / radius
    if not isinstance(cosine, Fraction) or not isinstance(sine, Fraction):
        return None
    context = interval_context(80)

    def scalar(value: Fraction, /) -> Any:
        return context.mpf(value.numerator) / context.mpf(value.denominator)

    angle = context.atan2(scalar(sine), scalar(cosine))
    window = float(region.parameter_box[0, 0])
    middle = 0.5 * float(angle.a) + 0.5 * float(angle.b)
    angle = angle + math.ceil((window - middle) / math.tau) * 2 * context.pi
    profile = axial / slope
    exact = None, profile
    return (
        np.asarray(
            (
                (float(np.nextafter(float(angle.a), -np.inf)), fraction_down(profile)),
                (float(np.nextafter(float(angle.b), np.inf)), fraction_up(profile)),
            ),
            dtype=np.float64,
        ),
        exact,
    )


@final
class ExactLineCylinderTangency(StrictModule):
    """An edge tangent to a straight cylinder: a double root with exact evidence.

    The edge/cylinder quadratic has a zero discriminant, so its only root is
    the rational parameter ``-linear / (2 quadratic)`` of multiplicity two:
    no other root exists anywhere on the edge line, which isolates it. The
    contact point, its profile parameter and its radial direction are exact.
    """

    curve: AbstractCurve
    surface: SurfaceRegion
    parameter_exact: Fraction = eqx.field(static=True)
    profile_exact: Fraction = eqx.field(static=True)
    radial_exact: tuple[Fraction, ...] = eqx.field(static=True)
    cosine_exact: Fraction = eqx.field(static=True)
    sine_exact: Fraction = eqx.field(static=True)
    multiplicity: int = eqx.field(static=True)

    @checked
    def __init__(self, curve: AbstractCurve, surface: SurfaceRegion, /) -> None:
        quadratic = _line_cylinder_quadratic(curve, surface)
        if quadratic is None or quadratic.quadratic == 0:
            raise ValueError(
                "An exact tangency needs a straight edge against a straight cylinder."
            )
        if quadratic.linear**2 != 4 * quadratic.quadratic * quadratic.constant:
            raise ValueError("The edge does not touch the cylinder in a double root.")
        parameter = -quadratic.linear / (2 * quadratic.quadratic)
        point = tuple(
            origin + parameter * direction
            for origin, direction in zip(
                quadratic.line_origin, quadratic.line_direction, strict=True
            )
        )
        relative = tuple(
            value - origin
            for value, origin in zip(point, quadratic.cylinder_origin, strict=True)
        )
        axial = rational_dot(relative, quadratic.axis)
        radial = tuple(
            value - axial * direction
            for value, direction in zip(relative, quadratic.axis, strict=True)
        )
        self.curve, self.surface = curve, surface
        self.parameter_exact = parameter
        self.profile_exact = axial / quadratic.profile_slope
        # The solid cylinder lies in the half-space (x - point) . radial <= 0.
        self.radial_exact = radial
        self.cosine_exact = rational_dot(radial, quadratic.first_axis)
        self.sine_exact = rational_dot(radial, quadratic.second_axis)
        self.multiplicity = 2

    def parameter_box(self) -> np.ndarray:
        """Outward-enclose ``(edge parameter, angle, profile)`` of the double root."""
        from .._rational import fraction_down, fraction_up

        context = interval_context(80)

        def scalar(value: Fraction) -> Any:
            return context.mpf(value.numerator) / context.mpf(value.denominator)

        angle = context.atan2(scalar(self.sine_exact), scalar(self.cosine_exact))
        window = float(self.surface.parameter_box[0, 0])
        middle = 0.5 * float(angle.a) + 0.5 * float(angle.b)
        angle = angle + math.ceil((window - middle) / math.tau) * 2 * context.pi
        return np.asarray(
            (
                (
                    fraction_down(self.parameter_exact),
                    float(np.nextafter(float(angle.a), -np.inf)),
                    fraction_down(self.profile_exact),
                ),
                (
                    fraction_up(self.parameter_exact),
                    float(np.nextafter(float(angle.b), np.inf)),
                    fraction_up(self.profile_exact),
                ),
            ),
            dtype=np.float64,
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "kind": "exact-line-cylinder-tangency",
            "curve": _curve_payload(self.curve),
            "surface": self.surface.identity_payload(),
            "parameter": (
                self.parameter_exact.numerator,
                self.parameter_exact.denominator,
            ),
            "multiplicity": self.multiplicity,
        }


def _line_cylinder_tangent_result(
    source: CurveRange, surface: SurfaceRegion, /
) -> CurveIntersectionResult:
    """Publish an exact double root only in the admitted line and profile domains."""
    tangency = ExactLineCylinderTangency(source.curve, surface)
    box = tangency.parameter_box()
    if not (
        Fraction.from_float(float(source.first))
        <= tangency.parameter_exact
        <= Fraction.from_float(float(source.last))
    ) or not (
        Fraction.from_float(float(surface.parameter_box[0, 1]))
        <= tangency.profile_exact
        <= Fraction.from_float(float(surface.parameter_box[1, 1]))
    ):
        return CurveIntersectionResult()
    root = CurveSurfaceIntersectionRoot(
        source.curve,
        surface,
        parameter_lower=np.nextafter(box[0], -np.inf),
        parameter_upper=np.nextafter(box[1], np.inf),
        tangent_witness=tangency,
    )
    parameters = np.asarray(root.parameters, dtype=np.float64)
    source_point = _eval_curve_points_host(
        source.curve, np.asarray((parameters[0],), dtype=np.float64)
    )[0]
    return CurveIntersectionResult(
        points=(
            ParametricIntersectionPoint(
                kind="tangent_point",
                certificate="analytic-contact",
                parameters=parameters,
                parameter_lower=np.asarray(root.parameter_lower, dtype=np.float64),
                parameter_upper=np.asarray(root.parameter_upper, dtype=np.float64),
                point=source_point,
                gap_bound=0.0,
                condition_estimate=float("inf"),
                branch_count=1,
                root_id=root.root_id,
            ),
        )
    )


def _line_cylinder_region_intersections(
    source: CurveRange,
    surface: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> CurveIntersectionResult | None:
    """Isolate a line/revolution-cylinder pair from its exact quadratic."""
    from .._rational import fraction_down, fraction_up

    setup = _line_cylinder_quadratic(source.curve, surface)
    angle_period = surface.patch.periods[0]
    if setup is None or angle_period is None:
        return None
    line_origin, line_direction = setup.line_origin, setup.line_direction
    cylinder_origin, axis = setup.cylinder_origin, setup.axis
    first_axis, second_axis = setup.first_axis, setup.second_axis
    profile_slope = setup.profile_slope
    quadratic, linear, constant = setup.quadratic, setup.linear, setup.constant
    domain_lower = np.concatenate(
        (
            np.asarray((source.first,), dtype=np.float64),
            np.asarray(surface.parameter_box[0], dtype=np.float64),
        )
    )
    domain_upper = np.concatenate(
        (
            np.asarray((source.last,), dtype=np.float64),
            np.asarray(surface.parameter_box[1], dtype=np.float64),
        )
    )
    if quadratic == 0:
        if constant == 0:
            return CurveIntersectionResult(
                unresolved=(
                    UnresolvedParameterRegion(domain_lower, domain_upper, "singular"),
                )
            )
        return CurveIntersectionResult()
    discriminant = linear * linear - 4 * quadratic * constant
    if discriminant < 0:
        return CurveIntersectionResult()
    if discriminant == 0:
        # The line touches the cylinder at one exact rational parameter; a touch
        # outside the edge's own range or the surface's profile range is no
        # contact. Inside, it is a typed double root with exact evidence.
        return _line_cylinder_tangent_result(source, surface)
    radical = RadicalElement.sqrt(discriminant)
    source_roots = (
        (-linear - radical) / (2 * quadratic),
        (-linear + radical) / (2 * quadratic),
    )
    source_lower = Fraction.from_float(float(source.first))
    source_upper = Fraction.from_float(float(source.last))
    profile_lower = Fraction.from_float(float(surface.parameter_box[0, 1]))
    profile_upper = Fraction.from_float(float(surface.parameter_box[1, 1]))
    context = interval_context(100)

    def scalar(value: Fraction) -> Any:
        return context.mpf(value.numerator) / context.mpf(value.denominator)

    def interval(value: ExactScalar) -> Any:
        if isinstance(value, Fraction):
            return scalar(value)
        if isinstance(value, RadicalElement):
            lower, upper = value.interval(bits=40)
            return context.mpf((scalar(lower), scalar(upper)))
        raise TypeError("Line-cylinder roots must retain rational radical coordinates.")

    def outward(value: ExactScalar, parameter_scale: float, /) -> tuple[float, float]:
        padding = Fraction.from_float(
            policy.relative_resolution * max(1.0, parameter_scale)
        )
        if isinstance(value, Fraction):
            lower_fraction, upper_fraction = value - padding, value + padding
        elif isinstance(value, RadicalElement):
            lower_fraction, upper_fraction = value.interval(bits=40)
            lower_fraction -= padding
            upper_fraction += padding
        else:
            raise TypeError(
                "Line-cylinder roots must retain rational radical coordinates."
            )
        return fraction_down(lower_fraction), fraction_up(upper_fraction)

    def exact_dot(
        first: tuple[ExactScalar, ...], second: tuple[Fraction, ...], /
    ) -> ExactScalar:
        return sum(
            (
                value * coefficient
                for value, coefficient in zip(first, second, strict=True)
            ),
            Fraction(0),
        )

    points: list[ParametricIntersectionPoint] = []
    for source_parameter in source_roots:
        if source_parameter < source_lower or source_parameter > source_upper:
            continue
        point = tuple(
            origin + source_parameter * direction
            for origin, direction in zip(line_origin, line_direction, strict=True)
        )
        relative = tuple(
            value - origin for value, origin in zip(point, cylinder_origin, strict=True)
        )
        axial = exact_dot(relative, axis)
        radial = tuple(
            value - axial * direction
            for value, direction in zip(relative, axis, strict=True)
        )
        profile_parameter = axial / profile_slope
        if profile_parameter < profile_lower or profile_parameter > profile_upper:
            continue
        cosine = exact_dot(radial, first_axis)
        sine = exact_dot(radial, second_axis)
        angle = context.atan2(interval(sine), interval(cosine))
        angle_lower = math.nextafter(float(angle.a), -math.inf)
        angle_upper = math.nextafter(float(angle.b), math.inf)
        period = float(angle_period)
        turns = math.ceil(
            (float(surface.parameter_box[0, 0]) - 0.5 * angle_lower - 0.5 * angle_upper)
            / period
        )
        angle_scale = max(1.0, period)
        angle_padding = policy.relative_resolution * angle_scale
        angle_lower = math.nextafter(
            angle_lower + turns * period - angle_padding,
            -math.inf,
        )
        angle_upper = math.nextafter(
            angle_upper + turns * period + angle_padding,
            math.inf,
        )
        line_bounds, profile_bounds = (
            outward(source_parameter, source.last - source.first),
            outward(
                profile_parameter,
                float(surface.parameter_box[1, 1] - surface.parameter_box[0, 1]),
            ),
        )
        lower = np.asarray(
            (line_bounds[0], angle_lower, profile_bounds[0]), dtype=np.float64
        )
        upper = np.asarray(
            (line_bounds[1], angle_upper, profile_bounds[1]), dtype=np.float64
        )
        try:
            root = CurveSurfaceIntersectionRoot(
                source.curve,
                surface,
                parameter_lower=lower,
                parameter_upper=upper,
            )
        except ValueError as error:
            if "root box" not in str(error):
                raise
            return CurveIntersectionResult(
                points=points,
                unresolved=(UnresolvedParameterRegion(lower, upper, "continuation"),),
            )
        parameters = np.asarray(root.parameters, dtype=np.float64)
        source_point = _eval_curve_points_host(
            source.curve, np.asarray((parameters[0],), dtype=np.float64)
        )[0]
        surface_point = eval_surface_patch_host(
            surface.patch, np.asarray((parameters[1:],), dtype=np.float64)
        )[0]
        points.append(
            ParametricIntersectionPoint(
                kind="crossing",
                certificate="krawczyk",
                parameters=parameters,
                parameter_lower=np.asarray(root.parameter_lower, dtype=np.float64),
                parameter_upper=np.asarray(root.parameter_upper, dtype=np.float64),
                point=source_point,
                gap_bound=float(binary64_norm(source_point - surface_point)),
                condition_estimate=1.0,
                root_id=root.root_id,
            )
        )
    return CurveIntersectionResult(points=points)


@dataclass(frozen=True, slots=True)
class _StraightRevolution:
    """Exact frame of a revolution of a meridian line segment.

    ``S(t, v) = origin + (a0 + a1 v) axis + (s0 + slope v)(cos t radial + sin t
    tangent)`` with ``tangent = axis x radial``; ``slope = 0`` is a cylinder.
    The scale origin ``s0`` is 1, or 0 for a profile starting on the axis.
    """

    origin: tuple[Fraction, ...]
    axis: tuple[Fraction, ...]
    radial: tuple[Fraction, ...]
    tangent: tuple[Fraction, ...]
    axial_origin: Fraction
    axial_rate: Fraction
    slope: Fraction
    scale_origin: Fraction = Fraction(1)


def _straight_revolution(
    patch: object, /, *, allow_disk: bool = False
) -> _StraightRevolution | None:
    """The exact frame of a straight meridian revolution.

    A disk (a radial profile, ``axial_rate == 0``) is admitted only on request.
    """
    from ._patches import ExactLineCurve, LineCurve, RevolutionSurface

    if isinstance(patch, CylinderPatch):
        values = (
            *patch.origin_exact,
            *patch.axis_exact,
            *patch.first_axis_exact,
            *patch.second_axis_exact,
            patch.radius_exact,
        )
        if not all(isinstance(value, Fraction) for value in values):
            return None
        exact = cast(tuple[Fraction, ...], values)
        origin, axis, first, second, radius = (
            exact[:3],
            exact[3:6],
            exact[6:9],
            exact[9:12],
            exact[12],
        )
        if (
            rational_dot(axis, axis) != 1
            or rational_dot(first, first) != 1
            or rational_dot(axis, first) != 0
            or rational_cross(axis, first) != second
        ):
            return None
        return _StraightRevolution(
            origin,
            axis,
            tuple(radius * value for value in first),
            tuple(radius * value for value in second),
            Fraction(0),
            Fraction(1),
            Fraction(0),
        )
    if not isinstance(patch, RevolutionSurface):
        return None
    profile = patch.curve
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
    axis_origin = rational_vector(np.asarray(patch.axis_origin))
    axis = rational_vector(np.asarray(patch.axis_direction))
    if rational_dot(axis, axis) != 1:
        return None
    relative = tuple(origin[index] - axis_origin[index] for index in range(3))
    axial_origin = rational_dot(relative, axis)
    axial_rate = rational_dot(direction, axis)
    radial = tuple(relative[index] - axial_origin * axis[index] for index in range(3))
    radial_rate = tuple(direction[index] - axial_rate * axis[index] for index in range(3))
    if axial_rate == 0 and not allow_disk:
        return None
    scale_origin = Fraction(1)
    if all(value == 0 for value in radial):
        # A profile starting on the axis scales its own radial rate from zero.
        radial, scale_origin = radial_rate, Fraction(0)
    squared = rational_dot(radial, radial)
    if squared == 0:
        return None
    slope = rational_dot(radial_rate, radial) / squared
    if (axial_rate == 0 and slope == 0) or any(
        radial_rate[index] != slope * radial[index] for index in range(3)
    ):
        return None
    return _StraightRevolution(
        axis_origin,
        axis,
        radial,
        rational_cross(axis, radial),
        axial_origin,
        axial_rate,
        slope,
        scale_origin,
    )


def _line_cone_region_intersections(
    source: CurveRange,
    surface: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> CurveIntersectionResult | None:
    """Isolate a straight edge against a slanted straight revolution exactly.

    On the line, the profile parameter and the cone scale ``s`` are affine,
    so ``|radial(t)|^2 = |r|^2 s(t)^2`` is a rational quadratic. Its roots on
    the cone's own nappe (``s > 0``) are enclosed from their radicals.
    """
    from ._patches import ExactLineCurve, LineCurve

    frame = _straight_revolution(surface.patch)
    curve = source.curve
    if frame is None or frame.slope == 0:
        return None
    if isinstance(curve, LineCurve):
        line_origin, line_direction = curve.origin_exact, curve.direction_exact
    elif isinstance(curve, ExactLineCurve):
        line_origin = curve.first_exact
        line_direction = tuple(
            last - first
            for first, last in zip(curve.first_exact, curve.last_exact, strict=True)
        )
    else:
        return None
    if not all(isinstance(value, Fraction) for value in (*line_origin, *line_direction)):
        return None
    base = cast(tuple[Fraction, ...], tuple(line_origin))
    rate = cast(tuple[Fraction, ...], tuple(line_direction))
    relative = tuple(base[index] - frame.origin[index] for index in range(3))
    axial = (rational_dot(relative, frame.axis), rational_dot(rate, frame.axis))
    radial_base = tuple(relative[i] - axial[0] * frame.axis[i] for i in range(3))
    radial_rate = tuple(rate[i] - axial[1] * frame.axis[i] for i in range(3))
    # v(t) = (axial(t) - a0) / a1 and s(t) = 1 + slope v(t).
    scale = (
        frame.scale_origin
        + frame.slope * (axial[0] - frame.axial_origin) / frame.axial_rate,
        frame.slope * axial[1] / frame.axial_rate,
    )
    squared_radius = rational_dot(frame.radial, frame.radial)
    quadratic = rational_dot(radial_rate, radial_rate) - squared_radius * scale[1] ** 2
    linear = 2 * (
        rational_dot(radial_base, radial_rate) - squared_radius * scale[0] * scale[1]
    )
    constant = rational_dot(radial_base, radial_base) - squared_radius * scale[0] ** 2
    domain_lower = np.asarray((source.first, *np.asarray(surface.parameter_box[0])))
    domain_upper = np.asarray((source.last, *np.asarray(surface.parameter_box[1])))

    def refused(reason: UnresolvedIntersectionReason, /) -> CurveIntersectionResult:
        return CurveIntersectionResult(
            unresolved=(UnresolvedParameterRegion(domain_lower, domain_upper, reason),)
        )

    roots: list[ExactScalar]
    if quadratic == 0:
        if linear == 0:
            return refused("singular") if constant == 0 else CurveIntersectionResult()
        roots = [-constant / linear]
    else:
        discriminant = linear * linear - 4 * quadratic * constant
        if discriminant < 0:
            return CurveIntersectionResult()
        if discriminant == 0:
            return refused("singular")
        radical = RadicalElement.sqrt(discriminant)
        roots = [
            (-linear - radical) / (2 * quadratic),
            (-linear + radical) / (2 * quadratic),
        ]
    context = interval_context(100)

    def interval(value: ExactScalar, /) -> Any:
        lower, upper = coefficient_interval(value, bits=256)
        first = context.mpf(lower.numerator) / context.mpf(lower.denominator)
        last = context.mpf(upper.numerator) / context.mpf(upper.denominator)
        return context.mpf([first.a, last.b])

    box = np.asarray(surface.parameter_box, dtype=np.float64)
    points: list[ParametricIntersectionPoint] = []
    for root_value in roots:
        parameter = interval(root_value)
        if float(parameter.b) < source.first or float(parameter.a) > source.last:
            continue
        if not (source.first < float(parameter.a) and float(parameter.b) < source.last):
            return refused("continuation")
        s_value = interval(scale[0] + scale[1] * root_value)
        if s_value.b < 0:
            # The mirrored nappe beyond the apex is not this surface.
            continue
        if not s_value.a > 0:
            return refused("singular")
        profile = interval(
            (axial[0] + axial[1] * root_value - frame.axial_origin) / frame.axial_rate
        )
        if float(profile.b) < box[0, 1] or float(profile.a) > box[1, 1]:
            continue
        if not (box[0, 1] < float(profile.a) and float(profile.b) < box[1, 1]):
            return refused("continuation")
        radial_point = tuple(
            radial_base[i] + radial_rate[i] * root_value for i in range(3)
        )
        angle = context.atan2(
            interval(_exact_dot(frame.tangent, radial_point)),
            interval(_exact_dot(frame.radial, radial_point)),
        )
        middle = 0.5 * float(angle.a) + 0.5 * float(angle.b)
        angle = angle + math.ceil((box[0, 0] - middle) / math.tau) * 2 * context.pi
        if not (box[0, 0] < float(angle.a) and float(angle.b) < box[1, 0]):
            return refused("continuation")
        padding = policy.relative_resolution
        values = (parameter, angle, profile)
        lower = np.asarray(
            [float(np.nextafter(float(value.a), -np.inf)) - padding for value in values]
        )
        upper = np.asarray(
            [float(np.nextafter(float(value.b), np.inf)) + padding for value in values]
        )
        root = CurveSurfaceIntersectionRoot(
            curve, surface, parameter_lower=lower, parameter_upper=upper
        )
        parameters = np.asarray(root.parameters, dtype=np.float64)
        source_point = _eval_curve_points_host(
            curve, np.asarray((parameters[0],), dtype=np.float64)
        )[0]
        surface_point = eval_surface_patch_host(
            surface.patch, np.asarray((parameters[1:],), dtype=np.float64)
        )[0]
        points.append(
            ParametricIntersectionPoint(
                kind="crossing",
                certificate="krawczyk",
                parameters=parameters,
                parameter_lower=np.asarray(root.parameter_lower, dtype=np.float64),
                parameter_upper=np.asarray(root.parameter_upper, dtype=np.float64),
                point=source_point,
                gap_bound=float(binary64_norm(source_point - surface_point)),
                condition_estimate=1.0,
                root_id=root.root_id,
            )
        )
    return CurveIntersectionResult(points=points)


def _circle_plane_region_intersections(
    source: CurveRange,
    surface: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> CurveIntersectionResult | None:
    """Isolate an exact circle/plane pair from its harmonic equation.

    ``a cos t + b sin t = c`` with rational coefficients has the radical
    roots ``cos t = (a c -+ b sqrt(D)) / (a^2 + b^2)`` and ``sin t = (b c +- a
    sqrt(D)) / (a^2 + b^2)``, ``D = a^2 + b^2 - c^2``. Each root's parameter,
    chart point and plane coordinates are enclosed from these radicals, so a
    root on a subdivision plane of the generic search is still isolated.
    """
    from ._patches import CircleCurve

    circle, plane = source.curve, surface.patch
    if not isinstance(circle, CircleCurve) or not isinstance(plane, PlanePatch):
        return None
    vectors = (circle.center_exact, circle.first_axis_exact, circle.second_axis_exact)
    if not all(
        isinstance(value, Fraction) for vector in vectors for value in vector
    ) or not isinstance(circle.radius_exact, Fraction):
        return None
    center, first_axis, second_axis = cast(tuple[tuple[Fraction, ...], ...], vectors)
    radius = circle.radius_exact
    plane_origin = rational_vector(np.asarray(plane.origin))
    normal = rational_cross(
        rational_vector(np.asarray(plane.first_axis)),
        rational_vector(np.asarray(plane.second_axis)),
    )
    a = radius * rational_dot(normal, first_axis)
    b = radius * rational_dot(normal, second_axis)
    c = rational_dot(
        normal, tuple(plane_origin[index] - center[index] for index in range(3))
    )
    squared = a * a + b * b
    domain_lower = np.asarray((source.first, *np.asarray(surface.parameter_box[0])))
    domain_upper = np.asarray((source.last, *np.asarray(surface.parameter_box[1])))
    if squared == 0:
        if c == 0:
            return CurveIntersectionResult(
                unresolved=(
                    UnresolvedParameterRegion(domain_lower, domain_upper, "singular"),
                )
            )
        return CurveIntersectionResult()
    discriminant = squared - c * c
    if discriminant < 0:
        return CurveIntersectionResult()
    if discriminant == 0:
        return CurveIntersectionResult(
            unresolved=(
                UnresolvedParameterRegion(domain_lower, domain_upper, "singular"),
            )
        )
    radical = RadicalElement.sqrt(discriminant)
    context = interval_context(100)

    def interval(value: ExactScalar, /) -> Any:
        lower, upper = coefficient_interval(value, bits=256)
        first = context.mpf(lower.numerator) / context.mpf(lower.denominator)
        last = context.mpf(upper.numerator) / context.mpf(upper.denominator)
        return context.mpf([first.a, last.b])

    points: list[ParametricIntersectionPoint] = []
    period = 2 * context.pi
    for side in (-1, 1):
        cosine = (a * c - side * b * radical) / squared
        sine = (b * c + side * a * radical) / squared
        angle = context.atan2(interval(sine), interval(cosine))
        middle = 0.5 * float(angle.a) + 0.5 * float(angle.b)
        angle = angle + math.ceil((source.first - middle) / math.tau) * period
        if float(angle.b) < source.first or float(angle.a) > source.last:
            continue
        if not (source.first < float(angle.a) and float(angle.b) < source.last):
            return CurveIntersectionResult(
                unresolved=(
                    UnresolvedParameterRegion(domain_lower, domain_upper, "continuation"),
                )
            )
        point = tuple(
            center[index]
            + radius * cosine * first_axis[index]
            + radius * sine * second_axis[index]
            for index in range(3)
        )
        chart = _plane_chart_coordinates(plane, point, point=True)
        if chart is None:
            return None
        chart_bounds = [interval(value) for value in chart]
        box = np.asarray(surface.parameter_box, dtype=np.float64)
        if any(
            float(chart_bounds[axis].b) < box[0, axis]
            or float(chart_bounds[axis].a) > box[1, axis]
            for axis in range(2)
        ):
            continue
        if not all(
            box[0, axis] < float(chart_bounds[axis].a)
            and float(chart_bounds[axis].b) < box[1, axis]
            for axis in range(2)
        ):
            return CurveIntersectionResult(
                unresolved=(
                    UnresolvedParameterRegion(domain_lower, domain_upper, "continuation"),
                )
            )
        padding = policy.relative_resolution
        lower = np.asarray(
            [
                float(np.nextafter(float(value.a), -np.inf)) - padding
                for value in (angle, *chart_bounds)
            ],
            dtype=np.float64,
        )
        upper = np.asarray(
            [
                float(np.nextafter(float(value.b), np.inf)) + padding
                for value in (angle, *chart_bounds)
            ],
            dtype=np.float64,
        )
        root = CurveSurfaceIntersectionRoot(
            circle, surface, parameter_lower=lower, parameter_upper=upper
        )
        parameters = np.asarray(root.parameters, dtype=np.float64)
        source_point = _eval_curve_points_host(
            circle, np.asarray((parameters[0],), dtype=np.float64)
        )[0]
        surface_point = eval_surface_patch_host(
            plane, np.asarray((parameters[1:],), dtype=np.float64)
        )[0]
        points.append(
            ParametricIntersectionPoint(
                kind="crossing",
                certificate="krawczyk",
                parameters=parameters,
                parameter_lower=np.asarray(root.parameter_lower, dtype=np.float64),
                parameter_upper=np.asarray(root.parameter_upper, dtype=np.float64),
                point=source_point,
                gap_bound=float(binary64_norm(source_point - surface_point)),
                condition_estimate=1.0,
                root_id=root.root_id,
            )
        )
    return CurveIntersectionResult(points=points)


def intersect_curve_ranges(
    first: CurveRange | AbstractCurve,
    second: CurveRange | AbstractCurve,
    /,
    *,
    policy: ParametricIntersectionPolicy | None = None,
) -> CurveIntersectionResult:
    """Intersect equal-dimensional source curves over their authored ranges."""
    return intersect_trim_curves(first, second, policy=policy)


def intersect_curve_region(
    curve_range: CurveRange | AbstractCurve,
    surface: SurfaceRegion,
    /,
    *,
    policy: ParametricIntersectionPolicy | None = None,
) -> CurveIntersectionResult:
    """Isolate regular intersections between a 3D source curve and a surface."""
    source = (
        curve_range if isinstance(curve_range, CurveRange) else CurveRange(curve_range)
    )
    if source.curve.ambient_dimension != 3:
        raise ValueError("intersect_curve_region requires a three-dimensional curve.")
    selected = ParametricIntersectionPolicy() if policy is None else policy
    line_cylinder = _line_cylinder_region_intersections(source, surface, selected)
    if line_cylinder is not None:
        return line_cylinder
    circle_plane = _circle_plane_region_intersections(source, surface, selected)
    if circle_plane is not None:
        return circle_plane
    from ._quadric_tracing import circle_revolution_roots, line_sphere_roots

    circle_revolution = circle_revolution_roots(source, surface, selected)
    if circle_revolution is not None:
        return circle_revolution
    line_sphere = line_sphere_roots(source, surface, selected)
    if line_sphere is not None:
        return line_sphere
    line_cone = _line_cone_region_intersections(source, surface, selected)
    if line_cone is not None:
        return line_cone

    def residual(parameters: Array) -> Array:
        return source.curve.evaluate(parameters[0]) - surface.patch.evaluate(
            parameters[1:]
        )

    domain_lower = np.asarray((source.first, *np.asarray(surface.parameter_box[0])))
    domain_upper = np.asarray((source.last, *np.asarray(surface.parameter_box[1])))
    system = _RootEquation(residual, 3)
    roots = _isolate_square_system(
        system,
        domain_lower,
        domain_upper,
        domain_lower,
        domain_upper,
        selected,
    )
    accepted_roots: list[
        tuple[CurveSurfaceIntersectionRoot, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for parameters, lower, upper, _ in roots.roots:
        root = CurveSurfaceIntersectionRoot(
            source.curve,
            surface,
            parameter_lower=lower,
            parameter_upper=upper,
        )
        accepted_roots.append((root, parameters, lower, upper))
    points: list[ParametricIntersectionPoint] = []
    if accepted_roots:
        param_batch = np.stack([item[1] for item in accepted_roots], axis=0)
        spatial_batch = _eval_curve_points_host(source.curve, param_batch[:, 0])
        target_batch = eval_surface_patch_host(surface.patch, param_batch[:, 1:])
        for idx, (root, parameters, lower, upper) in enumerate(accepted_roots):
            spatial = spatial_batch[idx]
            target = target_batch[idx]
            points.append(
                ParametricIntersectionPoint(
                    kind="crossing",
                    certificate="krawczyk",
                    parameters=parameters,
                    parameter_lower=lower,
                    parameter_upper=upper,
                    point=spatial,
                    gap_bound=float(binary64_norm(spatial - target)),
                    condition_estimate=1.0,
                    root_id=root.root_id,
                )
            )
    return CurveIntersectionResult(points, unresolved=roots.unresolved)


def _exact_unit_frame_values(
    first: tuple[ExactScalar, ...],
    second: tuple[ExactScalar, ...],
    axis: tuple[ExactScalar, ...],
    /,
) -> (
    tuple[
        tuple[ExactScalar, ExactScalar, ExactScalar],
        tuple[ExactScalar, ExactScalar, ExactScalar],
        tuple[ExactScalar, ExactScalar, ExactScalar],
    ]
    | None
):
    if any(
        len(vector) != 3
        or any(not isinstance(value, (Fraction, RadicalElement)) for value in vector)
        for vector in (first, second, axis)
    ):
        return None

    def exact_dot(
        left: tuple[ExactScalar, ...], right: tuple[ExactScalar, ...], /
    ) -> ExactScalar:
        return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))

    if (
        exact_dot(first, second) != 0
        or exact_dot(first, first) != 1
        or exact_dot(second, second) != 1
        or exact_dot(axis, axis) != 1
        or exact_dot(first, axis) != 0
        or exact_dot(second, axis) != 0
    ):
        return None
    return (
        (first[0], first[1], first[2]),
        (second[0], second[1], second[2]),
        (axis[0], axis[1], axis[2]),
    )


def _exact_unit_frame(
    first: ArrayLike, second: ArrayLike, axis: ArrayLike, /
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...], tuple[Fraction, ...]] | None:
    first_exact = rational_vector(np.asarray(first, dtype=np.float64))
    second_exact = rational_vector(np.asarray(second, dtype=np.float64))
    axis_exact = rational_vector(np.asarray(axis, dtype=np.float64))
    if _exact_unit_frame_values(first_exact, second_exact, axis_exact) is None:
        return None
    return first_exact, second_exact, axis_exact


def _surface_branch_node_box(
    pair: SurfacePairSystem,
    parameters: np.ndarray,
    axis: int,
    value: float,
    policy: ParametricIntersectionPolicy,
    /,
    *,
    pair_prepared: KrawczykEvaluator | None = None,
    minimum_radius: float = 0.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    from ._intersection_curve import (
        _exact_ruled_plane_node_prepared,
        _NodeSystem,
        _prepare_pair,
        _PreparedNode,
    )

    system = _NodeSystem(pair, axis, value)
    prepared = _exact_ruled_plane_node_prepared(pair.first, pair.second, axis, value)
    if prepared is None:
        pair_prepared = _prepare_pair(pair) if pair_prepared is None else pair_prepared
        prepared = _PreparedNode(system, pair_prepared)
    scale = max(1.0, float(np.max(np.abs(parameters))))
    radius = max(64.0 * np.finfo(np.float64).eps * scale, minimum_radius * scale)
    maximum = policy.relative_probe * scale
    while radius <= maximum:
        lower, upper = parameters - radius, parameters + radius
        lower[axis], upper[axis] = value - radius, value + radius
        result = krawczyk(prepared, lower[None], upper[None])
        if bool(result.certified[0]):
            return lower, upper
        next_radius = radius * 2.0
        if next_radius <= radius:
            break
        radius = next_radius
    return None


def _periodic_endpoint_deck_shift(
    endpoint: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    patches: tuple[AbstractSurfacePatch, AbstractSurfacePatch],
    /,
) -> np.ndarray | None:
    endpoint_ = np.asarray(endpoint, dtype=np.float64)
    lower_ = np.asarray(lower, dtype=np.float64)
    upper_ = np.asarray(upper, dtype=np.float64)
    if (
        endpoint_.shape != (4,)
        or lower_.shape != (4,)
        or upper_.shape != (4,)
        or not np.all(np.isfinite(endpoint_))
        or not np.all(np.isfinite(lower_))
        or not np.all(np.isfinite(upper_))
        or np.any(lower_ >= upper_)
    ):
        return None
    shifts = np.zeros((4,), dtype=np.int32)
    for axis, value in enumerate(endpoint_):
        exact_value = Fraction.from_float(float(value))
        exact_lower = Fraction.from_float(float(lower_[axis]))
        exact_upper = Fraction.from_float(float(upper_[axis]))
        if exact_lower <= exact_value <= exact_upper:
            continue
        region_index, local_axis = divmod(axis, 2)
        patch = patches[region_index]
        period = patch.periods[local_axis]
        if period is None or patch.native_period_symbols()[local_axis] != "two_pi":
            return None
        period_value = float(np.asarray(period))
        center = 0.5 * (float(lower_[axis]) + float(upper_[axis]))
        estimate = int(round((float(value) - center) / period_value))
        matches: list[int] = []
        for turn in range(estimate - 2, estimate + 3):
            shift_lower, shift_upper = period_scalar_bounds(
                PeriodOffset(Fraction(0), Fraction(turn))
            )
            exact_shift_lower = Fraction.from_float(float(np.asarray(shift_lower)))
            exact_shift_upper = Fraction.from_float(float(np.asarray(shift_upper)))
            if (
                exact_lower + exact_shift_lower
                <= exact_value
                <= exact_upper + exact_shift_upper
            ):
                matches.append(turn)
        if (
            len(matches) != 1
            or matches[0] < np.iinfo(np.int32).min
            or matches[0] > np.iinfo(np.int32).max
        ):
            return None
        shifts[axis] = matches[0]
    return shifts


def _plane_uv_affine_exact(
    patch: PlanePatch,
    origin: tuple[ExactScalar, ...],
    direction: tuple[ExactScalar, ...],
    /,
) -> tuple[tuple[ExactScalar, ExactScalar], tuple[ExactScalar, ExactScalar]] | None:
    first = rational_vector(np.asarray(patch.first_axis))
    second = rational_vector(np.asarray(patch.second_axis))
    if len(origin) != 3 or len(direction) != 3:
        return None

    def exact_dot(
        left: tuple[ExactScalar, ...], right: tuple[ExactScalar, ...], /
    ) -> ExactScalar:
        return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))

    g00, g01, g11 = (
        rational_dot(first, first),
        rational_dot(first, second),
        rational_dot(second, second),
    )
    determinant = g00 * g11 - g01 * g01
    if determinant == 0:
        return None
    patch_origin = rational_vector(np.asarray(patch.origin))
    delta = tuple(origin[index] - patch_origin[index] for index in range(3))
    values = []
    for vector in (delta, direction):
        rhs0, rhs1 = exact_dot(first, vector), exact_dot(second, vector)
        values.append(
            (
                (g11 * rhs0 - g01 * rhs1) / determinant,
                (g00 * rhs1 - g01 * rhs0) / determinant,
            )
        )
    return (values[0][0], values[0][1]), (values[1][0], values[1][1])


def _plane_uv_affine(
    patch: PlanePatch, origin: tuple[Fraction, ...], direction: tuple[Fraction, ...], /
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]] | None:
    values = _plane_uv_affine_exact(patch, origin, direction)
    if values is None or any(
        not isinstance(value, Fraction) for pair in values for value in pair
    ):
        return None
    return cast(tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]], values)


type _AngularSegment = tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _enlarge_trimmed_angular_chart(
    prepared: KrawczykEvaluator,
    chart_axis: int,
    free: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    desired: np.ndarray,
    witness: KrawczykResult,
    /,
) -> tuple[np.ndarray, np.ndarray, KrawczykResult] | None:
    """Reprove inclusion around the interval image of a contracting chart."""
    # At a stationary coordinate an O(h²) true range can have O(h) interval
    # dependency width. Enlarging around the image avoids spurious slivers.
    image_lower = np.minimum(lower[free], witness.lower[0])
    image_upper = np.maximum(upper[free], witness.upper[0])
    margin = np.maximum(desired, 0.25 * (image_upper - image_lower))
    enlarged_lower, enlarged_upper = lower.copy(), upper.copy()
    enlarged_lower[free] = np.nextafter(image_lower - margin, -np.inf)
    enlarged_upper[free] = np.nextafter(image_upper + margin, np.inf)
    if not np.all(np.isfinite(enlarged_lower)) or not np.all(np.isfinite(enlarged_upper)):
        return None
    enlarged = krawczyk(
        prepared, enlarged_lower[None], enlarged_upper[None], parameter_axis=chart_axis
    )
    return (
        (enlarged_lower, enlarged_upper, enlarged)
        if bool(enlarged.certified[0])
        else None
    )


def _attach_angular_branch_nodes(
    first: SurfaceRegion,
    second: SurfaceRegion,
    pair: SurfacePairSystem,
    segments: list[_AngularSegment],
    chart_axis: int,
    policy: ParametricIntersectionPolicy,
    point_at: Callable[[float], np.ndarray],
    closed: bool,
    start_kind: IntersectionEndpointKind,
    end_kind: IntersectionEndpointKind,
    end_nodes: tuple[tuple[int, float], tuple[int, float]] | None,
    interior_nodes: tuple[tuple[float, int, float], ...],
    seam: tuple[float, float] | None,
    end_node_radius: float,
    /,
) -> IntersectionCurve | None:
    """Isolate each shared node and bind chart ends through their exact deck."""
    # One node per chart boundary; the seam crossing's two chart ends share it.
    node_angles = [segments[0][0]] + [segment[1] for segment in segments]
    if seam is not None:
        seam_node = next(
            index for index, angle in enumerate(node_angles) if angle == seam[1]
        )
        node_angles[seam_node] = seam[0]
    fixed = {angle: (axis, value) for angle, axis, value in interior_nodes}
    if sum(angle in fixed for angle in node_angles[1:-1]) != len(fixed):
        return None
    node_axes = np.full((len(node_angles),), chart_axis, dtype=np.int32)
    node_values = np.asarray(node_angles, dtype=np.float64)
    node_boxes = []
    for index, angle in enumerate(node_angles):
        node_axis, node_value = chart_axis, angle
        if end_nodes is not None and index in (0, len(node_angles) - 1):
            node_axis, node_value = end_nodes[0 if index == 0 else 1]
        elif 0 < index < len(node_angles) - 1 and angle in fixed:
            node_axis, node_value = fixed[angle]
        node_axes[index], node_values[index] = node_axis, node_value
        isolated = _surface_branch_node_box(
            pair,
            point_at(angle),
            node_axis,
            node_value,
            policy,
            minimum_radius=end_node_radius if node_axis != chart_axis else 0.0,
        )
        if isolated is None:
            return None
        node_boxes.append(isolated)
    node_shifts = np.zeros((len(node_angles), 2, 4), dtype=np.int32)
    if seam is not None or interior_nodes:
        patches = first.patch, second.patch
        for index, (lower, upper) in enumerate(node_boxes):
            for direction, point in (
                (0, segments[index - 1][3] if index > 0 else None),
                (1, segments[index][2] if index < len(segments) else None),
            ):
                if point is None:
                    continue
                shifts = _periodic_endpoint_deck_shift(point, lower, upper, patches)
                if shifts is None:
                    return None
                node_shifts[index, direction] = shifts
    try:
        return IntersectionCurve(
            first,
            second,
            chart_axes=np.full((len(segments),), chart_axis, dtype=np.int32),
            chart_start=np.stack([segment[2] for segment in segments]),
            chart_end=np.stack([segment[3] for segment in segments]),
            chart_lower=np.stack([segment[4] for segment in segments]),
            chart_upper=np.stack([segment[5] for segment in segments]),
            node_axes=node_axes,
            node_values=node_values,
            node_lower=np.stack([bounds[0] for bounds in node_boxes]),
            node_upper=np.stack([bounds[1] for bounds in node_boxes]),
            node_period_shifts=node_shifts,
            closed=closed,
            start_kind=start_kind,
            end_kind=end_kind,
        )
    except ValueError:
        return None


def _angular_surface_branch(
    first: SurfaceRegion,
    second: SurfaceRegion,
    chart_axis: int,
    theta_lower: float,
    theta_upper: float,
    policy: ParametricIntersectionPolicy,
    point_at: Callable[[float], np.ndarray],
    box_for: Callable[[float, float], tuple[np.ndarray, np.ndarray]],
    /,
    *,
    closed: bool = True,
    start_kind: IntersectionEndpointKind = "closed",
    end_kind: IntersectionEndpointKind = "closed",
    end_nodes: tuple[tuple[int, float], tuple[int, float]] | None = None,
    interior_nodes: tuple[tuple[float, int, float], ...] = (),
    seam: tuple[float, float] | None = None,
    sided_point_at: Callable[[float, int], np.ndarray] | None = None,
    end_node_radius: float = 0.0,
) -> IntersectionCurve | None:
    """Build an angular source branch with certified chart and node roots.

    ``end_nodes`` fixes the first and last node on another source coordinate
    (the trim edge a boundary branch ends on) instead of the angle. Chart boxes
    of such a branch may then reach past the trimmed region near its ends: the
    branch itself stays inside, and each box only isolates the branch graph.

    ``seam`` is the angle window ``(lower, upper)`` of a branch that runs from
    ``theta_lower`` up to the window's upper end and on from its lower end to
    ``theta_upper``. The crossing is one node fixing the angle at the exact
    lower window value; the charts before it see it through one exact deck.

    Each ``interior_nodes`` entry ``(angle, axis, value)`` splits the branch at
    ``angle`` with a node fixing source coordinate ``axis`` at the exact
    ``value`` instead of the angle: a tangent touch of a trim edge, or the
    crossing of the other surface's periodic seam.

    ``sided_point_at(angle, side)`` evaluates a chart start (``side = 1``) or
    end (``side = -1``) when a node there separates two source sheets.

    ``end_node_radius`` is a relative lower bound on the isolation boxes of
    nodes fixed off the chart angle, so a trim crossing whose root is enclosed
    from its own edge still lies inside the node it is identified with.
    """
    from ._intersection_curve import _PreparedPair

    pair = SurfacePairSystem(first.patch, second.patch)

    def endpoint(angle: float, side: int, /) -> np.ndarray:
        return point_at(angle) if sided_point_at is None else sided_point_at(angle, side)

    prepared = _PreparedPair(pair)
    region_lower = np.concatenate(
        (np.asarray(first.parameter_box[0]), np.asarray(second.parameter_box[0]))
    )
    region_upper = np.concatenate(
        (np.asarray(first.parameter_box[1]), np.asarray(second.parameter_box[1]))
    )
    free = np.asarray([axis for axis in range(4) if axis != chart_axis], dtype=np.int64)
    pieces = (
        ((theta_lower, theta_upper),)
        if seam is None
        else ((theta_lower, seam[1]), (seam[0], theta_upper))
    )
    resolution = policy.relative_resolution * max(
        1.0, sum(upper - lower for lower, upper in pieces)
    )
    trimmed = end_nodes is not None

    def subdivide(
        piece_lower: float, piece_upper: float, /
    ) -> list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None:
        fixed_angles = {
            angle for angle, _, _ in interior_nodes if piece_lower < angle < piece_upper
        }
        # A regular breakpoint next to a fixed node would leave a sliver chart
        # whose endpoint, not the node, would claim the node's root.
        clearance = 2.0**-20 * (piece_upper - piece_lower)
        breakpoints = sorted(
            {
                value
                for value in (
                    piece_lower + (piece_upper - piece_lower) * index / 4.0
                    for index in range(5)
                )
                if value in (piece_lower, piece_upper)
                or all(abs(value - angle) > clearance for angle in fixed_angles)
            }
            | fixed_angles
        )
        pending = [
            (breakpoints[index], breakpoints[index + 1])
            for index in range(len(breakpoints) - 1)
        ]
        found = []
        while pending:
            lower_angle, upper_angle = pending.pop()
            lower, upper = box_for(lower_angle, upper_angle)
            if (
                lower[chart_axis] < region_lower[chart_axis]
                or upper[chart_axis] > region_upper[chart_axis]
            ):
                return None
            if not trimmed and (
                np.any(lower[free] < region_lower[free])
                or np.any(upper[free] > region_upper[free])
            ):
                return None
            desired = np.maximum(
                0.25 * (upper[free] - lower[free]),
                128.0
                * np.finfo(np.float64).eps
                * (1.0 + np.maximum(np.abs(lower[free]), np.abs(upper[free]))),
            )
            room = np.minimum(
                lower[free] - region_lower[free],
                region_upper[free] - upper[free],
            )
            padding = desired if trimmed else np.minimum(desired, 0.5 * room)
            lower[free] -= padding
            upper[free] += padding
            witness = krawczyk(
                prepared,
                lower[None],
                upper[None],
                parameter_axis=chart_axis,
            )
            if (
                trimmed
                and not bool(witness.certified[0])
                and not bool(witness.excluded[0])
                and float(witness.contraction[0]) < 1.0
            ):
                enlarged = _enlarge_trimmed_angular_chart(
                    prepared, chart_axis, free, lower, upper, desired, witness
                )
                if enlarged is not None:
                    lower, upper, witness = enlarged
            if bool(witness.certified[0]):
                found.append(
                    (
                        lower_angle,
                        upper_angle,
                        endpoint(lower_angle, 1),
                        endpoint(upper_angle, -1),
                        lower,
                        upper,
                    )
                )
                continue
            middle = lower_angle + 0.5 * (upper_angle - lower_angle)
            if (
                upper_angle - lower_angle <= resolution
                or not lower_angle < middle < upper_angle
            ):
                return None
            pending.append((middle, upper_angle))
            pending.append((lower_angle, middle))
        found.sort(key=lambda segment: segment[0])
        return found

    segments: list[
        tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for piece_lower, piece_upper in pieces:
        piece_segments = subdivide(piece_lower, piece_upper)
        if piece_segments is None:
            return None
        segments.extend(piece_segments)

    return _attach_angular_branch_nodes(
        first,
        second,
        pair,
        segments,
        chart_axis,
        policy,
        point_at,
        closed,
        start_kind,
        end_kind,
        end_nodes,
        interior_nodes,
        seam,
        end_node_radius,
    )


def _exact_dot(
    first: Sequence[ExactScalar], second: Sequence[ExactScalar], /
) -> ExactScalar:
    return sum(
        (left * right for left, right in zip(first, second, strict=True)), Fraction(0)
    )


def _plane_chart_coordinates(
    plane: PlanePatch, vector: Sequence[ExactScalar], /, *, point: bool
) -> tuple[ExactScalar, ExactScalar] | None:
    first_axis = rational_vector(np.asarray(plane.first_axis))
    second_axis = rational_vector(np.asarray(plane.second_axis))
    origin = rational_vector(np.asarray(plane.origin))
    g00 = rational_dot(first_axis, first_axis)
    g01 = rational_dot(first_axis, second_axis)
    g11 = rational_dot(second_axis, second_axis)
    determinant = g00 * g11 - g01 * g01
    if determinant == 0:
        return None
    delta = (
        tuple(vector[index] - origin[index] for index in range(3)) if point else vector
    )
    rhs0, rhs1 = _exact_dot(first_axis, delta), _exact_dot(second_axis, delta)
    return (
        (g11 * rhs0 - g01 * rhs1) / determinant,
        (g00 * rhs1 - g01 * rhs0) / determinant,
    )


def _revolution_cylinder_view(
    region: SurfaceRegion, /
) -> tuple[SurfaceRegion, Fraction] | None:
    from .._rational import fraction_down, fraction_up
    from ._patches import ExactLineCurve, LineCurve, RevolutionSurface

    patch = region.patch
    if isinstance(patch, CylinderPatch):
        if _straight_revolution(patch) is None:
            return None
        return region, Fraction(1)
    if not isinstance(patch, RevolutionSurface):
        return None
    if isinstance(patch.curve, LineCurve):
        profile_origin = patch.curve.origin_exact
        profile_direction = patch.curve.direction_exact
    elif isinstance(patch.curve, ExactLineCurve):
        profile_origin = patch.curve.first_exact
        profile_direction = tuple(
            last - first
            for first, last in zip(
                patch.curve.first_exact, patch.curve.last_exact, strict=True
            )
        )
    else:
        return None
    if (
        len(profile_origin) != 3
        or len(profile_direction) != 3
        or any(
            not isinstance(value, Fraction)
            for value in (*profile_origin, *profile_direction)
        )
    ):
        return None
    profile_origin = cast(tuple[Fraction, ...], profile_origin)
    profile_direction = cast(tuple[Fraction, ...], profile_direction)
    axis_origin_values = rational_vector(np.asarray(patch.axis_origin))
    axis_values = rational_vector(np.asarray(patch.axis_direction))
    if any(
        not isinstance(value, Fraction) for value in (*axis_origin_values, *axis_values)
    ):
        return None
    axis_origin = axis_origin_values
    axis = axis_values

    def dot(first: tuple[Fraction, ...], second: tuple[Fraction, ...], /) -> Fraction:
        return sum((a * b for a, b in zip(first, second, strict=True)), Fraction(0))

    if dot(axis, axis) != 1:
        return None
    relative = tuple(profile_origin[index] - axis_origin[index] for index in range(3))
    axial_origin = dot(relative, axis)
    radial = tuple(relative[index] - axial_origin * axis[index] for index in range(3))
    axial_direction = dot(profile_direction, axis)
    radial_direction = tuple(
        profile_direction[index] - axial_direction * axis[index] for index in range(3)
    )
    if any(radial_direction) or axial_direction == 0:
        return None
    radius_squared = dot(radial, radial)
    if radius_squared <= 0:
        return None
    numerator_root = math.isqrt(radius_squared.numerator)
    denominator_root = math.isqrt(radius_squared.denominator)
    if (
        numerator_root * numerator_root != radius_squared.numerator
        or denominator_root * denominator_root != radius_squared.denominator
    ):
        return None
    radius = Fraction(numerator_root, denominator_root)
    first_axis = tuple(value / radius for value in radial)
    second_axis = (
        axis[1] * first_axis[2] - axis[2] * first_axis[1],
        axis[2] * first_axis[0] - axis[0] * first_axis[2],
        axis[0] * first_axis[1] - axis[1] * first_axis[0],
    )
    cylinder_origin = tuple(
        axis_origin[index] + axial_origin * axis[index] for index in range(3)
    )
    cylinder = CylinderPatch(
        np.asarray(tuple(float(value) for value in cylinder_origin)),
        np.asarray(tuple(float(value) for value in first_axis)),
        np.asarray(tuple(float(value) for value in second_axis)),
        np.asarray(tuple(float(value) for value in axis)),
        float(radius),
        origin_exact=cylinder_origin,
        first_axis_exact=first_axis,
        second_axis_exact=second_axis,
        axis_exact=axis,
        radius_exact=radius,
    )
    source_box = np.asarray(region.parameter_box, dtype=np.float64)
    source_profile_lower = Fraction.from_float(float(source_box[0, 1]))
    source_profile_upper = Fraction.from_float(float(source_box[1, 1]))
    heights = (
        axial_direction * source_profile_lower,
        axial_direction * source_profile_upper,
    )
    lower_height, upper_height = min(heights), max(heights)
    lower_numeric = fraction_down(lower_height)
    upper_numeric = fraction_up(upper_height)
    if (
        not np.isfinite(lower_numeric)
        or not np.isfinite(upper_numeric)
        or not (lower_numeric < upper_numeric)
    ):
        return None
    cylinder_region = SurfaceRegion(
        cylinder,
        np.asarray(
            (
                (source_box[0, 0], lower_numeric),
                (source_box[1, 0], upper_numeric),
            ),
            dtype=np.float64,
        ),
    )
    return cylinder_region, axial_direction


def _placed_surface_result(
    result: SurfaceIntersectionResult,
    first: object,
    second: object,
    /,
) -> SurfaceIntersectionResult:
    from ._exact import gram_deviation_bound, square_root_interval
    from ._placed import PlacedSurface

    if not isinstance(first, PlacedSurface) or not isinstance(second, PlacedSurface):
        raise TypeError("_placed_surface_result requires two PlacedSurface patches.")
    rotation = np.asarray(first.rotation, dtype=np.float64)
    translation = np.asarray(first.translation, dtype=np.float64)
    rotation_exact = tuple(rational_vector(row) for row in rotation)
    translation_exact = rational_vector(translation)
    gram_error = Fraction.from_float(gram_deviation_bound(rotation))
    deviation_scale = square_root_interval(Fraction(1) + gram_error)[1]
    curves = []
    for curve in result.curves:
        placed_first = SurfaceRegion(
            PlacedSurface(curve.first.patch, rotation, translation),
            curve.first.parameter_box,
        )
        placed_second = SurfaceRegion(
            PlacedSurface(curve.second.patch, rotation, translation),
            curve.second.parameter_box,
        )
        curves.append(
            IntersectionCurve(
                placed_first,
                placed_second,
                chart_axes=curve.chart_axes,
                chart_start=curve.chart_start,
                chart_end=curve.chart_end,
                chart_lower=curve.chart_lower,
                chart_upper=curve.chart_upper,
                node_axes=curve.node_axes,
                node_values=curve.node_values,
                node_lower=curve.node_lower,
                node_upper=curve.node_upper,
                node_period_shifts=curve.node_period_shifts,
                closed=curve.closed,
                start_kind=curve.start_kind,
                end_kind=curve.end_kind,
            )
        )
    points = []
    for event in result.points:
        source_point = np.asarray(event.point, dtype=np.float64)
        point = binary64_matmul(source_point, rotation.T) + translation
        exact = (
            None
            if event.point_exact is None
            else tuple(
                translation_exact[i]
                + sum(
                    (rotation_exact[i][j] * event.point_exact[j] for j in range(3)),
                    Fraction(0),
                )
                for i in range(3)
            )
        )
        points.append(
            ParametricIntersectionPoint(
                kind=event.kind,
                certificate=event.certificate,
                parameters=event.parameters,
                parameter_lower=event.parameter_lower,
                parameter_upper=event.parameter_upper,
                point=point,
                point_exact=exact,
                gap_bound=deviation_scale * event.gap_bound,
                condition_estimate=event.condition_estimate,
                branch_count=event.branch_count,
                root_id=canonical_fingerprint(
                    {
                        "kind": "placed-intersection-root",
                        "source_root": event.root_id,
                        "rotation": array_tree_fingerprint(first.rotation),
                        "translation": array_tree_fingerprint(first.translation),
                    }
                ),
            )
        )
    return SurfaceIntersectionResult(
        curves=curves,
        points=points,
        coincident=result.coincident,
        unresolved=result.unresolved,
    )


def _is_continuation_refusal(result: SurfaceIntersectionResult, /) -> bool:
    return (
        not result.complete
        and not result.curves
        and not result.points
        and not result.coincident
        and bool(result.unresolved)
        and all(region.reason == "continuation" for region in result.unresolved)
    )


def _try_native_surface_intersection(
    first: SurfaceRegion,
    second: SurfaceRegion,
    policy: ParametricIntersectionPolicy,
    /,
) -> SurfaceIntersectionResult | None:
    from ..._meshcore import meshcore_available

    if not meshcore_available():
        return None
    from ._native_ssi import intersect_surfaces_native

    return intersect_surfaces_native(first, second, policy=policy)


def intersect_surface_regions(
    first: SurfaceRegion,
    second: SurfaceRegion,
    /,
    *,
    policy: ParametricIntersectionPolicy | None = None,
) -> SurfaceIntersectionResult:
    if not isinstance(first, SurfaceRegion) or not isinstance(second, SurfaceRegion):
        raise TypeError("intersect_surface_regions requires two SurfaceRegion values.")
    selected = ParametricIntersectionPolicy() if policy is None else policy
    from ._placed import PlacedSurface, same_source_pose

    if isinstance(first.patch, PlacedSurface) and isinstance(second.patch, PlacedSurface):
        if not same_source_pose(first.patch, second.patch):
            native = _try_native_surface_intersection(first, second, selected)
            if native is not None:
                return native
            return _unresolved_surface(first, second, "continuation")
        source_result = intersect_surface_regions(
            SurfaceRegion(first.patch.definition, first.parameter_box),
            SurfaceRegion(second.patch.definition, second.parameter_box),
            policy=selected,
        )
        return _placed_surface_result(source_result, first.patch, second.patch)
    if isinstance(first.patch, PlacedSurface) or isinstance(second.patch, PlacedSurface):
        native = _try_native_surface_intersection(first, second, selected)
        if native is not None:
            return native
        return _unresolved_surface(first, second, "continuation")
    from ._intersection_cylinder_cylinder import (
        _coaxial_radial_separation,
        _orthogonal_cylinder_intersection,
        _parallel_cylinder_separation,
        _revolution_cylinder_intersection,
        _sphere_sphere_contact,
    )
    from ._intersection_quadric_plane import (
        _coincident_planes,
        _horizontal_torus_plane_circles,
        _parallel_plane_sphere_circle,
        _plane_cylinder_angular_branch,
        _plane_plane_intersection,
        _plane_sphere_contact,
    )
    from ._intersection_revolution import (
        _coaxial_revolution_line_intersection,
        _revolution_plane_axial_sections,
        _revolution_plane_conic_circles,
        _revolution_plane_generator_lines,
        _revolution_plane_line_circle,
        _ruled_plane_cap_section,
    )

    if _coaxial_radial_separation(first.patch, second.patch):
        return SurfaceIntersectionResult()
    if isinstance(first.patch, PlanePatch) and isinstance(second.patch, PlanePatch):
        coincident = _coincident_planes(first, second)
        if coincident is False:
            return SurfaceIntersectionResult()
        if coincident is not None:
            return SurfaceIntersectionResult(coincident=(coincident,))
    if isinstance(first.patch, PlanePatch) and isinstance(second.patch, PlanePatch):
        planar = _plane_plane_intersection(first, second, selected)
        if planar is not None:
            return planar
    revolution_plane = _revolution_plane_conic_circles(first, second, selected)
    if revolution_plane is not None:
        return revolution_plane
    revolution_line_plane = _revolution_plane_line_circle(first, second, selected)
    if revolution_line_plane is not None:
        return revolution_line_plane
    generator_lines = _revolution_plane_generator_lines(first, second, selected)
    if generator_lines is not None:
        return generator_lines
    axial_sections = _revolution_plane_axial_sections(first, second, selected)
    if axial_sections is not None:
        return axial_sections
    parallel_cylinders = _parallel_cylinder_separation(first, second, selected)
    if parallel_cylinders is not None:
        return parallel_cylinders
    from ._quadric_tracing import trace_revolution_quadric_pair

    revolution_cylinders = _revolution_cylinder_intersection(first, second, selected)
    if revolution_cylinders is not None:
        if revolution_cylinders.complete:
            return revolution_cylinders
        # A partially trimmed pair is traced over a revolution angle instead.
        traced = trace_revolution_quadric_pair(first, second, selected)
        if traced is not None and traced.complete:
            return traced
        if _is_continuation_refusal(revolution_cylinders):
            native = _try_native_surface_intersection(first, second, selected)
            if native is not None:
                return native
        return revolution_cylinders
    revolutions = _coaxial_revolution_line_intersection(first, second, selected)
    if revolutions is not None:
        return revolutions
    tangent = _sphere_sphere_contact(first, second, selected)
    if tangent is not None:
        return SurfaceIntersectionResult(points=(tangent,))
    plane_contact = _plane_sphere_contact(first, second, selected)
    if plane_contact is not None:
        return SurfaceIntersectionResult(points=(plane_contact,))
    plane_circle = _parallel_plane_sphere_circle(first, second, selected)
    if plane_circle is not None:
        return plane_circle
    ruled_cap = _ruled_plane_cap_section(first, second, selected)
    if ruled_cap is not None:
        return ruled_cap
    plane_cylinder = _plane_cylinder_angular_branch(first, second, selected)
    if plane_cylinder is not None:
        return plane_cylinder
    torus_planes = _horizontal_torus_plane_circles(first, second, selected)
    if torus_planes is not None:
        return torus_planes
    cylinders = _orthogonal_cylinder_intersection(first, second, selected)
    if cylinders is not None:
        if _is_continuation_refusal(cylinders):
            native = _try_native_surface_intersection(first, second, selected)
            if native is not None:
                return native
        return cylinders
    traced = trace_revolution_quadric_pair(first, second, selected)
    if traced is not None:
        if _is_continuation_refusal(traced):
            native = _try_native_surface_intersection(first, second, selected)
            if native is not None:
                return native
        return traced
    from ._tspline import TSplineSurfacePatch

    if isinstance(first.patch, TSplineSurfacePatch) or isinstance(
        second.patch, TSplineSurfacePatch
    ):
        from ._tspline_intersection import intersect_tspline_surface_regions

        tspline = intersect_tspline_surface_regions(
            first,
            second,
            policy=selected,
        )
        if tspline is not None:
            return tspline
    try:
        first_box = np.asarray(
            first.patch.bounding_box(first.parameter_box), dtype=np.float64
        )
        second_box = np.asarray(
            second.patch.bounding_box(second.parameter_box), dtype=np.float64
        )
    except NotImplementedError:
        pass
    else:
        if (
            first_box.shape == (2, 3)
            and second_box.shape == (2, 3)
            and np.all(np.isfinite(first_box))
            and np.all(np.isfinite(second_box))
            and np.any((first_box[1] < second_box[0]) | (second_box[1] < first_box[0]))
        ):
            return SurfaceIntersectionResult()
    native = _try_native_surface_intersection(first, second, selected)
    if native is not None:
        return native
    return _unresolved_surface(first, second)


_SUBMODULE_EXPORTS: dict[str, str] = {
    "PlaneCylinderConicSection": "._intersection_quadric_plane",
    "_PlaneCylinderAngularData": "._intersection_quadric_plane",
    "_coincident_planes": "._intersection_quadric_plane",
    "_horizontal_torus_plane_circles": "._intersection_quadric_plane",
    "_parallel_plane_sphere_circle": "._intersection_quadric_plane",
    "_plane_cylinder_angular_branch": "._intersection_quadric_plane",
    "_plane_cylinder_harmonic_interval": "._intersection_quadric_plane",
    "_plane_plane_intersection": "._intersection_quadric_plane",
    "_plane_sphere_contact": "._intersection_quadric_plane",
    "_prepare_plane_cylinder_angular_data": "._intersection_quadric_plane",
    "exact_plane_cylinder_conic_section": "._intersection_quadric_plane",
    "_coaxial_radial_separation": "._intersection_cylinder_cylinder",
    "_cylinder_chart_point": "._intersection_cylinder_cylinder",
    "_exact_contact_point": "._intersection_cylinder_cylinder",
    "_exact_cylinder_axis": "._intersection_cylinder_cylinder",
    "_orthogonal_cylinder_branch": "._intersection_cylinder_cylinder",
    "_orthogonal_cylinder_family_intersection": "._intersection_cylinder_cylinder",
    "_orthogonal_cylinder_intersection": "._intersection_cylinder_cylinder",
    "_orthogonal_equal_cylinder_singular": "._intersection_cylinder_cylinder",
    "_parallel_cylinder_separation": "._intersection_cylinder_cylinder",
    "_region_periodic_angle": "._intersection_cylinder_cylinder",
    "_revolution_cylinder_intersection": "._intersection_cylinder_cylinder",
    "_sphere_sphere_contact": "._intersection_cylinder_cylinder",
    "_swap_intersection_curve_order": "._intersection_cylinder_cylinder",
    "_IsolineArc": "._intersection_revolution",
    "_coaxial_revolution_line_intersection": "._intersection_revolution",
    "_edge_tangency": "._intersection_revolution",
    "_exact_harmonic_range": "._intersection_revolution",
    "_generator_on_chart_edge": "._intersection_revolution",
    "_isoline_rectangle_arcs": "._intersection_revolution",
    "_revolution_plane_axial_sections": "._intersection_revolution",
    "_revolution_plane_conic_circles": "._intersection_revolution",
    "_revolution_plane_generator_lines": "._intersection_revolution",
    "_revolution_plane_isoline": "._intersection_revolution",
    "_revolution_plane_line_circle": "._intersection_revolution",
    "_ruled_plane_cap_section": "._intersection_revolution",
}


def __getattr__(name: str) -> Any:
    owner = _SUBMODULE_EXPORTS.get(name)
    if owner is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(owner, __package__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SUBMODULE_EXPORTS))


if TYPE_CHECKING:
    from ._boolean_core import AffinePCurve, PeriodicPCurve
    from ._intersection_cylinder_cylinder import (
        _coaxial_radial_separation as _coaxial_radial_separation,
        _cylinder_chart_point as _cylinder_chart_point,
        _exact_contact_point as _exact_contact_point,
        _exact_cylinder_axis as _exact_cylinder_axis,
        _orthogonal_cylinder_branch as _orthogonal_cylinder_branch,
        _orthogonal_cylinder_family_intersection as _orthogonal_cylinder_family_intersection,
        _orthogonal_cylinder_intersection as _orthogonal_cylinder_intersection,
        _orthogonal_equal_cylinder_singular as _orthogonal_equal_cylinder_singular,
        _parallel_cylinder_separation as _parallel_cylinder_separation,
        _region_periodic_angle as _region_periodic_angle,
        _revolution_cylinder_intersection as _revolution_cylinder_intersection,
        _sphere_sphere_contact as _sphere_sphere_contact,
        _swap_intersection_curve_order as _swap_intersection_curve_order,
    )
    from ._intersection_quadric_plane import (
        _coincident_planes as _coincident_planes,
        _horizontal_torus_plane_circles as _horizontal_torus_plane_circles,
        _parallel_plane_sphere_circle as _parallel_plane_sphere_circle,
        _plane_cylinder_angular_branch as _plane_cylinder_angular_branch,
        _plane_cylinder_harmonic_interval as _plane_cylinder_harmonic_interval,
        _plane_plane_intersection as _plane_plane_intersection,
        _plane_sphere_contact as _plane_sphere_contact,
        _PlaneCylinderAngularData as _PlaneCylinderAngularData,
        _prepare_plane_cylinder_angular_data as _prepare_plane_cylinder_angular_data,
        exact_plane_cylinder_conic_section as exact_plane_cylinder_conic_section,
        PlaneCylinderConicSection as PlaneCylinderConicSection,
    )
    from ._intersection_revolution import (
        _coaxial_revolution_line_intersection as _coaxial_revolution_line_intersection,
        _edge_tangency as _edge_tangency,
        _exact_harmonic_range as _exact_harmonic_range,
        _generator_on_chart_edge as _generator_on_chart_edge,
        _isoline_rectangle_arcs as _isoline_rectangle_arcs,
        _IsolineArc as _IsolineArc,
        _revolution_plane_axial_sections as _revolution_plane_axial_sections,
        _revolution_plane_conic_circles as _revolution_plane_conic_circles,
        _revolution_plane_generator_lines as _revolution_plane_generator_lines,
        _revolution_plane_isoline as _revolution_plane_isoline,
        _revolution_plane_line_circle as _revolution_plane_line_circle,
        _ruled_plane_cap_section as _ruled_plane_cap_section,
    )


__all__ = [
    "BranchRootEndpoint",
    "CoincidentParameterRegion",
    "ConicParameterEndpoint",
    "ConicRootLineEndpointWitness",
    "CurveIntersectionResult",
    "CurveRange",
    "CurveSurfaceIntersectionRoot",
    "IntersectionCurvePointRoot",
    "NativePeriodEndpoint",
    "ParametricIntersectionKind",
    "ParametricIntersectionPoint",
    "ParametricIntersectionPolicy",
    "PlaneCylinderConicSection",
    "RootEndpoint",
    "SurfaceIntersectionResult",
    "TrimIntersectionRoot",
    "TrimRootEndpoint",
    "TripleSurfaceIntersectionRoot",
    "UnresolvedParameterRegion",
    "endpoint_root_payload",
    "exact_plane_cylinder_conic_section",
    "intersect_curve_ranges",
    "intersect_curve_region",
    "intersect_surface_regions",
    "intersect_trim_curves",
]
