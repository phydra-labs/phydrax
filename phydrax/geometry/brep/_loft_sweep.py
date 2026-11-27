#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified multi-section loft, Gordon surface, and guide-rail sweep constructors."""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import acos, asin, atan2, comb, cos, factorial, isfinite, pi, sin, sqrt
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._interpolation import RationalBSplineCurveSpan, RationalBSplineSurfaceSpan
from ..._physical import SpatialCoordinateContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_finite_float
from ...discretization._exact_algebraic_geometry import (
    coefficient_interval,
    ExactScalar,
)
from ...typing import checked, ConvertibleToArray, parse
from .._interval_enclosure import (
    interval_add,
    interval_multiply,
    interval_subtract,
)
from .._rational import (
    binary64_dot,
    binary64_norm,
    fraction_down,
    fraction_up,
    rational_cross,
)
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
)
from ._constructors import (
    _Builder,
    _segment_curve,
    assemble_brep_model,
    BRepTessellationPolicy,
    PlanarProfile,
    ProfileLoop,
    ProfilePlane,
)
from ._exact import square_root_interval
from ._intersection_curve import SurfaceRegion
from ._model import BRepModel
from ._patches import (
    AbstractCurve,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
)
from ._spline_face_gap import rational_spline_face_gap_squared


LoftParameterization: TypeAlias = Literal["chord", "centripetal", "uniform"]
LoftContinuity: TypeAlias = Literal["C0", "G1", "G2"]
SweepFrameMode: TypeAlias = Literal[
    "frenet", "rotation_minimizing", "fixed_direction", "guide_normal"
]
SweepCornerMode: TypeAlias = Literal["miter", "round"]
LoftSweepStatus: TypeAlias = Literal["certified", "unsupported", "unresolved"]
LoftSweepRefusalEvidenceStatus: TypeAlias = Literal["refused", "unresolved"]

type SectionInput = PlanarProfile | ProfileLoop | AbstractCurve | ConvertibleToArray
type SpineSegmentInput = AbstractCurve | tuple[AbstractCurve, float, float]
type _IntervalScalar = tuple[float, float]
type _IntervalVec3 = tuple[np.ndarray, np.ndarray]

_EXACT_LOFT_POLICY_ID = canonical_fingerprint({"kind": "exact-native-loft"})
_EXACT_SWEEP_POLICY_ID = canonical_fingerprint({"kind": "exact-native-sweep"})
_KNOT_DENOMINATOR_LIMIT = 10**6
_SEAM_CLOSURE_TOL = 1.0e-10
_TWO_PI = 2.0 * pi
_HALF_PI = 0.5 * pi
_ZERO = Fraction(0)
_ONE = Fraction(1)


class _CollocationError(ValueError):
    """Internal fail-closed signal when spline collocation is singular or invalid."""


class _SweepCornerError(ValueError):
    """Internal fail-closed signal for degenerate sweep corner transitions."""


# ---------------------------------------------------------------------------
# Public specification and result contracts


def _finite_real_float(value: float, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")
    scalar = float(value)
    if not isfinite(scalar):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return scalar


def _nonnegative_finite_float(value: float, name: str, /) -> float:
    scalar = _finite_real_float(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative; got {value!r}.")
    return scalar


def _validate_optional_tangent(value: ArrayLike | None, name: str, /) -> Array | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.ndim not in (1, 2) or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (num_points, 3).")
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite and nonempty.")
    norms = np.linalg.norm(array, axis=-1)
    if bool(np.any(norms <= 0.0)):
        raise ValueError(f"{name} vectors must be nonzero.")
    return jnp.asarray(array, dtype=jnp.float64)


def _validate_optional_direction(value: ArrayLike | None, name: str, /) -> Array | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 3D vector.")
    if float(binary64_norm(array)) <= 0.0:
        raise ValueError(f"{name} must be nonzero.")
    return jnp.asarray(array, dtype=jnp.float64)


@final
class BRepLoftSpec(StrictModule, NonTrainableState):
    """Specification for multi-section loft and Gordon surface synthesis."""

    parameterization: LoftParameterization = eqx.field(static=True)
    ruled: bool = eqx.field(static=True)
    closed: bool = eqx.field(static=True)
    align_seams: bool = eqx.field(static=True)
    start_continuity: LoftContinuity = eqx.field(static=True)
    end_continuity: LoftContinuity = eqx.field(static=True)
    start_tangent: Array | None
    end_tangent: Array | None
    approximation: CertifiedApproximationPolicy | None = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        parameterization: LoftParameterization = "centripetal",
        ruled: bool = False,
        closed: bool = False,
        align_seams: bool = True,
        start_continuity: LoftContinuity = "C0",
        end_continuity: LoftContinuity = "C0",
        start_tangent: ArrayLike | None = None,
        end_tangent: ArrayLike | None = None,
        approximation: CertifiedApproximationPolicy | None = None,
    ) -> None:
        parsed_param = parse(
            parameterization, LoftParameterization, "loft.parameterization"
        )
        parsed_start = parse(start_continuity, LoftContinuity, "loft.start_continuity")
        parsed_end = parse(end_continuity, LoftContinuity, "loft.end_continuity")
        for flag_name, flag_val in (
            ("ruled", ruled),
            ("closed", closed),
            ("align_seams", align_seams),
        ):
            if not isinstance(flag_val, bool):
                raise TypeError(f"loft.{flag_name} must be a boolean.")
        start_tan = _validate_optional_tangent(start_tangent, "loft.start_tangent")
        end_tan = _validate_optional_tangent(end_tangent, "loft.end_tangent")
        if ruled and (
            parsed_start != "C0"
            or parsed_end != "C0"
            or start_tan is not None
            or end_tan is not None
        ):
            raise ValueError(
                "loft.ruled=True cannot be combined with G1/G2 continuity or explicit end tangents."
            )
        if approximation is not None and not isinstance(
            approximation, CertifiedApproximationPolicy
        ):
            raise TypeError(
                "loft.approximation must be a CertifiedApproximationPolicy or None."
            )
        self.parameterization = parsed_param
        self.ruled = ruled
        self.closed = closed
        self.align_seams = align_seams
        self.start_continuity = parsed_start
        self.end_continuity = parsed_end
        self.start_tangent = start_tan
        self.end_tangent = end_tan
        self.approximation = approximation
        self.spec_id = canonical_fingerprint(
            {
                "kind": "brep-loft-spec",
                "parameterization": parsed_param,
                "ruled": ruled,
                "closed": closed,
                "align_seams": align_seams,
                "start_continuity": parsed_start,
                "end_continuity": parsed_end,
                "start_tangent": (
                    None if start_tan is None else array_tree_fingerprint(start_tan)
                ),
                "end_tangent": (
                    None if end_tan is None else array_tree_fingerprint(end_tan)
                ),
                "approximation": (
                    None if approximation is None else approximation.policy_id
                ),
            }
        )


@final
class BRepSweepSpec(StrictModule, NonTrainableState):
    """Specification for single-rail, bi-rail, and multi-segment profile sweep."""

    frame: SweepFrameMode = eqx.field(static=True)
    corner_mode: SweepCornerMode = eqx.field(static=True)
    fixed_direction: Array | None
    twist_radians: float = eqx.field(static=True)
    end_scale: float = eqx.field(static=True)
    capped: bool = eqx.field(static=True)
    approximation: CertifiedApproximationPolicy | None = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        frame: SweepFrameMode = "rotation_minimizing",
        corner_mode: SweepCornerMode = "miter",
        fixed_direction: ArrayLike | None = None,
        twist_radians: float = 0.0,
        end_scale: float = 1.0,
        capped: bool = True,
        approximation: CertifiedApproximationPolicy | None = None,
    ) -> None:
        parsed_frame = parse(frame, SweepFrameMode, "sweep.frame")
        parsed_corner = parse(corner_mode, SweepCornerMode, "sweep.corner_mode")
        direction = _validate_optional_direction(fixed_direction, "sweep.fixed_direction")
        if parsed_frame == "fixed_direction" and direction is None:
            raise ValueError(
                "sweep.fixed_direction is required when frame == 'fixed_direction'."
            )
        twist = _finite_real_float(twist_radians, "sweep.twist_radians")
        scale = positive_finite_float(end_scale, "sweep.end_scale")
        if not isinstance(capped, bool):
            raise TypeError("sweep.capped must be a boolean.")
        if approximation is not None and not isinstance(
            approximation, CertifiedApproximationPolicy
        ):
            raise TypeError(
                "sweep.approximation must be a CertifiedApproximationPolicy or None."
            )
        self.frame = parsed_frame
        self.corner_mode = parsed_corner
        self.fixed_direction = direction
        self.twist_radians = twist
        self.end_scale = scale
        self.capped = capped
        self.approximation = approximation
        self.spec_id = canonical_fingerprint(
            {
                "kind": "brep-sweep-spec",
                "frame": parsed_frame,
                "corner_mode": parsed_corner,
                "fixed_direction": (
                    None if direction is None else array_tree_fingerprint(direction)
                ),
                "twist_radians": twist,
                "end_scale": scale,
                "capped": capped,
                "approximation": (
                    None if approximation is None else approximation.policy_id
                ),
            }
        )


def _validate_result_args(
    *,
    kind: str,
    status: LoftSweepStatus,
    reason: str,
    model: BRepModel | None,
    surface_patches: tuple[BSplineSurfacePatch, ...],
    evidence: CertifiedApproximationEvidence | None,
    minimum_jacobian_lower_bound: float,
) -> tuple[LoftSweepStatus, tuple[BSplineSurfacePatch, ...], float, str]:
    parsed_status = parse(status, LoftSweepStatus, f"{kind}.status")
    if not isinstance(reason, str):
        raise TypeError(f"{kind}.reason must be a string.")
    if model is not None and not isinstance(model, BRepModel):
        raise TypeError(f"{kind}.model must be a BRepModel or None.")
    patches = tuple(surface_patches)
    if any(not isinstance(patch, BSplineSurfacePatch) for patch in patches):
        raise TypeError(
            f"{kind}.surface_patches must contain only BSplineSurfacePatch values."
        )
    if evidence is not None and not isinstance(evidence, CertifiedApproximationEvidence):
        raise TypeError(
            f"{kind}.evidence must be a CertifiedApproximationEvidence or None."
        )
    jac_lower = _nonnegative_finite_float(
        minimum_jacobian_lower_bound, f"{kind}.minimum_jacobian_lower_bound"
    )
    if parsed_status == "certified" and (model is None or not patches):
        raise ValueError(
            f"Certified {kind} requires a BRepModel and at least one surface patch."
        )
    result_id = canonical_fingerprint(
        {
            "kind": kind,
            "status": parsed_status,
            "reason": reason,
            "model_id": None if model is None else model.model_id,
            "surface_patches": tuple(patch.identity_payload() for patch in patches),
            "evidence_id": None if evidence is None else evidence.evidence_id,
            "minimum_jacobian_lower_bound": jac_lower,
        }
    )
    return parsed_status, patches, jac_lower, result_id


@final
class BRepLoftResult(StrictModule):
    """Result contract for multi-section loft and Gordon synthesis."""

    status: LoftSweepStatus = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    model: BRepModel | None
    surface_patches: tuple[BSplineSurfacePatch, ...]
    evidence: CertifiedApproximationEvidence | None = eqx.field(static=True)
    minimum_jacobian_lower_bound: float = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: LoftSweepStatus,
        reason: str = "",
        model: BRepModel | None = None,
        surface_patches: Sequence[BSplineSurfacePatch] = (),
        evidence: CertifiedApproximationEvidence | None = None,
        minimum_jacobian_lower_bound: float = 0.0,
    ) -> None:
        parsed_status, patches, jac_lower, result_id = _validate_result_args(
            kind="brep-loft-result",
            status=status,
            reason=reason,
            model=model,
            surface_patches=tuple(surface_patches),
            evidence=evidence,
            minimum_jacobian_lower_bound=minimum_jacobian_lower_bound,
        )
        self.status = parsed_status
        self.reason = reason
        self.model = model
        self.surface_patches = patches
        self.evidence = evidence
        self.minimum_jacobian_lower_bound = jac_lower
        self.result_id = result_id

    @property
    def regularity_certified(self) -> bool:
        if self.evidence is not None:
            return self.evidence.regularity_certified
        return self.status == "certified" and self.minimum_jacobian_lower_bound > 0.0


@final
class BRepSweepResult(StrictModule):
    """Result contract for single-rail, bi-rail, and multi-segment sweep."""

    status: LoftSweepStatus = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    model: BRepModel | None
    surface_patches: tuple[BSplineSurfacePatch, ...]
    evidence: CertifiedApproximationEvidence | None = eqx.field(static=True)
    minimum_jacobian_lower_bound: float = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: LoftSweepStatus,
        reason: str = "",
        model: BRepModel | None = None,
        surface_patches: Sequence[BSplineSurfacePatch] = (),
        evidence: CertifiedApproximationEvidence | None = None,
        minimum_jacobian_lower_bound: float = 0.0,
    ) -> None:
        parsed_status, patches, jac_lower, result_id = _validate_result_args(
            kind="brep-sweep-result",
            status=status,
            reason=reason,
            model=model,
            surface_patches=tuple(surface_patches),
            evidence=evidence,
            minimum_jacobian_lower_bound=minimum_jacobian_lower_bound,
        )
        self.status = parsed_status
        self.reason = reason
        self.model = model
        self.surface_patches = patches
        self.evidence = evidence
        self.minimum_jacobian_lower_bound = jac_lower
        self.result_id = result_id

    @property
    def regularity_certified(self) -> bool:
        if self.evidence is not None:
            return self.evidence.regularity_certified
        return self.status == "certified" and self.minimum_jacobian_lower_bound > 0.0


# ---------------------------------------------------------------------------
# Exact rational B-spline curve and surface algebra


def _exact_scalar_to_fraction_with_error(value: ExactScalar, /) -> tuple[Fraction, float]:
    if isinstance(value, Fraction):
        return value, 0.0
    lo, hi = coefficient_interval(value, bits=128)
    rounded = float(value)
    rep = Fraction.from_float(rounded)
    err_lo = abs(rep - lo)
    err_hi = abs(hi - rep)
    err = fraction_up(max(err_lo, err_hi))
    if err == 0.0:
        err = float(np.nextafter(abs(rounded), np.inf) - abs(rounded))
    return rep, max(err, 0.0)


def _exact_scalar_to_fraction(value: ExactScalar, /) -> Fraction:
    if isinstance(value, Fraction):
        return value
    return Fraction.from_float(float(value))


def _float_to_fraction(value: float, /) -> Fraction:
    return Fraction.from_float(float(value))


def _quantize_unit_knot(value: float, /) -> Fraction:
    if value <= 0.0:
        return _ZERO
    if value >= 1.0:
        return _ONE
    return Fraction(value).limit_denominator(_KNOT_DENOMINATOR_LIMIT)


@dataclass(frozen=True, slots=True)
class _ExactCurve:
    """Clamped rational B-spline curve on [0, 1] in exact homogeneous Fractions."""

    degree: int
    knots: tuple[Fraction, ...]
    hom_points: tuple[tuple[Fraction, ...], ...]
    dim: int
    conversion_error: float = 0.0

    @property
    def num_control_points(self) -> int:
        return len(self.hom_points)

    @property
    def is_polynomial(self) -> bool:
        return all(point[-1] == _ONE for point in self.hom_points)

    @property
    def is_exact_closed(self) -> bool:
        return self.euclidean_point(0) == self.euclidean_point(-1)

    @property
    def is_closed(self) -> bool:
        first = self.euclidean_point(0)
        last = self.euclidean_point(-1)
        if first == last:
            return True
        pts = self.control_points_float()
        scale = max(1.0, float(np.linalg.norm(np.ptp(pts, axis=0))))
        return float(np.linalg.norm(pts[0] - pts[-1])) <= _SEAM_CLOSURE_TOL * scale

    def euclidean_point(self, index: int, /) -> tuple[Fraction, ...]:
        point = self.hom_points[index]
        weight = point[-1]
        return tuple(coord / weight for coord in point[:-1])

    def exact_control_points(self) -> tuple[tuple[Fraction, ...], ...]:
        return tuple(
            tuple(coord / point[-1] for coord in point[:-1]) for point in self.hom_points
        )

    def exact_weights(self) -> tuple[Fraction, ...]:
        return tuple(point[-1] for point in self.hom_points)

    def control_points_float(self) -> np.ndarray:
        return np.asarray(
            tuple(
                tuple(float(coord / point[-1]) for coord in point[:-1])
                for point in self.hom_points
            ),
            dtype=np.float64,
        )

    def weights_float(self) -> np.ndarray:
        return np.asarray(
            tuple(float(point[-1]) for point in self.hom_points), dtype=np.float64
        )

    def knots_float(self) -> np.ndarray:
        return np.asarray(tuple(float(k) for k in self.knots), dtype=np.float64)

    def to_bspline_curve(self) -> BSplineCurve:
        exact_pts = self.exact_control_points()
        exact_w = self.exact_weights()
        pts_float = np.asarray(
            tuple(tuple(float(v) for v in row) for row in exact_pts), dtype=np.float64
        )
        w_float = np.asarray(tuple(float(v) for v in exact_w), dtype=np.float64)
        k_float = self.knots_float()
        return BSplineCurve(
            pts_float,
            w_float,
            k_float,
            self.degree,
            exact_control_points=exact_pts,
            exact_weights=exact_w,
            exact_knots=self.knots,
        )


@dataclass(frozen=True, slots=True)
class _ExactSurface:
    """Clamped tensor-product rational B-spline surface on [0, 1]^2."""

    u_degree: int
    v_degree: int
    u_knots: tuple[Fraction, ...]
    v_knots: tuple[Fraction, ...]
    # hom_grid[i][j] = (w*x, w*y, w*z, w)
    hom_grid: tuple[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...], ...]

    @property
    def num_u(self) -> int:
        return len(self.hom_grid)

    @property
    def num_v(self) -> int:
        return len(self.hom_grid[0])

    @property
    def is_polynomial(self) -> bool:
        return all(cell[3] == _ONE for row in self.hom_grid for cell in row)

    def exact_control_points(
        self,
    ) -> tuple[tuple[tuple[Fraction, Fraction, Fraction], ...], ...]:
        return tuple(
            tuple(
                (cell[0] / cell[3], cell[1] / cell[3], cell[2] / cell[3]) for cell in row
            )
            for row in self.hom_grid
        )

    def exact_weights(self) -> tuple[tuple[Fraction, ...], ...]:
        return tuple(tuple(cell[3] for cell in row) for row in self.hom_grid)

    def u_isoparametric(self, v_index: int, /) -> _ExactCurve:
        return _ExactCurve(
            degree=self.u_degree,
            knots=self.u_knots,
            hom_points=tuple(self.hom_grid[i][v_index] for i in range(self.num_u)),
            dim=3,
        )

    def v_isoparametric(self, u_index: int, /) -> _ExactCurve:
        return _ExactCurve(
            degree=self.v_degree,
            knots=self.v_knots,
            hom_points=tuple(self.hom_grid[u_index][j] for j in range(self.num_v)),
            dim=3,
        )

    def to_bspline_patch(self) -> BSplineSurfacePatch:
        exact_pts = self.exact_control_points()
        exact_w = self.exact_weights()
        pts_float = np.asarray(
            tuple(tuple(tuple(float(c) for c in pt) for pt in row) for row in exact_pts),
            dtype=np.float64,
        )
        w_float = np.asarray(
            tuple(tuple(float(v) for v in row) for row in exact_w), dtype=np.float64
        )
        uk_float = np.asarray(tuple(float(k) for k in self.u_knots), dtype=np.float64)
        vk_float = np.asarray(tuple(float(k) for k in self.v_knots), dtype=np.float64)
        return BSplineSurfacePatch(
            pts_float,
            w_float,
            uk_float,
            vk_float,
            self.u_degree,
            self.v_degree,
            exact_control_points=exact_pts,
            exact_weights=exact_w,
            exact_u_knots=self.u_knots,
            exact_v_knots=self.v_knots,
        )


@dataclass(frozen=True, slots=True)
class _ExactPlaneFrame:
    """Exact rational planar coordinate frame (O, E1, E2) matching PlanePatch."""

    origin: tuple[Fraction, Fraction, Fraction]
    first_axis: tuple[Fraction, Fraction, Fraction]
    second_axis: tuple[Fraction, Fraction, Fraction]

    def to_plane_patch(self) -> PlanePatch:
        return PlanePatch(
            tuple(float(v) for v in self.origin),
            tuple(float(v) for v in self.first_axis),
            tuple(float(v) for v in self.second_axis),
        )

    def lift_point(
        self, xy: tuple[Fraction, Fraction], /
    ) -> tuple[Fraction, Fraction, Fraction]:
        x, y = xy
        return (
            self.origin[0] + x * self.first_axis[0] + y * self.second_axis[0],
            self.origin[1] + x * self.first_axis[1] + y * self.second_axis[1],
            self.origin[2] + x * self.first_axis[2] + y * self.second_axis[2],
        )


@dataclass(frozen=True, slots=True)
class _SectionRecord:
    """Normalized 3D rational section curve plus optional exact planar source."""

    curve: _ExactCurve
    plane: _ExactPlaneFrame | None = None
    curve_2d: _ExactCurve | None = None


def _hom_lerp(
    left: tuple[Fraction, ...],
    right: tuple[Fraction, ...],
    alpha: Fraction,
    /,
) -> tuple[Fraction, ...]:
    one_minus = _ONE - alpha
    return tuple(one_minus * a + alpha * b for a, b in zip(left, right, strict=True))


def _find_knot_span_exact(
    knots: tuple[Fraction, ...], degree: int, n_ctrl: int, u: Fraction, /
) -> int:
    if u >= knots[n_ctrl]:
        return n_ctrl - 1
    if u <= knots[degree]:
        return degree
    low, high = degree, n_ctrl
    while high - low > 1:
        mid = (low + high) // 2
        if u < knots[mid]:
            high = mid
        else:
            low = mid
    return low


def _insert_knot_once(curve: _ExactCurve, u_bar: Fraction, /) -> _ExactCurve:
    """Exact Boehm knot insertion (Piegl & Tiller Algorithm A5.1) for one knot."""
    p = curve.degree
    n = curve.num_control_points
    knots = curve.knots
    span = _find_knot_span_exact(knots, p, n, u_bar)
    new_knots = knots[: span + 1] + (u_bar,) + knots[span + 1 :]
    old_pts = curve.hom_points
    new_pts: list[tuple[Fraction, ...]] = []
    for i in range(n + 1):
        if i <= span - p:
            new_pts.append(old_pts[i])
        elif i >= span + 1:
            new_pts.append(old_pts[i - 1])
        else:
            denom = knots[i + p] - knots[i]
            alpha = (u_bar - knots[i]) / denom
            new_pts.append(_hom_lerp(old_pts[i - 1], old_pts[i], alpha))
    return _ExactCurve(
        degree=p,
        knots=new_knots,
        hom_points=tuple(new_pts),
        dim=curve.dim,
        conversion_error=curve.conversion_error,
    )


def _insert_knot(curve: _ExactCurve, u_bar: Fraction, count: int, /) -> _ExactCurve:
    result = curve
    for _ in range(count):
        result = _insert_knot_once(result, u_bar)
    return result


def _knot_multiplicity(knots: tuple[Fraction, ...], u_bar: Fraction, /) -> int:
    return sum(1 for k in knots if k == u_bar)


def _distinct_interior_knots(
    knots: tuple[Fraction, ...], degree: int, n_ctrl: int, /
) -> tuple[tuple[Fraction, int], ...]:
    start, end = knots[degree], knots[n_ctrl]
    counts: list[tuple[Fraction, int]] = []
    idx = degree + 1
    while idx < n_ctrl:
        val = knots[idx]
        if val <= start:
            idx += 1
            continue
        if val >= end:
            break
        mult = 1
        while idx + mult < n_ctrl and knots[idx + mult] == val:
            mult += 1
        counts.append((val, mult))
        idx += mult
    return tuple(counts)


def _clamp_and_normalize_curve(curve: _ExactCurve, /) -> _ExactCurve:
    """Clamp active domain [U[p], U[n]] and map affinely onto [0, 1]."""
    p = curve.degree
    n = curve.num_control_points
    a = curve.knots[p]
    b = curve.knots[n]
    working = curve
    # Ensure boundary knots have multiplicity p + 1 on active domain [a, b].
    if any(k != a for k in working.knots[: p + 1]):
        missing_start = max(0, p - _knot_multiplicity(working.knots, a))
        if missing_start > 0:
            working = _insert_knot(working, a, missing_start)
        first_idx = working.knots.index(a)
        count_a = _knot_multiplicity(working.knots, a)
        left_ctrl = first_idx + count_a - p - 1
        working = _ExactCurve(
            degree=p,
            knots=(a,) * (p + 1) + working.knots[first_idx + count_a :],
            hom_points=working.hom_points[left_ctrl:],
            dim=working.dim,
            conversion_error=working.conversion_error,
        )
    n_cur = working.num_control_points
    if any(k != b for k in working.knots[n_cur : n_cur + p + 1]):
        missing_end = max(0, p - _knot_multiplicity(working.knots, b))
        if missing_end > 0:
            working = _insert_knot(working, b, missing_end)
        first_b = working.knots.index(b)
        working = _ExactCurve(
            degree=p,
            knots=working.knots[:first_b] + (b,) * (p + 1),
            hom_points=working.hom_points[:first_b],
            dim=working.dim,
            conversion_error=working.conversion_error,
        )
    span = b - a
    if a == _ZERO and b == _ONE:
        return working
    normalized_knots = tuple((k - a) / span for k in working.knots)
    return _ExactCurve(
        degree=working.degree,
        knots=normalized_knots,
        hom_points=working.hom_points,
        dim=working.dim,
        conversion_error=working.conversion_error,
    )


def _remove_knot_exact(curve: _ExactCurve, u_bar: Fraction, /) -> _ExactCurve | None:
    """Exact Piegl & Tiller Algorithm A5.8 single knot removal; None if inexact."""
    p = curve.degree
    knots = curve.knots
    pts = curve.hom_points
    indices = [idx for idx, val in enumerate(knots) if val == u_bar]
    if not indices:
        return None
    s = len(indices)
    r = indices[-1]
    first = r - p
    last = r - s
    left_buf: dict[int, tuple[Fraction, ...]] = {first - 1: pts[first - 1]}
    right_buf: dict[int, tuple[Fraction, ...]] = {last + 1: pts[last + 1]}
    i = first
    j = last
    while j - i > 0:
        alpha_i = (u_bar - knots[i]) / (knots[i + p + 1] - knots[i])
        alpha_j = (u_bar - knots[j]) / (knots[j + p + 1] - knots[j])
        one_minus_ai = _ONE - alpha_i
        one_minus_aj = _ONE - alpha_j
        left_buf[i] = tuple(
            (pts[i][c] - one_minus_ai * left_buf[i - 1][c]) / alpha_i
            for c in range(curve.dim + 1)
        )
        right_buf[j] = tuple(
            (pts[j][c] - alpha_j * right_buf[j + 1][c]) / one_minus_aj
            for c in range(curve.dim + 1)
        )
        i += 1
        j -= 1
    if j < i:
        if left_buf[i - 1] != right_buf[j + 1]:
            return None
        middle: list[tuple[Fraction, ...]] = []
        for idx in range(first, i - 1):
            middle.append(left_buf[idx])
        middle.append(left_buf[i - 1])
        for idx in range(j + 2, last + 1):
            middle.append(right_buf[idx])
    else:
        alpha_i = (u_bar - knots[i]) / (knots[i + p + 1] - knots[i])
        expected = _hom_lerp(left_buf[i - 1], right_buf[i + 1], alpha_i)
        if expected != pts[i]:
            return None
        middle = []
        for idx in range(first, i):
            middle.append(left_buf[idx])
        for idx in range(i + 1, last + 1):
            middle.append(right_buf[idx])
    new_pts = pts[:first] + tuple(middle) + pts[last + 1 :]
    new_knots = knots[:r] + knots[r + 1 :]
    return _ExactCurve(
        degree=p,
        knots=new_knots,
        hom_points=new_pts,
        dim=curve.dim,
        conversion_error=curve.conversion_error,
    )


def _elevate_bezier_hom(
    segment: tuple[tuple[Fraction, ...], ...], delta: int, /
) -> tuple[tuple[Fraction, ...], ...]:
    """Exact Bernstein degree elevation by ``delta`` in homogeneous Fractions."""
    p = len(segment) - 1
    q = p + delta
    dim_hom = len(segment[0])
    elevated: list[tuple[Fraction, ...]] = []
    for i in range(q + 1):
        accum = [_ZERO] * dim_hom
        denom = comb(q, i)
        j_start = max(0, i - delta)
        j_end = min(p, i)
        for j in range(j_start, j_end + 1):
            coeff = Fraction(comb(p, j) * comb(delta, i - j), denom)
            pt = segment[j]
            for c in range(dim_hom):
                accum[c] += coeff * pt[c]
        elevated.append(tuple(accum))
    return tuple(elevated)


def _elevate_degree(curve: _ExactCurve, target_degree: int, /) -> _ExactCurve:
    """Exact Piegl & Tiller Algorithm A5.9 degree elevation on [0, 1]."""
    if target_degree < curve.degree:
        raise ValueError("target_degree cannot be smaller than current degree.")
    if target_degree == curve.degree:
        return curve
    p = curve.degree
    delta = target_degree - p
    original_interior = _distinct_interior_knots(curve.knots, p, curve.num_control_points)
    # Step 1: Decompose into piecewise Bezier segments (interior multiplicity p).
    bezier = curve
    for u_val, mult in original_interior:
        if mult < p:
            bezier = _insert_knot(bezier, u_val, p - mult)
    num_spans = len(original_interior) + 1
    # Step 2: Elevate every degree-p Bezier span to degree target_degree.
    elevated_pts: list[tuple[Fraction, ...]] = []
    for span_idx in range(num_spans):
        seg = bezier.hom_points[span_idx * p : span_idx * p + p + 1]
        elev_seg = _elevate_bezier_hom(seg, delta)
        if span_idx == 0:
            elevated_pts.extend(elev_seg)
        else:
            elevated_pts.extend(elev_seg[1:])
    knot_list: list[Fraction] = [_ZERO] * (target_degree + 1)
    for u_val, _ in original_interior:
        knot_list.extend([u_val] * target_degree)
    knot_list.extend([_ONE] * (target_degree + 1))
    elevated = _ExactCurve(
        degree=target_degree,
        knots=tuple(knot_list),
        hom_points=tuple(elevated_pts),
        dim=curve.dim,
        conversion_error=curve.conversion_error,
    )
    # Step 3: Remove redundant interior knots to restore exact original continuity.
    for u_val, orig_mult in original_interior:
        removals = p - orig_mult
        for _ in range(removals):
            removed = _remove_knot_exact(elevated, u_val)
            if removed is None:
                break
            elevated = removed
    return elevated


def _reverse_curve(curve: _ExactCurve, /) -> _ExactCurve:
    return _ExactCurve(
        degree=curve.degree,
        knots=tuple(_ONE - k for k in reversed(curve.knots)),
        hom_points=tuple(reversed(curve.hom_points)),
        dim=curve.dim,
        conversion_error=curve.conversion_error,
    )


def _scale_hom_curve(curve: _ExactCurve, factor: Fraction, /) -> _ExactCurve:
    if factor == _ONE:
        return curve
    return _ExactCurve(
        degree=curve.degree,
        knots=curve.knots,
        hom_points=tuple(
            tuple(coord * factor for coord in pt) for pt in curve.hom_points
        ),
        dim=curve.dim,
        conversion_error=curve.conversion_error,
    )


def _shift_closed_seam(curve: _ExactCurve, u_shift: Fraction, /) -> _ExactCurve:
    """Exact cyclic seam shift of a closed clamped rational curve to u_shift."""
    if u_shift <= _ZERO or u_shift >= _ONE:
        return curve
    p = curve.degree
    mult = _knot_multiplicity(curve.knots, u_shift)
    split = _insert_knot(curve, u_shift, max(0, p - mult)) if mult < p else curve
    first_idx = split.knots.index(u_shift)
    # Control point index matching split point C(u_shift):
    ctrl_split = first_idx - 1
    # Piece A covers [0, u_shift], Piece B covers [u_shift, 1].
    piece_a_pts = split.hom_points[: ctrl_split + 1]
    piece_b_pts = split.hom_points[ctrl_split:]
    piece_a_interior = tuple(k for k in split.knots[p + 1 : first_idx])
    last_idx = first_idx + p
    piece_b_interior = tuple(k for k in split.knots[last_idx : len(split.knots) - p - 1])
    # Re-scale Piece A so its start weight matches Piece B's end weight at the old seam.
    old_seam_w_b = piece_b_pts[-1][-1]
    old_seam_w_a = piece_a_pts[0][-1]
    scale_a = old_seam_w_b / old_seam_w_a
    scaled_a_pts = tuple(tuple(coord * scale_a for coord in pt) for pt in piece_a_pts)
    # Concatenate Piece B on [0, 1 - u_shift] then Piece A on [1 - u_shift, 1].
    join_u = _ONE - u_shift
    new_pts = piece_b_pts + scaled_a_pts[1:]
    new_knots = (
        (_ZERO,) * (p + 1)
        + tuple(k - u_shift for k in piece_b_interior)
        + (join_u,) * p
        + tuple(k + join_u for k in piece_a_interior)
        + (_ONE,) * (p + 1)
    )
    shifted = _ExactCurve(
        degree=p,
        knots=new_knots,
        hom_points=new_pts,
        dim=curve.dim,
        conversion_error=curve.conversion_error,
    )
    # Remove any removable knots at the old seam join_u.
    for _ in range(p - 1):
        removed = _remove_knot_exact(shifted, join_u)
        if removed is None:
            break
        shifted = removed
    return shifted


def _unify_exact_curves(curves: Sequence[_ExactCurve], /) -> tuple[_ExactCurve, ...]:
    """Elevate degrees and unify knot vectors across curves exactly."""
    if not curves:
        raise ValueError("At least one curve is required for unification.")
    max_degree = max(c.degree for c in curves)
    elevated = tuple(_elevate_degree(c, max_degree) for c in curves)
    target_mults: dict[Fraction, int] = {}
    for curve in elevated:
        for u_val, mult in _distinct_interior_knots(
            curve.knots, curve.degree, curve.num_control_points
        ):
            target_mults[u_val] = max(target_mults.get(u_val, 0), mult)
    sorted_knots = sorted(target_mults.items(), key=lambda item: item[0])
    unified: list[_ExactCurve] = []
    for curve in elevated:
        working = curve
        for u_val, target_mult in sorted_knots:
            cur_mult = _knot_multiplicity(working.knots, u_val)
            if cur_mult < target_mult:
                working = _insert_knot(working, u_val, target_mult - cur_mult)
        unified.append(working)
    return tuple(unified)


# ---------------------------------------------------------------------------
# Conversion from Phydrax geometry types into _ExactCurve / _SectionRecord


def _bspline_to_exact_curve(curve: BSplineCurve, /) -> _ExactCurve:
    exact_pts = curve.exact_control_points
    exact_w = curve.exact_weights
    exact_k = curve.exact_knots
    max_err = 0.0
    hom_list: list[tuple[Fraction, ...]] = []
    for pt, w in zip(exact_pts, exact_w, strict=True):
        wf, w_err = _exact_scalar_to_fraction_with_error(w)
        coords: list[Fraction] = []
        coord_err_sq = 0.0
        for c in pt:
            cf, c_err = _exact_scalar_to_fraction_with_error(c)
            coords.append(cf * wf)
            coord_err_sq += c_err * c_err
        if coord_err_sq > 0.0 or w_err > 0.0:
            pt_norm = sqrt(sum(float(v / wf) ** 2 for v in coords))
            max_err = max(
                max_err, sqrt(coord_err_sq) + (w_err / float(wf)) * max(1.0, pt_norm)
            )
        hom_list.append(tuple(coords) + (wf,))
    knots_list: list[Fraction] = []
    for k in exact_k:
        kf, k_err = _exact_scalar_to_fraction_with_error(k)
        knots_list.append(kf)
        if k_err > 0.0:
            max_err = max(max_err, k_err)
    return _clamp_and_normalize_curve(
        _ExactCurve(
            degree=curve.degree,
            knots=tuple(knots_list),
            hom_points=tuple(hom_list),
            dim=curve.ambient_dimension,
            conversion_error=max_err,
        )
    )


def _exact_cardinal_quarter_index(angle: float, /) -> int | None:
    """Return exact integer k if angle == k * pi/2 within 1e-15, else None."""
    if abs(angle) <= 1.0e-15:
        return 0
    k = round(angle / _HALF_PI)
    if abs(angle - k * _HALF_PI) <= 1.0e-15 * max(1, abs(k)):
        return int(k)
    return None


def _exact_cardinal_axes(
    ax1: tuple[Fraction, ...],
    ax2: tuple[Fraction, ...],
    quarter_index: int,
    sign: int,
    /,
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Exact 90-degree rotation of (ax1, ax2) by quarter_index * pi/2 and orientation sign."""
    q = quarter_index % 4
    if q == 0:
        u1, u2 = ax1, ax2
    elif q == 1:
        u1 = ax2
        u2 = tuple(-v for v in ax1)
    elif q == 2:
        u1 = tuple(-v for v in ax1)
        u2 = tuple(-v for v in ax2)
    else:
        u1 = tuple(-v for v in ax2)
        u2 = ax1
    if sign < 0:
        u2 = tuple(-v for v in u2)
    return u1, u2


def _conic_arc_exact_curve(
    center: tuple[Fraction, ...],
    first_axis: tuple[Fraction, ...],
    second_axis: tuple[Fraction, ...],
    r1: Fraction,
    r2: Fraction,
    theta0: float,
    theta1: float,
    /,
    *,
    frame_error: float = 0.0,
) -> _ExactCurve:
    """Rational quadratic NURBS representation of a circular/elliptic arc.

    For cardinal multiples of pi/2 with exact rational frame/radii, constructs
    an algebraically exact stereographic rational quadratic NURBS with dyadic
    weights ``(3/4, 3/4, 3/2)`` so ``x^2 + y^2 == 1`` holds identically in
    exact Fraction arithmetic (zero conversion error). For arbitrary angles or
    irrational inputs, records a sound positive conversion error bound.
    """
    dim = len(center)
    sweep = theta1 - theta0
    if sweep == 0.0:
        raise ValueError("Conic arc sweep must be nonzero.")
    abs_sweep = abs(sweep)
    w_three_quarters = Fraction(3, 4)
    w_three_halves = Fraction(3, 2)

    q0 = _exact_cardinal_quarter_index(theta0)
    q1 = _exact_cardinal_quarter_index(theta1)
    is_full = abs(abs_sweep - _TWO_PI) <= 1.0e-12

    # Exact algebraic full circle/ellipse at any cardinal start angle (0, pi/2, pi, 3pi/2).
    if is_full and q0 is not None and frame_error == 0.0:
        sign_i = 1 if sweep > 0.0 else -1
        base_ax1 = tuple(r1 * v for v in first_axis)
        base_ax2 = tuple(r2 * v for v in second_axis)
        ax1, ax2 = _exact_cardinal_axes(base_ax1, base_ax2, q0, sign_i)
        # Stereographic 4-quadrant rational quadratic parameterization:
        # On each quadrant, weights (3/4, 3/4, 3/2) and (3/2, 3/4, 3/4) alternate so
        # (x/r1)^2 + (y/r2)^2 == 1 identically in exact Fraction arithmetic and C1 holds
        # across all 4 quadrant joins.
        offsets = (
            (_ONE, _ZERO, w_three_quarters),
            (_ONE, _ONE, w_three_quarters),
            (_ZERO, _ONE, w_three_halves),
            (-_ONE, _ONE, w_three_quarters),
            (-_ONE, _ZERO, w_three_quarters),
            (-_ONE, -_ONE, w_three_quarters),
            (_ZERO, -_ONE, w_three_halves),
            (_ONE, -_ONE, w_three_quarters),
            (_ONE, _ZERO, w_three_quarters),
        )
        hom_pts = tuple(
            tuple((center[d] + cx * ax1[d] + cy * ax2[d]) * w for d in range(dim)) + (w,)
            for cx, cy, w in offsets
        )
        knots = (
            _ZERO,
            _ZERO,
            _ZERO,
            Fraction(1, 4),
            Fraction(1, 4),
            Fraction(1, 2),
            Fraction(1, 2),
            Fraction(3, 4),
            Fraction(3, 4),
            _ONE,
            _ONE,
            _ONE,
        )
        return _ExactCurve(
            degree=2, knots=knots, hom_points=hom_pts, dim=dim, conversion_error=0.0
        )

    # Exact algebraic partial cardinal arc (exact multiple of pi/2 quadrants, 1..3 spans).
    if q0 is not None and q1 is not None and q0 != q1 and frame_error == 0.0:
        n_quads = abs(q1 - q0)
        if 1 <= n_quads <= 4:
            sign_i = 1 if q1 > q0 else -1
            base_ax1 = tuple(r1 * v for v in first_axis)
            base_ax2 = tuple(r2 * v for v in second_axis)
            ax1, ax2 = _exact_cardinal_axes(base_ax1, base_ax2, q0, sign_i)
            quad_seq = (
                (_ONE, _ZERO, w_three_quarters),
                (_ONE, _ONE, w_three_quarters),
                (_ZERO, _ONE, w_three_halves),
                (-_ONE, _ONE, w_three_quarters),
                (-_ONE, _ZERO, w_three_quarters),
                (-_ONE, -_ONE, w_three_quarters),
                (_ZERO, -_ONE, w_three_halves),
                (_ONE, -_ONE, w_three_quarters),
                (_ONE, _ZERO, w_three_quarters),
            )
            used_offsets = quad_seq[: 2 * n_quads + 1]
            hom_pts = tuple(
                tuple((center[d] + cx * ax1[d] + cy * ax2[d]) * w for d in range(dim))
                + (w,)
                for cx, cy, w in used_offsets
            )
            knot_list: list[Fraction] = [_ZERO, _ZERO, _ZERO]
            for k in range(1, n_quads):
                u_val = Fraction(k, n_quads)
                knot_list.extend((u_val, u_val))
            knot_list.extend((_ONE, _ONE, _ONE))
            return _ExactCurve(
                degree=2,
                knots=tuple(knot_list),
                hom_points=hom_pts,
                dim=dim,
                conversion_error=0.0,
            )

    # General or non-cardinal arc: binary64 trig/weight conversion with sound error bound!
    eps = float(np.finfo(np.float64).eps)
    c_f = np.asarray(tuple(float(v) for v in center), dtype=np.float64)
    e1_f = np.asarray(tuple(float(v) for v in first_axis), dtype=np.float64)
    e2_f = np.asarray(tuple(float(v) for v in second_axis), dtype=np.float64)
    r1_f, r2_f = float(r1), float(r2)
    r_scale = max(
        abs(r1_f) * float(binary64_norm(e1_f)),
        abs(r2_f) * float(binary64_norm(e2_f)),
        1.0e-12,
    )
    c_scale = max(1.0, float(binary64_norm(c_f)))

    if is_full:
        sign = 1.0 if sweep > 0.0 else -1.0
        cos0 = cos(theta0)
        sin0 = sin(theta0)
        a1 = r1_f * cos0 * e1_f + r2_f * sin0 * e2_f
        a2 = sign * (-r1_f * sin0 * e1_f + r2_f * cos0 * e2_f)
        ax1 = tuple(_float_to_fraction(float(v)) for v in a1)
        ax2 = tuple(_float_to_fraction(float(v)) for v in a2)
        offsets = (
            (_ONE, _ZERO, w_three_quarters),
            (_ONE, _ONE, w_three_quarters),
            (_ZERO, _ONE, w_three_halves),
            (-_ONE, _ONE, w_three_quarters),
            (-_ONE, _ZERO, w_three_quarters),
            (-_ONE, -_ONE, w_three_quarters),
            (_ZERO, -_ONE, w_three_halves),
            (_ONE, -_ONE, w_three_quarters),
            (_ONE, _ZERO, w_three_quarters),
        )
        hom_pts = tuple(
            tuple((center[d] + cx * ax1[d] + cy * ax2[d]) * w for d in range(dim)) + (w,)
            for cx, cy, w in offsets
        )
        knots = (
            _ZERO,
            _ZERO,
            _ZERO,
            Fraction(1, 4),
            Fraction(1, 4),
            Fraction(1, 2),
            Fraction(1, 2),
            Fraction(3, 4),
            Fraction(3, 4),
            _ONE,
            _ONE,
            _ONE,
        )
        # Non-cardinal start angle or radical frame introduces binary64 rounding error.
        conv_err = float(
            np.nextafter(
                frame_error + 32.0 * eps * (r_scale + c_scale),
                np.inf,
            )
        )
        return _ExactCurve(
            degree=2,
            knots=knots,
            hom_points=hom_pts,
            dim=dim,
            conversion_error=conv_err,
        )

    num_arcs = max(1, int(abs_sweep / _HALF_PI) + 1)
    dtheta = sweep / num_arcs
    half_angle = abs(dtheta) * 0.5
    cos_h = cos(half_angle)
    w_mid = _float_to_fraction(cos_h)
    inv_cos = 1.0 / cos_h

    def pt_at(angle: float) -> tuple[Fraction, ...]:
        vec = c_f + r1_f * cos(angle) * e1_f + r2_f * sin(angle) * e2_f
        return tuple(_float_to_fraction(float(v)) for v in vec)

    hom_list: list[tuple[Fraction, ...]] = []
    for k in range(num_arcs):
        a0 = theta0 + k * dtheta
        a1 = theta0 + (k + 1) * dtheta
        amid = 0.5 * (a0 + a1)
        p0 = pt_at(a0)
        p2 = pt_at(a1)
        p1_vec = (
            c_f
            + (r1_f * inv_cos) * cos(amid) * e1_f
            + (r2_f * inv_cos) * sin(amid) * e2_f
        )
        p1 = tuple(_float_to_fraction(float(v)) for v in p1_vec)
        if k == 0:
            hom_list.append(p0 + (_ONE,))
        hom_list.append(tuple(v * w_mid for v in p1) + (w_mid,))
        hom_list.append(p2 + (_ONE,))
    knot_list = [_ZERO, _ZERO, _ZERO]
    for k in range(1, num_arcs):
        u_val = Fraction(k, num_arcs)
        knot_list.extend((u_val, u_val))
    knot_list.extend((_ONE, _ONE, _ONE))
    # Sound upper bound on binary64 rounding of cos(half_angle), endpoints, and tangent point.
    weight_err = (2.0 * eps / max(cos_h, 0.5)) * r_scale * inv_cos
    coord_err = 32.0 * eps * (r_scale * inv_cos + c_scale)
    conv_err = float(np.nextafter(frame_error + weight_err + coord_err, np.inf))
    return _ExactCurve(
        degree=2,
        knots=tuple(knot_list),
        hom_points=tuple(hom_list),
        dim=dim,
        conversion_error=conv_err,
    )


def _line_to_exact_curve(
    start: tuple[Fraction, ...],
    end: tuple[Fraction, ...],
    /,
    *,
    conversion_error: float = 0.0,
) -> _ExactCurve:
    return _ExactCurve(
        degree=1,
        knots=(_ZERO, _ZERO, _ONE, _ONE),
        hom_points=(start + (_ONE,), end + (_ONE,)),
        dim=len(start),
        conversion_error=conversion_error,
    )


def _convert_exact_tuple(
    values: Sequence[ExactScalar], /
) -> tuple[tuple[Fraction, ...], float]:
    out: list[Fraction] = []
    err_sq = 0.0
    for v in values:
        vf, ve = _exact_scalar_to_fraction_with_error(v)
        out.append(vf)
        err_sq += ve * ve
    return tuple(out), sqrt(err_sq) if err_sq > 0.0 else 0.0


def _abstract_curve_to_exact(
    curve: AbstractCurve, /, *, t0: float | None = None, t1: float | None = None
) -> _ExactCurve:
    if isinstance(curve, BSplineCurve):
        return _bspline_to_exact_curve(curve)
    if isinstance(curve, ExactLineCurve):
        a = _ZERO if t0 is None else _float_to_fraction(t0)
        b = _ONE if t1 is None else _float_to_fraction(t1)
        return _line_to_exact_curve(curve.evaluate_exact(a), curve.evaluate_exact(b))
    if isinstance(curve, LineCurve):
        a = _ZERO if t0 is None else _float_to_fraction(t0)
        b = _ONE if t1 is None else _float_to_fraction(t1)
        p0, e0 = _convert_exact_tuple(curve.evaluate_exact(a))
        p1, e1 = _convert_exact_tuple(curve.evaluate_exact(b))
        return _line_to_exact_curve(p0, p1, conversion_error=max(e0, e1))
    if isinstance(curve, CircleCurve):
        start = 0.0 if t0 is None else float(t0)
        end = _TWO_PI if t1 is None else float(t1)
        center, ec = _convert_exact_tuple(curve.center_exact)
        e1, ee1 = _convert_exact_tuple(curve.first_axis_exact)
        e2, ee2 = _convert_exact_tuple(curve.second_axis_exact)
        r, er = _exact_scalar_to_fraction_with_error(curve.radius_exact)
        frame_err = (
            ec
            + abs(float(r)) * (ee1 + ee2)
            + er
            * max(
                1.0,
                float(
                    binary64_norm(
                        np.asarray(tuple(float(v) for v in e1), dtype=np.float64)
                    )
                ),
            )
        )
        return _conic_arc_exact_curve(
            center, e1, e2, r, r, start, end, frame_error=frame_err
        )
    if isinstance(curve, EllipseCurve):
        start = 0.0 if t0 is None else float(t0)
        end = _TWO_PI if t1 is None else float(t1)
        center, ec = _convert_exact_tuple(curve.center_exact)
        e1, ee1 = _convert_exact_tuple(curve.first_axis_exact)
        e2, ee2 = _convert_exact_tuple(curve.second_axis_exact)
        r1, er1 = _exact_scalar_to_fraction_with_error(curve.first_radius_exact)
        r2, er2 = _exact_scalar_to_fraction_with_error(curve.second_radius_exact)
        frame_err = ec + abs(float(r1)) * ee1 + abs(float(r2)) * ee2 + er1 + er2
        return _conic_arc_exact_curve(
            center, e1, e2, r1, r2, start, end, frame_error=frame_err
        )
    raise TypeError(
        f"Cannot convert curve of type {type(curve).__name__} to a rational B-spline."
    )


def _concat_exact_curves(segments: Sequence[_ExactCurve], /) -> _ExactCurve:
    """Concatenate C0-connected rational segments on [0, 1] into one curve."""
    if len(segments) == 1:
        return segments[0]
    max_deg = max(seg.degree for seg in segments)
    elevated = tuple(_elevate_degree(seg, max_deg) for seg in segments)
    num_seg = len(elevated)
    hom_list: list[tuple[Fraction, ...]] = []
    knot_list: list[Fraction] = [_ZERO] * (max_deg + 1)
    for idx, seg in enumerate(elevated):
        u_start = Fraction(idx, num_seg)
        u_end = Fraction(idx + 1, num_seg)
        span = u_end - u_start
        scaled = seg
        if idx > 0:
            prev_w = hom_list[-1][-1]
            cur_w = seg.hom_points[0][-1]
            scaled = _scale_hom_curve(seg, prev_w / cur_w)
            hom_list.extend(scaled.hom_points[1:])
        else:
            hom_list.extend(scaled.hom_points)
        interior = _distinct_interior_knots(
            scaled.knots, scaled.degree, scaled.num_control_points
        )
        for u_val, mult in interior:
            mapped = u_start + u_val * span
            knot_list.extend([mapped] * mult)
        if idx < num_seg - 1:
            knot_list.extend([u_end] * max_deg)
    knot_list.extend([_ONE] * (max_deg + 1))
    return _ExactCurve(
        degree=max_deg,
        knots=tuple(knot_list),
        hom_points=tuple(hom_list),
        dim=elevated[0].dim,
        conversion_error=max(seg.conversion_error for seg in elevated),
    )


def _profile_loop_to_exact_2d(loop: ProfileLoop, /) -> _ExactCurve:
    segments: list[_ExactCurve] = []
    for idx in range(len(loop.vertices)):
        curve2d, first, last = _segment_curve(loop, idx)
        segments.append(_abstract_curve_to_exact(curve2d, t0=first, t1=last))
    return _concat_exact_curves(segments)


def _plane_frame_from_profile_plane(plane: ProfilePlane, /) -> _ExactPlaneFrame:
    return _ExactPlaneFrame(
        origin=(
            _float_to_fraction(plane.origin[0]),
            _float_to_fraction(plane.origin[1]),
            _float_to_fraction(plane.origin[2]),
        ),
        first_axis=(
            _float_to_fraction(plane.x_axis[0]),
            _float_to_fraction(plane.x_axis[1]),
            _float_to_fraction(plane.x_axis[2]),
        ),
        second_axis=(
            _float_to_fraction(plane.y_axis[0]),
            _float_to_fraction(plane.y_axis[1]),
            _float_to_fraction(plane.y_axis[2]),
        ),
    )


def _lift_exact_2d_curve_to_plane(
    curve_2d: _ExactCurve, frame: _ExactPlaneFrame, /
) -> _ExactCurve:
    hom_3d: list[tuple[Fraction, ...]] = []
    for pt in curve_2d.hom_points:
        w = pt[2]
        x, y = pt[0] / w, pt[1] / w
        p3 = frame.lift_point((x, y))
        hom_3d.append((p3[0] * w, p3[1] * w, p3[2] * w, w))
    ax1_norm = sqrt(sum(float(v) ** 2 for v in frame.first_axis))
    ax2_norm = sqrt(sum(float(v) ** 2 for v in frame.second_axis))
    err_3d = (
        0.0
        if curve_2d.conversion_error == 0.0
        else float(
            np.nextafter(curve_2d.conversion_error * max(ax1_norm, ax2_norm, 1.0), np.inf)
        )
    )
    return _ExactCurve(
        degree=curve_2d.degree,
        knots=curve_2d.knots,
        hom_points=tuple(hom_3d),
        dim=3,
        conversion_error=err_3d,
    )


def _polygon_array_to_exact(points: np.ndarray, /, *, close_loop: bool) -> _ExactCurve:
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("Polygon section must have shape (num_points, 2 or 3).")
    if points.shape[0] < 2 or not np.all(np.isfinite(points)):
        raise ValueError("Polygon section requires at least two finite vertices.")
    rows = [tuple(_float_to_fraction(float(v)) for v in row) for row in points]
    if close_loop and len(rows) >= 3 and rows[0] != rows[-1]:
        rows.append(rows[0])
    num_seg = len(rows) - 1
    knots = (
        (_ZERO, _ZERO)
        + tuple(Fraction(k, num_seg) for k in range(1, num_seg))
        + (_ONE, _ONE)
    )
    return _ExactCurve(
        degree=1,
        knots=knots,
        hom_points=tuple(row + (_ONE,) for row in rows),
        dim=points.shape[1],
    )


def _coerce_section_record(
    section: SectionInput, /, *, close_polygons: bool = False
) -> _SectionRecord:
    if isinstance(section, PlanarProfile):
        if section.holes:
            raise ValueError(
                "PlanarProfile sections with interior holes are unsupported in single-loop loft/sweep."
            )
        curve_2d = _profile_loop_to_exact_2d(section.outer)
        frame = _plane_frame_from_profile_plane(section.plane)
        return _SectionRecord(
            curve=_lift_exact_2d_curve_to_plane(curve_2d, frame),
            plane=frame,
            curve_2d=curve_2d,
        )
    if isinstance(section, ProfileLoop):
        curve_2d = _profile_loop_to_exact_2d(section)
        frame = _ExactPlaneFrame(
            origin=(_ZERO, _ZERO, _ZERO),
            first_axis=(_ONE, _ZERO, _ZERO),
            second_axis=(_ZERO, _ONE, _ZERO),
        )
        return _SectionRecord(
            curve=_lift_exact_2d_curve_to_plane(curve_2d, frame),
            plane=frame,
            curve_2d=curve_2d,
        )
    if isinstance(section, AbstractCurve):
        exact = _abstract_curve_to_exact(section)
        if exact.dim == 2:
            frame = _ExactPlaneFrame(
                origin=(_ZERO, _ZERO, _ZERO),
                first_axis=(_ONE, _ZERO, _ZERO),
                second_axis=(_ZERO, _ONE, _ZERO),
            )
            return _SectionRecord(
                curve=_lift_exact_2d_curve_to_plane(exact, frame),
                plane=frame,
                curve_2d=exact,
            )
        return _SectionRecord(curve=exact)
    arr = np.asarray(section, dtype=np.float64)
    exact = _polygon_array_to_exact(arr, close_loop=close_polygons)
    if exact.dim == 2:
        frame = _ExactPlaneFrame(
            origin=(_ZERO, _ZERO, _ZERO),
            first_axis=(_ONE, _ZERO, _ZERO),
            second_axis=(_ZERO, _ONE, _ZERO),
        )
        return _SectionRecord(
            curve=_lift_exact_2d_curve_to_plane(exact, frame),
            plane=frame,
            curve_2d=exact,
        )
    return _SectionRecord(curve=exact)


def _coerce_profile_2d(profile: SectionInput, /) -> tuple[_ExactCurve, bool]:
    """Convert any supported profile input into a 2D rational B-spline curve."""
    if isinstance(profile, PlanarProfile):
        if profile.holes:
            raise ValueError(
                "PlanarProfile with interior holes is unsupported in single-loop sweep."
            )
        curve = _profile_loop_to_exact_2d(profile.outer)
        return curve, curve.is_closed
    if isinstance(profile, ProfileLoop):
        curve = _profile_loop_to_exact_2d(profile)
        return curve, curve.is_closed
    if isinstance(profile, CircleCurve):
        if profile.ambient_dimension == 2:
            curve = _abstract_curve_to_exact(profile)
            return curve, True
        center_f, ec = _convert_exact_tuple(profile.center_exact)
        e1_f, ee1 = _convert_exact_tuple(profile.first_axis_exact)
        e2_f, ee2 = _convert_exact_tuple(profile.second_axis_exact)
        r, er = _exact_scalar_to_fraction_with_error(profile.radius_exact)
        c_u = sum((center_f[d] * e1_f[d] for d in range(3)), _ZERO)
        c_v = sum((center_f[d] * e2_f[d] for d in range(3)), _ZERO)
        frame_err = ec + abs(float(r)) * (ee1 + ee2) + er
        curve = _conic_arc_exact_curve(
            (c_u, c_v),
            (_ONE, _ZERO),
            (_ZERO, _ONE),
            r,
            r,
            0.0,
            _TWO_PI,
            frame_error=frame_err,
        )
        return curve, True
    if isinstance(profile, EllipseCurve):
        if profile.ambient_dimension == 2:
            curve = _abstract_curve_to_exact(profile)
            return curve, True
        center_f, ec = _convert_exact_tuple(profile.center_exact)
        e1_f, ee1 = _convert_exact_tuple(profile.first_axis_exact)
        e2_f, ee2 = _convert_exact_tuple(profile.second_axis_exact)
        r1, er1 = _exact_scalar_to_fraction_with_error(profile.first_radius_exact)
        r2, er2 = _exact_scalar_to_fraction_with_error(profile.second_radius_exact)
        c_u = sum((center_f[d] * e1_f[d] for d in range(3)), _ZERO)
        c_v = sum((center_f[d] * e2_f[d] for d in range(3)), _ZERO)
        frame_err = ec + abs(float(r1)) * ee1 + abs(float(r2)) * ee2 + er1 + er2
        curve = _conic_arc_exact_curve(
            (c_u, c_v),
            (_ONE, _ZERO),
            (_ZERO, _ONE),
            r1,
            r2,
            0.0,
            _TWO_PI,
            frame_error=frame_err,
        )
        return curve, True
    if isinstance(profile, AbstractCurve):
        exact = _abstract_curve_to_exact(profile)
        if exact.dim == 2:
            return exact, exact.is_closed
        # Verify strict planarity before projecting a 3D curve onto its local plane.
        pts = exact.control_points_float()
        centroid = np.mean(pts[:-1] if exact.is_closed else pts, axis=0)
        centered = pts - centroid
        scale = max(1.0, float(np.linalg.norm(np.ptp(pts, axis=0))))
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
        if vt.shape[0] >= 3:
            max_dev = float(np.max(np.abs(centered @ vt[2])))
            if max_dev > 1.0e-9 * scale:
                raise ValueError(
                    f"Sweep profile 3D curve must be planar (out-of-plane deviation {max_dev:.3e})."
                )
        if exact.is_closed and (svals.shape[0] < 2 or float(svals[1]) <= 1.0e-12 * scale):
            raise ValueError("Closed 3D sweep profile curve is collinear/degenerate.")
        e1, e2 = vt[0], vt[1]
        hom_2d = tuple(
            (
                _float_to_fraction(float(np.dot(pts[i] - centroid, e1)))
                * exact.hom_points[i][-1],
                _float_to_fraction(float(np.dot(pts[i] - centroid, e2)))
                * exact.hom_points[i][-1],
                exact.hom_points[i][-1],
            )
            for i in range(exact.num_control_points)
        )
        curve = _ExactCurve(
            degree=exact.degree,
            knots=exact.knots,
            hom_points=hom_2d,
            dim=2,
            conversion_error=exact.conversion_error,
        )
        return curve, curve.is_closed
    arr = np.asarray(profile, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("Sweep profile array must have shape (num_points, 2).")
    curve = _polygon_array_to_exact(arr, close_loop=True)
    return curve, curve.is_closed


# ---------------------------------------------------------------------------
# Fast host Cox-de Boor evaluation & minimal-twist seam alignment


def _find_span_float(knots: np.ndarray, degree: int, n_ctrl: int, u: float, /) -> int:
    if u >= float(knots[n_ctrl]):
        return n_ctrl - 1
    if u <= float(knots[degree]):
        return degree
    idx = int(np.searchsorted(knots, u, side="right")) - 1
    return max(degree, min(idx, n_ctrl - 1))


def _bspline_basis_derivs(
    knots: np.ndarray, degree: int, n_ctrl: int, u: float, max_deriv: int = 0, /
) -> tuple[int, np.ndarray]:
    """Piegl & Tiller Algorithm A2.3: basis functions and derivatives at u."""
    span = _find_span_float(knots, degree, n_ctrl, u)
    p = degree
    ndu = np.zeros((p + 1, p + 1), dtype=np.float64)
    left = np.zeros((p + 1,), dtype=np.float64)
    right = np.zeros((p + 1,), dtype=np.float64)
    ndu[0, 0] = 1.0
    for j in range(1, p + 1):
        left[j] = u - float(knots[span + 1 - j])
        right[j] = float(knots[span + j]) - u
        saved = 0.0
        for r in range(j):
            ndu[j, r] = right[r + 1] + left[j - r]
            temp = ndu[r, j - 1] / ndu[j, r]
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved
    ders = np.zeros((max_deriv + 1, p + 1), dtype=np.float64)
    for j in range(p + 1):
        ders[0, j] = ndu[j, p]
    if max_deriv == 0:
        return span, ders
    a = np.zeros((2, p + 1), dtype=np.float64)
    for r in range(p + 1):
        s1, s2 = 0, 1
        a[0, 0] = 1.0
        for k in range(1, min(max_deriv, p) + 1):
            d = 0.0
            rk = r - k
            pk = p - k
            if r >= k:
                a[s2, 0] = a[s1, 0] / ndu[pk + 1, rk]
                d = a[s2, 0] * ndu[rk, pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if r - 1 <= pk else p - r
            for j in range(j1, j2 + 1):
                a[s2, j] = (a[s1, j] - a[s1, j - 1]) / ndu[pk + 1, rk + j]
                d += a[s2, j] * ndu[rk + j, pk]
            if r <= pk:
                a[s2, k] = -a[s1, k - 1] / ndu[pk + 1, r]
                d += a[s2, k] * ndu[r, pk]
            ders[k, r] = d
            s1, s2 = s2, s1
    factor = p
    for k in range(1, min(max_deriv, p) + 1):
        ders[k, :] *= factor
        factor *= p - k
    return span, ders


def _eval_exact_curve_samples(
    curve: _ExactCurve, parameters: np.ndarray, /
) -> np.ndarray:
    pts = curve.control_points_float()
    w = curve.weights_float()
    knots = curve.knots_float()
    p = curve.degree
    n = curve.num_control_points
    out = np.empty((parameters.shape[0], curve.dim), dtype=np.float64)
    for idx, u in enumerate(parameters.tolist()):
        span, ders = _bspline_basis_derivs(knots, p, n, float(u), 0)
        basis = ders[0]
        local_w = w[span - p : span + 1] * basis
        denom = float(np.sum(local_w))
        out[idx] = (local_w @ pts[span - p : span + 1]) / denom
    return out


def _eval_exact_curve_jet(
    curve: _ExactCurve, u: float, /, *, max_deriv: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact rational curve point, 1st and 2nd derivative (Piegl & Tiller A4.2)."""
    pts = curve.control_points_float()
    w = curve.weights_float()
    knots = curve.knots_float()
    p = curve.degree
    n = curve.num_control_points
    span, ders = _bspline_basis_derivs(knots, p, n, float(u), max_deriv)
    local_pts = pts[span - p : span + 1]
    local_w = w[span - p : span + 1]
    hom = local_pts * local_w[:, None]
    a0 = ders[0] @ hom
    w0 = float(ders[0] @ local_w)
    c0 = a0 / w0
    if max_deriv == 0:
        zeros = np.zeros((curve.dim,), dtype=np.float64)
        return c0, zeros, zeros
    a1 = ders[1] @ hom
    w1 = float(ders[1] @ local_w)
    c1 = (a1 - w1 * c0) / w0
    if max_deriv == 1:
        return c0, c1, np.zeros((curve.dim,), dtype=np.float64)
    a2 = ders[2] @ hom
    w2 = float(ders[2] @ local_w)
    c2 = (a2 - 2.0 * w1 * c1 - w2 * c0) / w0
    return c0, c1, c2


def _align_closed_section_records(
    records: Sequence[_SectionRecord], /
) -> tuple[_SectionRecord, ...]:
    """Minimize integrated twist across closed section curves by cyclic seam shift."""
    if len(records) < 2 or not all(rec.curve.is_closed for rec in records):
        return tuple(records)
    sample_count = 32
    base_u = np.arange(sample_count, dtype=np.float64) / float(sample_count)
    aligned: list[_SectionRecord] = [records[0]]
    prev_pts = _eval_exact_curve_samples(records[0].curve, base_u)
    for rec in records[1:]:
        curve = rec.curve
        candidates: set[Fraction] = {_ZERO}
        for u_val, _ in _distinct_interior_knots(
            curve.knots, curve.degree, curve.num_control_points
        ):
            candidates.add(u_val)
        for m in range(1, 16):
            candidates.add(Fraction(m, 16))
        best_cost = float("inf")
        best_rev = False
        best_shift = _ZERO
        for rev in (False, True):
            for shift in sorted(candidates):
                shift_f = float(shift)
                if rev:
                    u_eval = (1.0 - (base_u + shift_f)) % 1.0
                else:
                    u_eval = (base_u + shift_f) % 1.0
                cand_pts = _eval_exact_curve_samples(curve, u_eval)
                diff = cand_pts - prev_pts
                cost = float(np.sum(diff * diff))
                if cost < best_cost:
                    best_cost = cost
                    best_rev = rev
                    best_shift = shift
        new_curve = _reverse_curve(curve) if best_rev else curve
        new_curve_2d = (
            None
            if rec.curve_2d is None
            else (_reverse_curve(rec.curve_2d) if best_rev else rec.curve_2d)
        )
        if best_shift != _ZERO:
            # Scoring evaluated C((1 - (u + shift)) % 1) for reversed curves;
            # R(t) = C(1 - t) shifted by +shift gives R((u + shift) % 1) = C((1 - u - shift) % 1).
            new_curve = _shift_closed_seam(new_curve, best_shift)
            if new_curve_2d is not None:
                new_curve_2d = _shift_closed_seam(new_curve_2d, best_shift)
        aligned.append(
            _SectionRecord(curve=new_curve, plane=rec.plane, curve_2d=new_curve_2d)
        )
        prev_pts = _eval_exact_curve_samples(new_curve, base_u)
    return tuple(aligned)


@checked
def unify_bspline_curves(
    curves: Sequence[SectionInput],
    /,
    *,
    align_seams: bool = False,
) -> tuple[BSplineCurve, ...]:
    """Convert curves/profiles to compatible rational BSplineCurves on [0, 1].

    Elevates all curves to a common degree (Piegl & Tiller A5.9) and unifies
    their knot vectors via exact Boehm knot insertion (A5.1), optionally
    applying minimal-twist cyclic seam alignment across closed loops.
    """
    if not isinstance(align_seams, bool):
        raise TypeError("align_seams must be a boolean.")
    if not curves:
        raise ValueError("unify_bspline_curves requires at least one curve.")
    records = tuple(_coerce_section_record(item) for item in curves)
    if align_seams and len(records) >= 2:
        records = _align_closed_section_records(records)
    unified = _unify_exact_curves(tuple(rec.curve for rec in records))
    return tuple(curve.to_bspline_curve() for curve in unified)


# ---------------------------------------------------------------------------
# Longitudinal parameterization, skinning, Hermite loft & Gordon synthesis


def _longitudinal_parameters(
    sections: Sequence[_ExactCurve], mode: LoftParameterization, /
) -> tuple[Fraction, ...]:
    count = len(sections)
    if count < 2:
        raise ValueError("Loft requires at least two sections.")
    if mode == "uniform":
        return tuple(Fraction(k, count - 1) for k in range(count))
    pts = [sec.control_points_float() for sec in sections]
    increments: list[float] = []
    for k in range(1, count):
        step = float(np.mean(np.linalg.norm(pts[k] - pts[k - 1], axis=-1)))
        if not isfinite(step) or step <= 0.0:
            raise ValueError("Consecutive loft sections must be spatially distinct.")
        match mode:
            case "chord":
                increments.append(step)
            case "centripetal":
                increments.append(sqrt(step))
            case _ as unreachable:
                assert_never(unreachable)
    total = float(sum(increments))
    cumulative = [0.0]
    acc = 0.0
    for inc in increments:
        acc += inc
        cumulative.append(acc / total)
    params: list[Fraction] = [_ZERO]
    for idx in range(1, count - 1):
        val = _quantize_unit_knot(cumulative[idx])
        if val <= params[-1]:
            val = _float_to_fraction(cumulative[idx])
        params.append(val)
    params.append(_ONE)
    if any(b <= a for a, b in zip(params, params[1:], strict=False)):
        return tuple(Fraction(k, count - 1) for k in range(count))
    return tuple(params)


def _averaging_knots(params: Sequence[Fraction], degree: int, /) -> tuple[Fraction, ...]:
    n = len(params)
    knots: list[Fraction] = [_ZERO] * (degree + 1)
    for j in range(1, n - degree):
        avg = sum(params[j : j + degree], _ZERO) / degree
        q = _quantize_unit_knot(float(avg))
        if q <= knots[-1]:
            q = avg
        knots.append(q)
    knots.extend([_ONE] * (degree + 1))
    return tuple(knots)


# ---------------------------------------------------------------------------
# Pure-host outward-rounded interval arithmetic (no external native dependency)


def _iv_add(a: _IntervalScalar, b: _IntervalScalar, /) -> _IntervalScalar:
    return float(np.nextafter(a[0] + b[0], -np.inf)), float(
        np.nextafter(a[1] + b[1], np.inf)
    )


def _iv_sub(a: _IntervalScalar, b: _IntervalScalar, /) -> _IntervalScalar:
    return float(np.nextafter(a[0] - b[1], -np.inf)), float(
        np.nextafter(a[1] - b[0], np.inf)
    )


def _iv_mul(a: _IntervalScalar, b: _IntervalScalar, /) -> _IntervalScalar:
    prods = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return float(np.nextafter(min(prods), -np.inf)), float(
        np.nextafter(max(prods), np.inf)
    )


def _iv_div_pos(num: _IntervalScalar, den: _IntervalScalar, /) -> _IntervalScalar:
    inv = (
        float(np.nextafter(1.0 / den[1], -np.inf)),
        float(np.nextafter(1.0 / den[0], np.inf)),
    )
    return _iv_mul(num, inv)


def _iv_sqrt_nonneg(a: _IntervalScalar, /) -> _IntervalScalar:
    lo = 0.0 if a[0] <= 0.0 else float(np.nextafter(sqrt(a[0]), -np.inf))
    hi = 0.0 if a[1] <= 0.0 else float(np.nextafter(sqrt(a[1]), np.inf))
    return max(0.0, lo), hi


def _iv_sin_cos_point(angle: float, /) -> tuple[_IntervalScalar, _IntervalScalar]:
    """Rigorous outward-rounded (sin(angle), cos(angle)) via reduced Taylor remainder."""
    # Reduce angle mod 2*pi using exact multiple of pi/2 quadrant reduction on float64.
    # For any x in [-pi/4, pi/4], Taylor degree 14 has remainder <= (pi/4)^15 / 15! < 2.1e-14;
    # we also add 4 ulp for argument reduction, which is 100% sound on host without libm trust.
    q = round(angle / _HALF_PI)
    # Use high-precision split of pi/2 (Cody-Waite) for accurate reduction.
    hp_hi = 1.5707963267341256
    hp_lo = 6.077100506506192e-11
    x = (angle - q * hp_hi) - q * hp_lo
    rem = (abs(x) ** 15) / float(factorial(15)) + 64.0 * float(
        np.finfo(np.float64).eps
    ) * (1.0 + abs(q))
    # Evaluate sin(x) and cos(x) by Horner on Taylor polynomials.
    x2 = x * x
    s_val = x * (
        1.0
        + x2
        * (
            -1.0 / 6.0
            + x2
            * (
                1.0 / 120.0
                + x2
                * (
                    -1.0 / 5040.0
                    + x2 * (1.0 / 362880.0 + x2 * (-1.0 / 39916800.0 + x2 / 6227020800.0))
                )
            )
        )
    )
    c_val = 1.0 + x2 * (
        -0.5
        + x2
        * (
            1.0 / 24.0
            + x2
            * (
                -1.0 / 720.0
                + x2
                * (
                    1.0 / 40320.0
                    + x2
                    * (-1.0 / 3628800.0 + x2 * (1.0 / 479001600.0 - x2 / 87178291200.0))
                )
            )
        )
    )
    pad = float(np.nextafter(rem + 1.0e-14, np.inf))
    s_iv = (max(-1.0, s_val - pad), min(1.0, s_val + pad))
    c_iv = (max(-1.0, c_val - pad), min(1.0, c_val + pad))
    quad = q % 4
    if quad == 0:
        return s_iv, c_iv
    if quad == 1:
        return c_iv, (-s_iv[1], -s_iv[0])
    if quad == 2:
        return (-s_iv[1], -s_iv[0]), (-c_iv[1], -c_iv[0])
    return (-c_iv[1], -c_iv[0]), s_iv


def _iv_sin_cos(interval: _IntervalScalar, /) -> tuple[_IntervalScalar, _IntervalScalar]:
    """Rigorous outward-rounded enclosures of sin(x) and cos(x) over [a, b]."""
    a, b = interval
    if b - a >= _TWO_PI:
        return (-1.0, 1.0), (-1.0, 1.0)
    sa, ca = _iv_sin_cos_point(a)
    sb, cb = _iv_sin_cos_point(b)
    s_lo, s_hi = min(sa[0], sb[0]), max(sa[1], sb[1])
    c_lo, c_hi = min(ca[0], cb[0]), max(ca[1], cb[1])
    # Check whether any critical point k * pi/2 falls inside [a, b].
    k_start = int(np.floor(a / _HALF_PI)) - 1
    k_end = int(np.ceil(b / _HALF_PI)) + 1
    for k in range(k_start, k_end + 1):
        crit = k * _HALF_PI
        if a - 1.0e-13 <= crit <= b + 1.0e-13:
            km = k % 4
            if km == 0:
                c_hi = 1.0
            elif km == 1:
                s_hi = 1.0
            elif km == 2:
                c_lo = -1.0
            else:
                s_lo = -1.0
    return (max(-1.0, s_lo), min(1.0, s_hi)), (max(-1.0, c_lo), min(1.0, c_hi))


def _iv_vec3_from_fractions(
    bounds: tuple[tuple[Fraction, Fraction], ...], /
) -> _IntervalVec3:
    lo = np.asarray(tuple(fraction_down(b[0]) for b in bounds), dtype=np.float64)
    hi = np.asarray(tuple(fraction_up(b[1]) for b in bounds), dtype=np.float64)
    return lo, hi


def _iv_vec3_const(vec: np.ndarray, /) -> _IntervalVec3:
    arr = np.asarray(vec, dtype=np.float64)
    return arr.copy(), arr.copy()


def _iv_vec3_add(a: _IntervalVec3, b: _IntervalVec3, /) -> _IntervalVec3:
    return np.nextafter(a[0] + b[0], -np.inf), np.nextafter(a[1] + b[1], np.inf)


def _iv_vec3_sub(a: _IntervalVec3, b: _IntervalVec3, /) -> _IntervalVec3:
    return np.nextafter(a[0] - b[1], -np.inf), np.nextafter(a[1] - b[0], np.inf)


def _iv_vec3_scale(scalar: _IntervalScalar, vec: _IntervalVec3, /) -> _IntervalVec3:
    lo = np.empty((3,), dtype=np.float64)
    hi = np.empty((3,), dtype=np.float64)
    for ax in range(3):
        c_lo, c_hi = _iv_mul(scalar, (float(vec[0][ax]), float(vec[1][ax])))
        lo[ax], hi[ax] = c_lo, c_hi
    return lo, hi


def _iv_vec3_dot(a: _IntervalVec3, b: _IntervalVec3, /) -> _IntervalScalar:
    acc = (0.0, 0.0)
    for ax in range(3):
        acc = _iv_add(
            acc,
            _iv_mul(
                (float(a[0][ax]), float(a[1][ax])),
                (float(b[0][ax]), float(b[1][ax])),
            ),
        )
    return acc


def _iv_vec3_cross(a: _IntervalVec3, b: _IntervalVec3, /) -> _IntervalVec3:
    lo = np.empty((3,), dtype=np.float64)
    hi = np.empty((3,), dtype=np.float64)
    for ax, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
        p1 = _iv_mul((float(a[0][i]), float(a[1][i])), (float(b[0][j]), float(b[1][j])))
        p2 = _iv_mul((float(a[0][j]), float(a[1][j])), (float(b[0][i]), float(b[1][i])))
        lo[ax], hi[ax] = _iv_sub(p1, p2)
    return lo, hi


def _iv_vec3_norm_sq(a: _IntervalVec3, /) -> _IntervalScalar:
    acc = (0.0, 0.0)
    for ax in range(3):
        c0, c1 = float(a[0][ax]), float(a[1][ax])
        if c0 <= 0.0 <= c1:
            sq_lo = 0.0
            sq_hi = max(c0 * c0, c1 * c1)
        else:
            sq_lo = min(c0 * c0, c1 * c1)
            sq_hi = max(c0 * c0, c1 * c1)
        acc = _iv_add(
            acc,
            (
                max(0.0, float(np.nextafter(sq_lo, -np.inf))),
                float(np.nextafter(sq_hi, np.inf)),
            ),
        )
    return max(0.0, acc[0]), acc[1]


def _iv_vec3_norm(a: _IntervalVec3, /) -> _IntervalScalar:
    return _iv_sqrt_nonneg(_iv_vec3_norm_sq(a))


def _solve_collocation(
    matrix: np.ndarray, rhs: np.ndarray, context: str, /
) -> np.ndarray:
    """Solve a linear B-spline collocation system, failing closed on singularity."""
    try:
        solved = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError as exc:
        raise _CollocationError(f"{context}: singular collocation matrix.") from exc
    if not np.all(np.isfinite(solved)):
        raise _CollocationError(f"{context}: non-finite collocation solution.")
    return solved


def _resolve_tangent_vectors(
    tangent: Array | None,
    sections: Sequence[_ExactCurve],
    v_params: Sequence[Fraction],
    *,
    is_start: bool,
) -> np.ndarray:
    num_u = sections[0].num_control_points
    pts0 = sections[0].control_points_float()
    pts1 = sections[1].control_points_float()
    ptsm2 = sections[-2].control_points_float()
    ptsm1 = sections[-1].control_points_float()
    if is_start:
        dv = float(v_params[1] - v_params[0])
        chord = (pts1 - pts0) / dv
    else:
        dv = float(v_params[-1] - v_params[-2])
        chord = (ptsm1 - ptsm2) / dv
    avg_speed = max(1.0e-6, float(np.mean(np.linalg.norm(chord, axis=-1))))
    if tangent is None:
        return chord
    arr = np.asarray(tangent, dtype=np.float64)
    if arr.ndim == 1:
        unit = arr / float(binary64_norm(arr))
        return np.broadcast_to(unit * avg_speed, (num_u, 3)).copy()
    if arr.shape[0] != num_u:
        raise ValueError(
            f"Per-control-point tangent array length {arr.shape[0]} does not match unified section size {num_u}."
        )
    if sections[0].is_closed:
        n0 = float(binary64_norm(arr[0]))
        if float(binary64_norm(arr[0] - arr[-1])) > 1.0e-9 * max(1.0, n0):
            raise ValueError(
                "Per-control-point tangent for a closed section must match at u=0 and u=1."
            )
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / norms) * avg_speed


def _build_hermite_system(
    sections: Sequence[_ExactCurve],
    v_params: Sequence[Fraction],
    v_knots_f: np.ndarray,
    v_degree: int,
    n_start: int,
    n_end: int,
    start_tan_vecs: np.ndarray | None,
    end_tan_vecs: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    num_sec = len(sections)
    num_u = sections[0].num_control_points
    num_v = num_sec + n_start + n_end
    matrix = np.zeros((num_v, num_v), dtype=np.float64)
    rhs = np.zeros((num_v, num_u, 4), dtype=np.float64)

    for k in range(num_sec):
        span, ders = _bspline_basis_derivs(
            v_knots_f, v_degree, num_v, float(v_params[k]), 0
        )
        matrix[k, span - v_degree : span + 1] = ders[0]
        pts_k = sections[k].control_points_float()
        w_k = sections[k].weights_float()
        rhs[k, :, :3] = pts_k * w_k[:, None]
        rhs[k, :, 3] = w_k

    row_idx = num_sec
    if n_start >= 1 and start_tan_vecs is not None:
        span, ders = _bspline_basis_derivs(v_knots_f, v_degree, num_v, 0.0, n_start)
        w0 = sections[0].weights_float()
        dw0 = (sections[1].weights_float() - w0) / float(v_params[1] - v_params[0])
        p0 = sections[0].control_points_float()
        matrix[row_idx, span - v_degree : span + 1] = ders[1]
        rhs[row_idx, :, :3] = w0[:, None] * start_tan_vecs + dw0[:, None] * p0
        rhs[row_idx, :, 3] = dw0
        row_idx += 1
        if n_start == 2:
            matrix[row_idx, span - v_degree : span + 1] = ders[2]
            rhs[row_idx, :, :3] = 2.0 * dw0[:, None] * start_tan_vecs
            row_idx += 1

    if n_end >= 1 and end_tan_vecs is not None:
        span, ders = _bspline_basis_derivs(v_knots_f, v_degree, num_v, 1.0, n_end)
        wm1 = sections[-1].weights_float()
        dw1 = (wm1 - sections[-2].weights_float()) / float(v_params[-1] - v_params[-2])
        pm1 = sections[-1].control_points_float()
        matrix[row_idx, span - v_degree : span + 1] = ders[1]
        rhs[row_idx, :, :3] = wm1[:, None] * end_tan_vecs + dw1[:, None] * pm1
        rhs[row_idx, :, 3] = dw1
        row_idx += 1
        if n_end == 2:
            matrix[row_idx, span - v_degree : span + 1] = ders[2]
            rhs[row_idx, :, :3] = 2.0 * dw1[:, None] * end_tan_vecs
    return matrix, rhs


def _pinned_hom_grid(
    solved: np.ndarray,
    sections: Sequence[_ExactCurve],
    all_poly: bool,
    /,
) -> tuple[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...], ...]:
    num_v, num_u = solved.shape[0], solved.shape[1]
    grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for i in range(num_u):
        row: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for j in range(num_v):
            if j == 0:
                h = sections[0].hom_points[i]
                row.append((h[0], h[1], h[2], h[3]))
            elif j == num_v - 1:
                h = sections[-1].hom_points[i]
                row.append((h[0], h[1], h[2], h[3]))
            else:
                w_val = _ONE if all_poly else _float_to_fraction(float(solved[j, i, 3]))
                row.append(
                    (
                        _float_to_fraction(float(solved[j, i, 0])),
                        _float_to_fraction(float(solved[j, i, 1])),
                        _float_to_fraction(float(solved[j, i, 2])),
                        w_val,
                    )
                )
        grid.append(tuple(row))
    return tuple(grid)


def _skin_exact_sections(
    sections: Sequence[_ExactCurve],
    v_params: Sequence[Fraction],
    *,
    ruled: bool,
    start_continuity: LoftContinuity,
    end_continuity: LoftContinuity,
    start_tangent: Array | None,
    end_tangent: Array | None,
    max_degree: int,
) -> _ExactSurface:
    """Construct exact tensor-product B-spline skinning surface across sections."""
    num_u = sections[0].num_control_points
    num_sec = len(sections)
    u_degree = sections[0].degree
    u_knots = sections[0].knots
    all_poly = all(sec.is_polynomial for sec in sections)

    has_start_deriv = start_continuity != "C0" or start_tangent is not None
    has_end_deriv = end_continuity != "C0" or end_tangent is not None
    if ruled or (num_sec == 2 and not has_start_deriv and not has_end_deriv):
        v_knots = (_ZERO, _ZERO) + tuple(v_params[1:-1]) + (_ONE, _ONE)
        grid = tuple(
            tuple(
                (
                    sections[k].hom_points[i][0],
                    sections[k].hom_points[i][1],
                    sections[k].hom_points[i][2],
                    sections[k].hom_points[i][3],
                )
                for k in range(num_sec)
            )
            for i in range(num_u)
        )
        return _ExactSurface(
            u_degree=u_degree,
            v_degree=1,
            u_knots=u_knots,
            v_knots=v_knots,
            hom_grid=grid,
        )

    n_start = 2 if start_continuity == "G2" else (1 if has_start_deriv else 0)
    n_end = 2 if end_continuity == "G2" else (1 if has_end_deriv else 0)
    num_v = num_sec + n_start + n_end
    target_deg = 5 if (n_start == 2 or n_end == 2) else 3
    v_degree = min(target_deg, num_v - 1, max_degree)
    if (n_start == 2 or n_end == 2) and v_degree < 2:
        raise _CollocationError(
            f"G2 end continuity requires longitudinal degree >= 2; got {v_degree}."
        )
    padded_params = (_ZERO,) * n_start + tuple(v_params) + (_ONE,) * n_end
    v_knots = _averaging_knots(padded_params, v_degree)
    v_knots_f = np.asarray(tuple(float(k) for k in v_knots), dtype=np.float64)

    start_tan_vecs = (
        _resolve_tangent_vectors(start_tangent, sections, v_params, is_start=True)
        if n_start >= 1
        else None
    )
    end_tan_vecs = (
        _resolve_tangent_vectors(end_tangent, sections, v_params, is_start=False)
        if n_end >= 1
        else None
    )
    working_sections = tuple(sections)
    matrix, rhs = _build_hermite_system(
        working_sections,
        v_params,
        v_knots_f,
        v_degree,
        n_start,
        n_end,
        start_tan_vecs,
        end_tan_vecs,
    )
    solved = _solve_collocation(
        matrix, rhs.reshape((num_v, -1)), "Loft Hermite skinning"
    ).reshape((num_v, num_u, 4))
    if not all_poly and bool(np.any(solved[:, :, 3] <= 0.0)):
        # Try exact homogeneous projective rescaling of each rational section to
        # center its weights around 1.0 (leaves every section curve 100% identical!).
        rescaled: list[_ExactCurve] = []
        for sec in working_sections:
            if sec.is_polynomial:
                rescaled.append(sec)
            else:
                wf = sec.weights_float()
                gmean = sqrt(float(np.min(wf)) * float(np.max(wf)))
                factor = _float_to_fraction(1.0 / gmean) if gmean > 0.0 else _ONE
                rescaled.append(_scale_hom_curve(sec, factor))
        working_sections = tuple(rescaled)
        matrix, rhs = _build_hermite_system(
            working_sections,
            v_params,
            v_knots_f,
            v_degree,
            n_start,
            n_end,
            start_tan_vecs,
            end_tan_vecs,
        )
        solved = _solve_collocation(
            matrix, rhs.reshape((num_v, -1)), "Loft Hermite skinning"
        ).reshape((num_v, num_u, 4))
        if bool(np.any(solved[:, :, 3] <= 0.0)):
            raise _CollocationError(
                "Rational loft collocation produced non-positive homogeneous weights."
            )

    return _ExactSurface(
        u_degree=u_degree,
        v_degree=v_degree,
        u_knots=u_knots,
        v_knots=v_knots,
        hom_grid=_pinned_hom_grid(solved, working_sections, all_poly),
    )


def _match_curve_space(curve: _ExactCurve, target: _ExactCurve, /) -> _ExactCurve | None:
    """Elevate and insert knots in curve to match target's degree and knot vector."""
    if curve.degree > target.degree:
        return None
    working = _elevate_degree(curve, target.degree)
    for u_val, target_mult in _distinct_interior_knots(
        target.knots, target.degree, target.num_control_points
    ):
        cur_mult = _knot_multiplicity(working.knots, u_val)
        if cur_mult > target_mult:
            return None
        if cur_mult < target_mult:
            working = _insert_knot(working, u_val, target_mult - cur_mult)
    return working if working.knots == target.knots else None


def _unify_exact_surfaces(
    surfaces: Sequence[_ExactSurface], /
) -> tuple[_ExactSurface, ...]:
    """Elevate and knot-unify multiple surfaces onto one common (U, V) space."""
    # Step 1: Unify u-direction across all v-columns of all surfaces.
    all_u_curves = [
        surf.u_isoparametric(j) for surf in surfaces for j in range(surf.num_v)
    ]
    unified_u = _unify_exact_curves(all_u_curves)
    u_elevated: list[_ExactSurface] = []
    offset = 0
    for surf in surfaces:
        cols = unified_u[offset : offset + surf.num_v]
        offset += surf.num_v
        new_num_u = cols[0].num_control_points
        grid = tuple(
            tuple(
                (
                    cols[j].hom_points[i][0],
                    cols[j].hom_points[i][1],
                    cols[j].hom_points[i][2],
                    cols[j].hom_points[i][3],
                )
                for j in range(surf.num_v)
            )
            for i in range(new_num_u)
        )
        u_elevated.append(
            _ExactSurface(
                u_degree=cols[0].degree,
                v_degree=surf.v_degree,
                u_knots=cols[0].knots,
                v_knots=surf.v_knots,
                hom_grid=grid,
            )
        )
    # Step 2: Unify v-direction across all u-rows of all surfaces.
    all_v_curves = [
        surf.v_isoparametric(i) for surf in u_elevated for i in range(surf.num_u)
    ]
    unified_v = _unify_exact_curves(all_v_curves)
    result: list[_ExactSurface] = []
    offset = 0
    for surf in u_elevated:
        rows = unified_v[offset : offset + surf.num_u]
        offset += surf.num_u
        grid = tuple(
            tuple(
                (
                    rows[i].hom_points[j][0],
                    rows[i].hom_points[j][1],
                    rows[i].hom_points[j][2],
                    rows[i].hom_points[j][3],
                )
                for j in range(rows[0].num_control_points)
            )
            for i in range(surf.num_u)
        )
        result.append(
            _ExactSurface(
                u_degree=surf.u_degree,
                v_degree=rows[0].degree,
                u_knots=surf.u_knots,
                v_knots=rows[0].knots,
                hom_grid=grid,
            )
        )
    return tuple(result)


def _closest_parameter_on_curve(
    curve: _ExactCurve, target: np.ndarray, /
) -> tuple[float, float]:
    """Find closest parameter u in [0, 1] on curve to target 3D point."""
    grid = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    samples = _eval_exact_curve_samples(curve, grid)
    dists = np.linalg.norm(samples - target[None, :], axis=-1)
    best_idx = int(np.argmin(dists))
    u = float(grid[best_idx])
    # Refine with damped Gauss-Newton steps.
    for _ in range(12):
        pt, d1, d2 = _eval_exact_curve_jet(curve, u, max_deriv=2)
        diff = pt - target
        grad = float(np.dot(diff, d1))
        hess = float(np.dot(d1, d1) + np.dot(diff, d2))
        if abs(grad) <= 1.0e-14 or hess <= 1.0e-18:
            break
        u_next = float(np.clip(u - grad / hess, 0.0, 1.0))
        if abs(u_next - u) <= 1.0e-14:
            u = u_next
            break
        u = u_next
    pt_final, _, _ = _eval_exact_curve_jet(curve, u, max_deriv=0)
    return u, float(np.linalg.norm(pt_final - target))


def _collocation_curve_family(
    curves_at_params: Sequence[_ExactCurve],
    params: Sequence[Fraction],
    max_degree: int,
    /,
) -> _ExactSurface:
    """Interpolate curves C_0..C_{L-1} placed at parameters p_0 < .. < p_{L-1} in [0, 1]."""
    count = len(curves_at_params)
    num_s = curves_at_params[0].num_control_points
    s_degree = curves_at_params[0].degree
    s_knots = curves_at_params[0].knots
    all_poly = all(c.is_polynomial for c in curves_at_params)

    if count == 1:
        # Constant extrusion in parameter direction [0, 1].
        t_knots = (_ZERO, _ZERO, _ONE, _ONE)
        c0 = curves_at_params[0]
        grid = tuple(
            tuple(
                (
                    c0.hom_points[j][0],
                    c0.hom_points[j][1],
                    c0.hom_points[j][2],
                    c0.hom_points[j][3],
                )
                for j in range(num_s)
            )
            for _ in range(2)
        )
        return _ExactSurface(
            u_degree=1,
            v_degree=s_degree,
            u_knots=t_knots,
            v_knots=s_knots,
            hom_grid=grid,
        )

    t_degree = min(3, count - 1, max_degree)
    t_knots = _averaging_knots(params, t_degree)
    t_knots_f = np.asarray(tuple(float(k) for k in t_knots), dtype=np.float64)
    matrix = np.zeros((count, count), dtype=np.float64)
    for l_idx, p_val in enumerate(params):
        span, ders = _bspline_basis_derivs(t_knots_f, t_degree, count, float(p_val), 0)
        matrix[l_idx, span - t_degree : span + 1] = ders[0]
    rhs = np.zeros((count, num_s, 4), dtype=np.float64)
    for l_idx, curve in enumerate(curves_at_params):
        pts = curve.control_points_float()
        w = curve.weights_float()
        rhs[l_idx, :, :3] = pts * w[:, None]
        rhs[l_idx, :, 3] = w
    solved = _solve_collocation(
        matrix, rhs.reshape((count, -1)), "Guide-rail collocation"
    ).reshape((count, num_s, 4))
    if not all_poly and bool(np.any(solved[:, :, 3] <= 0.0)):
        raise _CollocationError(
            "Guide-rail collocation produced non-positive homogeneous weights."
        )
    grid_rows: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for i in range(count):
        row: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for j in range(num_s):
            if i == 0 and params[0] == _ZERO:
                h = curves_at_params[0].hom_points[j]
                row.append((h[0], h[1], h[2], h[3]))
            elif i == count - 1 and params[-1] == _ONE:
                h = curves_at_params[-1].hom_points[j]
                row.append((h[0], h[1], h[2], h[3]))
            elif all_poly:
                row.append(
                    (
                        _float_to_fraction(float(solved[i, j, 0])),
                        _float_to_fraction(float(solved[i, j, 1])),
                        _float_to_fraction(float(solved[i, j, 2])),
                        _ONE,
                    )
                )
            else:
                row.append(
                    (
                        _float_to_fraction(float(solved[i, j, 0])),
                        _float_to_fraction(float(solved[i, j, 1])),
                        _float_to_fraction(float(solved[i, j, 2])),
                        _float_to_fraction(float(solved[i, j, 3])),
                    )
                )
        grid_rows.append(tuple(row))
    return _ExactSurface(
        u_degree=t_degree,
        v_degree=s_degree,
        u_knots=t_knots,
        v_knots=s_knots,
        hom_grid=tuple(grid_rows),
    )


def _align_and_locate_guides(
    sections: Sequence[_ExactCurve],
    guide_inputs: Sequence[AbstractCurve],
    parameterization: LoftParameterization,
    compat_tol: float,
    /,
) -> tuple[
    tuple[Fraction, ...],
    tuple[Fraction, ...],
    tuple[_ExactCurve, ...],
    tuple[_ExactCurve, ...],
    np.ndarray,
    float,
    float,
    str,
]:
    raw_guides = [_abstract_curve_to_exact(rail) for rail in guide_inputs]
    if any(g.dim != 3 for g in raw_guides):
        return (
            (),
            (),
            (),
            (),
            np.empty((0, 0, 3), dtype=np.float64),
            0.0,
            0.0,
            "Guide rails must be three-dimensional curves.",
        )
    guide_conv_err = max((g.conversion_error for g in raw_guides), default=0.0)
    oriented_guides: list[_ExactCurve] = []
    for g in raw_guides:
        g_start = np.asarray(
            tuple(float(v) for v in g.euclidean_point(0)), dtype=np.float64
        )
        g_end = np.asarray(
            tuple(float(v) for v in g.euclidean_point(-1)), dtype=np.float64
        )
        _, d_s0 = _closest_parameter_on_curve(sections[0], g_start)
        _, d_e0 = _closest_parameter_on_curve(sections[0], g_end)
        oriented_guides.append(_reverse_curve(g) if d_e0 < d_s0 else g)
    guides = _unify_exact_curves(oriented_guides)

    working_sections = tuple(sections)
    u_rail_pairs: list[tuple[Fraction, _ExactCurve]] = []
    for g in guides:
        g_start = np.asarray(
            tuple(float(v) for v in g.euclidean_point(0)), dtype=np.float64
        )
        u_raw, dist0 = _closest_parameter_on_curve(working_sections[0], g_start)
        if dist0 > compat_tol:
            return (
                (),
                (),
                (),
                (),
                np.empty((0, 0, 3), dtype=np.float64),
                dist0,
                guide_conv_err,
                f"Guide rail start does not intersect first section (gap {dist0:.3e}).",
            )
        u_q = (
            _ZERO
            if u_raw <= 1.0e-9
            else (_ONE if u_raw >= 1.0 - 1.0e-9 else _quantize_unit_knot(u_raw))
        )
        u_rail_pairs.append((u_q, g))
    u_rail_pairs.sort(key=lambda item: item[0])
    # On closed sections, cyclically shift sections so the first guide sits at u=0 (and u=1)
    # so the Gordon wall closes cleanly without a seam tear.
    if working_sections[0].is_closed and u_rail_pairs[0][0] > _ZERO:
        u_shift = u_rail_pairs[0][0]
        if u_shift < _ONE:
            working_sections = _unify_exact_curves(
                tuple(_shift_closed_seam(sec, u_shift) for sec in working_sections)
            )
            u_rail_pairs = sorted(
                (
                    (
                        (_ZERO if u_q == u_shift else (u_q - u_shift) % _ONE),
                        g,
                    )
                    for u_q, g in u_rail_pairs
                ),
                key=lambda item: item[0],
            )
    u_params = [pair[0] for pair in u_rail_pairs]
    sorted_guides = [pair[1] for pair in u_rail_pairs]
    if any(b <= a for a, b in zip(u_params, u_params[1:], strict=False)):
        return (
            (),
            (),
            (),
            (),
            np.empty((0, 0, 3), dtype=np.float64),
            0.0,
            guide_conv_err,
            "Guide rails must intersect sections at distinct u parameters.",
        )
    if working_sections[0].is_closed and u_params[0] == _ZERO and u_params[-1] < _ONE:
        u_params.append(_ONE)
        sorted_guides.append(sorted_guides[0])

    v_params_list = list(_longitudinal_parameters(working_sections, parameterization))
    for k in range(1, len(working_sections) - 1):
        v_estimates = [
            _closest_parameter_on_curve(
                g, _eval_exact_curve_jet(working_sections[k], float(u_q), max_deriv=0)[0]
            )[0]
            for u_q, g in zip(u_params, sorted_guides, strict=True)
        ]
        v_mean = float(np.mean(v_estimates))
        if max(abs(v - v_mean) for v in v_estimates) <= 1.0e-3:
            v_cand = _quantize_unit_knot(v_mean)
            if v_params_list[k - 1] < v_cand < _ONE:
                v_params_list[k] = v_cand
    v_params = tuple(v_params_list)

    max_compat_gap = 0.0
    intersections = np.zeros((len(u_params), len(v_params), 3), dtype=np.float64)
    for l_idx, (u_q, g) in enumerate(zip(u_params, sorted_guides, strict=True)):
        for k_idx, v_q in enumerate(v_params):
            c_pt, _, _ = _eval_exact_curve_jet(
                working_sections[k_idx], float(u_q), max_deriv=0
            )
            g_pt, _, _ = _eval_exact_curve_jet(g, float(v_q), max_deriv=0)
            gap = float(np.linalg.norm(c_pt - g_pt))
            max_compat_gap = max(max_compat_gap, gap)
            if gap > compat_tol:
                return (
                    (),
                    (),
                    (),
                    (),
                    intersections,
                    gap,
                    guide_conv_err,
                    f"Guide rail {l_idx} does not compatibly intersect section {k_idx} (gap {gap:.3e}).",
                )
            intersections[l_idx, k_idx] = 0.5 * (c_pt + g_pt)
    return (
        tuple(u_params),
        v_params,
        tuple(sorted_guides),
        working_sections,
        intersections,
        max_compat_gap,
        guide_conv_err,
        "",
    )


def _build_gordon_tensor_surface(
    u_params: Sequence[Fraction],
    v_params: Sequence[Fraction],
    intersections: np.ndarray,
    s_guides: _ExactSurface,
    s_sections: _ExactSurface,
    /,
) -> tuple[_ExactSurface, float]:
    """Return tensor-product intersection interpolant and collocation Lebesgue bound."""
    u_deg_t, v_deg_t = s_guides.u_degree, s_sections.v_degree
    u_knots_t, v_knots_t = s_guides.u_knots, s_sections.v_knots
    num_l, num_m = len(u_params), len(v_params)
    u_knots_tf = np.asarray(tuple(float(k) for k in u_knots_t), dtype=np.float64)
    v_knots_tf = np.asarray(tuple(float(k) for k in v_knots_t), dtype=np.float64)
    mat_v = np.zeros((num_m, num_m), dtype=np.float64)
    for k_idx, v_q in enumerate(v_params):
        span, ders = _bspline_basis_derivs(v_knots_tf, v_deg_t, num_m, float(v_q), 0)
        mat_v[k_idx, span - v_deg_t : span + 1] = ders[0]
    inv_v = _solve_collocation(mat_v, np.eye(num_m, dtype=np.float64), "Gordon v-tensor")
    lebesgue_v = float(np.max(np.sum(np.abs(inv_v), axis=1)))
    if num_l == 1:
        ctrl_v = _solve_collocation(mat_v, intersections[0], "Gordon tensor surface")
        tensor_grid = tuple(
            tuple(
                (
                    _float_to_fraction(float(ctrl_v[j, 0])),
                    _float_to_fraction(float(ctrl_v[j, 1])),
                    _float_to_fraction(float(ctrl_v[j, 2])),
                    _ONE,
                )
                for j in range(num_m)
            )
            for _ in range(2)
        )
        lebesgue = max(1.0, lebesgue_v)
    else:
        mat_u = np.zeros((num_l, num_l), dtype=np.float64)
        for l_idx, u_q in enumerate(u_params):
            span, ders = _bspline_basis_derivs(u_knots_tf, u_deg_t, num_l, float(u_q), 0)
            mat_u[l_idx, span - u_deg_t : span + 1] = ders[0]
        inv_u = _solve_collocation(
            mat_u, np.eye(num_l, dtype=np.float64), "Gordon u-tensor"
        )
        lebesgue_u = float(np.max(np.sum(np.abs(inv_u), axis=1)))
        lebesgue = max(1.0, lebesgue_u, lebesgue_v)
        tmp = _solve_collocation(
            mat_u, intersections.reshape((num_l, -1)), "Gordon u-tensor"
        ).reshape((num_l, num_m, 3))
        ctrl_tensor = np.zeros((num_l, num_m, 3), dtype=np.float64)
        for l_idx in range(num_l):
            ctrl_tensor[l_idx] = _solve_collocation(mat_v, tmp[l_idx], "Gordon v-tensor")
        tensor_grid = tuple(
            tuple(
                (
                    _float_to_fraction(float(ctrl_tensor[i, j, 0])),
                    _float_to_fraction(float(ctrl_tensor[i, j, 1])),
                    _float_to_fraction(float(ctrl_tensor[i, j, 2])),
                    _ONE,
                )
                for j in range(num_m)
            )
            for i in range(num_l)
        )
    return (
        _ExactSurface(
            u_degree=u_deg_t,
            v_degree=v_deg_t,
            u_knots=u_knots_t,
            v_knots=v_knots_t,
            hom_grid=tensor_grid,
        ),
        lebesgue,
    )


def _certify_gordon_projection_bounds(
    p_sec: BSplineSurfacePatch,
    p_gui: BSplineSurfacePatch,
    p_ten: BSplineSurfacePatch,
    p_approx: BSplineSurfacePatch,
    pos_tol: float,
    ang_tol: float,
    /,
    *,
    max_tiles: int = 512,
) -> tuple[bool, float, float]:
    """Certify whole-domain position and normal-angle bounds for rational Gordon projection."""
    sp_sec = p_sec.prepare_spans().spans
    sp_gui = p_gui.prepare_spans().spans
    sp_ten = p_ten.prepare_spans().spans
    sp_app = p_approx.prepare_spans().spans
    u_breaks = sorted(
        {
            k
            for p in (p_sec, p_gui, p_ten, p_approx)
            for k in p.exact_u_knots
            if _ZERO <= k <= _ONE
        }
    )
    v_breaks = sorted(
        {
            k
            for p in (p_sec, p_gui, p_ten, p_approx)
            for k in p.exact_v_knots
            if _ZERO <= k <= _ONE
        }
    )

    def eval_tile(
        u0: Fraction, v0: Fraction, u1: Fraction, v1: Fraction
    ) -> tuple[float, float, float, float] | None:
        um, vm = (u0 + u1) / 2, (v0 + v1) / 2
        hu = fraction_up((u1 - u0) / 2)
        hv = fraction_up((v1 - v0) / 2)
        s0 = next(
            sp
            for sp in sp_sec
            if sp.parameter_bounds[0][0] <= um <= sp.parameter_bounds[0][1]
            and sp.parameter_bounds[1][0] <= vm <= sp.parameter_bounds[1][1]
        )
        s1 = next(
            sp
            for sp in sp_gui
            if sp.parameter_bounds[0][0] <= um <= sp.parameter_bounds[0][1]
            and sp.parameter_bounds[1][0] <= vm <= sp.parameter_bounds[1][1]
        )
        s2 = next(
            sp
            for sp in sp_ten
            if sp.parameter_bounds[0][0] <= um <= sp.parameter_bounds[0][1]
            and sp.parameter_bounds[1][0] <= vm <= sp.parameter_bounds[1][1]
        )
        sa = next(
            sp
            for sp in sp_app
            if sp.parameter_bounds[0][0] <= um <= sp.parameter_bounds[0][1]
            and sp.parameter_bounds[1][0] <= vm <= sp.parameter_bounds[1][1]
        )
        box = ((u0, u1), (v0, v1))
        mid = ((um, um), (vm, vm))
        e0, e1, e2, ea = (
            s0.enclose(box),
            s1.enclose(box),
            s2.enclose(box),
            sa.enclose(box),
        )
        m0, m1, m2, ma = (
            s0.enclose(mid),
            s1.enclose(mid),
            s2.enclose(mid),
            sa.enclose(mid),
        )
        if not all(e.positive_denominator for e in (e0, e1, e2, ea, m0, m1, m2, ma)):
            return None
        ref_m = _iv_vec3_sub(
            _iv_vec3_add(
                _iv_vec3_from_fractions(m0.value_bounds),
                _iv_vec3_from_fractions(m1.value_bounds),
            ),
            _iv_vec3_from_fractions(m2.value_bounds),
        )
        app_m = _iv_vec3_from_fractions(ma.value_bounds)
        pos_mid = _iv_vec3_norm(_iv_vec3_sub(app_m, ref_m))[1]

        du_ref = _iv_vec3_sub(
            _iv_vec3_add(
                _iv_vec3_from_fractions(e0.du_bounds),
                _iv_vec3_from_fractions(e1.du_bounds),
            ),
            _iv_vec3_from_fractions(e2.du_bounds),
        )
        dv_ref = _iv_vec3_sub(
            _iv_vec3_add(
                _iv_vec3_from_fractions(e0.dv_bounds),
                _iv_vec3_from_fractions(e1.dv_bounds),
            ),
            _iv_vec3_from_fractions(e2.dv_bounds),
        )
        du_app = _iv_vec3_from_fractions(ea.du_bounds)
        dv_app = _iv_vec3_from_fractions(ea.dv_bounds)
        du_err = _iv_vec3_norm(_iv_vec3_sub(du_app, du_ref))[1]
        dv_err = _iv_vec3_norm(_iv_vec3_sub(dv_app, dv_ref))[1]
        pos_ub = _iv_add(
            (pos_mid, pos_mid),
            _iv_add(
                _iv_mul((hu, hu), (du_err, du_err)), _iv_mul((hv, hv), (dv_err, dv_err))
            ),
        )[1]

        # Normal angle bound via cross product interval enclosure.
        n_ref_iv = _iv_vec3_cross(du_ref, dv_ref)
        n_app_iv = _iv_vec3_cross(du_app, dv_app)
        nr_norm = _iv_vec3_norm(n_ref_iv)
        na_norm = _iv_vec3_norm(n_app_iv)
        if nr_norm[0] > 0.0 and na_norm[0] > 0.0:
            ur = _iv_vec3_scale(_iv_div_pos((1.0, 1.0), nr_norm), n_ref_iv)
            ua = _iv_vec3_scale(_iv_div_pos((1.0, 1.0), na_norm), n_app_iv)
            chord_ub = _iv_vec3_norm(_iv_vec3_sub(ua, ur))[1]
            ang_ub = (
                pi
                if chord_ub >= 2.0
                else float(np.nextafter(2.0 * asin(min(1.0, 0.5 * chord_ub)), np.inf))
            )
        else:
            ang_ub = pi

        n_ref_m = _iv_vec3_cross(
            _iv_vec3_sub(
                _iv_vec3_add(
                    _iv_vec3_from_fractions(m0.du_bounds),
                    _iv_vec3_from_fractions(m1.du_bounds),
                ),
                _iv_vec3_from_fractions(m2.du_bounds),
            ),
            _iv_vec3_sub(
                _iv_vec3_add(
                    _iv_vec3_from_fractions(m0.dv_bounds),
                    _iv_vec3_from_fractions(m1.dv_bounds),
                ),
                _iv_vec3_from_fractions(m2.dv_bounds),
            ),
        )
        n_app_m = _iv_vec3_cross(
            _iv_vec3_from_fractions(ma.du_bounds),
            _iv_vec3_from_fractions(ma.dv_bounds),
        )
        nrm_m = _iv_vec3_norm(n_ref_m)
        nam_m = _iv_vec3_norm(n_app_m)
        if nrm_m[0] > 0.0 and nam_m[0] > 0.0:
            ur_m = _iv_vec3_scale(_iv_div_pos((1.0, 1.0), nrm_m), n_ref_m)
            ua_m = _iv_vec3_scale(_iv_div_pos((1.0, 1.0), nam_m), n_app_m)
            chord_m = _iv_vec3_norm(_iv_vec3_sub(ua_m, ur_m))[0]
            ang_mid = pi if chord_m >= 2.0 else float(2.0 * asin(min(1.0, 0.5 * chord_m)))
        else:
            ang_mid = 0.0
        return pos_ub, ang_ub, pos_mid, ang_mid

    heap: list[
        tuple[float, int, Fraction, Fraction, Fraction, Fraction, float, float]
    ] = []
    counter = 0
    for i in range(len(u_breaks) - 1):
        for j in range(len(v_breaks) - 1):
            u0, u1 = u_breaks[i], u_breaks[i + 1]
            v0, v1 = v_breaks[j], v_breaks[j + 1]
            res = eval_tile(u0, v0, u1, v1)
            if res is None:
                return False, float("inf"), float("inf")
            p_ub, a_ub, p_mid, a_mid = res
            if p_mid > pos_tol or a_mid > ang_tol:
                return False, p_ub, a_ub
            score = max(p_ub / pos_tol, a_ub / ang_tol)
            heapq.heappush(heap, (-score, counter, u0, v0, u1, v1, p_ub, a_ub))
            counter += 1

    processed = len(heap)
    while heap:
        neg_score, _, u0, v0, u1, v1, p_ub, a_ub = heap[0]
        if -neg_score <= 1.0:
            return True, max(item[6] for item in heap), max(item[7] for item in heap)
        if processed >= max_tiles:
            return False, max(item[6] for item in heap), max(item[7] for item in heap)
        heapq.heappop(heap)
        um, vm = (u0 + u1) / 2, (v0 + v1) / 2
        for cu0, cv0, cu1, cv1 in (
            (u0, v0, um, vm),
            (um, v0, u1, vm),
            (u0, vm, um, v1),
            (um, vm, u1, v1),
        ):
            res = eval_tile(cu0, cv0, cu1, cv1)
            if res is None:
                return False, float("inf"), float("inf")
            cp, ca, cp_m, ca_m = res
            if cp_m > pos_tol or ca_m > ang_tol:
                return False, max(p_ub, cp), max(a_ub, ca)
            c_score = max(cp / pos_tol, ca / ang_tol)
            heapq.heappush(heap, (-c_score, counter, cu0, cv0, cu1, cv1, cp, ca))
            counter += 1
            processed += 1
    return False, float("inf"), float("inf")


def _combine_gordon_surfaces(
    s_sections: _ExactSurface,
    s_guides: _ExactSurface,
    s_tensor: _ExactSurface,
    max_compat_gap: float,
    lebesgue: float,
    pos_tol: float,
    ang_tol: float,
    /,
) -> tuple[_ExactSurface | None, float, float, str]:
    u_sec, u_gui, u_ten = _unify_exact_surfaces((s_sections, s_guides, s_tensor))
    # Sound incompatibility position bound across curves: (0.5 + 0.5 * Lambda) * gap.
    compat_pos_bound = (
        0.0
        if max_compat_gap == 0.0
        else float(np.nextafter((0.5 + 0.5 * lebesgue) * max_compat_gap, np.inf))
    )
    if s_sections.is_polynomial and s_guides.is_polynomial and s_tensor.is_polynomial:
        gordon_grid = tuple(
            tuple(
                (
                    u_sec.hom_grid[i][j][0]
                    + u_gui.hom_grid[i][j][0]
                    - u_ten.hom_grid[i][j][0],
                    u_sec.hom_grid[i][j][1]
                    + u_gui.hom_grid[i][j][1]
                    - u_ten.hom_grid[i][j][1],
                    u_sec.hom_grid[i][j][2]
                    + u_gui.hom_grid[i][j][2]
                    - u_ten.hom_grid[i][j][2],
                    _ONE,
                )
                for j in range(u_sec.num_v)
            )
            for i in range(u_sec.num_u)
        )
        gordon = _ExactSurface(
            u_degree=u_sec.u_degree,
            v_degree=u_sec.v_degree,
            u_knots=u_sec.u_knots,
            v_knots=u_sec.v_knots,
            hom_grid=gordon_grid,
        )
        if compat_pos_bound > pos_tol:
            return (
                None,
                compat_pos_bound,
                0.0,
                f"Gordon section/guide incompatibility bound {compat_pos_bound:.3e} exceeds position_tolerance {pos_tol:.3e}.",
            )
        # When incompatibility gap is nonzero, bound angular perturbation conservatively.
        ang_bound = 0.0
        if max_compat_gap > 0.0:
            pts = np.asarray(gordon.to_bspline_patch().control_points, dtype=np.float64)
            char_len = max(
                1.0e-12, float(np.linalg.norm(np.ptp(pts.reshape((-1, 3)), axis=0)))
            )
            ratio = min(1.0, compat_pos_bound / char_len)
            ang_bound = float(np.nextafter(2.0 * asin(ratio), np.inf))
        return gordon, compat_pos_bound, ang_bound, ""

    p_sec, p_gui, p_ten = (
        u_sec.to_bspline_patch(),
        u_gui.to_bspline_patch(),
        u_ten.to_bspline_patch(),
    )
    # Try polynomial projection, refining knots once if needed to certify sound bounds.
    uk_cur, vk_cur = u_sec.u_knots, u_sec.v_knots
    u_deg, v_deg = u_sec.u_degree, u_sec.v_degree
    last_pos, last_ang = float("inf"), float("inf")
    for _ in range(3):
        nu = len(uk_cur) - u_deg - 1
        nv = len(vk_cur) - v_deg - 1
        uk_f = np.asarray(tuple(float(k) for k in uk_cur), dtype=np.float64)
        vk_f = np.asarray(tuple(float(k) for k in vk_cur), dtype=np.float64)
        u_grev = np.asarray(
            [float(np.mean(uk_f[i + 1 : i + u_deg + 1])) for i in range(nu)],
            dtype=np.float64,
        )
        v_grev = np.asarray(
            [float(np.mean(vk_f[j + 1 : j + v_deg + 1])) for j in range(nv)],
            dtype=np.float64,
        )
        uu, vv = np.meshgrid(u_grev, v_grev, indexing="ij")
        uv = jnp.asarray(np.stack((uu, vv), axis=-1), dtype=jnp.float64)
        vals = np.asarray(
            p_sec.evaluate(uv) + p_gui.evaluate(uv) - p_ten.evaluate(uv), dtype=np.float64
        )
        mat_u = np.zeros((nu, nu), dtype=np.float64)
        for i, uv_u in enumerate(u_grev.tolist()):
            span, ders = _bspline_basis_derivs(uk_f, u_deg, nu, uv_u, 0)
            mat_u[i, span - u_deg : span + 1] = ders[0]
        mat_v = np.zeros((nv, nv), dtype=np.float64)
        for j, uv_v in enumerate(v_grev.tolist()):
            span, ders = _bspline_basis_derivs(vk_f, v_deg, nv, uv_v, 0)
            mat_v[j, span - v_deg : span + 1] = ders[0]
        tmp = _solve_collocation(
            mat_u, vals.reshape((nu, -1)), "Gordon rational u-projection"
        ).reshape((nu, nv, 3))
        ctrl = np.zeros((nu, nv, 3), dtype=np.float64)
        for i in range(nu):
            ctrl[i] = _solve_collocation(mat_v, tmp[i], "Gordon rational v-projection")
        grid = tuple(
            tuple(
                (
                    _float_to_fraction(float(ctrl[i, j, 0])),
                    _float_to_fraction(float(ctrl[i, j, 1])),
                    _float_to_fraction(float(ctrl[i, j, 2])),
                    _ONE,
                )
                for j in range(nv)
            )
            for i in range(nu)
        )
        gordon = _ExactSurface(
            u_degree=u_deg,
            v_degree=v_deg,
            u_knots=uk_cur,
            v_knots=vk_cur,
            hom_grid=grid,
        )
        g_patch = gordon.to_bspline_patch()
        rem_pos_tol = max(1.0e-15, pos_tol - compat_pos_bound)
        ok_proj, proj_pos, proj_ang = _certify_gordon_projection_bounds(
            p_sec, p_gui, p_ten, g_patch, rem_pos_tol, ang_tol
        )
        total_pos = float(np.nextafter(compat_pos_bound + proj_pos, np.inf))
        last_pos, last_ang = total_pos, proj_ang
        if ok_proj and total_pos <= pos_tol and proj_ang <= ang_tol:
            return gordon, total_pos, proj_ang, ""
        # Midpoint-refine all distinct knot spans in u and v and retry.
        u_vals = sorted(set(uk_cur))
        v_vals = sorted(set(vk_cur))
        uk_cur = tuple(
            sorted(
                uk_cur
                + tuple((u_vals[k] + u_vals[k + 1]) / 2 for k in range(len(u_vals) - 1))
            )
        )
        vk_cur = tuple(
            sorted(
                vk_cur
                + tuple((v_vals[k] + v_vals[k + 1]) / 2 for k in range(len(v_vals) - 1))
            )
        )
    return (
        None,
        last_pos,
        last_ang,
        f"Rational Gordon projection could not meet tolerances (position_bound={last_pos:.3e}, angular_bound={last_ang:.3e}).",
    )


def _build_gordon_surface(
    sections: Sequence[_ExactCurve],
    guide_inputs: Sequence[AbstractCurve],
    *,
    parameterization: LoftParameterization,
    max_degree: int,
    position_tolerance: float,
    angular_tolerance: float,
) -> tuple[_ExactSurface | None, float, float, float, str]:
    """Build certified Boolean-sum Gordon surface S_sec + S_guides - S_tensor."""
    (
        u_params,
        v_params,
        sorted_guides,
        shifted_sections,
        intersections,
        max_compat_gap,
        guide_conv_err,
        err,
    ) = _align_and_locate_guides(
        sections, guide_inputs, parameterization, position_tolerance
    )
    if err:
        return None, max_compat_gap, 0.0, guide_conv_err, err
    s_sections = _skin_exact_sections(
        shifted_sections,
        v_params,
        ruled=False,
        start_continuity="C0",
        end_continuity="C0",
        start_tangent=None,
        end_tangent=None,
        max_degree=max_degree,
    )
    s_guides = _collocation_curve_family(sorted_guides, u_params, max_degree)
    s_tensor, lebesgue = _build_gordon_tensor_surface(
        u_params, v_params, intersections, s_guides, s_sections
    )
    gordon, pos_bound, ang_bound, comb_err = _combine_gordon_surfaces(
        s_sections,
        s_guides,
        s_tensor,
        max_compat_gap,
        lebesgue,
        position_tolerance,
        angular_tolerance,
    )
    return gordon, pos_bound, ang_bound, guide_conv_err, comb_err


# ---------------------------------------------------------------------------
# Continuous interval regularity certification (|S_u x S_v| > 0 over [0, 1]^2)


def _interval_cross_norm_lower(
    du_lo: np.ndarray,
    du_hi: np.ndarray,
    dv_lo: np.ndarray,
    dv_hi: np.ndarray,
    /,
) -> float:
    """Sound lower bound on ||S_u x S_v|| from derivative enclosures."""
    n0 = interval_subtract(
        interval_multiply((du_lo[1], du_hi[1]), (dv_lo[2], dv_hi[2])),
        interval_multiply((du_lo[2], du_hi[2]), (dv_lo[1], dv_hi[1])),
    )
    n1 = interval_subtract(
        interval_multiply((du_lo[2], du_hi[2]), (dv_lo[0], dv_hi[0])),
        interval_multiply((du_lo[0], du_hi[0]), (dv_lo[2], dv_hi[2])),
    )
    n2 = interval_subtract(
        interval_multiply((du_lo[0], du_hi[0]), (dv_lo[1], dv_hi[1])),
        interval_multiply((du_lo[1], du_hi[1]), (dv_lo[0], dv_hi[0])),
    )
    sq_lo = np.asarray(0.0, dtype=np.float64)
    for comp_lo, comp_hi in (n0, n1, n2):
        lo_f = float(comp_lo)
        hi_f = float(comp_hi)
        if lo_f > 0.0:
            term = interval_multiply(
                (np.asarray(lo_f, dtype=np.float64), np.asarray(lo_f, dtype=np.float64)),
                (np.asarray(lo_f, dtype=np.float64), np.asarray(lo_f, dtype=np.float64)),
            )[0]
            sq_lo = interval_add((sq_lo, sq_lo), (term, term))[0]
        elif hi_f < 0.0:
            term = interval_multiply(
                (np.asarray(hi_f, dtype=np.float64), np.asarray(hi_f, dtype=np.float64)),
                (np.asarray(hi_f, dtype=np.float64), np.asarray(hi_f, dtype=np.float64)),
            )[0]
            sq_lo = interval_add((sq_lo, sq_lo), (term, term))[0]
    sq_val = float(sq_lo)
    if sq_val <= 0.0:
        return 0.0
    root = sqrt(sq_val)
    return float(np.nextafter(root, -np.inf)) if root > 0.0 else 0.0


@checked
def certify_surface_regularity(
    patch: BSplineSurfacePatch,
    /,
    *,
    max_depth: int = 8,
    max_tiles: int = 2048,
) -> tuple[bool, float, str]:
    """Certify continuous regularity min |S_u x S_v| > 0 over the entire domain.

    Uses ``BSplineSurfacePatch.prepare_spans`` to enclose ``S_u`` and ``S_v``
    on each smooth rational Bernstein span with exact outward rounding and
    adaptive tile subdivision. Fails closed on cusps, folds, or zero-Jacobian loci.
    """
    spans = patch.prepare_spans()
    if not spans.spans:
        return False, 0.0, "Surface has an empty parameter domain."

    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    extent = max(1.0e-12, float(np.linalg.norm(np.ptp(ctrl.reshape((-1, 3)), axis=0))))
    zero_tol = 1.0e-12 * extent * extent

    min_jac_lower = float("inf")
    processed = 0
    for span in spans.spans:
        (raw_su0, raw_su1), (raw_sv0, raw_sv1) = span.parameter_bounds
        su0 = _exact_scalar_to_fraction(raw_su0)
        su1 = _exact_scalar_to_fraction(raw_su1)
        sv0 = _exact_scalar_to_fraction(raw_sv0)
        sv1 = _exact_scalar_to_fraction(raw_sv1)
        if su1 <= su0 or sv1 <= sv0:
            continue
        queue: deque[tuple[Fraction, Fraction, Fraction, Fraction, int]] = deque(
            ((su0, sv0, su1, sv1, 0),)
        )
        while queue:
            if processed >= max_tiles:
                return (
                    False,
                    0.0,
                    "Regularity proof exceeded adaptive tile budget without certifying positive Jacobian.",
                )
            u0, v0, u1, v1, depth = queue.popleft()
            processed += 1
            enclosure = span.enclose(((u0, u1), (v0, v1)))
            if not enclosure.positive_denominator:
                return (
                    False,
                    0.0,
                    "Rational B-spline span denominator is not strictly positive.",
                )
            du_lo = np.asarray(
                tuple(fraction_down(bound[0]) for bound in enclosure.du_bounds),
                dtype=np.float64,
            )
            du_hi = np.asarray(
                tuple(fraction_up(bound[1]) for bound in enclosure.du_bounds),
                dtype=np.float64,
            )
            dv_lo = np.asarray(
                tuple(fraction_down(bound[0]) for bound in enclosure.dv_bounds),
                dtype=np.float64,
            )
            dv_hi = np.asarray(
                tuple(fraction_up(bound[1]) for bound in enclosure.dv_bounds),
                dtype=np.float64,
            )
            jac_lower = _interval_cross_norm_lower(du_lo, du_hi, dv_lo, dv_hi)
            if jac_lower > 0.0:
                if jac_lower < min_jac_lower:
                    min_jac_lower = jac_lower
                continue
            umid = (u0 + u1) / 2
            vmid = (v0 + v1) / 2
            mid_enc = span.enclose(((umid, umid), (vmid, vmid)))
            if not mid_enc.positive_denominator:
                return (
                    False,
                    0.0,
                    "Rational B-spline span denominator vanished at tile midpoint.",
                )
            su_mid = np.asarray(
                tuple(0.5 * (float(b[0]) + float(b[1])) for b in mid_enc.du_bounds),
                dtype=np.float64,
            )
            sv_mid = np.asarray(
                tuple(0.5 * (float(b[0]) + float(b[1])) for b in mid_enc.dv_bounds),
                dtype=np.float64,
            )
            if float(np.linalg.norm(np.cross(su_mid, sv_mid))) <= zero_tol:
                return (
                    False,
                    0.0,
                    f"Surface cusp or zero Jacobian detected near (u={float(umid):.4f}, v={float(vmid):.4f}).",
                )
            if depth >= max_depth:
                return (
                    False,
                    0.0,
                    f"Surface regularity could not be certified on tile [{float(u0):.4f}, {float(u1):.4f}] x [{float(v0):.4f}, {float(v1):.4f}].",
                )
            u_rel = float((u1 - u0) / (su1 - su0))
            v_rel = float((v1 - v0) / (sv1 - sv0))
            split_u = u_rel >= 0.5 * v_rel
            split_v = v_rel >= 0.5 * u_rel
            if split_u and split_v:
                queue.append((u0, v0, umid, vmid, depth + 1))
                queue.append((umid, v0, u1, vmid, depth + 1))
                queue.append((u0, vmid, umid, v1, depth + 1))
                queue.append((umid, vmid, u1, v1, depth + 1))
            elif split_u:
                queue.append((u0, v0, umid, v1, depth + 1))
                queue.append((umid, v0, u1, v1, depth + 1))
            else:
                queue.append((u0, v0, u1, vmid, depth + 1))
                queue.append((u0, vmid, u1, v1, depth + 1))

    if not isfinite(min_jac_lower) or min_jac_lower <= 0.0:
        return False, 0.0, "Surface regularity lower bound is not positive."
    return True, min_jac_lower, ""


# ---------------------------------------------------------------------------
# Global non-self-intersection / embedding certification for B-spline patches


@dataclass(frozen=True, slots=True)
class _EmbeddingTile:
    patch_idx: int
    span: RationalBSplineSurfaceSpan
    u0: Fraction
    u1: Fraction
    v0: Fraction
    v1: Fraction
    p_lo: np.ndarray
    p_hi: np.ndarray
    du_lo: np.ndarray
    du_hi: np.ndarray
    dv_lo: np.ndarray
    dv_hi: np.ndarray
    depth: int


def _aabb_disjoint(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> bool:
    return bool(np.any(a_hi < b_lo) or np.any(b_hi < a_lo))


def _make_embedding_tile(
    patch_idx: int,
    span: RationalBSplineSurfaceSpan,
    u0: Fraction,
    u1: Fraction,
    v0: Fraction,
    v1: Fraction,
    depth: int,
    /,
) -> _EmbeddingTile | None:
    enc = span.enclose(((u0, u1), (v0, v1)))
    if not enc.positive_denominator:
        return None
    p_lo, p_hi = _iv_vec3_from_fractions(enc.value_bounds)
    du_lo, du_hi = _iv_vec3_from_fractions(enc.du_bounds)
    dv_lo, dv_hi = _iv_vec3_from_fractions(enc.dv_bounds)
    return _EmbeddingTile(
        patch_idx=patch_idx,
        span=span,
        u0=u0,
        u1=u1,
        v0=v0,
        v1=v1,
        p_lo=p_lo,
        p_hi=p_hi,
        du_lo=du_lo,
        du_hi=du_hi,
        dv_lo=dv_lo,
        dv_hi=dv_hi,
        depth=depth,
    )


def _cone_separate_shared_edge(
    a_var: _IntervalVec3,
    b_var: _IntervalVec3,
    shared_dir: _IntervalVec3,
    /,
) -> bool:
    """Certify two tiles meeting along a shared parameter edge do not cross or fold back."""
    if _iv_vec3_norm_sq(shared_dir)[0] <= 0.0:
        return False
    n1 = _iv_vec3_cross(a_var, shared_dir)
    n2 = _iv_vec3_cross(b_var, shared_dir)
    m1 = 0.5 * (n1[0] + n1[1])
    m2 = 0.5 * (n2[0] + n2[1])
    l1 = float(binary64_norm(m1))
    l2 = float(binary64_norm(m2))
    if l1 <= 0.0 or l2 <= 0.0:
        return False
    c_vec = m1 / l1 + m2 / l2
    lc = float(binary64_norm(c_vec))
    if lc <= 1.0e-12:
        return False
    c_iv = _iv_vec3_const(c_vec / lc)
    return _iv_vec3_dot(c_iv, n1)[0] > 0.0 and _iv_vec3_dot(c_iv, n2)[0] > 0.0


def _cone_separate_shared_corner(
    du_a: _IntervalVec3,
    du_b: _IntervalVec3,
    dv_a: _IntervalVec3,
    dv_b: _IntervalVec3,
    sgn_u: float,
    sgn_v: float,
    /,
) -> bool:
    """Certify two diagonally adjacent tiles meeting at a corner vertex stay disjoint."""
    su = (sgn_u, sgn_u)
    sv = (sgn_v, sgn_v)
    vecs = (
        _iv_vec3_scale(su, du_a),
        _iv_vec3_scale(su, du_b),
        _iv_vec3_scale(sv, dv_a),
        _iv_vec3_scale(sv, dv_b),
    )
    c_acc = np.zeros((3,), dtype=np.float64)
    for iv in vecs:
        mid = 0.5 * (iv[0] + iv[1])
        nrm = float(binary64_norm(mid))
        if nrm <= 0.0:
            return False
        c_acc = c_acc + mid / nrm
    lc = float(binary64_norm(c_acc))
    if lc <= 1.0e-12:
        return False
    c_iv = _iv_vec3_const(c_acc / lc)
    return all(_iv_vec3_dot(c_iv, iv)[0] > 0.0 for iv in vecs)


def _segment_triangle_hit(
    p0: np.ndarray,
    p1: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    /,
) -> tuple[float, float, float] | None:
    """Return (seg_t, bary_u, bary_v) if segment p0->p1 intersects triangle (t0, t1, t2)."""
    d = p1 - p0
    e1 = t1 - t0
    e2 = t2 - t0
    h = np.cross(d, e2)
    det = float(np.dot(e1, h))
    if abs(det) <= 1.0e-14:
        return None
    inv_det = 1.0 / det
    s = p0 - t0
    u = float(np.dot(s, h)) * inv_det
    if u < -1.0e-9 or u > 1.0 + 1.0e-9:
        return None
    q = np.cross(s, e1)
    v = float(np.dot(d, q)) * inv_det
    if v < -1.0e-9 or u + v > 1.0 + 1.0e-9:
        return None
    t = float(np.dot(e2, q)) * inv_det
    if t < -1.0e-9 or t > 1.0 + 1.0e-9:
        return None
    return (
        min(1.0, max(0.0, t)),
        min(1.0, max(0.0, u)),
        min(1.0, max(0.0, v)),
    )


def _confirm_patch_crossing_newton(
    p_a: BSplineSurfacePatch,
    p_b: BSplineSurfacePatch,
    a: _EmbeddingTile,
    b: _EmbeddingTile,
    seed: tuple[float, float, float, float],
    scale: float,
    /,
) -> bool:
    """Refine a candidate intersection seed on exact NURBS patches via Gauss-Newton."""
    ua0, ua1 = float(a.u0), float(a.u1)
    va0, va1 = float(a.v0), float(a.v1)
    ub0, ub1 = float(b.u0), float(b.u1)
    vb0, vb1 = float(b.v0), float(b.v1)
    u1, v1, u2, v2 = seed
    eps_u1 = max(1.0e-7 * (ua1 - ua0), 1.0e-10)
    eps_v1 = max(1.0e-7 * (va1 - va0), 1.0e-10)
    eps_u2 = max(1.0e-7 * (ub1 - ub0), 1.0e-10)
    eps_v2 = max(1.0e-7 * (vb1 - vb0), 1.0e-10)

    def eval_pt_jac(
        patch: BSplineSurfacePatch,
        u: float,
        v: float,
        lo_u: float,
        hi_u: float,
        lo_v: float,
        hi_v: float,
        eu: float,
        ev: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        up = min(hi_u, u + eu)
        um = max(lo_u, u - eu)
        vp = min(hi_v, v + ev)
        vm = max(lo_v, v - ev)
        uvs = jnp.asarray(((u, v), (up, v), (um, v), (u, vp), (u, vm)), dtype=jnp.float64)
        vals = np.asarray(patch.evaluate(uvs), dtype=np.float64)
        return (
            vals[0],
            (vals[1] - vals[2]) / max(up - um, 1.0e-15),
            (vals[3] - vals[4]) / max(vp - vm, 1.0e-15),
        )

    for _ in range(12):
        pa, sua, sva = eval_pt_jac(p_a, u1, v1, ua0, ua1, va0, va1, eps_u1, eps_v1)
        pb, sub, svb = eval_pt_jac(p_b, u2, v2, ub0, ub1, vb0, vb1, eps_u2, eps_v2)
        res = pa - pb
        dist = float(binary64_norm(res))
        if dist <= 1.0e-8 * scale:
            # Ensure points are not trivially the same point on the same patch.
            if a.patch_idx != b.patch_idx or abs(u1 - u2) + abs(v1 - v2) > 1.0e-6:
                return True
            return False
        jac = np.column_stack((sua, sva, -sub, -svb))
        step, *_ = np.linalg.lstsq(jac, -res, rcond=None)
        u1 = float(np.clip(u1 + float(step[0]), ua0, ua1))
        v1 = float(np.clip(v1 + float(step[1]), va0, va1))
        u2 = float(np.clip(u2 + float(step[2]), ub0, ub1))
        v2 = float(np.clip(v2 + float(step[3]), vb0, vb1))
        if float(binary64_norm(step)) <= 1.0e-12:
            break
    pa = np.asarray(
        p_a.evaluate(jnp.asarray((u1, v1), dtype=jnp.float64)), dtype=np.float64
    )
    pb = np.asarray(
        p_b.evaluate(jnp.asarray((u2, v2), dtype=jnp.float64)), dtype=np.float64
    )
    if float(binary64_norm(pa - pb)) <= 1.0e-8 * scale:
        return a.patch_idx != b.patch_idx or abs(u1 - u2) + abs(v1 - v2) > 1.0e-6
    return False


def _probe_non_adjacent_crossing(
    patches: Sequence[BSplineSurfacePatch],
    a: _EmbeddingTile,
    b: _EmbeddingTile,
    scale: float,
    /,
) -> bool:
    """Test linearized tile triangles for interior crossing and confirm via exact Newton."""
    p_a, p_b = patches[a.patch_idx], patches[b.patch_idx]
    ua0, ua1, va0, va1 = float(a.u0), float(a.u1), float(a.v0), float(a.v1)
    ub0, ub1, vb0, vb1 = float(b.u0), float(b.u1), float(b.v0), float(b.v1)
    uv_a = jnp.asarray(
        ((ua0, va0), (ua1, va0), (ua1, va1), (ua0, va1)), dtype=jnp.float64
    )
    uv_b = jnp.asarray(
        ((ub0, vb0), (ub1, vb0), (ub1, vb1), (ub0, vb1)), dtype=jnp.float64
    )
    qa = np.asarray(p_a.evaluate(uv_a), dtype=np.float64)
    qb = np.asarray(p_b.evaluate(uv_b), dtype=np.float64)
    uv_a_list = ((ua0, va0), (ua1, va0), (ua1, va1), (ua0, va1))
    uv_b_list = ((ub0, vb0), (ub1, vb0), (ub1, vb1), (ub0, vb1))
    tris = ((0, 1, 2), (0, 2, 3))
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3))
    for i0, i1 in edges:
        for j0, j1, j2 in tris:
            hit = _segment_triangle_hit(qa[i0], qa[i1], qb[j0], qb[j1], qb[j2])
            if hit is not None:
                st, bu, bv = hit
                u1 = (1.0 - st) * uv_a_list[i0][0] + st * uv_a_list[i1][0]
                v1 = (1.0 - st) * uv_a_list[i0][1] + st * uv_a_list[i1][1]
                bw = 1.0 - bu - bv
                u2 = bw * uv_b_list[j0][0] + bu * uv_b_list[j1][0] + bv * uv_b_list[j2][0]
                v2 = bw * uv_b_list[j0][1] + bu * uv_b_list[j1][1] + bv * uv_b_list[j2][1]
                if _confirm_patch_crossing_newton(
                    p_a, p_b, a, b, (u1, v1, u2, v2), scale
                ):
                    return True
            hit2 = _segment_triangle_hit(qb[i0], qb[i1], qa[j0], qa[j1], qa[j2])
            if hit2 is not None:
                st, bu, bv = hit2
                u2 = (1.0 - st) * uv_b_list[i0][0] + st * uv_b_list[i1][0]
                v2 = (1.0 - st) * uv_b_list[i0][1] + st * uv_b_list[i1][1]
                bw = 1.0 - bu - bv
                u1 = bw * uv_a_list[j0][0] + bu * uv_a_list[j1][0] + bv * uv_a_list[j2][0]
                v1 = bw * uv_a_list[j0][1] + bu * uv_a_list[j1][1] + bv * uv_a_list[j2][1]
                if _confirm_patch_crossing_newton(
                    p_a, p_b, a, b, (u1, v1, u2, v2), scale
                ):
                    return True
    return False


def _split_embedding_tile(
    tile: _EmbeddingTile, /
) -> tuple[_EmbeddingTile, _EmbeddingTile] | None:
    """Bisect an embedding tile along the parameter axis with larger spatial variation."""
    du_w = float(binary64_norm(tile.du_hi - tile.du_lo)) * float(tile.u1 - tile.u0)
    dv_w = float(binary64_norm(tile.dv_hi - tile.dv_lo)) * float(tile.v1 - tile.v0)
    u_span_est = float(binary64_norm(0.5 * (tile.du_lo + tile.du_hi))) * float(
        tile.u1 - tile.u0
    )
    v_span_est = float(binary64_norm(0.5 * (tile.dv_lo + tile.dv_hi))) * float(
        tile.v1 - tile.v0
    )
    if max(du_w, u_span_est) >= max(dv_w, v_span_est):
        um = (tile.u0 + tile.u1) / 2
        t0 = _make_embedding_tile(
            tile.patch_idx, tile.span, tile.u0, um, tile.v0, tile.v1, tile.depth + 1
        )
        t1 = _make_embedding_tile(
            tile.patch_idx, tile.span, um, tile.u1, tile.v0, tile.v1, tile.depth + 1
        )
    else:
        vm = (tile.v0 + tile.v1) / 2
        t0 = _make_embedding_tile(
            tile.patch_idx, tile.span, tile.u0, tile.u1, tile.v0, vm, tile.depth + 1
        )
        t1 = _make_embedding_tile(
            tile.patch_idx, tile.span, tile.u0, tile.u1, vm, tile.v1, tile.depth + 1
        )
    if t0 is None or t1 is None:
        return None
    return t0, t1


def _tile_pair_adjacency(
    a: _EmbeddingTile,
    b: _EmbeddingTile,
    patch_domains: Sequence[tuple[Fraction, Fraction, Fraction, Fraction]],
    *,
    num_patches: int,
    closed_u: bool,
    closed_v: bool,
    strip_chain: bool,
) -> tuple[str, float, float]:
    """Classify topological adjacency between two tiles: (kind, sgn_u, sgn_v)."""
    if a.patch_idx == b.patch_idx:
        dom_u0, dom_u1, dom_v0, dom_v1 = patch_domains[a.patch_idx]
        # Check u-adjacency (including periodic wrap when closed_u).
        u_touch = 0
        if a.u1 == b.u0:
            u_touch = 1
        elif b.u1 == a.u0:
            u_touch = -1
        elif closed_u and a.u1 == dom_u1 and b.u0 == dom_u0:
            u_touch = 1
        elif closed_u and b.u1 == dom_u1 and a.u0 == dom_u0:
            u_touch = -1
        u_overlap = min(a.u1, b.u1) > max(a.u0, b.u0)

        v_touch = 0
        if a.v1 == b.v0:
            v_touch = 1
        elif b.v1 == a.v0:
            v_touch = -1
        elif closed_v and num_patches == 1 and a.v1 == dom_v1 and b.v0 == dom_v0:
            v_touch = 1
        elif closed_v and num_patches == 1 and b.v1 == dom_v1 and a.v0 == dom_v0:
            v_touch = -1
        v_overlap = min(a.v1, b.v1) > max(a.v0, b.v0)

        if u_touch != 0 and v_overlap:
            return "u_edge", float(u_touch), 0.0
        if v_touch != 0 and u_overlap:
            return "v_edge", 0.0, float(v_touch)
        if u_touch != 0 and v_touch != 0:
            return "corner", float(u_touch), float(v_touch)
        return "disjoint", 0.0, 0.0

    if not strip_chain:
        return "disjoint", 0.0, 0.0

    # Strip chain: consecutive patches meet along v=dom_v1 of k and v=dom_v0 of (k+1).
    next_a = (a.patch_idx + 1) % num_patches if closed_v else a.patch_idx + 1
    next_b = (b.patch_idx + 1) % num_patches if closed_v else b.patch_idx + 1
    dom_a = patch_domains[a.patch_idx]
    dom_b = patch_domains[b.patch_idx]
    v_touch = 0
    if b.patch_idx == next_a and a.v1 == dom_a[3] and b.v0 == dom_b[2]:
        v_touch = 1
    elif a.patch_idx == next_b and b.v1 == dom_b[3] and a.v0 == dom_a[2]:
        v_touch = -1
    if v_touch == 0:
        return "disjoint", 0.0, 0.0

    u_overlap = min(a.u1, b.u1) > max(a.u0, b.u0)
    if u_overlap:
        return "v_edge", 0.0, float(v_touch)
    u_touch = 0
    if a.u1 == b.u0 or (closed_u and a.u1 == dom_a[1] and b.u0 == dom_b[0]):
        u_touch = 1
    elif b.u1 == a.u0 or (closed_u and b.u1 == dom_b[1] and a.u0 == dom_a[0]):
        u_touch = -1
    if u_touch != 0:
        return "corner", float(u_touch), float(v_touch)
    return "disjoint", 0.0, 0.0


def certify_bspline_patches_embedding(
    patches: Sequence[BSplineSurfacePatch],
    /,
    *,
    closed_u: bool = False,
    closed_v: bool = False,
    strip_chain: bool = True,
    max_pairs: int = 4096,
    max_depth: int = 5,
) -> tuple[bool, bool, str]:
    """Certify global non-self-intersection of a B-spline patch set.

    Returns ``(certified_embedded, confirmed_self_intersection, reason)``.
    A ``True`` first return proves every tile is locally injective (MVT cross-norm
    lower bound > 0), every adjacent tile pair separates cleanly across its shared
    edge/corner cone, and every non-adjacent tile pair has disjoint rational
    Bernstein AABBs. Never returns ``True`` without a complete global proof.
    """
    if not patches:
        return True, False, ""

    all_ctrl = np.concatenate(
        [
            np.asarray(p.control_points, dtype=np.float64).reshape((-1, 3))
            for p in patches
        ],
        axis=0,
    )
    scale = max(1.0, float(np.linalg.norm(np.ptp(all_ctrl, axis=0))))

    tiles: list[_EmbeddingTile] = []
    patch_domains: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    for p_idx, patch in enumerate(patches):
        prepared = patch.prepare_spans()
        if not prepared.spans:
            return False, False, "Surface patch has an empty parameter domain."
        u_vals = sorted(
            {
                _exact_scalar_to_fraction(b)
                for sp in prepared.spans
                for b in sp.parameter_bounds[0]
            }
        )
        v_vals = sorted(
            {
                _exact_scalar_to_fraction(b)
                for sp in prepared.spans
                for b in sp.parameter_bounds[1]
            }
        )
        patch_domains.append((u_vals[0], u_vals[-1], v_vals[0], v_vals[-1]))
        split_u_init = closed_u and len(u_vals) - 1 < 3
        split_v_init = closed_v and len(patches) == 1 and len(v_vals) - 1 < 3
        for sp in prepared.spans:
            su0 = _exact_scalar_to_fraction(sp.parameter_bounds[0][0])
            su1 = _exact_scalar_to_fraction(sp.parameter_bounds[0][1])
            sv0 = _exact_scalar_to_fraction(sp.parameter_bounds[1][0])
            sv1 = _exact_scalar_to_fraction(sp.parameter_bounds[1][1])
            if su1 <= su0 or sv1 <= sv0:
                continue
            u_subs = (
                ((su0, (su0 + su1) / 2), ((su0 + su1) / 2, su1))
                if split_u_init
                else ((su0, su1),)
            )
            v_subs = (
                ((sv0, (sv0 + sv1) / 2), ((sv0 + sv1) / 2, sv1))
                if split_v_init
                else ((sv0, sv1),)
            )
            sub_queue: deque[tuple[Fraction, Fraction, Fraction, Fraction, int]] = deque(
                (a0, a1, b0, b1, 0) for a0, a1 in u_subs for b0, b1 in v_subs
            )
            while sub_queue:
                tu0, tu1, tv0, tv1, dep = sub_queue.popleft()
                tile = _make_embedding_tile(p_idx, sp, tu0, tu1, tv0, tv1, dep)
                if tile is None:
                    return False, False, "Rational patch denominator failed positivity."
                # Local injectivity on convex tile requires 0 not in B_u x B_v.
                if (
                    _interval_cross_norm_lower(
                        tile.du_lo, tile.du_hi, tile.dv_lo, tile.dv_hi
                    )
                    > 0.0
                ):
                    tiles.append(tile)
                    continue
                if dep >= max_depth + 2 or len(tiles) + len(sub_queue) > max_pairs:
                    return (
                        False,
                        False,
                        "Could not partition surface into locally injective tiles.",
                    )
                um, vm = (tu0 + tu1) / 2, (tv0 + tv1) / 2
                sub_queue.append((tu0, um, tv0, vm, dep + 1))
                sub_queue.append((um, tu1, tv0, vm, dep + 1))
                sub_queue.append((tu0, um, vm, tv1, dep + 1))
                sub_queue.append((um, tu1, vm, tv1, dep + 1))

    # Build initial overlapping pair queue.
    pair_queue: deque[tuple[_EmbeddingTile, _EmbeddingTile]] = deque()
    num_tiles = len(tiles)
    for i in range(num_tiles):
        ti = tiles[i]
        for j in range(i + 1, num_tiles):
            tj = tiles[j]
            if not _aabb_disjoint(ti.p_lo, ti.p_hi, tj.p_lo, tj.p_hi):
                pair_queue.append((ti, tj))

    checked_pairs = 0
    while pair_queue:
        if checked_pairs >= max_pairs:
            return (
                False,
                False,
                "Global non-self-intersection proof exceeded pair budget.",
            )
        a, b = pair_queue.popleft()
        checked_pairs += 1
        if _aabb_disjoint(a.p_lo, a.p_hi, b.p_lo, b.p_hi):
            continue

        adj_kind, sgn_u, sgn_v = _tile_pair_adjacency(
            a,
            b,
            patch_domains,
            num_patches=len(patches),
            closed_u=closed_u,
            closed_v=closed_v,
            strip_chain=strip_chain,
        )
        if adj_kind == "u_edge":
            # Shared boundary runs along v; check cone separation of (du_a, du_b) wrt dv_shared.
            dv_shared = (np.minimum(a.dv_lo, b.dv_lo), np.maximum(a.dv_hi, b.dv_hi))
            if _cone_separate_shared_edge(
                (a.du_lo, a.du_hi), (b.du_lo, b.du_hi), dv_shared
            ):
                continue
        elif adj_kind == "v_edge":
            du_shared = (np.minimum(a.du_lo, b.du_lo), np.maximum(a.du_hi, b.du_hi))
            if _cone_separate_shared_edge(
                (a.dv_lo, a.dv_hi), (b.dv_lo, b.dv_hi), du_shared
            ):
                continue
        elif adj_kind == "corner":
            if _cone_separate_shared_corner(
                (a.du_lo, a.du_hi),
                (b.du_lo, b.du_hi),
                (a.dv_lo, a.dv_hi),
                (b.dv_lo, b.dv_hi),
                sgn_u,
                sgn_v,
            ):
                continue
        else:
            # Non-adjacent overlapping AABBs: probe for concrete surface crossing!
            if _probe_non_adjacent_crossing(patches, a, b, scale):
                return (
                    False,
                    True,
                    "Global self-intersection detected between non-adjacent surface regions.",
                )

        # Subdivide whichever tile has larger AABB diameter.
        diam_a = float(binary64_norm(a.p_hi - a.p_lo))
        diam_b = float(binary64_norm(b.p_hi - b.p_lo))
        split_first = diam_a >= diam_b and a.depth < max_depth
        if not split_first and b.depth >= max_depth:
            if a.depth < max_depth:
                split_first = True
            else:
                return (
                    False,
                    False,
                    "Could not certify separation of overlapping surface tiles within subdivision depth.",
                )
        if split_first:
            children = _split_embedding_tile(a)
            if children is None:
                return False, False, "Tile subdivision failed denominator positivity."
            for ch in children:
                if not _aabb_disjoint(ch.p_lo, ch.p_hi, b.p_lo, b.p_hi):
                    pair_queue.append((ch, b))
        else:
            children = _split_embedding_tile(b)
            if children is None:
                return False, False, "Tile subdivision failed denominator positivity."
            for ch in children:
                if not _aabb_disjoint(a.p_lo, a.p_hi, ch.p_lo, ch.p_hi):
                    pair_queue.append((a, ch))

    return True, False, ""


# ---------------------------------------------------------------------------
# Planar cap fitting & watertight BRepModel assembly


_GL4_NODES, _GL4_WEIGHTS = np.polynomial.legendre.leggauss(4)


def _signed_area_2d(curve_2d: _ExactCurve, /) -> float:
    """High-order span-wise Gauss-Legendre signed area 0.5 * int (x y' - y x') du."""
    knots = curve_2d.knots_float()
    breaks = np.unique(knots[curve_2d.degree : curve_2d.num_control_points + 1])
    total = 0.0
    for k in range(breaks.shape[0] - 1):
        a, b = float(breaks[k]), float(breaks[k + 1])
        if b <= a:
            continue
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        for node, weight in zip(_GL4_NODES.tolist(), _GL4_WEIGHTS.tolist(), strict=True):
            u = mid + half * float(node)
            pt, d1, _ = _eval_exact_curve_jet(curve_2d, u, max_deriv=1)
            total += float(weight) * half * (float(pt[0] * d1[1] - pt[1] * d1[0]))
    return 0.5 * total


def _orient_cap_ccw(
    frame: _ExactPlaneFrame, curve_2d: _ExactCurve, /
) -> tuple[_ExactPlaneFrame, _ExactCurve]:
    """Ensure the cap's 2D p-curve winds CCW (positive area) in its PlanePatch."""
    if _signed_area_2d(curve_2d) >= 0.0:
        return frame, curve_2d
    flipped_frame = _ExactPlaneFrame(
        origin=frame.origin,
        first_axis=frame.first_axis,
        second_axis=(
            -frame.second_axis[0],
            -frame.second_axis[1],
            -frame.second_axis[2],
        ),
    )
    flipped_2d = _ExactCurve(
        degree=curve_2d.degree,
        knots=curve_2d.knots,
        hom_points=tuple((pt[0], -pt[1], pt[2]) for pt in curve_2d.hom_points),
        dim=2,
    )
    return flipped_frame, flipped_2d


def _fit_planar_cap(
    edge_curve: _ExactCurve,
    hint_plane: _ExactPlaneFrame | None,
    hint_2d: _ExactCurve | None,
    /,
) -> tuple[_ExactPlaneFrame, _ExactCurve] | None:
    """Build an exact PlanePatch frame and 2D p-curve for a closed planar curve."""
    if hint_plane is not None and hint_2d is not None:
        # Check whether the unified curve still equals hint_plane.lift(hint_2d).
        if hint_2d.knots == edge_curve.knots and hint_2d.degree == edge_curve.degree:
            lifted = _lift_exact_2d_curve_to_plane(hint_2d, hint_plane)
            if lifted.exact_control_points() == edge_curve.exact_control_points():
                return _orient_cap_ccw(hint_plane, hint_2d)

    exact_pts = edge_curve.exact_control_points()
    exact_w = edge_curve.exact_weights()
    # Exact axis-aligned plane detection (zero gap guaranteed!).
    for fixed_axis, (a1, a2) in (
        (2, (0, 1)),
        (0, (1, 2)),
        (1, (2, 0)),
    ):
        val0 = exact_pts[0][fixed_axis]
        if all(pt[fixed_axis] == val0 for pt in exact_pts):
            origin = [val0 if axis == fixed_axis else _ZERO for axis in range(3)]
            ax1 = [_ONE if axis == a1 else _ZERO for axis in range(3)]
            ax2 = [_ONE if axis == a2 else _ZERO for axis in range(3)]
            frame = _ExactPlaneFrame(
                origin=(origin[0], origin[1], origin[2]),
                first_axis=(ax1[0], ax1[1], ax1[2]),
                second_axis=(ax2[0], ax2[1], ax2[2]),
            )
            hom_2d = tuple(
                (pt[a1] * w, pt[a2] * w, w)
                for pt, w in zip(exact_pts, exact_w, strict=True)
            )
            curve_2d = _ExactCurve(
                degree=edge_curve.degree,
                knots=edge_curve.knots,
                hom_points=hom_2d,
                dim=2,
            )
            return _orient_cap_ccw(frame, curve_2d)

    # General tilted plane check via SVD.
    pts_f = edge_curve.control_points_float()
    unique_pts = pts_f[:-1] if edge_curve.is_closed else pts_f
    centroid = np.mean(unique_pts, axis=0)
    centered = pts_f - centroid
    scale = max(1.0, float(np.linalg.norm(np.ptp(pts_f, axis=0))))
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    if svals.shape[0] < 2 or svals[1] <= 1.0e-12 * scale:
        return None
    normal = vt[2] if vt.shape[0] >= 3 else np.cross(vt[0], vt[1])
    max_plane_dev = float(np.max(np.abs(centered @ normal)))
    if max_plane_dev > 1.0e-7 * scale:
        return None
    e1_f, e2_f = vt[0], vt[1]
    frame = _ExactPlaneFrame(
        origin=(
            _float_to_fraction(float(centroid[0])),
            _float_to_fraction(float(centroid[1])),
            _float_to_fraction(float(centroid[2])),
        ),
        first_axis=(
            _float_to_fraction(float(e1_f[0])),
            _float_to_fraction(float(e1_f[1])),
            _float_to_fraction(float(e1_f[2])),
        ),
        second_axis=(
            _float_to_fraction(float(e2_f[0])),
            _float_to_fraction(float(e2_f[1])),
            _float_to_fraction(float(e2_f[2])),
        ),
    )
    # Solve exact 2x2 projection onto frame when points lie strictly in plane,
    # else project numerically onto the binary64 frame.
    hom_2d_list: list[tuple[Fraction, Fraction, Fraction]] = []
    for pt_f, w in zip(pts_f, exact_w, strict=True):
        rel = pt_f - centroid
        u_c = _float_to_fraction(float(binary64_dot(rel, e1_f)))
        v_c = _float_to_fraction(float(binary64_dot(rel, e2_f)))
        hom_2d_list.append((u_c * w, v_c * w, w))
    curve_2d = _ExactCurve(
        degree=edge_curve.degree,
        knots=edge_curve.knots,
        hom_points=tuple(hom_2d_list),
        dim=2,
    )
    return _orient_cap_ccw(frame, curve_2d)


def _cap_chart_bounds(curve_2d: _ExactCurve, /) -> np.ndarray:
    pts = curve_2d.control_points_float()
    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    span = np.maximum(hi - lo, 1.0e-3)
    margin = 0.05 * span
    return np.stack((lo - margin, hi + margin), axis=0)


def _estimate_signed_volume(
    patches: Sequence[BSplineSurfacePatch],
    bot_cap: tuple[_ExactPlaneFrame, _ExactCurve] | None,
    top_cap: tuple[_ExactPlaneFrame, _ExactCurve] | None,
    /,
) -> float:
    """Compute high-order span-wise Gauss-Legendre signed volume assuming wall_sign = +1."""
    total = 0.0
    for patch in patches:
        uk = np.asarray(patch.u_knots, dtype=np.float64)
        vk = np.asarray(patch.v_knots, dtype=np.float64)
        u_breaks = np.unique(uk[patch.u_degree : patch.control_points.shape[0] + 1])
        v_breaks = np.unique(vk[patch.v_degree : patch.control_points.shape[1] + 1])
        u_pts: list[float] = []
        u_wts: list[float] = []
        for i in range(u_breaks.shape[0] - 1):
            a, b = float(u_breaks[i]), float(u_breaks[i + 1])
            if b <= a:
                continue
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            for node, wt in zip(_GL4_NODES.tolist(), _GL4_WEIGHTS.tolist(), strict=True):
                u_pts.append(mid + half * float(node))
                u_wts.append(half * float(wt))
        v_pts: list[float] = []
        v_wts: list[float] = []
        for j in range(v_breaks.shape[0] - 1):
            a, b = float(v_breaks[j]), float(v_breaks[j + 1])
            if b <= a:
                continue
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            for node, wt in zip(_GL4_NODES.tolist(), _GL4_WEIGHTS.tolist(), strict=True):
                v_pts.append(mid + half * float(node))
                v_wts.append(half * float(wt))
        u_arr = np.asarray(u_pts, dtype=np.float64)
        v_arr = np.asarray(v_pts, dtype=np.float64)
        uw_arr = np.asarray(u_wts, dtype=np.float64)
        vw_arr = np.asarray(v_wts, dtype=np.float64)
        uu, vv = np.meshgrid(u_arr, v_arr, indexing="ij")
        ww = np.outer(uw_arr, vw_arr).reshape((-1,))
        uv = jnp.asarray(np.stack((uu, vv), axis=-1).reshape((-1, 2)), dtype=jnp.float64)
        pts = np.asarray(patch.evaluate(uv), dtype=np.float64)
        jac = np.asarray(jax.vmap(jax.jacfwd(patch.evaluate))(uv), dtype=jnp.float64)
        cross = np.cross(jac[:, :, 0], jac[:, :, 1])
        total += float(np.sum(ww * np.sum(pts * cross, axis=-1))) / 3.0
    if bot_cap is not None:
        frame, c2d = bot_cap
        o = np.asarray(tuple(float(v) for v in frame.origin), dtype=np.float64)
        e1 = np.asarray(tuple(float(v) for v in frame.first_axis), dtype=np.float64)
        e2 = np.asarray(tuple(float(v) for v in frame.second_axis), dtype=np.float64)
        area = _signed_area_2d(c2d)
        total += -float(np.dot(o, np.cross(e1, e2))) * area / 3.0
    if top_cap is not None:
        frame, c2d = top_cap
        o = np.asarray(tuple(float(v) for v in frame.origin), dtype=np.float64)
        e1 = np.asarray(tuple(float(v) for v in frame.first_axis), dtype=np.float64)
        e2 = np.asarray(tuple(float(v) for v in frame.second_axis), dtype=np.float64)
        area = _signed_area_2d(c2d)
        total += float(np.dot(o, np.cross(e1, e2))) * area / 3.0
    return total


def _exact_curves_coincide(first: _ExactCurve, second: _ExactCurve, /) -> bool:
    return (
        first.degree == second.degree
        and first.knots == second.knots
        and first.exact_control_points() == second.exact_control_points()
        and first.exact_weights() == second.exact_weights()
    )


def _build_closed_section_builder(
    surfaces: Sequence[_ExactSurface],
    patches: tuple[BSplineSurfacePatch, ...],
    *,
    capped: bool,
    closed_spine: bool,
    wall_sign: int,
    bot_cap_data: tuple[_ExactPlaneFrame, _ExactCurve] | None,
    top_cap_data: tuple[_ExactPlaneFrame, _ExactCurve] | None,
    face_tag_prefix: str,
) -> tuple[_Builder | None, tuple[float, ...] | None, str]:
    builder = _Builder()
    unit_box = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)
    pcurve_bot = LineCurve((0.0, 0.0), (1.0, 0.0))
    pcurve_right = LineCurve((1.0, 0.0), (0.0, 1.0))
    pcurve_top = LineCurve((0.0, 1.0), (1.0, 0.0))
    pcurve_left = LineCurve((0.0, 0.0), (0.0, 1.0))
    num_seg = len(surfaces)

    if closed_spine:
        first_iso = surfaces[0].u_isoparametric(0)
        last_iso = surfaces[-1].u_isoparametric(surfaces[-1].num_v - 1)
        if not _exact_curves_coincide(first_iso, last_iso):
            pts0 = first_iso.control_points_float()
            pts1 = last_iso.control_points_float()
            scale = max(1.0, float(np.linalg.norm(np.ptp(pts0, axis=0))))
            if (
                pts0.shape != pts1.shape
                or float(np.max(np.linalg.norm(pts0 - pts1, axis=-1))) > 1.0e-8 * scale
            ):
                return (
                    None,
                    None,
                    "Closed-spine sweep start and end cross-sections do not coincide at the closing seam.",
                )

    ring_count = num_seg if closed_spine else num_seg + 1
    ring_vertices: list[int] = []
    ring_edges: list[int] = []
    for idx in range(ring_count):
        iso = (
            surfaces[idx].u_isoparametric(0)
            if idx < num_seg
            else surfaces[-1].u_isoparametric(surfaces[-1].num_v - 1)
        )
        pt_exact = iso.euclidean_point(0)
        pt_exact3 = (pt_exact[0], pt_exact[1], pt_exact[2])
        v_id = builder.vertex(tuple(float(v) for v in pt_exact3), exact_point=pt_exact3)
        ring_vertices.append(v_id)
        ring_edges.append(builder.edge(iso.to_bspline_curve(), 0.0, 1.0, v_id, v_id))

    coedge_gap_map: dict[int, float] = {}
    for seg_idx, (surf, patch) in enumerate(zip(surfaces, patches, strict=True)):
        v_iso_0 = surf.v_isoparametric(0)
        v_iso_1 = surf.v_isoparametric(surf.num_u - 1)
        seam_curve = v_iso_0.to_bspline_curve()
        next_ring = (seg_idx + 1) % num_seg if closed_spine else seg_idx + 1
        e_seam = builder.edge(
            seam_curve, 0.0, 1.0, ring_vertices[seg_idx], ring_vertices[next_ring]
        )
        ce_bot = builder.coedge(ring_edges[seg_idx], 1, pcurve_bot)
        ce_right = builder.coedge(e_seam, 1, pcurve_right)
        ce_top = builder.coedge(ring_edges[next_ring], -1, pcurve_top)
        ce_left = builder.coedge(e_seam, -1, pcurve_left)
        if not _exact_curves_coincide(v_iso_0, v_iso_1):
            seam_sq = rational_spline_face_gap_squared(
                seam_curve, pcurve_right, SurfaceRegion(patch, unit_box), 0.0, 1.0
            )
            if seam_sq is None:
                return None, None, "Closed wall seam u=0/u=1 gap certification failed."
            seam_gap = square_root_interval(seam_sq)[1]
            ctrl_pts = np.asarray(patch.control_points, dtype=np.float64).reshape((-1, 3))
            scale = max(1.0, float(np.linalg.norm(np.ptp(ctrl_pts, axis=0))))
            if seam_gap > 1.0e-9 * scale:
                return (
                    None,
                    None,
                    f"Closed wall seam at u=0 and u=1 is torn open (gap {seam_gap:.3e}).",
                )
            if seam_gap > 0.0:
                coedge_gap_map[ce_right] = seam_gap
        if closed_spine and seg_idx == num_seg - 1:
            end_iso = surf.u_isoparametric(surf.num_v - 1)
            start_iso = surfaces[0].u_isoparametric(0)
            if not _exact_curves_coincide(start_iso, end_iso):
                close_sq = rational_spline_face_gap_squared(
                    builder.curves[builder.edge_curves[ring_edges[0]]],
                    pcurve_top,
                    SurfaceRegion(patch, unit_box),
                    0.0,
                    1.0,
                )
                if close_sq is None:
                    return (
                        None,
                        None,
                        "Closed-spine periodic seam gap certification failed.",
                    )
                close_gap = square_root_interval(close_sq)[1]
                ctrl_pts = np.asarray(patch.control_points, dtype=np.float64).reshape(
                    (-1, 3)
                )
                scale = max(1.0, float(np.linalg.norm(np.ptp(ctrl_pts, axis=0))))
                if close_gap > 1.0e-9 * scale:
                    return (
                        None,
                        None,
                        f"Closed-spine periodic seam is torn open (gap {close_gap:.3e}).",
                    )
                if close_gap > 0.0:
                    coedge_gap_map[ce_top] = close_gap
        tag = (
            f"{face_tag_prefix}_wall"
            if num_seg == 1
            else f"{face_tag_prefix}_wall_{seg_idx}"
        )
        builder.face(
            patch, unit_box, wall_sign, tag, [[ce_bot, ce_right, ce_top, ce_left]]
        )

    if (
        not closed_spine
        and capped
        and bot_cap_data is not None
        and top_cap_data is not None
    ):
        bot_frame, bot_2d = bot_cap_data
        top_frame, top_2d = top_cap_data
        bot_patch, top_patch = bot_frame.to_plane_patch(), top_frame.to_plane_patch()
        bot_box, top_box = _cap_chart_bounds(bot_2d), _cap_chart_bounds(top_2d)
        bot_pcurve, top_pcurve = bot_2d.to_bspline_curve(), top_2d.to_bspline_curve()
        ce_bot_cap = builder.coedge(ring_edges[0], 1, bot_pcurve)
        ce_top_cap = builder.coedge(ring_edges[-1], 1, top_pcurve)
        builder.face(
            bot_patch, bot_box, -wall_sign, f"{face_tag_prefix}_start_cap", [[ce_bot_cap]]
        )
        builder.face(
            top_patch, top_box, wall_sign, f"{face_tag_prefix}_end_cap", [[ce_top_cap]]
        )
        bot_sq = rational_spline_face_gap_squared(
            builder.curves[builder.edge_curves[ring_edges[0]]],
            bot_pcurve,
            SurfaceRegion(bot_patch, bot_box),
            0.0,
            1.0,
        )
        top_sq = rational_spline_face_gap_squared(
            builder.curves[builder.edge_curves[ring_edges[-1]]],
            top_pcurve,
            SurfaceRegion(top_patch, top_box),
            0.0,
            1.0,
        )
        if bot_sq is None or top_sq is None:
            return None, None, "Cap boundary face-gap certification failed."
        if bot_sq > _ZERO:
            coedge_gap_map[ce_bot_cap] = square_root_interval(bot_sq)[1]
        if top_sq > _ZERO:
            coedge_gap_map[ce_top_cap] = square_root_interval(top_sq)[1]

    face_gaps: tuple[float, ...] | None = None
    if coedge_gap_map:
        gaps = [coedge_gap_map.get(i, 0.0) for i in range(len(builder.coedge_edges))]
        face_gaps = tuple(gaps)
    return builder, face_gaps, ""


def _build_open_section_builder(
    surfaces: Sequence[_ExactSurface],
    patches: tuple[BSplineSurfacePatch, ...],
    *,
    closed_spine: bool = False,
    face_tag_prefix: str,
) -> _Builder:
    builder = _Builder()
    unit_box = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)
    pcurve_bot = LineCurve((0.0, 0.0), (1.0, 0.0))
    pcurve_right = LineCurve((1.0, 0.0), (0.0, 1.0))
    pcurve_top = LineCurve((0.0, 1.0), (1.0, 0.0))
    pcurve_left = LineCurve((0.0, 0.0), (0.0, 1.0))
    num_seg = len(surfaces)

    ring_count = num_seg if closed_spine else num_seg + 1
    left_vertices: list[int] = []
    right_vertices: list[int] = []
    u_edges: list[int] = []
    for idx in range(ring_count):
        iso = (
            surfaces[idx].u_isoparametric(0)
            if idx < num_seg
            else surfaces[-1].u_isoparametric(surfaces[-1].num_v - 1)
        )
        p_left, p_right = iso.euclidean_point(0), iso.euclidean_point(-1)
        pl3 = (p_left[0], p_left[1], p_left[2])
        pr3 = (p_right[0], p_right[1], p_right[2])
        vl = builder.vertex(tuple(float(v) for v in pl3), exact_point=pl3)
        vr = builder.vertex(tuple(float(v) for v in pr3), exact_point=pr3)
        left_vertices.append(vl)
        right_vertices.append(vr)
        u_edges.append(builder.edge(iso.to_bspline_curve(), 0.0, 1.0, vl, vr))

    for seg_idx, (surf, patch) in enumerate(zip(surfaces, patches, strict=True)):
        next_ring = (seg_idx + 1) % num_seg if closed_spine else seg_idx + 1
        e_left = builder.edge(
            surf.v_isoparametric(0).to_bspline_curve(),
            0.0,
            1.0,
            left_vertices[seg_idx],
            left_vertices[next_ring],
        )
        e_right = builder.edge(
            surf.v_isoparametric(surf.num_u - 1).to_bspline_curve(),
            0.0,
            1.0,
            right_vertices[seg_idx],
            right_vertices[next_ring],
        )
        ce_bot = builder.coedge(u_edges[seg_idx], 1, pcurve_bot)
        ce_right = builder.coedge(e_right, 1, pcurve_right)
        ce_top = builder.coedge(u_edges[next_ring], -1, pcurve_top)
        ce_left = builder.coedge(e_left, -1, pcurve_left)
        tag = (
            f"{face_tag_prefix}_wall"
            if num_seg == 1
            else f"{face_tag_prefix}_wall_{seg_idx}"
        )
        builder.face(patch, unit_box, 1, tag, [[ce_bot, ce_right, ce_top, ce_left]])
    return builder


def _assemble_brep_from_surfaces(
    surfaces: Sequence[_ExactSurface],
    *,
    coordinate_contract: SpatialCoordinateContract,
    closed_section: bool,
    capped: bool,
    closed_spine: bool = False,
    start_cap_hint: tuple[_ExactPlaneFrame, _ExactCurve] | None = None,
    end_cap_hint: tuple[_ExactPlaneFrame, _ExactCurve] | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str,
    face_tag_prefix: str,
) -> tuple[BRepModel | None, tuple[BSplineSurfacePatch, ...], str]:
    """Assemble an open shell or watertight capped/closed-loop solid BRepModel."""
    patches = tuple(surf.to_bspline_patch() for surf in surfaces)
    bot_cap_data: tuple[_ExactPlaneFrame, _ExactCurve] | None = None
    top_cap_data: tuple[_ExactPlaneFrame, _ExactCurve] | None = None
    if capped and not closed_spine:
        if not closed_section:
            return None, patches, "Cannot cap an open section curve into a closed solid."
        bot_cap_data = _fit_planar_cap(
            surfaces[0].u_isoparametric(0),
            None if start_cap_hint is None else start_cap_hint[0],
            None if start_cap_hint is None else start_cap_hint[1],
        )
        top_cap_data = _fit_planar_cap(
            surfaces[-1].u_isoparametric(surfaces[-1].num_v - 1),
            None if end_cap_hint is None else end_cap_hint[0],
            None if end_cap_hint is None else end_cap_hint[1],
        )
        if bot_cap_data is None or top_cap_data is None:
            return (
                None,
                patches,
                "End section is not planar and cannot be capped with a PlanePatch.",
            )

    wall_sign = 1
    if closed_section and (
        closed_spine or (capped and bot_cap_data is not None and top_cap_data is not None)
    ):
        if _estimate_signed_volume(patches, bot_cap_data, top_cap_data) < 0.0:
            wall_sign = -1

    is_closed_solid = closed_section and capped
    if closed_section:
        builder, cap_face_gaps, err = _build_closed_section_builder(
            surfaces,
            patches,
            capped=capped,
            closed_spine=closed_spine,
            wall_sign=wall_sign,
            bot_cap_data=bot_cap_data,
            top_cap_data=top_cap_data,
            face_tag_prefix=face_tag_prefix,
        )
        if builder is None:
            return None, patches, err
        geom, face_patches, bounds, orientations, tags, trims = builder.geometry(
            solid=is_closed_solid, edge_face_gap_bounds=cap_face_gaps
        )
    else:
        builder = _build_open_section_builder(
            surfaces,
            patches,
            closed_spine=closed_spine,
            face_tag_prefix=face_tag_prefix,
        )
        geom, face_patches, bounds, orientations, tags, trims = builder.geometry(
            solid=False
        )

    model = assemble_brep_model(
        geom,
        face_patches,
        bounds,
        orientations,
        tags,
        coordinate_contract=coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=trims,
    )
    return model, patches, ""


def _match_section_cap_hint(
    record: _SectionRecord, unified: _ExactCurve, /
) -> tuple[_ExactPlaneFrame, _ExactCurve] | None:
    if record.plane is None or record.curve_2d is None:
        return None
    matched = _match_curve_space(record.curve_2d, unified)
    return None if matched is None else (record.plane, matched)


def _surface_v_continuity_ok(
    surface: _ExactSurface, policy: CertifiedApproximationPolicy | None, /
) -> tuple[bool, str]:
    if policy is None or policy.required_continuity == "G0":
        return True, ""
    interior = _distinct_interior_knots(surface.v_knots, surface.v_degree, surface.num_v)
    if not interior:
        return True, ""
    min_order = min(surface.v_degree - mult for _, mult in interior)
    if policy.required_continuity == "G1" and min_order < 1:
        return (
            False,
            "Loft/sweep longitudinal spline is only C0 at an interior knot (G1 required).",
        )
    if policy.required_continuity == "G2" and min_order < 2:
        return (
            False,
            "Loft/sweep longitudinal spline does not meet C2/G2 continuity at interior knots.",
        )
    return True, ""


def _check_loft_policy(
    spec: BRepLoftSpec, is_exact_ruled: bool, /
) -> BRepLoftResult | None:
    if is_exact_ruled:
        return None
    policy = spec.approximation
    if policy is None:
        return BRepLoftResult(
            status="unsupported",
            reason=(
                "Non-ruled, Hermite, guide-rail, or rounded-conic loft requires an explicit "
                "CertifiedApproximationPolicy."
            ),
        )
    if policy.mode == "exact_only":
        refusal = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_loft",
            source_revisions=(spec.spec_id,),
            target_revision="",
            policy_id=policy.policy_id,
            position_bound=0.0,
            angular_bound=0.0,
            regularity_certified=False,
            reason="Policy mode 'exact_only' refuses approximate loft construction.",
        )
        return BRepLoftResult(
            status="unsupported", reason=refusal.reason, evidence=refusal
        )
    return None


@checked
def brep_loft(
    sections: Sequence[SectionInput],
    /,
    *,
    coordinate_contract: SpatialCoordinateContract,
    spec: BRepLoftSpec | None = None,
    guide_rails: Sequence[AbstractCurve] = (),
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-loft",
) -> BRepLoftResult:
    """Construct a certified multi-section loft or Gordon B-Rep model."""
    spec_ = BRepLoftSpec() if spec is None else spec
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("source_id must be a non-empty string.")
    if len(sections) < 2:
        raise ValueError("brep_loft requires at least two section curves.")
    rails = tuple(guide_rails)
    if any(not isinstance(rail, AbstractCurve) for rail in rails):
        raise TypeError("guide_rails must contain only AbstractCurve instances.")

    raw_records = tuple(
        _coerce_section_record(sec, close_polygons=spec_.closed) for sec in sections
    )
    max_conv_err = max(rec.curve.conversion_error for rec in raw_records)
    has_tangents = (
        spec_.start_continuity != "C0"
        or spec_.end_continuity != "C0"
        or spec_.start_tangent is not None
        or spec_.end_tangent is not None
    )
    is_exact_ruled = (
        (spec_.ruled or (len(sections) == 2 and not has_tangents))
        and not rails
        and max_conv_err == 0.0
    )
    policy_refusal = _check_loft_policy(spec_, is_exact_ruled)
    if policy_refusal is not None:
        return policy_refusal

    policy = spec_.approximation
    policy_id = _EXACT_LOFT_POLICY_ID if policy is None else policy.policy_id
    max_degree = 5 if policy is None else policy.max_degree
    pos_tol = 1.0e-6 if policy is None else policy.position_tolerance
    ang_tol = 1.0e-4 if policy is None else policy.angular_tolerance

    all_closed = all(rec.curve.is_closed for rec in raw_records)
    if spec_.closed and not all_closed:
        return BRepLoftResult(
            status="unsupported",
            reason="Loft with closed=True requires all section curves to be closed loops.",
        )
    if spec_.align_seams and all_closed:
        raw_records = _align_closed_section_records(raw_records)

    unified_curves = _unify_exact_curves(tuple(rec.curve for rec in raw_records))
    start_cap_hint = _match_section_cap_hint(raw_records[0], unified_curves[0])
    end_cap_hint = _match_section_cap_hint(raw_records[-1], unified_curves[-1])

    pos_bound = max_conv_err
    ang_bound = 0.0
    try:
        if rails:
            surface, g_pos, g_ang, guide_conv_err, err_msg = _build_gordon_surface(
                unified_curves,
                rails,
                parameterization=spec_.parameterization,
                max_degree=max_degree,
                position_tolerance=pos_tol,
                angular_tolerance=ang_tol,
            )
            pos_bound = (
                float(np.nextafter(max(max_conv_err, guide_conv_err) + g_pos, np.inf))
                if (max_conv_err > 0.0 or guide_conv_err > 0.0)
                else g_pos
            )
            ang_bound = g_ang
            if surface is None:
                ev = CertifiedApproximationEvidence(
                    status="refused",
                    operation="brep_loft",
                    source_revisions=(spec_.spec_id,),
                    target_revision="",
                    policy_id=policy_id,
                    position_bound=pos_bound if isfinite(pos_bound) else 0.0,
                    angular_bound=ang_bound if isfinite(ang_bound) else 0.0,
                    regularity_certified=False,
                    reason=err_msg,
                )
                return BRepLoftResult(status="unresolved", reason=err_msg, evidence=ev)
            # Refresh cap hints if closed sections were shifted for guide seam alignment.
            start_cap_hint = None
            end_cap_hint = None
        else:
            v_params = _longitudinal_parameters(unified_curves, spec_.parameterization)
            surface = _skin_exact_sections(
                unified_curves,
                v_params,
                ruled=spec_.ruled,
                start_continuity=spec_.start_continuity,
                end_continuity=spec_.end_continuity,
                start_tangent=spec_.start_tangent,
                end_tangent=spec_.end_tangent,
                max_degree=max_degree,
            )
    except _CollocationError as err:
        ev = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_loft",
            source_revisions=(spec_.spec_id,),
            target_revision="",
            policy_id=policy_id,
            position_bound=pos_bound if isfinite(pos_bound) else 0.0,
            angular_bound=ang_bound if isfinite(ang_bound) else 0.0,
            regularity_certified=False,
            reason=str(err),
        )
        return BRepLoftResult(status="unresolved", reason=str(err), evidence=ev)

    cont_ok, cont_reason = _surface_v_continuity_ok(surface, policy)
    if not cont_ok:
        ev = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_loft",
            source_revisions=(spec_.spec_id,),
            target_revision="",
            policy_id=policy_id,
            position_bound=pos_bound,
            angular_bound=ang_bound,
            regularity_certified=False,
            reason=cont_reason,
        )
        return BRepLoftResult(status="unresolved", reason=cont_reason, evidence=ev)

    patch = surface.to_bspline_patch()
    reg_ok, min_jac_lo, reg_reason = certify_surface_regularity(patch)
    if not reg_ok:
        ev = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_loft",
            source_revisions=(spec_.spec_id,),
            target_revision="",
            policy_id=policy_id,
            position_bound=pos_bound,
            angular_bound=ang_bound,
            minimum_jacobian_lower_bound=0.0,
            regularity_certified=False,
            non_self_intersection_certified=False,
            differentiable_fixed_topology=True,
            reason=reg_reason,
        )
        return BRepLoftResult(
            status="unresolved",
            reason=reg_reason,
            model=None,
            surface_patches=(patch,),
            evidence=ev,
            minimum_jacobian_lower_bound=0.0,
        )

    nsi_ok, nsi_confirmed, nsi_reason = certify_bspline_patches_embedding(
        (patch,), closed_u=all_closed, closed_v=False, strip_chain=True
    )
    if nsi_confirmed:
        ev = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_loft",
            source_revisions=(spec_.spec_id,),
            target_revision="",
            policy_id=policy_id,
            position_bound=pos_bound,
            angular_bound=ang_bound,
            minimum_jacobian_lower_bound=min_jac_lo,
            regularity_certified=True,
            non_self_intersection_certified=False,
            differentiable_fixed_topology=True,
            reason=nsi_reason,
        )
        return BRepLoftResult(
            status="unresolved",
            reason=nsi_reason,
            model=None,
            surface_patches=(patch,),
            evidence=ev,
            minimum_jacobian_lower_bound=min_jac_lo,
        )

    model, patches, asm_reason = _assemble_brep_from_surfaces(
        (surface,),
        coordinate_contract=coordinate_contract,
        closed_section=all_closed,
        capped=spec_.closed,
        closed_spine=False,
        start_cap_hint=start_cap_hint,
        end_cap_hint=end_cap_hint,
        tessellation=tessellation,
        source_id=source_id,
        face_tag_prefix="loft",
    )
    if model is None:
        ev = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_loft",
            source_revisions=(spec_.spec_id,),
            target_revision="",
            policy_id=policy_id,
            position_bound=pos_bound,
            angular_bound=ang_bound,
            minimum_jacobian_lower_bound=min_jac_lo,
            regularity_certified=True,
            non_self_intersection_certified=nsi_ok,
            reason=asm_reason,
        )
        return BRepLoftResult(
            status="unsupported",
            reason=asm_reason,
            model=None,
            surface_patches=patches,
            evidence=ev,
            minimum_jacobian_lower_bound=min_jac_lo,
        )

    curv_bound: float | None = None
    if is_exact_ruled and pos_bound == 0.0 and ang_bound == 0.0:
        curv_bound = 0.0

    ev = CertifiedApproximationEvidence(
        status="certified",
        operation="brep_loft",
        source_revisions=(spec_.spec_id,),
        target_revision=model.model_id,
        policy_id=policy_id,
        position_bound=pos_bound,
        angular_bound=ang_bound,
        curvature_bound=curv_bound,
        minimum_jacobian_lower_bound=min_jac_lo,
        regularity_certified=True,
        non_self_intersection_certified=nsi_ok,
        differentiable_fixed_topology=True,
        reason="",
    )
    if policy is not None and not ev.within_policy(policy):
        policy_msg = (
            "Loft approximation evidence does not satisfy CertifiedApproximationPolicy "
            f"(position_bound={pos_bound:.3e}, angular_bound={ang_bound:.3e}, "
            f"curvature_bound={curv_bound!r})."
        )
        ref_ev = CertifiedApproximationEvidence(
            status="unresolved",
            operation="brep_loft",
            source_revisions=(spec_.spec_id,),
            target_revision="",
            policy_id=policy_id,
            position_bound=pos_bound,
            angular_bound=ang_bound,
            curvature_bound=curv_bound,
            minimum_jacobian_lower_bound=min_jac_lo,
            regularity_certified=True,
            non_self_intersection_certified=nsi_ok,
            differentiable_fixed_topology=True,
            reason=policy_msg,
        )
        return BRepLoftResult(
            status="unresolved",
            reason=policy_msg,
            model=None,
            surface_patches=patches,
            evidence=ref_ev,
            minimum_jacobian_lower_bound=min_jac_lo,
        )
    return BRepLoftResult(
        status="certified",
        reason="",
        model=model,
        surface_patches=patches,
        evidence=ev,
        minimum_jacobian_lower_bound=min_jac_lo,
    )


# ---------------------------------------------------------------------------
# Spine evaluation, moving frames, corner transitions & brep_sweep


@dataclass(frozen=True, slots=True)
class _SpineSegment:
    curve: AbstractCurve
    t0: float
    t1: float
    exact_bspline: _ExactCurve | None
    is_straight: bool

    def evaluate_jet(self, s: float, /) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate position, dC/ds, and d2C/ds2 for normalized s in [0, 1]."""
        dt = self.t1 - self.t0
        t = self.t0 + s * dt
        if self.exact_bspline is not None:
            # exact_bspline is normalized onto [0, 1] over the curve's native domain.
            dom = self.curve.parameter_domain
            if dom is not None:
                u = (t - dom[0]) / (dom[1] - dom[0])
                du_ds = dt / (dom[1] - dom[0])
            else:
                u = s
                du_ds = 1.0
            p, d1, d2 = _eval_exact_curve_jet(self.exact_bspline, u, max_deriv=2)
            return p, d1 * du_ds, d2 * (du_ds * du_ds)
        if isinstance(self.curve, LineCurve):
            origin = np.asarray(self.curve.origin, dtype=np.float64)
            direction = np.asarray(self.curve.direction, dtype=np.float64)
            return (
                origin + t * direction,
                direction * dt,
                np.zeros((3,), dtype=np.float64),
            )
        if isinstance(self.curve, ExactLineCurve):
            p0 = np.asarray(self.curve.first, dtype=np.float64)
            p1 = np.asarray(self.curve.last, dtype=np.float64)
            d = p1 - p0
            return p0 + t * d, d * dt, np.zeros((3,), dtype=np.float64)
        if isinstance(self.curve, CircleCurve):
            c = np.asarray(self.curve.center, dtype=np.float64)
            e1 = np.asarray(self.curve.first_axis, dtype=np.float64)
            e2 = np.asarray(self.curve.second_axis, dtype=np.float64)
            r = float(self.curve.radius)
            ct, st = cos(t), sin(t)
            p = c + r * (ct * e1 + st * e2)
            d1 = r * (-st * e1 + ct * e2) * dt
            d2 = r * (-ct * e1 - st * e2) * (dt * dt)
            return p, d1, d2
        if isinstance(self.curve, EllipseCurve):
            c = np.asarray(self.curve.center, dtype=np.float64)
            e1 = np.asarray(self.curve.first_axis, dtype=np.float64)
            e2 = np.asarray(self.curve.second_axis, dtype=np.float64)
            r1 = float(self.curve.first_radius)
            r2 = float(self.curve.second_radius)
            ct, st = cos(t), sin(t)
            p = c + r1 * ct * e1 + r2 * st * e2
            d1 = (-r1 * st * e1 + r2 * ct * e2) * dt
            d2 = (-r1 * ct * e1 - r2 * st * e2) * (dt * dt)
            return p, d1, d2
        # Generic AbstractCurve fallback via JAX jacfwd.
        t_arr = jnp.asarray(t, dtype=jnp.float64)

        def eval_one(val: Array, /) -> Array:
            return jnp.reshape(self.curve.evaluate(val), (3,))

        p = np.asarray(eval_one(t_arr), dtype=np.float64)
        d1_fn = jax.jacfwd(eval_one)
        d2_fn = jax.jacfwd(d1_fn)
        d1 = np.asarray(d1_fn(t_arr), dtype=np.float64) * dt
        d2 = np.asarray(d2_fn(t_arr), dtype=np.float64) * (dt * dt)
        return p, d1, d2

    def arc_length(self, /) -> float:
        if self.is_straight:
            p0, _, _ = self.evaluate_jet(0.0)
            p1, _, _ = self.evaluate_jet(1.0)
            return float(binary64_norm(p1 - p0))
        grid = np.linspace(0.0, 1.0, 65, dtype=np.float64)
        pts = np.asarray([self.evaluate_jet(float(s))[0] for s in grid], dtype=np.float64)
        return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=-1)))


def _trim_exact_curve_subrange(
    curve: _ExactCurve, u0: Fraction, u1: Fraction, /
) -> _ExactCurve:
    """Restrict a normalized _ExactCurve on [0, 1] to exact subrange [u0, u1]."""
    if u0 <= _ZERO and u1 >= _ONE:
        return curve
    p = curve.degree
    working = curve
    if u0 > _ZERO:
        mult0 = _knot_multiplicity(working.knots, u0)
        if mult0 < p:
            working = _insert_knot(working, u0, p - mult0)
    if u1 < _ONE:
        mult1 = _knot_multiplicity(working.knots, u1)
        if mult1 < p:
            working = _insert_knot(working, u1, p - mult1)
    first_u0 = working.knots.index(u0) if u0 > _ZERO else 0
    first_u1 = working.knots.index(u1) if u1 < _ONE else working.num_control_points
    ctrl_start = max(0, first_u0 - 1) if u0 > _ZERO else 0
    ctrl_end = first_u1 if u1 < _ONE else working.num_control_points
    sub_pts = working.hom_points[ctrl_start:ctrl_end]
    interior = tuple(k for k in working.knots if u0 < k < u1)
    span = u1 - u0
    sub_knots = (
        (_ZERO,) * (p + 1) + tuple((k - u0) / span for k in interior) + (_ONE,) * (p + 1)
    )
    return _ExactCurve(
        degree=p,
        knots=sub_knots,
        hom_points=sub_pts,
        dim=working.dim,
        conversion_error=working.conversion_error,
    )


def _is_straight_bspline(
    curve: _ExactCurve,
    /,
    *,
    u0: Fraction = _ZERO,
    u1: Fraction = _ONE,
    require_affine: bool = False,
) -> bool:
    """Certify exact rational collinearity and strict monotonicity over [u0, u1]."""
    if curve.conversion_error > 0.0:
        return False
    sub = _trim_exact_curve_subrange(curve, u0, u1)
    pts = sub.exact_control_points()
    if len(pts) < 2:
        return False
    p0 = pts[0]
    p_end = pts[-1]
    chord = (p_end[0] - p0[0], p_end[1] - p0[1], p_end[2] - p0[2])
    chord_sq = chord[0] * chord[0] + chord[1] * chord[1] + chord[2] * chord[2]
    if chord_sq <= _ZERO:
        return False
    # Exact collinearity: every control point lies identically on the line p0 + t*chord.
    projs: list[Fraction] = []
    for pt in pts:
        rel = (pt[0] - p0[0], pt[1] - p0[1], pt[2] - p0[2])
        if rational_cross(rel, chord) != (_ZERO, _ZERO, _ZERO):
            return False
        projs.append(rel[0] * chord[0] + rel[1] * chord[1] + rel[2] * chord[2])
    # Exact strict monotonicity prevents reversals and vanishing interior tangents.
    if any(b <= a for a, b in zip(projs, projs[1:], strict=False)):
        return False
    if not require_affine:
        return True
    # Constant-speed affine parameterization requires equal weights and Greville abscissae.
    weights = sub.exact_weights()
    if any(w != weights[0] for w in weights[1:]):
        return False
    deg = sub.degree
    for idx, proj in enumerate(projs):
        grev = sum(sub.knots[idx + 1 : idx + deg + 1], _ZERO) / deg
        if proj != grev * chord_sq:
            return False
    return True


def _parse_spine_segment(item: SpineSegmentInput, /) -> _SpineSegment:
    if isinstance(item, tuple):
        if len(item) != 3 or not isinstance(item[0], AbstractCurve):
            raise TypeError(
                "A trimmed spine segment must be a (AbstractCurve, t0, t1) tuple."
            )
        curve = item[0]
        t0 = _finite_real_float(item[1], "spine.t0")
        t1 = _finite_real_float(item[2], "spine.t1")
        if t1 <= t0:
            raise ValueError("Spine segment parameter interval must be increasing.")
    elif isinstance(item, AbstractCurve):
        curve = item
        domain = curve.parameter_domain
        if domain is not None:
            t0, t1 = float(domain[0]), float(domain[1])
        elif isinstance(curve, LineCurve):
            t0, t1 = 0.0, 1.0
        elif isinstance(curve, (CircleCurve, EllipseCurve)):
            t0, t1 = 0.0, _TWO_PI
        else:
            t0, t1 = 0.0, 1.0
    else:
        raise TypeError(
            "spine must be an AbstractCurve or sequence of AbstractCurve segments."
        )
    if curve.ambient_dimension != 3:
        raise ValueError("Sweep spine curves must be three-dimensional.")
    exact_bs = _bspline_to_exact_curve(curve) if isinstance(curve, BSplineCurve) else None
    is_straight = isinstance(curve, (LineCurve, ExactLineCurve))
    if exact_bs is not None:
        dom = curve.parameter_domain
        if dom is not None and dom[1] > dom[0]:
            u0 = (_float_to_fraction(t0) - _float_to_fraction(dom[0])) / (
                _float_to_fraction(dom[1]) - _float_to_fraction(dom[0])
            )
            u1 = (_float_to_fraction(t1) - _float_to_fraction(dom[0])) / (
                _float_to_fraction(dom[1]) - _float_to_fraction(dom[0])
            )
            u0 = max(_ZERO, min(_ONE, u0))
            u1 = max(_ZERO, min(_ONE, u1))
        else:
            u0, u1 = _ZERO, _ONE
        is_straight = u1 > u0 and _is_straight_bspline(exact_bs, u0=u0, u1=u1)
    return _SpineSegment(
        curve=curve, t0=t0, t1=t1, exact_bspline=exact_bs, is_straight=is_straight
    )


def _segment_is_exact_affine_straight(segment: _SpineSegment, /) -> bool:
    if isinstance(segment.curve, (LineCurve, ExactLineCurve)):
        return True
    if segment.exact_bspline is None or not segment.is_straight:
        return False
    dom = segment.curve.parameter_domain
    if dom is not None and dom[1] > dom[0]:
        u0 = (_float_to_fraction(segment.t0) - _float_to_fraction(dom[0])) / (
            _float_to_fraction(dom[1]) - _float_to_fraction(dom[0])
        )
        u1 = (_float_to_fraction(segment.t1) - _float_to_fraction(dom[0])) / (
            _float_to_fraction(dom[1]) - _float_to_fraction(dom[0])
        )
    else:
        u0, u1 = _ZERO, _ONE
    return _is_straight_bspline(segment.exact_bspline, u0=u0, u1=u1, require_affine=True)


def _normalize_spine_segments(
    spine: SpineSegmentInput | Sequence[SpineSegmentInput], /
) -> tuple[_SpineSegment, ...]:
    if isinstance(spine, AbstractCurve):
        return (_parse_spine_segment(spine),)
    if (
        isinstance(spine, tuple)
        and len(spine) == 3
        and isinstance(spine[0], AbstractCurve)
        and isinstance(spine[1], (int, float))
        and not isinstance(spine[1], bool)
        and isinstance(spine[2], (int, float))
        and not isinstance(spine[2], bool)
    ):
        trimmed: SpineSegmentInput = (spine[0], float(spine[1]), float(spine[2]))
        return (_parse_spine_segment(trimmed),)
    items: list[_SpineSegment] = []
    for raw_seg in spine:
        if isinstance(raw_seg, AbstractCurve):
            items.append(_parse_spine_segment(raw_seg))
        elif (
            isinstance(raw_seg, tuple)
            and len(raw_seg) == 3
            and isinstance(raw_seg[0], AbstractCurve)
            and isinstance(raw_seg[1], (int, float))
            and not isinstance(raw_seg[1], bool)
            and isinstance(raw_seg[2], (int, float))
            and not isinstance(raw_seg[2], bool)
        ):
            items.append(
                _parse_spine_segment((raw_seg[0], float(raw_seg[1]), float(raw_seg[2])))
            )
        else:
            raise TypeError(
                "spine sequence entries must be AbstractCurve or (AbstractCurve, t0, t1)."
            )
    segments = tuple(items)
    if not segments:
        raise ValueError("Sweep spine requires at least one curve segment.")
    for idx in range(len(segments) - 1):
        p_end, _, _ = segments[idx].evaluate_jet(1.0)
        p_next, _, _ = segments[idx + 1].evaluate_jet(0.0)
        scale = max(1.0, float(binary64_norm(p_end)), float(binary64_norm(p_next)))
        if float(binary64_norm(p_end - p_next)) > 1.0e-7 * scale:
            raise ValueError(
                f"Piecewise spine segments {idx} and {idx + 1} are not G0 connected."
            )
    return segments


def _initial_rmf_normal(
    tangent: np.ndarray, fixed_hint: np.ndarray | None, /
) -> np.ndarray:
    if fixed_hint is not None:
        h = fixed_hint / float(binary64_norm(fixed_hint))
        proj = h - float(binary64_dot(h, tangent)) * tangent
        nrm = float(binary64_norm(proj))
        if nrm > 1.0e-6:
            return proj / nrm
    ref = (
        np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        if abs(float(tangent[2])) < 0.9
        else np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    )
    proj = ref - float(binary64_dot(ref, tangent)) * tangent
    return proj / float(binary64_norm(proj))


def _rotate_vector_about_axis(
    vec: np.ndarray, axis: np.ndarray, angle: float, /
) -> np.ndarray:
    ca, sa = cos(angle), sin(angle)
    return (
        vec * ca
        + np.cross(axis, vec) * sa
        + axis * (float(binary64_dot(axis, vec)) * (1.0 - ca))
    )


def _transport_frame_across_corner(
    e1_in: np.ndarray, t_in: np.ndarray, t_out: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate incoming frame minimally around t_in x t_out to align with t_out."""
    dot_t = float(np.clip(binary64_dot(t_in, t_out), -1.0, 1.0))
    axis = np.cross(t_in, t_out)
    axis_nrm = float(binary64_norm(axis))
    if dot_t < 0.0 and axis_nrm <= 1.0e-12:
        raise _SweepCornerError(
            "Spine tangent reverses 180 degrees at corner; minimal frame transport is undefined."
        )
    if dot_t >= 0.0 and axis_nrm <= 1.0e-12:
        e1 = e1_in - float(binary64_dot(e1_in, t_out)) * t_out
        e1_nrm = float(binary64_norm(e1))
        if e1_nrm <= 1.0e-12:
            raise _SweepCornerError("Incoming sweep frame is degenerate at corner.")
        e1 = e1 / e1_nrm
        return e1, np.cross(t_out, e1)
    angle = atan2(axis_nrm, dot_t)
    axis = axis / axis_nrm
    e1_rot = _rotate_vector_about_axis(e1_in, axis, angle)
    e1 = e1_rot - float(binary64_dot(e1_rot, t_out)) * t_out
    e1_nrm = float(binary64_norm(e1))
    if e1_nrm <= 1.0e-12:
        raise _SweepCornerError("Transported sweep frame collapsed at corner.")
    e1 = e1 / e1_nrm
    return e1, np.cross(t_out, e1)


@dataclass(frozen=True, slots=True)
class _SampledFrames:
    s_local: np.ndarray
    positions: np.ndarray
    tangents: np.ndarray
    e1: np.ndarray
    e2: np.ndarray


def _frames_frenet(
    s_values: np.ndarray,
    tangents: np.ndarray,
    d1_arr: np.ndarray,
    d2_arr: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, str]:
    count = s_values.shape[0]
    e1 = np.empty((count, 3), dtype=np.float64)
    e2 = np.empty((count, 3), dtype=np.float64)
    for idx in range(count):
        speed_sq = float(binary64_dot(d1_arr[idx], d1_arr[idx]))
        b_raw = np.cross(d1_arr[idx], d2_arr[idx])
        b_nrm = float(binary64_norm(b_raw))
        if not isfinite(b_nrm) or b_nrm <= 1.0e-10 * speed_sq:
            return (
                e1,
                e2,
                (
                    f"Frenet frame is undefined at zero-curvature inflection point (s={float(s_values[idx]):.4f})."
                ),
            )
        b_vec = b_raw / b_nrm
        if idx > 0 and float(binary64_dot(e2[idx - 1], b_vec)) < 0.0:
            return (
                e1,
                e2,
                (
                    f"Frenet binormal flips sign across an inflection between "
                    f"s={float(s_values[idx - 1]):.4f} and s={float(s_values[idx]):.4f}."
                ),
            )
        n_vec = np.cross(b_vec, tangents[idx])
        e1[idx] = n_vec / float(binary64_norm(n_vec))
        e2[idx] = b_vec
    return e1, e2, ""


def _frames_rmf(
    positions: np.ndarray,
    tangents: np.ndarray,
    fixed_direction: np.ndarray | None,
    carry_e1: np.ndarray | None,
    carry_tangent: np.ndarray | None,
    /,
) -> tuple[np.ndarray, np.ndarray, str]:
    count = positions.shape[0]
    e1 = np.empty((count, 3), dtype=np.float64)
    e2 = np.empty((count, 3), dtype=np.float64)
    if carry_e1 is not None and carry_tangent is not None:
        e1[0], e2[0] = _transport_frame_across_corner(
            carry_e1, carry_tangent, tangents[0]
        )
    else:
        e1[0] = _initial_rmf_normal(tangents[0], fixed_direction)
        e2[0] = np.cross(tangents[0], e1[0])
    # Exact double-reflection Bishop RMF (Wang, Juttler, Zheng & Liu 2008).
    for idx in range(count - 1):
        v1 = positions[idx + 1] - positions[idx]
        c1 = float(binary64_dot(v1, v1))
        if c1 > 1.0e-24:
            r_l = e1[idx] - (2.0 / c1) * float(binary64_dot(v1, e1[idx])) * v1
            t_l = tangents[idx] - (2.0 / c1) * float(binary64_dot(v1, tangents[idx])) * v1
        else:
            r_l, t_l = e1[idx], tangents[idx]
        v2 = tangents[idx + 1] - t_l
        c2 = float(binary64_dot(v2, v2))
        r_next = (
            r_l - (2.0 / c2) * float(binary64_dot(v2, r_l)) * v2 if c2 > 1.0e-24 else r_l
        )
        r_next = (
            r_next - float(binary64_dot(r_next, tangents[idx + 1])) * tangents[idx + 1]
        )
        r_next = r_next / float(binary64_norm(r_next))
        e1[idx + 1] = r_next
        e2[idx + 1] = np.cross(tangents[idx + 1], r_next)
    return e1, e2, ""


def _frames_fixed_direction(
    s_values: np.ndarray, tangents: np.ndarray, fixed_direction: np.ndarray | None, /
) -> tuple[np.ndarray, np.ndarray, str]:
    count = s_values.shape[0]
    e1 = np.empty((count, 3), dtype=np.float64)
    e2 = np.empty((count, 3), dtype=np.float64)
    if fixed_direction is None:
        return e1, e2, "fixed_direction is required for fixed_direction frame."
    up_hat = fixed_direction / float(binary64_norm(fixed_direction))
    for idx in range(count):
        proj = up_hat - float(binary64_dot(up_hat, tangents[idx])) * tangents[idx]
        nrm = float(binary64_norm(proj))
        if nrm <= 1.0e-8:
            return (
                e1,
                e2,
                (
                    f"Spine tangent becomes parallel to fixed_direction at s={float(s_values[idx]):.4f}."
                ),
            )
        e2_vec = proj / nrm
        e1_vec = np.cross(e2_vec, tangents[idx])
        e1[idx] = e1_vec / float(binary64_norm(e1_vec))
        e2[idx] = e2_vec
    return e1, e2, ""


def _frames_guide_normal(
    s_values: np.ndarray,
    positions: np.ndarray,
    tangents: np.ndarray,
    guide_segment: _SpineSegment | None,
    guide_s0: float,
    guide_s1: float,
    /,
) -> tuple[np.ndarray, np.ndarray, str]:
    count = s_values.shape[0]
    e1 = np.empty((count, 3), dtype=np.float64)
    e2 = np.empty((count, 3), dtype=np.float64)
    if guide_segment is None:
        return e1, e2, "SweepFrameMode 'guide_normal' requires a guide_rail curve."
    for idx, s in enumerate(s_values.tolist()):
        g_pt, _, _ = guide_segment.evaluate_jet(
            guide_s0 + float(s) * (guide_s1 - guide_s0)
        )
        delta = g_pt - positions[idx]
        perp = delta - float(binary64_dot(delta, tangents[idx])) * tangents[idx]
        nrm = float(binary64_norm(perp))
        if nrm <= 1.0e-10:
            return e1, e2, f"Guide rail is collinear with spine tangent at s={s:.4f}."
        e1_vec = perp / nrm
        e1[idx] = e1_vec
        e2[idx] = np.cross(tangents[idx], e1_vec)
    return e1, e2, ""


def _compute_segment_frames(
    segment: _SpineSegment,
    s_values: np.ndarray,
    *,
    frame_mode: SweepFrameMode,
    fixed_direction: np.ndarray | None,
    guide_segment: _SpineSegment | None,
    guide_s0: float,
    guide_s1: float,
    carry_e1: np.ndarray | None,
    carry_tangent: np.ndarray | None,
) -> tuple[_SampledFrames | None, str]:
    """Compute right-handed orthonormal frames (E1, E2, T) along one spine segment."""
    count = s_values.shape[0]
    positions = np.empty((count, 3), dtype=np.float64)
    d1_arr = np.empty((count, 3), dtype=np.float64)
    d2_arr = np.empty((count, 3), dtype=np.float64)
    tangents = np.empty((count, 3), dtype=np.float64)
    for idx, s in enumerate(s_values.tolist()):
        p, d1, d2 = segment.evaluate_jet(float(s))
        speed = float(binary64_norm(d1))
        if not isfinite(speed) or speed <= 1.0e-12:
            return None, f"Spine tangent vanishes at local parameter s={s:.4f}."
        positions[idx], d1_arr[idx], d2_arr[idx] = p, d1, d2
        tangents[idx] = d1 / speed

    match frame_mode:
        case "frenet":
            e1, e2, err = _frames_frenet(s_values, tangents, d1_arr, d2_arr)
        case "rotation_minimizing":
            e1, e2, err = _frames_rmf(
                positions, tangents, fixed_direction, carry_e1, carry_tangent
            )
        case "fixed_direction":
            e1, e2, err = _frames_fixed_direction(s_values, tangents, fixed_direction)
        case "guide_normal":
            e1, e2, err = _frames_guide_normal(
                s_values, positions, tangents, guide_segment, guide_s0, guide_s1
            )
        case _ as unreachable:
            assert_never(unreachable)
    if err:
        return None, err
    return (
        _SampledFrames(
            s_local=s_values, positions=positions, tangents=tangents, e1=e1, e2=e2
        ),
        "",
    )


def _apply_twist_and_scale(
    frames: _SampledFrames,
    s_global_start: float,
    s_global_end: float,
    twist_radians: float,
    end_scale: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return scaled & twisted (E1, E2) basis arrays and scalar scale array."""
    count = frames.s_local.shape[0]
    e1_out = np.empty((count, 3), dtype=np.float64)
    e2_out = np.empty((count, 3), dtype=np.float64)
    scales = np.empty((count,), dtype=np.float64)
    for idx, s_loc in enumerate(frames.s_local.tolist()):
        s_glob = s_global_start + float(s_loc) * (s_global_end - s_global_start)
        phi = s_glob * twist_radians
        scale = 1.0 + s_glob * (end_scale - 1.0)
        cp, sp = cos(phi), sin(phi)
        e1_rot = cp * frames.e1[idx] + sp * frames.e2[idx]
        e2_rot = -sp * frames.e1[idx] + cp * frames.e2[idx]
        e1_out[idx] = scale * e1_rot
        e2_out[idx] = scale * e2_rot
        scales[idx] = scale
    return e1_out, e2_out, scales


def _exact_frame_from_vectors(
    origin: np.ndarray, e1: np.ndarray, e2: np.ndarray, /
) -> _ExactPlaneFrame:
    return _ExactPlaneFrame(
        origin=(
            _float_to_fraction(float(origin[0])),
            _float_to_fraction(float(origin[1])),
            _float_to_fraction(float(origin[2])),
        ),
        first_axis=(
            _float_to_fraction(float(e1[0])),
            _float_to_fraction(float(e1[1])),
            _float_to_fraction(float(e1[2])),
        ),
        second_axis=(
            _float_to_fraction(float(e2[0])),
            _float_to_fraction(float(e2[1])),
            _float_to_fraction(float(e2[2])),
        ),
    )


def _placed_section_exact(
    profile_2d: _ExactCurve,
    origin: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    /,
) -> tuple[_ExactCurve, _ExactPlaneFrame]:
    frame = _exact_frame_from_vectors(origin, e1, e2)
    return _lift_exact_2d_curve_to_plane(profile_2d, frame), frame


def _miter_projected_section(
    profile_2d: _ExactCurve,
    corner: np.ndarray,
    e1_in: np.ndarray,
    e2_in: np.ndarray,
    t_in: np.ndarray,
    t_out: np.ndarray,
    /,
) -> _ExactCurve:
    """Project profile along t_in onto the exact corner bisector plane."""
    t_bis = t_in + t_out
    t_bis = t_bis / float(binary64_norm(t_bis))
    denom = float(binary64_dot(t_in, t_bis))
    # Linear map in (x, y): corner + x * (e1_in - (e1_in.t_bis/denom) t_in) + y * (...)
    e1_m = e1_in - (float(binary64_dot(e1_in, t_bis)) / denom) * t_in
    e2_m = e2_in - (float(binary64_dot(e2_in, t_bis)) / denom) * t_in
    frame = _exact_frame_from_vectors(corner, e1_m, e2_m)
    return _lift_exact_2d_curve_to_plane(profile_2d, frame)


def _iv_vec3_div_pos(vec: _IntervalVec3, denom: _IntervalScalar, /) -> _IntervalVec3:
    inv = _iv_div_pos((1.0, 1.0), denom)
    return _iv_vec3_scale(inv, vec)


def _iv_vec3_hull(a: _IntervalVec3, b: _IntervalVec3, /) -> _IntervalVec3:
    return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])


def _iv_vec3_clamp_unit(vec: _IntervalVec3, /) -> _IntervalVec3:
    return np.maximum(-1.0, vec[0]), np.minimum(1.0, vec[1])


def _iv_vec3_max_norm_hi(vec: _IntervalVec3, /) -> float:
    return _iv_vec3_norm(vec)[1]


@dataclass(frozen=True, slots=True)
class _ExactPolySpline:
    """Clamped exact polynomial B-spline curve on [0, 1] in R^3 (degree >= 0)."""

    degree: int
    knots: tuple[Fraction, ...]
    coeffs: tuple[tuple[Fraction, Fraction, Fraction], ...]
    spans: tuple[RationalBSplineCurveSpan, ...] | None

    def eval_point(self, u: float, /) -> np.ndarray:
        if self.degree == 0:
            u_f = _float_to_fraction(max(0.0, min(1.0, u)))
            n = len(self.coeffs)
            for idx in range(n):
                if self.knots[idx] <= u_f <= self.knots[idx + 1]:
                    c = self.coeffs[idx]
                    return np.asarray(
                        (float(c[0]), float(c[1]), float(c[2])), dtype=np.float64
                    )
            c = self.coeffs[-1]
            return np.asarray((float(c[0]), float(c[1]), float(c[2])), dtype=np.float64)
        knots_f = np.asarray(tuple(float(k) for k in self.knots), dtype=np.float64)
        pts_f = np.asarray(
            tuple((float(c[0]), float(c[1]), float(c[2])) for c in self.coeffs),
            dtype=np.float64,
        )
        span, ders = _bspline_basis_derivs(
            knots_f, self.degree, len(self.coeffs), float(u), 0
        )
        return ders[0] @ pts_f[span - self.degree : span + 1]

    def enclose(self, u_lo: Fraction, u_hi: Fraction, /) -> _IntervalVec3 | None:
        if self.degree == 0:
            acc: _IntervalVec3 | None = None
            for idx, c in enumerate(self.coeffs):
                a, b = self.knots[idx], self.knots[idx + 1]
                if b < u_lo or a > u_hi:
                    continue
                if a == b and not (a == u_lo == u_hi):
                    continue
                iv = _iv_vec3_from_fractions(((c[0], c[0]), (c[1], c[1]), (c[2], c[2])))
                acc = iv if acc is None else _iv_vec3_hull(acc, iv)
            return acc
        if self.spans is None:
            return None
        acc = None
        for sp in self.spans:
            sp_lo = _exact_scalar_to_fraction(sp.parameter_bounds[0])
            sp_hi = _exact_scalar_to_fraction(sp.parameter_bounds[1])
            lo_c = max(u_lo, sp_lo)
            hi_c = min(u_hi, sp_hi)
            if lo_c > hi_c or (lo_c == hi_c and u_lo < u_hi):
                continue
            enc = sp.enclose((lo_c, hi_c))
            if not enc.positive_denominator:
                return None
            iv = _iv_vec3_from_fractions(enc.value_bounds)
            acc = iv if acc is None else _iv_vec3_hull(acc, iv)
        return acc


def _make_exact_poly_spline(
    degree: int,
    knots: tuple[Fraction, ...],
    coeffs: tuple[tuple[Fraction, Fraction, Fraction], ...],
    /,
) -> _ExactPolySpline:
    if degree == 0:
        return _ExactPolySpline(degree=0, knots=knots, coeffs=coeffs, spans=None)
    pts_f = np.asarray(
        tuple((float(c[0]), float(c[1]), float(c[2])) for c in coeffs), dtype=np.float64
    )
    w_f = np.ones((len(coeffs),), dtype=np.float64)
    k_f = np.asarray(tuple(float(k) for k in knots), dtype=np.float64)
    curve = BSplineCurve(
        pts_f,
        w_f,
        k_f,
        degree,
        exact_control_points=coeffs,
        exact_weights=(_ONE,) * len(coeffs),
        exact_knots=knots,
    )
    return _ExactPolySpline(
        degree=degree, knots=knots, coeffs=coeffs, spans=curve.prepare_spans().spans
    )


def _exact_poly_derivative_once(
    degree: int,
    knots: tuple[Fraction, ...],
    coeffs: tuple[tuple[Fraction, Fraction, Fraction], ...],
    /,
) -> tuple[int, tuple[Fraction, ...], tuple[tuple[Fraction, Fraction, Fraction], ...]]:
    if degree <= 0 or len(coeffs) <= 1:
        return 0, (_ZERO, _ONE), ((_ZERO, _ZERO, _ZERO),)
    n = len(coeffs)
    d_coeffs: list[tuple[Fraction, Fraction, Fraction]] = []
    for i in range(n - 1):
        denom = knots[i + degree + 1] - knots[i + 1]
        if denom == _ZERO:
            d_coeffs.append((_ZERO, _ZERO, _ZERO))
        else:
            scale = Fraction(degree) / denom
            d_coeffs.append(
                (
                    scale * (coeffs[i + 1][0] - coeffs[i][0]),
                    scale * (coeffs[i + 1][1] - coeffs[i][1]),
                    scale * (coeffs[i + 1][2] - coeffs[i][2]),
                )
            )
    return degree - 1, knots[1:-1], tuple(d_coeffs)


def _enclose_bspline_curve_spans(
    spans: tuple[RationalBSplineCurveSpan, ...],
    t_lo: Fraction,
    t_hi: Fraction,
    /,
) -> tuple[_IntervalVec3, _IntervalVec3, _IntervalVec3, _IntervalScalar] | None:
    p_acc: _IntervalVec3 | None = None
    d1_acc: _IntervalVec3 | None = None
    d2_acc: _IntervalVec3 | None = None
    w_lo = float("inf")
    w_hi = -float("inf")
    for sp in spans:
        sp_lo = _exact_scalar_to_fraction(sp.parameter_bounds[0])
        sp_hi = _exact_scalar_to_fraction(sp.parameter_bounds[1])
        lo_c = max(t_lo, sp_lo)
        hi_c = min(t_hi, sp_hi)
        if lo_c > hi_c or (lo_c == hi_c and t_lo < t_hi):
            continue
        enc = sp.enclose((lo_c, hi_c))
        if not enc.positive_denominator:
            return None
        p_iv = _iv_vec3_from_fractions(enc.value_bounds)
        d1_iv = _iv_vec3_from_fractions(enc.first_derivative_bounds)
        d2_iv = _iv_vec3_from_fractions(enc.second_derivative_bounds)
        p_acc = p_iv if p_acc is None else _iv_vec3_hull(p_acc, p_iv)
        d1_acc = d1_iv if d1_acc is None else _iv_vec3_hull(d1_acc, d1_iv)
        d2_acc = d2_iv if d2_acc is None else _iv_vec3_hull(d2_acc, d2_iv)
        w_lo = min(w_lo, fraction_down(enc.denominator_bounds[0]))
        w_hi = max(w_hi, fraction_up(enc.denominator_bounds[1]))
    if p_acc is None or d1_acc is None or d2_acc is None:
        return None
    return p_acc, d1_acc, d2_acc, (w_lo, w_hi)


@dataclass(frozen=True, slots=True)
class _PreparedSpineEnclosure:
    segment: _SpineSegment
    supported: bool
    bspline_spans: tuple[RationalBSplineCurveSpan, ...] | None
    n3_spline: _ExactPolySpline | None
    w_splines: (
        tuple[_ExactPolySpline, _ExactPolySpline, _ExactPolySpline, _ExactPolySpline]
        | None
    )
    native_t0: float
    native_t1: float
    break_params: tuple[float, ...]

    def _s_to_u(self, s: float, /) -> float:
        t = self.segment.t0 + s * (self.segment.t1 - self.segment.t0)
        denom = self.native_t1 - self.native_t0
        if denom <= 0.0:
            return s
        return max(0.0, min(1.0, (t - self.native_t0) / denom))

    def eval_jet3(
        self, s: float, /
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p, d1, d2 = self.segment.evaluate_jet(s)
        dt = self.segment.t1 - self.segment.t0
        t = self.segment.t0 + s * dt
        curve = self.segment.curve
        if isinstance(curve, (LineCurve, ExactLineCurve)):
            return p, d1, d2, np.zeros((3,), dtype=np.float64)
        if isinstance(curve, CircleCurve):
            e1 = np.asarray(curve.first_axis, dtype=np.float64)
            e2 = np.asarray(curve.second_axis, dtype=np.float64)
            r = float(curve.radius)
            d3 = r * (sin(t) * e1 - cos(t) * e2) * (dt**3)
            return p, d1, d2, d3
        if isinstance(curve, EllipseCurve):
            e1 = np.asarray(curve.first_axis, dtype=np.float64)
            e2 = np.asarray(curve.second_axis, dtype=np.float64)
            r1 = float(curve.first_radius)
            r2 = float(curve.second_radius)
            d3 = (r1 * sin(t) * e1 - r2 * cos(t) * e2) * (dt**3)
            return p, d1, d2, d3
        if self.n3_spline is not None and self.segment.exact_bspline is not None:
            u = self._s_to_u(s)
            du_ds = dt / max(1.0e-30, self.native_t1 - self.native_t0)
            n3 = self.n3_spline.eval_point(u)
            if self.w_splines is None:
                return p, d1, d2, n3 * (du_ds**3)
            c0_u, c1_u, c2_u = _eval_exact_curve_jet(
                self.segment.exact_bspline, u, max_deriv=2
            )
            w0 = float(self.w_splines[0].eval_point(u)[0])
            w1 = float(self.w_splines[1].eval_point(u)[0])
            w2 = float(self.w_splines[2].eval_point(u)[0])
            w3 = float(self.w_splines[3].eval_point(u)[0])
            c3_u = (n3 - 3.0 * w1 * c2_u - 3.0 * w2 * c1_u - w3 * c0_u) / w0
            return p, d1, d2, c3_u * (du_ds**3)
        return p, d1, d2, np.zeros((3,), dtype=np.float64)

    def enclose(
        self, s_lo: float, s_hi: float, /
    ) -> tuple[_IntervalVec3, _IntervalVec3, _IntervalVec3, _IntervalVec3] | None:
        if not self.supported:
            return None
        seg = self.segment
        curve = seg.curve
        dt = seg.t1 - seg.t0
        t_iv = _iv_add((seg.t0, seg.t0), _iv_mul((s_lo, s_hi), (dt, dt)))
        zero_iv = (np.zeros((3,), dtype=np.float64), np.zeros((3,), dtype=np.float64))
        if isinstance(curve, LineCurve):
            orig = _iv_vec3_const(np.asarray(curve.origin, dtype=np.float64))
            direc = _iv_vec3_const(np.asarray(curve.direction, dtype=np.float64))
            p_iv = _iv_vec3_add(orig, _iv_vec3_scale(t_iv, direc))
            d1_iv = _iv_vec3_scale((dt, dt), direc)
            return p_iv, d1_iv, zero_iv, zero_iv
        if isinstance(curve, ExactLineCurve):
            p0 = _iv_vec3_const(np.asarray(curve.first, dtype=np.float64))
            p1 = _iv_vec3_const(np.asarray(curve.last, dtype=np.float64))
            direc = _iv_vec3_sub(p1, p0)
            p_iv = _iv_vec3_add(p0, _iv_vec3_scale(t_iv, direc))
            d1_iv = _iv_vec3_scale((dt, dt), direc)
            return p_iv, d1_iv, zero_iv, zero_iv
        if isinstance(curve, (CircleCurve, EllipseCurve)):
            c_iv = _iv_vec3_const(np.asarray(curve.center, dtype=np.float64))
            e1_iv = _iv_vec3_const(np.asarray(curve.first_axis, dtype=np.float64))
            e2_iv = _iv_vec3_const(np.asarray(curve.second_axis, dtype=np.float64))
            if isinstance(curve, CircleCurve):
                r1 = r2 = float(curve.radius)
            else:
                r1, r2 = float(curve.first_radius), float(curve.second_radius)
            s_iv, co_iv = _iv_sin_cos(t_iv)
            neg_s = (-s_iv[1], -s_iv[0])
            neg_c = (-co_iv[1], -co_iv[0])
            r1_iv = (r1, r1)
            r2_iv = (r2, r2)
            dt_iv = (dt, dt)
            dt2_iv = _iv_mul(dt_iv, dt_iv)
            dt3_iv = _iv_mul(dt2_iv, dt_iv)
            p_iv = _iv_vec3_add(
                c_iv,
                _iv_vec3_add(
                    _iv_vec3_scale(_iv_mul(r1_iv, co_iv), e1_iv),
                    _iv_vec3_scale(_iv_mul(r2_iv, s_iv), e2_iv),
                ),
            )
            d1_iv = _iv_vec3_scale(
                dt_iv,
                _iv_vec3_add(
                    _iv_vec3_scale(_iv_mul(r1_iv, neg_s), e1_iv),
                    _iv_vec3_scale(_iv_mul(r2_iv, co_iv), e2_iv),
                ),
            )
            d2_iv = _iv_vec3_scale(
                dt2_iv,
                _iv_vec3_add(
                    _iv_vec3_scale(_iv_mul(r1_iv, neg_c), e1_iv),
                    _iv_vec3_scale(_iv_mul(r2_iv, neg_s), e2_iv),
                ),
            )
            d3_iv = _iv_vec3_scale(
                dt3_iv,
                _iv_vec3_add(
                    _iv_vec3_scale(_iv_mul(r1_iv, s_iv), e1_iv),
                    _iv_vec3_scale(_iv_mul(r2_iv, neg_c), e2_iv),
                ),
            )
            return p_iv, d1_iv, d2_iv, d3_iv
        if self.bspline_spans is not None and self.n3_spline is not None:
            t_min = _float_to_fraction(max(self.native_t0, t_iv[0]))
            t_max = _float_to_fraction(min(self.native_t1, t_iv[1]))
            if t_max < t_min:
                t_max = t_min
            res = _enclose_bspline_curve_spans(self.bspline_spans, t_min, t_max)
            if res is None:
                return None
            p_iv, d1_t, d2_t, _ = res
            dt_iv = (dt, dt)
            dt2_iv = _iv_mul(dt_iv, dt_iv)
            d1_iv = _iv_vec3_scale(dt_iv, d1_t)
            d2_iv = _iv_vec3_scale(dt2_iv, d2_t)
            dom_w = self.native_t1 - self.native_t0
            u_lo_f = _float_to_fraction(
                max(0.0, min(1.0, (t_iv[0] - self.native_t0) / dom_w))
            )
            u_hi_f = _float_to_fraction(
                max(0.0, min(1.0, (t_iv[1] - self.native_t0) / dom_w))
            )
            if u_hi_f < u_lo_f:
                u_hi_f = u_lo_f
            du_ds_iv = _iv_div_pos(dt_iv, (dom_w, dom_w))
            du_ds3_iv = _iv_mul(_iv_mul(du_ds_iv, du_ds_iv), du_ds_iv)
            n3_iv = self.n3_spline.enclose(u_lo_f, u_hi_f)
            if n3_iv is None:
                return None
            if self.w_splines is None:
                d3_iv = _iv_vec3_scale(du_ds3_iv, n3_iv)
                return p_iv, d1_iv, d2_iv, d3_iv
            w0_v = self.w_splines[0].enclose(u_lo_f, u_hi_f)
            w1_v = self.w_splines[1].enclose(u_lo_f, u_hi_f)
            w2_v = self.w_splines[2].enclose(u_lo_f, u_hi_f)
            w3_v = self.w_splines[3].enclose(u_lo_f, u_hi_f)
            if w0_v is None or w1_v is None or w2_v is None or w3_v is None:
                return None
            w0_iv = (float(w0_v[0][0]), float(w0_v[1][0]))
            if w0_iv[0] <= 0.0:
                return None
            w1_iv = (float(w1_v[0][0]), float(w1_v[1][0]))
            w2_iv = (float(w2_v[0][0]), float(w2_v[1][0]))
            w3_iv = (float(w3_v[0][0]), float(w3_v[1][0]))
            dom_iv = (dom_w, dom_w)
            dom2_iv = _iv_mul(dom_iv, dom_iv)
            c1_u = _iv_vec3_scale(dom_iv, d1_t)
            c2_u = _iv_vec3_scale(dom2_iv, d2_t)
            num_iv = _iv_vec3_sub(
                _iv_vec3_sub(
                    _iv_vec3_sub(n3_iv, _iv_vec3_scale(_iv_mul((3.0, 3.0), w1_iv), c2_u)),
                    _iv_vec3_scale(_iv_mul((3.0, 3.0), w2_iv), c1_u),
                ),
                _iv_vec3_scale(w3_iv, p_iv),
            )
            c3_u = _iv_vec3_div_pos(num_iv, w0_iv)
            d3_iv = _iv_vec3_scale(du_ds3_iv, c3_u)
            return p_iv, d1_iv, d2_iv, d3_iv
        return None


def _prepare_spine_enclosure(segment: _SpineSegment, /) -> _PreparedSpineEnclosure:
    curve = segment.curve
    if isinstance(curve, (LineCurve, ExactLineCurve, CircleCurve, EllipseCurve)):
        return _PreparedSpineEnclosure(
            segment=segment,
            supported=True,
            bspline_spans=None,
            n3_spline=None,
            w_splines=None,
            native_t0=segment.t0,
            native_t1=segment.t1,
            break_params=(0.0, 1.0),
        )
    if isinstance(curve, BSplineCurve) and segment.exact_bspline is not None:
        bs_spans = curve.prepare_spans().spans
        dom = curve.parameter_domain
        nat_t0 = float(dom[0]) if dom is not None else 0.0
        nat_t1 = float(dom[1]) if dom is not None else 1.0
        ex = segment.exact_bspline
        n0_coeffs = tuple((h[0], h[1], h[2]) for h in ex.hom_points)
        d1, k1, c1 = _exact_poly_derivative_once(ex.degree, ex.knots, n0_coeffs)
        d2, k2, c2 = _exact_poly_derivative_once(d1, k1, c1)
        d3, k3, c3 = _exact_poly_derivative_once(d2, k2, c2)
        n3_spline = _make_exact_poly_spline(d3, k3, c3)
        w_splines: (
            tuple[_ExactPolySpline, _ExactPolySpline, _ExactPolySpline, _ExactPolySpline]
            | None
        ) = None
        if not ex.is_polynomial:
            w0_c = tuple((h[3], _ZERO, _ZERO) for h in ex.hom_points)
            wd1, wk1, wc1 = _exact_poly_derivative_once(ex.degree, ex.knots, w0_c)
            wd2, wk2, wc2 = _exact_poly_derivative_once(wd1, wk1, wc1)
            wd3, wk3, wc3 = _exact_poly_derivative_once(wd2, wk2, wc2)
            w_splines = (
                _make_exact_poly_spline(ex.degree, ex.knots, w0_c),
                _make_exact_poly_spline(wd1, wk1, wc1),
                _make_exact_poly_spline(wd2, wk2, wc2),
                _make_exact_poly_spline(wd3, wk3, wc3),
            )
        dt = segment.t1 - segment.t0
        breaks = {0.0, 1.0}
        for sp in bs_spans:
            for b in sp.parameter_bounds:
                s_val = (float(b) - segment.t0) / dt
                if 0.0 < s_val < 1.0:
                    breaks.add(s_val)
        return _PreparedSpineEnclosure(
            segment=segment,
            supported=True,
            bspline_spans=bs_spans,
            n3_spline=n3_spline,
            w_splines=w_splines,
            native_t0=nat_t0,
            native_t1=nat_t1,
            break_params=tuple(sorted(breaks)),
        )
    return _PreparedSpineEnclosure(
        segment=segment,
        supported=False,
        bspline_spans=None,
        n3_spline=None,
        w_splines=None,
        native_t0=segment.t0,
        native_t1=segment.t1,
        break_params=(0.0, 1.0),
    )


def _skin_3d_curve(
    points: np.ndarray,
    v_params: Sequence[Fraction],
    max_degree: int,
    /,
) -> _ExactCurve:
    """Skin a 3D polynomial B-spline curve through sample points matching _skin_exact_sections."""
    num_v = points.shape[0]
    v_deg = min(max_degree, num_v - 1)
    v_knots = _averaging_knots(v_params, v_deg)
    v_knots_f = np.asarray(tuple(float(k) for k in v_knots), dtype=np.float64)
    mat = np.zeros((num_v, num_v), dtype=np.float64)
    for k in range(num_v):
        span, ders = _bspline_basis_derivs(v_knots_f, v_deg, num_v, float(v_params[k]), 0)
        mat[k, span - v_deg : span + 1] = ders[0]
    ctrl = _solve_collocation(mat, points, "Sweep proxy curve skinning")
    ctrl[0] = points[0]
    ctrl[-1] = points[-1]
    hom = tuple(
        (
            _float_to_fraction(float(ctrl[j, 0])),
            _float_to_fraction(float(ctrl[j, 1])),
            _float_to_fraction(float(ctrl[j, 2])),
            _ONE,
        )
        for j in range(num_v)
    )
    return _ExactCurve(degree=v_deg, knots=v_knots, hom_points=hom, dim=3)


def _pinned_proxy_deltas(
    surf: _ExactSurface,
    profile_2d: _ExactCurve,
    c_tilde: _ExactCurve,
    e1_tilde: _ExactCurve,
    e2_tilde: _ExactCurve,
    /,
) -> tuple[float, float] | None:
    """Sound upper bounds on position & d/dv gap between surf and C_tilde + x E1_tilde + y E2_tilde."""
    nu = profile_2d.num_control_points
    nv = surf.num_v
    if (
        surf.num_u != nu
        or c_tilde.num_control_points != nv
        or e1_tilde.num_control_points != nv
        or e2_tilde.num_control_points != nv
        or surf.v_knots != c_tilde.knots
    ):
        return None
    w_prof = profile_2d.exact_weights()
    for i in range(nu):
        for j in range(nv):
            if surf.hom_grid[i][j][3] != w_prof[i]:
                return None
    prof_pts = profile_2d.control_points_float()
    c_cp = c_tilde.control_points_float()
    e1_cp = e1_tilde.control_points_float()
    e2_cp = e2_tilde.control_points_float()
    vk_f = np.asarray(tuple(float(k) for k in surf.v_knots), dtype=np.float64)
    v_deg = surf.v_degree
    max_pos = 0.0
    max_dv = 0.0
    for i in range(nu):
        xi, yi = float(prof_pts[i, 0]), float(prof_pts[i, 1])
        surf_row = np.asarray(
            tuple(
                (
                    float(surf.hom_grid[i][j][0] / surf.hom_grid[i][j][3]),
                    float(surf.hom_grid[i][j][1] / surf.hom_grid[i][j][3]),
                    float(surf.hom_grid[i][j][2] / surf.hom_grid[i][j][3]),
                )
                for j in range(nv)
            ),
            dtype=np.float64,
        )
        proxy_row = c_cp + xi * e1_cp + yi * e2_cp
        diff = surf_row - proxy_row
        max_pos = max(max_pos, float(np.max(np.linalg.norm(diff, axis=-1))))
        if v_deg >= 1:
            for j in range(nv - 1):
                denom = float(vk_f[j + v_deg + 1] - vk_f[j + 1])
                if denom > 0.0:
                    dv_val = float(binary64_norm(diff[j + 1] - diff[j])) * (v_deg / denom)
                    max_dv = max(max_dv, dv_val)
    return (
        float(np.nextafter(max_pos, np.inf)) if max_pos > 0.0 else 0.0,
        float(np.nextafter(max_dv, np.inf)) if max_dv > 0.0 else 0.0,
    )


def _sweep_linear_segment(
    profile_2d: _ExactCurve,
    segment: _SpineSegment,
    *,
    frame_mode: SweepFrameMode,
    fixed_direction: np.ndarray | None,
    guide_s0: float,
    guide_s1: float,
    s_global_start: float,
    s_global_end: float,
    twist_radians: float,
    end_scale: float,
    carry_e1: np.ndarray | None,
    carry_tangent: np.ndarray | None,
    pinned_start: _ExactCurve | None,
    pinned_end: _ExactCurve | None,
) -> tuple[
    _ExactSurface | None,
    _ExactPlaneFrame | None,
    _ExactPlaneFrame | None,
    np.ndarray | None,
    np.ndarray | None,
    float,
    float,
    str,
]:
    frames, err = _compute_segment_frames(
        segment,
        np.asarray((0.0, 1.0), dtype=np.float64),
        frame_mode=frame_mode,
        fixed_direction=fixed_direction,
        guide_segment=None,
        guide_s0=guide_s0,
        guide_s1=guide_s1,
        carry_e1=carry_e1,
        carry_tangent=carry_tangent,
    )
    if frames is None:
        return None, None, None, None, None, 0.0, 0.0, err
    e1_ts, e2_ts, _ = _apply_twist_and_scale(
        frames, s_global_start, s_global_end, twist_radians, end_scale
    )
    sec0, frame0 = _placed_section_exact(
        profile_2d, frames.positions[0], e1_ts[0], e2_ts[0]
    )
    sec1, frame1 = _placed_section_exact(
        profile_2d, frames.positions[1], e1_ts[1], e2_ts[1]
    )
    s0 = sec0 if pinned_start is None else pinned_start
    s1 = sec1 if pinned_end is None else pinned_end
    if pinned_start is not None or pinned_end is not None:
        p0_arr = s0.control_points_float()
        p1_arr = s1.control_points_float()
        t_seg = frames.tangents[0]
        for idx in range(p0_arr.shape[0]):
            if float(binary64_dot(p1_arr[idx] - p0_arr[idx], t_seg)) <= 1.0e-12:
                return (
                    None,
                    None,
                    None,
                    None,
                    None,
                    0.0,
                    0.0,
                    "Mitered corner inverts sweep segment along spine tangent (cusp/self-intersection).",
                )
    surf = _skin_exact_sections(
        (s0, s1),
        (_ZERO, _ONE),
        ruled=True,
        start_continuity="C0",
        end_continuity="C0",
        start_tangent=None,
        end_tangent=None,
        max_degree=1,
    )
    return surf, frame0, frame1, frames.e1[-1], frames.tangents[-1], 0.0, 0.0, ""


def _enclose_tangent_jet(
    d1_iv: _IntervalVec3,
    d2_iv: _IntervalVec3,
    d3_iv: _IntervalVec3,
    /,
) -> tuple[_IntervalVec3, _IntervalVec3, _IntervalVec3, _IntervalScalar] | None:
    """Return sound (T, T', T'', speed) intervals on a subinterval, or None if speed may vanish."""
    spd_sq = _iv_vec3_norm_sq(d1_iv)
    if spd_sq[0] <= 0.0:
        return None
    spd = _iv_sqrt_nonneg(spd_sq)
    t_iv = _iv_vec3_clamp_unit(_iv_vec3_div_pos(d1_iv, spd))
    d2_dot_t = _iv_vec3_dot(d2_iv, t_iv)
    tp_iv = _iv_vec3_div_pos(_iv_vec3_sub(d2_iv, _iv_vec3_scale(d2_dot_t, t_iv)), spd)
    d3_dot_t = _iv_vec3_dot(d3_iv, t_iv)
    d2_dot_tp = _iv_vec3_dot(d2_iv, tp_iv)
    s_pp = _iv_add(d3_dot_t, d2_dot_tp)
    tpp_num = _iv_vec3_sub(
        _iv_vec3_sub(d3_iv, _iv_vec3_scale(s_pp, t_iv)),
        _iv_vec3_scale(_iv_mul((2.0, 2.0), d2_dot_t), tp_iv),
    )
    tpp_iv = _iv_vec3_div_pos(tpp_num, spd)
    return t_iv, tp_iv, tpp_iv, spd


def _eval_tangent_jet_point(
    d1: np.ndarray, d2: np.ndarray, d3: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    spd = float(binary64_norm(d1))
    if not isfinite(spd) or spd <= 1.0e-12:
        return None
    t_vec = d1 / spd
    d2_dot_t = float(binary64_dot(d2, t_vec))
    tp = (d2 - d2_dot_t * t_vec) / spd
    s_pp = float(binary64_dot(d3, t_vec)) + float(binary64_dot(d2, tp))
    tpp = (d3 - s_pp * t_vec - 2.0 * d2_dot_t * tp) / spd
    return t_vec, tp, tpp, spd


def _twist_scale_point(
    v: float,
    s_global_start: float,
    ds_glob: float,
    twist_radians: float,
    end_scale: float,
    e1: np.ndarray,
    e2: np.ndarray,
    e1_p: np.ndarray,
    e2_p: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s_g = s_global_start + v * ds_glob
    sc = 1.0 + s_g * (end_scale - 1.0)
    sc_p = ds_glob * (end_scale - 1.0)
    phi = s_g * twist_radians
    phi_p = ds_glob * twist_radians
    cp, sp = cos(phi), sin(phi)
    r1 = cp * e1 + sp * e2
    r2 = -sp * e1 + cp * e2
    r1_p = phi_p * r2 + cp * e1_p + sp * e2_p
    r2_p = -phi_p * r1 - sp * e1_p + cp * e2_p
    return (
        sc * r1,
        sc * r2,
        sc_p * r1 + sc * r1_p,
        sc_p * r2 + sc * r2_p,
    )


def _twist_scale_interval(
    v_lo: float,
    v_hi: float,
    s_global_start: float,
    ds_glob: float,
    twist_radians: float,
    end_scale: float,
    e1_iv: _IntervalVec3,
    e2_iv: _IntervalVec3,
    e1p_iv: _IntervalVec3,
    e2p_iv: _IntervalVec3,
    e1pp_iv: _IntervalVec3 | None,
    e2pp_iv: _IntervalVec3 | None,
    /,
) -> tuple[
    _IntervalVec3,
    _IntervalVec3,
    _IntervalVec3,
    _IntervalVec3,
    _IntervalVec3 | None,
    _IntervalVec3 | None,
]:
    sg_iv = _iv_add(
        (s_global_start, s_global_start), _iv_mul((v_lo, v_hi), (ds_glob, ds_glob))
    )
    sc_iv = _iv_add((1.0, 1.0), _iv_mul(sg_iv, (end_scale - 1.0, end_scale - 1.0)))
    sc_p_iv = _iv_mul((ds_glob, ds_glob), (end_scale - 1.0, end_scale - 1.0))
    phi_iv = _iv_mul(sg_iv, (twist_radians, twist_radians))
    phi_p_iv = _iv_mul((ds_glob, ds_glob), (twist_radians, twist_radians))
    sp_iv, cp_iv = _iv_sin_cos(phi_iv)
    neg_sp = (-sp_iv[1], -sp_iv[0])
    neg_phi_p = (-phi_p_iv[1], -phi_p_iv[0])

    r1 = _iv_vec3_add(_iv_vec3_scale(cp_iv, e1_iv), _iv_vec3_scale(sp_iv, e2_iv))
    r2 = _iv_vec3_add(_iv_vec3_scale(neg_sp, e1_iv), _iv_vec3_scale(cp_iv, e2_iv))
    r1_p = _iv_vec3_add(
        _iv_vec3_scale(phi_p_iv, r2),
        _iv_vec3_add(_iv_vec3_scale(cp_iv, e1p_iv), _iv_vec3_scale(sp_iv, e2p_iv)),
    )
    r2_p = _iv_vec3_add(
        _iv_vec3_scale(neg_phi_p, r1),
        _iv_vec3_add(_iv_vec3_scale(neg_sp, e1p_iv), _iv_vec3_scale(cp_iv, e2p_iv)),
    )
    out1 = _iv_vec3_scale(sc_iv, r1)
    out2 = _iv_vec3_scale(sc_iv, r2)
    out1_p = _iv_vec3_add(_iv_vec3_scale(sc_p_iv, r1), _iv_vec3_scale(sc_iv, r1_p))
    out2_p = _iv_vec3_add(_iv_vec3_scale(sc_p_iv, r2), _iv_vec3_scale(sc_iv, r2_p))
    if e1pp_iv is None or e2pp_iv is None:
        return out1, out2, out1_p, out2_p, None, None
    two_phi_p = _iv_mul((2.0, 2.0), phi_p_iv)
    neg_two_phi_p = (-two_phi_p[1], -two_phi_p[0])
    neg_phi_p2 = (-_iv_mul(phi_p_iv, phi_p_iv)[1], -_iv_mul(phi_p_iv, phi_p_iv)[0])
    r1_pp = _iv_vec3_add(
        _iv_vec3_scale(neg_phi_p2, r1),
        _iv_vec3_add(
            _iv_vec3_scale(
                two_phi_p,
                _iv_vec3_add(
                    _iv_vec3_scale(neg_sp, e1p_iv), _iv_vec3_scale(cp_iv, e2p_iv)
                ),
            ),
            _iv_vec3_add(_iv_vec3_scale(cp_iv, e1pp_iv), _iv_vec3_scale(sp_iv, e2pp_iv)),
        ),
    )
    r2_pp = _iv_vec3_add(
        _iv_vec3_scale(neg_phi_p2, r2),
        _iv_vec3_add(
            _iv_vec3_scale(
                neg_two_phi_p,
                _iv_vec3_add(
                    _iv_vec3_scale(cp_iv, e1p_iv), _iv_vec3_scale(sp_iv, e2p_iv)
                ),
            ),
            _iv_vec3_add(_iv_vec3_scale(neg_sp, e1pp_iv), _iv_vec3_scale(cp_iv, e2pp_iv)),
        ),
    )
    two_sc_p = _iv_mul((2.0, 2.0), sc_p_iv)
    out1_pp = _iv_vec3_add(_iv_vec3_scale(two_sc_p, r1_p), _iv_vec3_scale(sc_iv, r1_pp))
    out2_pp = _iv_vec3_add(_iv_vec3_scale(two_sc_p, r2_p), _iv_vec3_scale(sc_iv, r2_pp))
    return out1, out2, out1_p, out2_p, out1_pp, out2_pp


def _direct_frame_eval_and_enclose(
    frame_mode: SweepFrameMode,
    segment: _SpineSegment,
    v_lo: float,
    v_hi: float,
    v_m: float,
    p_m: np.ndarray,
    d1_m: np.ndarray,
    d2_m: np.ndarray,
    d3_m: np.ndarray,
    p_iv: _IntervalVec3,
    d1_iv: _IntervalVec3,
    d2_iv: _IntervalVec3,
    d3_iv: _IntervalVec3,
    t_m: np.ndarray,
    tp_m: np.ndarray,
    t_iv: _IntervalVec3,
    tp_iv: _IntervalVec3,
    tpp_iv: _IntervalVec3,
    fixed_direction: np.ndarray | None,
    guide_prep: _PreparedSpineEnclosure | None,
    guide_s0: float,
    guide_s1: float,
    e1_start: np.ndarray,
    e2_start: np.ndarray,
    /,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    tuple[
        _IntervalVec3,
        _IntervalVec3,
        _IntervalVec3,
        _IntervalVec3,
        _IntervalVec3 | None,
        _IntervalVec3 | None,
    ]
    | None,
    str,
]:
    """Evaluate exact frame jet at v_m and sound interval enclosure over [v_lo, v_hi]."""
    if frame_mode == "rotation_minimizing":
        if segment.is_straight:
            z = np.zeros((3,), dtype=np.float64)
            z_iv = (z.copy(), z.copy())
            return (
                (e1_start, e2_start, z, z),
                (
                    _iv_vec3_const(e1_start),
                    _iv_vec3_const(e2_start),
                    z_iv,
                    z_iv,
                    z_iv,
                    z_iv,
                ),
                "",
            )
        if isinstance(segment.curve, CircleCurve):
            ax1 = np.asarray(segment.curve.first_axis, dtype=np.float64)
            ax2 = np.asarray(segment.curve.second_axis, dtype=np.float64)
            b_vec = np.cross(ax1, ax2)
            b_vec = b_vec / float(binary64_norm(b_vec))
            dt = segment.t1 - segment.t0
            ang_m = v_m * dt
            e1_m = _rotate_vector_about_axis(e1_start, b_vec, ang_m)
            e2_m = _rotate_vector_about_axis(e2_start, b_vec, ang_m)
            e1p_m = dt * np.cross(b_vec, e1_m)
            e2p_m = dt * np.cross(b_vec, e2_m)
            # Interval Rodrigues formula for rotation of constant vector about b_vec by [v_lo, v_hi]*dt.
            ang_iv = _iv_mul((v_lo, v_hi), (dt, dt))
            s_iv, c_iv = _iv_sin_cos(ang_iv)
            one_m_c = _iv_sub((1.0, 1.0), c_iv)
            b_iv = _iv_vec3_const(b_vec)

            def rot_iv(
                v0: np.ndarray,
            ) -> tuple[_IntervalVec3, _IntervalVec3, _IntervalVec3]:
                v0_iv = _iv_vec3_const(v0)
                bxv = _iv_vec3_const(np.cross(b_vec, v0))
                b_dot = float(binary64_dot(b_vec, v0))
                par = _iv_vec3_scale(_iv_mul((b_dot, b_dot), one_m_c), b_iv)
                res = _iv_vec3_add(
                    _iv_vec3_add(_iv_vec3_scale(c_iv, v0_iv), _iv_vec3_scale(s_iv, bxv)),
                    par,
                )
                dp = _iv_vec3_scale((dt, dt), _iv_vec3_cross(b_iv, res))
                dpp = _iv_vec3_scale((dt, dt), _iv_vec3_cross(b_iv, dp))
                return res, dp, dpp

            e1_iv, e1p_iv, e1pp_iv = rot_iv(e1_start)
            e2_iv, e2p_iv, e2pp_iv = rot_iv(e2_start)
            return (
                (e1_m, e2_m, e1p_m, e2p_m),
                (e1_iv, e2_iv, e1p_iv, e2p_iv, e1pp_iv, e2pp_iv),
                "",
            )
        return None, None, "RMF direct enclosure requires straight or circular spine."

    if frame_mode == "fixed_direction":
        if fixed_direction is None:
            return None, None, "fixed_direction is required for fixed_direction frame."
        u_hat = fixed_direction / float(binary64_norm(fixed_direction))
        proj_m = u_hat - float(binary64_dot(u_hat, t_m)) * t_m
        r_m = float(binary64_norm(proj_m))
        if r_m <= 1.0e-8:
            return (
                None,
                None,
                f"Spine tangent becomes parallel to fixed_direction near s={v_m:.4f}.",
            )
        e2_m = proj_m / r_m
        e1_m = np.cross(e2_m, t_m)
        projp_m = (
            -float(binary64_dot(u_hat, tp_m)) * t_m
            - float(binary64_dot(u_hat, t_m)) * tp_m
        )
        e2p_m = (projp_m - float(binary64_dot(projp_m, e2_m)) * e2_m) / r_m
        e1p_m = np.cross(e2p_m, t_m) + np.cross(e2_m, tp_m)

        u_iv = _iv_vec3_const(u_hat)
        u_dot_t = _iv_vec3_dot(u_iv, t_iv)
        proj_iv = _iv_vec3_sub(u_iv, _iv_vec3_scale(u_dot_t, t_iv))
        proj_sq = _iv_vec3_norm_sq(proj_iv)
        if proj_sq[0] <= 0.0:
            return (e1_m, e2_m, e1p_m, e2p_m), None, ""
        r_iv = _iv_sqrt_nonneg(proj_sq)
        e2_iv = _iv_vec3_clamp_unit(_iv_vec3_div_pos(proj_iv, r_iv))
        e1_iv = _iv_vec3_clamp_unit(_iv_vec3_cross(e2_iv, t_iv))
        u_dot_tp = _iv_vec3_dot(u_iv, tp_iv)
        u_dot_tpp = _iv_vec3_dot(u_iv, tpp_iv)
        neg_u_tp = (-u_dot_tp[1], -u_dot_tp[0])
        neg_u_t = (-u_dot_t[1], -u_dot_t[0])
        neg_u_tpp = (-u_dot_tpp[1], -u_dot_tpp[0])
        projp_iv = _iv_vec3_add(
            _iv_vec3_scale(neg_u_tp, t_iv), _iv_vec3_scale(neg_u_t, tp_iv)
        )
        rp_iv = _iv_vec3_dot(projp_iv, e2_iv)
        e2p_iv = _iv_vec3_div_pos(
            _iv_vec3_sub(projp_iv, _iv_vec3_scale(rp_iv, e2_iv)), r_iv
        )
        e1p_iv = _iv_vec3_add(_iv_vec3_cross(e2p_iv, t_iv), _iv_vec3_cross(e2_iv, tp_iv))
        projpp_iv = _iv_vec3_add(
            _iv_vec3_add(
                _iv_vec3_scale(neg_u_tpp, t_iv),
                _iv_vec3_scale(_iv_mul((2.0, 2.0), neg_u_tp), tp_iv),
            ),
            _iv_vec3_scale(neg_u_t, tpp_iv),
        )
        rpp_iv = _iv_add(
            _iv_vec3_dot(projpp_iv, e2_iv), _iv_mul(r_iv, _iv_vec3_norm_sq(e2p_iv))
        )
        e2pp_iv = _iv_vec3_div_pos(
            _iv_vec3_sub(
                _iv_vec3_sub(
                    projpp_iv, _iv_vec3_scale(_iv_mul((2.0, 2.0), rp_iv), e2p_iv)
                ),
                _iv_vec3_scale(rpp_iv, e2_iv),
            ),
            r_iv,
        )
        e1pp_iv = _iv_vec3_add(
            _iv_vec3_add(
                _iv_vec3_cross(e2pp_iv, t_iv),
                _iv_vec3_scale((2.0, 2.0), _iv_vec3_cross(e2p_iv, tp_iv)),
            ),
            _iv_vec3_cross(e2_iv, tpp_iv),
        )
        return (
            (e1_m, e2_m, e1p_m, e2p_m),
            (e1_iv, e2_iv, e1p_iv, e2p_iv, e1pp_iv, e2pp_iv),
            "",
        )

    if frame_mode == "frenet":
        spd_sq_m = float(binary64_dot(d1_m, d1_m))
        braw_m = np.cross(d1_m, d2_m)
        bn_m = float(binary64_norm(braw_m))
        if not isfinite(bn_m) or bn_m <= 1.0e-10 * spd_sq_m:
            return (
                None,
                None,
                f"Frenet frame is undefined at zero-curvature inflection point (s={v_m:.4f}).",
            )
        e2_m = braw_m / bn_m
        e1_m = np.cross(e2_m, t_m)
        brawp_m = np.cross(d1_m, d3_m)
        e2p_m = (brawp_m - float(binary64_dot(brawp_m, e2_m)) * e2_m) / bn_m
        e1p_m = np.cross(e2p_m, t_m) + np.cross(e2_m, tp_m)

        braw_iv = _iv_vec3_cross(d1_iv, d2_iv)
        braw_sq = _iv_vec3_norm_sq(braw_iv)
        if braw_sq[0] <= 0.0:
            return (e1_m, e2_m, e1p_m, e2p_m), None, ""
        bn_iv = _iv_sqrt_nonneg(braw_sq)
        e2_iv = _iv_vec3_clamp_unit(_iv_vec3_div_pos(braw_iv, bn_iv))
        e1_iv = _iv_vec3_clamp_unit(_iv_vec3_cross(e2_iv, t_iv))
        brawp_iv = _iv_vec3_cross(d1_iv, d3_iv)
        e2p_iv = _iv_vec3_div_pos(
            _iv_vec3_sub(brawp_iv, _iv_vec3_scale(_iv_vec3_dot(brawp_iv, e2_iv), e2_iv)),
            bn_iv,
        )
        e1p_iv = _iv_vec3_add(_iv_vec3_cross(e2p_iv, t_iv), _iv_vec3_cross(e2_iv, tp_iv))
        return (e1_m, e2_m, e1p_m, e2p_m), (e1_iv, e2_iv, e1p_iv, e2p_iv, None, None), ""

    if frame_mode == "guide_normal":
        if guide_prep is None:
            return (
                None,
                None,
                "SweepFrameMode 'guide_normal' requires a guide_rail curve.",
            )
        dgs = guide_s1 - guide_s0
        gs_m = guide_s0 + v_m * dgs
        gp_m, gd1_m, _, _ = guide_prep.eval_jet3(gs_m)
        gd1_m = gd1_m * dgs
        delta_m = gp_m - p_m
        deltap_m = gd1_m - d1_m
        d_dot_t_m = float(binary64_dot(delta_m, t_m))
        perp_m = delta_m - d_dot_t_m * t_m
        rn_m = float(binary64_norm(perp_m))
        if rn_m <= 1.0e-10:
            return (
                None,
                None,
                f"Guide rail is collinear with spine tangent at s={v_m:.4f}.",
            )
        e1_m = perp_m / rn_m
        e2_m = np.cross(t_m, e1_m)
        perpp_m = (
            deltap_m
            - (float(binary64_dot(deltap_m, t_m)) + float(binary64_dot(delta_m, tp_m)))
            * t_m
            - d_dot_t_m * tp_m
        )
        e1p_m = (perpp_m - float(binary64_dot(perpp_m, e1_m)) * e1_m) / rn_m
        e2p_m = np.cross(tp_m, e1_m) + np.cross(t_m, e1p_m)

        g_lo_iv = _iv_add((guide_s0, guide_s0), _iv_mul((v_lo, v_hi), (dgs, dgs)))
        g_enc = guide_prep.enclose(max(0.0, g_lo_iv[0]), min(1.0, g_lo_iv[1]))
        if g_enc is None:
            return (e1_m, e2_m, e1p_m, e2p_m), None, ""
        gp_iv = g_enc[0]
        gd1_iv = _iv_vec3_scale((dgs, dgs), g_enc[1])
        delta_iv = _iv_vec3_sub(gp_iv, p_iv)
        deltap_iv = _iv_vec3_sub(gd1_iv, d1_iv)
        d_dot_t = _iv_vec3_dot(delta_iv, t_iv)
        perp_iv = _iv_vec3_sub(delta_iv, _iv_vec3_scale(d_dot_t, t_iv))
        perp_sq = _iv_vec3_norm_sq(perp_iv)
        if perp_sq[0] <= 0.0:
            return (e1_m, e2_m, e1p_m, e2p_m), None, ""
        rn_iv = _iv_sqrt_nonneg(perp_sq)
        e1_iv = _iv_vec3_clamp_unit(_iv_vec3_div_pos(perp_iv, rn_iv))
        e2_iv = _iv_vec3_clamp_unit(_iv_vec3_cross(t_iv, e1_iv))
        c_t = _iv_add(_iv_vec3_dot(deltap_iv, t_iv), _iv_vec3_dot(delta_iv, tp_iv))
        perpp_iv = _iv_vec3_sub(
            _iv_vec3_sub(deltap_iv, _iv_vec3_scale(c_t, t_iv)),
            _iv_vec3_scale(d_dot_t, tp_iv),
        )
        e1p_iv = _iv_vec3_div_pos(
            _iv_vec3_sub(perpp_iv, _iv_vec3_scale(_iv_vec3_dot(perpp_iv, e1_iv), e1_iv)),
            rn_iv,
        )
        e2p_iv = _iv_vec3_add(_iv_vec3_cross(tp_iv, e1_iv), _iv_vec3_cross(t_iv, e1p_iv))
        return (e1_m, e2_m, e1p_m, e2p_m), (e1_iv, e2_iv, e1p_iv, e2p_iv, None, None), ""

    assert_never(frame_mode)


def _initial_v_partition(
    surf_v_knots: tuple[Fraction, ...],
    prep: _PreparedSpineEnclosure,
    guide_prep: _PreparedSpineEnclosure | None,
    guide_s0: float,
    guide_s1: float,
    twist_turn: float,
    /,
) -> list[tuple[float, float]]:
    breaks = {0.0, 1.0}
    for k in surf_v_knots:
        val = float(k)
        if 0.0 < val < 1.0:
            breaks.add(val)
    for b in prep.break_params:
        if 0.0 < b < 1.0:
            breaks.add(b)
    if guide_prep is not None and guide_s1 > guide_s0:
        dgs = guide_s1 - guide_s0
        for gb in guide_prep.break_params:
            sv = (gb - guide_s0) / dgs
            if 0.0 < sv < 1.0:
                breaks.add(sv)
    sorted_b = sorted(breaks)
    # Split intervals so twist change per tile never exceeds pi/4 (catches multi-turn twist!).
    max_dv = 1.0 if twist_turn <= 1.0e-12 else min(1.0, (0.25 * pi) / twist_turn)
    tiles: list[tuple[float, float]] = []
    for a, b in zip(sorted_b, sorted_b[1:], strict=False):
        if b - a <= 1.0e-14:
            continue
        pieces = max(1, int(np.ceil((b - a) / max_dv)))
        if pieces == 1:
            tiles.append((a, b))
        else:
            for j in range(pieces):
                va = a + (b - a) * (j / pieces)
                vb = a + (b - a) * ((j + 1) / pieces)
                tiles.append((va, vb))
    return tiles


def _certify_sweep_direct_frame(
    profile_2d: _ExactCurve,
    segment: _SpineSegment,
    prep: _PreparedSpineEnclosure,
    c_tilde: _ExactCurve,
    e1_tilde: _ExactCurve,
    e2_tilde: _ExactCurve,
    c_spans: tuple[RationalBSplineCurveSpan, ...],
    e1_spans: tuple[RationalBSplineCurveSpan, ...],
    e2_spans: tuple[RationalBSplineCurveSpan, ...],
    pinned_pos_delta: float,
    pinned_dv_delta: float,
    *,
    frame_mode: SweepFrameMode,
    fixed_direction: np.ndarray | None,
    guide_prep: _PreparedSpineEnclosure | None,
    guide_s0: float,
    guide_s1: float,
    s_global_start: float,
    s_global_end: float,
    twist_radians: float,
    end_scale: float,
    e1_start: np.ndarray,
    e2_start: np.ndarray,
    pos_tol: float,
    ang_tol: float,
    need_angular: bool,
) -> tuple[bool, float, float, str]:
    """Sound whole-domain sweep certification for algebraic frames & straight/circular RMF."""
    ds_glob = s_global_end - s_global_start
    twist_turn = abs(twist_radians * ds_glob)
    cp_2d = profile_2d.control_points_float()
    eval_u = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    eval_pts_2d = _eval_exact_curve_samples(profile_2d, eval_u)
    init_tiles = _initial_v_partition(
        c_tilde.knots, prep, guide_prep, guide_s0, guide_s1, twist_turn
    )

    def eval_tile(
        v_lo: float, v_hi: float, depth: int
    ) -> tuple[float, float, float, float, bool, str]:
        """Return (pos_ub, ang_ub, pos_lb, ang_lb, must_split, fatal_err)."""
        v_m = 0.5 * (v_lo + v_hi)
        half = float(np.nextafter(0.5 * (v_hi - v_lo), np.inf))
        p_m, d1_m, d2_m, d3_m = prep.eval_jet3(v_m)
        t_pt = _eval_tangent_jet_point(d1_m, d2_m, d3_m)
        if t_pt is None:
            return (
                float("inf"),
                float("inf"),
                0.0,
                0.0,
                False,
                f"Spine tangent vanishes near s={v_m:.4f}.",
            )
        t_m, tp_m, _, _ = t_pt

        jet_iv = prep.enclose(v_lo, v_hi)
        if jet_iv is None:
            return float("inf"), float("inf"), 0.0, 0.0, True, ""
        p_iv, d1_iv, d2_iv, d3_iv = jet_iv
        t_iv_res = _enclose_tangent_jet(d1_iv, d2_iv, d3_iv)
        if t_iv_res is None:
            return float("inf"), float("inf"), 0.0, 0.0, True, ""
        t_iv, tp_iv, tpp_iv, _ = t_iv_res

        fr_pt, fr_iv, fatal = _direct_frame_eval_and_enclose(
            frame_mode,
            segment,
            v_lo,
            v_hi,
            v_m,
            p_m,
            d1_m,
            d2_m,
            d3_m,
            p_iv,
            d1_iv,
            d2_iv,
            d3_iv,
            t_m,
            tp_m,
            t_iv,
            tp_iv,
            tpp_iv,
            fixed_direction,
            guide_prep,
            guide_s0,
            guide_s1,
            e1_start,
            e2_start,
        )
        if fatal:
            return float("inf"), float("inf"), 0.0, 0.0, False, fatal
        if fr_pt is None:
            return float("inf"), float("inf"), 0.0, 0.0, True, ""
        e1_m, e2_m, e1p_m, e2p_m = fr_pt
        e1ts_m, e2ts_m, e1tsp_m, e2tsp_m = _twist_scale_point(
            v_m,
            s_global_start,
            ds_glob,
            twist_radians,
            end_scale,
            e1_m,
            e2_m,
            e1p_m,
            e2p_m,
        )
        ct_m, ctp_m, _ = _eval_exact_curve_jet(c_tilde, v_m, max_deriv=1)
        e1t_m, e1tp_m, _ = _eval_exact_curve_jet(e1_tilde, v_m, max_deriv=1)
        e2t_m, e2tp_m, _ = _eval_exact_curve_jet(e2_tilde, v_m, max_deriv=1)

        # Midpoint lower-bound check on actual curve points (fast fail-closed + cusp detection).
        dc_m = ct_m - p_m
        de1_m = e1t_m - e1ts_m
        de2_m = e2t_m - e2ts_m
        dcp_m = ctp_m - d1_m
        de1p_m = e1tp_m - e1tsp_m
        de2p_m = e2tp_m - e2tsp_m
        pos_lb = 0.0
        ang_lb = 0.0
        has_pos_tv_t = False
        has_nonpos_tv_t = False
        for k_pt in range(eval_pts_2d.shape[0]):
            xk, yk = float(eval_pts_2d[k_pt, 0]), float(eval_pts_2d[k_pt, 1])
            err_k = float(binary64_norm(dc_m + xk * de1_m + yk * de2_m))
            pos_lb = max(pos_lb, max(0.0, err_k - pinned_pos_delta))
            tv_true = d1_m + xk * e1tsp_m + yk * e2tsp_m
            tv_dot_t = float(binary64_dot(tv_true, t_m))
            if tv_dot_t > 1.0e-12:
                has_pos_tv_t = True
            else:
                has_nonpos_tv_t = True
            tv_approx = ctp_m + xk * e1tp_m + yk * e2tp_m
            n_tr = float(binary64_norm(tv_true))
            n_ap = float(binary64_norm(tv_approx))
            if n_tr <= 1.0e-12:
                return (
                    float("inf"),
                    float("inf"),
                    pos_lb,
                    pi,
                    False,
                    f"Sweep velocity vanishes (cusp detected near s={v_m:.4f}).",
                )
            if n_ap > 1.0e-12:
                cos_a = float(
                    np.clip(binary64_dot(tv_true, tv_approx) / (n_tr * n_ap), -1.0, 1.0)
                )
                ang_lb = max(ang_lb, acos(cos_a))
        if has_pos_tv_t and has_nonpos_tv_t:
            return (
                float("inf"),
                float("inf"),
                pos_lb,
                pi,
                False,
                f"Sweep profile crosses spine center of curvature (cusp detected near s={v_m:.4f}).",
            )
        if fr_iv is None:
            return float("inf"), float("inf"), pos_lb, ang_lb, True, ""

        # Enclose proxy curves over [v_lo, v_hi].
        v_lo_f = _float_to_fraction(v_lo)
        v_hi_f = _float_to_fraction(v_hi)
        c_enc = _enclose_bspline_curve_spans(c_spans, v_lo_f, v_hi_f)
        e1_enc = _enclose_bspline_curve_spans(e1_spans, v_lo_f, v_hi_f)
        e2_enc = _enclose_bspline_curve_spans(e2_spans, v_lo_f, v_hi_f)
        if c_enc is None or e1_enc is None or e2_enc is None:
            return float("inf"), float("inf"), pos_lb, ang_lb, True, ""
        _, ctp_iv, ctpp_iv, _ = c_enc
        _, e1tp_iv, e1tpp_iv, _ = e1_enc
        _, e2tp_iv, e2tpp_iv, _ = e2_enc

        _, _, e1tsp_iv, e2tsp_iv, e1tspp_iv, e2tspp_iv = _twist_scale_interval(
            v_lo,
            v_hi,
            s_global_start,
            ds_glob,
            twist_radians,
            end_scale,
            fr_iv[0],
            fr_iv[1],
            fr_iv[2],
            fr_iv[3],
            fr_iv[4],
            fr_iv[5],
        )
        dcp_iv = _iv_vec3_sub(ctp_iv, d1_iv)
        de1p_iv = _iv_vec3_sub(e1tp_iv, e1tsp_iv)
        de2p_iv = _iv_vec3_sub(e2tp_iv, e2tsp_iv)
        use_order2 = e1tspp_iv is not None and e2tspp_iv is not None
        if use_order2 and e1tspp_iv is not None and e2tspp_iv is not None:
            dcpp_iv = _iv_vec3_sub(ctpp_iv, d2_iv)
            de1pp_iv = _iv_vec3_sub(e1tpp_iv, e1tspp_iv)
            de2pp_iv = _iv_vec3_sub(e2tpp_iv, e2tspp_iv)
        else:
            dcpp_iv = de1pp_iv = de2pp_iv = None

        half2_half = _iv_mul((0.5, 0.5), _iv_mul((half, half), (half, half)))[1]
        pos_ub = 0.0
        dv_err_ub = 0.0
        min_tv_dot_t = float("inf")
        for i in range(cp_2d.shape[0]):
            xi, yi = float(cp_2d[i, 0]), float(cp_2d[i, 1])
            xi_iv, yi_iv = (xi, xi), (yi, yi)
            f0_nrm = float(
                np.nextafter(binary64_norm(dc_m + xi * de1_m + yi * de2_m), np.inf)
            )
            if (
                use_order2
                and dcpp_iv is not None
                and de1pp_iv is not None
                and de2pp_iv is not None
            ):
                f1_nrm = float(
                    np.nextafter(binary64_norm(dcp_m + xi * de1p_m + yi * de2p_m), np.inf)
                )
                f2_iv = _iv_vec3_add(
                    dcpp_iv,
                    _iv_vec3_add(
                        _iv_vec3_scale(xi_iv, de1pp_iv), _iv_vec3_scale(yi_iv, de2pp_iv)
                    ),
                )
                f2_hi = _iv_vec3_max_norm_hi(f2_iv)
                p_i = _iv_add(
                    _iv_add((f0_nrm, f0_nrm), _iv_mul((half, half), (f1_nrm, f1_nrm))),
                    _iv_mul((half2_half, half2_half), (f2_hi, f2_hi)),
                )[1]
                dv_i = _iv_add((f1_nrm, f1_nrm), _iv_mul((half, half), (f2_hi, f2_hi)))[1]
            else:
                f1_iv = _iv_vec3_add(
                    dcp_iv,
                    _iv_vec3_add(
                        _iv_vec3_scale(xi_iv, de1p_iv), _iv_vec3_scale(yi_iv, de2p_iv)
                    ),
                )
                f1_hi = _iv_vec3_max_norm_hi(f1_iv)
                p_i = _iv_add((f0_nrm, f0_nrm), _iv_mul((half, half), (f1_hi, f1_hi)))[1]
                dv_i = f1_hi
            pos_ub = max(pos_ub, p_i)
            dv_err_ub = max(dv_err_ub, dv_i)
            tv_i_iv = _iv_vec3_add(
                d1_iv,
                _iv_vec3_add(
                    _iv_vec3_scale(xi_iv, e1tsp_iv), _iv_vec3_scale(yi_iv, e2tsp_iv)
                ),
            )
            min_tv_dot_t = min(min_tv_dot_t, _iv_vec3_dot(tv_i_iv, t_iv)[0])

        pos_ub = _iv_add((pos_ub, pos_ub), (pinned_pos_delta, pinned_pos_delta))[1]
        dv_err_ub = _iv_add((dv_err_ub, dv_err_ub), (pinned_dv_delta, pinned_dv_delta))[1]
        if not need_angular:
            ang_ub = 0.0
        elif min_tv_dot_t <= 0.0:
            ang_ub = pi
        else:
            ratio = _iv_div_pos((dv_err_ub, dv_err_ub), (min_tv_dot_t, min_tv_dot_t))[1]
            ang_ub = pi if ratio >= 1.0 else float(np.nextafter(asin(ratio), np.inf))
        return pos_ub, ang_ub, pos_lb, ang_lb, False, ""

    # Priority queue ordered by worst normalized tolerance ratio so refinement targets bottlenecks.
    heap: list[tuple[float, int, float, float, float, float, int, bool]] = []
    counter = 0
    max_pos_ub = 0.0
    max_ang_ub = 0.0
    for a, b in init_tiles:
        p_ub, a_ub, p_lb, a_lb, must_split, fatal = eval_tile(a, b, 0)
        if fatal:
            return False, float("inf"), float("inf"), fatal
        if p_lb > pos_tol or (need_angular and a_lb > ang_tol):
            return False, max(p_lb, p_ub), max(a_lb, a_ub), ""
        score = max(
            p_ub / max(pos_tol, 1.0e-15),
            (a_ub / max(ang_tol, 1.0e-15)) if need_angular else 0.0,
        )
        if must_split:
            score = float("inf")
        heapq.heappush(heap, (-score, counter, a, b, p_ub, a_ub, 0, must_split))
        counter += 1

    max_splits = 512
    splits = 0
    while heap:
        neg_sc, _, a, b, p_ub, a_ub, depth, must_split = heap[0]
        if not must_split and p_ub <= pos_tol and (not need_angular or a_ub <= ang_tol):
            break
        if splits >= max_splits or depth >= 14:
            break
        heapq.heappop(heap)
        splits += 1
        mid = 0.5 * (a + b)
        for sub_a, sub_b in ((a, mid), (mid, b)):
            sp_ub, sa_ub, sp_lb, sa_lb, s_must, fatal = eval_tile(sub_a, sub_b, depth + 1)
            if fatal:
                return False, float("inf"), float("inf"), fatal
            if sp_lb > pos_tol or (need_angular and sa_lb > ang_tol):
                return False, max(sp_lb, sp_ub), max(sa_lb, sa_ub), ""
            sc = max(
                sp_ub / max(pos_tol, 1.0e-15),
                (sa_ub / max(ang_tol, 1.0e-15)) if need_angular else 0.0,
            )
            if s_must:
                sc = float("inf")
            heapq.heappush(
                heap, (-sc, counter, sub_a, sub_b, sp_ub, sa_ub, depth + 1, s_must)
            )
            counter += 1

    any_unresolved_sing = False
    for _, _, _, _, p_ub, a_ub, _, must_split in heap:
        if must_split:
            any_unresolved_sing = True
        max_pos_ub = max(max_pos_ub, p_ub)
        max_ang_ub = max(max_ang_ub, a_ub)
    if any_unresolved_sing:
        return (
            False,
            max_pos_ub,
            max_ang_ub,
            f"Could not certify singularity-free {frame_mode} sweep frame over entire spine.",
        )
    ok = max_pos_ub <= pos_tol and (not need_angular or max_ang_ub <= ang_tol)
    return ok, max_pos_ub, max_ang_ub, ""


def _untwist_proxy_point(
    v: float,
    s_global_start: float,
    ds_glob: float,
    twist_radians: float,
    end_scale: float,
    e1t: np.ndarray,
    e1tp: np.ndarray,
    e2t: np.ndarray,
    e2tp: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return un-scaled, un-twisted (U1, U2, U1', U2') of the spline proxy at v."""
    s_g = s_global_start + v * ds_glob
    sc = 1.0 + s_g * (end_scale - 1.0)
    sc_p = ds_glob * (end_scale - 1.0)
    phi = s_g * twist_radians
    phi_p = ds_glob * twist_radians
    cp, sp = cos(phi), sin(phi)
    q1 = cp * e1t - sp * e2t
    q2 = sp * e1t + cp * e2t
    q1_p = -phi_p * q2 + cp * e1tp - sp * e2tp
    q2_p = phi_p * q1 + sp * e1tp + cp * e2tp
    u1 = q1 / sc
    u2 = q2 / sc
    u1_p = (q1_p - sc_p * u1) / sc
    u2_p = (q2_p - sc_p * u2) / sc
    return u1, u2, u1_p, u2_p


def _untwist_proxy_interval(
    v_lo: float,
    v_hi: float,
    s_global_start: float,
    ds_glob: float,
    twist_radians: float,
    end_scale: float,
    e1_iv: _IntervalVec3,
    e1p_iv: _IntervalVec3,
    e1pp_iv: _IntervalVec3,
    e2_iv: _IntervalVec3,
    e2p_iv: _IntervalVec3,
    e2pp_iv: _IntervalVec3,
    /,
) -> tuple[
    _IntervalVec3,
    _IntervalVec3,
    _IntervalVec3,
    _IntervalVec3,
    _IntervalVec3,
    _IntervalVec3,
    _IntervalScalar,
    _IntervalScalar,
    _IntervalScalar,
]:
    sg_iv = _iv_add(
        (s_global_start, s_global_start), _iv_mul((v_lo, v_hi), (ds_glob, ds_glob))
    )
    sc_iv = _iv_add((1.0, 1.0), _iv_mul(sg_iv, (end_scale - 1.0, end_scale - 1.0)))
    sc_p_iv = _iv_mul((ds_glob, ds_glob), (end_scale - 1.0, end_scale - 1.0))
    phi_iv = _iv_mul(sg_iv, (twist_radians, twist_radians))
    phi_p_iv = _iv_mul((ds_glob, ds_glob), (twist_radians, twist_radians))
    sp_iv, cp_iv = _iv_sin_cos(phi_iv)
    neg_sp = (-sp_iv[1], -sp_iv[0])
    neg_phi_p = (-phi_p_iv[1], -phi_p_iv[0])
    neg_phi_p2 = (-_iv_mul(phi_p_iv, phi_p_iv)[1], -_iv_mul(phi_p_iv, phi_p_iv)[0])
    two_phi_p = _iv_mul((2.0, 2.0), phi_p_iv)
    neg_two_phi_p = (-two_phi_p[1], -two_phi_p[0])

    q1 = _iv_vec3_add(_iv_vec3_scale(cp_iv, e1_iv), _iv_vec3_scale(neg_sp, e2_iv))
    q2 = _iv_vec3_add(_iv_vec3_scale(sp_iv, e1_iv), _iv_vec3_scale(cp_iv, e2_iv))
    q1_p = _iv_vec3_add(
        _iv_vec3_scale(neg_phi_p, q2),
        _iv_vec3_add(_iv_vec3_scale(cp_iv, e1p_iv), _iv_vec3_scale(neg_sp, e2p_iv)),
    )
    q2_p = _iv_vec3_add(
        _iv_vec3_scale(phi_p_iv, q1),
        _iv_vec3_add(_iv_vec3_scale(sp_iv, e1p_iv), _iv_vec3_scale(cp_iv, e2p_iv)),
    )
    q1_pp = _iv_vec3_add(
        _iv_vec3_scale(neg_phi_p2, q1),
        _iv_vec3_add(
            _iv_vec3_scale(
                neg_two_phi_p,
                _iv_vec3_add(
                    _iv_vec3_scale(sp_iv, e1p_iv), _iv_vec3_scale(cp_iv, e2p_iv)
                ),
            ),
            _iv_vec3_add(_iv_vec3_scale(cp_iv, e1pp_iv), _iv_vec3_scale(neg_sp, e2pp_iv)),
        ),
    )
    q2_pp = _iv_vec3_add(
        _iv_vec3_scale(neg_phi_p2, q2),
        _iv_vec3_add(
            _iv_vec3_scale(
                two_phi_p,
                _iv_vec3_add(
                    _iv_vec3_scale(cp_iv, e1p_iv), _iv_vec3_scale(neg_sp, e2p_iv)
                ),
            ),
            _iv_vec3_add(_iv_vec3_scale(sp_iv, e1pp_iv), _iv_vec3_scale(cp_iv, e2pp_iv)),
        ),
    )
    u1 = _iv_vec3_div_pos(q1, sc_iv)
    u2 = _iv_vec3_div_pos(q2, sc_iv)
    u1_p = _iv_vec3_div_pos(_iv_vec3_sub(q1_p, _iv_vec3_scale(sc_p_iv, u1)), sc_iv)
    u2_p = _iv_vec3_div_pos(_iv_vec3_sub(q2_p, _iv_vec3_scale(sc_p_iv, u2)), sc_iv)
    two_sc_p = _iv_mul((2.0, 2.0), sc_p_iv)
    u1_pp = _iv_vec3_div_pos(_iv_vec3_sub(q1_pp, _iv_vec3_scale(two_sc_p, u1_p)), sc_iv)
    u2_pp = _iv_vec3_div_pos(_iv_vec3_sub(q2_pp, _iv_vec3_scale(two_sc_p, u2_p)), sc_iv)
    return u1, u2, u1_p, u2_p, u1_pp, u2_pp, sc_iv, sc_p_iv, phi_p_iv


def _certify_sweep_general_rmf(
    profile_2d: _ExactCurve,
    prep: _PreparedSpineEnclosure,
    c_tilde: _ExactCurve,
    e1_tilde: _ExactCurve,
    e2_tilde: _ExactCurve,
    c_spans: tuple[RationalBSplineCurveSpan, ...],
    e1_spans: tuple[RationalBSplineCurveSpan, ...],
    e2_spans: tuple[RationalBSplineCurveSpan, ...],
    pinned_pos_delta: float,
    pinned_dv_delta: float,
    *,
    s_global_start: float,
    s_global_end: float,
    twist_radians: float,
    end_scale: float,
    e1_start: np.ndarray,
    e2_start: np.ndarray,
    pos_tol: float,
    ang_tol: float,
    need_angular: bool,
) -> tuple[bool, float, float, str]:
    """Sound whole-domain certification for general 3D RMF via skew-symmetric ODE defect."""
    ds_glob = s_global_end - s_global_start
    twist_turn = abs(twist_radians * ds_glob)
    cp_2d = profile_2d.control_points_float()
    rx_max = max(float(np.max(np.abs(cp_2d[:, 0]))), 0.0)
    ry_max = max(float(np.max(np.abs(cp_2d[:, 1]))), 0.0)
    r_prof = float(np.max(np.linalg.norm(cp_2d, axis=-1)))
    init_tiles = _initial_v_partition(c_tilde.knots, prep, None, 0.0, 1.0, twist_turn)

    # Initial endpoint mismatch between exact E_k(0) and spline proxy U_k(0).
    e1t0, _, _ = _eval_exact_curve_jet(e1_tilde, 0.0, max_deriv=0)
    e2t0, _, _ = _eval_exact_curve_jet(e2_tilde, 0.0, max_deriv=0)
    z3 = np.zeros((3,), dtype=np.float64)
    u1_0, u2_0, _, _ = _untwist_proxy_point(
        0.0, s_global_start, ds_glob, twist_radians, end_scale, e1t0, z3, e2t0, z3
    )
    delta1_0 = float(np.nextafter(binary64_norm(e1_start - u1_0), np.inf))
    delta2_0 = float(np.nextafter(binary64_norm(e2_start - u2_0), np.inf))

    @dataclass(frozen=True, slots=True)
    class _RmfTileData:
        v_lo: float
        v_hi: float
        depth: int
        must_split: bool
        dc_ub: float
        dcp_ub: float
        dc_lb: float
        rho1_mid_int: float
        rho2_mid_int: float
        rho1_gap_int: float
        rho2_gap_int: float
        rho1_max: float
        rho2_max: float
        tp_hi: float
        sc_hi: float
        sc_p_abs: float
        phi_p_abs: float
        min_tv_dot_t: float

    def eval_rmf_tile(v_lo: float, v_hi: float, depth: int) -> tuple[_RmfTileData, str]:
        v_m = 0.5 * (v_lo + v_hi)
        h = float(np.nextafter(v_hi - v_lo, np.inf))
        half = float(np.nextafter(0.5 * (v_hi - v_lo), np.inf))
        qtr_h2 = _iv_mul((0.25, 0.25), _iv_mul((h, h), (h, h)))[1]
        half2_half = _iv_mul((0.5, 0.5), _iv_mul((half, half), (half, half)))[1]

        p_m, d1_m, d2_m, d3_m = prep.eval_jet3(v_m)
        t_pt = _eval_tangent_jet_point(d1_m, d2_m, d3_m)
        if t_pt is None:
            return (
                _RmfTileData(
                    v_lo,
                    v_hi,
                    depth,
                    True,
                    float("inf"),
                    float("inf"),
                    0.0,
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    1.0,
                    0.0,
                    0.0,
                    -1.0,
                ),
                f"Spine tangent vanishes near s={v_m:.4f}.",
            )
        t_m, tp_m, _, _ = t_pt
        jet_iv = prep.enclose(v_lo, v_hi)
        if jet_iv is None:
            return (
                _RmfTileData(
                    v_lo,
                    v_hi,
                    depth,
                    True,
                    float("inf"),
                    float("inf"),
                    0.0,
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    1.0,
                    0.0,
                    0.0,
                    -1.0,
                ),
                "",
            )
        _, d1_iv, d2_iv, d3_iv = jet_iv
        t_res = _enclose_tangent_jet(d1_iv, d2_iv, d3_iv)
        if t_res is None:
            return (
                _RmfTileData(
                    v_lo,
                    v_hi,
                    depth,
                    True,
                    float("inf"),
                    float("inf"),
                    0.0,
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    1.0,
                    0.0,
                    0.0,
                    -1.0,
                ),
                "",
            )
        t_iv, tp_iv, tpp_iv, _ = t_res

        v_lo_f, v_hi_f = _float_to_fraction(v_lo), _float_to_fraction(v_hi)
        c_enc = _enclose_bspline_curve_spans(c_spans, v_lo_f, v_hi_f)
        e1_enc = _enclose_bspline_curve_spans(e1_spans, v_lo_f, v_hi_f)
        e2_enc = _enclose_bspline_curve_spans(e2_spans, v_lo_f, v_hi_f)
        if c_enc is None or e1_enc is None or e2_enc is None:
            return (
                _RmfTileData(
                    v_lo,
                    v_hi,
                    depth,
                    True,
                    float("inf"),
                    float("inf"),
                    0.0,
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    1.0,
                    0.0,
                    0.0,
                    -1.0,
                ),
                "",
            )
        _, _, ctpp_iv, _ = c_enc
        e1_iv, e1p_iv, e1pp_iv, _ = e1_enc
        e2_iv, e2p_iv, e2pp_iv, _ = e2_enc

        ct_m, ctp_m, _ = _eval_exact_curve_jet(c_tilde, v_m, max_deriv=1)
        e1t_m, e1tp_m, _ = _eval_exact_curve_jet(e1_tilde, v_m, max_deriv=1)
        e2t_m, e2tp_m, _ = _eval_exact_curve_jet(e2_tilde, v_m, max_deriv=1)

        # Spine position & velocity error via 2nd-order Taylor around v_m.
        dc_m_nrm = float(np.nextafter(binary64_norm(ct_m - p_m), np.inf))
        dcp_m_nrm = float(np.nextafter(binary64_norm(ctp_m - d1_m), np.inf))
        dcpp_hi = _iv_vec3_max_norm_hi(_iv_vec3_sub(ctpp_iv, d2_iv))
        dc_ub = _iv_add(
            _iv_add((dc_m_nrm, dc_m_nrm), _iv_mul((half, half), (dcp_m_nrm, dcp_m_nrm))),
            _iv_mul((half2_half, half2_half), (dcpp_hi, dcpp_hi)),
        )[1]
        dcp_ub = _iv_add(
            (dcp_m_nrm, dcp_m_nrm), _iv_mul((half, half), (dcpp_hi, dcpp_hi))
        )[1]

        # Skew-symmetric RMF ODE defect rho_k(v) = U_k'(v) - A(v) U_k(v) where A(v) X = (T.X)T' - (T'.X)T.
        u1_m, u2_m, u1p_m, u2p_m = _untwist_proxy_point(
            v_m,
            s_global_start,
            ds_glob,
            twist_radians,
            end_scale,
            e1t_m,
            e1tp_m,
            e2t_m,
            e2tp_m,
        )
        a_u1_m = (
            float(binary64_dot(t_m, u1_m)) * tp_m - float(binary64_dot(tp_m, u1_m)) * t_m
        )
        a_u2_m = (
            float(binary64_dot(t_m, u2_m)) * tp_m - float(binary64_dot(tp_m, u2_m)) * t_m
        )
        rho1_m = float(np.nextafter(binary64_norm(u1p_m - a_u1_m), np.inf))
        rho2_m = float(np.nextafter(binary64_norm(u2p_m - a_u2_m), np.inf))

        u1_iv, u2_iv, u1p_iv, u2p_iv, u1pp_iv, u2pp_iv, sc_iv, sc_p_iv, phi_p_iv = (
            _untwist_proxy_interval(
                v_lo,
                v_hi,
                s_global_start,
                ds_glob,
                twist_radians,
                end_scale,
                e1_iv,
                e1p_iv,
                e1pp_iv,
                e2_iv,
                e2p_iv,
                e2pp_iv,
            )
        )

        def apply_skew(
            a_v: _IntervalVec3, b_v: _IntervalVec3, x_v: _IntervalVec3
        ) -> _IntervalVec3:
            return _iv_vec3_sub(
                _iv_vec3_scale(_iv_vec3_dot(a_v, x_v), b_v),
                _iv_vec3_scale(_iv_vec3_dot(b_v, x_v), a_v),
            )

        # rho_k'(I) = U_k''(I) - A'(I) U_k(I) - A(I) U_k'(I), where A'(I) X = (T.X)T'' - (T''.X)T.
        rho1p_iv = _iv_vec3_sub(
            _iv_vec3_sub(u1pp_iv, apply_skew(t_iv, tpp_iv, u1_iv)),
            apply_skew(t_iv, tp_iv, u1p_iv),
        )
        rho2p_iv = _iv_vec3_sub(
            _iv_vec3_sub(u2pp_iv, apply_skew(t_iv, tpp_iv, u2_iv)),
            apply_skew(t_iv, tp_iv, u2p_iv),
        )
        rho1p_hi = _iv_vec3_max_norm_hi(rho1p_iv)
        rho2p_hi = _iv_vec3_max_norm_hi(rho2p_iv)

        rho1_mid_int = _iv_mul((h, h), (rho1_m, rho1_m))[1]
        rho2_mid_int = _iv_mul((h, h), (rho2_m, rho2_m))[1]
        rho1_gap_int = _iv_mul((qtr_h2, qtr_h2), (rho1p_hi, rho1p_hi))[1]
        rho2_gap_int = _iv_mul((qtr_h2, qtr_h2), (rho2p_hi, rho2p_hi))[1]
        rho1_max = _iv_add((rho1_m, rho1_m), _iv_mul((half, half), (rho1p_hi, rho1p_hi)))[
            1
        ]
        rho2_max = _iv_add((rho2_m, rho2_m), _iv_mul((half, half), (rho2p_hi, rho2p_hi)))[
            1
        ]

        tp_hi = _iv_vec3_max_norm_hi(tp_iv)
        sc_hi = max(abs(sc_iv[0]), abs(sc_iv[1]))
        sc_p_abs = max(abs(sc_p_iv[0]), abs(sc_p_iv[1]))
        phi_p_abs = max(abs(phi_p_iv[0]), abs(phi_p_iv[1]))

        # Conservative lower bound on S_v . T using spline derivatives on [v_lo, v_hi].
        min_sv_t = float("inf")
        for i in range(cp_2d.shape[0]):
            xi_iv = (float(cp_2d[i, 0]), float(cp_2d[i, 0]))
            yi_iv = (float(cp_2d[i, 1]), float(cp_2d[i, 1]))
            sv_i = _iv_vec3_add(
                c_enc[1],
                _iv_vec3_add(
                    _iv_vec3_scale(xi_iv, e1p_iv), _iv_vec3_scale(yi_iv, e2p_iv)
                ),
            )
            min_sv_t = min(min_sv_t, _iv_vec3_dot(sv_i, t_iv)[0])

        return (
            _RmfTileData(
                v_lo=v_lo,
                v_hi=v_hi,
                depth=depth,
                must_split=False,
                dc_ub=dc_ub,
                dcp_ub=dcp_ub,
                dc_lb=float(binary64_norm(ct_m - p_m)),
                rho1_mid_int=rho1_mid_int,
                rho2_mid_int=rho2_mid_int,
                rho1_gap_int=rho1_gap_int,
                rho2_gap_int=rho2_gap_int,
                rho1_max=rho1_max,
                rho2_max=rho2_max,
                tp_hi=tp_hi,
                sc_hi=sc_hi,
                sc_p_abs=sc_p_abs,
                phi_p_abs=phi_p_abs,
                min_tv_dot_t=min_sv_t,
            ),
            "",
        )

    def summarize(tiles: list[_RmfTileData]) -> tuple[float, float, bool]:
        d1_int = delta1_0
        d2_int = delta2_0
        any_must = False
        for t in tiles:
            if t.must_split:
                any_must = True
                return float("inf"), float("inf"), True
            d1_int = _iv_add(
                (d1_int, d1_int),
                _iv_add(
                    (t.rho1_mid_int, t.rho1_mid_int), (t.rho1_gap_int, t.rho1_gap_int)
                ),
            )[1]
            d2_int = _iv_add(
                (d2_int, d2_int),
                _iv_add(
                    (t.rho2_mid_int, t.rho2_mid_int), (t.rho2_gap_int, t.rho2_gap_int)
                ),
            )[1]
        d_comb = _iv_add((d1_int, d1_int), (d2_int, d2_int))[1]
        pos_ub = 0.0
        ang_ub = 0.0
        for t in tiles:
            de_pos = _iv_mul((t.sc_hi, t.sc_hi), (d_comb, d_comb))[1]
            p_t = _iv_add(
                _iv_add(
                    (t.dc_ub, t.dc_ub),
                    _iv_mul((rx_max + ry_max, rx_max + ry_max), (de_pos, de_pos)),
                ),
                (pinned_pos_delta, pinned_pos_delta),
            )[1]
            pos_ub = max(pos_ub, p_t)
            if need_angular:
                d1p = _iv_add(
                    _iv_mul((t.tp_hi, t.tp_hi), (d1_int, d1_int)),
                    (t.rho1_max, t.rho1_max),
                )[1]
                d2p = _iv_add(
                    _iv_mul((t.tp_hi, t.tp_hi), (d2_int, d2_int)),
                    (t.rho2_max, t.rho2_max),
                )[1]
                dp_comb = _iv_add((d1p, d1p), (d2p, d2p))[1]
                rate = _iv_add(
                    (t.sc_p_abs, t.sc_p_abs),
                    _iv_mul((t.sc_hi, t.sc_hi), (t.phi_p_abs, t.phi_p_abs)),
                )[1]
                de_vel = _iv_add(
                    _iv_mul((rate, rate), (d_comb, d_comb)),
                    _iv_mul((t.sc_hi, t.sc_hi), (dp_comb, dp_comb)),
                )[1]
                dv_err = _iv_add(
                    _iv_add(
                        (t.dcp_ub, t.dcp_ub),
                        _iv_mul((rx_max + ry_max, rx_max + ry_max), (de_vel, de_vel)),
                    ),
                    (pinned_dv_delta, pinned_dv_delta),
                )[1]
                # Lower bound on ||T_v|| >= min_sv_t - dv_err.
                v_min = float(np.nextafter(t.min_tv_dot_t - dv_err, -np.inf))
                if v_min <= 0.0:
                    ang_ub = pi
                else:
                    ratio = _iv_div_pos((dv_err, dv_err), (v_min, v_min))[1]
                    ang_ub = max(
                        ang_ub,
                        pi if ratio >= 1.0 else float(np.nextafter(asin(ratio), np.inf)),
                    )
        return pos_ub, ang_ub, any_must

    tiles: list[_RmfTileData] = []
    for a, b in init_tiles:
        td, fatal = eval_rmf_tile(a, b, 0)
        if fatal:
            return False, float("inf"), float("inf"), fatal
        tiles.append(td)

    # Adaptive priority refinement on discretization gaps up to 512 total tiles.
    max_tiles = 512
    while len(tiles) < max_tiles:
        pos_ub, ang_ub, any_must = summarize(tiles)
        if not any_must and pos_ub <= pos_tol and (not need_angular or ang_ub <= ang_tol):
            return True, pos_ub, ang_ub, ""
        # Early fail-fast if the spine-alone midpoint error or midpoint defect integral already exceeds pos_tol!
        if not any_must:
            if max(t.dc_lb for t in tiles) > pos_tol + pinned_pos_delta:
                return False, pos_ub, ang_ub, ""
            mid_def_sum = sum(t.rho1_mid_int + t.rho2_mid_int for t in tiles)
            gap_def_sum = sum(t.rho1_gap_int + t.rho2_gap_int for t in tiles)
            if gap_def_sum < 0.05 * mid_def_sum and r_prof * mid_def_sum > 4.0 * pos_tol:
                return False, pos_ub, ang_ub, ""
        # Split the tile with largest must_split flag or largest defect/discretization gap.
        worst_idx = -1
        worst_score = -1.0
        for idx, t in enumerate(tiles):
            if t.depth >= 12:
                continue
            sc = (
                float("inf")
                if t.must_split
                else (t.rho1_gap_int + t.rho2_gap_int) * max(1.0, r_prof) + t.dc_ub
            )
            if sc > worst_score:
                worst_score = sc
                worst_idx = idx
        if worst_idx < 0:
            break
        t_old = tiles.pop(worst_idx)
        mid = 0.5 * (t_old.v_lo + t_old.v_hi)
        t_l, f_l = eval_rmf_tile(t_old.v_lo, mid, t_old.depth + 1)
        if f_l:
            return False, float("inf"), float("inf"), f_l
        t_r, f_r = eval_rmf_tile(mid, t_old.v_hi, t_old.depth + 1)
        if f_r:
            return False, float("inf"), float("inf"), f_r
        tiles.append(t_l)
        tiles.append(t_r)

    pos_ub, ang_ub, any_must = summarize(tiles)
    if any_must:
        return (
            False,
            pos_ub,
            ang_ub,
            "Could not certify singularity-free RMF sweep along spine.",
        )
    ok = pos_ub <= pos_tol and (not need_angular or ang_ub <= ang_tol)
    return ok, pos_ub, ang_ub, ""


def _certify_sweep_segment_bounds(
    profile_2d: _ExactCurve,
    segment: _SpineSegment,
    prep: _PreparedSpineEnclosure,
    surf: _ExactSurface,
    c_tilde: _ExactCurve,
    e1_tilde: _ExactCurve,
    e2_tilde: _ExactCurve,
    *,
    frame_mode: SweepFrameMode,
    fixed_direction: np.ndarray | None,
    guide_prep: _PreparedSpineEnclosure | None,
    guide_s0: float,
    guide_s1: float,
    s_global_start: float,
    s_global_end: float,
    twist_radians: float,
    end_scale: float,
    e1_start: np.ndarray,
    e2_start: np.ndarray,
    pos_tol: float,
    ang_tol: float,
    need_angular: bool,
) -> tuple[bool, float, float, str]:
    """Certify continuous whole-domain position and angular error of one swept segment."""
    if not prep.supported:
        return (
            False,
            float("inf"),
            float("inf"),
            "Sweep spine curve type does not provide rigorous interval enclosures.",
        )
    if frame_mode == "guide_normal" and (guide_prep is None or not guide_prep.supported):
        return (
            False,
            float("inf"),
            float("inf"),
            "Sweep guide rail curve type does not provide rigorous interval enclosures.",
        )
    deltas = _pinned_proxy_deltas(surf, profile_2d, c_tilde, e1_tilde, e2_tilde)
    if deltas is None:
        return (
            False,
            float("inf"),
            float("inf"),
            "Sweep surface weights or parameterization are incompatible with proxy certification.",
        )
    pinned_pos_delta, pinned_dv_delta = deltas
    c_spans = c_tilde.to_bspline_curve().prepare_spans().spans
    e1_spans = e1_tilde.to_bspline_curve().prepare_spans().spans
    e2_spans = e2_tilde.to_bspline_curve().prepare_spans().spans
    use_direct = frame_mode != "rotation_minimizing" or (
        segment.is_straight or isinstance(segment.curve, CircleCurve)
    )
    if use_direct:
        return _certify_sweep_direct_frame(
            profile_2d,
            segment,
            prep,
            c_tilde,
            e1_tilde,
            e2_tilde,
            c_spans,
            e1_spans,
            e2_spans,
            pinned_pos_delta,
            pinned_dv_delta,
            frame_mode=frame_mode,
            fixed_direction=fixed_direction,
            guide_prep=guide_prep,
            guide_s0=guide_s0,
            guide_s1=guide_s1,
            s_global_start=s_global_start,
            s_global_end=s_global_end,
            twist_radians=twist_radians,
            end_scale=end_scale,
            e1_start=e1_start,
            e2_start=e2_start,
            pos_tol=pos_tol,
            ang_tol=ang_tol,
            need_angular=need_angular,
        )
    return _certify_sweep_general_rmf(
        profile_2d,
        prep,
        c_tilde,
        e1_tilde,
        e2_tilde,
        c_spans,
        e1_spans,
        e2_spans,
        pinned_pos_delta,
        pinned_dv_delta,
        s_global_start=s_global_start,
        s_global_end=s_global_end,
        twist_radians=twist_radians,
        end_scale=end_scale,
        e1_start=e1_start,
        e2_start=e2_start,
        pos_tol=pos_tol,
        ang_tol=ang_tol,
        need_angular=need_angular,
    )


def _sweep_single_segment_surface(
    profile_2d: _ExactCurve,
    segment: _SpineSegment,
    *,
    frame_mode: SweepFrameMode,
    fixed_direction: np.ndarray | None,
    guide_segment: _SpineSegment | None,
    guide_s0: float,
    guide_s1: float,
    s_global_start: float,
    s_global_end: float,
    twist_radians: float,
    end_scale: float,
    carry_e1: np.ndarray | None,
    carry_tangent: np.ndarray | None,
    pinned_start: _ExactCurve | None,
    pinned_end: _ExactCurve | None,
    close_seam: bool = False,
    policy: CertifiedApproximationPolicy | None,
) -> tuple[
    _ExactSurface | None,
    _ExactPlaneFrame | None,
    _ExactPlaneFrame | None,
    np.ndarray | None,
    np.ndarray | None,
    float,
    float,
    str,
]:
    """Build one certified BSplineSurfacePatch along a smooth spine segment."""
    exact_straight_ok = segment.is_straight and (
        end_scale == 1.0 or _segment_is_exact_affine_straight(segment)
    )
    if (
        exact_straight_ok
        and abs(twist_radians) == 0.0
        and guide_segment is None
        and frame_mode != "frenet"
        and not close_seam
    ):
        return _sweep_linear_segment(
            profile_2d,
            segment,
            frame_mode=frame_mode,
            fixed_direction=fixed_direction,
            guide_s0=guide_s0,
            guide_s1=guide_s1,
            s_global_start=s_global_start,
            s_global_end=s_global_end,
            twist_radians=twist_radians,
            end_scale=end_scale,
            carry_e1=carry_e1,
            carry_tangent=carry_tangent,
            pinned_start=pinned_start,
            pinned_end=pinned_end,
        )

    pos_tol = 1.0e-6 if policy is None else policy.position_tolerance
    ang_tol = 1.0e-4 if policy is None else policy.angular_tolerance
    max_spans = 64 if policy is None else policy.max_spans
    max_degree = 5 if policy is None else min(3, policy.max_degree)
    need_angular = policy is not None and policy.required_continuity != "G0"

    prep = _prepare_spine_enclosure(segment)
    guide_prep = (
        None if guide_segment is None else _prepare_spine_enclosure(guide_segment)
    )

    # Probe curve turning to choose sensible initial span density.
    probe_s = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    probe_frames, err = _compute_segment_frames(
        segment,
        probe_s,
        frame_mode=frame_mode,
        fixed_direction=fixed_direction,
        guide_segment=guide_segment,
        guide_s0=guide_s0,
        guide_s1=guide_s1,
        carry_e1=carry_e1,
        carry_tangent=carry_tangent,
    )
    if probe_frames is None:
        return None, None, None, None, None, 0.0, 0.0, err
    turn = sum(
        acos(
            float(
                np.clip(
                    binary64_dot(probe_frames.tangents[i], probe_frames.tangents[i + 1]),
                    -1.0,
                    1.0,
                )
            )
        )
        for i in range(probe_s.shape[0] - 1)
    )
    twist_turn = abs(twist_radians * (s_global_end - s_global_start))
    n_spans = max(4, min(max_spans, int(4.0 * (turn + twist_turn)) + 4))

    last_pos_err = float("inf")
    last_ang_err = float("inf")
    while True:
        s_vals = np.linspace(0.0, 1.0, n_spans + 1, dtype=np.float64)
        frames, err = _compute_segment_frames(
            segment,
            s_vals,
            frame_mode=frame_mode,
            fixed_direction=fixed_direction,
            guide_segment=guide_segment,
            guide_s0=guide_s0,
            guide_s1=guide_s1,
            carry_e1=carry_e1,
            carry_tangent=carry_tangent,
        )
        if frames is None:
            return None, None, None, None, None, 0.0, 0.0, err
        e1_ts, e2_ts, _ = _apply_twist_and_scale(
            frames, s_global_start, s_global_end, twist_radians, end_scale
        )
        sections: list[_ExactCurve] = []
        frame0: _ExactPlaneFrame | None = None
        frame1: _ExactPlaneFrame | None = None
        for idx in range(s_vals.shape[0]):
            sec_i, fr_i = _placed_section_exact(
                profile_2d, frames.positions[idx], e1_ts[idx], e2_ts[idx]
            )
            if idx == 0:
                frame0 = fr_i
                if pinned_start is not None:
                    sec_i = pinned_start
            elif idx == s_vals.shape[0] - 1:
                frame1 = fr_i
                if close_seam:
                    sec_i = sections[0]
                elif pinned_end is not None:
                    sec_i = pinned_end
            sections.append(sec_i)
        v_params = tuple(Fraction(k, n_spans) for k in range(n_spans + 1))
        surf = _skin_exact_sections(
            sections,
            v_params,
            ruled=False,
            start_continuity="C0",
            end_continuity="C0",
            start_tangent=None,
            end_tangent=None,
            max_degree=max_degree,
        )
        cont_ok, cont_err = _surface_v_continuity_ok(surf, policy)
        if not cont_ok:
            return None, None, None, None, None, 0.0, 0.0, cont_err

        c_tilde = _skin_3d_curve(frames.positions, v_params, max_degree)
        e1_tilde = _skin_3d_curve(e1_ts, v_params, max_degree)
        e2_tilde = _skin_3d_curve(e2_ts, v_params, max_degree)
        cert_ok, last_pos_err, last_ang_err, cert_err = _certify_sweep_segment_bounds(
            profile_2d,
            segment,
            prep,
            surf,
            c_tilde,
            e1_tilde,
            e2_tilde,
            frame_mode=frame_mode,
            fixed_direction=fixed_direction,
            guide_prep=guide_prep,
            guide_s0=guide_s0,
            guide_s1=guide_s1,
            s_global_start=s_global_start,
            s_global_end=s_global_end,
            twist_radians=twist_radians,
            end_scale=end_scale,
            e1_start=frames.e1[0],
            e2_start=frames.e2[0],
            pos_tol=pos_tol,
            ang_tol=ang_tol,
            need_angular=need_angular,
        )
        if cert_err:
            return None, None, None, None, None, last_pos_err, last_ang_err, cert_err
        if cert_ok:
            return (
                surf,
                frame0,
                frame1,
                frames.e1[-1],
                frames.tangents[-1],
                last_pos_err,
                last_ang_err,
                "",
            )
        if n_spans >= max_spans:
            return (
                None,
                None,
                None,
                None,
                None,
                last_pos_err,
                last_ang_err,
                (
                    f"Sweep approximation reached max_spans={max_spans} with "
                    f"position_bound={last_pos_err:.3e} (tol {pos_tol:.3e}), "
                    f"angular_bound={last_ang_err:.3e} (tol {ang_tol:.3e})."
                ),
            )
        n_spans = min(max_spans, 2 * n_spans)


def _expand_round_corners(
    segments: Sequence[_SpineSegment],
    profile_radius: float,
    /,
    *,
    closed_spine: bool = False,
) -> tuple[tuple[_SpineSegment, ...], str]:
    """Replace G0 corners with trimmed legs + exact circular-arc fillet segments."""
    num_seg = len(segments)
    if num_seg <= 1:
        return tuple(segments), ""
    num_corners = num_seg if closed_spine else num_seg - 1
    lengths = [seg.arc_length() for seg in segments]
    setbacks = [0.0] * num_corners
    arc_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None] = [
        None
    ] * num_corners
    for k in range(num_corners):
        nxt = (k + 1) % num_seg
        if not (segments[k].is_straight and segments[nxt].is_straight):
            return (
                (),
                "Round corner transitions currently require straight segments adjacent to G0 corners.",
            )
        c_pt, d_in, _ = segments[k].evaluate_jet(1.0)
        _, d_out, _ = segments[nxt].evaluate_jet(0.0)
        t_in = d_in / float(binary64_norm(d_in))
        t_out = d_out / float(binary64_norm(d_out))
        dot_t = float(np.clip(binary64_dot(t_in, t_out), -1.0, 1.0))
        theta = acos(dot_t)
        if theta <= 1.0e-8:
            continue
        if theta >= pi - 1.0e-6:
            return (), f"Spine reverses 180 degrees at corner {k}."
        half_tan = sin(0.5 * theta) / cos(0.5 * theta)
        d_avail = 0.4 * min(lengths[k], lengths[nxt])
        r_max = d_avail / half_tan
        r_pref = max(1.5 * profile_radius, 0.25 * min(lengths[k], lengths[nxt]))
        r_corner = min(r_pref, r_max)
        setback = r_corner * half_tan
        if setback <= 1.0e-12:
            return (), f"Insufficient segment length for round transition at corner {k}."
        setbacks[k] = setback
        b_axis = np.cross(t_in, t_out)
        b_axis = b_axis / float(binary64_norm(b_axis))
        n_in = np.cross(b_axis, t_in)
        c_in = c_pt - setback * t_in
        center = c_in + r_corner * n_in
        first_axis = -n_in
        second_axis = t_in
        arc_specs[k] = (center, first_axis, second_axis, r_corner, theta)

    expanded: list[_SpineSegment] = []
    for k, seg in enumerate(segments):
        p0, _, _ = seg.evaluate_jet(0.0)
        p1, _, _ = seg.evaluate_jet(1.0)
        length = lengths[k]
        trim_start = setbacks[(k - 1) % num_seg] if (closed_spine or k > 0) else 0.0
        trim_end = setbacks[k] if (closed_spine or k < num_seg - 1) else 0.0
        if trim_start + trim_end >= length - 1.0e-9:
            return (), f"Round corner setbacks exceed length of spine segment {k}."
        direction = (p1 - p0) / length
        new_p0 = p0 + trim_start * direction
        new_p1 = p1 - trim_end * direction
        expanded.append(
            _SpineSegment(
                curve=ExactLineCurve(new_p0, new_p1),
                t0=0.0,
                t1=1.0,
                exact_bspline=None,
                is_straight=True,
            )
        )
        if k < num_corners:
            arc_spec = arc_specs[k]
            if arc_spec is not None:
                center, ax1, ax2, radius, theta = arc_spec
                arc_curve = CircleCurve(center, ax1, ax2, radius)
                expanded.append(
                    _SpineSegment(
                        curve=arc_curve,
                        t0=0.0,
                        t1=theta,
                        exact_bspline=None,
                        is_straight=False,
                    )
                )
    return tuple(expanded), ""


def _check_sweep_policy(
    spec: BRepSweepSpec, is_exact_linear: bool, /
) -> BRepSweepResult | None:
    if is_exact_linear:
        return None
    policy = spec.approximation
    if policy is None:
        return BRepSweepResult(
            status="unsupported",
            reason=(
                "Curved, twisted, bi-rail, rounded-conic, or round-corner sweep requires an explicit "
                "CertifiedApproximationPolicy."
            ),
        )
    if policy.mode == "exact_only":
        refusal = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_sweep",
            source_revisions=(spec.spec_id,),
            target_revision="",
            policy_id=policy.policy_id,
            position_bound=0.0,
            angular_bound=0.0,
            regularity_certified=False,
            reason="Policy mode 'exact_only' refuses non-exact sweep approximation.",
        )
        return BRepSweepResult(
            status="unsupported", reason=refusal.reason, evidence=refusal
        )
    return None


def _compute_closed_spine_holonomy(
    segments: Sequence[_SpineSegment],
    cum_s: Sequence[float],
    spec: BRepSweepSpec,
    fixed_dir_np: np.ndarray | None,
    guide_seg: _SpineSegment | None,
    /,
) -> tuple[float, str]:
    """Compute signed holonomy angle (radians) of moving frame around a closed spine."""
    carry_e1: np.ndarray | None = None
    carry_tan: np.ndarray | None = None
    first_e1: np.ndarray | None = None
    first_e2: np.ndarray | None = None
    first_tan: np.ndarray | None = None
    for k, seg in enumerate(segments):
        s_probe = (
            np.asarray((0.0, 1.0), dtype=np.float64)
            if seg.is_straight
            else np.linspace(0.0, 1.0, 65, dtype=np.float64)
        )
        fr_k, err = _compute_segment_frames(
            seg,
            s_probe,
            frame_mode=spec.frame,
            fixed_direction=fixed_dir_np,
            guide_segment=guide_seg,
            guide_s0=cum_s[k],
            guide_s1=cum_s[k + 1],
            carry_e1=carry_e1 if spec.frame == "rotation_minimizing" else None,
            carry_tangent=carry_tan if spec.frame == "rotation_minimizing" else None,
        )
        if fr_k is None:
            return 0.0, err
        if k == 0:
            first_e1, first_e2, first_tan = fr_k.e1[0], fr_k.e2[0], fr_k.tangents[0]
        carry_e1, carry_tan = fr_k.e1[-1], fr_k.tangents[-1]
    if (
        first_e1 is None
        or first_e2 is None
        or first_tan is None
        or carry_e1 is None
        or carry_tan is None
    ):
        return 0.0, "Closed spine has no segments."
    e1_closed, _ = _transport_frame_across_corner(carry_e1, carry_tan, first_tan)
    holonomy = atan2(
        float(binary64_dot(e1_closed, first_e2)),
        float(binary64_dot(e1_closed, first_e1)),
    )
    return holonomy, ""


def _precompute_miter_interfaces(
    profile_2d: _ExactCurve,
    active_segments: Sequence[_SpineSegment],
    cum_s: Sequence[float],
    spec: BRepSweepSpec,
    fixed_dir_np: np.ndarray | None,
    guide_seg: _SpineSegment | None,
    /,
    *,
    closed_spine: bool = False,
    effective_twist: float = 0.0,
) -> tuple[dict[int, _ExactCurve], str]:
    interfaces: dict[int, _ExactCurve] = {}
    probe_e1: np.ndarray | None = None
    probe_tan: np.ndarray | None = None
    num_seg = len(active_segments)
    for k, seg in enumerate(active_segments):
        s_probe = (
            np.asarray((0.0, 1.0), dtype=np.float64)
            if seg.is_straight
            else np.linspace(0.0, 1.0, 65, dtype=np.float64)
        )
        fr_k, fr_err = _compute_segment_frames(
            seg,
            s_probe,
            frame_mode=spec.frame,
            fixed_direction=fixed_dir_np,
            guide_segment=guide_seg,
            guide_s0=cum_s[k],
            guide_s1=cum_s[k + 1],
            carry_e1=probe_e1 if spec.frame == "rotation_minimizing" else None,
            carry_tangent=probe_tan if spec.frame == "rotation_minimizing" else None,
        )
        if fr_k is None:
            return {}, fr_err
        e1_ts, e2_ts, _ = _apply_twist_and_scale(
            fr_k, cum_s[k], cum_s[k + 1], effective_twist, spec.end_scale
        )
        has_corner_k = k < num_seg - 1 or closed_spine
        if has_corner_k:
            nxt = (k + 1) % num_seg
            _, d_out, _ = active_segments[nxt].evaluate_jet(0.0)
            out_nrm = float(binary64_norm(d_out))
            if out_nrm <= 1.0e-12:
                return {}, f"Spine tangent vanishes after miter corner {k}."
            t_out = d_out / out_nrm
            t_in = fr_k.tangents[-1]
            theta = acos(float(np.clip(binary64_dot(t_in, t_out), -1.0, 1.0)))
            if theta >= pi - 1.0e-6:
                return {}, f"Spine reverses 180 degrees at miter corner {k}."
            if theta > 1.0e-8:
                interfaces[k] = _miter_projected_section(
                    profile_2d, fr_k.positions[-1], e1_ts[-1], e2_ts[-1], t_in, t_out
                )
        probe_e1, probe_tan = fr_k.e1[-1], fr_k.tangents[-1]
    return interfaces, ""


def _certify_patch_sequence_regularity(
    patches: Sequence[BSplineSurfacePatch], /
) -> tuple[bool, float, str]:
    min_jac_lo = float("inf")
    for seg_idx, patch in enumerate(patches):
        ok_k, jac_k, reason_k = certify_surface_regularity(patch)
        if not ok_k:
            return False, 0.0, f"Segment {seg_idx}: {reason_k}"
        min_jac_lo = min(min_jac_lo, jac_k)
    return True, min_jac_lo, ""


def _sweep_refusal_result(
    spec_id: str,
    policy_id: str,
    reason: str,
    *,
    result_status: LoftSweepStatus = "unresolved",
    evidence_status: LoftSweepRefusalEvidenceStatus = "refused",
    patches: tuple[BSplineSurfacePatch, ...] = (),
    pos_bound: float = 0.0,
    ang_bound: float = 0.0,
    min_jac_lo: float = 0.0,
    reg_ok: bool = False,
) -> BRepSweepResult:
    safe_pos = pos_bound if isfinite(pos_bound) and pos_bound >= 0.0 else 0.0
    safe_ang = ang_bound if isfinite(ang_bound) and ang_bound >= 0.0 else 0.0
    ev = CertifiedApproximationEvidence(
        status=evidence_status,
        operation="brep_sweep",
        source_revisions=(spec_id,),
        target_revision="",
        policy_id=policy_id,
        position_bound=safe_pos,
        angular_bound=safe_ang,
        minimum_jacobian_lower_bound=min_jac_lo if reg_ok else 0.0,
        regularity_certified=reg_ok,
        non_self_intersection_certified=False,
        differentiable_fixed_topology=bool(patches),
        reason=reason,
    )
    return BRepSweepResult(
        status=result_status,
        reason=reason,
        model=None,
        surface_patches=patches,
        evidence=ev,
        minimum_jacobian_lower_bound=min_jac_lo if reg_ok else 0.0,
    )


@checked
def brep_sweep(
    profile: SectionInput,
    spine: SpineSegmentInput | Sequence[SpineSegmentInput],
    /,
    *,
    coordinate_contract: SpatialCoordinateContract,
    spec: BRepSweepSpec | None = None,
    guide_rail: SpineSegmentInput | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-sweep",
) -> BRepSweepResult:
    """Construct a certified single-rail, bi-rail, or piecewise-spine swept B-Rep."""
    spec_ = BRepSweepSpec() if spec is None else spec
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("source_id must be a non-empty string.")

    profile_2d, is_closed_profile = _coerce_profile_2d(profile)
    if spec_.capped and not is_closed_profile:
        return BRepSweepResult(
            status="unsupported",
            reason="Sweep with capped=True requires a closed profile curve.",
        )

    segments = _normalize_spine_segments(spine)
    guide_seg = None if guide_rail is None else _parse_spine_segment(guide_rail)
    if spec_.frame == "guide_normal" and guide_seg is None:
        return BRepSweepResult(
            status="unsupported",
            reason="SweepFrameMode 'guide_normal' requires a guide_rail curve.",
        )

    p_first, d_first, _ = segments[0].evaluate_jet(0.0)
    p_last, d_last, _ = segments[-1].evaluate_jet(1.0)
    scale_sp = max(1.0, float(binary64_norm(p_first)), float(binary64_norm(p_last)))
    is_closed_spine = float(binary64_norm(p_first - p_last)) <= 1.0e-7 * scale_sp
    if is_closed_spine and spec_.end_scale != 1.0:
        return BRepSweepResult(
            status="unsupported",
            reason="Closed-spine sweep requires end_scale == 1.0 so start and end profiles coincide.",
        )
    if is_closed_spine and (
        abs(spec_.twist_radians - round(spec_.twist_radians / _TWO_PI) * _TWO_PI) > 1.0e-6
    ):
        return BRepSweepResult(
            status="unsupported",
            reason="Closed-spine sweep requires twist_radians to be an integer multiple of 2*pi.",
        )

    close_angle = 0.0
    if is_closed_spine:
        nf = float(binary64_norm(d_first))
        nl = float(binary64_norm(d_last))
        if nf > 1.0e-12 and nl > 1.0e-12:
            close_angle = acos(
                float(np.clip(binary64_dot(d_last / nl, d_first / nf), -1.0, 1.0))
            )

    policy = spec_.approximation
    policy_id = _EXACT_SWEEP_POLICY_ID if policy is None else policy.policy_id
    fixed_dir_np = (
        None
        if spec_.fixed_direction is None
        else np.asarray(spec_.fixed_direction, dtype=np.float64)
    )

    has_corners = len(segments) > 1 or (is_closed_spine and close_angle > 1.0e-8)
    raw_lengths = [seg.arc_length() for seg in segments]
    if float(sum(raw_lengths)) <= 0.0:
        return BRepSweepResult(
            status="unresolved", reason="Sweep spine has zero arc length."
        )
    raw_cum_s = [0.0]
    for length in raw_lengths:
        raw_cum_s.append(raw_cum_s[-1] + length / float(sum(raw_lengths)))

    holonomy = 0.0
    if is_closed_spine:
        try:
            holonomy, hol_err = _compute_closed_spine_holonomy(
                segments, raw_cum_s, spec_, fixed_dir_np, guide_seg
            )
        except _SweepCornerError as exc:
            return _sweep_refusal_result(spec_.spec_id, policy_id, str(exc))
        if hol_err:
            return _sweep_refusal_result(spec_.spec_id, policy_id, hol_err)
        if spec_.frame != "rotation_minimizing" and abs(holonomy) > 1.0e-6:
            return _sweep_refusal_result(
                spec_.spec_id,
                policy_id,
                f"Closed-spine {spec_.frame} frame has nonzero closing holonomy ({holonomy:.3e} rad).",
            )
    effective_twist = (
        spec_.twist_radians - holonomy
        if is_closed_spine and spec_.frame == "rotation_minimizing"
        else spec_.twist_radians
    )
    if abs(effective_twist) <= 1.0e-12:
        effective_twist = 0.0

    is_exact_linear = (
        all(
            seg.is_straight
            and (spec_.end_scale == 1.0 or _segment_is_exact_affine_straight(seg))
            for seg in segments
        )
        and abs(effective_twist) == 0.0
        and guide_seg is None
        and spec_.frame != "frenet"
        and (not has_corners or spec_.corner_mode == "miter")
        and profile_2d.conversion_error == 0.0
    )
    policy_refusal = _check_sweep_policy(spec_, is_exact_linear)
    if policy_refusal is not None:
        return policy_refusal

    active_segments = segments
    use_miter = False
    if has_corners:
        match spec_.corner_mode:
            case "miter":
                use_miter = True
            case "round":
                prof_rad = float(
                    np.max(np.linalg.norm(profile_2d.control_points_float(), axis=-1))
                )
                active_segments, round_err = _expand_round_corners(
                    segments, prof_rad, closed_spine=is_closed_spine
                )
                if round_err:
                    return _sweep_refusal_result(spec_.spec_id, policy_id, round_err)
            case _ as unreachable:
                assert_never(unreachable)

    seg_lengths = [seg.arc_length() for seg in active_segments]
    total_length = float(sum(seg_lengths))
    if total_length <= 0.0:
        return BRepSweepResult(
            status="unresolved", reason="Sweep spine has zero arc length."
        )
    cum_s = [0.0]
    for length in seg_lengths:
        cum_s.append(cum_s[-1] + length / total_length)

    # Recompute exact RMF holonomy on expanded round-corner loop if closed.
    if (
        is_closed_spine
        and active_segments is not segments
        and spec_.frame == "rotation_minimizing"
    ):
        try:
            holonomy, hol_err = _compute_closed_spine_holonomy(
                active_segments, cum_s, spec_, fixed_dir_np, guide_seg
            )
        except _SweepCornerError as exc:
            return _sweep_refusal_result(spec_.spec_id, policy_id, str(exc))
        if hol_err:
            return _sweep_refusal_result(spec_.spec_id, policy_id, hol_err)
        effective_twist = spec_.twist_radians - holonomy
        if abs(effective_twist) <= 1.0e-12:
            effective_twist = 0.0

    miter_interfaces: dict[int, _ExactCurve] = {}
    if use_miter:
        try:
            miter_interfaces, miter_err = _precompute_miter_interfaces(
                profile_2d,
                active_segments,
                cum_s,
                spec_,
                fixed_dir_np,
                guide_seg,
                closed_spine=is_closed_spine,
                effective_twist=effective_twist,
            )
        except _SweepCornerError as exc:
            return _sweep_refusal_result(spec_.spec_id, policy_id, str(exc))
        if miter_err:
            return _sweep_refusal_result(spec_.spec_id, policy_id, miter_err)

    surfaces: list[_ExactSurface] = []
    start_cap_frame: _ExactPlaneFrame | None = None
    end_cap_frame: _ExactPlaneFrame | None = None
    max_pos_bound = 0.0
    max_ang_bound = 0.0
    prev_end_section: _ExactCurve | None = None
    carry_e1: np.ndarray | None = None
    carry_tangent: np.ndarray | None = None
    num_active = len(active_segments)

    for k, seg in enumerate(active_segments):
        if k == 0 and is_closed_spine and (num_active - 1) in miter_interfaces:
            p_start = miter_interfaces[num_active - 1]
        else:
            p_start = miter_interfaces.get(k - 1, prev_end_section)
        p_end = miter_interfaces.get(k)
        if is_closed_spine and k == num_active - 1 and p_end is None and surfaces:
            p_end = surfaces[0].u_isoparametric(0)
        close_single = is_closed_spine and num_active == 1 and p_end is None
        try:
            surf_k, f0_k, f1_k, end_e1, end_tan, pos_b, ang_b, err_k = (
                _sweep_single_segment_surface(
                    profile_2d,
                    seg,
                    frame_mode=spec_.frame,
                    fixed_direction=fixed_dir_np,
                    guide_segment=guide_seg,
                    guide_s0=cum_s[k],
                    guide_s1=cum_s[k + 1],
                    s_global_start=cum_s[k],
                    s_global_end=cum_s[k + 1],
                    twist_radians=effective_twist,
                    end_scale=spec_.end_scale,
                    carry_e1=carry_e1 if spec_.frame == "rotation_minimizing" else None,
                    carry_tangent=(
                        carry_tangent if spec_.frame == "rotation_minimizing" else None
                    ),
                    pinned_start=p_start,
                    pinned_end=p_end,
                    close_seam=close_single,
                    policy=policy,
                )
            )
        except (_CollocationError, _SweepCornerError) as exc:
            return _sweep_refusal_result(spec_.spec_id, policy_id, str(exc))
        if surf_k is None:
            ev_stat: LoftSweepRefusalEvidenceStatus = (
                "refused"
                if any(
                    tok in err_k
                    for tok in (
                        "undefined",
                        "parallel",
                        "collinear",
                        "cusp",
                        "inflection",
                        "reverses",
                        "C0",
                        "C2",
                    )
                )
                else "unresolved"
            )
            return _sweep_refusal_result(
                spec_.spec_id,
                policy_id,
                err_k,
                evidence_status=ev_stat,
                pos_bound=pos_b,
                ang_bound=ang_b,
            )
        start_cap_frame = f0_k if k == 0 else start_cap_frame
        end_cap_frame = f1_k if k == num_active - 1 else end_cap_frame
        surfaces.append(surf_k)
        prev_end_section = surf_k.u_isoparametric(surf_k.num_v - 1)
        carry_e1, carry_tangent = end_e1, end_tan
        max_pos_bound = max(max_pos_bound, pos_b)
        max_ang_bound = max(max_ang_bound, ang_b)

    if profile_2d.conversion_error > 0.0:
        scaled_conv = _iv_mul(
            (profile_2d.conversion_error, profile_2d.conversion_error),
            (max(1.0, spec_.end_scale), max(1.0, spec_.end_scale)),
        )[1]
        max_pos_bound = _iv_add(
            (max_pos_bound, max_pos_bound), (scaled_conv, scaled_conv)
        )[1]

    patches = tuple(surf.to_bspline_patch() for surf in surfaces)
    reg_ok, min_jac_lo, reg_reason = _certify_patch_sequence_regularity(patches)
    if not reg_ok:
        return _sweep_refusal_result(
            spec_.spec_id,
            policy_id,
            reg_reason,
            patches=patches,
            pos_bound=max_pos_bound,
            ang_bound=max_ang_bound,
        )

    nsi_ok, nsi_confirmed, nsi_reason = certify_bspline_patches_embedding(
        patches,
        closed_u=is_closed_profile,
        closed_v=is_closed_spine,
        strip_chain=True,
    )
    if nsi_confirmed:
        return _sweep_refusal_result(
            spec_.spec_id,
            policy_id,
            nsi_reason,
            patches=patches,
            pos_bound=max_pos_bound,
            ang_bound=max_ang_bound,
            min_jac_lo=min_jac_lo,
            reg_ok=reg_ok,
        )

    model, patches, asm_reason = _assemble_brep_from_surfaces(
        surfaces,
        coordinate_contract=coordinate_contract,
        closed_section=is_closed_profile,
        capped=spec_.capped,
        closed_spine=is_closed_spine,
        start_cap_hint=(
            None if start_cap_frame is None else (start_cap_frame, profile_2d)
        ),
        end_cap_hint=None if end_cap_frame is None else (end_cap_frame, profile_2d),
        tessellation=tessellation,
        source_id=source_id,
        face_tag_prefix="sweep",
    )
    if model is None:
        return _sweep_refusal_result(
            spec_.spec_id,
            policy_id,
            asm_reason,
            result_status="unsupported",
            patches=patches,
            pos_bound=max_pos_bound,
            ang_bound=max_ang_bound,
            min_jac_lo=min_jac_lo,
            reg_ok=reg_ok,
        )

    ev = CertifiedApproximationEvidence(
        status="certified",
        operation="brep_sweep",
        source_revisions=(spec_.spec_id,),
        target_revision=model.model_id,
        policy_id=policy_id,
        position_bound=max_pos_bound,
        angular_bound=max_ang_bound,
        minimum_jacobian_lower_bound=min_jac_lo,
        regularity_certified=True,
        non_self_intersection_certified=nsi_ok,
        differentiable_fixed_topology=True,
        reason="",
    )
    if policy is not None and not ev.within_policy(policy):
        return _sweep_refusal_result(
            spec_.spec_id,
            policy_id,
            "Certified sweep approximation evidence does not satisfy all policy tolerances or proofs.",
            evidence_status="unresolved",
            patches=patches,
            pos_bound=max_pos_bound,
            ang_bound=max_ang_bound,
            min_jac_lo=min_jac_lo,
            reg_ok=reg_ok,
        )
    return BRepSweepResult(
        status="certified",
        reason="",
        model=model,
        surface_patches=patches,
        evidence=ev,
        minimum_jacobian_lower_bound=min_jac_lo,
    )


__all__ = [
    "BRepLoftResult",
    "BRepLoftSpec",
    "BRepSweepResult",
    "BRepSweepSpec",
    "LoftContinuity",
    "LoftParameterization",
    "LoftSweepStatus",
    "SweepCornerMode",
    "SweepFrameMode",
    "brep_loft",
    "brep_sweep",
    "certify_surface_regularity",
    "unify_bspline_curves",
]
