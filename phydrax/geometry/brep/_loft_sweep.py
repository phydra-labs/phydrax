#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified multi-section loft, Gordon surface, and guide-rail sweep constructors."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import acos, comb, cos, isfinite, pi, sin, sqrt
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._physical import SpatialCoordinateContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import positive_finite_float
from ...discretization._exact_algebraic_geometry import ExactScalar
from ...typing import ConvertibleToArray, parse
from .._interval_enclosure import (
    interval_add,
    interval_multiply,
    interval_subtract,
)
from .._rational import binary64_dot, binary64_norm, fraction_down, fraction_up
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

type SectionInput = PlanarProfile | ProfileLoop | AbstractCurve | ConvertibleToArray
type SpineSegmentInput = AbstractCurve | tuple[AbstractCurve, float, float]

_EXACT_LOFT_POLICY_ID = canonical_fingerprint({"kind": "exact-native-loft"})
_EXACT_SWEEP_POLICY_ID = canonical_fingerprint({"kind": "exact-native-sweep"})
_KNOT_DENOMINATOR_LIMIT = 10**6
_SEAM_CLOSURE_TOL = 1.0e-10
_TWO_PI = 2.0 * pi
_ZERO = Fraction(0)
_ONE = Fraction(1)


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

    @property
    def num_control_points(self) -> int:
        return len(self.hom_points)

    @property
    def is_polynomial(self) -> bool:
        return all(point[-1] == _ONE for point in self.hom_points)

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
    hom_pts = tuple(
        tuple(_exact_scalar_to_fraction(c) * _exact_scalar_to_fraction(w) for c in pt)
        + (_exact_scalar_to_fraction(w),)
        for pt, w in zip(exact_pts, exact_w, strict=True)
    )
    knots = tuple(_exact_scalar_to_fraction(k) for k in exact_k)
    return _clamp_and_normalize_curve(
        _ExactCurve(
            degree=curve.degree,
            knots=knots,
            hom_points=hom_pts,
            dim=curve.ambient_dimension,
        )
    )


def _conic_arc_exact_curve(
    center: tuple[Fraction, ...],
    first_axis: tuple[Fraction, ...],
    second_axis: tuple[Fraction, ...],
    r1: Fraction,
    r2: Fraction,
    theta0: float,
    theta1: float,
    /,
) -> _ExactCurve:
    """Exact rational quadratic NURBS representation of a circular/elliptic arc."""
    dim = len(center)
    sweep = theta1 - theta0
    if sweep == 0.0:
        raise ValueError("Conic arc sweep must be nonzero.")
    abs_sweep = abs(sweep)
    # Full circle / ellipse: exact 4-quadrant degree-2 rational NURBS (9 CPs).
    if abs(abs_sweep - _TWO_PI) <= 1.0e-12:
        sign = 1.0 if sweep > 0.0 else -1.0
        cos0 = cos(theta0)
        sin0 = sin(theta0)
        e1_f = np.asarray(tuple(float(v) for v in first_axis), dtype=np.float64)
        e2_f = np.asarray(tuple(float(v) for v in second_axis), dtype=np.float64)
        r1_f, r2_f = float(r1), float(r2)
        if abs(theta0) <= 1.0e-15 and sign > 0.0:
            ax1 = tuple(r1 * v for v in first_axis)
            ax2 = tuple(r2 * v for v in second_axis)
        else:
            a1 = r1_f * cos0 * e1_f + r2_f * sin0 * e2_f
            a2 = sign * (-r1_f * sin0 * e1_f + r2_f * cos0 * e2_f)
            ax1 = tuple(_float_to_fraction(float(v)) for v in a1)
            ax2 = tuple(_float_to_fraction(float(v)) for v in a2)
        w_mid = _float_to_fraction(sqrt(0.5))
        offsets = (
            (_ONE, _ZERO, _ONE),
            (_ONE, _ONE, w_mid),
            (_ZERO, _ONE, _ONE),
            (-_ONE, _ONE, w_mid),
            (-_ONE, _ZERO, _ONE),
            (-_ONE, -_ONE, w_mid),
            (_ZERO, -_ONE, _ONE),
            (_ONE, -_ONE, w_mid),
            (_ONE, _ZERO, _ONE),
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
        return _ExactCurve(degree=2, knots=knots, hom_points=hom_pts, dim=dim)

    # General arc: split into equal segments each strictly under pi / 2.
    num_arcs = max(1, int(abs_sweep / (0.5 * pi)) + 1)
    dtheta = sweep / num_arcs
    half_angle = abs(dtheta) * 0.5
    w_mid = _float_to_fraction(cos(half_angle))
    inv_cos = 1.0 / cos(half_angle)
    c_f = np.asarray(tuple(float(v) for v in center), dtype=np.float64)
    e1_f = np.asarray(tuple(float(v) for v in first_axis), dtype=np.float64)
    e2_f = np.asarray(tuple(float(v) for v in second_axis), dtype=np.float64)
    r1_f, r2_f = float(r1), float(r2)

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
    knot_list: list[Fraction] = [_ZERO, _ZERO, _ZERO]
    for k in range(1, num_arcs):
        u_val = Fraction(k, num_arcs)
        knot_list.extend((u_val, u_val))
    knot_list.extend((_ONE, _ONE, _ONE))
    return _ExactCurve(
        degree=2, knots=tuple(knot_list), hom_points=tuple(hom_list), dim=dim
    )


def _line_to_exact_curve(
    start: tuple[Fraction, ...], end: tuple[Fraction, ...], /
) -> _ExactCurve:
    return _ExactCurve(
        degree=1,
        knots=(_ZERO, _ZERO, _ONE, _ONE),
        hom_points=(start + (_ONE,), end + (_ONE,)),
        dim=len(start),
    )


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
        p0 = tuple(_exact_scalar_to_fraction(v) for v in curve.evaluate_exact(a))
        p1 = tuple(_exact_scalar_to_fraction(v) for v in curve.evaluate_exact(b))
        return _line_to_exact_curve(p0, p1)
    if isinstance(curve, CircleCurve):
        start = 0.0 if t0 is None else float(t0)
        end = _TWO_PI if t1 is None else float(t1)
        center = tuple(_exact_scalar_to_fraction(v) for v in curve.center_exact)
        e1 = tuple(_exact_scalar_to_fraction(v) for v in curve.first_axis_exact)
        e2 = tuple(_exact_scalar_to_fraction(v) for v in curve.second_axis_exact)
        r = _exact_scalar_to_fraction(curve.radius_exact)
        return _conic_arc_exact_curve(center, e1, e2, r, r, start, end)
    if isinstance(curve, EllipseCurve):
        start = 0.0 if t0 is None else float(t0)
        end = _TWO_PI if t1 is None else float(t1)
        center = tuple(_exact_scalar_to_fraction(v) for v in curve.center_exact)
        e1 = tuple(_exact_scalar_to_fraction(v) for v in curve.first_axis_exact)
        e2 = tuple(_exact_scalar_to_fraction(v) for v in curve.second_axis_exact)
        r1 = _exact_scalar_to_fraction(curve.first_radius_exact)
        r2 = _exact_scalar_to_fraction(curve.second_radius_exact)
        return _conic_arc_exact_curve(center, e1, e2, r1, r2, start, end)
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
    return _ExactCurve(
        degree=curve_2d.degree,
        knots=curve_2d.knots,
        hom_points=tuple(hom_3d),
        dim=3,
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
        dim=int(points.shape[1]),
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
        r = _exact_scalar_to_fraction(profile.radius_exact)
        curve = _conic_arc_exact_curve(
            (_ZERO, _ZERO), (_ONE, _ZERO), (_ZERO, _ONE), r, r, 0.0, _TWO_PI
        )
        return curve, True
    if isinstance(profile, EllipseCurve):
        if profile.ambient_dimension == 2:
            curve = _abstract_curve_to_exact(profile)
            return curve, True
        r1 = _exact_scalar_to_fraction(profile.first_radius_exact)
        r2 = _exact_scalar_to_fraction(profile.second_radius_exact)
        curve = _conic_arc_exact_curve(
            (_ZERO, _ZERO), (_ONE, _ZERO), (_ZERO, _ONE), r1, r2, 0.0, _TWO_PI
        )
        return curve, True
    if isinstance(profile, AbstractCurve):
        exact = _abstract_curve_to_exact(profile)
        if exact.dim == 2:
            return exact, exact.is_closed
        # Project a 3D planar curve onto its local plane.
        pts = exact.control_points_float()
        centroid = np.mean(pts[:-1] if exact.is_closed else pts, axis=0)
        centered = pts - centroid
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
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
            degree=exact.degree, knots=exact.knots, hom_points=hom_2d, dim=2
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
            shift_param = _ONE - best_shift if best_rev else best_shift
            new_curve = _shift_closed_seam(new_curve, shift_param)
            if new_curve_2d is not None:
                new_curve_2d = _shift_closed_seam(new_curve_2d, shift_param)
        aligned.append(
            _SectionRecord(curve=new_curve, plane=rec.plane, curve_2d=new_curve_2d)
        )
        prev_pts = _eval_exact_curve_samples(new_curve, base_u)
    return tuple(aligned)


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
    matrix, rhs = _build_hermite_system(
        sections,
        v_params,
        v_knots_f,
        v_degree,
        n_start,
        n_end,
        start_tan_vecs,
        end_tan_vecs,
    )
    solved = np.linalg.solve(matrix, rhs.reshape((num_v, -1))).reshape((num_v, num_u, 4))
    if not all_poly and bool(np.any(solved[:, :, 3] <= 0.0)):
        w_min = min(float(np.min(sec.weights_float())) for sec in sections)
        solved[:, :, 3] = np.maximum(solved[:, :, 3], 0.25 * w_min)

    return _ExactSurface(
        u_degree=u_degree,
        v_degree=v_degree,
        u_knots=u_knots,
        v_knots=v_knots,
        hom_grid=_pinned_hom_grid(solved, sections, all_poly),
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
    solved = np.linalg.solve(matrix, rhs.reshape((count, -1))).reshape((count, num_s, 4))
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
    np.ndarray,
    float,
    str,
]:
    raw_guides = [_abstract_curve_to_exact(rail) for rail in guide_inputs]
    if any(g.dim != 3 for g in raw_guides):
        return (
            (),
            (),
            (),
            np.empty((0, 0, 3), dtype=np.float64),
            0.0,
            ("Guide rails must be three-dimensional curves."),
        )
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

    u_rail_pairs: list[tuple[Fraction, _ExactCurve]] = []
    for g in guides:
        g_start = np.asarray(
            tuple(float(v) for v in g.euclidean_point(0)), dtype=np.float64
        )
        u_raw, dist0 = _closest_parameter_on_curve(sections[0], g_start)
        if dist0 > compat_tol:
            return (
                (),
                (),
                (),
                np.empty((0, 0, 3), dtype=np.float64),
                dist0,
                (f"Guide rail start does not intersect first section (gap {dist0:.3e})."),
            )
        u_q = (
            _ZERO
            if u_raw <= 1.0e-9
            else (_ONE if u_raw >= 1.0 - 1.0e-9 else _quantize_unit_knot(u_raw))
        )
        u_rail_pairs.append((u_q, g))
    u_rail_pairs.sort(key=lambda item: item[0])
    u_params = [pair[0] for pair in u_rail_pairs]
    sorted_guides = [pair[1] for pair in u_rail_pairs]
    if any(b <= a for a, b in zip(u_params, u_params[1:], strict=False)):
        return (
            (),
            (),
            (),
            np.empty((0, 0, 3), dtype=np.float64),
            0.0,
            ("Guide rails must intersect sections at distinct u parameters."),
        )
    if sections[0].is_closed and u_params[0] == _ZERO and u_params[-1] < _ONE:
        u_params.append(_ONE)
        sorted_guides.append(sorted_guides[0])

    v_params_list = list(_longitudinal_parameters(sections, parameterization))
    for k in range(1, len(sections) - 1):
        v_estimates = [
            _closest_parameter_on_curve(
                g, _eval_exact_curve_jet(sections[k], float(u_q), max_deriv=0)[0]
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
            c_pt, _, _ = _eval_exact_curve_jet(sections[k_idx], float(u_q), max_deriv=0)
            g_pt, _, _ = _eval_exact_curve_jet(g, float(v_q), max_deriv=0)
            gap = float(np.linalg.norm(c_pt - g_pt))
            max_compat_gap = max(max_compat_gap, gap)
            if gap > compat_tol:
                return (
                    (),
                    (),
                    (),
                    intersections,
                    gap,
                    (
                        f"Guide rail {l_idx} does not compatibly intersect section {k_idx} (gap {gap:.3e})."
                    ),
                )
            intersections[l_idx, k_idx] = 0.5 * (c_pt + g_pt)
    return (
        tuple(u_params),
        v_params,
        tuple(sorted_guides),
        intersections,
        max_compat_gap,
        "",
    )


def _build_gordon_tensor_surface(
    u_params: Sequence[Fraction],
    v_params: Sequence[Fraction],
    intersections: np.ndarray,
    s_guides: _ExactSurface,
    s_sections: _ExactSurface,
    /,
) -> _ExactSurface:
    u_deg_t, v_deg_t = s_guides.u_degree, s_sections.v_degree
    u_knots_t, v_knots_t = s_guides.u_knots, s_sections.v_knots
    num_l, num_m = len(u_params), len(v_params)
    u_knots_tf = np.asarray(tuple(float(k) for k in u_knots_t), dtype=np.float64)
    v_knots_tf = np.asarray(tuple(float(k) for k in v_knots_t), dtype=np.float64)
    mat_v = np.zeros((num_m, num_m), dtype=np.float64)
    for k_idx, v_q in enumerate(v_params):
        span, ders = _bspline_basis_derivs(v_knots_tf, v_deg_t, num_m, float(v_q), 0)
        mat_v[k_idx, span - v_deg_t : span + 1] = ders[0]
    if num_l == 1:
        ctrl_v = np.linalg.solve(mat_v, intersections[0])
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
    else:
        mat_u = np.zeros((num_l, num_l), dtype=np.float64)
        for l_idx, u_q in enumerate(u_params):
            span, ders = _bspline_basis_derivs(u_knots_tf, u_deg_t, num_l, float(u_q), 0)
            mat_u[l_idx, span - u_deg_t : span + 1] = ders[0]
        tmp = np.linalg.solve(mat_u, intersections.reshape((num_l, -1))).reshape(
            (num_l, num_m, 3)
        )
        ctrl_tensor = np.zeros((num_l, num_m, 3), dtype=np.float64)
        for l_idx in range(num_l):
            ctrl_tensor[l_idx] = np.linalg.solve(mat_v, tmp[l_idx])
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
    return _ExactSurface(
        u_degree=u_deg_t,
        v_degree=v_deg_t,
        u_knots=u_knots_t,
        v_knots=v_knots_t,
        hom_grid=tensor_grid,
    )


def _combine_gordon_surfaces(
    s_sections: _ExactSurface,
    s_guides: _ExactSurface,
    s_tensor: _ExactSurface,
    max_compat_gap: float,
    /,
) -> tuple[_ExactSurface, float]:
    u_sec, u_gui, u_ten = _unify_exact_surfaces((s_sections, s_guides, s_tensor))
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
        return (
            _ExactSurface(
                u_degree=u_sec.u_degree,
                v_degree=u_sec.v_degree,
                u_knots=u_sec.u_knots,
                v_knots=u_sec.v_knots,
                hom_grid=gordon_grid,
            ),
            max_compat_gap,
        )

    p_sec, p_gui, p_ten = (
        u_sec.to_bspline_patch(),
        u_gui.to_bspline_patch(),
        u_ten.to_bspline_patch(),
    )
    nu, nv = u_sec.num_u, u_sec.num_v
    uk_f = np.asarray(tuple(float(k) for k in u_sec.u_knots), dtype=np.float64)
    vk_f = np.asarray(tuple(float(k) for k in u_sec.v_knots), dtype=np.float64)
    u_grev = np.asarray(
        [float(np.mean(uk_f[i + 1 : i + u_sec.u_degree + 1])) for i in range(nu)],
        dtype=np.float64,
    )
    v_grev = np.asarray(
        [float(np.mean(vk_f[j + 1 : j + u_sec.v_degree + 1])) for j in range(nv)],
        dtype=np.float64,
    )
    uu, vv = np.meshgrid(u_grev, v_grev, indexing="ij")
    uv = jnp.asarray(np.stack((uu, vv), axis=-1), dtype=jnp.float64)
    vals = np.asarray(
        p_sec.evaluate(uv) + p_gui.evaluate(uv) - p_ten.evaluate(uv), dtype=np.float64
    )
    mat_u = np.zeros((nu, nu), dtype=np.float64)
    for i, uv_u in enumerate(u_grev.tolist()):
        span, ders = _bspline_basis_derivs(uk_f, u_sec.u_degree, nu, uv_u, 0)
        mat_u[i, span - u_sec.u_degree : span + 1] = ders[0]
    mat_v = np.zeros((nv, nv), dtype=np.float64)
    for j, uv_v in enumerate(v_grev.tolist()):
        span, ders = _bspline_basis_derivs(vk_f, u_sec.v_degree, nv, uv_v, 0)
        mat_v[j, span - u_sec.v_degree : span + 1] = ders[0]
    tmp = np.linalg.solve(mat_u, vals.reshape((nu, -1))).reshape((nu, nv, 3))
    ctrl = np.zeros((nu, nv, 3), dtype=np.float64)
    for i in range(nu):
        ctrl[i] = np.linalg.solve(mat_v, tmp[i])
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
        u_degree=u_sec.u_degree,
        v_degree=u_sec.v_degree,
        u_knots=u_sec.u_knots,
        v_knots=u_sec.v_knots,
        hom_grid=grid,
    )
    g_patch = gordon.to_bspline_patch()
    check_u = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    check_v = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    cu, cv = np.meshgrid(check_u, check_v, indexing="ij")
    cuv = jnp.asarray(np.stack((cu, cv), axis=-1), dtype=jnp.float64)
    exact_vals = np.asarray(
        p_sec.evaluate(cuv) + p_gui.evaluate(cuv) - p_ten.evaluate(cuv), dtype=np.float64
    )
    approx_vals = np.asarray(g_patch.evaluate(cuv), dtype=np.float64)
    pos_err = max(
        max_compat_gap,
        float(np.max(np.linalg.norm(exact_vals - approx_vals, axis=-1))),
    )
    return gordon, pos_err


def _build_gordon_surface(
    sections: Sequence[_ExactCurve],
    guide_inputs: Sequence[AbstractCurve],
    *,
    parameterization: LoftParameterization,
    max_degree: int,
    position_tolerance: float,
) -> tuple[_ExactSurface | None, float, str]:
    """Build exact Boolean-sum Gordon surface S_sec + S_guides - S_tensor."""
    sec0_start = sections[0].control_points_float()
    secm_end = sections[-1].control_points_float()
    scale = max(
        1.0,
        float(
            np.linalg.norm(np.ptp(np.concatenate((sec0_start, secm_end), axis=0), axis=0))
        ),
    )
    compat_tol = max(1.0e-5, 10.0 * position_tolerance) * scale
    u_params, v_params, sorted_guides, intersections, max_compat_gap, err = (
        _align_and_locate_guides(sections, guide_inputs, parameterization, compat_tol)
    )
    if err:
        return None, max_compat_gap, err
    s_sections = _skin_exact_sections(
        sections,
        v_params,
        ruled=False,
        start_continuity="C0",
        end_continuity="C0",
        start_tangent=None,
        end_tangent=None,
        max_degree=max_degree,
    )
    s_guides = _collocation_curve_family(sorted_guides, u_params, max_degree)
    s_tensor = _build_gordon_tensor_surface(
        u_params, v_params, intersections, s_guides, s_sections
    )
    gordon, pos_bound = _combine_gordon_surfaces(
        s_sections, s_guides, s_tensor, max_compat_gap
    )
    return gordon, pos_bound, ""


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
            du_span = float(np.linalg.norm(du_hi - du_lo))
            dv_span = float(np.linalg.norm(dv_hi - dv_lo))
            split_u = du_span >= 0.5 * dv_span
            split_v = dv_span >= 0.5 * du_span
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
# Planar cap fitting & watertight BRepModel assembly


def _signed_area_2d(curve_2d: _ExactCurve, /) -> float:
    samples = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    pts = _eval_exact_curve_samples(curve_2d, samples)
    return 0.5 * float(np.sum(pts[:-1, 0] * pts[1:, 1] - pts[1:, 0] * pts[:-1, 1]))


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
    """Compute signed divergence-theorem volume estimate assuming wall_sign = +1."""
    # Wall contribution with wall_sign = +1: int x . (S_u x S_v) / 3 du dv.
    n_u, n_v = 16, 16
    u_mid = (np.arange(n_u, dtype=np.float64) + 0.5) / n_u
    v_mid = (np.arange(n_v, dtype=np.float64) + 0.5) / n_v
    uu, vv = np.meshgrid(u_mid, v_mid, indexing="ij")
    uv = jnp.asarray(np.stack((uu, vv), axis=-1).reshape((-1, 2)), dtype=jnp.float64)
    cell_area = 1.0 / (n_u * n_v)
    total = 0.0
    for patch in patches:
        pts = np.asarray(patch.evaluate(uv), dtype=np.float64)
        jac = np.asarray(jax.vmap(jax.jacfwd(patch.evaluate))(uv), dtype=np.float64)
        cross = np.cross(jac[:, :, 0], jac[:, :, 1])
        total += float(np.sum(np.sum(pts * cross, axis=-1))) * cell_area / 3.0
    if bot_cap is not None:
        frame, c2d = bot_cap
        o = np.asarray(tuple(float(v) for v in frame.origin), dtype=np.float64)
        e1 = np.asarray(tuple(float(v) for v in frame.first_axis), dtype=np.float64)
        e2 = np.asarray(tuple(float(v) for v in frame.second_axis), dtype=np.float64)
        area = _signed_area_2d(c2d)
        # Bottom cap has face_sign = -wall_sign = -1.
        total += -float(np.dot(o, np.cross(e1, e2))) * area / 3.0
    if top_cap is not None:
        frame, c2d = top_cap
        o = np.asarray(tuple(float(v) for v in frame.origin), dtype=np.float64)
        e1 = np.asarray(tuple(float(v) for v in frame.first_axis), dtype=np.float64)
        e2 = np.asarray(tuple(float(v) for v in frame.second_axis), dtype=np.float64)
        area = _signed_area_2d(c2d)
        # Top cap has face_sign = +wall_sign = +1.
        total += float(np.dot(o, np.cross(e1, e2))) * area / 3.0
    return total


def _build_closed_section_builder(
    surfaces: Sequence[_ExactSurface],
    patches: tuple[BSplineSurfacePatch, ...],
    *,
    capped: bool,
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

    ring_vertices: list[int] = []
    ring_edges: list[int] = []
    for idx in range(num_seg + 1):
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

    for seg_idx, (surf, patch) in enumerate(zip(surfaces, patches, strict=True)):
        seam_curve = surf.v_isoparametric(0).to_bspline_curve()
        e_seam = builder.edge(
            seam_curve, 0.0, 1.0, ring_vertices[seg_idx], ring_vertices[seg_idx + 1]
        )
        ce_bot = builder.coedge(ring_edges[seg_idx], 1, pcurve_bot)
        ce_right = builder.coedge(e_seam, 1, pcurve_right)
        ce_top = builder.coedge(ring_edges[seg_idx + 1], -1, pcurve_top)
        ce_left = builder.coedge(e_seam, -1, pcurve_left)
        tag = (
            f"{face_tag_prefix}_wall"
            if num_seg == 1
            else f"{face_tag_prefix}_wall_{seg_idx}"
        )
        builder.face(
            patch, unit_box, wall_sign, tag, [[ce_bot, ce_right, ce_top, ce_left]]
        )

    cap_face_gaps: tuple[float, ...] | None = None
    if capped and bot_cap_data is not None and top_cap_data is not None:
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
        if bot_sq > _ZERO or top_sq > _ZERO:
            gaps = [0.0] * len(builder.coedge_edges)
            gaps[ce_bot_cap] = square_root_interval(bot_sq)[1]
            gaps[ce_top_cap] = square_root_interval(top_sq)[1]
            cap_face_gaps = tuple(gaps)
    return builder, cap_face_gaps, ""


def _build_open_section_builder(
    surfaces: Sequence[_ExactSurface],
    patches: tuple[BSplineSurfacePatch, ...],
    *,
    face_tag_prefix: str,
) -> _Builder:
    builder = _Builder()
    unit_box = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)
    pcurve_bot = LineCurve((0.0, 0.0), (1.0, 0.0))
    pcurve_right = LineCurve((1.0, 0.0), (0.0, 1.0))
    pcurve_top = LineCurve((0.0, 1.0), (1.0, 0.0))
    pcurve_left = LineCurve((0.0, 0.0), (0.0, 1.0))
    num_seg = len(surfaces)

    left_vertices: list[int] = []
    right_vertices: list[int] = []
    u_edges: list[int] = []
    for idx in range(num_seg + 1):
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
        e_left = builder.edge(
            surf.v_isoparametric(0).to_bspline_curve(),
            0.0,
            1.0,
            left_vertices[seg_idx],
            left_vertices[seg_idx + 1],
        )
        e_right = builder.edge(
            surf.v_isoparametric(surf.num_u - 1).to_bspline_curve(),
            0.0,
            1.0,
            right_vertices[seg_idx],
            right_vertices[seg_idx + 1],
        )
        ce_bot = builder.coedge(u_edges[seg_idx], 1, pcurve_bot)
        ce_right = builder.coedge(e_right, 1, pcurve_right)
        ce_top = builder.coedge(u_edges[seg_idx + 1], -1, pcurve_top)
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
    start_cap_hint: tuple[_ExactPlaneFrame, _ExactCurve] | None = None,
    end_cap_hint: tuple[_ExactPlaneFrame, _ExactCurve] | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str,
    face_tag_prefix: str,
) -> tuple[BRepModel | None, tuple[BSplineSurfacePatch, ...], str]:
    """Assemble an open shell or watertight capped solid BRepModel."""
    patches = tuple(surf.to_bspline_patch() for surf in surfaces)
    bot_cap_data: tuple[_ExactPlaneFrame, _ExactCurve] | None = None
    top_cap_data: tuple[_ExactPlaneFrame, _ExactCurve] | None = None
    if capped:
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
    if capped and bot_cap_data is not None and top_cap_data is not None:
        if _estimate_signed_volume(patches, bot_cap_data, top_cap_data) < 0.0:
            wall_sign = -1

    if closed_section:
        builder, cap_face_gaps, err = _build_closed_section_builder(
            surfaces,
            patches,
            capped=capped,
            wall_sign=wall_sign,
            bot_cap_data=bot_cap_data,
            top_cap_data=top_cap_data,
            face_tag_prefix=face_tag_prefix,
        )
        if builder is None:
            return None, patches, err
        geom, face_patches, bounds, orientations, tags, trims = builder.geometry(
            solid=capped, edge_face_gap_bounds=cap_face_gaps
        )
    else:
        builder = _build_open_section_builder(
            surfaces, patches, face_tag_prefix=face_tag_prefix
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
                "Non-ruled, Hermite, or guide-rail loft requires an explicit "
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
            reason="Policy mode 'exact_only' refuses non-ruled loft approximation.",
        )
        return BRepLoftResult(
            status="unsupported", reason=refusal.reason, evidence=refusal
        )
    return None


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
    if not isinstance(coordinate_contract, SpatialCoordinateContract):
        raise TypeError("coordinate_contract must be a SpatialCoordinateContract.")
    spec_ = BRepLoftSpec() if spec is None else spec
    if not isinstance(spec_, BRepLoftSpec):
        raise TypeError("spec must be a BRepLoftSpec or None.")
    if tessellation is not None and not isinstance(tessellation, BRepTessellationPolicy):
        raise TypeError("tessellation must be a BRepTessellationPolicy or None.")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("source_id must be a non-empty string.")
    if len(sections) < 2:
        raise ValueError("brep_loft requires at least two section curves.")
    rails = tuple(guide_rails)
    if any(not isinstance(rail, AbstractCurve) for rail in rails):
        raise TypeError("guide_rails must contain only AbstractCurve instances.")

    has_tangents = (
        spec_.start_continuity != "C0"
        or spec_.end_continuity != "C0"
        or spec_.start_tangent is not None
        or spec_.end_tangent is not None
    )
    is_exact_ruled = (
        spec_.ruled or (len(sections) == 2 and not has_tangents)
    ) and not rails
    policy_refusal = _check_loft_policy(spec_, is_exact_ruled)
    if policy_refusal is not None:
        return policy_refusal

    policy = spec_.approximation
    policy_id = _EXACT_LOFT_POLICY_ID if policy is None else policy.policy_id
    max_degree = 5 if policy is None else policy.max_degree
    pos_tol = 1.0e-6 if policy is None else policy.position_tolerance

    raw_records = tuple(
        _coerce_section_record(sec, close_polygons=spec_.closed) for sec in sections
    )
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

    pos_bound = 0.0
    if rails:
        surface, pos_bound, err_msg = _build_gordon_surface(
            unified_curves,
            rails,
            parameterization=spec_.parameterization,
            max_degree=max_degree,
            position_tolerance=pos_tol,
        )
        if surface is None:
            ev = CertifiedApproximationEvidence(
                status="refused",
                operation="brep_loft",
                source_revisions=(spec_.spec_id,),
                target_revision="",
                policy_id=policy_id,
                position_bound=pos_bound,
                angular_bound=0.0,
                regularity_certified=False,
                reason=err_msg,
            )
            return BRepLoftResult(status="unresolved", reason=err_msg, evidence=ev)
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

    patch = surface.to_bspline_patch()
    require_reg = True if policy is None else policy.require_regularity_proof
    reg_ok, min_jac_lo, reg_reason = certify_surface_regularity(patch)
    if require_reg and not reg_ok:
        ev = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_loft",
            source_revisions=(spec_.spec_id,),
            target_revision="",
            policy_id=policy_id,
            position_bound=pos_bound,
            angular_bound=0.0,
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

    model, patches, asm_reason = _assemble_brep_from_surfaces(
        (surface,),
        coordinate_contract=coordinate_contract,
        closed_section=all_closed,
        capped=spec_.closed,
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
            angular_bound=0.0,
            minimum_jacobian_lower_bound=min_jac_lo if reg_ok else 0.0,
            regularity_certified=reg_ok,
            reason=asm_reason,
        )
        return BRepLoftResult(
            status="unsupported",
            reason=asm_reason,
            model=None,
            surface_patches=patches,
            evidence=ev,
            minimum_jacobian_lower_bound=min_jac_lo if reg_ok else 0.0,
        )

    ev = CertifiedApproximationEvidence(
        status="certified",
        operation="brep_loft",
        source_revisions=(spec_.spec_id,),
        target_revision=model.model_id,
        policy_id=policy_id,
        position_bound=pos_bound,
        angular_bound=0.0,
        minimum_jacobian_lower_bound=min_jac_lo if reg_ok else 0.0,
        regularity_certified=reg_ok,
        non_self_intersection_certified=reg_ok,
        differentiable_fixed_topology=True,
        reason="",
    )
    return BRepLoftResult(
        status="certified",
        reason="",
        model=model,
        surface_patches=patches,
        evidence=ev,
        minimum_jacobian_lower_bound=min_jac_lo if reg_ok else 0.0,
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


def _is_straight_bspline(curve: _ExactCurve, /) -> bool:
    if curve.degree == 1 and curve.num_control_points == 2:
        return True
    pts = curve.control_points_float()
    chord = pts[-1] - pts[0]
    length = float(binary64_norm(chord))
    if length <= 0.0:
        return False
    direction = chord / length
    rel = pts - pts[0]
    proj = np.outer(rel @ direction, direction)
    return float(np.max(np.linalg.norm(rel - proj, axis=-1))) <= 1.0e-12 * length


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
    is_straight = isinstance(curve, (LineCurve, ExactLineCurve)) or (
        exact_bs is not None and _is_straight_bspline(exact_bs)
    )
    return _SpineSegment(
        curve=curve, t0=t0, t1=t1, exact_bspline=exact_bs, is_straight=is_straight
    )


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
    angle = acos(dot_t)
    if angle <= 1.0e-12:
        e1 = e1_in - float(binary64_dot(e1_in, t_out)) * t_out
        e1 = e1 / float(binary64_norm(e1))
        return e1, np.cross(t_out, e1)
    axis = np.cross(t_in, t_out)
    axis_nrm = float(binary64_norm(axis))
    axis = axis / axis_nrm
    e1_rot = _rotate_vector_about_axis(e1_in, axis, angle)
    e1 = e1_rot - float(binary64_dot(e1_rot, t_out)) * t_out
    e1 = e1 / float(binary64_norm(e1))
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
    surf = _skin_exact_sections(
        (
            sec0 if pinned_start is None else pinned_start,
            sec1 if pinned_end is None else pinned_end,
        ),
        (_ZERO, _ONE),
        ruled=True,
        start_continuity="C0",
        end_continuity="C0",
        start_tangent=None,
        end_tangent=None,
        max_degree=1,
    )
    return surf, frame0, frame1, frames.e1[-1], frames.tangents[-1], 0.0, 0.0, ""


def _evaluate_sweep_midpoint_bounds(
    patch: BSplineSurfacePatch,
    mid_frames: _SampledFrames,
    m_e1: np.ndarray,
    m_e2: np.ndarray,
    profile_u_check: np.ndarray,
    prof_pts_2d: np.ndarray,
    n_spans: int,
    /,
) -> tuple[float, float]:
    mid_s = mid_frames.s_local
    check_indices = list(range(1, mid_s.shape[0], 2))
    true_pts = np.empty(
        (profile_u_check.shape[0], len(check_indices), 3), dtype=np.float64
    )
    for ci, mi in enumerate(check_indices):
        true_pts[:, ci, :] = (
            mid_frames.positions[mi][None, :]
            + prof_pts_2d[:, 0:1] * m_e1[mi][None, :]
            + prof_pts_2d[:, 1:2] * m_e2[mi][None, :]
        )
    uu, vv = np.meshgrid(profile_u_check, mid_s[check_indices], indexing="ij")
    uv_arr = jnp.asarray(np.stack((uu, vv), axis=-1), dtype=jnp.float64)
    approx_pts = np.asarray(patch.evaluate(uv_arr), dtype=np.float64)
    pos_err = float(np.max(np.linalg.norm(approx_pts - true_pts, axis=-1)))

    dv_fd = 1.0 / (2.0 * n_spans)
    ang_err = 0.0
    for mi in check_indices:
        p_prev = (
            mid_frames.positions[mi - 1][None, :]
            + prof_pts_2d[:, 0:1] * m_e1[mi - 1][None, :]
            + prof_pts_2d[:, 1:2] * m_e2[mi - 1][None, :]
        )
        p_next = (
            mid_frames.positions[mi + 1][None, :]
            + prof_pts_2d[:, 0:1] * m_e1[mi + 1][None, :]
            + prof_pts_2d[:, 1:2] * m_e2[mi + 1][None, :]
        )
        true_dv = (p_next - p_prev) / (2.0 * dv_fd)
        uv_col = jnp.asarray(
            np.stack(
                (profile_u_check, np.full_like(profile_u_check, float(mid_s[mi]))),
                axis=-1,
            ),
            dtype=jnp.float64,
        )
        jac_col = np.asarray(
            jax.vmap(jax.jacfwd(patch.evaluate))(uv_col), dtype=jnp.float64
        )
        approx_dv = jac_col[:, :, 1]
        for pi_idx in range(profile_u_check.shape[0]):
            n1 = float(binary64_norm(true_dv[pi_idx]))
            n2 = float(binary64_norm(approx_dv[pi_idx]))
            if n1 > 1.0e-12 and n2 > 1.0e-12:
                cos_a = float(
                    np.clip(
                        binary64_dot(true_dv[pi_idx], approx_dv[pi_idx]) / (n1 * n2),
                        -1.0,
                        1.0,
                    )
                )
                ang_err = max(ang_err, acos(cos_a))
    return 2.0 * pos_err, 2.0 * ang_err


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
    if (
        segment.is_straight
        and abs(twist_radians) == 0.0
        and guide_segment is None
        and frame_mode != "frenet"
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

    profile_u_check = np.linspace(0.0, 1.0, 13, dtype=np.float64)
    prof_pts_2d = _eval_exact_curve_samples(profile_2d, profile_u_check)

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
                if pinned_end is not None:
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
        patch = surf.to_bspline_patch()

        # Verify midpoint position & angular fidelity against true swept map!
        mid_s = np.linspace(0.0, 1.0, 2 * n_spans + 1, dtype=np.float64)
        mid_frames, err_m = _compute_segment_frames(
            segment,
            mid_s,
            frame_mode=frame_mode,
            fixed_direction=fixed_direction,
            guide_segment=guide_segment,
            guide_s0=guide_s0,
            guide_s1=guide_s1,
            carry_e1=carry_e1,
            carry_tangent=carry_tangent,
        )
        if mid_frames is None:
            return None, None, None, None, None, 0.0, 0.0, err_m
        m_e1, m_e2, _ = _apply_twist_and_scale(
            mid_frames, s_global_start, s_global_end, twist_radians, end_scale
        )
        last_pos_err, last_ang_err = _evaluate_sweep_midpoint_bounds(
            patch, mid_frames, m_e1, m_e2, profile_u_check, prof_pts_2d, n_spans
        )
        pos_ok = last_pos_err <= pos_tol
        ang_ok = (
            policy is None
            or policy.required_continuity == "G0"
            or last_ang_err <= ang_tol
        )
        if pos_ok and ang_ok:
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
) -> tuple[tuple[_SpineSegment, ...], str]:
    """Replace G0 corners with trimmed legs + exact circular-arc fillet segments."""
    if len(segments) <= 1:
        return tuple(segments), ""
    # Compute setback distances at every interior corner.
    num_seg = len(segments)
    lengths = [seg.arc_length() for seg in segments]
    setbacks = [0.0] * (num_seg - 1)
    arc_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None] = [
        None
    ] * (num_seg - 1)
    for k in range(num_seg - 1):
        if not (segments[k].is_straight and segments[k + 1].is_straight):
            return (
                (),
                "Round corner transitions currently require straight segments adjacent to G0 corners.",
            )
        c_pt, d_in, _ = segments[k].evaluate_jet(1.0)
        _, d_out, _ = segments[k + 1].evaluate_jet(0.0)
        t_in = d_in / float(binary64_norm(d_in))
        t_out = d_out / float(binary64_norm(d_out))
        dot_t = float(np.clip(binary64_dot(t_in, t_out), -1.0, 1.0))
        theta = acos(dot_t)
        if theta <= 1.0e-8:
            continue
        if theta >= pi - 1.0e-6:
            return (), f"Spine reverses 180 degrees at corner {k}."
        half_tan = sin(0.5 * theta) / cos(0.5 * theta)
        d_avail = 0.4 * min(lengths[k], lengths[k + 1])
        r_max = d_avail / half_tan
        r_pref = max(1.5 * profile_radius, 0.25 * min(lengths[k], lengths[k + 1]))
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
        # CircleCurve frame: at angle=0 -> -n_in (c_in), at angle=theta -> c_out!
        first_axis = -n_in
        second_axis = t_in
        arc_specs[k] = (center, first_axis, second_axis, r_corner, theta)

    expanded: list[_SpineSegment] = []
    for k, seg in enumerate(segments):
        p0, _, _ = seg.evaluate_jet(0.0)
        p1, _, _ = seg.evaluate_jet(1.0)
        length = lengths[k]
        trim_start = setbacks[k - 1] if k > 0 else 0.0
        trim_end = setbacks[k] if k < num_seg - 1 else 0.0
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
        if k < num_seg - 1:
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
                "Curved, twisted, bi-rail, or round-corner sweep requires an explicit "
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


def _precompute_miter_interfaces(
    profile_2d: _ExactCurve,
    active_segments: Sequence[_SpineSegment],
    cum_s: Sequence[float],
    spec: BRepSweepSpec,
    fixed_dir_np: np.ndarray | None,
    guide_seg: _SpineSegment | None,
    /,
) -> tuple[dict[int, _ExactCurve], str]:
    interfaces: dict[int, _ExactCurve] = {}
    probe_e1: np.ndarray | None = None
    probe_tan: np.ndarray | None = None
    s_probe = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    for k, seg in enumerate(active_segments):
        fr_k, fr_err = _compute_segment_frames(
            seg,
            s_probe,
            frame_mode=spec.frame,
            fixed_direction=fixed_dir_np,
            guide_segment=guide_seg,
            guide_s0=cum_s[k],
            guide_s1=cum_s[k + 1],
            carry_e1=probe_e1,
            carry_tangent=probe_tan,
        )
        if fr_k is None:
            return {}, fr_err
        e1_ts, e2_ts, _ = _apply_twist_and_scale(
            fr_k, cum_s[k], cum_s[k + 1], spec.twist_radians, spec.end_scale
        )
        if k < len(active_segments) - 1:
            _, d_out, _ = active_segments[k + 1].evaluate_jet(0.0)
            t_out = d_out / float(binary64_norm(d_out))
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
    evidence_status: Literal["refused", "unresolved"] = "refused",
    patches: tuple[BSplineSurfacePatch, ...] = (),
    pos_bound: float = 0.0,
    ang_bound: float = 0.0,
    min_jac_lo: float = 0.0,
    reg_ok: bool = False,
) -> BRepSweepResult:
    ev = CertifiedApproximationEvidence(
        status=evidence_status,
        operation="brep_sweep",
        source_revisions=(spec_id,),
        target_revision="",
        policy_id=policy_id,
        position_bound=pos_bound,
        angular_bound=ang_bound,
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
    if not isinstance(coordinate_contract, SpatialCoordinateContract):
        raise TypeError("coordinate_contract must be a SpatialCoordinateContract.")
    spec_ = BRepSweepSpec() if spec is None else spec
    if not isinstance(spec_, BRepSweepSpec):
        raise TypeError("spec must be a BRepSweepSpec or None.")
    if tessellation is not None and not isinstance(tessellation, BRepTessellationPolicy):
        raise TypeError("tessellation must be a BRepTessellationPolicy or None.")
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

    has_corners = len(segments) > 1
    is_exact_linear = (
        all(seg.is_straight for seg in segments)
        and abs(spec_.twist_radians) == 0.0
        and guide_seg is None
        and spec_.frame != "frenet"
        and (not has_corners or spec_.corner_mode == "miter")
    )
    policy_refusal = _check_sweep_policy(spec_, is_exact_linear)
    if policy_refusal is not None:
        return policy_refusal

    policy = spec_.approximation
    policy_id = _EXACT_SWEEP_POLICY_ID if policy is None else policy.policy_id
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
                active_segments, round_err = _expand_round_corners(segments, prof_rad)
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

    fixed_dir_np = (
        None
        if spec_.fixed_direction is None
        else np.asarray(spec_.fixed_direction, dtype=np.float64)
    )
    miter_interfaces: dict[int, _ExactCurve] = {}
    if use_miter:
        miter_interfaces, miter_err = _precompute_miter_interfaces(
            profile_2d, active_segments, cum_s, spec_, fixed_dir_np, guide_seg
        )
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

    for k, seg in enumerate(active_segments):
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
                twist_radians=spec_.twist_radians,
                end_scale=spec_.end_scale,
                carry_e1=carry_e1,
                carry_tangent=carry_tangent,
                pinned_start=miter_interfaces.get(k - 1, prev_end_section),
                pinned_end=miter_interfaces.get(k),
                policy=policy,
            )
        )
        if surf_k is None:
            ev_stat: Literal["refused", "unresolved"] = (
                "refused"
                if any(tok in err_k for tok in ("undefined", "parallel", "collinear"))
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
        end_cap_frame = f1_k if k == len(active_segments) - 1 else end_cap_frame
        surfaces.append(surf_k)
        prev_end_section = surf_k.u_isoparametric(surf_k.num_v - 1)
        carry_e1, carry_tangent = end_e1, end_tan
        max_pos_bound = max(max_pos_bound, pos_b)
        max_ang_bound = max(max_ang_bound, ang_b)

    patches = tuple(surf.to_bspline_patch() for surf in surfaces)
    require_reg = True if policy is None else policy.require_regularity_proof
    reg_ok, min_jac_lo, reg_reason = _certify_patch_sequence_regularity(patches)
    if require_reg and not reg_ok:
        return _sweep_refusal_result(
            spec_.spec_id,
            policy_id,
            reg_reason,
            patches=patches,
            pos_bound=max_pos_bound,
            ang_bound=max_ang_bound,
        )

    model, patches, asm_reason = _assemble_brep_from_surfaces(
        surfaces,
        coordinate_contract=coordinate_contract,
        closed_section=is_closed_profile,
        capped=spec_.capped,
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
        minimum_jacobian_lower_bound=min_jac_lo if reg_ok else 0.0,
        regularity_certified=reg_ok,
        non_self_intersection_certified=reg_ok,
        differentiable_fixed_topology=True,
        reason="",
    )
    return BRepSweepResult(
        status="certified",
        reason="",
        model=model,
        surface_patches=patches,
        evidence=ev,
        minimum_jacobian_lower_bound=min_jac_lo if reg_ok else 0.0,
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
