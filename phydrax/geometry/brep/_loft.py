#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified multi-section loft and Gordon-surface B-Rep constructors."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import asin, comb, cos, isfinite, pi, sin, sqrt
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
from ...discretization._exact_algebraic_geometry import (
    coefficient_interval,
    ExactScalar,
)
from ...typing import checked, ConvertibleToArray, parse
from .._bernstein_interval import (
    iv_vec3_add,
    iv_vec3_cross,
    iv_vec3_from_fractions,
    iv_vec3_norm_lower,
    iv_vec3_norm_sq,
    iv_vec3_norm_upper,
    iv_vec3_scale,
    iv_vec3_sub,
    siv_add,
    siv_div_pos,
    siv_mul,
    siv_sqrt_nonneg,
)
from .._rational import binary64_dot, binary64_norm, fraction_up
from ._bspline_embedding import (
    certify_bspline_patches_embedding,
    certify_surface_regularity,
)
from ._bspline_ops import (
    bspline_basis_derivs,
    bspline_basis_matrix,
    eval_bspline_curve_host,
    greville_abscissae,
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

_EXACT_LOFT_POLICY_ID = canonical_fingerprint({"kind": "exact-native-loft"})
_KNOT_DENOMINATOR_LIMIT = 10**6
_SEAM_CLOSURE_TOL = 1.0e-10
_TWO_PI = 2.0 * pi
_HALF_PI = 0.5 * pi
_ZERO = Fraction(0)
_ONE = Fraction(1)


class _CollocationError(ValueError):
    """Internal fail-closed signal when spline collocation is singular or invalid."""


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
    approximation_policy: CertifiedApproximationPolicy | None = eqx.field(static=True)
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
        approximation_policy: CertifiedApproximationPolicy | None = None,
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
        if approximation_policy is not None and not isinstance(
            approximation_policy, CertifiedApproximationPolicy
        ):
            raise TypeError(
                "loft.approximation_policy must be a CertifiedApproximationPolicy or None."
            )
        self.parameterization = parsed_param
        self.ruled = ruled
        self.closed = closed
        self.align_seams = align_seams
        self.start_continuity = parsed_start
        self.end_continuity = parsed_end
        self.start_tangent = start_tan
        self.end_tangent = end_tan
        self.approximation_policy = approximation_policy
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
                "approximation_policy": (
                    None
                    if approximation_policy is None
                    else approximation_policy.policy_id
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

    # General or non-cardinal arc: binary64 trig/weight conversion with sound error bound.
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


def _eval_exact_curve_samples(
    curve: _ExactCurve, parameters: np.ndarray, /
) -> np.ndarray:
    pts = curve.control_points_float()
    w = curve.weights_float()
    knots = curve.knots_float()
    pos, _ = eval_bspline_curve_host(knots, pts, w, curve.degree, parameters, max_order=0)
    return pos


def _eval_exact_curve_jet(
    curve: _ExactCurve, u: float, /, *, max_deriv: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact rational curve point, 1st and 2nd derivative (Piegl & Tiller A4.2)."""
    pts = curve.control_points_float()
    w = curve.weights_float()
    knots = curve.knots_float()
    ders = bspline_basis_derivs(
        knots, curve.degree, curve.num_control_points, float(u), max_deriv
    )
    hom = pts * w[:, None]
    a0 = ders[0] @ hom
    w0 = float(ders[0] @ w)
    c0 = a0 / w0
    if max_deriv == 0:
        zeros = np.zeros((curve.dim,), dtype=np.float64)
        return c0, zeros, zeros
    a1 = ders[1] @ hom
    w1 = float(ders[1] @ w)
    c1 = (a1 - w1 * c0) / w0
    if max_deriv == 1:
        return c0, c1, np.zeros((curve.dim,), dtype=np.float64)
    a2 = ders[2] @ hom
    w2 = float(ders[2] @ w)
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
        ders = bspline_basis_derivs(v_knots_f, v_degree, num_v, float(v_params[k]), 0)
        matrix[k, :] = ders[0]
        pts_k = sections[k].control_points_float()
        w_k = sections[k].weights_float()
        rhs[k, :, :3] = pts_k * w_k[:, None]
        rhs[k, :, 3] = w_k

    row_idx = num_sec
    if n_start >= 1 and start_tan_vecs is not None:
        ders = bspline_basis_derivs(v_knots_f, v_degree, num_v, 0.0, n_start)
        w0 = sections[0].weights_float()
        dw0 = (sections[1].weights_float() - w0) / float(v_params[1] - v_params[0])
        p0 = sections[0].control_points_float()
        matrix[row_idx, :] = ders[1]
        rhs[row_idx, :, :3] = w0[:, None] * start_tan_vecs + dw0[:, None] * p0
        rhs[row_idx, :, 3] = dw0
        row_idx += 1
        if n_start == 2:
            matrix[row_idx, :] = ders[2]
            rhs[row_idx, :, :3] = 2.0 * dw0[:, None] * start_tan_vecs
            row_idx += 1

    if n_end >= 1 and end_tan_vecs is not None:
        ders = bspline_basis_derivs(v_knots_f, v_degree, num_v, 1.0, n_end)
        wm1 = sections[-1].weights_float()
        dw1 = (wm1 - sections[-2].weights_float()) / float(v_params[-1] - v_params[-2])
        pm1 = sections[-1].control_points_float()
        matrix[row_idx, :] = ders[1]
        rhs[row_idx, :, :3] = wm1[:, None] * end_tan_vecs + dw1[:, None] * pm1
        rhs[row_idx, :, 3] = dw1
        row_idx += 1
        if n_end == 2:
            matrix[row_idx, :] = ders[2]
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
        row_w0 = _ONE if all_poly else sections[0].hom_points[i][3]
        row_const_w = all_poly or all(sec.hom_points[i][3] == row_w0 for sec in sections)
        row: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for j in range(num_v):
            if j == 0:
                h = sections[0].hom_points[i]
                row.append((h[0], h[1], h[2], h[3]))
            elif j == num_v - 1:
                h = sections[-1].hom_points[i]
                row.append((h[0], h[1], h[2], h[3]))
            else:
                w_val = (
                    row_w0 if row_const_w else _float_to_fraction(float(solved[j, i, 3]))
                )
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
        # center its weights around 1.0 without altering any section curve.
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
    matrix = bspline_basis_matrix(
        t_knots_f,
        t_degree,
        count,
        np.asarray(tuple(float(p_val) for p_val in params), dtype=np.float64),
    )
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
    mat_v = bspline_basis_matrix(
        v_knots_tf,
        v_deg_t,
        num_m,
        np.asarray(tuple(float(v_q) for v_q in v_params), dtype=np.float64),
    )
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
        mat_u = bspline_basis_matrix(
            u_knots_tf,
            u_deg_t,
            num_l,
            np.asarray(tuple(float(u_q) for u_q in u_params), dtype=np.float64),
        )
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
        ref_m = iv_vec3_sub(
            iv_vec3_add(
                iv_vec3_from_fractions(m0.value_bounds),
                iv_vec3_from_fractions(m1.value_bounds),
            ),
            iv_vec3_from_fractions(m2.value_bounds),
        )
        app_m = iv_vec3_from_fractions(ma.value_bounds)
        pos_mid = iv_vec3_norm_upper(iv_vec3_sub(app_m, ref_m))

        du_ref = iv_vec3_sub(
            iv_vec3_add(
                iv_vec3_from_fractions(e0.du_bounds),
                iv_vec3_from_fractions(e1.du_bounds),
            ),
            iv_vec3_from_fractions(e2.du_bounds),
        )
        dv_ref = iv_vec3_sub(
            iv_vec3_add(
                iv_vec3_from_fractions(e0.dv_bounds),
                iv_vec3_from_fractions(e1.dv_bounds),
            ),
            iv_vec3_from_fractions(e2.dv_bounds),
        )
        du_app = iv_vec3_from_fractions(ea.du_bounds)
        dv_app = iv_vec3_from_fractions(ea.dv_bounds)
        du_err = iv_vec3_norm_upper(iv_vec3_sub(du_app, du_ref))
        dv_err = iv_vec3_norm_upper(iv_vec3_sub(dv_app, dv_ref))
        pos_ub = siv_add(
            (pos_mid, pos_mid),
            siv_add(
                siv_mul((hu, hu), (du_err, du_err)), siv_mul((hv, hv), (dv_err, dv_err))
            ),
        )[1]

        # Normal angle bound via cross product interval enclosure.
        n_ref_iv = iv_vec3_cross(du_ref, dv_ref)
        n_app_iv = iv_vec3_cross(du_app, dv_app)
        nr_norm = siv_sqrt_nonneg(iv_vec3_norm_sq(n_ref_iv))
        na_norm = siv_sqrt_nonneg(iv_vec3_norm_sq(n_app_iv))
        if nr_norm[0] > 0.0 and na_norm[0] > 0.0:
            ur = iv_vec3_scale(siv_div_pos((1.0, 1.0), nr_norm), n_ref_iv)
            ua = iv_vec3_scale(siv_div_pos((1.0, 1.0), na_norm), n_app_iv)
            chord_ub = iv_vec3_norm_upper(iv_vec3_sub(ua, ur))
            ang_ub = (
                pi
                if chord_ub >= 2.0
                else float(np.nextafter(2.0 * asin(min(1.0, 0.5 * chord_ub)), np.inf))
            )
        else:
            ang_ub = pi

        n_ref_m = iv_vec3_cross(
            iv_vec3_sub(
                iv_vec3_add(
                    iv_vec3_from_fractions(m0.du_bounds),
                    iv_vec3_from_fractions(m1.du_bounds),
                ),
                iv_vec3_from_fractions(m2.du_bounds),
            ),
            iv_vec3_sub(
                iv_vec3_add(
                    iv_vec3_from_fractions(m0.dv_bounds),
                    iv_vec3_from_fractions(m1.dv_bounds),
                ),
                iv_vec3_from_fractions(m2.dv_bounds),
            ),
        )
        n_app_m = iv_vec3_cross(
            iv_vec3_from_fractions(ma.du_bounds),
            iv_vec3_from_fractions(ma.dv_bounds),
        )
        nrm_m = siv_sqrt_nonneg(iv_vec3_norm_sq(n_ref_m))
        nam_m = siv_sqrt_nonneg(iv_vec3_norm_sq(n_app_m))
        if nrm_m[0] > 0.0 and nam_m[0] > 0.0:
            ur_m = iv_vec3_scale(siv_div_pos((1.0, 1.0), nrm_m), n_ref_m)
            ua_m = iv_vec3_scale(siv_div_pos((1.0, 1.0), nam_m), n_app_m)
            chord_m = iv_vec3_norm_lower(iv_vec3_sub(ua_m, ur_m))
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
        u_grev = greville_abscissae(uk_f, u_deg)
        v_grev = greville_abscissae(vk_f, v_deg)
        uu, vv = np.meshgrid(u_grev, v_grev, indexing="ij")
        uv = jnp.asarray(np.stack((uu, vv), axis=-1), dtype=jnp.float64)
        vals = np.asarray(
            p_sec.evaluate(uv) + p_gui.evaluate(uv) - p_ten.evaluate(uv), dtype=np.float64
        )
        mat_u = bspline_basis_matrix(uk_f, u_deg, nu, u_grev)
        mat_v = bspline_basis_matrix(vk_f, v_deg, nv, v_grev)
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
    # Exact axis-aligned plane detection with zero geometric gap.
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
    policy = spec.approximation_policy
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
    """Construct a certified multi-section loft or Gordon-surface B-Rep model."""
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

    policy = spec_.approximation_policy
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


__all__ = [
    "BRepLoftResult",
    "BRepLoftSpec",
    "LoftContinuity",
    "LoftParameterization",
    "LoftSweepStatus",
    "SweepCornerMode",
    "SweepFrameMode",
    "brep_loft",
    "unify_bspline_curves",
]
