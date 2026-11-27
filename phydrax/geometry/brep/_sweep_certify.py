#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified whole-domain sweep frame, ODE defect, and error bound proofs."""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import asin, cos, factorial, isfinite, pi, sin

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..._interpolation import RationalBSplineCurveSpan
from .._bernstein_interval import (
    IntervalScalar,
    IntervalVec3,
    iv_vec3_add,
    iv_vec3_const,
    iv_vec3_cross,
    iv_vec3_dot,
    iv_vec3_from_fractions,
    iv_vec3_norm_sq,
    iv_vec3_norm_upper,
    iv_vec3_scale,
    iv_vec3_sub,
    siv_add,
    siv_div_pos,
    siv_mul,
    siv_sqrt_nonneg,
    siv_sub,
)
from .._rational import binary64_dot, binary64_norm, fraction_down, fraction_up
from ._bspline_ops import bspline_basis_matrix, bspline_basis_row
from ._loft import (
    _averaging_knots,
    _eval_exact_curve_jet,
    _eval_exact_curve_samples,
    _exact_scalar_to_fraction,
    _ExactCurve,
    _ExactSurface,
    _float_to_fraction,
    _HALF_PI,
    _ONE,
    _solve_collocation,
    _TWO_PI,
    _ZERO,
    SweepFrameMode,
)
from ._patches import (
    AbstractCurve,
    BSplineCurve,
    CircleCurve,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
)


_FLOAT64_EPS = float(np.finfo(np.float64).eps)
_FLOAT64_TINY = float(np.finfo(np.float64).tiny)


class _SweepCornerError(ValueError):
    """Internal fail-closed signal for degenerate sweep corner transitions."""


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


def _rotate_vector_about_axis(
    vec: np.ndarray, axis: np.ndarray, angle: float, /
) -> np.ndarray:
    ca, sa = cos(angle), sin(angle)
    return (
        vec * ca
        + np.cross(axis, vec) * sa
        + axis * (float(binary64_dot(axis, vec)) * (1.0 - ca))
    )


def _iv_sin_cos_point(angle: float, /) -> tuple[IntervalScalar, IntervalScalar]:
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


def _iv_sin_cos(interval: IntervalScalar, /) -> tuple[IntervalScalar, IntervalScalar]:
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


def _iv_vec3_div_pos(vec: IntervalVec3, denom: IntervalScalar, /) -> IntervalVec3:
    inv = siv_div_pos((1.0, 1.0), denom)
    return iv_vec3_scale(inv, vec)


def _iv_vec3_hull(a: IntervalVec3, b: IntervalVec3, /) -> IntervalVec3:
    return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])


def _iv_vec3_clamp_unit(vec: IntervalVec3, /) -> IntervalVec3:
    return np.maximum(-1.0, vec[0]), np.minimum(1.0, vec[1])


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
        basis = bspline_basis_row(knots_f, self.degree, len(self.coeffs), float(u))
        return basis @ pts_f

    def enclose(self, u_lo: Fraction, u_hi: Fraction, /) -> IntervalVec3 | None:
        if self.degree == 0:
            acc: IntervalVec3 | None = None
            for idx, c in enumerate(self.coeffs):
                a, b = self.knots[idx], self.knots[idx + 1]
                if b < u_lo or a > u_hi:
                    continue
                if a == b and not (a == u_lo == u_hi):
                    continue
                iv = iv_vec3_from_fractions(((c[0], c[0]), (c[1], c[1]), (c[2], c[2])))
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
            iv = iv_vec3_from_fractions(enc.value_bounds)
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
) -> tuple[IntervalVec3, IntervalVec3, IntervalVec3, IntervalScalar] | None:
    p_acc: IntervalVec3 | None = None
    d1_acc: IntervalVec3 | None = None
    d2_acc: IntervalVec3 | None = None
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
        p_iv = iv_vec3_from_fractions(enc.value_bounds)
        d1_iv = iv_vec3_from_fractions(enc.first_derivative_bounds)
        d2_iv = iv_vec3_from_fractions(enc.second_derivative_bounds)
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
    ) -> tuple[IntervalVec3, IntervalVec3, IntervalVec3, IntervalVec3] | None:
        if not self.supported:
            return None
        seg = self.segment
        curve = seg.curve
        dt = seg.t1 - seg.t0
        t_iv = siv_add((seg.t0, seg.t0), siv_mul((s_lo, s_hi), (dt, dt)))
        zero_iv = (np.zeros((3,), dtype=np.float64), np.zeros((3,), dtype=np.float64))
        if isinstance(curve, LineCurve):
            orig = iv_vec3_const(np.asarray(curve.origin, dtype=np.float64))
            direc = iv_vec3_const(np.asarray(curve.direction, dtype=np.float64))
            p_iv = iv_vec3_add(orig, iv_vec3_scale(t_iv, direc))
            d1_iv = iv_vec3_scale((dt, dt), direc)
            return p_iv, d1_iv, zero_iv, zero_iv
        if isinstance(curve, ExactLineCurve):
            p0 = iv_vec3_const(np.asarray(curve.first, dtype=np.float64))
            p1 = iv_vec3_const(np.asarray(curve.last, dtype=np.float64))
            direc = iv_vec3_sub(p1, p0)
            p_iv = iv_vec3_add(p0, iv_vec3_scale(t_iv, direc))
            d1_iv = iv_vec3_scale((dt, dt), direc)
            return p_iv, d1_iv, zero_iv, zero_iv
        if isinstance(curve, (CircleCurve, EllipseCurve)):
            c_iv = iv_vec3_const(np.asarray(curve.center, dtype=np.float64))
            e1_iv = iv_vec3_const(np.asarray(curve.first_axis, dtype=np.float64))
            e2_iv = iv_vec3_const(np.asarray(curve.second_axis, dtype=np.float64))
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
            dt2_iv = siv_mul(dt_iv, dt_iv)
            dt3_iv = siv_mul(dt2_iv, dt_iv)
            p_iv = iv_vec3_add(
                c_iv,
                iv_vec3_add(
                    iv_vec3_scale(siv_mul(r1_iv, co_iv), e1_iv),
                    iv_vec3_scale(siv_mul(r2_iv, s_iv), e2_iv),
                ),
            )
            d1_iv = iv_vec3_scale(
                dt_iv,
                iv_vec3_add(
                    iv_vec3_scale(siv_mul(r1_iv, neg_s), e1_iv),
                    iv_vec3_scale(siv_mul(r2_iv, co_iv), e2_iv),
                ),
            )
            d2_iv = iv_vec3_scale(
                dt2_iv,
                iv_vec3_add(
                    iv_vec3_scale(siv_mul(r1_iv, neg_c), e1_iv),
                    iv_vec3_scale(siv_mul(r2_iv, neg_s), e2_iv),
                ),
            )
            d3_iv = iv_vec3_scale(
                dt3_iv,
                iv_vec3_add(
                    iv_vec3_scale(siv_mul(r1_iv, s_iv), e1_iv),
                    iv_vec3_scale(siv_mul(r2_iv, neg_c), e2_iv),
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
            dt2_iv = siv_mul(dt_iv, dt_iv)
            d1_iv = iv_vec3_scale(dt_iv, d1_t)
            d2_iv = iv_vec3_scale(dt2_iv, d2_t)
            dom_w = self.native_t1 - self.native_t0
            u_lo_f = _float_to_fraction(
                max(0.0, min(1.0, (t_iv[0] - self.native_t0) / dom_w))
            )
            u_hi_f = _float_to_fraction(
                max(0.0, min(1.0, (t_iv[1] - self.native_t0) / dom_w))
            )
            if u_hi_f < u_lo_f:
                u_hi_f = u_lo_f
            du_ds_iv = siv_div_pos(dt_iv, (dom_w, dom_w))
            du_ds3_iv = siv_mul(siv_mul(du_ds_iv, du_ds_iv), du_ds_iv)
            n3_iv = self.n3_spline.enclose(u_lo_f, u_hi_f)
            if n3_iv is None:
                return None
            if self.w_splines is None:
                d3_iv = iv_vec3_scale(du_ds3_iv, n3_iv)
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
            dom2_iv = siv_mul(dom_iv, dom_iv)
            c1_u = iv_vec3_scale(dom_iv, d1_t)
            c2_u = iv_vec3_scale(dom2_iv, d2_t)
            num_iv = iv_vec3_sub(
                iv_vec3_sub(
                    iv_vec3_sub(n3_iv, iv_vec3_scale(siv_mul((3.0, 3.0), w1_iv), c2_u)),
                    iv_vec3_scale(siv_mul((3.0, 3.0), w2_iv), c1_u),
                ),
                iv_vec3_scale(w3_iv, p_iv),
            )
            c3_u = _iv_vec3_div_pos(num_iv, w0_iv)
            d3_iv = iv_vec3_scale(du_ds3_iv, c3_u)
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
    mat = bspline_basis_matrix(
        v_knots_f,
        v_deg,
        num_v,
        np.asarray(tuple(float(v) for v in v_params), dtype=np.float64),
    )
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


# ---------------------------------------------------------------------------
# Immutable sweep segment and tolerance specifications


@dataclass(frozen=True, slots=True)
class _SweepSegmentSpec:
    """Immutable geometric and kinematic specification of one swept spine segment."""

    profile_2d: _ExactCurve
    segment: _SpineSegment
    frame_mode: SweepFrameMode
    fixed_direction: np.ndarray | None
    guide_segment: _SpineSegment | None
    guide_s0: float
    guide_s1: float
    s_global_start: float
    s_global_end: float
    twist_radians: float
    end_scale: float

    @property
    def ds_global(self) -> float:
        return self.s_global_end - self.s_global_start

    @property
    def twist_turn(self) -> float:
        return abs(self.twist_radians * self.ds_global)


@dataclass(frozen=True, slots=True)
class _SweepToleranceSpec:
    """Immutable tolerance and proxy-gap contract for sweep certification."""

    pos_tol: float
    ang_tol: float
    need_angular: bool
    pinned_pos_delta: float = 0.0
    pinned_dv_delta: float = 0.0


@dataclass(frozen=True, slots=True)
class _SweepProxyBundle:
    """Skinned 3D center/frame proxy curves and their prepared Bernstein spans."""

    c_tilde: _ExactCurve
    e1_tilde: _ExactCurve
    e2_tilde: _ExactCurve
    c_spans: tuple[RationalBSplineCurveSpan, ...]
    e1_spans: tuple[RationalBSplineCurveSpan, ...]
    e2_spans: tuple[RationalBSplineCurveSpan, ...]


def _enclose_tangent_jet(
    d1_iv: IntervalVec3,
    d2_iv: IntervalVec3,
    d3_iv: IntervalVec3,
    /,
) -> tuple[IntervalVec3, IntervalVec3, IntervalVec3, IntervalScalar] | None:
    """Return sound (T, T', T'', speed) intervals on a subinterval, or None if speed may vanish."""
    spd_sq = iv_vec3_norm_sq(d1_iv)
    if spd_sq[0] <= 0.0:
        return None
    spd = siv_sqrt_nonneg(spd_sq)
    t_iv = _iv_vec3_clamp_unit(_iv_vec3_div_pos(d1_iv, spd))
    d2_dot_t = iv_vec3_dot(d2_iv, t_iv)
    tp_iv = _iv_vec3_div_pos(iv_vec3_sub(d2_iv, iv_vec3_scale(d2_dot_t, t_iv)), spd)
    d3_dot_t = iv_vec3_dot(d3_iv, t_iv)
    d2_dot_tp = iv_vec3_dot(d2_iv, tp_iv)
    s_pp = siv_add(d3_dot_t, d2_dot_tp)
    tpp_num = iv_vec3_sub(
        iv_vec3_sub(d3_iv, iv_vec3_scale(s_pp, t_iv)),
        iv_vec3_scale(siv_mul((2.0, 2.0), d2_dot_t), tp_iv),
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
    seg_spec: _SweepSegmentSpec,
    v: float,
    e1: np.ndarray,
    e2: np.ndarray,
    e1_p: np.ndarray,
    e2_p: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ds_glob = seg_spec.ds_global
    s_g = seg_spec.s_global_start + v * ds_glob
    sc = 1.0 + s_g * (seg_spec.end_scale - 1.0)
    sc_p = ds_glob * (seg_spec.end_scale - 1.0)
    phi = s_g * seg_spec.twist_radians
    phi_p = ds_glob * seg_spec.twist_radians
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
    seg_spec: _SweepSegmentSpec,
    v_lo: float,
    v_hi: float,
    e1_iv: IntervalVec3,
    e2_iv: IntervalVec3,
    e1p_iv: IntervalVec3,
    e2p_iv: IntervalVec3,
    e1pp_iv: IntervalVec3 | None,
    e2pp_iv: IntervalVec3 | None,
    /,
) -> tuple[
    IntervalVec3,
    IntervalVec3,
    IntervalVec3,
    IntervalVec3,
    IntervalVec3 | None,
    IntervalVec3 | None,
]:
    ds_glob = seg_spec.ds_global
    sg_iv = siv_add(
        (seg_spec.s_global_start, seg_spec.s_global_start),
        siv_mul((v_lo, v_hi), (ds_glob, ds_glob)),
    )
    scale_delta = seg_spec.end_scale - 1.0
    sc_iv = siv_add((1.0, 1.0), siv_mul(sg_iv, (scale_delta, scale_delta)))
    sc_p_iv = siv_mul((ds_glob, ds_glob), (scale_delta, scale_delta))
    phi_iv = siv_mul(sg_iv, (seg_spec.twist_radians, seg_spec.twist_radians))
    phi_p_iv = siv_mul(
        (ds_glob, ds_glob), (seg_spec.twist_radians, seg_spec.twist_radians)
    )
    sp_iv, cp_iv = _iv_sin_cos(phi_iv)
    neg_sp = (-sp_iv[1], -sp_iv[0])
    neg_phi_p = (-phi_p_iv[1], -phi_p_iv[0])

    r1 = iv_vec3_add(iv_vec3_scale(cp_iv, e1_iv), iv_vec3_scale(sp_iv, e2_iv))
    r2 = iv_vec3_add(iv_vec3_scale(neg_sp, e1_iv), iv_vec3_scale(cp_iv, e2_iv))
    r1_p = iv_vec3_add(
        iv_vec3_scale(phi_p_iv, r2),
        iv_vec3_add(iv_vec3_scale(cp_iv, e1p_iv), iv_vec3_scale(sp_iv, e2p_iv)),
    )
    r2_p = iv_vec3_add(
        iv_vec3_scale(neg_phi_p, r1),
        iv_vec3_add(iv_vec3_scale(neg_sp, e1p_iv), iv_vec3_scale(cp_iv, e2p_iv)),
    )
    out1 = iv_vec3_scale(sc_iv, r1)
    out2 = iv_vec3_scale(sc_iv, r2)
    out1_p = iv_vec3_add(iv_vec3_scale(sc_p_iv, r1), iv_vec3_scale(sc_iv, r1_p))
    out2_p = iv_vec3_add(iv_vec3_scale(sc_p_iv, r2), iv_vec3_scale(sc_iv, r2_p))
    if e1pp_iv is None or e2pp_iv is None:
        return out1, out2, out1_p, out2_p, None, None
    two_phi_p = siv_mul((2.0, 2.0), phi_p_iv)
    neg_two_phi_p = (-two_phi_p[1], -two_phi_p[0])
    phi_p2 = siv_mul(phi_p_iv, phi_p_iv)
    neg_phi_p2 = (-phi_p2[1], -phi_p2[0])
    r1_pp = iv_vec3_add(
        iv_vec3_scale(neg_phi_p2, r1),
        iv_vec3_add(
            iv_vec3_scale(
                two_phi_p,
                iv_vec3_add(iv_vec3_scale(neg_sp, e1p_iv), iv_vec3_scale(cp_iv, e2p_iv)),
            ),
            iv_vec3_add(iv_vec3_scale(cp_iv, e1pp_iv), iv_vec3_scale(sp_iv, e2pp_iv)),
        ),
    )
    r2_pp = iv_vec3_add(
        iv_vec3_scale(neg_phi_p2, r2),
        iv_vec3_add(
            iv_vec3_scale(
                neg_two_phi_p,
                iv_vec3_add(iv_vec3_scale(cp_iv, e1p_iv), iv_vec3_scale(sp_iv, e2p_iv)),
            ),
            iv_vec3_add(iv_vec3_scale(neg_sp, e1pp_iv), iv_vec3_scale(cp_iv, e2pp_iv)),
        ),
    )
    two_sc_p = siv_mul((2.0, 2.0), sc_p_iv)
    out1_pp = iv_vec3_add(iv_vec3_scale(two_sc_p, r1_p), iv_vec3_scale(sc_iv, r1_pp))
    out2_pp = iv_vec3_add(iv_vec3_scale(two_sc_p, r2_p), iv_vec3_scale(sc_iv, r2_pp))
    return out1, out2, out1_p, out2_p, out1_pp, out2_pp


def _direct_frame_eval_and_enclose(
    seg_spec: _SweepSegmentSpec,
    v_bounds: tuple[float, float, float],
    spine_pt_jet: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    spine_iv_jet: tuple[IntervalVec3, IntervalVec3, IntervalVec3, IntervalVec3],
    tan_pt_jet: tuple[np.ndarray, np.ndarray],
    tan_iv_jet: tuple[IntervalVec3, IntervalVec3, IntervalVec3],
    guide_prep: _PreparedSpineEnclosure | None,
    start_frame: tuple[np.ndarray, np.ndarray],
    /,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    tuple[
        IntervalVec3,
        IntervalVec3,
        IntervalVec3,
        IntervalVec3,
        IntervalVec3 | None,
        IntervalVec3 | None,
    ]
    | None,
    str,
]:
    """Evaluate exact frame jet at v_m and sound interval enclosure over [v_lo, v_hi]."""
    v_lo, v_hi, v_m = v_bounds
    p_m, d1_m, d2_m, d3_m = spine_pt_jet
    p_iv, d1_iv, d2_iv, d3_iv = spine_iv_jet
    t_m, tp_m = tan_pt_jet
    t_iv, tp_iv, tpp_iv = tan_iv_jet
    e1_start, e2_start = start_frame
    frame_mode = seg_spec.frame_mode
    segment = seg_spec.segment

    if frame_mode == "rotation_minimizing":
        if segment.is_straight:
            z = np.zeros((3,), dtype=np.float64)
            z_iv = (z.copy(), z.copy())
            return (
                (e1_start, e2_start, z, z),
                (
                    iv_vec3_const(e1_start),
                    iv_vec3_const(e2_start),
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
            ang_iv = siv_mul((v_lo, v_hi), (dt, dt))
            s_iv, c_iv = _iv_sin_cos(ang_iv)
            one_m_c = siv_sub((1.0, 1.0), c_iv)
            b_iv = iv_vec3_const(b_vec)

            def rot_iv(
                v0: np.ndarray,
            ) -> tuple[IntervalVec3, IntervalVec3, IntervalVec3]:
                v0_iv = iv_vec3_const(v0)
                bxv = iv_vec3_const(np.cross(b_vec, v0))
                b_dot = float(binary64_dot(b_vec, v0))
                par = iv_vec3_scale(siv_mul((b_dot, b_dot), one_m_c), b_iv)
                res = iv_vec3_add(
                    iv_vec3_add(iv_vec3_scale(c_iv, v0_iv), iv_vec3_scale(s_iv, bxv)),
                    par,
                )
                dp = iv_vec3_scale((dt, dt), iv_vec3_cross(b_iv, res))
                dpp = iv_vec3_scale((dt, dt), iv_vec3_cross(b_iv, dp))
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
        fixed_direction = seg_spec.fixed_direction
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

        u_iv = iv_vec3_const(u_hat)
        u_dot_t = iv_vec3_dot(u_iv, t_iv)
        proj_iv = iv_vec3_sub(u_iv, iv_vec3_scale(u_dot_t, t_iv))
        proj_sq = iv_vec3_norm_sq(proj_iv)
        if proj_sq[0] <= 0.0:
            return (e1_m, e2_m, e1p_m, e2p_m), None, ""
        r_iv = siv_sqrt_nonneg(proj_sq)
        e2_iv = _iv_vec3_clamp_unit(_iv_vec3_div_pos(proj_iv, r_iv))
        e1_iv = _iv_vec3_clamp_unit(iv_vec3_cross(e2_iv, t_iv))
        u_dot_tp = iv_vec3_dot(u_iv, tp_iv)
        u_dot_tpp = iv_vec3_dot(u_iv, tpp_iv)
        neg_u_tp = (-u_dot_tp[1], -u_dot_tp[0])
        neg_u_t = (-u_dot_t[1], -u_dot_t[0])
        neg_u_tpp = (-u_dot_tpp[1], -u_dot_tpp[0])
        projp_iv = iv_vec3_add(
            iv_vec3_scale(neg_u_tp, t_iv), iv_vec3_scale(neg_u_t, tp_iv)
        )
        rp_iv = iv_vec3_dot(projp_iv, e2_iv)
        e2p_iv = _iv_vec3_div_pos(
            iv_vec3_sub(projp_iv, iv_vec3_scale(rp_iv, e2_iv)), r_iv
        )
        e1p_iv = iv_vec3_add(iv_vec3_cross(e2p_iv, t_iv), iv_vec3_cross(e2_iv, tp_iv))
        projpp_iv = iv_vec3_add(
            iv_vec3_add(
                iv_vec3_scale(neg_u_tpp, t_iv),
                iv_vec3_scale(siv_mul((2.0, 2.0), neg_u_tp), tp_iv),
            ),
            iv_vec3_scale(neg_u_t, tpp_iv),
        )
        rpp_iv = siv_add(
            iv_vec3_dot(projpp_iv, e2_iv), siv_mul(r_iv, iv_vec3_norm_sq(e2p_iv))
        )
        e2pp_iv = _iv_vec3_div_pos(
            iv_vec3_sub(
                iv_vec3_sub(projpp_iv, iv_vec3_scale(siv_mul((2.0, 2.0), rp_iv), e2p_iv)),
                iv_vec3_scale(rpp_iv, e2_iv),
            ),
            r_iv,
        )
        e1pp_iv = iv_vec3_add(
            iv_vec3_add(
                iv_vec3_cross(e2pp_iv, t_iv),
                iv_vec3_scale((2.0, 2.0), iv_vec3_cross(e2p_iv, tp_iv)),
            ),
            iv_vec3_cross(e2_iv, tpp_iv),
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

        braw_iv = iv_vec3_cross(d1_iv, d2_iv)
        braw_sq = iv_vec3_norm_sq(braw_iv)
        if braw_sq[0] <= 0.0:
            return (e1_m, e2_m, e1p_m, e2p_m), None, ""
        bn_iv = siv_sqrt_nonneg(braw_sq)
        e2_iv = _iv_vec3_clamp_unit(_iv_vec3_div_pos(braw_iv, bn_iv))
        e1_iv = _iv_vec3_clamp_unit(iv_vec3_cross(e2_iv, t_iv))
        brawp_iv = iv_vec3_cross(d1_iv, d3_iv)
        e2p_iv = _iv_vec3_div_pos(
            iv_vec3_sub(brawp_iv, iv_vec3_scale(iv_vec3_dot(brawp_iv, e2_iv), e2_iv)),
            bn_iv,
        )
        e1p_iv = iv_vec3_add(iv_vec3_cross(e2p_iv, t_iv), iv_vec3_cross(e2_iv, tp_iv))
        return (e1_m, e2_m, e1p_m, e2p_m), (e1_iv, e2_iv, e1p_iv, e2p_iv, None, None), ""

    if frame_mode == "guide_normal":
        if guide_prep is None:
            return (
                None,
                None,
                "SweepFrameMode 'guide_normal' requires a guide_rail curve.",
            )
        dgs = seg_spec.guide_s1 - seg_spec.guide_s0
        gs_m = seg_spec.guide_s0 + v_m * dgs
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

        g_lo_iv = siv_add(
            (seg_spec.guide_s0, seg_spec.guide_s0), siv_mul((v_lo, v_hi), (dgs, dgs))
        )
        g_enc = guide_prep.enclose(max(0.0, g_lo_iv[0]), min(1.0, g_lo_iv[1]))
        if g_enc is None:
            return (e1_m, e2_m, e1p_m, e2p_m), None, ""
        gp_iv = g_enc[0]
        gd1_iv = iv_vec3_scale((dgs, dgs), g_enc[1])
        delta_iv = iv_vec3_sub(gp_iv, p_iv)
        deltap_iv = iv_vec3_sub(gd1_iv, d1_iv)
        d_dot_t = iv_vec3_dot(delta_iv, t_iv)
        perp_iv = iv_vec3_sub(delta_iv, iv_vec3_scale(d_dot_t, t_iv))
        perp_sq = iv_vec3_norm_sq(perp_iv)
        if perp_sq[0] <= 0.0:
            return (e1_m, e2_m, e1p_m, e2p_m), None, ""
        rn_iv = siv_sqrt_nonneg(perp_sq)
        e1_iv = _iv_vec3_clamp_unit(_iv_vec3_div_pos(perp_iv, rn_iv))
        e2_iv = _iv_vec3_clamp_unit(iv_vec3_cross(t_iv, e1_iv))
        c_t = siv_add(iv_vec3_dot(deltap_iv, t_iv), iv_vec3_dot(delta_iv, tp_iv))
        perpp_iv = iv_vec3_sub(
            iv_vec3_sub(deltap_iv, iv_vec3_scale(c_t, t_iv)),
            iv_vec3_scale(d_dot_t, tp_iv),
        )
        e1p_iv = _iv_vec3_div_pos(
            iv_vec3_sub(perpp_iv, iv_vec3_scale(iv_vec3_dot(perpp_iv, e1_iv), e1_iv)),
            rn_iv,
        )
        e2p_iv = iv_vec3_add(iv_vec3_cross(tp_iv, e1_iv), iv_vec3_cross(t_iv, e1p_iv))
        return (e1_m, e2_m, e1p_m, e2p_m), (e1_iv, e2_iv, e1p_iv, e2p_iv, None, None), ""

    raise ValueError(f"Unsupported sweep frame mode: {frame_mode!r}.")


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
    # Split intervals so twist change per tile never exceeds pi/4.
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
    seg_spec: _SweepSegmentSpec,
    prep: _PreparedSpineEnclosure,
    guide_prep: _PreparedSpineEnclosure | None,
    proxy: _SweepProxyBundle,
    tol_spec: _SweepToleranceSpec,
    *,
    e1_start: np.ndarray,
    e2_start: np.ndarray,
) -> tuple[bool, float, float, str]:
    """Sound whole-domain sweep certification for algebraic frames & straight/circular RMF."""
    cp_2d = seg_spec.profile_2d.control_points_float()
    eval_u = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    eval_pts_2d = _eval_exact_curve_samples(seg_spec.profile_2d, eval_u)
    init_tiles = _initial_v_partition(
        proxy.c_tilde.knots,
        prep,
        guide_prep,
        seg_spec.guide_s0,
        seg_spec.guide_s1,
        seg_spec.twist_turn,
    )
    pos_tol = tol_spec.pos_tol
    ang_tol = tol_spec.ang_tol
    need_angular = tol_spec.need_angular
    pinned_pos_delta = tol_spec.pinned_pos_delta
    pinned_dv_delta = tol_spec.pinned_dv_delta
    start_frame = (e1_start, e2_start)

    def eval_tile(
        v_lo: float, v_hi: float, depth: int
    ) -> tuple[float, float, float, float, bool, str]:
        """Return (pos_ub, ang_ub, pos_lb, ang_lb, must_split, fatal_err)."""
        del depth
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
            seg_spec,
            (v_lo, v_hi, v_m),
            (p_m, d1_m, d2_m, d3_m),
            (p_iv, d1_iv, d2_iv, d3_iv),
            (t_m, tp_m),
            (t_iv, tp_iv, tpp_iv),
            guide_prep,
            start_frame,
        )
        if fatal:
            return float("inf"), float("inf"), 0.0, 0.0, False, fatal
        if fr_pt is None:
            return float("inf"), float("inf"), 0.0, 0.0, True, ""
        e1_m, e2_m, e1p_m, e2p_m = fr_pt
        e1ts_m, e2ts_m, e1tsp_m, e2tsp_m = _twist_scale_point(
            seg_spec, v_m, e1_m, e2_m, e1p_m, e2p_m
        )
        ct_m, ctp_m, _ = _eval_exact_curve_jet(proxy.c_tilde, v_m, max_deriv=1)
        e1t_m, e1tp_m, _ = _eval_exact_curve_jet(proxy.e1_tilde, v_m, max_deriv=1)
        e2t_m, e2tp_m, _ = _eval_exact_curve_jet(proxy.e2_tilde, v_m, max_deriv=1)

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
                ang_lb = max(ang_lb, math.acos(cos_a))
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
        c_enc = _enclose_bspline_curve_spans(proxy.c_spans, v_lo_f, v_hi_f)
        e1_enc = _enclose_bspline_curve_spans(proxy.e1_spans, v_lo_f, v_hi_f)
        e2_enc = _enclose_bspline_curve_spans(proxy.e2_spans, v_lo_f, v_hi_f)
        if c_enc is None or e1_enc is None or e2_enc is None:
            return float("inf"), float("inf"), pos_lb, ang_lb, True, ""
        _, ctp_iv, ctpp_iv, _ = c_enc
        _, e1tp_iv, e1tpp_iv, _ = e1_enc
        _, e2tp_iv, e2tpp_iv, _ = e2_enc

        _, _, e1tsp_iv, e2tsp_iv, e1tspp_iv, e2tspp_iv = _twist_scale_interval(
            seg_spec,
            v_lo,
            v_hi,
            fr_iv[0],
            fr_iv[1],
            fr_iv[2],
            fr_iv[3],
            fr_iv[4],
            fr_iv[5],
        )
        dcp_iv = iv_vec3_sub(ctp_iv, d1_iv)
        de1p_iv = iv_vec3_sub(e1tp_iv, e1tsp_iv)
        de2p_iv = iv_vec3_sub(e2tp_iv, e2tsp_iv)
        use_order2 = e1tspp_iv is not None and e2tspp_iv is not None
        if use_order2 and e1tspp_iv is not None and e2tspp_iv is not None:
            dcpp_iv = iv_vec3_sub(ctpp_iv, d2_iv)
            de1pp_iv = iv_vec3_sub(e1tpp_iv, e1tspp_iv)
            de2pp_iv = iv_vec3_sub(e2tpp_iv, e2tspp_iv)
        else:
            dcpp_iv = de1pp_iv = de2pp_iv = None

        half2_half = siv_mul((0.5, 0.5), siv_mul((half, half), (half, half)))[1]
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
                f2_iv = iv_vec3_add(
                    dcpp_iv,
                    iv_vec3_add(
                        iv_vec3_scale(xi_iv, de1pp_iv), iv_vec3_scale(yi_iv, de2pp_iv)
                    ),
                )
                f2_hi = iv_vec3_norm_upper(f2_iv)
                p_i = siv_add(
                    siv_add((f0_nrm, f0_nrm), siv_mul((half, half), (f1_nrm, f1_nrm))),
                    siv_mul((half2_half, half2_half), (f2_hi, f2_hi)),
                )[1]
                dv_i = siv_add((f1_nrm, f1_nrm), siv_mul((half, half), (f2_hi, f2_hi)))[1]
            else:
                f1_iv = iv_vec3_add(
                    dcp_iv,
                    iv_vec3_add(
                        iv_vec3_scale(xi_iv, de1p_iv), iv_vec3_scale(yi_iv, de2p_iv)
                    ),
                )
                f1_hi = iv_vec3_norm_upper(f1_iv)
                p_i = siv_add((f0_nrm, f0_nrm), siv_mul((half, half), (f1_hi, f1_hi)))[1]
                dv_i = f1_hi
            pos_ub = max(pos_ub, p_i)
            dv_err_ub = max(dv_err_ub, dv_i)
            tv_i_iv = iv_vec3_add(
                d1_iv,
                iv_vec3_add(
                    iv_vec3_scale(xi_iv, e1tsp_iv), iv_vec3_scale(yi_iv, e2tsp_iv)
                ),
            )
            min_tv_dot_t = min(min_tv_dot_t, iv_vec3_dot(tv_i_iv, t_iv)[0])

        pos_ub = siv_add((pos_ub, pos_ub), (pinned_pos_delta, pinned_pos_delta))[1]
        dv_err_ub = siv_add((dv_err_ub, dv_err_ub), (pinned_dv_delta, pinned_dv_delta))[1]
        if not need_angular:
            ang_ub = 0.0
        elif min_tv_dot_t <= 0.0:
            ang_ub = pi
        else:
            ratio = siv_div_pos((dv_err_ub, dv_err_ub), (min_tv_dot_t, min_tv_dot_t))[1]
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
        _, _, a, b, p_ub, a_ub, depth, must_split = heap[0]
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
            f"Could not certify singularity-free {seg_spec.frame_mode} sweep frame over entire spine.",
        )
    ok = max_pos_ub <= pos_tol and (not need_angular or max_ang_ub <= ang_tol)
    return ok, max_pos_ub, max_ang_ub, ""


def _untwist_proxy_point(
    seg_spec: _SweepSegmentSpec,
    v: float,
    e1t: np.ndarray,
    e1tp: np.ndarray,
    e2t: np.ndarray,
    e2tp: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return un-scaled, un-twisted (U1, U2, U1', U2') of the spline proxy at v."""
    ds_glob = seg_spec.ds_global
    s_g = seg_spec.s_global_start + v * ds_glob
    sc = 1.0 + s_g * (seg_spec.end_scale - 1.0)
    sc_p = ds_glob * (seg_spec.end_scale - 1.0)
    phi = s_g * seg_spec.twist_radians
    phi_p = ds_glob * seg_spec.twist_radians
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
    seg_spec: _SweepSegmentSpec,
    v_lo: float,
    v_hi: float,
    e1_iv: IntervalVec3,
    e1p_iv: IntervalVec3,
    e1pp_iv: IntervalVec3,
    e2_iv: IntervalVec3,
    e2p_iv: IntervalVec3,
    e2pp_iv: IntervalVec3,
    /,
) -> tuple[
    IntervalVec3,
    IntervalVec3,
    IntervalVec3,
    IntervalVec3,
    IntervalVec3,
    IntervalVec3,
    IntervalScalar,
    IntervalScalar,
    IntervalScalar,
]:
    ds_glob = seg_spec.ds_global
    sg_iv = siv_add(
        (seg_spec.s_global_start, seg_spec.s_global_start),
        siv_mul((v_lo, v_hi), (ds_glob, ds_glob)),
    )
    scale_delta = seg_spec.end_scale - 1.0
    sc_iv = siv_add((1.0, 1.0), siv_mul(sg_iv, (scale_delta, scale_delta)))
    sc_p_iv = siv_mul((ds_glob, ds_glob), (scale_delta, scale_delta))
    phi_iv = siv_mul(sg_iv, (seg_spec.twist_radians, seg_spec.twist_radians))
    phi_p_iv = siv_mul(
        (ds_glob, ds_glob), (seg_spec.twist_radians, seg_spec.twist_radians)
    )
    sp_iv, cp_iv = _iv_sin_cos(phi_iv)
    neg_sp = (-sp_iv[1], -sp_iv[0])
    neg_phi_p = (-phi_p_iv[1], -phi_p_iv[0])
    phi_p2 = siv_mul(phi_p_iv, phi_p_iv)
    neg_phi_p2 = (-phi_p2[1], -phi_p2[0])
    two_phi_p = siv_mul((2.0, 2.0), phi_p_iv)
    neg_two_phi_p = (-two_phi_p[1], -two_phi_p[0])

    q1 = iv_vec3_add(iv_vec3_scale(cp_iv, e1_iv), iv_vec3_scale(neg_sp, e2_iv))
    q2 = iv_vec3_add(iv_vec3_scale(sp_iv, e1_iv), iv_vec3_scale(cp_iv, e2_iv))
    q1_p = iv_vec3_add(
        iv_vec3_scale(neg_phi_p, q2),
        iv_vec3_add(iv_vec3_scale(cp_iv, e1p_iv), iv_vec3_scale(neg_sp, e2p_iv)),
    )
    q2_p = iv_vec3_add(
        iv_vec3_scale(phi_p_iv, q1),
        iv_vec3_add(iv_vec3_scale(sp_iv, e1p_iv), iv_vec3_scale(cp_iv, e2p_iv)),
    )
    q1_pp = iv_vec3_add(
        iv_vec3_scale(neg_phi_p2, q1),
        iv_vec3_add(
            iv_vec3_scale(
                neg_two_phi_p,
                iv_vec3_add(iv_vec3_scale(sp_iv, e1p_iv), iv_vec3_scale(cp_iv, e2p_iv)),
            ),
            iv_vec3_add(iv_vec3_scale(cp_iv, e1pp_iv), iv_vec3_scale(neg_sp, e2pp_iv)),
        ),
    )
    q2_pp = iv_vec3_add(
        iv_vec3_scale(neg_phi_p2, q2),
        iv_vec3_add(
            iv_vec3_scale(
                two_phi_p,
                iv_vec3_add(iv_vec3_scale(cp_iv, e1p_iv), iv_vec3_scale(neg_sp, e2p_iv)),
            ),
            iv_vec3_add(iv_vec3_scale(sp_iv, e1pp_iv), iv_vec3_scale(cp_iv, e2pp_iv)),
        ),
    )
    u1 = _iv_vec3_div_pos(q1, sc_iv)
    u2 = _iv_vec3_div_pos(q2, sc_iv)
    u1_p = _iv_vec3_div_pos(iv_vec3_sub(q1_p, iv_vec3_scale(sc_p_iv, u1)), sc_iv)
    u2_p = _iv_vec3_div_pos(iv_vec3_sub(q2_p, iv_vec3_scale(sc_p_iv, u2)), sc_iv)
    two_sc_p = siv_mul((2.0, 2.0), sc_p_iv)
    u1_pp = _iv_vec3_div_pos(iv_vec3_sub(q1_pp, iv_vec3_scale(two_sc_p, u1_p)), sc_iv)
    u2_pp = _iv_vec3_div_pos(iv_vec3_sub(q2_pp, iv_vec3_scale(two_sc_p, u2_p)), sc_iv)
    return u1, u2, u1_p, u2_p, u1_pp, u2_pp, sc_iv, sc_p_iv, phi_p_iv


class _BoundedRunningSum:
    """Amortized-O(1) outward-bounded nonnegative running sum with exact refresh."""

    __slots__ = ("value", "error")

    def __init__(self) -> None:
        self.value: float = 0.0
        self.error: float = 0.0

    def add(self, term: float, /) -> None:
        mag = abs(self.value) + abs(term)
        self.value = self.value + term
        self.error = math.nextafter(
            self.error
            + math.nextafter(2.0 * _FLOAT64_EPS * mag, math.inf)
            + _FLOAT64_TINY,
            math.inf,
        )

    def sub(self, term: float, /) -> None:
        mag = abs(self.value) + abs(term)
        self.value = max(0.0, self.value - term)
        self.error = math.nextafter(
            self.error
            + math.nextafter(2.0 * _FLOAT64_EPS * mag, math.inf)
            + _FLOAT64_TINY,
            math.inf,
        )

    def maybe_refresh(self, values: Iterable[float], /) -> None:
        if self.error > 1.0e-12 * max(self.value, 1.0e-30):
            self.value = max(0.0, math.fsum(values))
            self.error = math.nextafter(
                2.0 * _FLOAT64_EPS * self.value + _FLOAT64_TINY, math.inf
            )

    @property
    def upper(self) -> float:
        return math.nextafter(self.value + self.error, math.inf)

    @property
    def lower(self) -> float:
        return max(0.0, math.nextafter(self.value - self.error, -math.inf))


def _peek_live_max(
    heap: list[tuple[float, int]], live_ids: Mapping[int, _RmfTileData], /
) -> float:
    """Return max value tracked in a negated lazy-deletion heap."""
    while heap and heap[0][1] not in live_ids:
        heapq.heappop(heap)
    return 0.0 if not heap else -heap[0][0]


def _peek_live_min(
    heap: list[tuple[float, int]], live_ids: Mapping[int, _RmfTileData], /
) -> float:
    """Return min value tracked in a lazy-deletion min-heap."""
    while heap and heap[0][1] not in live_ids:
        heapq.heappop(heap)
    return float("inf") if not heap else heap[0][0]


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

    @property
    def finite_defect(self) -> bool:
        return (
            not self.must_split
            and isfinite(self.rho1_mid_int)
            and isfinite(self.rho2_mid_int)
            and isfinite(self.rho1_gap_int)
            and isfinite(self.rho2_gap_int)
            and isfinite(self.dc_ub)
        )


def _rmf_must_split_tile(v_lo: float, v_hi: float, depth: int, /) -> _RmfTileData:
    return _RmfTileData(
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
    )


def _certify_sweep_general_rmf(
    seg_spec: _SweepSegmentSpec,
    prep: _PreparedSpineEnclosure,
    proxy: _SweepProxyBundle,
    tol_spec: _SweepToleranceSpec,
    *,
    e1_start: np.ndarray,
    e2_start: np.ndarray,
) -> tuple[bool, float, float, str]:
    """Sound whole-domain certification for general 3D RMF via skew-symmetric ODE defect."""
    cp_2d = seg_spec.profile_2d.control_points_float()
    rx_max = max(float(np.max(np.abs(cp_2d[:, 0]))), 0.0)
    ry_max = max(float(np.max(np.abs(cp_2d[:, 1]))), 0.0)
    r_prof = float(np.max(np.linalg.norm(cp_2d, axis=-1)))
    r_xy = rx_max + ry_max
    init_tiles = _initial_v_partition(
        proxy.c_tilde.knots, prep, None, 0.0, 1.0, seg_spec.twist_turn
    )
    pos_tol = tol_spec.pos_tol
    ang_tol = tol_spec.ang_tol
    need_angular = tol_spec.need_angular
    pinned_pos_delta = tol_spec.pinned_pos_delta
    pinned_dv_delta = tol_spec.pinned_dv_delta

    # Initial endpoint mismatch between exact E_k(0) and spline proxy U_k(0).
    e1t0, _, _ = _eval_exact_curve_jet(proxy.e1_tilde, 0.0, max_deriv=0)
    e2t0, _, _ = _eval_exact_curve_jet(proxy.e2_tilde, 0.0, max_deriv=0)
    z3 = np.zeros((3,), dtype=np.float64)
    u1_0, u2_0, _, _ = _untwist_proxy_point(seg_spec, 0.0, e1t0, z3, e2t0, z3)
    delta1_0 = float(np.nextafter(binary64_norm(e1_start - u1_0), np.inf))
    delta2_0 = float(np.nextafter(binary64_norm(e2_start - u2_0), np.inf))

    def eval_rmf_tile(v_lo: float, v_hi: float, depth: int) -> tuple[_RmfTileData, str]:
        v_m = 0.5 * (v_lo + v_hi)
        h = float(np.nextafter(v_hi - v_lo, np.inf))
        half = float(np.nextafter(0.5 * (v_hi - v_lo), np.inf))
        qtr_h2 = siv_mul((0.25, 0.25), siv_mul((h, h), (h, h)))[1]
        half2_half = siv_mul((0.5, 0.5), siv_mul((half, half), (half, half)))[1]

        p_m, d1_m, d2_m, d3_m = prep.eval_jet3(v_m)
        t_pt = _eval_tangent_jet_point(d1_m, d2_m, d3_m)
        if t_pt is None:
            return (
                _rmf_must_split_tile(v_lo, v_hi, depth),
                f"Spine tangent vanishes near s={v_m:.4f}.",
            )
        t_m, tp_m, _, _ = t_pt
        jet_iv = prep.enclose(v_lo, v_hi)
        if jet_iv is None:
            return _rmf_must_split_tile(v_lo, v_hi, depth), ""
        _, d1_iv, d2_iv, d3_iv = jet_iv
        t_res = _enclose_tangent_jet(d1_iv, d2_iv, d3_iv)
        if t_res is None:
            return _rmf_must_split_tile(v_lo, v_hi, depth), ""
        t_iv, tp_iv, tpp_iv, _ = t_res

        v_lo_f, v_hi_f = _float_to_fraction(v_lo), _float_to_fraction(v_hi)
        c_enc = _enclose_bspline_curve_spans(proxy.c_spans, v_lo_f, v_hi_f)
        e1_enc = _enclose_bspline_curve_spans(proxy.e1_spans, v_lo_f, v_hi_f)
        e2_enc = _enclose_bspline_curve_spans(proxy.e2_spans, v_lo_f, v_hi_f)
        if c_enc is None or e1_enc is None or e2_enc is None:
            return _rmf_must_split_tile(v_lo, v_hi, depth), ""
        _, _, ctpp_iv, _ = c_enc
        e1_iv, e1p_iv, e1pp_iv, _ = e1_enc
        e2_iv, e2p_iv, e2pp_iv, _ = e2_enc

        ct_m, ctp_m, _ = _eval_exact_curve_jet(proxy.c_tilde, v_m, max_deriv=1)
        e1t_m, e1tp_m, _ = _eval_exact_curve_jet(proxy.e1_tilde, v_m, max_deriv=1)
        e2t_m, e2tp_m, _ = _eval_exact_curve_jet(proxy.e2_tilde, v_m, max_deriv=1)

        # Spine position and velocity error via 2nd-order Taylor around v_m.
        dc_m_nrm = float(np.nextafter(binary64_norm(ct_m - p_m), np.inf))
        dcp_m_nrm = float(np.nextafter(binary64_norm(ctp_m - d1_m), np.inf))
        dcpp_hi = iv_vec3_norm_upper(iv_vec3_sub(ctpp_iv, d2_iv))
        dc_ub = siv_add(
            siv_add((dc_m_nrm, dc_m_nrm), siv_mul((half, half), (dcp_m_nrm, dcp_m_nrm))),
            siv_mul((half2_half, half2_half), (dcpp_hi, dcpp_hi)),
        )[1]
        dcp_ub = siv_add(
            (dcp_m_nrm, dcp_m_nrm), siv_mul((half, half), (dcpp_hi, dcpp_hi))
        )[1]

        # Skew-symmetric RMF ODE defect rho_k(v) = U_k'(v) - A(v) U_k(v) where A(v) X = (T.X)T' - (T'.X)T.
        u1_m, u2_m, u1p_m, u2p_m = _untwist_proxy_point(
            seg_spec, v_m, e1t_m, e1tp_m, e2t_m, e2tp_m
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
                seg_spec, v_lo, v_hi, e1_iv, e1p_iv, e1pp_iv, e2_iv, e2p_iv, e2pp_iv
            )
        )

        def apply_skew(
            a_v: IntervalVec3, b_v: IntervalVec3, x_v: IntervalVec3
        ) -> IntervalVec3:
            return iv_vec3_sub(
                iv_vec3_scale(iv_vec3_dot(a_v, x_v), b_v),
                iv_vec3_scale(iv_vec3_dot(b_v, x_v), a_v),
            )

        # rho_k'(I) = U_k''(I) - A'(I) U_k(I) - A(I) U_k'(I), where A'(I) X = (T.X)T'' - (T''.X)T.
        rho1p_iv = iv_vec3_sub(
            iv_vec3_sub(u1pp_iv, apply_skew(t_iv, tpp_iv, u1_iv)),
            apply_skew(t_iv, tp_iv, u1p_iv),
        )
        rho2p_iv = iv_vec3_sub(
            iv_vec3_sub(u2pp_iv, apply_skew(t_iv, tpp_iv, u2_iv)),
            apply_skew(t_iv, tp_iv, u2p_iv),
        )
        rho1p_hi = iv_vec3_norm_upper(rho1p_iv)
        rho2p_hi = iv_vec3_norm_upper(rho2p_iv)

        rho1_mid_int = siv_mul((h, h), (rho1_m, rho1_m))[1]
        rho2_mid_int = siv_mul((h, h), (rho2_m, rho2_m))[1]
        rho1_gap_int = siv_mul((qtr_h2, qtr_h2), (rho1p_hi, rho1p_hi))[1]
        rho2_gap_int = siv_mul((qtr_h2, qtr_h2), (rho2p_hi, rho2p_hi))[1]
        rho1_max = siv_add((rho1_m, rho1_m), siv_mul((half, half), (rho1p_hi, rho1p_hi)))[
            1
        ]
        rho2_max = siv_add((rho2_m, rho2_m), siv_mul((half, half), (rho2p_hi, rho2p_hi)))[
            1
        ]

        tp_hi = iv_vec3_norm_upper(tp_iv)
        sc_hi = max(abs(sc_iv[0]), abs(sc_iv[1]))
        sc_p_abs = max(abs(sc_p_iv[0]), abs(sc_p_iv[1]))
        phi_p_abs = max(abs(phi_p_iv[0]), abs(phi_p_iv[1]))

        # Conservative lower bound on S_v . T using spline derivatives on [v_lo, v_hi].
        min_sv_t = float("inf")
        for i in range(cp_2d.shape[0]):
            xi_iv = (float(cp_2d[i, 0]), float(cp_2d[i, 0]))
            yi_iv = (float(cp_2d[i, 1]), float(cp_2d[i, 1]))
            sv_i = iv_vec3_add(
                c_enc[1],
                iv_vec3_add(iv_vec3_scale(xi_iv, e1p_iv), iv_vec3_scale(yi_iv, e2p_iv)),
            )
            min_sv_t = min(min_sv_t, iv_vec3_dot(sv_i, t_iv)[0])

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

    def summarize(tiles: Iterable[_RmfTileData]) -> tuple[float, float, bool]:
        tile_list = list(tiles)
        d1_int = delta1_0
        d2_int = delta2_0
        for t in tile_list:
            if t.must_split:
                return float("inf"), float("inf"), True
            d1_int = siv_add(
                (d1_int, d1_int),
                siv_add(
                    (t.rho1_mid_int, t.rho1_mid_int), (t.rho1_gap_int, t.rho1_gap_int)
                ),
            )[1]
            d2_int = siv_add(
                (d2_int, d2_int),
                siv_add(
                    (t.rho2_mid_int, t.rho2_mid_int), (t.rho2_gap_int, t.rho2_gap_int)
                ),
            )[1]
        d_comb = siv_add((d1_int, d1_int), (d2_int, d2_int))[1]
        pos_ub = 0.0
        ang_ub = 0.0
        for t in tile_list:
            de_pos = siv_mul((t.sc_hi, t.sc_hi), (d_comb, d_comb))[1]
            p_t = siv_add(
                siv_add((t.dc_ub, t.dc_ub), siv_mul((r_xy, r_xy), (de_pos, de_pos))),
                (pinned_pos_delta, pinned_pos_delta),
            )[1]
            pos_ub = max(pos_ub, p_t)
            if need_angular:
                d1p = siv_add(
                    siv_mul((t.tp_hi, t.tp_hi), (d1_int, d1_int)),
                    (t.rho1_max, t.rho1_max),
                )[1]
                d2p = siv_add(
                    siv_mul((t.tp_hi, t.tp_hi), (d2_int, d2_int)),
                    (t.rho2_max, t.rho2_max),
                )[1]
                dp_comb = siv_add((d1p, d1p), (d2p, d2p))[1]
                rate = siv_add(
                    (t.sc_p_abs, t.sc_p_abs),
                    siv_mul((t.sc_hi, t.sc_hi), (t.phi_p_abs, t.phi_p_abs)),
                )[1]
                de_vel = siv_add(
                    siv_mul((rate, rate), (d_comb, d_comb)),
                    siv_mul((t.sc_hi, t.sc_hi), (dp_comb, dp_comb)),
                )[1]
                dv_err = siv_add(
                    siv_add(
                        (t.dcp_ub, t.dcp_ub), siv_mul((r_xy, r_xy), (de_vel, de_vel))
                    ),
                    (pinned_dv_delta, pinned_dv_delta),
                )[1]
                v_min = float(np.nextafter(t.min_tv_dot_t - dv_err, -np.inf))
                if v_min <= 0.0:
                    ang_ub = pi
                else:
                    ratio = siv_div_pos((dv_err, dv_err), (v_min, v_min))[1]
                    ang_ub = max(
                        ang_ub,
                        pi if ratio >= 1.0 else float(np.nextafter(asin(ratio), np.inf)),
                    )
        return pos_ub, ang_ub, False

    # O(T log T) incremental priority queue and running-sum state.
    active_tiles: dict[int, _RmfTileData] = {}
    split_heap: list[tuple[float, int]] = []
    dc_lb_heap: list[tuple[float, int]] = []
    dc_ub_heap: list[tuple[float, int]] = []
    sc_hi_heap: list[tuple[float, int]] = []
    sc_lo_heap: list[tuple[float, int]] = []
    dcp_ub_heap: list[tuple[float, int]] = []
    tp_hi_heap: list[tuple[float, int]] = []
    rho1_max_heap: list[tuple[float, int]] = []
    rho2_max_heap: list[tuple[float, int]] = []
    sc_p_abs_heap: list[tuple[float, int]] = []
    phi_p_abs_heap: list[tuple[float, int]] = []
    min_tv_heap: list[tuple[float, int]] = []

    rho1_mid_sum = _BoundedRunningSum()
    rho2_mid_sum = _BoundedRunningSum()
    rho1_gap_sum = _BoundedRunningSum()
    rho2_gap_sum = _BoundedRunningSum()
    must_split_count = 0
    nonfinite_count = 0
    next_id = 0
    prof_weight = max(1.0, r_prof)

    def register_tile(td: _RmfTileData) -> None:
        nonlocal must_split_count, nonfinite_count, next_id
        tid = next_id
        next_id += 1
        active_tiles[tid] = td
        if td.must_split:
            must_split_count += 1
            if td.depth < 12:
                heapq.heappush(split_heap, (-float("inf"), tid))
            return
        if not td.finite_defect:
            nonfinite_count += 1
        else:
            rho1_mid_sum.add(td.rho1_mid_int)
            rho2_mid_sum.add(td.rho2_mid_int)
            rho1_gap_sum.add(td.rho1_gap_int)
            rho2_gap_sum.add(td.rho2_gap_int)
        heapq.heappush(dc_lb_heap, (-td.dc_lb, tid))
        heapq.heappush(dc_ub_heap, (-td.dc_ub, tid))
        heapq.heappush(sc_hi_heap, (-td.sc_hi, tid))
        heapq.heappush(sc_lo_heap, (td.sc_hi, tid))
        if need_angular:
            heapq.heappush(dcp_ub_heap, (-td.dcp_ub, tid))
            heapq.heappush(tp_hi_heap, (-td.tp_hi, tid))
            heapq.heappush(rho1_max_heap, (-td.rho1_max, tid))
            heapq.heappush(rho2_max_heap, (-td.rho2_max, tid))
            heapq.heappush(sc_p_abs_heap, (-td.sc_p_abs, tid))
            heapq.heappush(phi_p_abs_heap, (-td.phi_p_abs, tid))
            heapq.heappush(min_tv_heap, (td.min_tv_dot_t, tid))
        if td.depth < 12:
            sc = (td.rho1_gap_int + td.rho2_gap_int) * prof_weight + td.dc_ub
            heapq.heappush(split_heap, (-sc, tid))

    def unregister_tile(tid: int) -> _RmfTileData:
        nonlocal must_split_count, nonfinite_count
        td = active_tiles.pop(tid)
        if td.must_split:
            must_split_count -= 1
        elif not td.finite_defect:
            nonfinite_count -= 1
        else:
            rho1_mid_sum.sub(td.rho1_mid_int)
            rho2_mid_sum.sub(td.rho2_mid_int)
            rho1_gap_sum.sub(td.rho1_gap_int)
            rho2_gap_sum.sub(td.rho2_gap_int)
            rho1_mid_sum.maybe_refresh(
                t.rho1_mid_int for t in active_tiles.values() if t.finite_defect
            )
            rho2_mid_sum.maybe_refresh(
                t.rho2_mid_int for t in active_tiles.values() if t.finite_defect
            )
            rho1_gap_sum.maybe_refresh(
                t.rho1_gap_int for t in active_tiles.values() if t.finite_defect
            )
            rho2_gap_sum.maybe_refresh(
                t.rho2_gap_int for t in active_tiles.values() if t.finite_defect
            )
        return td

    def fast_upper_bounds() -> tuple[float, float, float, float]:
        """Return O(log T) sound (fast_pos_ub, fast_ang_ub, nec_pos_lb, d_comb_ub)."""
        if must_split_count > 0 or nonfinite_count > 0:
            return float("inf"), float("inf"), float("inf"), float("inf")
        d1_hi = siv_add(
            (delta1_0, delta1_0),
            siv_add(
                (rho1_mid_sum.upper, rho1_mid_sum.upper),
                (rho1_gap_sum.upper, rho1_gap_sum.upper),
            ),
        )[1]
        d2_hi = siv_add(
            (delta2_0, delta2_0),
            siv_add(
                (rho2_mid_sum.upper, rho2_mid_sum.upper),
                (rho2_gap_sum.upper, rho2_gap_sum.upper),
            ),
        )[1]
        d_comb_hi = siv_add((d1_hi, d1_hi), (d2_hi, d2_hi))[1]
        d1_lo = delta1_0 + rho1_mid_sum.lower + rho1_gap_sum.lower
        d2_lo = delta2_0 + rho2_mid_sum.lower + rho2_gap_sum.lower
        d_comb_lo = d1_lo + d2_lo

        max_dc_ub = _peek_live_max(dc_ub_heap, active_tiles)
        max_sc_hi = _peek_live_max(sc_hi_heap, active_tiles)
        min_sc_hi = _peek_live_min(sc_lo_heap, active_tiles)
        de_pos_hi = siv_mul((max_sc_hi, max_sc_hi), (d_comb_hi, d_comb_hi))[1]
        fast_pos = siv_add(
            siv_add(
                (max_dc_ub, max_dc_ub), siv_mul((r_xy, r_xy), (de_pos_hi, de_pos_hi))
            ),
            (pinned_pos_delta, pinned_pos_delta),
        )[1]
        nec_pos_lb = max(
            max_dc_ub + pinned_pos_delta,
            r_xy * min_sc_hi * d_comb_lo + pinned_pos_delta,
        )
        if not need_angular:
            return fast_pos, 0.0, nec_pos_lb, d_comb_hi

        max_dcp_ub = _peek_live_max(dcp_ub_heap, active_tiles)
        max_tp_hi = _peek_live_max(tp_hi_heap, active_tiles)
        max_r1 = _peek_live_max(rho1_max_heap, active_tiles)
        max_r2 = _peek_live_max(rho2_max_heap, active_tiles)
        max_sc_p = _peek_live_max(sc_p_abs_heap, active_tiles)
        max_phi_p = _peek_live_max(phi_p_abs_heap, active_tiles)
        min_tv = _peek_live_min(min_tv_heap, active_tiles)

        d1p = siv_add(siv_mul((max_tp_hi, max_tp_hi), (d1_hi, d1_hi)), (max_r1, max_r1))[
            1
        ]
        d2p = siv_add(siv_mul((max_tp_hi, max_tp_hi), (d2_hi, d2_hi)), (max_r2, max_r2))[
            1
        ]
        dp_comb = siv_add((d1p, d1p), (d2p, d2p))[1]
        rate = siv_add(
            (max_sc_p, max_sc_p),
            siv_mul((max_sc_hi, max_sc_hi), (max_phi_p, max_phi_p)),
        )[1]
        de_vel = siv_add(
            siv_mul((rate, rate), (d_comb_hi, d_comb_hi)),
            siv_mul((max_sc_hi, max_sc_hi), (dp_comb, dp_comb)),
        )[1]
        dv_err = siv_add(
            siv_add((max_dcp_ub, max_dcp_ub), siv_mul((r_xy, r_xy), (de_vel, de_vel))),
            (pinned_dv_delta, pinned_dv_delta),
        )[1]
        v_min = float(np.nextafter(min_tv - dv_err, -np.inf))
        if v_min <= 0.0:
            fast_ang = pi
        else:
            ratio = siv_div_pos((dv_err, dv_err), (v_min, v_min))[1]
            fast_ang = pi if ratio >= 1.0 else float(np.nextafter(asin(ratio), np.inf))
        return fast_pos, fast_ang, nec_pos_lb, d_comb_hi

    for a, b in init_tiles:
        td, fatal = eval_rmf_tile(a, b, 0)
        if fatal:
            return False, float("inf"), float("inf"), fatal
        register_tile(td)

    # Adaptive priority refinement on discretization gaps up to 512 total tiles.
    max_tiles = 512
    next_exact_check = len(active_tiles)
    while len(active_tiles) < max_tiles:
        if must_split_count == 0:
            fast_pos_ub, fast_ang_ub, nec_pos_lb, _ = fast_upper_bounds()
            if fast_pos_ub <= pos_tol and (not need_angular or fast_ang_ub <= ang_tol):
                pos_ub, ang_ub, any_must = summarize(active_tiles.values())
                if (
                    not any_must
                    and pos_ub <= pos_tol
                    and (not need_angular or ang_ub <= ang_tol)
                ):
                    return True, pos_ub, ang_ub, ""
            elif nec_pos_lb <= pos_tol and len(active_tiles) >= next_exact_check:
                # Geometric backoff keeps exact cross-tile checks amortized O(T) total.
                pos_ub, ang_ub, any_must = summarize(active_tiles.values())
                if (
                    not any_must
                    and pos_ub <= pos_tol
                    and (not need_angular or ang_ub <= ang_tol)
                ):
                    return True, pos_ub, ang_ub, ""
                next_exact_check = max(
                    len(active_tiles) + 1, int(len(active_tiles) * 1.25)
                )

            # Early fail-fast when spine midpoint error or defect integral already exceeds pos_tol.
            max_dc_lb = _peek_live_max(dc_lb_heap, active_tiles)
            if max_dc_lb > pos_tol + pinned_pos_delta:
                pos_ub, ang_ub, _ = summarize(active_tiles.values())
                return False, pos_ub, ang_ub, ""
            if nonfinite_count == 0:
                mid_def_lo = rho1_mid_sum.lower + rho2_mid_sum.lower
                gap_def_hi = rho1_gap_sum.upper + rho2_gap_sum.upper
                if gap_def_hi < 0.05 * mid_def_lo and r_prof * mid_def_lo > 4.0 * pos_tol:
                    pos_ub, ang_ub, _ = summarize(active_tiles.values())
                    return False, pos_ub, ang_ub, ""

        while split_heap and split_heap[0][1] not in active_tiles:
            heapq.heappop(split_heap)
        if not split_heap:
            break
        _, worst_id = heapq.heappop(split_heap)
        t_old = unregister_tile(worst_id)
        mid = 0.5 * (t_old.v_lo + t_old.v_hi)
        t_l, f_l = eval_rmf_tile(t_old.v_lo, mid, t_old.depth + 1)
        if f_l:
            return False, float("inf"), float("inf"), f_l
        t_r, f_r = eval_rmf_tile(mid, t_old.v_hi, t_old.depth + 1)
        if f_r:
            return False, float("inf"), float("inf"), f_r
        register_tile(t_l)
        register_tile(t_r)

    pos_ub, ang_ub, any_must = summarize(active_tiles.values())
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
    seg_spec: _SweepSegmentSpec,
    prep: _PreparedSpineEnclosure,
    guide_prep: _PreparedSpineEnclosure | None,
    surf: _ExactSurface,
    proxy_curves: tuple[_ExactCurve, _ExactCurve, _ExactCurve],
    tol_spec: _SweepToleranceSpec,
    *,
    e1_start: np.ndarray,
    e2_start: np.ndarray,
) -> tuple[bool, float, float, str]:
    """Certify continuous whole-domain position and angular error of one swept segment."""
    if not prep.supported:
        return (
            False,
            float("inf"),
            float("inf"),
            "Sweep spine curve type does not provide rigorous interval enclosures.",
        )
    if seg_spec.frame_mode == "guide_normal" and (
        guide_prep is None or not guide_prep.supported
    ):
        return (
            False,
            float("inf"),
            float("inf"),
            "Sweep guide rail curve type does not provide rigorous interval enclosures.",
        )
    c_tilde, e1_tilde, e2_tilde = proxy_curves
    deltas = _pinned_proxy_deltas(surf, seg_spec.profile_2d, c_tilde, e1_tilde, e2_tilde)
    if deltas is None:
        return (
            False,
            float("inf"),
            float("inf"),
            "Sweep surface weights or parameterization are incompatible with proxy certification.",
        )
    pinned_pos_delta, pinned_dv_delta = deltas
    full_tol = _SweepToleranceSpec(
        pos_tol=tol_spec.pos_tol,
        ang_tol=tol_spec.ang_tol,
        need_angular=tol_spec.need_angular,
        pinned_pos_delta=pinned_pos_delta,
        pinned_dv_delta=pinned_dv_delta,
    )
    proxy = _SweepProxyBundle(
        c_tilde=c_tilde,
        e1_tilde=e1_tilde,
        e2_tilde=e2_tilde,
        c_spans=c_tilde.to_bspline_curve().prepare_spans().spans,
        e1_spans=e1_tilde.to_bspline_curve().prepare_spans().spans,
        e2_spans=e2_tilde.to_bspline_curve().prepare_spans().spans,
    )
    use_direct = seg_spec.frame_mode != "rotation_minimizing" or (
        seg_spec.segment.is_straight or isinstance(seg_spec.segment.curve, CircleCurve)
    )
    if use_direct:
        return _certify_sweep_direct_frame(
            seg_spec,
            prep,
            guide_prep,
            proxy,
            full_tol,
            e1_start=e1_start,
            e2_start=e2_start,
        )
    return _certify_sweep_general_rmf(
        seg_spec,
        prep,
        proxy,
        full_tol,
        e1_start=e1_start,
        e2_start=e2_start,
    )
