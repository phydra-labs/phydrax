#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""General 4-sided bilinear Coons UV reparameterization, rational fitting, and certification."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import assert_never

import jax.numpy as jnp
import numpy as np

from ...linalg import (
    AbstractLinearProblem,
    DenseLinearOperator,
    DenseLU,
    DenseSVD,
    FailurePolicy,
    IdentityLinearOperator,
    LeastSquaresProblem,
    LinearSolvePolicy,
    LinearSolveStatus,
    LinearSystem,
    prepare,
    ScaledLinearOperator,
    solve_many,
)
from ...typing import parse
from .._bernstein_interval import (
    iv_mul as _iv_mul,
    iv_sub as _iv_sub,
    iv_sum as _iv_sum,
    iv_vector_norm_upper as _iv_vector_norm_upper,
)
from ._bspline_ops import (
    bspline_basis_matrix,
    eval_curve_point_and_tangent_host,
    eval_surface_patch_host,
    extract_bezier_spans_1d as _bspline_bezier_spans_1d,
    extract_bezier_spans_2d as _bspline_bezier_spans_2d,
    greville_abscissae,
)
from ._certified_approximation import CertifiedApproximationPolicy
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExactLineCurve,
    ExtrusionSurface,
    LineCurve,
    OffsetSurface,
    PlanePatch,
    RevolutionSurface,
    RuledSurface,
    SpherePatch,
    TorusPatch,
)
from ._placed import PlacedCurve, PlacedSurface
from ._rolling_ball_certify import (
    _analytic_patch_jet_box_2d,
    _bezier_spans_jet2_box_2d,
    _bspline_subpatch_box_2d,
    _certify_bspline_jacobian_lower_bound,
    _coons_exact_bernstein_box_2d,
    _iv_bezier_clip_axis0,
    _iv_cross_vec3,
    _iv_oriented_angle_upper_vec3,
)
from ._rolling_ball_trace import (
    _count_knot_spans,
    _extract_bspline_curve_subinterval_raw,
    _insert_knot_1d,
    _surface_point_and_normal,
)
from ._untrim import UntrimRegularizationPolicy


type _PCurveChain = tuple[tuple[AbstractCurve, float, float, bool], ...]


@dataclass(frozen=True, slots=True)
class _RationalCoonsFitResult:
    """Result and linear-algebra diagnostics of rational Greville Coons fitting."""

    patch: BSplineSurfacePatch
    u_knots: np.ndarray
    u_degree: int
    v_knots: np.ndarray
    v_degree: int
    rank_u: int
    rank_v: int
    condition_number: float


@dataclass(frozen=True, slots=True)
class _CoonsCertificationResult:
    """Whole-domain certification result with reached diagnostics preserved on refusal."""

    certified: bool
    position_bound: float
    angular_bound: float
    jacobian_lower_bound: float
    expected_sign: float
    reason: str


def _cos_sin_interval(
    a: float, b: float, /
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Outward-rounded (cos, sin) interval enclosures over ``[a, b]``."""
    if b - a >= 2.0 * math.pi:
        return (-1.0, 1.0), (-1.0, 1.0)
    ca, cb = math.cos(a), math.cos(b)
    sa, sb = math.sin(a), math.sin(b)
    c_lo, c_hi = min(ca, cb), max(ca, cb)
    s_lo, s_hi = min(sa, sb), max(sa, sb)
    k_start = math.ceil(a / (0.5 * math.pi))
    k_end = math.floor(b / (0.5 * math.pi))
    for k in range(k_start, k_end + 1):
        rem = k % 4
        if rem == 0:
            c_hi = 1.0
        elif rem == 1:
            s_hi = 1.0
        elif rem == 2:
            c_lo = -1.0
        else:
            s_lo = -1.0
    return (
        max(-1.0, math.nextafter(c_lo, -math.inf)),
        min(1.0, math.nextafter(c_hi, math.inf)),
    ), (
        max(-1.0, math.nextafter(s_lo, -math.inf)),
        min(1.0, math.nextafter(s_hi, math.inf)),
    )


def _eval_pcurve_chain(
    segments: Sequence[tuple[AbstractCurve, float, float, bool]], t: float, /
) -> np.ndarray:
    """Evaluate a piecewise chain of 2D p-curves over normalized t in [0, 1]."""
    n_seg = len(segments)
    scaled = float(np.clip(t, 0.0, 1.0)) * n_seg
    idx = min(n_seg - 1, int(math.floor(scaled)))
    local = scaled - idx
    curve, a, b, rev = segments[idx]
    param = b - local * (b - a) if rev else a + local * (b - a)
    return eval_curve_point_and_tangent_host(curve, param)[0]


def _eval_pcurve_chain_with_deriv(
    segments: Sequence[tuple[AbstractCurve, float, float, bool]], t: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 2D p-curve chain value and first derivative w.r.t. normalized t in [0, 1]."""
    n_seg = len(segments)
    scaled = float(np.clip(t, 0.0, 1.0)) * n_seg
    idx = min(n_seg - 1, int(math.floor(scaled)))
    local = scaled - idx
    curve, a, b, rev = segments[idx]
    span = b - a
    param = b - local * span if rev else a + local * span
    deriv_scale = (-span if rev else span) * float(n_seg)
    pt, dpt = eval_curve_point_and_tangent_host(curve, param)
    return pt, deriv_scale * dpt


def _pcurve_chain_jet2_box_2d(
    segments: Sequence[tuple[AbstractCurve, float, float, bool]],
    t_lo: float,
    t_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 2nd-order box ``(c, dc, d2c)`` for non-rational line/B-spline chain."""
    n_seg = len(segments)
    s_lo = float(np.clip(t_lo, 0.0, 1.0)) * n_seg
    s_hi = float(np.clip(t_hi, 0.0, 1.0)) * n_seg
    i_start = min(n_seg - 1, int(math.floor(s_lo)))
    i_end = min(n_seg - 1, max(i_start, int(math.ceil(s_hi)) - 1))
    if i_end != i_start:
        return None
    c_lo = np.full((2,), np.inf, dtype=np.float64)
    c_hi = np.full((2,), -np.inf, dtype=np.float64)
    dc_lo = np.full((2,), np.inf, dtype=np.float64)
    dc_hi = np.full((2,), -np.inf, dtype=np.float64)
    d2_lo = np.full((2,), np.inf, dtype=np.float64)
    d2_hi = np.full((2,), -np.inf, dtype=np.float64)
    zero2 = np.zeros((2,), dtype=np.float64)
    loc_a = max(0.0, s_lo - i_start)
    loc_b = min(1.0, s_hi - i_start)
    if loc_b < loc_a:
        return None
    curve, a, b, rev = segments[i_start]
    span = b - a
    p_a = b - loc_b * span if rev else a + loc_a * span
    p_b = b - loc_a * span if rev else a + loc_b * span
    deriv_scale = (-span if rev else span) * float(n_seg)
    d2_scale = deriv_scale * deriv_scale
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        if isinstance(curve, LineCurve):
            orig = np.asarray(curve.origin, dtype=np.float64)
            d = np.asarray(curve.direction, dtype=np.float64)
        else:
            orig = np.asarray(curve.first, dtype=np.float64)
            d = np.asarray(curve.last, dtype=np.float64) - orig
        t_lo_v, t_hi_v = _iv_mul(p_a, p_b, d, d)
        c_lo = np.nextafter(orig + t_lo_v, -np.inf)
        c_hi = np.nextafter(orig + t_hi_v, np.inf)
        dc_lo, dc_hi = _iv_mul(deriv_scale, deriv_scale, d, d)
        return c_lo, c_hi, dc_lo, dc_hi, zero2, zero2
    if isinstance(curve, BSplineCurve):
        w = np.asarray(curve.weights, dtype=np.float64)
        if not np.allclose(w, 1.0, rtol=0.0, atol=1.0e-14):
            return None
        ctrl = np.asarray(curve.control_points, dtype=np.float64)
        kn = np.asarray(curve.knots, dtype=np.float64)
        if p_b - p_a <= 1.0e-14:
            p_lo_s = max(float(kn[curve.degree]), p_a - 1.0e-12)
            p_hi_s = min(float(kn[ctrl.shape[0]]), p_b + 1.0e-12)
        else:
            p_lo_s, p_hi_s = p_a, p_b
        sub_raw, sub_kn = _extract_bspline_curve_subinterval_raw(
            ctrl, kn, curve.degree, p_lo_s, p_hi_s, weights=w
        )
        sc = sub_raw[:, :-1]
        sh = np.concatenate((sc, np.ones((sc.shape[0], 1), dtype=np.float64)), axis=-1)
        bspans = _bspline_bezier_spans_1d(sh, sub_kn, curve.degree)
        if not bspans:
            return None
        deg = curve.degree
        for ba, bb, bh in bspans:
            bc_s = bh[:, :2]
            inv_lo = math.nextafter(1.0 / max(1.0e-15, bb - ba), -math.inf)
            inv_hi = math.nextafter(1.0 / max(1.0e-15, bb - ba), math.inf)
            c_lo = np.minimum(c_lo, np.nextafter(np.min(bc_s, axis=0), -np.inf))
            c_hi = np.maximum(c_hi, np.nextafter(np.max(bc_s, axis=0), np.inf))
            d1_lo, d1_hi = _iv_sub(bc_s[1:], bc_s[1:], bc_s[:-1], bc_s[:-1])
            sc1_lo, sc1_hi = _iv_mul(
                float(deg) * deriv_scale, float(deg) * deriv_scale, inv_lo, inv_hi
            )
            b1_lo, b1_hi = _iv_mul(sc1_lo, sc1_hi, d1_lo, d1_hi)
            dc_lo = np.minimum(dc_lo, np.min(b1_lo, axis=0))
            dc_hi = np.maximum(dc_hi, np.max(b1_hi, axis=0))
            if deg >= 2:
                dd_lo, dd_hi = _iv_sub(d1_lo[1:], d1_hi[1:], d1_lo[:-1], d1_hi[:-1])
                sc2_lo, sc2_hi = _iv_mul(
                    float(deg * (deg - 1)) * d2_scale,
                    float(deg * (deg - 1)) * d2_scale,
                    *_iv_mul(inv_lo, inv_hi, inv_lo, inv_hi),
                )
                b2_lo, b2_hi = _iv_mul(sc2_lo, sc2_hi, dd_lo, dd_hi)
                d2_lo = np.minimum(d2_lo, np.min(b2_lo, axis=0))
                d2_hi = np.maximum(d2_hi, np.max(b2_hi, axis=0))
            else:
                d2_lo = np.minimum(d2_lo, zero2)
                d2_hi = np.maximum(d2_hi, zero2)
        return c_lo, c_hi, dc_lo, dc_hi, d2_lo, d2_hi
    return None


def _elevate_bezier_1d_to_cubic(pts: np.ndarray, /) -> np.ndarray | None:
    """Elevate a 1D Bezier curve of degree 1, 2, or 3 exactly to degree 3."""
    n = pts.shape[0]
    if n == 4:
        return pts
    if n == 2:
        p0, p1 = pts[0], pts[1]
        return np.stack((p0, (2.0 * p0 + p1) / 3.0, (p0 + 2.0 * p1) / 3.0, p1), axis=0)
    if n == 3:
        p0, p1, p2 = pts[0], pts[1], pts[2]
        return np.stack((p0, (p0 + 2.0 * p1) / 3.0, (2.0 * p1 + p2) / 3.0, p2), axis=0)
    return None


def _precompute_pcurve_chain_cubic_spans(
    segments: Sequence[tuple[AbstractCurve, float, float, bool]], /
) -> list[tuple[float, float, np.ndarray]] | None:
    """Pre-extract a 2D p-curve chain into exact non-rational cubic Bezier spans on [0, 1]."""
    n_seg = len(segments)
    if n_seg == 0:
        return None
    spans: list[tuple[float, float, np.ndarray]] = []
    for idx, (curve, a, b, rev) in enumerate(segments):
        span = b - a
        if span <= 1.0e-15:
            return None
        if isinstance(curve, (LineCurve, ExactLineCurve)):
            if isinstance(curve, LineCurve):
                orig = np.asarray(curve.origin, dtype=np.float64)
                d = np.asarray(curve.direction, dtype=np.float64)
            else:
                orig = np.asarray(curve.first, dtype=np.float64)
                d = np.asarray(curve.last, dtype=np.float64) - orig
            p_a = orig + a * d
            p_b = orig + b * d
            c2 = np.stack((p_b, p_a) if rev else (p_a, p_b), axis=0)
            c4 = _elevate_bezier_1d_to_cubic(c2)
            if c4 is None:
                return None
            spans.append((idx / float(n_seg), (idx + 1) / float(n_seg), c4))
        elif isinstance(curve, BSplineCurve):
            if curve.degree > 3:
                return None
            w = np.asarray(curve.weights, dtype=np.float64)
            if not np.allclose(w, 1.0, rtol=0.0, atol=1.0e-14):
                return None
            ctrl = np.asarray(curve.control_points, dtype=np.float64)
            kn = np.asarray(curve.knots, dtype=np.float64)
            sub_raw, sub_kn = _extract_bspline_curve_subinterval_raw(
                ctrl, kn, curve.degree, a, b, weights=w
            )
            sc = sub_raw[:, :-1]
            sh = np.concatenate(
                (sc, np.ones((sc.shape[0], 1), dtype=np.float64)), axis=-1
            )
            bspans = _bspline_bezier_spans_1d(sh, sub_kn, curve.degree)
            if not bspans:
                return None
            for ba, bb, bh in bspans:
                if bb - ba <= 1.0e-15:
                    continue
                c_pts = bh[:, :2]
                if rev:
                    tau0 = (idx + (b - bb) / span) / float(n_seg)
                    tau1 = (idx + (b - ba) / span) / float(n_seg)
                    c_pts = c_pts[::-1].copy()
                else:
                    tau0 = (idx + (ba - a) / span) / float(n_seg)
                    tau1 = (idx + (bb - a) / span) / float(n_seg)
                c4 = _elevate_bezier_1d_to_cubic(c_pts)
                if c4 is None:
                    return None
                spans.append((tau0, tau1, c4))
        else:
            return None
    spans.sort(key=lambda item: item[0])
    return spans


def _clip_cubic_chain_span(
    spans: Sequence[tuple[float, float, np.ndarray]], ta: float, tb: float, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip a single enclosing pre-extracted cubic Bezier span to ``[ta, tb]``."""
    for tau0, tau1, ctrl in spans:
        if ta >= tau0 - 1.0e-12 and tb <= tau1 + 1.0e-12 and tau1 - tau0 > 1.0e-15:
            a_rel = float(np.clip((ta - tau0) / (tau1 - tau0), 0.0, 1.0))
            b_rel = float(np.clip((tb - tau0) / (tau1 - tau0), a_rel, 1.0))
            return _iv_bezier_clip_axis0(ctrl, ctrl, a_rel, b_rel)
    return None


def _conic_pcurve_box_2d(
    curve: CircleCurve | EllipseCurve,
    p_a: float,
    p_b: float,
    deriv_scale: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Outward-rounded 2D box and tangent bounds for a CircleCurve or EllipseCurve."""
    center = np.asarray(curve.center, dtype=np.float64)
    e1 = np.asarray(curve.first_axis, dtype=np.float64)
    e2 = np.asarray(curve.second_axis, dtype=np.float64)
    if isinstance(curve, CircleCurve):
        r1 = float(np.asarray(curve.radius, dtype=np.float64))
        r2 = r1
    else:
        r1 = float(np.asarray(curve.first_radius, dtype=np.float64))
        r2 = float(np.asarray(curve.second_radius, dtype=np.float64))
    (c_lo, c_hi), (s_lo, s_hi) = _cos_sin_interval(p_a, p_b)
    rc_lo, rc_hi = _iv_mul(r1, r1, c_lo, c_hi)
    rs_lo, rs_hi = _iv_mul(r2, r2, s_lo, s_hi)
    t1_lo, t1_hi = _iv_mul(rc_lo, rc_hi, e1, e1)
    t2_lo, t2_hi = _iv_mul(rs_lo, rs_hi, e2, e2)
    v_lo, v_hi = _iv_sum(
        np.stack((center, t1_lo, t2_lo), axis=0),
        np.stack((center, t1_hi, t2_hi), axis=0),
        0,
    )
    neg_rs_lo, neg_rs_hi = _iv_mul(-r1, -r1, s_lo, s_hi)
    d1_lo, d1_hi = _iv_mul(neg_rs_lo, neg_rs_hi, e1, e1)
    rc2_lo, rc2_hi = _iv_mul(r2, r2, c_lo, c_hi)
    d2_lo, d2_hi = _iv_mul(rc2_lo, rc2_hi, e2, e2)
    dp_lo, dp_hi = _iv_sum(
        np.stack((d1_lo, d2_lo), axis=0),
        np.stack((d1_hi, d2_hi), axis=0),
        0,
    )
    dv_lo, dv_hi = _iv_mul(deriv_scale, deriv_scale, dp_lo, dp_hi)
    return v_lo, v_hi, dv_lo, dv_hi


def _bspline_pcurve_box_2d(
    curve: BSplineCurve,
    p_a: float,
    p_b: float,
    deriv_scale: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 2D box and derivative bounds for a rational ``BSplineCurve``."""
    ctrl = np.asarray(curve.control_points, dtype=np.float64)
    w = np.asarray(curve.weights, dtype=np.float64)
    kn = np.asarray(curve.knots, dtype=np.float64)
    if p_b - p_a <= 1.0e-14:
        p_lo_s = max(float(kn[curve.degree]), p_a - 1.0e-12)
        p_hi_s = min(float(kn[ctrl.shape[0]]), p_b + 1.0e-12)
    else:
        p_lo_s, p_hi_s = p_a, p_b
    sub_raw, sub_kn = _extract_bspline_curve_subinterval_raw(
        ctrl, kn, curve.degree, p_lo_s, p_hi_s, weights=w
    )
    sc = sub_raw[:, :-1]
    sw = sub_raw[:, -1]
    if not np.all(sw > 0.0):
        return None
    sh = np.concatenate((sc * sw[:, None], sw[:, None]), axis=-1)
    bspans = _bspline_bezier_spans_1d(sh, sub_kn, curve.degree)
    if not bspans:
        return None
    v_lo = np.full((2,), np.inf, dtype=np.float64)
    v_hi = np.full((2,), -np.inf, dtype=np.float64)
    dv_lo = np.full((2,), np.inf, dtype=np.float64)
    dv_hi = np.full((2,), -np.inf, dtype=np.float64)
    deg = float(curve.degree)
    for ba, bb, bh in bspans:
        bw_s = bh[:, 2]
        if not np.all(bw_s > 0.0):
            return None
        bc_quot = bh[:, :2] / bw_s[:, None]
        bc_lo = np.nextafter(bc_quot, -np.inf)
        bc_hi = np.nextafter(bc_quot, np.inf)
        pt_b_lo = np.min(bc_lo, axis=0)
        pt_b_hi = np.max(bc_hi, axis=0)
        v_lo = np.minimum(v_lo, pt_b_lo)
        v_hi = np.maximum(v_hi, pt_b_hi)
        span_w = max(1.0e-15, bb - ba)
        inv_span_lo = math.nextafter(1.0 / span_w, -math.inf)
        inv_span_hi = math.nextafter(1.0 / span_w, math.inf)
        sc_lo, sc_hi = _iv_mul(deg, deg, inv_span_lo, inv_span_hi)
        hp_lo, hp_hi = _iv_mul(
            sc_lo,
            sc_hi,
            *_iv_sub(bh[1:, :2], bh[1:, :2], bh[:-1, :2], bh[:-1, :2]),
        )
        wp_lo, wp_hi = _iv_mul(
            sc_lo,
            sc_hi,
            *_iv_sub(bw_s[1:], bw_s[1:], bw_s[:-1], bw_s[:-1]),
        )
        wmin, wmax = float(np.min(bw_s)), float(np.max(bw_s))
        inv_w_lo = math.nextafter(1.0 / wmax, -math.inf)
        inv_w_hi = math.nextafter(1.0 / wmin, math.inf)
        num_lo, num_hi = _iv_sub(
            np.min(hp_lo, axis=0),
            np.max(hp_hi, axis=0),
            *_iv_mul(float(np.min(wp_lo)), float(np.max(wp_hi)), pt_b_lo, pt_b_hi),
        )
        dp_lo, dp_hi = _iv_mul(num_lo, num_hi, inv_w_lo, inv_w_hi)
        sd_lo, sd_hi = _iv_mul(deriv_scale, deriv_scale, dp_lo, dp_hi)
        dv_lo = np.minimum(dv_lo, sd_lo)
        dv_hi = np.maximum(dv_hi, sd_hi)
    return v_lo, v_hi, dv_lo, dv_hi


def _pcurve_chain_box_2d(
    segments: Sequence[tuple[AbstractCurve, float, float, bool]],
    t_lo: float,
    t_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 2D box bounds ``(c_lo, c_hi, dc_lo, dc_hi)`` on chain over ``[t_lo, t_hi]``."""
    n_seg = len(segments)
    s_lo = float(np.clip(t_lo, 0.0, 1.0)) * n_seg
    s_hi = float(np.clip(t_hi, 0.0, 1.0)) * n_seg
    i_start = min(n_seg - 1, int(math.floor(s_lo)))
    i_end = min(n_seg - 1, max(i_start, int(math.ceil(s_hi)) - 1))
    c_lo = np.full((2,), np.inf, dtype=np.float64)
    c_hi = np.full((2,), -np.inf, dtype=np.float64)
    dc_lo = np.full((2,), np.inf, dtype=np.float64)
    dc_hi = np.full((2,), -np.inf, dtype=np.float64)
    for idx in range(i_start, i_end + 1):
        loc_a = max(0.0, s_lo - idx)
        loc_b = min(1.0, s_hi - idx)
        if loc_b < loc_a:
            continue
        curve, a, b, rev = segments[idx]
        span = b - a
        p_a = b - loc_b * span if rev else a + loc_a * span
        p_b = b - loc_a * span if rev else a + loc_b * span
        deriv_scale = (-span if rev else span) * float(n_seg)
        if isinstance(curve, (LineCurve, ExactLineCurve)):
            if isinstance(curve, LineCurve):
                orig = np.asarray(curve.origin, dtype=np.float64)
                d = np.asarray(curve.direction, dtype=np.float64)
            else:
                orig = np.asarray(curve.first, dtype=np.float64)
                d = np.asarray(curve.last, dtype=np.float64) - orig
            t_lo_v, t_hi_v = _iv_mul(p_a, p_b, d, d)
            v_lo = np.nextafter(orig + t_lo_v, -np.inf)
            v_hi = np.nextafter(orig + t_hi_v, np.inf)
            dv_lo, dv_hi = _iv_mul(deriv_scale, deriv_scale, d, d)
        elif isinstance(curve, (CircleCurve, EllipseCurve)):
            v_lo, v_hi, dv_lo, dv_hi = _conic_pcurve_box_2d(curve, p_a, p_b, deriv_scale)
        elif isinstance(curve, BSplineCurve):
            bs_box = _bspline_pcurve_box_2d(curve, p_a, p_b, deriv_scale)
            if bs_box is None:
                return None
            v_lo, v_hi, dv_lo, dv_hi = bs_box
        else:
            return None
        c_lo = np.minimum(c_lo, v_lo)
        c_hi = np.maximum(c_hi, v_hi)
        dc_lo = np.minimum(dc_lo, dv_lo)
        dc_hi = np.maximum(dc_hi, dv_hi)
    return c_lo, c_hi, dc_lo, dc_hi


def _coons_phi(
    south: _PCurveChain,
    east: _PCurveChain,
    north: _PCurveChain,
    west: _PCurveChain,
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    s: float,
    t: float,
) -> np.ndarray:
    p00, p10, p01, p11 = corners
    cs = _eval_pcurve_chain(south, s)
    cn = _eval_pcurve_chain(north, s)
    cw = _eval_pcurve_chain(west, t)
    ce = _eval_pcurve_chain(east, t)
    return (
        (1.0 - t) * cs
        + t * cn
        + (1.0 - s) * cw
        + s * ce
        - (1.0 - s) * (1.0 - t) * p00
        - s * (1.0 - t) * p10
        - (1.0 - s) * t * p01
        - s * t * p11
    )


def _coons_phi_with_deriv(
    south: _PCurveChain,
    east: _PCurveChain,
    north: _PCurveChain,
    west: _PCurveChain,
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    s: float,
    t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p00, p10, p01, p11 = corners
    cs, dcs = _eval_pcurve_chain_with_deriv(south, s)
    cn, dcn = _eval_pcurve_chain_with_deriv(north, s)
    cw, dcw = _eval_pcurve_chain_with_deriv(west, t)
    ce, dce = _eval_pcurve_chain_with_deriv(east, t)
    uv = (
        (1.0 - t) * cs
        + t * cn
        + (1.0 - s) * cw
        + s * ce
        - (1.0 - s) * (1.0 - t) * p00
        - s * (1.0 - t) * p10
        - (1.0 - s) * t * p01
        - s * t * p11
    )
    phis = (
        (1.0 - t) * dcs + t * dcn + (ce - cw) - (1.0 - t) * (p10 - p00) - t * (p11 - p01)
    )
    phit = (
        (1.0 - s) * dcw + s * dce + (cn - cs) - (1.0 - s) * (p01 - p00) - s * (p11 - p10)
    )
    return uv, phis, phit


def _coons_phi_point_box(
    south: _PCurveChain,
    east: _PCurveChain,
    north: _PCurveChain,
    west: _PCurveChain,
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    s: float,
    t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 2D point enclosure for ``_coons_phi(..., s, t)``."""
    p00, p10, p01, p11 = corners
    cs = _eval_pcurve_chain(south, s)
    cn = _eval_pcurve_chain(north, s)
    cw = _eval_pcurve_chain(west, t)
    ce = _eval_pcurve_chain(east, t)
    cs_lo, cs_hi = np.nextafter(cs, -np.inf), np.nextafter(cs, np.inf)
    cn_lo, cn_hi = np.nextafter(cn, -np.inf), np.nextafter(cn, np.inf)
    cw_lo, cw_hi = np.nextafter(cw, -np.inf), np.nextafter(cw, np.inf)
    ce_lo, ce_hi = np.nextafter(ce, -np.inf), np.nextafter(ce, np.inf)
    oms_lo, oms_hi = math.nextafter(1.0 - s, -math.inf), math.nextafter(1.0 - s, math.inf)
    omt_lo, omt_hi = math.nextafter(1.0 - t, -math.inf), math.nextafter(1.0 - t, math.inf)
    a1_lo, a1_hi = _iv_mul(omt_lo, omt_hi, cs_lo, cs_hi)
    a2_lo, a2_hi = _iv_mul(t, t, cn_lo, cn_hi)
    a3_lo, a3_hi = _iv_mul(oms_lo, oms_hi, cw_lo, cw_hi)
    a4_lo, a4_hi = _iv_mul(s, s, ce_lo, ce_hi)
    b00_lo, b00_hi = _iv_mul(*_iv_mul(-oms_hi, -oms_lo, omt_lo, omt_hi), p00, p00)
    b10_lo, b10_hi = _iv_mul(*_iv_mul(-s, -s, omt_lo, omt_hi), p10, p10)
    b01_lo, b01_hi = _iv_mul(*_iv_mul(-oms_hi, -oms_lo, t, t), p01, p01)
    b11_lo, b11_hi = _iv_mul(*_iv_mul(-s, -s, t, t), p11, p11)
    return _iv_sum(
        np.stack((a1_lo, a2_lo, a3_lo, a4_lo, b00_lo, b10_lo, b01_lo, b11_lo), axis=0),
        np.stack((a1_hi, a2_hi, a3_hi, a4_hi, b00_hi, b10_hi, b01_hi, b11_hi), axis=0),
        0,
    )


def _coons_phi_first_deriv_boxes(
    s_b: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    n_b: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    w_b: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    e_b: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sa: float,
    sb: float,
    ta: float,
    tb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p00, p10, p01, p11 = corners
    cs_lo, cs_hi, dcs_lo, dcs_hi = s_b
    cn_lo, cn_hi, dcn_lo, dcn_hi = n_b
    cw_lo, cw_hi, dcw_lo, dcw_hi = w_b
    ce_lo, ce_hi, dce_lo, dce_hi = e_b
    oms_lo, oms_hi = (
        math.nextafter(1.0 - sb, -math.inf),
        math.nextafter(1.0 - sa, math.inf),
    )
    omt_lo, omt_hi = (
        math.nextafter(1.0 - tb, -math.inf),
        math.nextafter(1.0 - ta, math.inf),
    )
    d10_lo, d10_hi = _iv_sub(p10, p10, p00, p00)
    d11_01_lo, d11_01_hi = _iv_sub(p11, p11, p01, p01)
    d01_lo, d01_hi = _iv_sub(p01, p01, p00, p00)
    d11_10_lo, d11_10_hi = _iv_sub(p11, p11, p10, p10)
    t1_lo, t1_hi = _iv_mul(omt_lo, omt_hi, dcs_lo, dcs_hi)
    t2_lo, t2_hi = _iv_mul(ta, tb, dcn_lo, dcn_hi)
    t3_lo, t3_hi = _iv_sub(ce_lo, ce_hi, cw_lo, cw_hi)
    t4_lo, t4_hi = _iv_mul(-omt_hi, -omt_lo, d10_lo, d10_hi)
    t5_lo, t5_hi = _iv_mul(-tb, -ta, d11_01_lo, d11_01_hi)
    phis_lo, phis_hi = _iv_sum(
        np.stack((t1_lo, t2_lo, t3_lo, t4_lo, t5_lo), axis=0),
        np.stack((t1_hi, t2_hi, t3_hi, t4_hi, t5_hi), axis=0),
        0,
    )
    u1_lo, u1_hi = _iv_mul(oms_lo, oms_hi, dcw_lo, dcw_hi)
    u2_lo, u2_hi = _iv_mul(sa, sb, dce_lo, dce_hi)
    u3_lo, u3_hi = _iv_sub(cn_lo, cn_hi, cs_lo, cs_hi)
    u4_lo, u4_hi = _iv_mul(-oms_hi, -oms_lo, d01_lo, d01_hi)
    u5_lo, u5_hi = _iv_mul(-sb, -sa, d11_10_lo, d11_10_hi)
    phit_lo, phit_hi = _iv_sum(
        np.stack((u1_lo, u2_lo, u3_lo, u4_lo, u5_lo), axis=0),
        np.stack((u1_hi, u2_hi, u3_hi, u4_hi, u5_hi), axis=0),
        0,
    )
    return phis_lo, phis_hi, phit_lo, phit_hi


def _coons_phi_box(
    south: _PCurveChain,
    east: _PCurveChain,
    north: _PCurveChain,
    west: _PCurveChain,
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sa: float,
    sb: float,
    ta: float,
    tb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    s_b = _pcurve_chain_box_2d(south, sa, sb)
    n_b = _pcurve_chain_box_2d(north, sa, sb)
    w_b = _pcurve_chain_box_2d(west, ta, tb)
    e_b = _pcurve_chain_box_2d(east, ta, tb)
    if s_b is None or n_b is None or w_b is None or e_b is None:
        return None
    phis_lo, phis_hi, phit_lo, phit_hi = _coons_phi_first_deriv_boxes(
        s_b, n_b, w_b, e_b, corners, sa, sb, ta, tb
    )
    sm, tm = 0.5 * (sa + sb), 0.5 * (ta + tb)
    hs = math.nextafter(max(sm - sa, sb - sm), math.inf)
    ht = math.nextafter(max(tm - ta, tb - tm), math.inf)
    pm_lo, pm_hi = _coons_phi_point_box(south, east, north, west, corners, sm, tm)
    rs_lo, rs_hi = _iv_mul(-hs, hs, phis_lo, phis_hi)
    rt_lo, rt_hi = _iv_mul(-ht, ht, phit_lo, phit_hi)
    uv_lo, uv_hi = _iv_sum(
        np.stack((pm_lo, rs_lo, rt_lo), axis=0),
        np.stack((pm_hi, rs_hi, rt_hi), axis=0),
        0,
    )
    return uv_lo, uv_hi, phis_lo, phis_hi, phit_lo, phit_hi


def _coons_phi_cubic_net(
    south_cubic: list[tuple[float, float, np.ndarray]] | None,
    east_cubic: list[tuple[float, float, np.ndarray]] | None,
    north_cubic: list[tuple[float, float, np.ndarray]] | None,
    west_cubic: list[tuple[float, float, np.ndarray]] | None,
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sa: float,
    sb: float,
    ta: float,
    tb: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    if (
        south_cubic is None
        or north_cubic is None
        or west_cubic is None
        or east_cubic is None
        or sb - sa <= 1.0e-14
        or tb - ta <= 1.0e-14
    ):
        return None
    cs_c = _clip_cubic_chain_span(south_cubic, sa, sb)
    cn_c = _clip_cubic_chain_span(north_cubic, sa, sb)
    cw_c = _clip_cubic_chain_span(west_cubic, ta, tb)
    ce_c = _clip_cubic_chain_span(east_cubic, ta, tb)
    if cs_c is None or cn_c is None or cw_c is None or ce_c is None:
        return None
    p00, p10, p01, p11 = corners
    cs_lo, cs_hi = cs_c
    cn_lo, cn_hi = cn_c
    cw_lo, cw_hi = cw_c
    ce_lo, ce_hi = ce_c
    s_nodes = np.asarray(
        (sa, (2.0 * sa + sb) / 3.0, (sa + 2.0 * sb) / 3.0, sb), dtype=np.float64
    )
    t_nodes = np.asarray(
        (ta, (2.0 * ta + tb) / 3.0, (ta + 2.0 * tb) / 3.0, tb), dtype=np.float64
    )
    s_lo = np.nextafter(s_nodes, -np.inf)[:, None, None]
    s_hi = np.nextafter(s_nodes, np.inf)[:, None, None]
    s_lo[0, 0, 0], s_hi[0, 0, 0] = sa, sa
    s_lo[3, 0, 0], s_hi[3, 0, 0] = sb, sb
    oms_lo = np.nextafter(1.0 - s_hi, -np.inf)
    oms_hi = np.nextafter(1.0 - s_lo, np.inf)
    if sa == 0.0:
        oms_lo[0, 0, 0], oms_hi[0, 0, 0] = 1.0, 1.0
    if sb == 1.0:
        oms_lo[3, 0, 0], oms_hi[3, 0, 0] = 0.0, 0.0

    t_lo = np.nextafter(t_nodes, -np.inf)[None, :, None]
    t_hi = np.nextafter(t_nodes, np.inf)[None, :, None]
    t_lo[0, 0, 0], t_hi[0, 0, 0] = ta, ta
    t_lo[0, 3, 0], t_hi[0, 3, 0] = tb, tb
    omt_lo = np.nextafter(1.0 - t_hi, -np.inf)
    omt_hi = np.nextafter(1.0 - t_lo, np.inf)
    if ta == 0.0:
        omt_lo[0, 0, 0], omt_hi[0, 0, 0] = 1.0, 1.0
    if tb == 1.0:
        omt_lo[0, 3, 0], omt_hi[0, 3, 0] = 0.0, 0.0

    sn1_lo, sn1_hi = _iv_mul(omt_lo, omt_hi, cs_lo[:, None, :], cs_hi[:, None, :])
    sn2_lo, sn2_hi = _iv_mul(t_lo, t_hi, cn_lo[:, None, :], cn_hi[:, None, :])
    lw1_lo, lw1_hi = _iv_mul(omt_lo[0], omt_hi[0], p00[None, :], p00[None, :])
    lw2_lo, lw2_hi = _iv_mul(t_lo[0], t_hi[0], p01[None, :], p01[None, :])
    lw_lo, lw_hi = _iv_sum(
        np.stack((lw1_lo, lw2_lo), axis=0), np.stack((lw1_hi, lw2_hi), axis=0), 0
    )
    rw_lo, rw_hi = _iv_sub(cw_lo, cw_hi, lw_lo, lw_hi)
    le1_lo, le1_hi = _iv_mul(omt_lo[0], omt_hi[0], p10[None, :], p10[None, :])
    le2_lo, le2_hi = _iv_mul(t_lo[0], t_hi[0], p11[None, :], p11[None, :])
    le_lo, le_hi = _iv_sum(
        np.stack((le1_lo, le2_lo), axis=0), np.stack((le1_hi, le2_hi), axis=0), 0
    )
    re_lo, re_hi = _iv_sub(ce_lo, ce_hi, le_lo, le_hi)
    w_term_lo, w_term_hi = _iv_mul(oms_lo, oms_hi, rw_lo[None, :, :], rw_hi[None, :, :])
    e_term_lo, e_term_hi = _iv_mul(s_lo, s_hi, re_lo[None, :, :], re_hi[None, :, :])
    return _iv_sum(
        np.stack((sn1_lo, sn2_lo, w_term_lo, e_term_lo), axis=0),
        np.stack((sn1_hi, sn2_hi, w_term_hi, e_term_hi), axis=0),
        0,
    )


type _Jet2Box = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]


def _coons_phi_jet2_from_cubic_net(
    net: tuple[np.ndarray, np.ndarray],
    sa: float,
    sb: float,
    ta: float,
    tb: float,
    /,
) -> _Jet2Box:
    phi_lo, phi_hi = net
    uv_lo = np.min(phi_lo, axis=(0, 1))
    uv_hi = np.max(phi_hi, axis=(0, 1))
    inv_s_lo = math.nextafter(1.0 / (sb - sa), -math.inf)
    inv_s_hi = math.nextafter(1.0 / (sb - sa), math.inf)
    inv_t_lo = math.nextafter(1.0 / (tb - ta), -math.inf)
    inv_t_hi = math.nextafter(1.0 / (tb - ta), math.inf)
    ds_c_lo, ds_c_hi = _iv_sub(phi_lo[1:], phi_hi[1:], phi_lo[:-1], phi_hi[:-1])
    dt_c_lo, dt_c_hi = _iv_sub(
        phi_lo[:, 1:], phi_hi[:, 1:], phi_lo[:, :-1], phi_hi[:, :-1]
    )
    ps_lo, ps_hi = _iv_mul(*_iv_mul(3.0, 3.0, inv_s_lo, inv_s_hi), ds_c_lo, ds_c_hi)
    pt_lo, pt_hi = _iv_mul(*_iv_mul(3.0, 3.0, inv_t_lo, inv_t_hi), dt_c_lo, dt_c_hi)
    dss_c_lo, dss_c_hi = _iv_sub(ds_c_lo[1:], ds_c_hi[1:], ds_c_lo[:-1], ds_c_hi[:-1])
    dst_c_lo, dst_c_hi = _iv_sub(
        ds_c_lo[:, 1:], ds_c_hi[:, 1:], ds_c_lo[:, :-1], ds_c_hi[:, :-1]
    )
    dtt_c_lo, dtt_c_hi = _iv_sub(
        dt_c_lo[:, 1:], dt_c_hi[:, 1:], dt_c_lo[:, :-1], dt_c_hi[:, :-1]
    )
    pss_lo, pss_hi = _iv_mul(
        *_iv_mul(6.0, 6.0, *_iv_mul(inv_s_lo, inv_s_hi, inv_s_lo, inv_s_hi)),
        dss_c_lo,
        dss_c_hi,
    )
    pst_lo, pst_hi = _iv_mul(
        *_iv_mul(9.0, 9.0, *_iv_mul(inv_s_lo, inv_s_hi, inv_t_lo, inv_t_hi)),
        dst_c_lo,
        dst_c_hi,
    )
    ptt_lo, ptt_hi = _iv_mul(
        *_iv_mul(6.0, 6.0, *_iv_mul(inv_t_lo, inv_t_hi, inv_t_lo, inv_t_hi)),
        dtt_c_lo,
        dtt_c_hi,
    )
    return (
        uv_lo,
        uv_hi,
        np.min(ps_lo, axis=(0, 1)),
        np.max(ps_hi, axis=(0, 1)),
        np.min(pt_lo, axis=(0, 1)),
        np.max(pt_hi, axis=(0, 1)),
        np.min(pss_lo, axis=(0, 1)),
        np.max(pss_hi, axis=(0, 1)),
        np.min(pst_lo, axis=(0, 1)),
        np.max(pst_hi, axis=(0, 1)),
        np.min(ptt_lo, axis=(0, 1)),
        np.max(ptt_hi, axis=(0, 1)),
    )


def _coons_phi_jet2_box(
    south: _PCurveChain,
    east: _PCurveChain,
    north: _PCurveChain,
    west: _PCurveChain,
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sa: float,
    sb: float,
    ta: float,
    tb: float,
    net: tuple[np.ndarray, np.ndarray] | None,
) -> _Jet2Box | None:
    if net is not None:
        return _coons_phi_jet2_from_cubic_net(net, sa, sb, ta, tb)

    s_b = _pcurve_chain_jet2_box_2d(south, sa, sb)
    n_b = _pcurve_chain_jet2_box_2d(north, sa, sb)
    w_b = _pcurve_chain_jet2_box_2d(west, ta, tb)
    e_b = _pcurve_chain_jet2_box_2d(east, ta, tb)
    if s_b is None or n_b is None or w_b is None or e_b is None:
        return None
    p00, p10, p01, p11 = corners
    phis_lo, phis_hi, phit_lo, phit_hi = _coons_phi_first_deriv_boxes(
        s_b[:4], n_b[:4], w_b[:4], e_b[:4], corners, sa, sb, ta, tb
    )
    oms_lo, oms_hi = (
        math.nextafter(1.0 - sb, -math.inf),
        math.nextafter(1.0 - sa, math.inf),
    )
    omt_lo, omt_hi = (
        math.nextafter(1.0 - tb, -math.inf),
        math.nextafter(1.0 - ta, math.inf),
    )
    ss1_lo, ss1_hi = _iv_mul(omt_lo, omt_hi, s_b[4], s_b[5])
    ss2_lo, ss2_hi = _iv_mul(ta, tb, n_b[4], n_b[5])
    phiss_lo, phiss_hi = _iv_sum(
        np.stack((ss1_lo, ss2_lo), axis=0), np.stack((ss1_hi, ss2_hi), axis=0), 0
    )
    tt1_lo, tt1_hi = _iv_mul(oms_lo, oms_hi, w_b[4], w_b[5])
    tt2_lo, tt2_hi = _iv_mul(sa, sb, e_b[4], e_b[5])
    phitt_lo, phitt_hi = _iv_sum(
        np.stack((tt1_lo, tt2_lo), axis=0), np.stack((tt1_hi, tt2_hi), axis=0), 0
    )
    st1_lo, st1_hi = _iv_sub(n_b[2], n_b[3], s_b[2], s_b[3])
    st2_lo, st2_hi = _iv_sub(e_b[2], e_b[3], w_b[2], w_b[3])
    d11_10_lo, d11_10_hi = _iv_sub(p11, p11, p10, p10)
    d01_00_lo, d01_00_hi = _iv_sub(p01, p01, p00, p00)
    twist_lo, twist_hi = _iv_sub(d11_10_lo, d11_10_hi, d01_00_lo, d01_00_hi)
    phist_lo, phist_hi = _iv_sum(
        np.stack((st1_lo, st2_lo, -twist_hi), axis=0),
        np.stack((st1_hi, st2_hi, -twist_lo), axis=0),
        0,
    )
    sm, tm = 0.5 * (sa + sb), 0.5 * (ta + tb)
    hs = math.nextafter(max(sm - sa, sb - sm), math.inf)
    ht = math.nextafter(max(tm - ta, tb - tm), math.inf)
    pm_lo, pm_hi = _coons_phi_point_box(south, east, north, west, corners, sm, tm)
    rs_lo, rs_hi = _iv_mul(-hs, hs, phis_lo, phis_hi)
    rt_lo, rt_hi = _iv_mul(-ht, ht, phit_lo, phit_hi)
    uv_lo, uv_hi = _iv_sum(
        np.stack((pm_lo, rs_lo, rt_lo), axis=0),
        np.stack((pm_hi, rs_hi, rt_hi), axis=0),
        0,
    )
    return (
        uv_lo,
        uv_hi,
        phis_lo,
        phis_hi,
        phit_lo,
        phit_hi,
        phiss_lo,
        phiss_hi,
        phist_lo,
        phist_hi,
        phitt_lo,
        phitt_hi,
    )


def _refine_cubic_to_knots(curve: BSplineCurve, target_knots: np.ndarray) -> BSplineCurve:
    kn = np.asarray(curve.knots, dtype=np.float64)
    n_c = curve.control_points.shape[0]
    lo_k, hi_k = float(kn[3]), float(kn[n_c])
    kn_norm = (kn - lo_k) / (hi_k - lo_k)
    kn_norm[:4] = 0.0
    kn_norm[-4:] = 1.0
    w_arr = np.asarray(curve.weights, dtype=np.float64)
    ctrl_w = np.concatenate(
        (
            np.asarray(curve.control_points, dtype=np.float64) * w_arr[:, None],
            w_arr[:, None],
        ),
        axis=-1,
    )
    cur_int = list(kn_norm[4:-4])
    tgt_int = list(target_knots[4:-4])
    to_insert: list[float] = []
    used = [False] * len(cur_int)
    for tk in tgt_int:
        found = False
        for idx_c, ck in enumerate(cur_int):
            if not used[idx_c] and abs(ck - tk) <= 1.0e-11:
                used[idx_c] = True
                found = True
                break
        if not found:
            to_insert.append(float(tk))
    cur_kn = kn_norm
    for tk in to_insert:
        ctrl_w, cur_kn = _insert_knot_1d(ctrl_w, cur_kn, 3, tk)
    w_out = ctrl_w[:, -1]
    p_out = ctrl_w[:, :-1] / w_out[:, None]
    return BSplineCurve(p_out, w_out, cur_kn, 3)


def _coons_axis_knots_and_params(
    c_lo: BSplineCurve | None,
    c_hi: BSplineCurve | None,
    n_default: int,
    max_spans: int,
) -> tuple[np.ndarray, int, np.ndarray, BSplineCurve | None, BSplineCurve | None]:
    knot_mults: list[tuple[float, int]] = []

    def add_knots(crv: BSplineCurve) -> None:
        kn = np.asarray(crv.knots, dtype=np.float64)
        n_c = crv.control_points.shape[0]
        lo_k, hi_k = float(kn[3]), float(kn[n_c])
        kn_norm = (kn - lo_k) / (hi_k - lo_k)
        interior = kn_norm[4:-4]
        idx = 0
        while idx < interior.shape[0]:
            val = float(interior[idx])
            mult = 1
            while (
                idx + mult < interior.shape[0]
                and abs(float(interior[idx + mult]) - val) <= 1.0e-11
            ):
                mult += 1
            merged = False
            for m_i, (ev, em) in enumerate(knot_mults):
                if abs(ev - val) <= 1.0e-11:
                    knot_mults[m_i] = (ev, max(em, mult))
                    merged = True
                    break
            if not merged and 1.0e-11 < val < 1.0 - 1.0e-11:
                knot_mults.append((val, min(3, mult)))
            idx += mult

    if c_lo is not None and c_lo.degree == 3:
        add_knots(c_lo)
    if c_hi is not None and c_hi.degree == 3:
        add_knots(c_hi)
    knot_mults.sort(key=lambda pair: pair[0])
    interior_list = [val for val, mult in knot_mults for _ in range(mult)]
    capped_default = min(n_default, max_spans + 3)
    while len(interior_list) + 4 < capped_default:
        breaks = [0.0] + sorted(set(interior_list)) + [1.0]
        widest_i = max(range(len(breaks) - 1), key=lambda k: breaks[k + 1] - breaks[k])
        mid = 0.5 * (breaks[widest_i] + breaks[widest_i + 1])
        interior_list.append(mid)
        interior_list.sort()
    kn_merged = np.asarray(
        [0.0, 0.0, 0.0, 0.0] + interior_list + [1.0, 1.0, 1.0, 1.0], dtype=np.float64
    )
    n_c = kn_merged.shape[0] - 4
    grev = np.asarray(
        [float(np.mean(kn_merged[j + 1 : j + 4])) for j in range(n_c)], dtype=np.float64
    )
    grev[0] = 0.0
    grev[-1] = 1.0
    r_lo = (
        _refine_cubic_to_knots(c_lo, kn_merged)
        if (c_lo is not None and c_lo.degree == 3)
        else None
    )
    r_hi = (
        _refine_cubic_to_knots(c_hi, kn_merged)
        if (c_hi is not None and c_hi.degree == 3)
        else None
    )
    return kn_merged, 3, grev, r_lo, r_hi


def _eval_coons_uv_grid(
    side_chains_2d: tuple[_PCurveChain, _PCurveChain, _PCurveChain, _PCurveChain],
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    s_params: np.ndarray,
    t_params: np.ndarray,
    /,
) -> np.ndarray:
    """Evaluate bilinear Coons UV map ``Phi(s_i, t_j)`` on tensor grid ``(ns, nt, 2)``."""
    south, east, north, west = side_chains_2d
    p00, p10, p01, p11 = corners
    cs_arr = np.stack([_eval_pcurve_chain(south, float(s)) for s in s_params], axis=0)
    cn_arr = np.stack([_eval_pcurve_chain(north, float(s)) for s in s_params], axis=0)
    cw_arr = np.stack([_eval_pcurve_chain(west, float(t)) for t in t_params], axis=0)
    ce_arr = np.stack([_eval_pcurve_chain(east, float(t)) for t in t_params], axis=0)
    sv = s_params[:, None, None]
    tv = t_params[None, :, None]
    return (
        (1.0 - tv) * cs_arr[:, None, :]
        + tv * cn_arr[:, None, :]
        + (1.0 - sv) * cw_arr[None, :, :]
        + sv * ce_arr[None, :, :]
        - (1.0 - sv) * (1.0 - tv) * p00
        - sv * (1.0 - tv) * p10
        - (1.0 - sv) * tv * p01
        - sv * tv * p11
    )


def _solve_dense_lu_many(matrix: np.ndarray, rhs: np.ndarray, /) -> np.ndarray | None:
    """Solve square dense linear system via native ``DenseLU`` with explicit status check."""
    if not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(rhs))):
        return None
    op = DenseLinearOperator(jnp.asarray(matrix, dtype=jnp.float64))
    policy = LinearSolvePolicy(DenseLU(), failure=FailurePolicy("status"))
    prepared = prepare(LinearSystem(op), policy)
    result = solve_many(prepared, jnp.asarray(rhs, dtype=jnp.float64))
    status_vals = np.asarray(result.status)
    if not bool(np.all(status_vals == int(LinearSolveStatus.SUCCESS))):
        return None
    sol = np.asarray(result.value, dtype=np.float64)
    if sol.shape != rhs.shape or not np.all(np.isfinite(sol)):
        return None
    return sol


def _apply_unit_weight_boundary_overrides(
    ctrl: np.ndarray,
    r_south: BSplineCurve | None,
    r_north: BSplineCurve | None,
    r_west: BSplineCurve | None,
    r_east: BSplineCurve | None,
    /,
) -> None:
    ns, nt = ctrl.shape[0], ctrl.shape[1]
    if (
        r_south is not None
        and r_south.control_points.shape[0] == ns
        and np.allclose(r_south.weights, 1.0)
    ):
        ctrl[:, 0, :] = np.asarray(r_south.control_points, dtype=np.float64)
    if (
        r_north is not None
        and r_north.control_points.shape[0] == ns
        and np.allclose(r_north.weights, 1.0)
    ):
        ctrl[:, -1, :] = np.asarray(r_north.control_points, dtype=np.float64)
    if (
        r_west is not None
        and r_west.control_points.shape[0] == nt
        and np.allclose(r_west.weights, 1.0)
    ):
        ctrl[0, :, :] = np.asarray(r_west.control_points, dtype=np.float64)
    if (
        r_east is not None
        and r_east.control_points.shape[0] == nt
        and np.allclose(r_east.weights, 1.0)
    ):
        ctrl[-1, :, :] = np.asarray(r_east.control_points, dtype=np.float64)


def _coons_fit_surface(
    source_patch: AbstractSurfacePatch,
    side_chains_2d: tuple[_PCurveChain, _PCurveChain, _PCurveChain, _PCurveChain],
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    side_curves_3d: tuple[
        BSplineCurve | None,
        BSplineCurve | None,
        BSplineCurve | None,
        BSplineCurve | None,
    ],
    policy: CertifiedApproximationPolicy,
) -> tuple[BSplineSurfacePatch, np.ndarray, int, np.ndarray, int] | None:
    """Bit-compatible cubic non-rational Coons Greville fit for rolling-ball fillets."""
    s_knots, s_deg, s_params, r_south, r_north = _coons_axis_knots_and_params(
        side_curves_3d[0], side_curves_3d[2], 13, policy.max_spans
    )
    t_knots, t_deg, t_params, r_west, r_east = _coons_axis_knots_and_params(
        side_curves_3d[3], side_curves_3d[1], 13, policy.max_spans
    )
    if (
        _count_knot_spans(s_knots, s_deg) > policy.max_spans
        or _count_knot_spans(t_knots, t_deg) > policy.max_spans
    ):
        return None
    ns, nt = s_params.shape[0], t_params.shape[0]
    mat_s = bspline_basis_matrix(s_knots, s_deg, ns, s_params)
    mat_t = bspline_basis_matrix(t_knots, t_deg, nt, t_params)
    uv_grid = _eval_coons_uv_grid(side_chains_2d, corners, s_params, t_params)
    grid = eval_surface_patch_host(source_patch, uv_grid.reshape((-1, 2))).reshape(
        (ns, nt, 3)
    )
    tmp_flat = _solve_dense_lu_many(mat_s, grid.reshape((ns, nt * 3)))
    if tmp_flat is None:
        return None
    rhs_t = np.transpose(tmp_flat.reshape((ns, nt, 3)), (1, 0, 2)).reshape((nt, ns * 3))
    ctrl_t = _solve_dense_lu_many(mat_t, rhs_t)
    if ctrl_t is None:
        return None
    ctrl = np.transpose(ctrl_t.reshape((nt, ns, 3)), (1, 0, 2)).copy()
    _apply_unit_weight_boundary_overrides(ctrl, r_south, r_north, r_west, r_east)
    fitted = BSplineSurfacePatch(
        ctrl, np.ones((ns, nt), dtype=np.float64), s_knots, t_knots, s_deg, t_deg
    )
    return fitted, s_knots, s_deg, t_knots, t_deg


def _solve_collocation_1d(
    matrix: np.ndarray,
    rhs: np.ndarray,
    /,
    *,
    regularization: UntrimRegularizationPolicy,
    tikhonov_lambda: float,
) -> tuple[np.ndarray, int, float, bool]:
    """Solve dense 1D collocation via ``phydrax.linalg`` and report rank/condition."""
    parsed_reg = parse(regularization, UntrimRegularizationPolicy, "regularization")
    _, n_cols = matrix.shape
    num_rhs = rhs.shape[1]
    if n_cols == 0:
        return np.empty((0, num_rhs), dtype=np.float64), 0, 1.0, True
    if not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(rhs))):
        return np.zeros((n_cols, num_rhs), dtype=np.float64), 0, float("inf"), False
    op = DenseLinearOperator(jnp.asarray(matrix, dtype=jnp.float64))
    problem: AbstractLinearProblem
    match parsed_reg:
        case "tikhonov":
            if tikhonov_lambda > 0.0:
                reg_op = ScaledLinearOperator(
                    IdentityLinearOperator(op.source), math.sqrt(tikhonov_lambda)
                )
                problem = LeastSquaresProblem(op, regularizer=reg_op)
            else:
                problem = LeastSquaresProblem(op)
        case "none":
            problem = LeastSquaresProblem(op)
        case _:
            assert_never(parsed_reg)
    solve_policy = LinearSolvePolicy(DenseSVD(), failure=FailurePolicy("status"))
    prepared = prepare(problem, solve_policy)
    result = solve_many(prepared, jnp.asarray(rhs, dtype=jnp.float64))
    status_vals = np.asarray(result.status)
    ok = bool(np.all(status_vals == int(LinearSolveStatus.SUCCESS)))
    rank_arr = np.asarray(result.diagnostics.rank)
    cond_arr = np.asarray(result.diagnostics.condition_estimate)
    rank_val = int(np.min(rank_arr)) if rank_arr.size else 0
    cond_val = float(np.max(cond_arr)) if cond_arr.size else float("inf")
    sol = np.asarray(result.value, dtype=np.float64)
    if sol.shape != (n_cols, num_rhs) or not np.all(np.isfinite(sol)):
        return (
            np.zeros((n_cols, num_rhs), dtype=np.float64),
            rank_val,
            float("inf"),
            False,
        )
    match parsed_reg:
        case "none":
            if rank_val < n_cols:
                ok = False
        case "tikhonov":
            pass
        case _:
            assert_never(parsed_reg)
    return sol, rank_val, cond_val, ok


def _validate_boundary_corner_compatibility(
    p_south: np.ndarray,
    w_south: np.ndarray,
    p_north: np.ndarray,
    w_north: np.ndarray,
    p_west: np.ndarray,
    w_west: np.ndarray,
    p_east: np.ndarray,
    w_east: np.ndarray,
    /,
) -> bool:
    """Verify matching Euclidean corner positions and rational weights at all 4 corners."""
    corner_pairs = (
        (p_south[0], p_west[0], float(w_south[0]), float(w_west[0])),
        (p_south[-1], p_east[0], float(w_south[-1]), float(w_east[0])),
        (p_north[0], p_west[-1], float(w_north[0]), float(w_west[-1])),
        (p_north[-1], p_east[-1], float(w_north[-1]), float(w_east[-1])),
    )
    for pa, pb, wa, wb in corner_pairs:
        if wa <= 0.0 or wb <= 0.0:
            return False
        w_tol = 1.0e-9 * max(1.0, abs(wa), abs(wb))
        if abs(wa - wb) > w_tol:
            return False
        p_scale = max(1.0, float(np.linalg.norm(pa)), float(np.linalg.norm(pb)))
        if float(np.linalg.norm(pa - pb)) > 1.0e-9 * p_scale:
            return False
    return True


def _build_positive_weight_grid(
    w_south: np.ndarray,
    w_north: np.ndarray,
    w_west: np.ndarray,
    w_east: np.ndarray,
    s_params: np.ndarray,
    t_params: np.ndarray,
    /,
) -> np.ndarray:
    """Construct a strictly positive 2D weight grid matching all four boundary weights."""
    ns = w_south.shape[0]
    nt = w_west.shape[0]
    w_grid = np.empty((ns, nt), dtype=np.float64)
    w00 = 0.5 * (float(w_south[0]) + float(w_west[0]))
    w10 = 0.5 * (float(w_south[-1]) + float(w_east[0]))
    w01 = 0.5 * (float(w_north[0]) + float(w_west[-1]))
    w11 = 0.5 * (float(w_north[-1]) + float(w_east[-1]))
    sv = s_params[:, None]
    tv = t_params[None, :]
    coons_w = (
        (1.0 - tv) * w_south[:, None]
        + tv * w_north[:, None]
        + (1.0 - sv) * w_west[None, :]
        + sv * w_east[None, :]
        - (1.0 - sv) * (1.0 - tv) * w00
        - sv * (1.0 - tv) * w10
        - (1.0 - sv) * tv * w01
        - sv * tv * w11
    )
    if bool(np.all(np.isfinite(coons_w)) and np.all(coons_w > 1.0e-12)):
        w_grid[:, :] = coons_w
    else:
        w_grid[:, :] = 0.5 * (
            (1.0 - tv) * w_south[:, None]
            + tv * w_north[:, None]
            + (1.0 - sv) * w_west[None, :]
            + sv * w_east[None, :]
        )
    w_grid[:, 0] = w_south
    w_grid[:, -1] = w_north
    w_grid[0, :] = w_west
    w_grid[-1, :] = w_east
    return w_grid


def _solve_interior_homogeneous_controls(
    source_patch: AbstractSurfacePatch,
    side_chains_2d: tuple[_PCurveChain, _PCurveChain, _PCurveChain, _PCurveChain],
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    s_params: np.ndarray,
    t_params: np.ndarray,
    mat_s: np.ndarray,
    mat_t: np.ndarray,
    w_grid: np.ndarray,
    h_ctrl: np.ndarray,
    *,
    regularization: UntrimRegularizationPolicy,
    tikhonov_lambda: float,
) -> tuple[int, int, float, bool]:
    ns, nt = s_params.shape[0], t_params.shape[0]
    ni, nj = ns - 2, nt - 2
    if ni <= 0 or nj <= 0:
        return max(0, ni), max(0, nj), 1.0, True
    uv_grid = _eval_coons_uv_grid(side_chains_2d, corners, s_params, t_params)
    uv_int = uv_grid[1:-1, 1:-1, :].reshape((-1, 2))
    q_int = eval_surface_patch_host(source_patch, uv_int).reshape((ni, nj, 3))
    w_eval = (mat_s @ w_grid) @ mat_t.T
    h_target_int = q_int * w_eval[1:-1, 1:-1, None]

    bnd_eval = np.empty((ns, nt, 3), dtype=np.float64)
    for c_idx in range(3):
        bnd_eval[:, :, c_idx] = (mat_s @ h_ctrl[:, :, c_idx]) @ mat_t.T
    rhs_int = h_target_int - bnd_eval[1:-1, 1:-1, :]

    tmp_u, rank_u, cond_u, ok_u = _solve_collocation_1d(
        mat_s[1:-1, 1:-1],
        rhs_int.reshape((ni, nj * 3)),
        regularization=regularization,
        tikhonov_lambda=tikhonov_lambda,
    )
    if not ok_u:
        return rank_u, 0, float("inf"), False
    rhs_v = np.transpose(tmp_u.reshape((ni, nj, 3)), (1, 0, 2)).reshape((nj, ni * 3))
    sol_v, rank_v, cond_v, ok_v = _solve_collocation_1d(
        mat_t[1:-1, 1:-1],
        rhs_v,
        regularization=regularization,
        tikhonov_lambda=tikhonov_lambda,
    )
    if not ok_v:
        return rank_u, rank_v, float("inf"), False
    h_ctrl[1:-1, 1:-1, :] = np.transpose(sol_v.reshape((nj, ni, 3)), (1, 0, 2))
    return rank_u, rank_v, max(cond_u, cond_v), True


def _coons_fit_rational_surface(
    source_patch: AbstractSurfacePatch,
    side_chains_2d: tuple[_PCurveChain, _PCurveChain, _PCurveChain, _PCurveChain],
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    side_curves_3d: tuple[BSplineCurve, BSplineCurve, BSplineCurve, BSplineCurve],
    /,
    *,
    regularization: UntrimRegularizationPolicy = "tikhonov",
    tikhonov_lambda: float = 1.0e-12,
    max_spans: int = 64,
) -> _RationalCoonsFitResult | None:
    """Fit a rational B-spline surface of arbitrary unified bi-degree ``(p_u, p_v)``.

    Uses Greville abscissae collocation of homogeneous weighted control points
    ``P_h = (w * P, w)`` with fixed lifted boundary rows/columns matching the
    four unified boundary curves ``(south, east, north, west)`` identically.
    """
    parsed_reg = parse(regularization, UntrimRegularizationPolicy, "regularization")
    c_south, c_east, c_north, c_west = side_curves_3d
    u_deg = c_south.degree
    v_deg = c_west.degree
    if c_north.degree != u_deg or c_east.degree != v_deg:
        raise ValueError("Opposite boundary curves must share unified B-spline degrees.")
    u_knots = np.asarray(c_south.knots, dtype=np.float64)
    v_knots = np.asarray(c_west.knots, dtype=np.float64)
    if not np.allclose(
        u_knots, np.asarray(c_north.knots, dtype=np.float64), rtol=0.0, atol=1.0e-12
    ) or not np.allclose(
        v_knots, np.asarray(c_east.knots, dtype=np.float64), rtol=0.0, atol=1.0e-12
    ):
        raise ValueError("Opposite boundary curves must share unified knot vectors.")
    if (
        _count_knot_spans(u_knots, u_deg) > max_spans
        or _count_knot_spans(v_knots, v_deg) > max_spans
    ):
        return None
    ns = c_south.control_points.shape[0]
    nt = c_west.control_points.shape[0]
    s_params = greville_abscissae(u_knots, u_deg)
    t_params = greville_abscissae(v_knots, v_deg)
    mat_s = bspline_basis_matrix(u_knots, u_deg, ns, s_params)
    mat_t = bspline_basis_matrix(v_knots, v_deg, nt, t_params)

    p_south = np.asarray(c_south.control_points, dtype=np.float64)
    w_south = np.asarray(c_south.weights, dtype=np.float64)
    p_north = np.asarray(c_north.control_points, dtype=np.float64)
    w_north = np.asarray(c_north.weights, dtype=np.float64)
    p_west = np.asarray(c_west.control_points, dtype=np.float64)
    w_west = np.asarray(c_west.weights, dtype=np.float64)
    p_east = np.asarray(c_east.control_points, dtype=np.float64)
    w_east = np.asarray(c_east.weights, dtype=np.float64)

    if not _validate_boundary_corner_compatibility(
        p_south, w_south, p_north, w_north, p_west, w_west, p_east, w_east
    ):
        return None
    w_grid = _build_positive_weight_grid(
        w_south, w_north, w_west, w_east, s_params, t_params
    )
    h_ctrl = np.zeros((ns, nt, 3), dtype=np.float64)
    h_ctrl[:, 0, :] = p_south * w_south[:, None]
    h_ctrl[:, -1, :] = p_north * w_north[:, None]
    h_ctrl[0, :, :] = p_west * w_west[:, None]
    h_ctrl[-1, :, :] = p_east * w_east[:, None]

    rank_u, rank_v, cond_number, ok = _solve_interior_homogeneous_controls(
        source_patch,
        side_chains_2d,
        corners,
        s_params,
        t_params,
        mat_s,
        mat_t,
        w_grid,
        h_ctrl,
        regularization=parsed_reg,
        tikhonov_lambda=tikhonov_lambda,
    )
    if not ok or not (
        np.all(np.isfinite(h_ctrl))
        and np.all(np.isfinite(w_grid))
        and np.all(w_grid > 0.0)
    ):
        return None
    p_ctrl = h_ctrl / w_grid[:, :, None]
    p_ctrl[:, 0, :] = p_south
    p_ctrl[:, -1, :] = p_north
    p_ctrl[0, :, :] = p_west
    p_ctrl[-1, :, :] = p_east
    fitted = BSplineSurfacePatch(p_ctrl, w_grid, u_knots, v_knots, u_deg, v_deg)
    return _RationalCoonsFitResult(
        patch=fitted,
        u_knots=u_knots,
        u_degree=u_deg,
        v_knots=v_knots,
        v_degree=v_deg,
        rank_u=rank_u,
        rank_v=rank_v,
        condition_number=cond_number,
    )


def _torus_jet_box_2d(
    patch: TorusPatch,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Outward-rounded 3-vector box bounds ``(p, su, sv)`` for a TorusPatch."""
    c = np.asarray(patch.center, dtype=np.float64)
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    ax = np.asarray(patch.axis, dtype=np.float64)
    r_maj = float(np.asarray(patch.major_radius, dtype=np.float64))
    r_min = float(np.asarray(patch.minor_radius, dtype=np.float64))
    (cu_lo, cu_hi), (su_lo_s, su_hi_s) = _cos_sin_interval(u_lo, u_hi)
    (cv_lo, cv_hi), (sv_lo_s, sv_hi_s) = _cos_sin_interval(v_lo, v_hi)
    rm_cv_lo, rm_cv_hi = _iv_mul(r_min, r_min, cv_lo, cv_hi)
    rad_lo = math.nextafter(r_maj + float(rm_cv_lo), -math.inf)
    rad_hi = math.nextafter(r_maj + float(rm_cv_hi), math.inf)
    r1_lo, r1_hi = _iv_mul(rad_lo, rad_hi, cu_lo, cu_hi)
    r2_lo, r2_hi = _iv_mul(rad_lo, rad_hi, su_lo_s, su_hi_s)
    z_lo, z_hi = _iv_mul(r_min, r_min, sv_lo_s, sv_hi_s)
    t1_lo, t1_hi = _iv_mul(r1_lo, r1_hi, e1, e1)
    t2_lo, t2_hi = _iv_mul(r2_lo, r2_hi, e2, e2)
    t3_lo, t3_hi = _iv_mul(z_lo, z_hi, ax, ax)
    p_lo, p_hi = _iv_sum(
        np.stack((c, t1_lo, t2_lo, t3_lo), axis=0),
        np.stack((c, t1_hi, t2_hi, t3_hi), axis=0),
        0,
    )
    du1_lo, du1_hi = _iv_mul(-r2_hi, -r2_lo, e1, e1)
    du2_lo, du2_hi = _iv_mul(r1_lo, r1_hi, e2, e2)
    su_lo, su_hi = _iv_sum(
        np.stack((du1_lo, du2_lo), axis=0), np.stack((du1_hi, du2_hi), axis=0), 0
    )
    rsv_lo, rsv_hi = _iv_mul(-r_min, -r_min, sv_lo_s, sv_hi_s)
    dv1_lo, dv1_hi = _iv_mul(*_iv_mul(rsv_lo, rsv_hi, cu_lo, cu_hi), e1, e1)
    dv2_lo, dv2_hi = _iv_mul(*_iv_mul(rsv_lo, rsv_hi, su_lo_s, su_hi_s), e2, e2)
    dv3_lo, dv3_hi = _iv_mul(rm_cv_lo, rm_cv_hi, ax, ax)
    sv_lo, sv_hi = _iv_sum(
        np.stack((dv1_lo, dv2_lo, dv3_lo), axis=0),
        np.stack((dv1_hi, dv2_hi, dv3_hi), axis=0),
        0,
    )
    return p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi


def _curve_supports_order1_bounds(curve: AbstractCurve, /) -> bool:
    if isinstance(curve, PlacedCurve):
        return _curve_supports_order1_bounds(curve.definition)
    return isinstance(
        curve, (BSplineCurve, CircleCurve, EllipseCurve, ExactLineCurve, LineCurve)
    )


def _carrier_supports_order1_bounds(
    patch: AbstractSurfacePatch,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> bool:
    """Explicit carrier dispatch for order-1 ``bounding_box`` & ``derivative_bounds``."""
    if isinstance(patch, PlacedSurface):
        return _carrier_supports_order1_bounds(patch.definition, u_lo, u_hi, v_lo, v_hi)
    if isinstance(patch, OffsetSurface):
        equiv = patch.analytic_equivalent()
        return (
            False
            if equiv is None
            else _carrier_supports_order1_bounds(equiv, u_lo, u_hi, v_lo, v_hi)
        )
    if isinstance(
        patch,
        (
            PlanePatch,
            CylinderPatch,
            ConePatch,
            SpherePatch,
            TorusPatch,
            BSplineSurfacePatch,
        ),
    ):
        return True
    if isinstance(patch, ExtrusionSurface):
        return _curve_supports_order1_bounds(patch.curve) and patch.curve.is_c1_on(
            u_lo, u_hi
        )
    if isinstance(patch, RevolutionSurface):
        return isinstance(
            patch.curve, (CircleCurve, LineCurve, ExactLineCurve)
        ) and patch.curve.is_c1_on(v_lo, v_hi)
    if isinstance(patch, RuledSurface):
        box = np.asarray(((u_lo, v_lo), (u_hi, v_hi)), dtype=np.float64)
        return (
            0.0 <= v_lo
            and v_hi <= 1.0
            and _curve_supports_order1_bounds(patch.first)
            and _curve_supports_order1_bounds(patch.second)
            and patch.is_c1_on(box)
        )
    return False


def _source_patch_jet_box_2d(
    patch: AbstractSurfacePatch,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded ``(p, su, sv)`` enclosure for any supported source carrier."""
    if isinstance(patch, OffsetSurface):
        equiv = patch.analytic_equivalent()
        if equiv is None:
            return None
        return _source_patch_jet_box_2d(equiv, u_lo, u_hi, v_lo, v_hi)
    direct = _analytic_patch_jet_box_2d(patch, u_lo, u_hi, v_lo, v_hi)
    if direct is not None:
        return direct
    if isinstance(patch, TorusPatch):
        return _torus_jet_box_2d(patch, u_lo, u_hi, v_lo, v_hi)
    u_hi_s = max(u_hi, math.nextafter(u_lo, math.inf))
    v_hi_s = max(v_hi, math.nextafter(v_lo, math.inf))
    dom = patch.parameter_domain
    if dom is not None:
        if (
            u_lo < dom[0][0] - 1.0e-12
            or u_hi > dom[1][0] + 1.0e-12
            or v_lo < dom[0][1] - 1.0e-12
            or v_hi > dom[1][1] + 1.0e-12
        ):
            return None
        u_lo = max(u_lo, dom[0][0])
        u_hi_s = min(max(u_hi_s, u_lo), dom[1][0])
        if u_hi_s <= u_lo:
            u_lo = max(dom[0][0], math.nextafter(u_hi_s, -math.inf))
        v_lo = max(v_lo, dom[0][1])
        v_hi_s = min(max(v_hi_s, v_lo), dom[1][1])
        if v_hi_s <= v_lo:
            v_lo = max(dom[0][1], math.nextafter(v_hi_s, -math.inf))
        if u_hi_s <= u_lo or v_hi_s <= v_lo:
            return None
    if not _carrier_supports_order1_bounds(patch, u_lo, u_hi_s, v_lo, v_hi_s):
        return None
    box = np.asarray(((u_lo, v_lo), (u_hi_s, v_hi_s)), dtype=np.float64)
    p_box = np.asarray(patch.bounding_box(box), dtype=np.float64)
    d_lo, d_hi = patch.derivative_bounds(box, order=1)
    return (
        p_box[0],
        p_box[1],
        np.asarray(d_lo[:, 0], dtype=np.float64),
        np.asarray(d_hi[:, 0], dtype=np.float64),
        np.asarray(d_lo[:, 1], dtype=np.float64),
        np.asarray(d_hi[:, 1], dtype=np.float64),
    )


@dataclass(frozen=True, slots=True)
class _CoonsMidpointEval:
    """Midpoint differential evaluation and box geometry for 2nd-order certification."""

    p_fit: np.ndarray
    p_src: np.ndarray
    fs_m: np.ndarray
    ft_m: np.ndarray
    su_m: np.ndarray
    sv_m: np.ndarray
    phis_m: np.ndarray
    phit_m: np.ndarray
    hs: float
    ht: float
    sa: float
    sb: float
    ta: float
    tb: float
    source_orient: int
    expected_sign: float
    pos_lb: float
    ang_lb: float


def _chain2_surface_deriv(
    d1_lo: np.ndarray,
    d1_hi: np.ndarray,
    d2_lo: np.ndarray,
    d2_hi: np.ndarray,
    d12_lo: np.ndarray,
    d12_hi: np.ndarray,
    src_j2: _Jet2Box,
) -> tuple[np.ndarray, np.ndarray]:
    """Second directional chain rule ``S_uu a1 a2 + S_uv (a1 b2 + b1 a2) + S_vv b1 b2 + S_u aa + S_v bb``."""
    (
        _,
        _,
        ssu_lo,
        ssu_hi,
        ssv_lo,
        ssv_hi,
        suu_lo,
        suu_hi,
        suv_lo,
        suv_hi,
        svv_lo,
        svv_hi,
    ) = src_j2
    a1_lo, a1_hi, b1_lo, b1_hi = (
        float(d1_lo[0]),
        float(d1_hi[0]),
        float(d1_lo[1]),
        float(d1_hi[1]),
    )
    a2_lo, a2_hi, b2_lo, b2_hi = (
        float(d2_lo[0]),
        float(d2_hi[0]),
        float(d2_lo[1]),
        float(d2_hi[1]),
    )
    p1_lo, p1_hi = _iv_mul(a1_lo, a1_hi, a2_lo, a2_hi)
    p2_lo, p2_hi = _iv_mul(a1_lo, a1_hi, b2_lo, b2_hi)
    p3_lo, p3_hi = _iv_mul(b1_lo, b1_hi, a2_lo, a2_hi)
    p4_lo, p4_hi = _iv_mul(b1_lo, b1_hi, b2_lo, b2_hi)
    pm_lo = math.nextafter(p2_lo + p3_lo, -math.inf)
    pm_hi = math.nextafter(p2_hi + p3_hi, math.inf)
    q1_lo, q1_hi = _iv_mul(p1_lo, p1_hi, suu_lo, suu_hi)
    q2_lo, q2_hi = _iv_mul(pm_lo, pm_hi, suv_lo, suv_hi)
    q3_lo, q3_hi = _iv_mul(p4_lo, p4_hi, svv_lo, svv_hi)
    q4_lo, q4_hi = _iv_mul(float(d12_lo[0]), float(d12_hi[0]), ssu_lo, ssu_hi)
    q5_lo, q5_hi = _iv_mul(float(d12_lo[1]), float(d12_hi[1]), ssv_lo, ssv_hi)
    return _iv_sum(
        np.stack((q1_lo, q2_lo, q3_lo, q4_lo, q5_lo), axis=0),
        np.stack((q1_hi, q2_hi, q3_hi, q4_hi, q5_hi), axis=0),
        0,
    )


def _jet2_normal_angle_bound(
    pb2: _Jet2Box,
    fit_j2: _Jet2Box,
    src_j2: _Jet2Box,
    s_ds: tuple[np.ndarray, np.ndarray],
    ds_diff: tuple[np.ndarray, np.ndarray],
    dt_diff: tuple[np.ndarray, np.ndarray],
    source_orient: int,
    expected_sign: float,
) -> float:
    """Compute outward-rounded upper bound on oriented normal angle error over box."""
    _, _, phis_lo, phis_hi, phit_lo, phit_hi = pb2[:6]
    _, _, fsu_lo, fsu_hi, fsv_lo, fsv_hi = fit_j2[:6]
    _, _, ssu_lo, ssu_hi, ssv_lo, ssv_hi = src_j2[:6]
    det1_lo, det1_hi = _iv_mul(
        float(phis_lo[0]), float(phis_hi[0]), float(phit_lo[1]), float(phit_hi[1])
    )
    det2_lo, det2_hi = _iv_mul(
        float(phis_lo[1]), float(phis_hi[1]), float(phit_lo[0]), float(phit_hi[0])
    )
    det_lo = math.nextafter(det1_lo - det2_hi, -math.inf)
    det_hi = math.nextafter(det1_hi - det2_lo, math.inf)
    det_sign = 1.0 if det_lo > 0.0 else (-1.0 if det_hi < 0.0 else 0.0)

    nf_raw_lo, nf_raw_hi = _iv_cross_vec3(fsu_lo, fsu_hi, fsv_lo, fsv_hi)
    ang_ub = math.pi
    if det_sign != 0.0 and expected_sign == float(source_orient) * det_sign:
        dn1_lo, dn1_hi = _iv_cross_vec3(ds_diff[0], ds_diff[1], fsv_lo, fsv_hi)
        dn2_lo, dn2_hi = _iv_cross_vec3(s_ds[0], s_ds[1], dt_diff[0], dt_diff[1])
        dn_lo, dn_hi = _iv_sum(
            np.stack((dn1_lo, dn2_lo), axis=0), np.stack((dn1_hi, dn2_hi), axis=0), 0
        )
        u_dn = float(_iv_vector_norm_upper(dn_lo, dn_hi))
        l_nf_sq = 0.0
        for axis_c in range(3):
            lo_c, hi_c = float(nf_raw_lo[axis_c]), float(nf_raw_hi[axis_c])
            if lo_c > 0.0:
                l_nf_sq += math.nextafter(lo_c * lo_c, -math.inf)
            elif hi_c < 0.0:
                l_nf_sq += math.nextafter(hi_c * hi_c, -math.inf)
        l_nf = math.nextafter(math.sqrt(max(0.0, l_nf_sq)), -math.inf)
        if l_nf > 0.0 and u_dn < l_nf:
            ang_ub = math.nextafter(
                math.asin(min(1.0, math.nextafter(u_dn / l_nf, math.inf))), math.inf
            )
    if ang_ub >= math.pi:
        ns_raw_lo, ns_raw_hi = _iv_cross_vec3(ssu_lo, ssu_hi, ssv_lo, ssv_hi)
        nf_lo, nf_hi = _iv_mul(expected_sign, expected_sign, nf_raw_lo, nf_raw_hi)
        ns_lo, ns_hi = _iv_mul(
            float(source_orient), float(source_orient), ns_raw_lo, ns_raw_hi
        )
        ang_ub = _iv_oriented_angle_upper_vec3(nf_lo, nf_hi, ns_lo, ns_hi)
    return ang_ub


def _coons_box_bounds_jet2(
    pb2: _Jet2Box,
    fit_j2: _Jet2Box,
    src_j2: _Jet2Box,
    mid: _CoonsMidpointEval,
) -> tuple[float, float, float, float, bool]:
    (
        _,
        _,
        phis_lo,
        phis_hi,
        phit_lo,
        phit_hi,
        phiss_lo,
        phiss_hi,
        phist_lo,
        phist_hi,
        phitt_lo,
        phitt_hi,
    ) = pb2
    _, _, _, _, _, _, fss_lo, fss_hi, fst_lo, fst_hi, ftt_lo, ftt_hi = fit_j2
    _, _, ssu_lo, ssu_hi, ssv_lo, ssv_hi = src_j2[:6]

    c1_lo, c1_hi = _iv_mul(float(phis_lo[0]), float(phis_hi[0]), ssu_lo, ssu_hi)
    c2_lo, c2_hi = _iv_mul(float(phis_lo[1]), float(phis_hi[1]), ssv_lo, ssv_hi)
    s_ds_lo, s_ds_hi = _iv_sum(
        np.stack((c1_lo, c2_lo), axis=0), np.stack((c1_hi, c2_hi), axis=0), 0
    )
    s_ss_lo, s_ss_hi = _chain2_surface_deriv(
        phis_lo, phis_hi, phis_lo, phis_hi, phiss_lo, phiss_hi, src_j2
    )
    s_st_lo, s_st_hi = _chain2_surface_deriv(
        phis_lo, phis_hi, phit_lo, phit_hi, phist_lo, phist_hi, src_j2
    )
    s_tt_lo, s_tt_hi = _chain2_surface_deriv(
        phit_lo, phit_hi, phit_lo, phit_hi, phitt_lo, phitt_hi, src_j2
    )

    dss_lo, dss_hi = _iv_sub(fss_lo, fss_hi, s_ss_lo, s_ss_hi)
    dst_lo, dst_hi = _iv_sub(fst_lo, fst_hi, s_st_lo, s_st_hi)
    dtt_lo, dtt_hi = _iv_sub(ftt_lo, ftt_hi, s_tt_lo, s_tt_hi)

    ss_m = mid.su_m * float(mid.phis_m[0]) + mid.sv_m * float(mid.phis_m[1])
    st_m = mid.su_m * float(mid.phit_m[0]) + mid.sv_m * float(mid.phit_m[1])
    d0_m = mid.p_fit - mid.p_src
    ds_m = mid.fs_m - ss_m
    dt_m = mid.ft_m - st_m
    d0_lo, d0_hi = np.nextafter(d0_m, -np.inf), np.nextafter(d0_m, np.inf)
    dsm_lo, dsm_hi = np.nextafter(ds_m, -np.inf), np.nextafter(ds_m, np.inf)
    dtm_lo, dtm_hi = np.nextafter(dt_m, -np.inf), np.nextafter(dt_m, np.inf)

    hss_hi = math.nextafter(0.5 * mid.hs * mid.hs, math.inf)
    htt_hi = math.nextafter(0.5 * mid.ht * mid.ht, math.inf)
    hst_hi = math.nextafter(mid.hs * mid.ht, math.inf)
    l1_lo, l1_hi = _iv_mul(-mid.hs, mid.hs, dsm_lo, dsm_hi)
    l2_lo, l2_hi = _iv_mul(-mid.ht, mid.ht, dtm_lo, dtm_hi)
    r1_lo, r1_hi = _iv_mul(0.0, hss_hi, dss_lo, dss_hi)
    r2_lo, r2_hi = _iv_mul(-hst_hi, hst_hi, dst_lo, dst_hi)
    r3_lo, r3_hi = _iv_mul(0.0, htt_hi, dtt_lo, dtt_hi)
    tot_lo, tot_hi = _iv_sum(
        np.stack((d0_lo, l1_lo, l2_lo, r1_lo, r2_lo, r3_lo), axis=0),
        np.stack((d0_hi, l1_hi, l2_hi, r1_hi, r2_hi, r3_hi), axis=0),
        0,
    )
    pos_ub = float(_iv_vector_norm_upper(tot_lo, tot_hi))

    eds1_lo, eds1_hi = _iv_mul(-mid.hs, mid.hs, dss_lo, dss_hi)
    eds2_lo, eds2_hi = _iv_mul(-mid.ht, mid.ht, dst_lo, dst_hi)
    ds_lo, ds_hi = _iv_sum(
        np.stack((dsm_lo, eds1_lo, eds2_lo), axis=0),
        np.stack((dsm_hi, eds1_hi, eds2_hi), axis=0),
        0,
    )
    edt1_lo, edt1_hi = _iv_mul(-mid.hs, mid.hs, dst_lo, dst_hi)
    edt2_lo, edt2_hi = _iv_mul(-mid.ht, mid.ht, dtt_lo, dtt_hi)
    dt_lo, dt_hi = _iv_sum(
        np.stack((dtm_lo, edt1_lo, edt2_lo), axis=0),
        np.stack((dtm_hi, edt1_hi, edt2_hi), axis=0),
        0,
    )
    ang_ub = _jet2_normal_angle_bound(
        pb2,
        fit_j2,
        src_j2,
        (s_ds_lo, s_ds_hi),
        (ds_lo, ds_hi),
        (dt_lo, dt_hi),
        mid.source_orient,
        mid.expected_sign,
    )
    s_contrib = float(_iv_vector_norm_upper(eds1_lo, eds1_hi)) + float(
        _iv_vector_norm_upper(edt1_lo, edt1_hi)
    )
    t_contrib = float(_iv_vector_norm_upper(eds2_lo, eds2_hi)) + float(
        _iv_vector_norm_upper(edt2_lo, edt2_hi)
    )
    split_s = s_contrib > t_contrib or (
        s_contrib == t_contrib and (mid.sb - mid.sa) >= (mid.tb - mid.ta)
    )
    return pos_ub, ang_ub, mid.pos_lb, mid.ang_lb, split_s


@dataclass(frozen=True, slots=True)
class _CoonsCertContext:
    """Precomputed spans and side chains for whole-domain Coons certification."""

    fitted: BSplineSurfacePatch
    source_patch: AbstractSurfacePatch
    source_orient: int
    expected_sign: float
    south: _PCurveChain
    east: _PCurveChain
    north: _PCurveChain
    west: _PCurveChain
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    south_cubic: list[tuple[float, float, np.ndarray]] | None
    north_cubic: list[tuple[float, float, np.ndarray]] | None
    west_cubic: list[tuple[float, float, np.ndarray]] | None
    east_cubic: list[tuple[float, float, np.ndarray]] | None
    fitted_spans: list[tuple[float, float, float, float, np.ndarray, np.ndarray]]
    src_spans: list[tuple[float, float, float, float, np.ndarray, np.ndarray]] | None
    src_u_dom: tuple[float, float]
    src_v_dom: tuple[float, float]


def _build_cert_context(
    fitted: BSplineSurfacePatch,
    source_patch: AbstractSurfacePatch,
    source_orient: int,
    expected_sign: float,
    side_chains_2d: tuple[_PCurveChain, _PCurveChain, _PCurveChain, _PCurveChain],
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> _CoonsCertContext:
    south, east, north, west = side_chains_2d
    fitted_is_poly = bool(
        np.allclose(
            np.asarray(fitted.weights, dtype=np.float64), 1.0, rtol=0.0, atol=1.0e-14
        )
    )
    fitted_spans = _bspline_bezier_spans_2d(fitted) if fitted_is_poly else []
    src_spans: list[tuple[float, float, float, float, np.ndarray, np.ndarray]] | None = (
        None
    )
    src_u_dom = (0.0, 0.0)
    src_v_dom = (0.0, 0.0)
    if (
        fitted_is_poly
        and isinstance(source_patch, BSplineSurfacePatch)
        and np.allclose(
            np.asarray(source_patch.weights, dtype=np.float64),
            1.0,
            rtol=0.0,
            atol=1.0e-14,
        )
    ):
        src_spans = _bspline_bezier_spans_2d(source_patch)
        (su_a, sv_a), (su_b, sv_b) = source_patch.parameter_domain
        src_u_dom = (su_a, su_b)
        src_v_dom = (sv_a, sv_b)
    return _CoonsCertContext(
        fitted=fitted,
        source_patch=source_patch,
        source_orient=source_orient,
        expected_sign=expected_sign,
        south=south,
        east=east,
        north=north,
        west=west,
        corners=corners,
        south_cubic=_precompute_pcurve_chain_cubic_spans(south),
        north_cubic=_precompute_pcurve_chain_cubic_spans(north),
        west_cubic=_precompute_pcurve_chain_cubic_spans(west),
        east_cubic=_precompute_pcurve_chain_cubic_spans(east),
        fitted_spans=fitted_spans,
        src_spans=src_spans,
        src_u_dom=src_u_dom,
        src_v_dom=src_v_dom,
    )


def _eval_coons_box_bounds_first_order(
    ctx: _CoonsCertContext,
    mid: _CoonsMidpointEval,
) -> tuple[float, float, float, float, bool]:
    pb = _coons_phi_box(
        ctx.south,
        ctx.east,
        ctx.north,
        ctx.west,
        ctx.corners,
        mid.sa,
        mid.sb,
        mid.ta,
        mid.tb,
    )
    if pb is None:
        return (
            float("inf"),
            math.pi,
            mid.pos_lb,
            mid.ang_lb,
            (mid.sb - mid.sa) >= (mid.tb - mid.ta),
        )
    uv_lo, uv_hi, phis_lo, phis_hi, phit_lo, phit_hi = pb
    fit_jb = _bspline_subpatch_box_2d(ctx.fitted, mid.sa, mid.sb, mid.ta, mid.tb)
    src_jb = _source_patch_jet_box_2d(
        ctx.source_patch,
        float(uv_lo[0]),
        float(uv_hi[0]),
        float(uv_lo[1]),
        float(uv_hi[1]),
    )
    if fit_jb is None or src_jb is None:
        return (
            float("inf"),
            math.pi,
            mid.pos_lb,
            mid.ang_lb,
            (mid.sb - mid.sa) >= (mid.tb - mid.ta),
        )
    _, _, fsu_lo, fsu_hi, fsv_lo, fsv_hi = fit_jb
    _, _, ssu_lo, ssu_hi, ssv_lo, ssv_hi = src_jb

    ds1_lo, ds1_hi = _iv_mul(float(phis_lo[0]), float(phis_hi[0]), ssu_lo, ssu_hi)
    ds2_lo, ds2_hi = _iv_mul(float(phis_lo[1]), float(phis_hi[1]), ssv_lo, ssv_hi)
    s_ds_lo, s_ds_hi = _iv_sum(
        np.stack((ds1_lo, ds2_lo), axis=0), np.stack((ds1_hi, ds2_hi), axis=0), 0
    )
    dt1_lo, dt1_hi = _iv_mul(float(phit_lo[0]), float(phit_hi[0]), ssu_lo, ssu_hi)
    dt2_lo, dt2_hi = _iv_mul(float(phit_lo[1]), float(phit_hi[1]), ssv_lo, ssv_hi)
    s_dt_lo, s_dt_hi = _iv_sum(
        np.stack((dt1_lo, dt2_lo), axis=0), np.stack((dt1_hi, dt2_hi), axis=0), 0
    )

    d0_lo, d0_hi = _iv_sub(mid.p_fit, mid.p_fit, mid.p_src, mid.p_src)
    ds_diff_lo, ds_diff_hi = _iv_sub(fsu_lo, fsu_hi, s_ds_lo, s_ds_hi)
    dt_diff_lo, dt_diff_hi = _iv_sub(fsv_lo, fsv_hi, s_dt_lo, s_dt_hi)
    rs_lo, rs_hi = _iv_mul(-mid.hs, mid.hs, ds_diff_lo, ds_diff_hi)
    rt_lo, rt_hi = _iv_mul(-mid.ht, mid.ht, dt_diff_lo, dt_diff_hi)
    tot_lo, tot_hi = _iv_sum(
        np.stack((d0_lo, rs_lo, rt_lo), axis=0),
        np.stack((d0_hi, rs_hi, rt_hi), axis=0),
        0,
    )
    pos_ub = float(_iv_vector_norm_upper(tot_lo, tot_hi))

    nf_raw_lo, nf_raw_hi = _iv_cross_vec3(fsu_lo, fsu_hi, fsv_lo, fsv_hi)
    ns_raw_lo, ns_raw_hi = _iv_cross_vec3(ssu_lo, ssu_hi, ssv_lo, ssv_hi)
    nf_lo, nf_hi = _iv_mul(ctx.expected_sign, ctx.expected_sign, nf_raw_lo, nf_raw_hi)
    ns_lo, ns_hi = _iv_mul(
        float(ctx.source_orient), float(ctx.source_orient), ns_raw_lo, ns_raw_hi
    )
    ang_ub = _iv_oriented_angle_upper_vec3(nf_lo, nf_hi, ns_lo, ns_hi)
    split_s_fb = float(_iv_vector_norm_upper(rs_lo, rs_hi)) >= float(
        _iv_vector_norm_upper(rt_lo, rt_hi)
    )
    return pos_ub, ang_ub, mid.pos_lb, mid.ang_lb, split_s_fb


def _eval_coons_box_bounds(
    ctx: _CoonsCertContext, sa: float, sb: float, ta: float, tb: float
) -> tuple[float, float, float, float, bool]:
    sm, tm = 0.5 * (sa + sb), 0.5 * (ta + tb)
    hs = math.nextafter(max(sm - sa, sb - sm), math.inf)
    ht = math.nextafter(max(tm - ta, tb - tm), math.inf)
    uv_m, phis_m, phit_m = _coons_phi_with_deriv(
        ctx.south, ctx.east, ctx.north, ctx.west, ctx.corners, sm, tm
    )
    p_src, su_m, sv_m, n_src_r = _surface_point_and_normal(ctx.source_patch, uv_m)
    p_fit, fs_m, ft_m, n_fit_r = _surface_point_and_normal(
        ctx.fitted, np.asarray((sm, tm), dtype=np.float64)
    )
    pos_lb = float(np.linalg.norm(p_fit - p_src))
    n_f = ctx.expected_sign * n_fit_r
    n_s = float(ctx.source_orient) * n_src_r
    ang_lb = math.atan2(
        float(np.linalg.norm(np.cross(n_f, n_s))), float(np.dot(n_f, n_s))
    )
    mid = _CoonsMidpointEval(
        p_fit=p_fit,
        p_src=p_src,
        fs_m=fs_m,
        ft_m=ft_m,
        su_m=su_m,
        sv_m=sv_m,
        phis_m=phis_m,
        phit_m=phit_m,
        hs=hs,
        ht=ht,
        sa=sa,
        sb=sb,
        ta=ta,
        tb=tb,
        source_orient=ctx.source_orient,
        expected_sign=ctx.expected_sign,
        pos_lb=pos_lb,
        ang_lb=ang_lb,
    )

    if ctx.src_spans is not None:
        p_net = _coons_phi_cubic_net(
            ctx.south_cubic,
            ctx.east_cubic,
            ctx.north_cubic,
            ctx.west_cubic,
            ctx.corners,
            sa,
            sb,
            ta,
            tb,
        )
        if p_net is not None:
            exact_b = _coons_exact_bernstein_box_2d(
                p_net[0],
                p_net[1],
                sa,
                sb,
                ta,
                tb,
                ctx.fitted_spans,
                ctx.fitted.u_degree,
                ctx.fitted.v_degree,
                ctx.src_spans,
                ctx.src_u_dom,
                ctx.src_v_dom,
                ctx.source_orient,
                ctx.expected_sign,
            )
            if exact_b is not None:
                return exact_b[0], exact_b[1], pos_lb, ang_lb, exact_b[2]
        pb2 = _coons_phi_jet2_box(
            ctx.south, ctx.east, ctx.north, ctx.west, ctx.corners, sa, sb, ta, tb, p_net
        )
        if pb2 is not None and isinstance(ctx.source_patch, BSplineSurfacePatch):
            uv_lo, uv_hi = pb2[0], pb2[1]
            in_dom = (
                float(uv_lo[0]) >= ctx.src_u_dom[0] - 1.0e-12
                and float(uv_hi[0]) <= ctx.src_u_dom[1] + 1.0e-12
                and float(uv_lo[1]) >= ctx.src_v_dom[0] - 1.0e-12
                and float(uv_hi[1]) <= ctx.src_v_dom[1] + 1.0e-12
            )
            fit_j2 = (
                _bezier_spans_jet2_box_2d(
                    ctx.fitted_spans,
                    ctx.fitted.u_degree,
                    ctx.fitted.v_degree,
                    sa,
                    sb,
                    ta,
                    tb,
                )
                if in_dom
                else None
            )
            src_j2 = (
                _bezier_spans_jet2_box_2d(
                    ctx.src_spans,
                    ctx.source_patch.u_degree,
                    ctx.source_patch.v_degree,
                    max(ctx.src_u_dom[0], float(uv_lo[0])),
                    min(ctx.src_u_dom[1], float(uv_hi[0])),
                    max(ctx.src_v_dom[0], float(uv_lo[1])),
                    min(ctx.src_v_dom[1], float(uv_hi[1])),
                )
                if fit_j2 is not None
                else None
            )
            if fit_j2 is not None and src_j2 is not None:
                return _coons_box_bounds_jet2(pb2, fit_j2, src_j2, mid)

    return _eval_coons_box_bounds_first_order(ctx, mid)


def _initial_cert_breaks(ctx: _CoonsCertContext) -> tuple[list[float], list[float]]:
    s_knots = np.asarray(ctx.fitted.u_knots, dtype=np.float64)
    t_knots = np.asarray(ctx.fitted.v_knots, dtype=np.float64)
    s_deg, t_deg = ctx.fitted.u_degree, ctx.fitted.v_degree
    ns, nt = ctx.fitted.control_points.shape[0], ctx.fitted.control_points.shape[1]
    s_break_set = {float(k) for k in s_knots[s_deg : ns + 1]}
    t_break_set = {float(k) for k in t_knots[t_deg : nt + 1]}
    if (
        ctx.south_cubic is not None
        and ctx.north_cubic is not None
        and ctx.west_cubic is not None
        and ctx.east_cubic is not None
    ):
        for sp_list, target_set in (
            (ctx.south_cubic, s_break_set),
            (ctx.north_cubic, s_break_set),
            (ctx.west_cubic, t_break_set),
            (ctx.east_cubic, t_break_set),
        ):
            for tau0, tau1, _ in sp_list:
                target_set.add(float(tau0))
                target_set.add(float(tau1))
    s_breaks: list[float] = []
    for sb_k in sorted(s_break_set):
        if not s_breaks or sb_k > s_breaks[-1] + 1.0e-11:
            s_breaks.append(sb_k)
    t_breaks: list[float] = []
    for tb_k in sorted(t_break_set):
        if not t_breaks or tb_k > t_breaks[-1] + 1.0e-11:
            t_breaks.append(tb_k)
    return s_breaks, t_breaks


def _run_cert_subdivision_heap(
    ctx: _CoonsCertContext,
    policy: CertifiedApproximationPolicy,
    jac_lb: float,
    s_breaks: Sequence[float],
    t_breaks: Sequence[float],
    max_subdivisions: int,
    /,
) -> _CoonsCertificationResult:
    """Adaptive priority-heap branch-and-bound certification over ``[0, 1]^2``."""
    heap: list[tuple[float, int, float, float, float, float, float, float, bool]] = []
    cnt = 0
    best_pos_lb = 0.0
    best_ang_lb = 0.0

    def _enqueue(
        sa: float, sb: float, ta: float, tb: float
    ) -> _CoonsCertificationResult | None:
        nonlocal cnt, best_pos_lb, best_ang_lb
        pub, aub, plb, alb, spl_s = _eval_coons_box_bounds(ctx, sa, sb, ta, tb)
        best_pos_lb = max(best_pos_lb, plb)
        best_ang_lb = max(best_ang_lb, alb)
        prio = max(pub / policy.position_tolerance, aub / policy.angular_tolerance)
        heapq.heappush(heap, (-prio, cnt, sa, sb, ta, tb, pub, aub, spl_s))
        cnt += 1
        if plb > policy.position_tolerance or alb > policy.angular_tolerance:
            return _CoonsCertificationResult(
                certified=False,
                position_bound=max(
                    best_pos_lb, max((item[6] for item in heap), default=best_pos_lb)
                ),
                angular_bound=max(
                    best_ang_lb, max((item[7] for item in heap), default=best_ang_lb)
                ),
                jacobian_lower_bound=jac_lb,
                expected_sign=ctx.expected_sign,
                reason=(
                    f"Pointwise error lower bound (pos={best_pos_lb:.3e}, ang={best_ang_lb:.3e}) "
                    f"exceeded policy (pos={policy.position_tolerance:.3e}, ang={policy.angular_tolerance:.3e})."
                ),
            )
        return None

    for si in range(len(s_breaks) - 1):
        for ti in range(len(t_breaks) - 1):
            sa, sb = s_breaks[si], s_breaks[si + 1]
            ta, tb = t_breaks[ti], t_breaks[ti + 1]
            if sb - sa <= 1.0e-14 or tb - ta <= 1.0e-14:
                continue
            refusal = _enqueue(sa, sb, ta, tb)
            if refusal is not None:
                return refusal

    for _ in range(max_subdivisions):
        if not heap or -heap[0][0] <= 1.0:
            break
        _, _, sa, sb, ta, tb, _, _, spl_s = heapq.heappop(heap)
        if spl_s:
            sm = 0.5 * (sa + sb)
            children = ((sa, sm, ta, tb), (sm, sb, ta, tb))
        else:
            tm = 0.5 * (ta + tb)
            children = ((sa, sb, ta, tm), (sa, sb, tm, tb))
        for csa, csb, cta, ctb in children:
            refusal = _enqueue(csa, csb, cta, ctb)
            if refusal is not None:
                return refusal

    max_pos = max((item[6] for item in heap), default=float("inf"))
    max_ang = max((item[7] for item in heap), default=math.pi)
    if (
        not (math.isfinite(max_pos) and math.isfinite(max_ang))
        or max_pos > policy.position_tolerance
        or max_ang > policy.angular_tolerance
    ):
        return _CoonsCertificationResult(
            certified=False,
            position_bound=max_pos,
            angular_bound=max_ang,
            jacobian_lower_bound=jac_lb,
            expected_sign=ctx.expected_sign,
            reason=(
                f"Continuous enclosure (pos={max_pos:.3e}, ang={max_ang:.3e}) "
                f"exceeded policy (pos={policy.position_tolerance:.3e}, ang={policy.angular_tolerance:.3e})."
            ),
        )
    return _CoonsCertificationResult(
        certified=True,
        position_bound=max_pos,
        angular_bound=max_ang,
        jacobian_lower_bound=jac_lb,
        expected_sign=ctx.expected_sign,
        reason="",
    )


def _certify_coons_patch(
    fitted: BSplineSurfacePatch,
    source_patch: AbstractSurfacePatch,
    source_orient: int,
    side_chains_2d: tuple[_PCurveChain, _PCurveChain, _PCurveChain, _PCurveChain],
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    policy: CertifiedApproximationPolicy,
    /,
    *,
    enforce_regularity: bool = True,
    require_positive_orientation: bool = False,
    max_subdivisions: int = 4096,
) -> _CoonsCertificationResult:
    """Continuously certify ``fitted(s, t)`` against ``source_patch(Phi(s, t))`` on ``[0, 1]^2``.

    Always preserves the reached position/angular bounds and Jacobian lower bound
    even when certification refuses.
    """
    south, east, north, west = side_chains_2d
    jac_lb = _certify_bspline_jacobian_lower_bound(fitted)
    if (policy.require_regularity_proof or enforce_regularity) and jac_lb <= 0.0:
        return _CoonsCertificationResult(
            certified=False,
            position_bound=float("inf"),
            angular_bound=math.pi,
            jacobian_lower_bound=jac_lb,
            expected_sign=1.0,
            reason="Fitted surface failed continuous positive Jacobian regularity proof.",
        )

    _, _, _, n_src_mid = _surface_point_and_normal(
        source_patch, _coons_phi(south, east, north, west, corners, 0.5, 0.5)
    )
    _, _, _, n_fit_mid = _surface_point_and_normal(
        fitted, np.asarray((0.5, 0.5), dtype=np.float64)
    )
    dot_mid = float(np.dot(n_fit_mid, float(source_orient) * n_src_mid))
    if not math.isfinite(dot_mid) or abs(dot_mid) <= 1.0e-12:
        return _CoonsCertificationResult(
            certified=False,
            position_bound=float("inf"),
            angular_bound=math.pi,
            jacobian_lower_bound=jac_lb,
            expected_sign=1.0,
            reason="Degenerate or orthogonal midpoint normal between fitted and source patches.",
        )
    if require_positive_orientation and dot_mid <= 0.0:
        return _CoonsCertificationResult(
            certified=False,
            position_bound=float("inf"),
            angular_bound=math.pi,
            jacobian_lower_bound=jac_lb,
            expected_sign=-1.0,
            reason="Fitted surface normal is inverted relative to required positive orientation.",
        )
    expected_sign = 1.0 if dot_mid > 0.0 else -1.0
    ctx = _build_cert_context(
        fitted, source_patch, source_orient, expected_sign, side_chains_2d, corners
    )
    s_breaks, t_breaks = _initial_cert_breaks(ctx)
    return _run_cert_subdivision_heap(
        ctx, policy, jac_lb, s_breaks, t_breaks, max_subdivisions
    )


def _coons_reparameterize_4sided_face(
    source_patch: AbstractSurfacePatch,
    source_orient: int,
    side_chains_2d: tuple[_PCurveChain, _PCurveChain, _PCurveChain, _PCurveChain],
    side_curves_3d: tuple[
        BSplineCurve | None,
        BSplineCurve | None,
        BSplineCurve | None,
        BSplineCurve | None,
    ],
    policy: CertifiedApproximationPolicy,
    /,
) -> tuple[BSplineSurfacePatch, float, float, float] | None:
    """Fit and continuously certify a boundary-conforming BSplineSurfacePatch S(s, t)
    over [0, 1]^2 matching ``source_patch(Phi(s, t))`` via bilinear Coons UV blending.

    Returns ``(patch, pos_error_bound, oriented_normal_angle_bound, jac_lower_bound)``.
    """
    if policy.max_degree < 3:
        return None
    south, _, north, _ = side_chains_2d
    corners = (
        _eval_pcurve_chain(south, 0.0),
        _eval_pcurve_chain(south, 1.0),
        _eval_pcurve_chain(north, 0.0),
        _eval_pcurve_chain(north, 1.0),
    )

    fit_out = _coons_fit_surface(
        source_patch, side_chains_2d, corners, side_curves_3d, policy
    )
    if fit_out is None:
        return None
    fitted, _, _, _, _ = fit_out
    cert = _certify_coons_patch(
        fitted,
        source_patch,
        source_orient,
        side_chains_2d,
        corners,
        policy,
        enforce_regularity=policy.require_regularity_proof,
    )
    if not cert.certified:
        return None
    return fitted, cert.position_bound, cert.angular_bound, cert.jacobian_lower_bound


__all__ = [
    "_CoonsCertificationResult",
    "_PCurveChain",
    "_RationalCoonsFitResult",
    "_certify_coons_patch",
    "_clip_cubic_chain_span",
    "_coons_box_bounds_jet2",
    "_coons_fit_rational_surface",
    "_coons_fit_surface",
    "_coons_phi",
    "_coons_phi_box",
    "_coons_phi_cubic_net",
    "_coons_phi_jet2_box",
    "_coons_phi_with_deriv",
    "_coons_reparameterize_4sided_face",
    "_eval_pcurve_chain",
    "_eval_pcurve_chain_with_deriv",
    "_pcurve_chain_box_2d",
    "_pcurve_chain_jet2_box_2d",
    "_precompute_pcurve_chain_cubic_spans",
]
