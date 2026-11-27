#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Whole-domain Bernstein and interval certification for rolling-ball blend ribbons and solids."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence

import numpy as np

from ..._meshcore import cad_certify_bernstein_jacobian_lb, meshcore_available
from ...ein import contract
from .._bernstein_interval import (
    iv_bernstein_cross_1d as _iv_bernstein_cross_1d,
    iv_bernstein_cross_2d as _iv_bernstein_cross_2d_fast,
    iv_bernstein_dot_2d as _iv_bernstein_dot_2d,
    iv_bernstein_mul_1d as _iv_bernstein_mul_1d,
    iv_bernstein_mul_2d as _iv_bernstein_mul_2d,
    iv_box_norm_lower_3 as _iv_box_norm_lower_3,
    iv_elevate_1d as _iv_bernstein_elevate_1d_axis0,
    iv_mul as _iv_mul,
    iv_split_bezier_2d as _iv_split_bezier_2d,
    iv_split_half_axis0 as _iv_split_half_axis0,
    iv_sub as _iv_sub,
    iv_sum as _iv_sum,
    iv_vector_norm_upper as _iv_vector_norm_upper,
)
from ..surface._g1_multipatch import (
    _certify_seam_normal_interval_pair,
    _interval_atan2_upper,
)
from ._bspline_ops import (
    eval_surface_patch_host,
    extract_bezier_spans_2d as _bspline_bezier_spans_2d,
    piecewise_linear_eval,
)
from ._certified_approximation import CertifiedApproximationPolicy
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineSurfacePatch,
    ConePatch,
    CylinderPatch,
    PlanePatch,
    SpherePatch,
)
from ._rolling_ball_trace import (
    _check_policy_patch_limits,
    _clamp_insert_knot,
    _convert_ribbon_to_quartic_cross_section,
    _convert_ribbon_to_quintic_cross_section,
    _CornerCapData,
    _eval_curve_batch_host,
    _surface_point_and_normal,
    _TracedEdgeData,
)


def _iv_bernstein_elevate_2d(
    a_lo: np.ndarray, a_hi: np.ndarray, to_pu: int, to_pv: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 2D Bernstein degree elevation to (to_pu, to_pv)."""
    u_lo, u_hi = _iv_bernstein_elevate_1d_axis0(a_lo, a_hi, to_pu)
    v_lo, v_hi = _iv_bernstein_elevate_1d_axis0(
        np.swapaxes(u_lo, 0, 1), np.swapaxes(u_hi, 0, 1), to_pv
    )
    return np.swapaxes(v_lo, 0, 1), np.swapaxes(v_hi, 0, 1)


def _iv_bernstein_reduce_linear_axis(
    lo: np.ndarray, hi: np.ndarray, axis: int, /, *, tol: float = 1.0e-12
) -> tuple[np.ndarray, np.ndarray]:
    """Soundly reduce a 2D interval Bernstein net along ``axis`` from deg-3 -> deg-1 -> deg-0
    when the residual deviation is within ``tol``, enclosing any residual outward."""
    a_lo = np.swapaxes(lo, 0, 1) if axis == 1 else lo
    a_hi = np.swapaxes(hi, 0, 1) if axis == 1 else hi
    if a_lo.shape[0] == 4:
        m0 = 0.5 * (a_lo[0] + a_hi[0])
        m3 = 0.5 * (a_lo[3] + a_hi[3])
        w2_lo, w2_hi = (
            math.nextafter(2.0 / 3.0, -math.inf),
            math.nextafter(2.0 / 3.0, math.inf),
        )
        w1_lo, w1_hi = (
            math.nextafter(1.0 / 3.0, -math.inf),
            math.nextafter(1.0 / 3.0, math.inf),
        )
        p1a_lo, p1a_hi = _iv_mul(w2_lo, w2_hi, m0, m0)
        p1b_lo, p1b_hi = _iv_mul(w1_lo, w1_hi, m3, m3)
        e1_lo = np.nextafter(p1a_lo + p1b_lo, -np.inf)
        e1_hi = np.nextafter(p1a_hi + p1b_hi, np.inf)
        p2a_lo, p2a_hi = _iv_mul(w1_lo, w1_hi, m0, m0)
        p2b_lo, p2b_hi = _iv_mul(w2_lo, w2_hi, m3, m3)
        e2_lo = np.nextafter(p2a_lo + p2b_lo, -np.inf)
        e2_hi = np.nextafter(p2a_hi + p2b_hi, np.inf)
        e_lo = np.stack((m0, e1_lo, e2_lo, m3), axis=0)
        e_hi = np.stack((m0, e1_hi, e2_hi, m3), axis=0)
        d_lo, d_hi = _iv_sub(a_lo, a_hi, e_lo, e_hi)
        min_d = np.min(d_lo, axis=0)
        max_d = np.max(d_hi, axis=0)
        if float(np.max(np.maximum(np.abs(min_d), np.abs(max_d)))) <= tol:
            a_lo = np.stack(
                (np.nextafter(m0 + min_d, -np.inf), np.nextafter(m3 + min_d, -np.inf)),
                axis=0,
            )
            a_hi = np.stack(
                (np.nextafter(m0 + max_d, np.inf), np.nextafter(m3 + max_d, np.inf)),
                axis=0,
            )
    if a_lo.shape[0] == 2:
        c_mid = 0.5 * (a_lo[0] + a_hi[0])
        dc_lo, dc_hi = _iv_sub(a_lo, a_hi, c_mid[None, ...], c_mid[None, ...])
        c_min = np.min(dc_lo, axis=0)
        c_max = np.max(dc_hi, axis=0)
        if float(np.max(np.maximum(np.abs(c_min), np.abs(c_max)))) <= tol:
            a_lo = np.nextafter(c_mid + c_min, -np.inf)[None, ...]
            a_hi = np.nextafter(c_mid + c_max, np.inf)[None, ...]
    if axis == 1:
        return np.swapaxes(a_lo, 0, 1), np.swapaxes(a_hi, 0, 1)
    return a_lo, a_hi


def _iv_bernstein_basis_2d(
    x_lo: np.ndarray, x_hi: np.ndarray, deg: int, /
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute exact outward-rounded 2D Bernstein compositions ``[B_0^deg(x), ..., B_deg^deg(x)]``."""
    if deg == 0:
        one = np.ones((1, 1), dtype=np.float64)
        return [one], [one]
    ones = np.ones_like(x_lo)
    om_lo, om_hi = _iv_sub(ones, ones, x_lo, x_hi)
    if deg == 1:
        return [om_lo, x_lo], [om_hi, x_hi]
    x_pows: list[tuple[np.ndarray, np.ndarray]] = [(x_lo, x_hi)]
    om_pows: list[tuple[np.ndarray, np.ndarray]] = [(om_lo, om_hi)]
    for _ in range(1, deg):
        x_pows.append(_iv_bernstein_mul_2d(*x_pows[-1], x_lo, x_hi))
        om_pows.append(_iv_bernstein_mul_2d(*om_pows[-1], om_lo, om_hi))
    b_lo: list[np.ndarray] = [om_pows[deg - 1][0]]
    b_hi: list[np.ndarray] = [om_pows[deg - 1][1]]
    for i in range(1, deg):
        p_lo, p_hi = _iv_bernstein_mul_2d(*x_pows[i - 1], *om_pows[deg - i - 1])
        coeff = float(math.comb(deg, i))
        c_lo, c_hi = _iv_mul(coeff, coeff, p_lo, p_hi)
        b_lo.append(c_lo)
        b_hi.append(c_hi)
    b_lo.append(x_pows[deg - 1][0])
    b_hi.append(x_pows[deg - 1][1])
    return b_lo, b_hi


def _coons_exact_bernstein_box_2d(
    phi_lo: np.ndarray,
    phi_hi: np.ndarray,
    sa: float,
    sb: float,
    ta: float,
    tb: float,
    fitted_spans: Sequence[tuple[float, float, float, float, np.ndarray, np.ndarray]],
    s_deg: int,
    t_deg: int,
    src_spans: Sequence[tuple[float, float, float, float, np.ndarray, np.ndarray]],
    src_u_dom: tuple[float, float],
    src_v_dom: tuple[float, float],
    source_orient: int,
    expected_sign: float,
    /,
) -> tuple[float, float, bool] | None:
    """Exact 2D Bernstein composition enclosure of ``F(s, t) - S(Phi(s, t))`` on one box.

    Cancels position, tangent, and curvature variation identically without MVT wrapping error,
    while certifying strict Jacobian orientation sign and Law-of-Sines oriented normal angle.
    """
    uv_lo = np.min(phi_lo, axis=(0, 1))
    uv_hi = np.max(phi_hi, axis=(0, 1))
    if (
        float(uv_lo[0]) < src_u_dom[0] - 1.0e-12
        or float(uv_hi[0]) > src_u_dom[1] + 1.0e-12
        or float(uv_lo[1]) < src_v_dom[0] - 1.0e-12
        or float(uv_hi[1]) > src_v_dom[1] + 1.0e-12
    ):
        return None
    src_hit: tuple[float, float, float, float, np.ndarray] | None = None
    for su0, su1, sv0, sv1, s_bc, _ in src_spans:
        u_tol_lo = 1.0e-12 if su0 <= src_u_dom[0] + 1.0e-14 else 0.0
        u_tol_hi = 1.0e-12 if su1 >= src_u_dom[1] - 1.0e-14 else 0.0
        v_tol_lo = 1.0e-12 if sv0 <= src_v_dom[0] + 1.0e-14 else 0.0
        v_tol_hi = 1.0e-12 if sv1 >= src_v_dom[1] - 1.0e-14 else 0.0
        if (
            float(uv_lo[0]) >= su0 - u_tol_lo
            and float(uv_hi[0]) <= su1 + u_tol_hi
            and float(uv_lo[1]) >= sv0 - v_tol_lo
            and float(uv_hi[1]) <= sv1 + v_tol_hi
        ):
            src_hit = (su0, su1, sv0, sv1, s_bc)
            break
    if src_hit is None:
        return None
    su0, su1, sv0, sv1, s_bc = src_hit

    fit_hit: tuple[float, float, float, float, np.ndarray] | None = None
    for fs0, fs1, ft0, ft1, f_bc, _ in fitted_spans:
        if (
            sa >= fs0 - 1.0e-12
            and sb <= fs1 + 1.0e-12
            and ta >= ft0 - 1.0e-12
            and tb <= ft1 + 1.0e-12
        ):
            fit_hit = (fs0, fs1, ft0, ft1, f_bc)
            break
    if fit_hit is None:
        return None
    fs0, fs1, ft0, ft1, f_bc = fit_hit
    fc_lo, fc_hi = _iv_bezier_clip_axis0(
        f_bc, f_bc, (sa - fs0) / (fs1 - fs0), (sb - fs0) / (fs1 - fs0)
    )
    fc_lo, fc_hi = _iv_bezier_clip_axis0(
        np.swapaxes(fc_lo, 0, 1),
        np.swapaxes(fc_hi, 0, 1),
        (ta - ft0) / (ft1 - ft0),
        (tb - ft0) / (ft1 - ft0),
    )
    fc_lo = np.swapaxes(fc_lo, 0, 1)
    fc_hi = np.swapaxes(fc_hi, 0, 1)

    inv_du_lo = math.nextafter(1.0 / (su1 - su0), -math.inf)
    inv_du_hi = math.nextafter(1.0 / (su1 - su0), math.inf)
    inv_dv_lo = math.nextafter(1.0 / (sv1 - sv0), -math.inf)
    inv_dv_hi = math.nextafter(1.0 / (sv1 - sv0), math.inf)
    su0_arr = np.asarray(su0, dtype=np.float64)
    sv0_arr = np.asarray(sv0, dtype=np.float64)
    xi_lo, xi_hi = _iv_mul(
        inv_du_lo, inv_du_hi, *_iv_sub(phi_lo[:, :, 0], phi_hi[:, :, 0], su0_arr, su0_arr)
    )
    eta_lo, eta_hi = _iv_mul(
        inv_dv_lo, inv_dv_hi, *_iv_sub(phi_lo[:, :, 1], phi_hi[:, :, 1], sv0_arr, sv0_arr)
    )
    xi_lo, xi_hi = _iv_bernstein_reduce_linear_axis(xi_lo, xi_hi, 0)
    xi_lo, xi_hi = _iv_bernstein_reduce_linear_axis(xi_lo, xi_hi, 1)
    eta_lo, eta_hi = _iv_bernstein_reduce_linear_axis(eta_lo, eta_hi, 0)
    eta_lo, eta_hi = _iv_bernstein_reduce_linear_axis(eta_lo, eta_hi, 1)

    du = s_bc.shape[0] - 1
    dv = s_bc.shape[1] - 1
    ps_x, pt_x = xi_lo.shape[0] - 1, xi_lo.shape[1] - 1
    ps_y, pt_y = eta_lo.shape[0] - 1, eta_lo.shape[1] - 1
    ps_c = du * ps_x + dv * ps_y
    pt_c = du * pt_x + dv * pt_y
    if du > 5 or dv > 5 or (ps_c + 1) * (pt_c + 1) > 600:
        return None

    p_shift = 0.5 * (np.min(fc_lo, axis=(0, 1)) + np.max(fc_hi, axis=(0, 1)))
    fc_sh_lo, fc_sh_hi = _iv_sub(
        fc_lo, fc_hi, p_shift[None, None, :], p_shift[None, None, :]
    )
    sb_sh_lo, sb_sh_hi = _iv_sub(
        s_bc, s_bc, p_shift[None, None, :], p_shift[None, None, :]
    )

    bu_lo, bu_hi = _iv_bernstein_basis_2d(xi_lo, xi_hi, du)
    bv_lo, bv_hi = _iv_bernstein_basis_2d(eta_lo, eta_hi, dv)

    terms_lo: list[np.ndarray] = []
    terms_hi: list[np.ndarray] = []
    for j in range(dv + 1):
        row_lo: list[np.ndarray] = []
        row_hi: list[np.ndarray] = []
        for i in range(du + 1):
            t_lo, t_hi = _iv_mul(
                sb_sh_lo[i, j][None, None, :],
                sb_sh_hi[i, j][None, None, :],
                bu_lo[i][:, :, None],
                bu_hi[i][:, :, None],
            )
            row_lo.append(t_lo)
            row_hi.append(t_hi)
        qj_lo, qj_hi = _iv_sum(np.stack(row_lo, axis=0), np.stack(row_hi, axis=0), 0)
        p_lo, p_hi = _iv_bernstein_mul_2d(
            qj_lo, qj_hi, bv_lo[j][:, :, None], bv_hi[j][:, :, None]
        )
        terms_lo.append(p_lo)
        terms_hi.append(p_hi)
    sc_lo, sc_hi = _iv_sum(np.stack(terms_lo, axis=0), np.stack(terms_hi, axis=0), 0)

    tgt_s = max(s_deg, sc_lo.shape[0] - 1)
    tgt_t = max(t_deg, sc_lo.shape[1] - 1)
    fe_lo, fe_hi = _iv_bernstein_elevate_2d(fc_sh_lo, fc_sh_hi, tgt_s, tgt_t)
    se_lo, se_hi = _iv_bernstein_elevate_2d(sc_lo, sc_hi, tgt_s, tgt_t)
    e_lo, e_hi = _iv_sub(fe_lo, fe_hi, se_lo, se_hi)
    pos_ub = float(np.max(_iv_vector_norm_upper(e_lo, e_hi)))

    # Strict orientation sign of det(J_Phi) via exact 2D Bernstein product of (xi, eta) partials
    det1: tuple[np.ndarray, np.ndarray] | None = None
    det2: tuple[np.ndarray, np.ndarray] | None = None
    if ps_x >= 1 and pt_y >= 1:
        dxs_lo, dxs_hi = _iv_mul(
            float(ps_x),
            float(ps_x),
            *_iv_sub(xi_lo[1:], xi_hi[1:], xi_lo[:-1], xi_hi[:-1]),
        )
        dyt_lo, dyt_hi = _iv_mul(
            float(pt_y),
            float(pt_y),
            *_iv_sub(eta_lo[:, 1:], eta_hi[:, 1:], eta_lo[:, :-1], eta_hi[:, :-1]),
        )
        det1 = _iv_bernstein_mul_2d(dxs_lo, dxs_hi, dyt_lo, dyt_hi)
    if pt_x >= 1 and ps_y >= 1:
        dxt_lo, dxt_hi = _iv_mul(
            float(pt_x),
            float(pt_x),
            *_iv_sub(xi_lo[:, 1:], xi_hi[:, 1:], xi_lo[:, :-1], xi_hi[:, :-1]),
        )
        dys_lo, dys_hi = _iv_mul(
            float(ps_y),
            float(ps_y),
            *_iv_sub(eta_lo[1:], eta_hi[1:], eta_lo[:-1], eta_hi[:-1]),
        )
        det2 = _iv_bernstein_mul_2d(dxt_lo, dxt_hi, dys_lo, dys_hi)
    if det1 is not None and det2 is not None:
        det_lo, det_hi = _iv_sub(det1[0], det1[1], det2[0], det2[1])
    elif det1 is not None:
        det_lo, det_hi = det1
    elif det2 is not None:
        det_lo, det_hi = -det2[1], -det2[0]
    else:
        det_lo = np.zeros((1, 1), dtype=np.float64)
        det_hi = np.zeros((1, 1), dtype=np.float64)
    det_sign = (
        1.0
        if float(np.min(det_lo)) > 0.0
        else (-1.0 if float(np.max(det_hi)) < 0.0 else 0.0)
    )

    inv_s_lo = math.nextafter(1.0 / (sb - sa), -math.inf)
    inv_s_hi = math.nextafter(1.0 / (sb - sa), math.inf)
    inv_t_lo = math.nextafter(1.0 / (tb - ta), -math.inf)
    inv_t_hi = math.nextafter(1.0 / (tb - ta), math.inf)
    es_lo, es_hi = _iv_mul(
        *_iv_mul(float(tgt_s), float(tgt_s), inv_s_lo, inv_s_hi),
        *_iv_sub(e_lo[1:], e_hi[1:], e_lo[:-1], e_hi[:-1]),
    )
    et_lo, et_hi = _iv_mul(
        *_iv_mul(float(tgt_t), float(tgt_t), inv_t_lo, inv_t_hi),
        *_iv_sub(e_lo[:, 1:], e_hi[:, 1:], e_lo[:, :-1], e_hi[:, :-1]),
    )

    ang_ub = math.pi
    if det_sign != 0.0 and expected_sign == float(source_orient) * det_sign:
        fs_lo, fs_hi = _iv_mul(
            *_iv_mul(float(s_deg), float(s_deg), inv_s_lo, inv_s_hi),
            *_iv_sub(fc_lo[1:], fc_hi[1:], fc_lo[:-1], fc_hi[:-1]),
        )
        ft_lo, ft_hi = _iv_mul(
            *_iv_mul(float(t_deg), float(t_deg), inv_t_lo, inv_t_hi),
            *_iv_sub(fc_lo[:, 1:], fc_hi[:, 1:], fc_lo[:, :-1], fc_hi[:, :-1]),
        )
        nf_lo, nf_hi = _iv_bernstein_cross_2d_fast(fs_lo, fs_hi, ft_lo, ft_hi)
        l_nf = _iv_box_norm_lower_3(nf_lo, nf_hi)
        es_b_lo, es_b_hi = np.min(es_lo, axis=(0, 1)), np.max(es_hi, axis=(0, 1))
        et_b_lo, et_b_hi = np.min(et_lo, axis=(0, 1)), np.max(et_hi, axis=(0, 1))
        fs_b_lo, fs_b_hi = np.min(fs_lo, axis=(0, 1)), np.max(fs_hi, axis=(0, 1))
        ft_b_lo, ft_b_hi = np.min(ft_lo, axis=(0, 1)), np.max(ft_hi, axis=(0, 1))
        dn1_lo, dn1_hi = _iv_cross_vec3(es_b_lo, es_b_hi, ft_b_lo, ft_b_hi)
        dn2_lo, dn2_hi = _iv_cross_vec3(fs_b_lo, fs_b_hi, et_b_lo, et_b_hi)
        dn3_lo, dn3_hi = _iv_cross_vec3(es_b_lo, es_b_hi, et_b_lo, et_b_hi)
        u1 = float(_iv_vector_norm_upper(dn1_lo, dn1_hi))
        u2 = float(_iv_vector_norm_upper(dn2_lo, dn2_hi))
        u3 = float(_iv_vector_norm_upper(dn3_lo, dn3_hi))
        u_dn = math.nextafter(math.nextafter(u1 + u2, math.inf) + u3, math.inf)
        if l_nf > 0.0 and u_dn < l_nf:
            ang_ub = math.nextafter(
                math.asin(min(1.0, math.nextafter(u_dn / l_nf, math.inf))),
                math.inf,
            )

    s_ind = (sb - sa) * float(np.max(_iv_vector_norm_upper(es_lo, es_hi)))
    t_ind = (tb - ta) * float(np.max(_iv_vector_norm_upper(et_lo, et_hi)))
    split_s = s_ind > t_ind or (s_ind == t_ind and (sb - sa) >= (tb - ta))
    return pos_ub, ang_ub, split_s


def _iv_bezier_rational_jet_box_2d(
    h_lo: np.ndarray,
    h_hi: np.ndarray,
    w_lo: np.ndarray,
    w_hi: np.ndarray,
    du_scale: float,
    dv_scale: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 3-vector box bounds ``(p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi)`` on a 2D Bezier piece."""
    w_min = float(np.min(w_lo))
    w_max = float(np.max(w_hi))
    if not (math.isfinite(w_min) and math.isfinite(w_max)) or w_min <= 0.0:
        return None
    pu = h_lo.shape[0] - 1
    pv = h_lo.shape[1] - 1
    # Tight rational convex hull via pointwise Euclidean controls P_ij = H_ij / W_ij.
    inv_wc_lo = np.nextafter(1.0 / w_hi, -np.inf)
    inv_wc_hi = np.nextafter(1.0 / w_lo, np.inf)
    pc_lo, pc_hi = _iv_mul(h_lo, h_hi, inv_wc_lo[:, :, None], inv_wc_hi[:, :, None])
    p_lo = np.min(pc_lo, axis=(0, 1))
    p_hi = np.max(pc_hi, axis=(0, 1))

    if w_max - w_min <= 1.0e-14 and abs(w_min - 1.0) <= 1.0e-14:
        # Exact polynomial Bezier derivative bounds (zero rational overhead)
        su_arr_lo, su_arr_hi = _iv_mul(
            float(pu) * du_scale,
            float(pu) * du_scale,
            *_iv_sub(pc_lo[1:, :], pc_hi[1:, :], pc_lo[:-1, :], pc_hi[:-1, :]),
        )
        sv_arr_lo, sv_arr_hi = _iv_mul(
            float(pv) * dv_scale,
            float(pv) * dv_scale,
            *_iv_sub(pc_lo[:, 1:], pc_hi[:, 1:], pc_lo[:, :-1], pc_hi[:, :-1]),
        )
        return (
            p_lo,
            p_hi,
            np.min(su_arr_lo, axis=(0, 1)),
            np.max(su_arr_hi, axis=(0, 1)),
            np.min(sv_arr_lo, axis=(0, 1)),
            np.max(sv_arr_hi, axis=(0, 1)),
        )

    # Shift coordinates by p_mid (leaves S_u, S_v invariant) and form exact 2D Bernstein
    # quotient numerators N_u = H~_u * W - W_u * H~ and N_v = H~_v * W - W_v * H~ so
    # constant-coordinate terms cancel identically to machine epsilon.
    p_mid = 0.5 * (p_lo + p_hi)
    shift_lo, shift_hi = _iv_mul(
        w_lo[:, :, None], w_hi[:, :, None], p_mid[None, None, :], p_mid[None, None, :]
    )
    ht_lo, ht_hi = _iv_sub(h_lo, h_hi, shift_lo, shift_hi)
    htu_lo, htu_hi = _iv_mul(
        float(pu) * du_scale,
        float(pu) * du_scale,
        *_iv_sub(ht_lo[1:, :], ht_hi[1:, :], ht_lo[:-1, :], ht_hi[:-1, :]),
    )
    htv_lo, htv_hi = _iv_mul(
        float(pv) * dv_scale,
        float(pv) * dv_scale,
        *_iv_sub(ht_lo[:, 1:], ht_hi[:, 1:], ht_lo[:, :-1], ht_hi[:, :-1]),
    )
    wu_lo, wu_hi = _iv_mul(
        float(pu) * du_scale,
        float(pu) * du_scale,
        *_iv_sub(w_lo[1:, :], w_hi[1:, :], w_lo[:-1, :], w_hi[:-1, :]),
    )
    wv_lo, wv_hi = _iv_mul(
        float(pv) * dv_scale,
        float(pv) * dv_scale,
        *_iv_sub(w_lo[:, 1:], w_hi[:, 1:], w_lo[:, :-1], w_hi[:, :-1]),
    )
    # Exact 2D Bernstein products: (pu-1, pv) * (pu, pv) -> (2*pu-1, 2*pv)
    nu_a_lo, nu_a_hi = _iv_bernstein_mul_2d(
        htu_lo, htu_hi, w_lo[:, :, None], w_hi[:, :, None]
    )
    nu_b_lo, nu_b_hi = _iv_bernstein_mul_2d(
        wu_lo[:, :, None], wu_hi[:, :, None], ht_lo, ht_hi
    )
    nu_lo, nu_hi = _iv_sub(nu_a_lo, nu_a_hi, nu_b_lo, nu_b_hi)
    nv_a_lo, nv_a_hi = _iv_bernstein_mul_2d(
        htv_lo, htv_hi, w_lo[:, :, None], w_hi[:, :, None]
    )
    nv_b_lo, nv_b_hi = _iv_bernstein_mul_2d(
        wv_lo[:, :, None], wv_hi[:, :, None], ht_lo, ht_hi
    )
    nv_lo, nv_hi = _iv_sub(nv_a_lo, nv_a_hi, nv_b_lo, nv_b_hi)

    w2_lo, w2_hi = _iv_bernstein_mul_2d(w_lo, w_hi, w_lo, w_hi)
    w2_min = float(np.min(w2_lo))
    w2_max = float(np.max(w2_hi))
    if not (math.isfinite(w2_min) and math.isfinite(w2_max)) or w2_min <= 0.0:
        return None
    inv_w2_lo = math.nextafter(1.0 / w2_max, -math.inf)
    inv_w2_hi = math.nextafter(1.0 / w2_min, math.inf)
    su_lo, su_hi = _iv_mul(
        np.min(nu_lo, axis=(0, 1)), np.max(nu_hi, axis=(0, 1)), inv_w2_lo, inv_w2_hi
    )
    sv_lo, sv_hi = _iv_mul(
        np.min(nv_lo, axis=(0, 1)), np.max(nv_hi, axis=(0, 1)), inv_w2_lo, inv_w2_hi
    )
    return p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi


def _iv_cross_vec3(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    lo = np.empty((3,), dtype=np.float64)
    hi = np.empty((3,), dtype=np.float64)
    for out_i, (c1, c2) in enumerate(((1, 2), (2, 0), (0, 1))):
        p1_lo, p1_hi = _iv_mul(
            float(a_lo[c1]), float(a_hi[c1]), float(b_lo[c2]), float(b_hi[c2])
        )
        p2_lo, p2_hi = _iv_mul(
            float(a_lo[c2]), float(a_hi[c2]), float(b_lo[c1]), float(b_hi[c1])
        )
        d_lo, d_hi = _iv_sub(p1_lo, p1_hi, p2_lo, p2_hi)
        lo[out_i] = float(d_lo)
        hi[out_i] = float(d_hi)
    return lo, hi


def _iv_dot_vec3(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[float, float]:
    p_lo, p_hi = _iv_mul(a_lo, a_hi, b_lo, b_hi)
    s_lo, s_hi = _iv_sum(p_lo, p_hi, 0)
    return float(s_lo), float(s_hi)


def _iv_oriented_angle_upper_vec3(
    n1_lo: np.ndarray, n1_hi: np.ndarray, n2_lo: np.ndarray, n2_hi: np.ndarray, /
) -> float:
    """Rigorous oriented upper bound on ``angle(n1, n2)`` (detects 180-deg inversions!)."""
    c_lo, c_hi = _iv_cross_vec3(n1_lo, n1_hi, n2_lo, n2_hi)
    d_lo, _ = _iv_dot_vec3(n1_lo, n1_hi, n2_lo, n2_hi)
    u_c = float(_iv_vector_norm_upper(c_lo, c_hi))
    l_c = _iv_box_norm_lower_3(c_lo, c_hi)
    return _interval_atan2_upper(l_c, u_c, d_lo)


def _certify_bspline_jacobian_lower_bound(
    patch: BSplineSurfacePatch, /, *, max_splits_per_span: int = 16
) -> float:
    """Continuous whole-domain lower bound on ``inf_{(u,v)} ||S_u x S_v||_2``."""
    if meshcore_available():
        ctrl_n = np.asarray(patch.control_points, dtype=np.float64)
        w_n = np.asarray(patch.weights, dtype=np.float64)
        u_kn_n = np.asarray(patch.u_knots, dtype=np.float64)
        v_kn_n = np.asarray(patch.v_knots, dtype=np.float64)
        is_poly_n = bool(np.max(np.abs(w_n - 1.0)) <= 1.0e-14)
        native_res = cad_certify_bernstein_jacobian_lb(
            patch.u_degree,
            patch.v_degree,
            u_kn_n,
            v_kn_n,
            ctrl_n,
            weights=None if is_poly_n else w_n,
            max_splits_per_span=max_splits_per_span,
        )
        lb_native = float(native_res.jacobian_lb)
        return 0.0 if not math.isfinite(lb_native) else max(0.0, lb_native)

    spans = _bspline_bezier_spans_2d(patch)
    if not spans:
        return 0.0
    is_poly = bool(
        np.max(np.abs(np.asarray(patch.weights, dtype=np.float64) - 1.0)) <= 1.0e-14
    )
    min_lb = float("inf")
    for u0, u1, v0, v1, bc, bw in spans:
        du_inv = 1.0 / (u1 - u0)
        dv_inv = 1.0 / (v1 - v0)
        if is_poly:
            pu, pv = bc.shape[0] - 1, bc.shape[1] - 1
            u_lo, u_hi = _iv_mul(
                float(pu) * du_inv,
                float(pu) * du_inv,
                *_iv_sub(bc[1:, :], bc[1:, :], bc[:-1, :], bc[:-1, :]),
            )
            v_lo, v_hi = _iv_mul(
                float(pv) * dv_inv,
                float(pv) * dv_inv,
                *_iv_sub(bc[:, 1:], bc[:, 1:], bc[:, :-1], bc[:, :-1]),
            )
            c_lo, c_hi = _iv_bernstein_cross_2d_fast(u_lo, u_hi, v_lo, v_hi)

            def poly_bounds(blo: np.ndarray, bhi: np.ndarray) -> tuple[float, float]:
                mid = 0.5 * (blo + bhi)
                corners = np.stack(
                    (mid[0, 0], mid[0, -1], mid[-1, 0], mid[-1, -1]), axis=0
                )
                return _iv_box_norm_lower_3(blo, bhi), float(
                    np.min(np.linalg.norm(corners, axis=-1))
                )

            lb0, best_ub = poly_bounds(c_lo, c_hi)
            heap_p: list[tuple[float, int, np.ndarray, np.ndarray]] = [
                (lb0, 0, c_lo, c_hi)
            ]
            cnt = 1
            for _ in range(max_splits_per_span):
                lb_cur, _, blo, bhi = heap_p[0]
                if best_ub > 0.0 and lb_cur >= 0.90 * best_ub:
                    break
                if lb_cur > 0.0 and lb_cur >= 0.5 * best_ub:
                    break
                heapq.heappop(heap_p)
                (l_lo, l_hi), (r_lo, r_hi) = _iv_split_bezier_2d(blo, bhi, 0)
                for slo, shi in ((l_lo, l_hi), (r_lo, r_hi)):
                    (a_lo, a_hi), (b_lo, b_hi) = _iv_split_bezier_2d(slo, shi, 1)
                    for qlo, qhi in ((a_lo, a_hi), (b_lo, b_hi)):
                        qlb, qub = poly_bounds(qlo, qhi)
                        best_ub = min(best_ub, qub)
                        heapq.heappush(heap_p, (qlb, cnt, qlo, qhi))
                        cnt += 1
            min_lb = min(min_lb, max(0.0, float(heap_p[0][0])))
        else:
            bh = bc * bw[:, :, None]

            def rat_bounds(
                hl: np.ndarray,
                hh: np.ndarray,
                wl: np.ndarray,
                wh: np.ndarray,
                su_sc: float,
                sv_sc: float,
            ) -> float:
                jb = _iv_bezier_rational_jet_box_2d(hl, hh, wl, wh, su_sc, sv_sc)
                if jb is None:
                    return 0.0
                n_lo, n_hi = _iv_cross_vec3(jb[2], jb[3], jb[4], jb[5])
                return _iv_box_norm_lower_3(n_lo, n_hi)

            lb_r0 = rat_bounds(bh, bh, bw, bw, du_inv, dv_inv)
            heap_r: list[
                tuple[
                    float,
                    int,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    float,
                    float,
                ]
            ] = [(lb_r0, 0, bh, bh, bw, bw, du_inv, dv_inv)]
            cnt = 1
            for _ in range(max_splits_per_span):
                lb_cur, _, hl, hh, wl, wh, su_sc, sv_sc = heap_r[0]
                if lb_cur > 0.0 and cnt > 4:
                    break
                heapq.heappop(heap_r)
                (hl1, hh1), (hl2, hh2) = _iv_split_bezier_2d(hl, hh, 0)
                (wl1, wh1), (wl2, wh2) = _iv_split_bezier_2d(wl, wh, 0)
                for shl, shh, swl, swh in ((hl1, hh1, wl1, wh1), (hl2, hh2, wl2, wh2)):
                    (ahl, ahh), (bhl, bhh) = _iv_split_bezier_2d(shl, shh, 1)
                    (awl, awh), (bwl, bwh) = _iv_split_bezier_2d(swl, swh, 1)
                    for qhl, qhh, qwl, qwh in (
                        (ahl, ahh, awl, awh),
                        (bhl, bhh, bwl, bwh),
                    ):
                        qlb = rat_bounds(qhl, qhh, qwl, qwh, 2.0 * su_sc, 2.0 * sv_sc)
                        heapq.heappush(
                            heap_r,
                            (qlb, cnt, qhl, qhh, qwl, qwh, 2.0 * su_sc, 2.0 * sv_sc),
                        )
                        cnt += 1
            min_lb = min(min_lb, max(0.0, float(heap_r[0][0])))
        if min_lb <= 0.0:
            return 0.0
    return 0.0 if not math.isfinite(min_lb) else min_lb


def _bspline_subpatch_box_2d(
    patch: BSplineSurfacePatch,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 3-vector box bounds ``(p, su, sv)`` of ``patch`` over ``[u_lo, u_hi] x [v_lo, v_hi]``."""
    u_kn = np.asarray(patch.u_knots, dtype=np.float64)
    v_kn = np.asarray(patch.v_knots, dtype=np.float64)
    u_min = float(u_kn[patch.u_degree])
    u_max = float(u_kn[patch.control_points.shape[0]])
    v_min = float(v_kn[patch.v_degree])
    v_max = float(v_kn[patch.control_points.shape[1]])
    if (
        u_lo < u_min - 1.0e-12
        or u_hi > u_max + 1.0e-12
        or v_lo < v_min - 1.0e-12
        or v_hi > v_max + 1.0e-12
    ):
        return None
    ua = float(np.clip(u_lo, u_min, u_max))
    ub = float(np.clip(u_hi, u_min, u_max))
    va = float(np.clip(v_lo, v_min, v_max))
    vb = float(np.clip(v_hi, v_min, v_max))
    if ub - ua <= 1.0e-14:
        ua = max(u_min, ua - 1.0e-12)
        ub = min(u_max, ub + 1.0e-12)
    if vb - va <= 1.0e-14:
        va = max(v_min, va - 1.0e-12)
        vb = min(v_max, vb + 1.0e-12)
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    w = np.asarray(patch.weights, dtype=np.float64)
    homo = np.concatenate((ctrl * w[:, :, None], w[:, :, None]), axis=-1)
    # Extract u-subinterval then v-subinterval via exact Boehm knot insertion.
    h1, uk1 = _clamp_insert_knot(homo, u_kn, patch.u_degree, ua)
    h2, uk2 = _clamp_insert_knot(h1, uk1, patch.u_degree, ub)
    iu0 = int(np.searchsorted(uk2, ua - 1.0e-14, side="left"))
    iu1 = int(np.searchsorted(uk2, ub + 1.0e-14, side="right"))
    sub_uk = uk2[iu0:iu1].copy()
    sub_uk[: patch.u_degree + 1] = ua
    sub_uk[-(patch.u_degree + 1) :] = ub
    nu_sub = sub_uk.shape[0] - patch.u_degree - 1
    hu_sub = h2[iu0 : iu0 + nu_sub]

    hv_in = np.swapaxes(hu_sub, 0, 1)
    h3, vk1 = _clamp_insert_knot(hv_in, v_kn, patch.v_degree, va)
    h4, vk2 = _clamp_insert_knot(h3, vk1, patch.v_degree, vb)
    iv0 = int(np.searchsorted(vk2, va - 1.0e-14, side="left"))
    iv1 = int(np.searchsorted(vk2, vb + 1.0e-14, side="right"))
    sub_vk = vk2[iv0:iv1].copy()
    sub_vk[: patch.v_degree + 1] = va
    sub_vk[-(patch.v_degree + 1) :] = vb
    nv_sub = sub_vk.shape[0] - patch.v_degree - 1
    sub_h = np.swapaxes(h4[iv0 : iv0 + nv_sub], 0, 1)  # (nu_sub, nv_sub, 4)
    sub_w = sub_h[:, :, 3]
    if not np.all(sub_w > 0.0):
        return None
    sub_patch = BSplineSurfacePatch(
        sub_h[:, :, :3] / sub_w[:, :, None],
        sub_w,
        sub_uk,
        sub_vk,
        patch.u_degree,
        patch.v_degree,
    )
    spans = _bspline_bezier_spans_2d(sub_patch)
    if not spans:
        return None
    p_lo = np.full((3,), np.inf, dtype=np.float64)
    p_hi = np.full((3,), -np.inf, dtype=np.float64)
    su_lo = np.full((3,), np.inf, dtype=np.float64)
    su_hi = np.full((3,), -np.inf, dtype=np.float64)
    sv_lo = np.full((3,), np.inf, dtype=np.float64)
    sv_hi = np.full((3,), -np.inf, dtype=np.float64)
    for su0, su1, sv0, sv1, bc, bw in spans:
        bh = bc * bw[:, :, None]
        jb = _iv_bezier_rational_jet_box_2d(
            bh, bh, bw, bw, 1.0 / (su1 - su0), 1.0 / (sv1 - sv0)
        )
        if jb is None:
            return None
        p_lo = np.minimum(p_lo, jb[0])
        p_hi = np.maximum(p_hi, jb[1])
        su_lo = np.minimum(su_lo, jb[2])
        su_hi = np.maximum(su_hi, jb[3])
        sv_lo = np.minimum(sv_lo, jb[4])
        sv_hi = np.maximum(sv_hi, jb[5])
    return p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi


def _iv_bezier_split_axis0(
    lo: np.ndarray, hi: np.ndarray, t: float, /
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Outward-rounded de Casteljau split of an interval Bezier net along axis 0 at ``t``."""
    d = lo.shape[0] - 1
    w_lo = lo.copy()
    w_hi = hi.copy()
    l_lo = np.empty_like(lo)
    l_hi = np.empty_like(hi)
    r_lo = np.empty_like(lo)
    r_hi = np.empty_like(hi)
    omt_lo = math.nextafter(1.0 - t, -math.inf)
    omt_hi = math.nextafter(1.0 - t, math.inf)
    for r in range(d + 1):
        l_lo[r] = w_lo[0]
        l_hi[r] = w_hi[0]
        r_lo[d - r] = w_lo[d - r]
        r_hi[d - r] = w_hi[d - r]
        if r < d:
            a_lo, a_hi = _iv_mul(omt_lo, omt_hi, w_lo[: d - r], w_hi[: d - r])
            b_lo, b_hi = _iv_mul(t, t, w_lo[1 : d - r + 1], w_hi[1 : d - r + 1])
            w_lo[: d - r] = np.nextafter(a_lo + b_lo, -np.inf)
            w_hi[: d - r] = np.nextafter(a_hi + b_hi, np.inf)
    return (l_lo, l_hi), (r_lo, r_hi)


def _iv_bezier_clip_axis0(
    lo: np.ndarray, hi: np.ndarray, a: float, b: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded de Casteljau clip of an interval Bezier net along axis 0 to ``[a, b]``."""
    a_c = float(np.clip(a, 0.0, 1.0))
    b_c = float(np.clip(b, a_c, 1.0))
    if a_c <= 0.0 and b_c >= 1.0:
        return lo, hi
    if a_c <= 0.5:
        _, (r_lo, r_hi) = (
            _iv_bezier_split_axis0(lo, hi, a_c) if a_c > 0.0 else ((lo, hi), (lo, hi))
        )
        if b_c >= 1.0:
            return r_lo, r_hi
        t_rel = (b_c - a_c) / (1.0 - a_c)
        (sub_lo, sub_hi), _ = _iv_bezier_split_axis0(r_lo, r_hi, t_rel)
        return sub_lo, sub_hi
    (l_lo, l_hi), _ = (
        _iv_bezier_split_axis0(lo, hi, b_c) if b_c < 1.0 else ((lo, hi), (lo, hi))
    )
    if a_c <= 0.0:
        return l_lo, l_hi
    t_rel = a_c / b_c
    _, (sub_lo, sub_hi) = _iv_bezier_split_axis0(l_lo, l_hi, t_rel)
    return sub_lo, sub_hi


def _bezier_spans_jet2_box_2d(
    spans: Sequence[tuple[float, float, float, float, np.ndarray, np.ndarray]],
    du: int,
    dv: int,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> (
    tuple[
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
    | None
):
    """Fast outward-rounded 2nd-order jet box from pre-extracted non-rational Bezier spans."""
    p_lo = np.full((3,), np.inf, dtype=np.float64)
    p_hi = np.full((3,), -np.inf, dtype=np.float64)
    su_lo = np.full((3,), np.inf, dtype=np.float64)
    su_hi = np.full((3,), -np.inf, dtype=np.float64)
    sv_lo = np.full((3,), np.inf, dtype=np.float64)
    sv_hi = np.full((3,), -np.inf, dtype=np.float64)
    suu_lo = np.full((3,), np.inf, dtype=np.float64)
    suu_hi = np.full((3,), -np.inf, dtype=np.float64)
    suv_lo = np.full((3,), np.inf, dtype=np.float64)
    suv_hi = np.full((3,), -np.inf, dtype=np.float64)
    svv_lo = np.full((3,), np.inf, dtype=np.float64)
    svv_hi = np.full((3,), -np.inf, dtype=np.float64)
    zero3 = np.zeros((3,), dtype=np.float64)
    hit = False
    u_deg_pt = (u_hi - u_lo) <= 1.0e-14
    v_deg_pt = (v_hi - v_lo) <= 1.0e-14
    for su0, su1, sv0, sv1, bc, _ in spans:
        if u_deg_pt:
            if su1 < u_lo - 1.0e-14 or su0 > u_hi + 1.0e-14:
                continue
        elif su1 <= u_lo + 1.0e-14 or su0 >= u_hi - 1.0e-14:
            continue
        if v_deg_pt:
            if sv1 < v_lo - 1.0e-14 or sv0 > v_hi + 1.0e-14:
                continue
        elif sv1 <= v_lo + 1.0e-14 or sv0 >= v_hi - 1.0e-14:
            continue
        ua = max(su0, u_lo)
        ub = min(su1, u_hi)
        va = max(sv0, v_lo)
        vb = min(sv1, v_hi)
        if ub - ua <= 1.0e-10:
            # Tiny overlap or point query: soundly use full enclosing span derivatives (no 1/h^2 blowup)
            ua, ub = su0, su1
        if vb - va <= 1.0e-10:
            va, vb = sv0, sv1
        if ub <= ua or vb <= va:
            continue
        hit = True
        au = (ua - su0) / (su1 - su0)
        bu = (ub - su0) / (su1 - su0)
        av = (va - sv0) / (sv1 - sv0)
        bv = (vb - sv0) / (sv1 - sv0)
        c_lo, c_hi = _iv_bezier_clip_axis0(bc, bc, au, bu)
        c_lo, c_hi = _iv_bezier_clip_axis0(
            np.swapaxes(c_lo, 0, 1), np.swapaxes(c_hi, 0, 1), av, bv
        )
        c_lo = np.swapaxes(c_lo, 0, 1)
        c_hi = np.swapaxes(c_hi, 0, 1)

        inv_u_lo = math.nextafter(1.0 / (ub - ua), -math.inf)
        inv_u_hi = math.nextafter(1.0 / (ub - ua), math.inf)
        inv_v_lo = math.nextafter(1.0 / (vb - va), -math.inf)
        inv_v_hi = math.nextafter(1.0 / (vb - va), math.inf)
        p_lo = np.minimum(p_lo, np.min(c_lo, axis=(0, 1)))
        p_hi = np.maximum(p_hi, np.max(c_hi, axis=(0, 1)))

        du_c_lo, du_c_hi = _iv_sub(c_lo[1:], c_hi[1:], c_lo[:-1], c_hi[:-1])
        u_sc_lo, u_sc_hi = _iv_mul(float(du), float(du), inv_u_lo, inv_u_hi)
        bu_lo, bu_hi = _iv_mul(u_sc_lo, u_sc_hi, du_c_lo, du_c_hi)
        su_lo = np.minimum(su_lo, np.min(bu_lo, axis=(0, 1)))
        su_hi = np.maximum(su_hi, np.max(bu_hi, axis=(0, 1)))

        dv_c_lo, dv_c_hi = _iv_sub(c_lo[:, 1:], c_hi[:, 1:], c_lo[:, :-1], c_hi[:, :-1])
        v_sc_lo, v_sc_hi = _iv_mul(float(dv), float(dv), inv_v_lo, inv_v_hi)
        bv_lo, bv_hi = _iv_mul(v_sc_lo, v_sc_hi, dv_c_lo, dv_c_hi)
        sv_lo = np.minimum(sv_lo, np.min(bv_lo, axis=(0, 1)))
        sv_hi = np.maximum(sv_hi, np.max(bv_hi, axis=(0, 1)))

        if du >= 2:
            d2u_lo, d2u_hi = _iv_sub(du_c_lo[1:], du_c_hi[1:], du_c_lo[:-1], du_c_hi[:-1])
            uu_sc_lo, uu_sc_hi = _iv_mul(
                float(du * (du - 1)),
                float(du * (du - 1)),
                *_iv_mul(inv_u_lo, inv_u_hi, inv_u_lo, inv_u_hi),
            )
            buu_lo, buu_hi = _iv_mul(uu_sc_lo, uu_sc_hi, d2u_lo, d2u_hi)
            suu_lo = np.minimum(suu_lo, np.min(buu_lo, axis=(0, 1)))
            suu_hi = np.maximum(suu_hi, np.max(buu_hi, axis=(0, 1)))
        else:
            suu_lo = np.minimum(suu_lo, zero3)
            suu_hi = np.maximum(suu_hi, zero3)

        if du >= 1 and dv >= 1:
            duv_lo, duv_hi = _iv_sub(
                du_c_lo[:, 1:], du_c_hi[:, 1:], du_c_lo[:, :-1], du_c_hi[:, :-1]
            )
            uv_sc_lo, uv_sc_hi = _iv_mul(
                float(du * dv),
                float(du * dv),
                *_iv_mul(inv_u_lo, inv_u_hi, inv_v_lo, inv_v_hi),
            )
            buv_lo, buv_hi = _iv_mul(uv_sc_lo, uv_sc_hi, duv_lo, duv_hi)
            suv_lo = np.minimum(suv_lo, np.min(buv_lo, axis=(0, 1)))
            suv_hi = np.maximum(suv_hi, np.max(buv_hi, axis=(0, 1)))
        else:
            suv_lo = np.minimum(suv_lo, zero3)
            suv_hi = np.maximum(suv_hi, zero3)

        if dv >= 2:
            d2v_lo, d2v_hi = _iv_sub(
                dv_c_lo[:, 1:], dv_c_hi[:, 1:], dv_c_lo[:, :-1], dv_c_hi[:, :-1]
            )
            vv_sc_lo, vv_sc_hi = _iv_mul(
                float(dv * (dv - 1)),
                float(dv * (dv - 1)),
                *_iv_mul(inv_v_lo, inv_v_hi, inv_v_lo, inv_v_hi),
            )
            bvv_lo, bvv_hi = _iv_mul(vv_sc_lo, vv_sc_hi, d2v_lo, d2v_hi)
            svv_lo = np.minimum(svv_lo, np.min(bvv_lo, axis=(0, 1)))
            svv_hi = np.maximum(svv_hi, np.max(bvv_hi, axis=(0, 1)))
        else:
            svv_lo = np.minimum(svv_lo, zero3)
            svv_hi = np.maximum(svv_hi, zero3)
    if not hit:
        return None
    return (
        p_lo,
        p_hi,
        su_lo,
        su_hi,
        sv_lo,
        sv_hi,
        suu_lo,
        suu_hi,
        suv_lo,
        suv_hi,
        svv_lo,
        svv_hi,
    )


def _analytic_patch_jet_box_2d(
    patch: AbstractSurfacePatch,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Outward-rounded 3-vector box bounds ``(p, su, sv)`` for analytic or B-spline patches."""
    if isinstance(patch, BSplineSurfacePatch):
        return _bspline_subpatch_box_2d(patch, u_lo, u_hi, v_lo, v_hi)

    def _cos_sin_iv(
        a: float, b: float
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        if b - a >= 2.0 * math.pi:
            return (-1.0, 1.0), (-1.0, 1.0)
        ca, cb = math.cos(a), math.cos(b)
        sa, sb = math.sin(a), math.sin(b)
        c_lo, c_hi = min(ca, cb), max(ca, cb)
        s_lo, s_hi = min(sa, sb), max(sa, sb)
        # Check critical points k*pi/2 in [a, b]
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

    if isinstance(patch, PlanePatch):
        o = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        t1_lo, t1_hi = _iv_mul(u_lo, u_hi, e1, e1)
        t2_lo, t2_hi = _iv_mul(v_lo, v_hi, e2, e2)
        p_lo, p_hi = _iv_sum(
            np.stack((o, t1_lo, t2_lo), axis=0),
            np.stack((o, t1_hi, t2_hi), axis=0),
            0,
        )
        return p_lo, p_hi, e1, e1, e2, e2
    if isinstance(patch, CylinderPatch):
        o = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(np.asarray(patch.radius, dtype=np.float64))
        (c_lo, c_hi), (s_lo, s_hi) = _cos_sin_iv(u_lo, u_hi)
        rc_lo, rc_hi = _iv_mul(r, r, c_lo, c_hi)
        rs_lo, rs_hi = _iv_mul(r, r, s_lo, s_hi)
        t1_lo, t1_hi = _iv_mul(rc_lo, rc_hi, e1, e1)
        t2_lo, t2_hi = _iv_mul(rs_lo, rs_hi, e2, e2)
        t3_lo, t3_hi = _iv_mul(v_lo, v_hi, ax, ax)
        p_lo, p_hi = _iv_sum(
            np.stack((o, t1_lo, t2_lo, t3_lo), axis=0),
            np.stack((o, t1_hi, t2_hi, t3_hi), axis=0),
            0,
        )
        su1_lo, su1_hi = _iv_mul(-rs_hi, -rs_lo, e1, e1)
        su2_lo, su2_hi = _iv_mul(rc_lo, rc_hi, e2, e2)
        su_lo, su_hi = _iv_sum(
            np.stack((su1_lo, su2_lo), axis=0), np.stack((su1_hi, su2_hi), axis=0), 0
        )
        return p_lo, p_hi, su_lo, su_hi, ax, ax
    if isinstance(patch, ConePatch):
        o = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r0 = float(np.asarray(patch.reference_radius, dtype=np.float64))
        ang = float(np.asarray(patch.semi_angle, dtype=np.float64))
        tan_a = math.tan(ang)
        tan_lo, tan_hi = math.nextafter(tan_a, -math.inf), math.nextafter(tan_a, math.inf)
        vt_lo, vt_hi = _iv_mul(v_lo, v_hi, tan_lo, tan_hi)
        rad_lo = math.nextafter(r0 + float(vt_lo), -math.inf)
        rad_hi = math.nextafter(r0 + float(vt_hi), math.inf)
        (c_lo, c_hi), (s_lo, s_hi) = _cos_sin_iv(u_lo, u_hi)
        rc_lo, rc_hi = _iv_mul(rad_lo, rad_hi, c_lo, c_hi)
        rs_lo, rs_hi = _iv_mul(rad_lo, rad_hi, s_lo, s_hi)
        t1_lo, t1_hi = _iv_mul(rc_lo, rc_hi, e1, e1)
        t2_lo, t2_hi = _iv_mul(rs_lo, rs_hi, e2, e2)
        t3_lo, t3_hi = _iv_mul(v_lo, v_hi, ax, ax)
        p_lo, p_hi = _iv_sum(
            np.stack((o, t1_lo, t2_lo, t3_lo), axis=0),
            np.stack((o, t1_hi, t2_hi, t3_hi), axis=0),
            0,
        )
        su1_lo, su1_hi = _iv_mul(-rs_hi, -rs_lo, e1, e1)
        su2_lo, su2_hi = _iv_mul(rc_lo, rc_hi, e2, e2)
        su_lo, su_hi = _iv_sum(
            np.stack((su1_lo, su2_lo), axis=0), np.stack((su1_hi, su2_hi), axis=0), 0
        )
        tc_lo, tc_hi = _iv_mul(tan_lo, tan_hi, c_lo, c_hi)
        ts_lo, ts_hi = _iv_mul(tan_lo, tan_hi, s_lo, s_hi)
        sv1_lo, sv1_hi = _iv_mul(tc_lo, tc_hi, e1, e1)
        sv2_lo, sv2_hi = _iv_mul(ts_lo, ts_hi, e2, e2)
        sv_lo, sv_hi = _iv_sum(
            np.stack((sv1_lo, sv2_lo, ax), axis=0),
            np.stack((sv1_hi, sv2_hi, ax), axis=0),
            0,
        )
        return p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi
    if isinstance(patch, SpherePatch):
        c = np.asarray(patch.center, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(np.asarray(patch.radius, dtype=np.float64))
        (cu_lo, cu_hi), (su_lo_s, su_hi_s) = _cos_sin_iv(u_lo, u_hi)
        (cv_lo, cv_hi), (sv_lo_s, sv_hi_s) = _cos_sin_iv(v_lo, v_hi)
        rc_lo, rc_hi = _iv_mul(r, r, cv_lo, cv_hi)
        rs_lo, rs_hi = _iv_mul(r, r, sv_lo_s, sv_hi_s)
        c1_lo, c1_hi = _iv_mul(rc_lo, rc_hi, cu_lo, cu_hi)
        c2_lo, c2_hi = _iv_mul(rc_lo, rc_hi, su_lo_s, su_hi_s)
        t1_lo, t1_hi = _iv_mul(c1_lo, c1_hi, e1, e1)
        t2_lo, t2_hi = _iv_mul(c2_lo, c2_hi, e2, e2)
        t3_lo, t3_hi = _iv_mul(rs_lo, rs_hi, ax, ax)
        p_lo, p_hi = _iv_sum(
            np.stack((c, t1_lo, t2_lo, t3_lo), axis=0),
            np.stack((c, t1_hi, t2_hi, t3_hi), axis=0),
            0,
        )
        du1_lo, du1_hi = _iv_mul(-c2_hi, -c2_lo, e1, e1)
        du2_lo, du2_hi = _iv_mul(c1_lo, c1_hi, e2, e2)
        su_lo, su_hi = _iv_sum(
            np.stack((du1_lo, du2_lo), axis=0), np.stack((du1_hi, du2_hi), axis=0), 0
        )
        d1_lo, d1_hi = _iv_mul(-rs_hi, -rs_lo, cu_lo, cu_hi)
        d2_lo, d2_hi = _iv_mul(-rs_hi, -rs_lo, su_lo_s, su_hi_s)
        dv1_lo, dv1_hi = _iv_mul(d1_lo, d1_hi, e1, e1)
        dv2_lo, dv2_hi = _iv_mul(d2_lo, d2_hi, e2, e2)
        dv3_lo, dv3_hi = _iv_mul(rc_lo, rc_hi, ax, ax)
        sv_lo, sv_hi = _iv_sum(
            np.stack((dv1_lo, dv2_lo, dv3_lo), axis=0),
            np.stack((dv1_hi, dv2_hi, dv3_hi), axis=0),
            0,
        )
        return p_lo, p_hi, su_lo, su_hi, sv_lo, sv_hi
    return None


def _extract_single_bezier_subpatch(
    patch: BSplineSurfacePatch,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    /,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract exact single-span Bezier (controls, weights) over ``[u_lo, u_hi] x [v_lo, v_hi]``."""
    u_kn = np.asarray(patch.u_knots, dtype=np.float64)
    v_kn = np.asarray(patch.v_knots, dtype=np.float64)
    u_min = float(u_kn[patch.u_degree])
    u_max = float(u_kn[patch.control_points.shape[0]])
    v_min = float(v_kn[patch.v_degree])
    v_max = float(v_kn[patch.control_points.shape[1]])
    if (
        u_lo < u_min - 1.0e-12
        or u_hi > u_max + 1.0e-12
        or v_lo < v_min - 1.0e-12
        or v_hi > v_max + 1.0e-12
    ):
        return None
    ua = float(np.clip(u_lo, u_min, u_max))
    ub = float(np.clip(u_hi, u_min, u_max))
    va = float(np.clip(v_lo, v_min, v_max))
    vb = float(np.clip(v_hi, v_min, v_max))
    if ub - ua <= 1.0e-14 or vb - va <= 1.0e-14:
        return None
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    w = np.asarray(patch.weights, dtype=np.float64)
    homo = np.concatenate((ctrl * w[:, :, None], w[:, :, None]), axis=-1)
    h1, uk1 = _clamp_insert_knot(homo, u_kn, patch.u_degree, ua)
    h2, uk2 = _clamp_insert_knot(h1, uk1, patch.u_degree, ub)
    iu0 = int(np.searchsorted(uk2, ua - 1.0e-14, side="left"))
    iu1 = int(np.searchsorted(uk2, ub + 1.0e-14, side="right"))
    sub_uk = uk2[iu0:iu1].copy()
    sub_uk[: patch.u_degree + 1] = ua
    sub_uk[-(patch.u_degree + 1) :] = ub
    nu_sub = sub_uk.shape[0] - patch.u_degree - 1
    if nu_sub != patch.u_degree + 1:
        return None
    hu_sub = h2[iu0 : iu0 + nu_sub]
    hv_in = np.swapaxes(hu_sub, 0, 1)
    h3, vk1 = _clamp_insert_knot(hv_in, v_kn, patch.v_degree, va)
    h4, vk2 = _clamp_insert_knot(h3, vk1, patch.v_degree, vb)
    iv0 = int(np.searchsorted(vk2, va - 1.0e-14, side="left"))
    iv1 = int(np.searchsorted(vk2, vb + 1.0e-14, side="right"))
    sub_vk = vk2[iv0:iv1].copy()
    sub_vk[: patch.v_degree + 1] = va
    sub_vk[-(patch.v_degree + 1) :] = vb
    nv_sub = sub_vk.shape[0] - patch.v_degree - 1
    if nv_sub != patch.v_degree + 1:
        return None
    sub_h = np.swapaxes(h4[iv0 : iv0 + nv_sub], 0, 1)
    sub_w = sub_h[:, :, 3]
    if not np.all(sub_w > 0.0):
        return None
    return sub_h[:, :, :3] / sub_w[:, :, None], sub_w


def _iv_bernstein_rational_normal_2d(
    h_lo: np.ndarray,
    h_hi: np.ndarray,
    w_lo: np.ndarray,
    w_hi: np.ndarray,
    is_poly: bool,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D Bernstein outward-rounded surface normal vector field (positive scalar multiple)."""
    pu = h_lo.shape[0] - 1
    pv = h_lo.shape[1] - 1
    if is_poly:
        du_lo, du_hi = _iv_mul(
            float(pu),
            float(pu),
            *_iv_sub(h_lo[1:, :], h_hi[1:, :], h_lo[:-1, :], h_hi[:-1, :]),
        )
        dv_lo, dv_hi = _iv_mul(
            float(pv),
            float(pv),
            *_iv_sub(h_lo[:, 1:], h_hi[:, 1:], h_lo[:, :-1], h_hi[:, :-1]),
        )
        return _iv_bernstein_cross_2d_fast(du_lo, du_hi, dv_lo, dv_hi)
    # Shift by midpoint for exact cancellation on constant-coordinate axes
    inv_wc_lo = np.nextafter(1.0 / w_hi, -np.inf)
    inv_wc_hi = np.nextafter(1.0 / w_lo, np.inf)
    pc_lo, pc_hi = _iv_mul(h_lo, h_hi, inv_wc_lo[:, :, None], inv_wc_hi[:, :, None])
    p_mid = 0.5 * (np.min(pc_lo, axis=(0, 1)) + np.max(pc_hi, axis=(0, 1)))
    sh_lo, sh_hi = _iv_mul(
        w_lo[:, :, None], w_hi[:, :, None], p_mid[None, None, :], p_mid[None, None, :]
    )
    ht_lo, ht_hi = _iv_sub(h_lo, h_hi, sh_lo, sh_hi)
    htu_lo, htu_hi = _iv_mul(
        float(pu),
        float(pu),
        *_iv_sub(ht_lo[1:, :], ht_hi[1:, :], ht_lo[:-1, :], ht_hi[:-1, :]),
    )
    htv_lo, htv_hi = _iv_mul(
        float(pv),
        float(pv),
        *_iv_sub(ht_lo[:, 1:], ht_hi[:, 1:], ht_lo[:, :-1], ht_hi[:, :-1]),
    )
    wu_lo, wu_hi = _iv_mul(
        float(pu),
        float(pu),
        *_iv_sub(w_lo[1:, :], w_hi[1:, :], w_lo[:-1, :], w_hi[:-1, :]),
    )
    wv_lo, wv_hi = _iv_mul(
        float(pv),
        float(pv),
        *_iv_sub(w_lo[:, 1:], w_hi[:, 1:], w_lo[:, :-1], w_hi[:, :-1]),
    )
    nu_a_lo, nu_a_hi = _iv_bernstein_mul_2d(
        htu_lo, htu_hi, w_lo[:, :, None], w_hi[:, :, None]
    )
    nu_b_lo, nu_b_hi = _iv_bernstein_mul_2d(
        wu_lo[:, :, None], wu_hi[:, :, None], ht_lo, ht_hi
    )
    nu_lo, nu_hi = _iv_sub(nu_a_lo, nu_a_hi, nu_b_lo, nu_b_hi)
    nv_a_lo, nv_a_hi = _iv_bernstein_mul_2d(
        htv_lo, htv_hi, w_lo[:, :, None], w_hi[:, :, None]
    )
    nv_b_lo, nv_b_hi = _iv_bernstein_mul_2d(
        wv_lo[:, :, None], wv_hi[:, :, None], ht_lo, ht_hi
    )
    nv_lo, nv_hi = _iv_sub(nv_a_lo, nv_a_hi, nv_b_lo, nv_b_hi)
    return _iv_bernstein_cross_2d_fast(nu_lo, nu_hi, nv_lo, nv_hi)


def _certify_2d_normal_field_angle(
    n1_lo: np.ndarray, n1_hi: np.ndarray, n2_lo: np.ndarray, n2_hi: np.ndarray, /
) -> float:
    """Continuous whole-domain oriented upper bound on angle(N1(s,r), N2(s,r)) via 2D Bernstein cross/dot."""
    c_lo, c_hi = _iv_bernstein_cross_2d_fast(n1_lo, n1_hi, n2_lo, n2_hi)
    d_lo, _ = _iv_bernstein_dot_2d(n1_lo, n1_hi, n2_lo, n2_hi)
    if not (
        np.all(np.isfinite(c_lo))
        and np.all(np.isfinite(c_hi))
        and np.all(np.isfinite(d_lo))
    ):
        return math.pi
    u_c = float(np.max(_iv_vector_norm_upper(c_lo, c_hi)))
    l_c = _iv_box_norm_lower_3(c_lo, c_hi)
    l_d = float(np.min(d_lo))
    return _interval_atan2_upper(l_c, u_c, l_d)


def _certify_quartic_against_rational_exact_2d(
    cand: BSplineSurfacePatch,
    ref: BSplineSurfacePatch,
    *,
    pos_tol: float,
    jac_lb: float,
) -> tuple[float, float, float]:
    """Exact 2D Bernstein whole-domain recertification of degree-(4 or 5, q) polynomial
    ribbon against degree-(2, q) rational quadratic ribbon on common v-knots."""
    du_c = cand.u_degree
    cand_spans = _bspline_bezier_spans_2d(cand)
    ref_spans = _bspline_bezier_spans_2d(ref)
    if len(cand_spans) != len(ref_spans) or not cand_spans:
        return float("inf"), math.pi, jac_lb

    worst_pos = 0.0
    rail_ang_bound = 0.0
    interior_oriented_ok = True

    def eval_1d_bern(pts: np.ndarray, t: float) -> np.ndarray:
        deg = pts.shape[0] - 1
        om = 1.0 - t
        b = np.asarray(
            [math.comb(deg, i) * (t**i) * (om ** (deg - i)) for i in range(deg + 1)],
            dtype=np.float64,
        )
        return b @ pts

    for (_, _, v0_c, v1_c, bc, _), (_, _, v0_r, v1_r, br, wr) in zip(
        cand_spans, ref_spans, strict=True
    ):
        dv_c = 1.0 / (v1_c - v0_c)
        dv_r = 1.0 / (v1_r - v0_r)
        pv = bc.shape[1] - 1

        # 1. Exact 1D Bernstein G1 rail normal verification along u=0 and u=1
        for u_side in (0, 1):
            if u_side == 0:
                cu_lo, cu_hi = _iv_mul(
                    float(du_c),
                    float(du_c),
                    *_iv_sub(bc[1, :], bc[1, :], bc[0, :], bc[0, :]),
                )
                cv_lo, cv_hi = _iv_mul(
                    float(cand.v_degree) * dv_c,
                    float(cand.v_degree) * dv_c,
                    *_iv_sub(bc[0, 1:], bc[0, 1:], bc[0, :-1], bc[0, :-1]),
                )
                ru_lo, ru_hi = _iv_mul(
                    2.0, 2.0, *_iv_sub(br[1, :], br[1, :], br[0, :], br[0, :])
                )
                rv_lo, rv_hi = _iv_mul(
                    float(ref.v_degree) * dv_r,
                    float(ref.v_degree) * dv_r,
                    *_iv_sub(br[0, 1:], br[0, 1:], br[0, :-1], br[0, :-1]),
                )
                w1_lo, w1_hi = wr[1, :], wr[1, :]
                if float(np.min(w1_lo)) <= 0.0:
                    return float("inf"), math.pi, jac_lb
                ru_w_lo, ru_w_hi = _iv_mul(w1_lo[:, None], w1_hi[:, None], ru_lo, ru_hi)
            else:
                cu_lo, cu_hi = _iv_mul(
                    float(du_c),
                    float(du_c),
                    *_iv_sub(bc[du_c, :], bc[du_c, :], bc[du_c - 1, :], bc[du_c - 1, :]),
                )
                cv_lo, cv_hi = _iv_mul(
                    float(cand.v_degree) * dv_c,
                    float(cand.v_degree) * dv_c,
                    *_iv_sub(bc[du_c, 1:], bc[du_c, 1:], bc[du_c, :-1], bc[du_c, :-1]),
                )
                ru_lo, ru_hi = _iv_mul(
                    2.0, 2.0, *_iv_sub(br[2, :], br[2, :], br[1, :], br[1, :])
                )
                rv_lo, rv_hi = _iv_mul(
                    float(ref.v_degree) * dv_r,
                    float(ref.v_degree) * dv_r,
                    *_iv_sub(br[2, 1:], br[2, 1:], br[2, :-1], br[2, :-1]),
                )
                w1_lo, w1_hi = wr[1, :], wr[1, :]
                if float(np.min(w1_lo)) <= 0.0:
                    return float("inf"), math.pi, jac_lb
                ru_w_lo, ru_w_hi = _iv_mul(w1_lo[:, None], w1_hi[:, None], ru_lo, ru_hi)
            nc_lo, nc_hi = _iv_bernstein_cross_1d(cu_lo, cu_hi, cv_lo, cv_hi)
            nr_lo, nr_hi = _iv_bernstein_cross_1d(ru_w_lo, ru_w_hi, rv_lo, rv_hi)
            rail_ang_bound = max(
                rail_ang_bound,
                _certify_seam_normal_interval_pair(nc_lo, nc_hi, nr_lo, nr_hi),
            )

        # 2. Fit monotone quintic reparameterization u~(u) on [0, 1] matching midpoint slice v=0.5.
        p_mid_c = np.stack([eval_1d_bern(bc[i], 0.5) for i in range(du_c + 1)], axis=0)
        h_r = br * wr[:, :, None]
        h_mid_r = np.stack([eval_1d_bern(h_r[i], 0.5) for i in range(3)], axis=0)
        w_mid_r = np.asarray(
            [float(eval_1d_bern(wr[i : i + 1].T, 0.5)[0]) for i in range(3)],
            dtype=np.float64,
        )

        def closest_u_mid(target_pt: np.ndarray, u_seed: float) -> float:
            u_cur = u_seed
            for _ in range(10):
                om = 1.0 - u_cur
                b0, b1, b2 = om * om, 2.0 * u_cur * om, u_cur * u_cur
                db0, db1, db2 = -2.0 * om, 2.0 * (1.0 - 2.0 * u_cur), 2.0 * u_cur
                wv = b0 * w_mid_r[0] + b1 * w_mid_r[1] + b2 * w_mid_r[2]
                dwv = db0 * w_mid_r[0] + db1 * w_mid_r[1] + db2 * w_mid_r[2]
                hv = b0 * h_mid_r[0] + b1 * h_mid_r[1] + b2 * h_mid_r[2]
                dhv = db0 * h_mid_r[0] + db1 * h_mid_r[1] + db2 * h_mid_r[2]
                pt = hv / wv
                dpt = (dhv - dwv * pt) / wv
                denom = float(np.dot(dpt, dpt))
                if denom <= 1.0e-28:
                    break
                u_next = float(
                    np.clip(u_cur - float(np.dot(pt - target_pt, dpt)) / denom, 0.0, 1.0)
                )
                if abs(u_next - u_cur) <= 1.0e-14:
                    return u_next
                u_cur = u_next
            return u_cur

        # Exact endpoint tangent speed match + interior collocation reparameterization u~(u).
        # Use degree-7 for quintic cross-sections (~2.7e-8 residual vs ~1e-6 for degree-5).
        p_mid_r = h_mid_r / w_mid_r[:, None]
        du_c0 = float(du_c) * (p_mid_c[1] - p_mid_c[0])
        du_r0 = 2.0 * (w_mid_r[1] / max(1.0e-15, w_mid_r[0])) * (p_mid_r[1] - p_mid_r[0])
        du_c1 = float(du_c) * (p_mid_c[du_c] - p_mid_c[du_c - 1])
        du_r1 = 2.0 * (w_mid_r[1] / max(1.0e-15, w_mid_r[2])) * (p_mid_r[2] - p_mid_r[1])
        spd0 = float(np.linalg.norm(du_c0)) / max(1.0e-15, float(np.linalg.norm(du_r0)))
        spd1 = float(np.linalg.norm(du_c1)) / max(1.0e-15, float(np.linalg.norm(du_r1)))
        a_arr: np.ndarray | None = None
        if du_c >= 5:
            a1_7 = float(np.clip(spd0 / 7.0, 1.0e-3, 0.35))
            a6_7 = float(np.clip(1.0 - spd1 / 7.0, 0.65, 1.0 - 1.0e-3))
            t_pts7 = (0.2, 0.4, 0.6, 0.8)
            mat_7 = np.empty((4, 4), dtype=np.float64)
            rhs_7 = np.empty((4,), dtype=np.float64)
            for row_i, tv in enumerate(t_pts7):
                omv = 1.0 - tv
                b7 = [math.comb(7, k) * (tv**k) * (omv ** (7 - k)) for k in range(8)]
                for col_j in range(4):
                    mat_7[row_i, col_j] = b7[col_j + 2]
                uv = closest_u_mid(eval_1d_bern(p_mid_c, tv), tv)
                rhs_7[row_i] = uv - b7[1] * a1_7 - b7[6] * a6_7 - b7[7]
            mid7 = np.linalg.solve(mat_7, rhs_7)
            cand7 = np.asarray(
                (
                    0.0,
                    a1_7,
                    float(mid7[0]),
                    float(mid7[1]),
                    float(mid7[2]),
                    float(mid7[3]),
                    a6_7,
                    1.0,
                ),
                dtype=np.float64,
            )
            if np.all(np.diff(cand7) > 1.0e-5):
                a_arr = cand7
        if a_arr is None:
            a1 = float(np.clip(spd0 / 5.0, 1.0e-3, 0.45))
            a4 = float(np.clip(1.0 - spd1 / 5.0, 0.55, 1.0 - 1.0e-3))
            u_q1 = closest_u_mid(eval_1d_bern(p_mid_c, 0.25), 0.25)
            u_q3 = closest_u_mid(eval_1d_bern(p_mid_c, 0.75), 0.75)
            t_pts = (0.25, 0.75)
            u_tgts = (u_q1, u_q3)
            mat_a = np.empty((2, 2), dtype=np.float64)
            rhs_a = np.empty((2,), dtype=np.float64)
            for row_i, (tv, uv) in enumerate(zip(t_pts, u_tgts, strict=True)):
                omv = 1.0 - tv
                b5 = [math.comb(5, k) * (tv**k) * (omv ** (5 - k)) for k in range(6)]
                mat_a[row_i, 0] = b5[2]
                mat_a[row_i, 1] = b5[3]
                rhs_a[row_i] = uv - b5[1] * a1 - b5[4] * a4 - b5[5]
            a23 = np.linalg.solve(mat_a, rhs_a)
            a2 = float(np.clip(a23[0], a1 + 1.0e-4, a4 - 2.0e-4))
            a3 = float(np.clip(a23[1], a2 + 1.0e-4, a4 - 1.0e-4))
            a_arr = np.asarray((0.0, a1, a2, a3, a4, 1.0), dtype=np.float64)
        u_deg_a = a_arr.shape[0] - 1
        ones_a = np.ones_like(a_arr)
        om_lo, om_hi = _iv_sub(ones_a, ones_a, a_arr, a_arr)
        b0_lo, b0_hi = _iv_bernstein_mul_1d(om_lo, om_hi, om_lo, om_hi)
        b1_lo, b1_hi = _iv_mul(
            2.0, 2.0, *_iv_bernstein_mul_1d(a_arr, a_arr, om_lo, om_hi)
        )
        b2_lo, b2_hi = _iv_bernstein_mul_1d(a_arr, a_arr, a_arr, a_arr)

        # Shift both surfaces by span midpoint for exact cancellation.
        p_shift = 0.5 * (np.min(bc, axis=(0, 1)) + np.max(bc, axis=(0, 1)))
        bc_sh_lo, bc_sh_hi = _iv_sub(
            bc, bc, p_shift[None, None, :], p_shift[None, None, :]
        )
        br_sh_lo, br_sh_hi = _iv_sub(
            br, br, p_shift[None, None, :], p_shift[None, None, :]
        )
        hr_sh_lo, hr_sh_hi = _iv_mul(br_sh_lo, br_sh_hi, wr[:, :, None], wr[:, :, None])

        # Compose W^(u, v) and H^(u, v) = R(u~(u), v) in exact 2D Bernstein form (degree (2*u_deg_a, pv)).
        w_t0_lo, w_t0_hi = _iv_mul(
            b0_lo[:, None], b0_hi[:, None], wr[0][None, :], wr[0][None, :]
        )
        w_t1_lo, w_t1_hi = _iv_mul(
            b1_lo[:, None], b1_hi[:, None], wr[1][None, :], wr[1][None, :]
        )
        w_t2_lo, w_t2_hi = _iv_mul(
            b2_lo[:, None], b2_hi[:, None], wr[2][None, :], wr[2][None, :]
        )
        what_lo, what_hi = _iv_sum(
            np.stack((w_t0_lo, w_t1_lo, w_t2_lo), axis=0),
            np.stack((w_t0_hi, w_t1_hi, w_t2_hi), axis=0),
            0,
        )
        if float(np.min(what_lo)) <= 0.0:
            return float("inf"), math.pi, jac_lb
        h_t0_lo, h_t0_hi = _iv_mul(
            b0_lo[:, None, None],
            b0_hi[:, None, None],
            hr_sh_lo[0][None, :, :],
            hr_sh_hi[0][None, :, :],
        )
        h_t1_lo, h_t1_hi = _iv_mul(
            b1_lo[:, None, None],
            b1_hi[:, None, None],
            hr_sh_lo[1][None, :, :],
            hr_sh_hi[1][None, :, :],
        )
        h_t2_lo, h_t2_hi = _iv_mul(
            b2_lo[:, None, None],
            b2_hi[:, None, None],
            hr_sh_lo[2][None, :, :],
            hr_sh_hi[2][None, :, :],
        )
        hhat_lo, hhat_hi = _iv_sum(
            np.stack((h_t0_lo, h_t1_lo, h_t2_lo), axis=0),
            np.stack((h_t0_hi, h_t1_hi, h_t2_hi), axis=0),
            0,
        )

        # Exact numerator E_num(u, v) = P_sh(u, v) * W^(u, v) - H^_sh(u, v) of degree (du_c+2*u_deg_a, 2*pv).
        pw_lo, pw_hi = _iv_bernstein_mul_2d(
            bc_sh_lo, bc_sh_hi, what_lo[:, :, None], what_hi[:, :, None]
        )
        he_lo, he_hi = _iv_bernstein_elevate_2d(
            hhat_lo, hhat_hi, du_c + 2 * u_deg_a, 2 * pv
        )
        e_lo, e_hi = _iv_sub(pw_lo, pw_hi, he_lo, he_hi)

        # Adaptively refine along u (up to 16 splits) for tight certified bound.
        def span_pos_ub(elo: np.ndarray, ehi: np.ndarray, wlo: np.ndarray) -> float:
            wmin = float(np.min(wlo))
            if wmin <= 0.0 or not math.isfinite(wmin):
                return float("inf")
            enum_hi = float(np.max(_iv_vector_norm_upper(elo, ehi)))
            return math.nextafter(enum_hi / wmin, math.inf)

        target_ub = min(0.5 * pos_tol, 1.0e-7) if du_c >= 5 else 0.5 * pos_tol
        span_heap: list[
            tuple[float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        s_ub0 = span_pos_ub(e_lo, e_hi, what_lo)
        heapq.heappush(span_heap, (-s_ub0, 0, e_lo, e_hi, what_lo, what_hi))
        s_cnt = 1
        for _ in range(16):
            neg_ub, _, elo, ehi, wlo, whi = span_heap[0]
            if -neg_ub <= target_ub:
                break
            heapq.heappop(span_heap)
            (el1, eh1), (el2, eh2) = _iv_split_half_axis0(elo, ehi)
            (wl1, wh1), (wl2, wh2) = _iv_split_half_axis0(wlo, whi)
            for cel, ceh, cwl, cwh in ((el1, eh1, wl1, wh1), (el2, eh2, wl2, wh2)):
                cub = span_pos_ub(cel, ceh, cwl)
                heapq.heappush(span_heap, (-cub, s_cnt, cel, ceh, cwl, cwh))
                s_cnt += 1
        worst_pos = max(worst_pos, -span_heap[0][0])

        # 3. Verify positive interior normal alignment (no inversion.) on 4 u-quarters
        if interior_oriented_ok:
            for q_idx in range(4):
                ua_q = 0.25 * q_idx
                ub_q = 0.25 * (q_idx + 1)
                ut_a = float(eval_1d_bern(a_arr[:, None], ua_q)[0])
                ut_b = float(eval_1d_bern(a_arr[:, None], ub_q)[0])
                c_jb = _bspline_subpatch_box_2d(cand, ua_q, ub_q, v0_c, v1_c)
                r_jb = _bspline_subpatch_box_2d(ref, ut_a, ut_b, v0_r, v1_r)
                if c_jb is None or r_jb is None:
                    interior_oriented_ok = False
                    break
                nc_q_lo, nc_q_hi = _iv_cross_vec3(c_jb[2], c_jb[3], c_jb[4], c_jb[5])
                nr_q_lo, nr_q_hi = _iv_cross_vec3(r_jb[2], r_jb[3], r_jb[4], r_jb[5])
                if (
                    _iv_oriented_angle_upper_vec3(nc_q_lo, nc_q_hi, nr_q_lo, nr_q_hi)
                    >= 0.5 * math.pi
                ):
                    interior_oriented_ok = False
                    break

    final_ang = rail_ang_bound if interior_oriented_ok else math.pi
    return worst_pos, final_ang, jac_lb


_CUBIC_BERNSTEIN_INV = np.asarray(
    (
        (1.0, 0.0, 0.0, 0.0),
        (-5.0 / 6.0, 3.0, -1.5, 1.0 / 3.0),
        (1.0 / 3.0, -1.5, 3.0, -5.0 / 6.0),
        (0.0, 0.0, 0.0, 1.0),
    ),
    dtype=np.float64,
)


def _closest_ref_surface_uv(
    ref: BSplineSurfacePatch,
    pt: np.ndarray,
    u_seed: float,
    v_seed: float,
    ru_min: float,
    ru_max: float,
    rv_min: float,
    rv_max: float,
    lock_u: bool,
    /,
) -> tuple[float, float]:
    ru = float(np.clip(u_seed, ru_min, ru_max))
    rv = float(np.clip(v_seed, rv_min, rv_max))
    for _ in range(12):
        rp, rdu, rdv, _ = _surface_point_and_normal(
            ref, np.asarray((ru, rv), dtype=np.float64)
        )
        diff = rp - pt
        if lock_u:
            denom = float(np.dot(rdv, rdv))
            if denom <= 1.0e-28:
                break
            rv_new = float(np.clip(rv - float(np.dot(diff, rdv)) / denom, rv_min, rv_max))
            if abs(rv_new - rv) <= 1.0e-14:
                return ru, rv_new
            rv = rv_new
        else:
            g0 = float(np.dot(diff, rdu))
            g1 = float(np.dot(diff, rdv))
            a00 = float(np.dot(rdu, rdu))
            a01 = float(np.dot(rdu, rdv))
            a11 = float(np.dot(rdv, rdv))
            det = a00 * a11 - a01 * a01
            if abs(det) <= 1.0e-28:
                break
            du_s = (a11 * g0 - a01 * g1) / det
            dv_s = (a00 * g1 - a01 * g0) / det
            ru_new = float(np.clip(ru - du_s, ru_min, ru_max))
            rv_new = float(np.clip(rv - dv_s, rv_min, rv_max))
            if abs(ru_new - ru) + abs(rv_new - rv) <= 1.0e-14:
                return ru_new, rv_new
            ru, rv = ru_new, rv_new
    return ru, rv


def _reparam_cubic_bezier_axis1(
    arr: np.ndarray, sub_a: float, sub_b: float, big_a: float, big_b: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Exact polynomial reparameterization of cubic Bezier array along axis 1 from
    ``[sub_a, sub_b]`` to ``[big_a, big_b]``, returning ``(val, rump_rad)``."""
    taus = [
        (big_a + (k / 3.0) * (big_b - big_a) - sub_a) / (sub_b - sub_a) for k in range(4)
    ]
    eval_mat = np.asarray(
        [
            [math.comb(3, j) * (tau**j) * ((1.0 - tau) ** (3 - j)) for j in range(4)]
            for tau in taus
        ],
        dtype=np.float64,
    )
    trans_mat = _CUBIC_BERNSTEIN_INV @ eval_mat  # (4, 4)
    val = contract("kj,uj...->uk...", trans_mat, arr)
    abs_val = contract("kj,uj...->uk...", np.abs(trans_mat), np.abs(arr))
    u_eps = 0.5 * float(np.finfo(np.float64).eps)
    gamma_k = (10.0 * u_eps) / (1.0 - 10.0 * u_eps)
    tiny = float(np.finfo(np.float64).tiny)
    rad = np.nextafter(gamma_k * abs_val + 10.0 * tiny, np.inf)
    return val, rad


def _eval_ribbon_single_span_bernstein(
    cand: BSplineSurfacePatch,
    ref: BSplineSurfacePatch,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    *,
    ru_min: float,
    ru_max: float,
    rv_min: float,
    rv_max: float,
    ref_v_interior: list[float],
    ref_v_all_breaks: list[float],
    cand_is_poly: bool,
    ref_is_poly: bool,
    pos_tol: float,
    ang_tol: float,
    w_start_u: np.ndarray | None,
    w_end_u: np.ndarray | None,
    u_grid_ref: np.ndarray | None,
) -> tuple[float, float, float, float, bool] | None:
    if (
        cand.u_degree != ref.u_degree
        or ref.v_degree != 3
        or w_start_u is None
        or w_end_u is None
        or u_grid_ref is None
    ):
        return None
    c_sub = _extract_single_bezier_subpatch(cand, ua, ub, va, vb)
    if c_sub is None:
        return None
    bc, wc = c_sub

    allow_u_reparam = ref.u_degree == 2 and cand.u_degree == 2
    um_box = 0.5 * (ua + ub)
    vm_box = 0.5 * (va + vb)
    u_grid33 = np.empty((3, 3), dtype=np.float64)
    w_grid33 = np.empty((3, 3), dtype=np.float64)
    grid_pos_lb = 0.0
    grid_ang_lb = 0.0
    for iu, u_c in enumerate((ua, um_box, ub)):
        ws = piecewise_linear_eval(u_c, u_grid_ref, w_start_u)
        we = piecewise_linear_eval(u_c, u_grid_ref, w_end_u)
        for iv, v_c in enumerate((va, vm_box, vb)):
            pt_c, _, _, cn_c = _surface_point_and_normal(
                cand, np.asarray((u_c, v_c), dtype=np.float64)
            )
            ru_c, rv_c = _closest_ref_surface_uv(
                ref,
                pt_c,
                u_c,
                (1.0 - v_c) * ws + v_c * we,
                ru_min,
                ru_max,
                rv_min,
                rv_max,
                not allow_u_reparam,
            )
            u_grid33[iu, iv] = ru_c
            w_grid33[iu, iv] = rv_c
            if allow_u_reparam:
                rp_c, _, _, rn_c = _surface_point_and_normal(
                    ref, np.asarray((ru_c, rv_c), dtype=np.float64)
                )
                grid_pos_lb = max(grid_pos_lb, float(np.linalg.norm(pt_c - rp_c)))
                grid_ang_lb = max(
                    grid_ang_lb,
                    math.atan2(
                        float(np.linalg.norm(np.cross(cn_c, rn_c))),
                        float(np.dot(cn_c, rn_c)),
                    ),
                )

    w_mid_dev = float(
        np.max(np.abs(w_grid33[:, 1] - 0.5 * (w_grid33[:, 0] + w_grid33[:, 2])))
    )
    u_mid_dev = float(
        np.max(np.abs(u_grid33[:, 1] - 0.5 * (u_grid33[:, 0] + u_grid33[:, 2])))
    )
    use_quad_r = w_mid_dev > 1.0e-11 or (allow_u_reparam and u_mid_dev > 1.0e-11)
    m2_inv = np.asarray(
        ((1.0, 0.0, 0.0), (-0.5, 2.0, -0.5), (0.0, 0.0, 1.0)), dtype=np.float64
    )
    if use_quad_r:
        u_grid = u_grid33
        w_grid = w_grid33
        if cand_is_poly or wc.shape[0] != 3:
            d_ctrl = np.ones((3, 3), dtype=np.float64)
        else:
            wc_r0 = wc[:, 0]
            wc_rm = (
                0.125 * wc[:, 0] + 0.375 * wc[:, 1] + 0.375 * wc[:, 2] + 0.125 * wc[:, 3]
            )
            wc_r1 = wc[:, -1]
            d_ctrl = np.stack((wc_r0, 2.0 * wc_rm - 0.5 * (wc_r0 + wc_r1), wc_r1), axis=1)
            if float(np.min(d_ctrl)) <= 0.0:
                return None
        d_s_eval = np.stack(
            (
                d_ctrl[0],
                0.25 * d_ctrl[0] + 0.5 * d_ctrl[1] + 0.25 * d_ctrl[2],
                d_ctrl[2],
            ),
            axis=0,
        )
        d_grid = np.stack(
            (
                d_s_eval[:, 0],
                0.25 * d_s_eval[:, 0] + 0.5 * d_s_eval[:, 1] + 0.25 * d_s_eval[:, 2],
                d_s_eval[:, 2],
            ),
            axis=1,
        )
        nw_ctrl = m2_inv @ (d_grid * w_grid) @ m2_inv.T
        u_ctrl_full = m2_inv @ u_grid @ m2_inv.T
    else:
        u_grid = u_grid33[:, (0, 2)]
        w_grid = w_grid33[:, (0, 2)]
        if cand_is_poly or wc.shape[0] != 3:
            d_ctrl = np.ones((3, 2), dtype=np.float64)
        else:
            d_ctrl = np.stack((wc[:, 0], wc[:, -1]), axis=1)
            if float(np.min(d_ctrl)) <= 0.0:
                return None
        d_grid = np.stack(
            (
                d_ctrl[0],
                0.25 * d_ctrl[0] + 0.5 * d_ctrl[1] + 0.25 * d_ctrl[2],
                d_ctrl[2],
            ),
            axis=0,
        )
        nw_ctrl = m2_inv @ (d_grid * w_grid)
        u_ctrl_full = m2_inv @ u_grid

    if allow_u_reparam:
        u_lo_r = max(ru_min, float(np.min(u_ctrl_full)))
        u_hi_r = min(ru_max, float(np.max(u_ctrl_full)))
        if u_hi_r - u_lo_r <= 1.0e-12:
            return None
        mu_ctrl = np.clip((u_ctrl_full - u_lo_r) / (u_hi_r - u_lo_r), 0.0, 1.0)
        id_col = np.asarray((0.0, 0.5, 1.0), dtype=np.float64)[:, None]
        mu_is_id = bool(np.max(np.abs(mu_ctrl - id_col)) <= 1.0e-12)
    else:
        u_lo_r, u_hi_r = ua, ub
        mu_ctrl = np.broadcast_to(
            np.asarray((0.0, 0.5, 1.0), dtype=np.float64)[:, None], d_ctrl.shape
        ).copy()
        mu_is_id = True

    use_poly_lam = cand_is_poly and ref_is_poly and mu_is_id
    w_ratios = nw_ctrl / d_ctrl
    w_lo = max(rv_min, float(np.min(w_ratios)))
    w_hi = min(rv_max, float(np.max(w_ratios)))
    if w_hi - w_lo <= 1.0e-12:
        return None

    knots_inside = [vk for vk in ref_v_interior if w_lo + 1.0e-12 < vk < w_hi - 1.0e-12]
    if len(knots_inside) > 1:
        return None
    p_shift = 0.5 * (np.min(bc, axis=(0, 1)) + np.max(bc, axis=(0, 1)))
    bc_sh_lo, bc_sh_hi = _iv_sub(bc, bc, p_shift[None, None, :], p_shift[None, None, :])
    hc_sh_lo, hc_sh_hi = _iv_mul(bc_sh_lo, bc_sh_hi, wc[:, :, None], wc[:, :, None])
    if not knots_inside:
        r_sub = _extract_single_bezier_subpatch(ref, u_lo_r, u_hi_r, w_lo, w_hi)
        if r_sub is None:
            return None
        br, wr = r_sub
        br_sh_lo, br_sh_hi = _iv_sub(
            br, br, p_shift[None, None, :], p_shift[None, None, :]
        )
        hr_sh_lo, hr_sh_hi = _iv_mul(br_sh_lo, br_sh_hi, wr[:, :, None], wr[:, :, None])
        wr_lo, wr_hi = wr, wr
    else:
        vk = knots_inside[0]
        vk_pos = ref_v_all_breaks.index(vk)
        vk_prev = ref_v_all_breaks[vk_pos - 1]
        vk_next = ref_v_all_breaks[vk_pos + 1]
        r1 = _extract_single_bezier_subpatch(ref, u_lo_r, u_hi_r, vk_prev, vk)
        r2 = _extract_single_bezier_subpatch(ref, u_lo_r, u_hi_r, vk, vk_next)
        if r1 is None or r2 is None:
            return None
        b1, w1 = r1
        b2, w2 = r2
        h1_sh = (b1 - p_shift[None, None, :]) * w1[:, :, None]
        h2_sh = (b2 - p_shift[None, None, :]) * w2[:, :, None]
        h1_env, h1_rad = _reparam_cubic_bezier_axis1(h1_sh, vk_prev, vk, w_lo, w_hi)
        h2_env, h2_rad = _reparam_cubic_bezier_axis1(h2_sh, vk, vk_next, w_lo, w_hi)
        w1_env, w1_rad = _reparam_cubic_bezier_axis1(w1, vk_prev, vk, w_lo, w_hi)
        w2_env, w2_rad = _reparam_cubic_bezier_axis1(w2, vk, vk_next, w_lo, w_hi)
        hr_sh_lo = np.nextafter(np.minimum(h1_env - h1_rad, h2_env - h2_rad), -np.inf)
        hr_sh_hi = np.nextafter(np.maximum(h1_env + h1_rad, h2_env + h2_rad), np.inf)
        wr_lo = np.nextafter(np.minimum(w1_env - w1_rad, w2_env - w2_rad), -np.inf)
        wr_hi = np.nextafter(np.maximum(w1_env + w1_rad, w2_env + w2_rad), np.inf)
        if float(np.min(wr_lo)) <= 0.0:
            return None

    n_ctrl = np.clip((nw_ctrl - w_lo * d_ctrl) / (w_hi - w_lo), 0.0, d_ctrl)
    deg_r_lam = n_ctrl.shape[1] - 1
    nr_lo, nr_hi = _iv_mul(
        float(deg_r_lam),
        float(deg_r_lam),
        *_iv_sub(n_ctrl[:, 1:], n_ctrl[:, 1:], n_ctrl[:, :-1], n_ctrl[:, :-1]),
    )
    dr_lo, dr_hi = _iv_mul(
        float(deg_r_lam),
        float(deg_r_lam),
        *_iv_sub(d_ctrl[:, 1:], d_ctrl[:, 1:], d_ctrl[:, :-1], d_ctrl[:, :-1]),
    )
    dm1_lo, dm1_hi = _iv_bernstein_mul_2d(nr_lo, nr_hi, d_ctrl, d_ctrl)
    dm2_lo, dm2_hi = _iv_bernstein_mul_2d(n_ctrl, n_ctrl, dr_lo, dr_hi)
    dlam_lo, dlam_hi = _iv_sub(dm1_lo, dm1_hi, dm2_lo, dm2_hi)
    if mu_is_id:
        if float(np.min(dlam_lo)) <= 1.0e-12:
            return None
    else:
        mus_lo, mus_hi = _iv_mul(
            2.0, 2.0, *_iv_sub(mu_ctrl[1:], mu_ctrl[1:], mu_ctrl[:-1], mu_ctrl[:-1])
        )
        mur_lo, mur_hi = _iv_mul(
            float(deg_r_lam),
            float(deg_r_lam),
            *_iv_sub(mu_ctrl[:, 1:], mu_ctrl[:, 1:], mu_ctrl[:, :-1], mu_ctrl[:, :-1]),
        )
        ns_lo, ns_hi = _iv_mul(
            2.0, 2.0, *_iv_sub(n_ctrl[1:], n_ctrl[1:], n_ctrl[:-1], n_ctrl[:-1])
        )
        ds_lo, ds_hi = _iv_mul(
            2.0, 2.0, *_iv_sub(d_ctrl[1:], d_ctrl[1:], d_ctrl[:-1], d_ctrl[:-1])
        )
        lams_a_lo, lams_a_hi = _iv_bernstein_mul_2d(ns_lo, ns_hi, d_ctrl, d_ctrl)
        lams_b_lo, lams_b_hi = _iv_bernstein_mul_2d(n_ctrl, n_ctrl, ds_lo, ds_hi)
        lams_lo, lams_hi = _iv_sub(lams_a_lo, lams_a_hi, lams_b_lo, lams_b_hi)
        j1_lo, j1_hi = _iv_bernstein_mul_2d(mus_lo, mus_hi, dlam_lo, dlam_hi)
        j2_lo, j2_hi = _iv_bernstein_mul_2d(mur_lo, mur_hi, lams_lo, lams_hi)
        tgt_ju = max(j1_lo.shape[0] - 1, j2_lo.shape[0] - 1)
        tgt_jv = max(j1_lo.shape[1] - 1, j2_lo.shape[1] - 1)
        j1e_lo, j1e_hi = _iv_bernstein_elevate_2d(j1_lo, j1_hi, tgt_ju, tgt_jv)
        j2e_lo, j2e_hi = _iv_bernstein_elevate_2d(j2_lo, j2_hi, tgt_ju, tgt_jv)
        jdet_lo, _ = _iv_sub(j1e_lo, j1e_hi, j2e_lo, j2e_hi)
        if float(np.min(jdet_lo)) <= 1.0e-12:
            return None

    m_lo, m_hi = _iv_sub(d_ctrl, d_ctrl, n_ctrl, n_ctrl)
    n2_lo, n2_hi = _iv_bernstein_mul_2d(n_ctrl, n_ctrl, n_ctrl, n_ctrl)
    m2_lo, m2_hi = _iv_bernstein_mul_2d(m_lo, m_hi, m_lo, m_hi)
    bv0_lo, bv0_hi = _iv_bernstein_mul_2d(m2_lo, m2_hi, m_lo, m_hi)
    bv1_lo, bv1_hi = _iv_mul(
        3.0, 3.0, *_iv_bernstein_mul_2d(m2_lo, m2_hi, n_ctrl, n_ctrl)
    )
    bv2_lo, bv2_hi = _iv_mul(3.0, 3.0, *_iv_bernstein_mul_2d(m_lo, m_hi, n2_lo, n2_hi))
    bv3_lo, bv3_hi = _iv_bernstein_mul_2d(n2_lo, n2_hi, n_ctrl, n_ctrl)
    bvs = ((bv0_lo, bv0_hi), (bv1_lo, bv1_hi), (bv2_lo, bv2_hi), (bv3_lo, bv3_hi))

    if mu_is_id:
        h_terms_lo: list[np.ndarray] = []
        h_terms_hi: list[np.ndarray] = []
        w_terms_lo: list[np.ndarray] = []
        w_terms_hi: list[np.ndarray] = []
        for k_v in range(4):
            bv_lo, bv_hi = bvs[k_v]
            ht_lo, ht_hi = _iv_bernstein_mul_2d(
                hr_sh_lo[:, k_v : k_v + 1, :],
                hr_sh_hi[:, k_v : k_v + 1, :],
                bv_lo[:, :, None],
                bv_hi[:, :, None],
            )
            h_terms_lo.append(ht_lo)
            h_terms_hi.append(ht_hi)
            if not use_poly_lam:
                wt_lo, wt_hi = _iv_bernstein_mul_2d(
                    wr_lo[:, k_v : k_v + 1], wr_hi[:, k_v : k_v + 1], bv_lo, bv_hi
                )
                w_terms_lo.append(wt_lo)
                w_terms_hi.append(wt_hi)
        hhat_lo, hhat_hi = _iv_sum(
            np.stack(h_terms_lo, axis=0), np.stack(h_terms_hi, axis=0), 0
        )
    else:
        bu_lo, bu_hi = _iv_bernstein_basis_2d(mu_ctrl, mu_ctrl, 2)
        h_terms_lo = []
        h_terms_hi = []
        w_terms_lo = []
        w_terms_hi = []
        for i_u in range(3):
            hu_row_lo: list[np.ndarray] = []
            hu_row_hi: list[np.ndarray] = []
            wu_row_lo: list[np.ndarray] = []
            wu_row_hi: list[np.ndarray] = []
            for k_v in range(4):
                bv_lo, bv_hi = bvs[k_v]
                hl_k, hh_k = _iv_mul(
                    hr_sh_lo[i_u, k_v][None, None, :],
                    hr_sh_hi[i_u, k_v][None, None, :],
                    bv_lo[:, :, None],
                    bv_hi[:, :, None],
                )
                hu_row_lo.append(hl_k)
                hu_row_hi.append(hh_k)
                wl_k, wh_k = _iv_mul(wr_lo[i_u, k_v], wr_hi[i_u, k_v], bv_lo, bv_hi)
                wu_row_lo.append(wl_k)
                wu_row_hi.append(wh_k)
            hui_lo, hui_hi = _iv_sum(
                np.stack(hu_row_lo, axis=0), np.stack(hu_row_hi, axis=0), 0
            )
            wui_lo, wui_hi = _iv_sum(
                np.stack(wu_row_lo, axis=0), np.stack(wu_row_hi, axis=0), 0
            )
            ht_lo, ht_hi = _iv_bernstein_mul_2d(
                hui_lo, hui_hi, bu_lo[i_u][:, :, None], bu_hi[i_u][:, :, None]
            )
            wt_lo, wt_hi = _iv_bernstein_mul_2d(wui_lo, wui_hi, bu_lo[i_u], bu_hi[i_u])
            h_terms_lo.append(ht_lo)
            h_terms_hi.append(ht_hi)
            w_terms_lo.append(wt_lo)
            w_terms_hi.append(wt_hi)
        hhat_lo, hhat_hi = _iv_sum(
            np.stack(h_terms_lo, axis=0), np.stack(h_terms_hi, axis=0), 0
        )

    deg_u_hat = hhat_lo.shape[0] - 1
    deg_v_hat = hhat_lo.shape[1] - 1
    if use_poly_lam:
        hc_elev_lo, hc_elev_hi = _iv_bernstein_elevate_2d(
            hc_sh_lo, hc_sh_hi, deg_u_hat, deg_v_hat
        )
        e_lo, e_hi = _iv_sub(hc_elev_lo, hc_elev_hi, hhat_lo, hhat_hi)
        pos_ub = float(np.max(_iv_vector_norm_upper(e_lo, e_hi)))
        what_lo = np.ones((deg_u_hat + 1, deg_v_hat + 1), dtype=np.float64)
        what_hi = what_lo
        dprod_lo = np.ones((1, 1), dtype=np.float64)
        dprod_hi = dprod_lo
    else:
        what_lo, what_hi = _iv_sum(
            np.stack(w_terms_lo, axis=0), np.stack(w_terms_hi, axis=0), 0
        )
        dprod_lo, dprod_hi = _iv_bernstein_mul_2d(wc, wc, what_lo, what_hi)
        d_min = float(np.min(dprod_lo))
        if d_min <= 0.0 or not math.isfinite(d_min):
            return None
        lhs_lo, lhs_hi = _iv_bernstein_mul_2d(
            hc_sh_lo, hc_sh_hi, what_lo[:, :, None], what_hi[:, :, None]
        )
        rhs_lo, rhs_hi = _iv_bernstein_mul_2d(
            wc[:, :, None], wc[:, :, None], hhat_lo, hhat_hi
        )
        e_lo, e_hi = _iv_sub(lhs_lo, lhs_hi, rhs_lo, rhs_hi)
        pos_ub = math.nextafter(
            float(np.max(_iv_vector_norm_upper(e_lo, e_hi))) / d_min, math.inf
        )

    e_pu, e_pv = e_lo.shape[0] - 1, e_lo.shape[1] - 1
    es_lo, es_hi = _iv_mul(
        float(e_pu), float(e_pu), *_iv_sub(e_lo[1:], e_hi[1:], e_lo[:-1], e_hi[:-1])
    )
    er_lo, er_hi = _iv_mul(
        float(e_pv),
        float(e_pv),
        *_iv_sub(e_lo[:, 1:], e_hi[:, 1:], e_lo[:, :-1], e_hi[:, :-1]),
    )
    esb_lo, esb_hi = np.min(es_lo, axis=(0, 1)), np.max(es_hi, axis=(0, 1))
    erb_lo, erb_hi = np.min(er_lo, axis=(0, 1)), np.max(er_hi, axis=(0, 1))
    if use_poly_lam:
        ds_q_lo, ds_q_hi = esb_lo, esb_hi
        dr_q_lo, dr_q_hi = erb_lo, erb_hi
    else:
        d_min = float(np.min(dprod_lo))
        d_max = float(np.max(dprod_hi))
        d_pu, d_pv = dprod_lo.shape[0] - 1, dprod_lo.shape[1] - 1
        dps_lo, dps_hi = _iv_mul(
            float(d_pu),
            float(d_pu),
            *_iv_sub(dprod_lo[1:], dprod_hi[1:], dprod_lo[:-1], dprod_hi[:-1]),
        )
        dpr_lo, dpr_hi = _iv_mul(
            float(d_pv),
            float(d_pv),
            *_iv_sub(
                dprod_lo[:, 1:], dprod_hi[:, 1:], dprod_lo[:, :-1], dprod_hi[:, :-1]
            ),
        )
        eb_lo, eb_hi = np.min(e_lo, axis=(0, 1)), np.max(e_hi, axis=(0, 1))
        num_s_lo, num_s_hi = _iv_sub(
            *_iv_mul(d_min, d_max, esb_lo, esb_hi),
            *_iv_mul(float(np.min(dps_lo)), float(np.max(dps_hi)), eb_lo, eb_hi),
        )
        num_r_lo, num_r_hi = _iv_sub(
            *_iv_mul(d_min, d_max, erb_lo, erb_hi),
            *_iv_mul(float(np.min(dpr_lo)), float(np.max(dpr_hi)), eb_lo, eb_hi),
        )
        d2_lo = math.nextafter(d_min * d_min, -math.inf)
        d2_hi = math.nextafter(d_max * d_max, math.inf)
        if d2_lo <= 0.0:
            return None
        inv_d2_lo = math.nextafter(1.0 / d2_hi, -math.inf)
        inv_d2_hi = math.nextafter(1.0 / d2_lo, math.inf)
        ds_q_lo, ds_q_hi = _iv_mul(inv_d2_lo, inv_d2_hi, num_s_lo, num_s_hi)
        dr_q_lo, dr_q_hi = _iv_mul(inv_d2_lo, inv_d2_hi, num_r_lo, num_r_hi)

    c_jb_loc = _iv_bezier_rational_jet_box_2d(hc_sh_lo, hc_sh_hi, wc, wc, 1.0, 1.0)
    nc_lo, nc_hi = _iv_bernstein_rational_normal_2d(
        hc_sh_lo, hc_sh_hi, wc, wc, cand_is_poly
    )
    ang_ub = math.pi
    if c_jb_loc is not None:
        wc_max = float(np.max(wc))
        wc2_hi = math.nextafter(wc_max * wc_max, math.inf)
        wc4_hi = 1.0 if cand_is_poly else math.nextafter(wc2_hi * wc2_hi, math.inf)
        l_qc = math.nextafter(_iv_box_norm_lower_3(nc_lo, nc_hi) / wc4_hi, -math.inf)
        dn1_lo, dn1_hi = _iv_cross_vec3(ds_q_lo, ds_q_hi, c_jb_loc[4], c_jb_loc[5])
        dn2_lo, dn2_hi = _iv_cross_vec3(c_jb_loc[2], c_jb_loc[3], dr_q_lo, dr_q_hi)
        dn3_lo, dn3_hi = _iv_cross_vec3(ds_q_lo, ds_q_hi, dr_q_lo, dr_q_hi)
        u1 = float(_iv_vector_norm_upper(dn1_lo, dn1_hi))
        u2 = float(_iv_vector_norm_upper(dn2_lo, dn2_hi))
        u3 = float(_iv_vector_norm_upper(dn3_lo, dn3_hi))
        u_dn = math.nextafter(math.nextafter(u1 + u2, math.inf) + u3, math.inf)
        if l_qc > 0.0 and u_dn < l_qc:
            ang_ub = math.nextafter(
                math.asin(min(1.0, math.nextafter(u_dn / l_qc, math.inf))),
                math.inf,
            )
    if pos_ub <= pos_tol and ang_ub > 0.8 * ang_tol:
        nh_lo, nh_hi = _iv_bernstein_rational_normal_2d(
            hhat_lo, hhat_hi, what_lo, what_hi, use_poly_lam
        )
        ang_ub = min(ang_ub, _certify_2d_normal_field_angle(nc_lo, nc_hi, nh_lo, nh_hi))
    if knots_inside:
        w_spread_u = max(float(np.ptp(w_grid[:, 0])), float(np.ptp(w_grid[:, -1])))
        w_spread_v = float(np.max(w_grid[:, -1] - w_grid[:, 0]))
        split_u_pref = w_spread_u > w_spread_v
    else:
        split_u_pref = (ub - ua) >= (vb - va)
    return pos_ub, ang_ub, grid_pos_lb, grid_ang_lb, split_u_pref


def _eval_ribbon_box_mvt_fallback(
    cand: BSplineSurfacePatch,
    ref: BSplineSurfacePatch,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    *,
    cp: np.ndarray,
    cdu: np.ndarray,
    cdv: np.ndarray,
    rp: np.ndarray,
    rdu: np.ndarray,
    rdv: np.ndarray,
    ru0: float,
    rv0: float,
    ru_min: float,
    ru_max: float,
    rv_min: float,
    rv_max: float,
    ref_v_interior: list[float],
    pos_lb: float,
    ang_lb: float,
) -> tuple[float, float, float, float, bool]:
    hu = 0.5 * (ub - ua)
    hv = 0.5 * (vb - va)
    a00 = float(np.dot(rdu, rdu))
    a01 = float(np.dot(rdu, rdv))
    a11 = float(np.dot(rdv, rdv))
    det = a00 * a11 - a01 * a01
    if abs(det) <= 1.0e-28:
        return float("inf"), math.pi, pos_lb, ang_lb, False
    rhs_u0, rhs_u1 = float(np.dot(cdu, rdu)), float(np.dot(cdu, rdv))
    rhs_v0, rhs_v1 = float(np.dot(cdv, rdu)), float(np.dot(cdv, rdv))
    j_uu = (a11 * rhs_u0 - a01 * rhs_u1) / det
    j_vu = (a00 * rhs_u1 - a01 * rhs_u0) / det
    j_uv = (a11 * rhs_v0 - a01 * rhs_v1) / det
    j_vv = (a00 * rhs_v1 - a01 * rhs_v0) / det
    ru_rad = math.nextafter(abs(j_uu) * hu + abs(j_uv) * hv, math.inf)
    rv_rad = math.nextafter(abs(j_vu) * hu + abs(j_vv) * hv, math.inf)
    ru_lo = math.nextafter(ru0 - ru_rad, -math.inf)
    ru_hi = math.nextafter(ru0 + ru_rad, math.inf)
    rv_lo = math.nextafter(rv0 - rv_rad, -math.inf)
    rv_hi = math.nextafter(rv0 + rv_rad, math.inf)
    if ru_lo < ru_min or ru_hi > ru_max or rv_lo < rv_min or rv_hi > rv_max:
        scale_u = 1.0
        if ru_rad > 0.0:
            room_u = min(ru0 - ru_min, ru_max - ru0)
            scale_u = max(0.0, min(1.0, room_u / (ru_rad * (1.0 + 1.0e-12))))
        scale_v = 1.0
        if rv_rad > 0.0:
            room_v = min(rv0 - rv_min, rv_max - rv0)
            scale_v = max(0.0, min(1.0, room_v / (rv_rad * (1.0 + 1.0e-12))))
        j_uu *= scale_u
        j_uv *= scale_u
        j_vu *= scale_v
        j_vv *= scale_v
        ru_rad = math.nextafter(abs(j_uu) * hu + abs(j_uv) * hv, math.inf)
        rv_rad = math.nextafter(abs(j_vu) * hu + abs(j_vv) * hv, math.inf)
        ru_lo = max(ru_min, math.nextafter(ru0 - ru_rad, -math.inf))
        ru_hi = min(ru_max, math.nextafter(ru0 + ru_rad, math.inf))
        rv_lo = max(rv_min, math.nextafter(rv0 - rv_rad, -math.inf))
        rv_hi = min(rv_max, math.nextafter(rv0 + rv_rad, math.inf))

    c_jb = _bspline_subpatch_box_2d(cand, ua, ub, va, vb)
    r_jb = _bspline_subpatch_box_2d(ref, ru_lo, ru_hi, rv_lo, rv_hi)
    if c_jb is None or r_jb is None:
        return float("inf"), math.pi, pos_lb, ang_lb, False
    _, _, csu_lo, csu_hi, csv_lo, csv_hi = c_jb
    _, _, rsu_lo, rsu_hi, rsv_lo, rsv_hi = r_jb

    d0_lo, d0_hi = _iv_sub(cp, cp, rp, rp)
    ru_term_u_lo, ru_term_u_hi = _iv_mul(j_uu, j_uu, rsu_lo, rsu_hi)
    rv_term_u_lo, rv_term_u_hi = _iv_mul(j_vu, j_vu, rsv_lo, rsv_hi)
    rdu_comp_lo, rdu_comp_hi = _iv_sum(
        np.stack((ru_term_u_lo, rv_term_u_lo), axis=0),
        np.stack((ru_term_u_hi, rv_term_u_hi), axis=0),
        0,
    )
    du_diff_lo, du_diff_hi = _iv_sub(csu_lo, csu_hi, rdu_comp_lo, rdu_comp_hi)

    ru_term_v_lo, ru_term_v_hi = _iv_mul(j_uv, j_uv, rsu_lo, rsu_hi)
    rv_term_v_lo, rv_term_v_hi = _iv_mul(j_vv, j_vv, rsv_lo, rsv_hi)
    rdv_comp_lo, rdv_comp_hi = _iv_sum(
        np.stack((ru_term_v_lo, rv_term_v_lo), axis=0),
        np.stack((ru_term_v_hi, rv_term_v_hi), axis=0),
        0,
    )
    dv_diff_lo, dv_diff_hi = _iv_sub(csv_lo, csv_hi, rdv_comp_lo, rdv_comp_hi)

    hu_lo, hu_hi = _iv_mul(-hu, hu, du_diff_lo, du_diff_hi)
    hv_lo, hv_hi = _iv_mul(-hv, hv, dv_diff_lo, dv_diff_hi)
    tot_lo, tot_hi = _iv_sum(
        np.stack((d0_lo, hu_lo, hv_lo), axis=0),
        np.stack((d0_hi, hu_hi, hv_hi), axis=0),
        0,
    )
    pos_ub = float(_iv_vector_norm_upper(tot_lo, tot_hi))
    nc_lo, nc_hi = _iv_cross_vec3(csu_lo, csu_hi, csv_lo, csv_hi)
    nr_lo, nr_hi = _iv_cross_vec3(rsu_lo, rsu_hi, rsv_lo, rsv_hi)
    ang_ub = _iv_oriented_angle_upper_vec3(nc_lo, nc_hi, nr_lo, nr_hi)
    straddles_v_knot = any(
        rv_lo + 1.0e-12 < vk < rv_hi - 1.0e-12 for vk in ref_v_interior
    )
    err_u = float(_iv_vector_norm_upper(hu_lo, hu_hi))
    err_v = float(_iv_vector_norm_upper(hv_lo, hv_hi))
    split_u = abs(j_vu) * hu >= abs(j_vv) * hv if straddles_v_knot else err_u >= err_v
    return pos_ub, ang_ub, pos_lb, ang_lb, split_u


def _seed_ribbon_cert_v_breaks(
    cand: BSplineSurfacePatch,
    ref_v_interior: list[float],
    w_start_u: np.ndarray | None,
    w_end_u: np.ndarray | None,
    u_grid_ref: np.ndarray | None,
    /,
) -> list[float]:
    v_kn_c = np.asarray(cand.v_knots, dtype=np.float64)
    v_break_set = {
        float(k) for k in v_kn_c[cand.v_degree : cand.control_points.shape[1] + 1]
    }
    if w_start_u is not None and w_end_u is not None and u_grid_ref is not None:
        for vk in ref_v_interior:
            t_cands = [
                (vk - float(ws_i)) / (float(we_i) - float(ws_i))
                for ws_i, we_i in zip(w_start_u, w_end_u, strict=True)
                if float(we_i) > float(ws_i) + 1.0e-12
            ]
            if t_cands:
                for t_pre in (min(t_cands), max(t_cands)):
                    if 5.0e-3 < t_pre < 1.0 - 5.0e-3 and all(
                        abs(t_pre - ex) > 5.0e-3 for ex in v_break_set
                    ):
                        v_break_set.add(t_pre)
    v_clean: list[float] = []
    for vb_k in sorted(v_break_set):
        if not v_clean or vb_k > v_clean[-1] + 1.0e-9:
            v_clean.append(vb_k)
    if v_clean[-1] < 1.0:
        v_clean[-1] = 1.0
    return v_clean


def _certify_bspline_ribbon_against_reference(
    cand: BSplineSurfacePatch,
    ref: BSplineSurfacePatch,
    *,
    pos_tol: float,
    ang_tol: float,
    u_map_init: str = "closest_u",
    w_start_u: np.ndarray | None = None,
    w_end_u: np.ndarray | None = None,
    u_grid_ref: np.ndarray | None = None,
    max_splits: int = 768,
) -> tuple[float, float, float]:
    """Continuous whole-domain certification of ``cand`` against ``ref``.

    Uses exact 2D Bernstein polynomial composition on single-span boxes with
    outward-rounded 2D Mean Value Form fallback across knot transitions.
    """
    jac_lb = _certify_bspline_jacobian_lower_bound(cand)
    if jac_lb <= 0.0:
        return float("inf"), math.pi, 0.0

    if u_map_init == "closest_u" and ref.u_degree == 2 and cand.u_degree in (4, 5):
        return _certify_quartic_against_rational_exact_2d(
            cand, ref, pos_tol=pos_tol, jac_lb=jac_lb
        )

    ref_u_kn = np.asarray(ref.u_knots, dtype=np.float64)
    ref_v_kn = np.asarray(ref.v_knots, dtype=np.float64)
    ru_min = float(ref_u_kn[ref.u_degree])
    ru_max = float(ref_u_kn[ref.control_points.shape[0]])
    rv_min = float(ref_v_kn[ref.v_degree])
    rv_max = float(ref_v_kn[ref.control_points.shape[1]])
    ref_v_interior = sorted(
        {
            float(k)
            for k in ref_v_kn[ref.v_degree + 1 : ref.control_points.shape[1]]
            if rv_min + 1.0e-12 < float(k) < rv_max - 1.0e-12
        }
    )
    ref_v_all_breaks = [rv_min, *ref_v_interior, rv_max]
    cand_is_poly = bool(
        np.max(np.abs(np.asarray(cand.weights, dtype=np.float64) - 1.0)) <= 1.0e-14
    )
    ref_is_poly = bool(
        np.max(np.abs(np.asarray(ref.weights, dtype=np.float64) - 1.0)) <= 1.0e-14
    )

    def box_bounds(
        ua: float, ub: float, va: float, vb: float
    ) -> tuple[float, float, float, float, bool]:
        um = 0.5 * (ua + ub)
        vm = 0.5 * (va + vb)
        cp, cdu, cdv, cn = _surface_point_and_normal(
            cand, np.asarray((um, vm), dtype=np.float64)
        )
        if w_start_u is not None and w_end_u is not None and u_grid_ref is not None:
            ws = piecewise_linear_eval(um, u_grid_ref, w_start_u)
            we = piecewise_linear_eval(um, u_grid_ref, w_end_u)
            v_guess = (1.0 - vm) * ws + vm * we
        else:
            v_guess = vm
        ru0, rv0 = _closest_ref_surface_uv(
            ref, cp, um, v_guess, ru_min, ru_max, rv_min, rv_max, False
        )
        rp, rdu, rdv, rn = _surface_point_and_normal(
            ref, np.asarray((ru0, rv0), dtype=np.float64)
        )
        pos_lb = float(np.linalg.norm(cp - rp))
        ang_lb = math.atan2(
            float(np.linalg.norm(np.cross(cn, rn))), float(np.dot(cn, rn))
        )
        exact_pair = _eval_ribbon_single_span_bernstein(
            cand,
            ref,
            ua,
            ub,
            va,
            vb,
            ru_min=ru_min,
            ru_max=ru_max,
            rv_min=rv_min,
            rv_max=rv_max,
            ref_v_interior=ref_v_interior,
            ref_v_all_breaks=ref_v_all_breaks,
            cand_is_poly=cand_is_poly,
            ref_is_poly=ref_is_poly,
            pos_tol=pos_tol,
            ang_tol=ang_tol,
            w_start_u=w_start_u,
            w_end_u=w_end_u,
            u_grid_ref=u_grid_ref,
        )
        if exact_pair is not None:
            return (
                exact_pair[0],
                exact_pair[1],
                max(pos_lb, exact_pair[2]),
                max(ang_lb, exact_pair[3]),
                exact_pair[4],
            )
        return _eval_ribbon_box_mvt_fallback(
            cand,
            ref,
            ua,
            ub,
            va,
            vb,
            cp=cp,
            cdu=cdu,
            cdv=cdv,
            rp=rp,
            rdu=rdu,
            rdv=rdv,
            ru0=ru0,
            rv0=rv0,
            ru_min=ru_min,
            ru_max=ru_max,
            rv_min=rv_min,
            rv_max=rv_max,
            ref_v_interior=ref_v_interior,
            pos_lb=pos_lb,
            ang_lb=ang_lb,
        )

    v_clean = _seed_ribbon_cert_v_breaks(
        cand, ref_v_interior, w_start_u, w_end_u, u_grid_ref
    )
    u_breaks = [0.0, 0.5, 1.0]
    heap: list[tuple[float, int, float, float, float, float, float, float, bool]] = []
    finished_pos = 0.0
    finished_ang = 0.0
    cnt = 0
    best_pos_lb = 0.0
    best_ang_lb = 0.0
    for ui in range(len(u_breaks) - 1):
        for vi in range(len(v_clean) - 1):
            ua, ub = u_breaks[ui], u_breaks[ui + 1]
            va, vb = v_clean[vi], v_clean[vi + 1]
            if vb - va <= 1.0e-14:
                continue
            pub, aub, plb, alb, su_flag = box_bounds(ua, ub, va, vb)
            best_pos_lb = max(best_pos_lb, plb)
            best_ang_lb = max(best_ang_lb, alb)
            if best_pos_lb > pos_tol or best_ang_lb > ang_tol:
                return max(pub, best_pos_lb), max(aub, best_ang_lb), jac_lb
            prio = max(pub / max(1.0e-15, pos_tol), aub / max(1.0e-15, ang_tol))
            heapq.heappush(heap, (-prio, cnt, ua, ub, va, vb, pub, aub, su_flag))
            cnt += 1

    for _ in range(max_splits):
        if not heap:
            break
        neg_prio, _, ua, ub, va, vb, pub, aub, su_flag = heap[0]
        if pub <= max(0.8 * pos_tol, 1.05 * best_pos_lb) and aub <= max(
            0.8 * ang_tol, 1.05 * best_ang_lb
        ):
            break
        if best_pos_lb > pos_tol or best_ang_lb > ang_tol or -neg_prio <= 0.0:
            break
        heapq.heappop(heap)
        can_u = (ub - ua) > 1.0e-7
        can_v = (vb - va) > 1.0e-7
        if (su_flag and can_u) or (not can_v and can_u):
            um = 0.5 * (ua + ub)
            children = ((ua, um, va, vb), (um, ub, va, vb))
        elif can_v:
            vm = 0.5 * (va + vb)
            children = ((ua, ub, va, vm), (ua, ub, vm, vb))
        else:
            finished_pos = max(finished_pos, pub)
            finished_ang = max(finished_ang, aub)
            continue
        for cua, cub, cva, cvb in children:
            cpub, caub, cplb, calb, csu = box_bounds(cua, cub, cva, cvb)
            best_pos_lb = max(best_pos_lb, cplb)
            best_ang_lb = max(best_ang_lb, calb)
            cprio = max(cpub / max(1.0e-15, pos_tol), caub / max(1.0e-15, ang_tol))
            heapq.heappush(heap, (-cprio, cnt, cua, cub, cva, cvb, cpub, caub, csu))
            cnt += 1

    final_pos = max(finished_pos, max((item[6] for item in heap), default=0.0))
    final_ang = max(finished_ang, max((item[7] for item in heap), default=0.0))
    return final_pos, final_ang, jac_lb


def _certify_bspline_sphere_radial_error(
    patch: BSplineSurfacePatch, center: np.ndarray, radius: float, /
) -> float:
    """Continuous whole-domain upper bound on ``sup | ||S(u,v) - center||_2 - radius |``.

    Uses exact 2D Bernstein squared-radius polynomial ``Q(u, v) = ||S - C||^2 - R^2``
    so control-polygon curvature protrusion cancels identically.
    """
    spans = _bspline_bezier_spans_2d(patch)
    if not spans or radius <= 0.0:
        return float("inf")
    r_sq_lo = math.nextafter(radius * radius, -math.inf)
    r_sq_hi = math.nextafter(radius * radius, math.inf)
    worst = 0.0
    for _, _, _, _, bc, bw in spans:
        if float(np.max(np.abs(bw - 1.0))) > 1.0e-12:
            return float("inf")
        d_lo, d_hi = _iv_sub(bc, bc, center[None, None, :], center[None, None, :])
        r2_lo, r2_hi = _iv_bernstein_dot_2d(d_lo, d_hi, d_lo, d_hi)
        rsq_lo_arr = np.full_like(r2_lo, r_sq_lo)
        rsq_hi_arr = np.full_like(r2_hi, r_sq_hi)
        q_lo, q_hi = _iv_sub(r2_lo, r2_hi, rsq_lo_arr, rsq_hi_arr)

        def q_box_err(
            qlo: np.ndarray, qhi: np.ndarray, r2l: np.ndarray
        ) -> tuple[float, float]:
            r2_min = float(np.min(r2l))
            if not math.isfinite(r2_min) or r2_min < 0.0:
                r_min = 0.0
            else:
                r_min = math.nextafter(math.sqrt(r2_min), -math.inf)
            denom = math.nextafter(max(0.0, r_min) + radius, -math.inf)
            if denom <= 0.0:
                return float("inf"), 0.0
            q_abs = float(np.max(np.maximum(np.abs(qlo), np.abs(qhi))))
            ub = math.nextafter(q_abs / denom, math.inf)
            q_mid = 0.5 * (qlo + qhi)
            corners = np.asarray(
                (q_mid[0, 0], q_mid[0, -1], q_mid[-1, 0], q_mid[-1, -1]),
                dtype=np.float64,
            )
            lb = float(np.max(np.abs(corners))) / (2.0 * radius)
            return ub, lb

        heap: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray]] = []
        ub0, best_lb = q_box_err(q_lo, q_hi, r2_lo)
        heapq.heappush(heap, (-ub0, 0, q_lo, q_hi, r2_lo))
        cnt = 1
        for _ in range(16):
            neg_ub, _, qlo, qhi, r2l = heap[0]
            if -neg_ub <= max(1.0e-12, 1.05 * best_lb):
                break
            heapq.heappop(heap)
            (ql1, qh1), (ql2, qh2) = _iv_split_bezier_2d(qlo, qhi, 0)
            (r1, _), (r2, _) = _iv_split_bezier_2d(r2l, r2l, 0)
            for sql, sqh, sr in ((ql1, qh1, r1), (ql2, qh2, r2)):
                (al, ah), (bl, bh) = _iv_split_bezier_2d(sql, sqh, 1)
                (ra, _), (rb, _) = _iv_split_bezier_2d(sr, sr, 1)
                for cql, cqh, cr in ((al, ah, ra), (bl, bh, rb)):
                    cub, clb = q_box_err(cql, cqh, cr)
                    best_lb = max(best_lb, clb)
                    heapq.heappush(heap, (-cub, cnt, cql, cqh, cr))
                    cnt += 1
        worst = max(worst, -heap[0][0])
    return worst


def _convert_and_recertify_quartic_ribbon(
    td: _TracedEdgeData,
    policy: CertifiedApproximationPolicy,
    /,
    *,
    required: bool,
) -> tuple[bool, str]:
    """Convert ``td.surface`` to polynomial degree-(5 or 4, v_deg) and continuously recertify.

    Uses exact-G2 quintic cross-sections (u_degree=5) when ``policy.max_degree >= 5`` and
    quartic cross-sections (u_degree=4) when ``policy.max_degree == 4``. Combines successive
    error bounds by SUM (triangle inequality) and verifies ``policy`` limits.
    """
    if td.profile != "circular_g1" or td.quartic_converted:
        return True, ""
    if policy.max_degree < 4:
        if required:
            return (
                False,
                f"Polynomial circular ribbon conversion (u_degree>=4) exceeds policy.max_degree={policy.max_degree}.",
            )
        return False, ""
    rat_surf = td.surface
    if policy.max_degree >= 5:
        q_surf, station_err = _convert_ribbon_to_quintic_cross_section(rat_surf)
        expected_u_deg = 5
    else:
        q_surf, station_err = _convert_ribbon_to_quartic_cross_section(rat_surf)
        expected_u_deg = 4
    if not math.isfinite(station_err) or q_surf.u_degree != expected_u_deg:
        return (
            False,
            f"Failed to convert rational circular ribbon to degree-{expected_u_deg} polynomial.",
        )
    pos_diff, ang_diff, jac_lb = _certify_bspline_ribbon_against_reference(
        q_surf,
        rat_surf,
        pos_tol=max(1.0e-12, policy.position_tolerance - td.pos_bound),
        ang_tol=max(1.0e-12, policy.angular_tolerance - td.g1_bound),
        u_map_init="closest_u",
    )
    new_pos = td.pos_bound + pos_diff
    new_ang = td.g1_bound + ang_diff
    if (
        not (math.isfinite(new_pos) and math.isfinite(new_ang) and jac_lb > 0.0)
        or new_pos > policy.position_tolerance
        or new_ang > policy.angular_tolerance
        or _check_policy_patch_limits((q_surf,), policy) is not None
    ):
        return (
            False,
            f"Degree-{expected_u_deg} ribbon conversion exceeded policy after continuous recertification: "
            f"pos={new_pos:.3e} (tol={policy.position_tolerance:.3e}), "
            f"ang={new_ang:.3e} (tol={policy.angular_tolerance:.3e}), jac_lb={jac_lb:.3e}.",
        )
    td.surface = q_surf
    td.pos_bound = new_pos
    td.g1_bound = new_ang
    td.min_jac_lb = jac_lb
    td.quartic_converted = True
    return True, ""


def _segments_intersect_2d(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray, /
) -> bool:
    """Strict 2D closed segment intersection test."""
    if (
        max(a0[0], a1[0]) < min(b0[0], b1[0]) - 1.0e-12
        or max(b0[0], b1[0]) < min(a0[0], a1[0]) - 1.0e-12
        or max(a0[1], a1[1]) < min(b0[1], b1[1]) - 1.0e-12
        or max(b0[1], b1[1]) < min(a0[1], a1[1]) - 1.0e-12
    ):
        return False

    def cross2(u: np.ndarray, v: np.ndarray) -> float:
        return float(u[0] * v[1] - u[1] * v[0])

    da = a1 - a0
    db = b1 - b0
    d1 = cross2(da, b0 - a0)
    d2 = cross2(da, b1 - a0)
    d3 = cross2(db, a0 - b0)
    d4 = cross2(db, a1 - b0)
    if (d1 * d2 < 0.0) and (d3 * d4 < 0.0):
        return True
    eps = 1.0e-12 * max(1.0, float(np.linalg.norm(da)) * float(np.linalg.norm(db)))

    def on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - 1.0e-12 <= q[0] <= max(p[0], r[0]) + 1.0e-12
            and min(p[1], r[1]) - 1.0e-12 <= q[1] <= max(p[1], r[1]) + 1.0e-12
        )

    if abs(d1) <= eps and on_seg(a0, b0, a1):
        return True
    if abs(d2) <= eps and on_seg(a0, b1, a1):
        return True
    if abs(d3) <= eps and on_seg(b0, a0, b1):
        return True
    if abs(d4) <= eps and on_seg(b0, a1, b1):
        return True
    return False


def _validate_2d_uv_loop_non_self_intersecting(
    uv_seq: Sequence[tuple[int, int, AbstractCurve, float, float]], /
) -> str | None:
    """Verify a rebuilt UV-CCW outer loop has strictly positive signed area and no crossings."""
    polylines: list[np.ndarray] = []
    for _, ce_sense, pc, t0_i, t1_i in uv_seq:
        ts = np.linspace(t0_i, t1_i, 9, dtype=np.float64)
        if ce_sense < 0:
            ts = ts[::-1]
        pts = _eval_curve_batch_host(pc, ts)
        polylines.append(pts)
    ring = np.concatenate([pl[:-1] for pl in polylines], axis=0)
    if ring.shape[0] < 3:
        return "Rebuilt face UV loop collapsed to fewer than 3 vertices."
    shifted = np.roll(ring, -1, axis=0)
    signed_area = 0.5 * float(
        np.sum(ring[:, 0] * shifted[:, 1] - shifted[:, 0] * ring[:, 1])
    )
    if not math.isfinite(signed_area) or signed_area <= 1.0e-14:
        return (
            f"Rebuilt face UV loop inverted or collapsed (signed area={signed_area:.3e})."
        )
    # Check non-adjacent polyline segments for 2D intersections.
    n_pts = ring.shape[0]
    for i in range(n_pts):
        a0, a1 = ring[i], ring[(i + 1) % n_pts]
        for j in range(i + 2, n_pts):
            if i == 0 and j == n_pts - 1:
                continue
            b0, b1 = ring[j], ring[(j + 1) % n_pts]
            if _segments_intersect_2d(a0, a1, b0, b1):
                return "Rebuilt face UV loop self-intersects due to overlapping blends."
    return None


def _check_inter_ribbon_separation(
    traced: dict[int, _TracedEdgeData],
    trimmed_ribbons: dict[int, BSplineSurfacePatch],
    corners: dict[int, _CornerCapData],
    /,
) -> tuple[bool, bool, str]:
    """Check non-adjacent trimmed ribbons for 3D collisions.

    Returns ``(no_collision, certified_separated, reason)``.
    ``no_collision == False`` means a definite inter-ribbon overlap/collision was found.
    ``certified_separated == True`` means all distinct non-touching ribbon pairs have
    strictly disjoint 3D Bernstein convex-hull AABBs.
    """
    edge_ids = sorted(traced)
    if len(edge_ids) <= 1:
        return True, True, ""
    # Precompute Bezier span AABBs (min_xyz, max_xyz) for every trimmed ribbon
    span_aabbs: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for e_idx in edge_ids:
        spans = _bspline_bezier_spans_2d(trimmed_ribbons[e_idx])
        boxes: list[tuple[np.ndarray, np.ndarray]] = []
        for _u0, _u1, _v0, _v1, bc, _ in spans:
            lo = np.min(bc, axis=(0, 1))
            hi = np.max(bc, axis=(0, 1))
            boxes.append((lo, hi))
        span_aabbs[e_idx] = boxes

    certified_separated = True
    for i, ea in enumerate(edge_ids):
        tda = traced[ea]
        verts_a = {tda.v_start, tda.v_end}
        boxes_a = span_aabbs[ea]
        for eb in edge_ids[i + 1 :]:
            tdb = traced[eb]
            shared_v = verts_a.intersection((tdb.v_start, tdb.v_end))
            # Check if they touch at an end (smooth junction or zero-setback corner)
            touch_a_ends: set[int] = set()
            touch_b_ends: set[int] = set()
            for sv in shared_v:
                if sv not in corners or len(corners[sv].setback_curves_uv) == 0:
                    if tda.v_start == sv:
                        touch_a_ends.add(0)
                    if tda.v_end == sv:
                        touch_a_ends.add(len(boxes_a) - 1)
                    if tdb.v_start == sv:
                        touch_b_ends.add(0)
                    if tdb.v_end == sv:
                        touch_b_ends.add(len(span_aabbs[eb]) - 1)
            boxes_b = span_aabbs[eb]
            for sa_i, (lo_a, hi_a) in enumerate(boxes_a):
                for sb_i, (lo_b, hi_b) in enumerate(boxes_b):
                    if sa_i in touch_a_ends and sb_i in touch_b_ends:
                        continue
                    if np.all(hi_a >= lo_b - 1.0e-12) and np.all(hi_b >= lo_a - 1.0e-12):
                        certified_separated = False
                        # Refine with 5x5 sampling inside the overlapping spans to detect true collision
                        ra = trimmed_ribbons[ea]
                        rb = trimmed_ribbons[eb]
                        va_kn = np.asarray(ra.v_knots, dtype=np.float64)
                        vb_kn = np.asarray(rb.v_knots, dtype=np.float64)
                        va_brks = sorted(
                            set(
                                float(k)
                                for k in va_kn[
                                    ra.v_degree : ra.control_points.shape[1] + 1
                                ]
                            )
                        )
                        vb_brks = sorted(
                            set(
                                float(k)
                                for k in vb_kn[
                                    rb.v_degree : rb.control_points.shape[1] + 1
                                ]
                            )
                        )
                        if sa_i + 1 < len(va_brks) and sb_i + 1 < len(vb_brks):
                            us = np.linspace(0.05, 0.95, 5, dtype=np.float64)
                            vas = np.linspace(
                                va_brks[sa_i], va_brks[sa_i + 1], 5, dtype=np.float64
                            )
                            vbs = np.linspace(
                                vb_brks[sb_i], vb_brks[sb_i + 1], 5, dtype=np.float64
                            )
                            uv_a = np.stack(
                                np.meshgrid(us, vas, indexing="ij"), axis=-1
                            ).reshape((-1, 2))
                            uv_b = np.stack(
                                np.meshgrid(us, vbs, indexing="ij"), axis=-1
                            ).reshape((-1, 2))
                            pts_a = eval_surface_patch_host(ra, uv_a)
                            pts_b = eval_surface_patch_host(rb, uv_b)
                            dists = np.linalg.norm(
                                pts_a[:, None, :] - pts_b[None, :, :], axis=-1
                            )
                            span_scale = float(np.linalg.norm(hi_a - lo_a)) + float(
                                np.linalg.norm(hi_b - lo_b)
                            )
                            if float(np.min(dists)) <= 1.0e-3 * max(1.0e-6, span_scale):
                                return (
                                    False,
                                    False,
                                    f"Blend ribbons for edges {ea} and {eb} intersect in 3D.",
                                )
    return True, certified_separated, ""
