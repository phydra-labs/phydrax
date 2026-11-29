#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified B-spline surface offset fitting, MVT error bounds, and solid assembly."""

from __future__ import annotations

import heapq
import math
from bisect import bisect_right
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import asin, isfinite, pi

import numpy as np

from ..._interpolation import RationalBSplineSurfaceSpan
from ..._physical import SpatialCoordinateContract
from ...discretization._exact_algebraic_geometry import (
    coefficient_interval,
    ExactScalar,
)
from .._bernstein_interval import (
    IntervalScalar,
    IntervalVec3,
    iv_add,
    iv_mul,
    iv_vec3_add,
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
from .._rational import fraction_down, fraction_up
from ._bspline_embedding import certify_surface_regularity
from ._bspline_ops import (
    bspline_basis_matrix,
    eval_bspline_surface_grid_and_normals,
    greville_abscissae,
)
from ._certified_approximation import CertifiedApproximationPolicy
from ._constructors import (
    _Builder,
    assemble_brep_model,
    BRepTessellationPolicy,
)
from ._model import BRepModel
from ._patches import BSplineCurve, BSplineSurfacePatch, ExactLineCurve, LineCurve


type _ExactVec = tuple[Fraction, ...]
type _ExactVec3 = tuple[Fraction, Fraction, Fraction]

_ZERO = Fraction(0)
_ONE = Fraction(1)


def _exact_scalar_fraction(val: ExactScalar, /) -> Fraction:
    return val if isinstance(val, Fraction) else Fraction.from_float(float(val))


def _exact_scalar_bounds(val: ExactScalar, /) -> tuple[float, float]:
    if isinstance(val, Fraction):
        return fraction_down(val), fraction_up(val)
    lo, hi = coefficient_interval(val, bits=128)
    return fraction_down(lo), fraction_up(hi)


@dataclass(frozen=True, slots=True)
class _SurfaceJetEnclosure:
    su: IntervalVec3
    sv: IntervalVec3
    normal: IntervalVec3
    nu: IntervalVec3
    nv: IntervalVec3
    j_lower: float
    kappa_max_upper: float


def _enclose_surface_normal(
    du: IntervalVec3,
    dv: IntervalVec3,
    orient: int,
    /,
) -> tuple[IntervalVec3, IntervalVec3, IntervalScalar, float] | None:
    """Enclose oriented unit normal, unoriented raw normal, inverse Jacobian norm, and J lower bound."""
    j_vec = iv_vec3_cross(du, dv)
    j2 = iv_vec3_norm_sq(j_vec)
    if not (j2[0] > 0.0 and isfinite(j2[1])):
        return None
    j_norm = siv_sqrt_nonneg(j2)
    if not (j_norm[0] > 0.0):
        return None
    inv_j = siv_div_pos((1.0, 1.0), j_norm)
    sign_iv = (float(orient), float(orient))
    n_raw = iv_vec3_scale(inv_j, j_vec)
    n_unit = iv_vec3_scale(sign_iv, n_raw)
    return n_unit, n_raw, inv_j, j_norm[0]


def _enclose_surface_jet(
    du: IntervalVec3,
    dv: IntervalVec3,
    duu: IntervalVec3,
    duv: IntervalVec3,
    dvv: IntervalVec3,
    orient: int,
    /,
    *,
    include_curvature: bool = True,
) -> _SurfaceJetEnclosure | None:
    """Enclose unit normal, normal derivatives, Jacobian lower bound, and optional kappa_max upper bound."""
    norm_res = _enclose_surface_normal(du, dv, orient)
    if norm_res is None:
        return None
    n_unit, n_raw, inv_j, j_lower = norm_res
    sign_iv = (float(orient), float(orient))

    # Normal derivatives via Weingarten: J_u = S_uu x S_v + S_u x S_uv, n_u = s * (J_u - (J_u . n_raw) * n_raw) / J.
    ju = iv_vec3_add(iv_vec3_cross(duu, dv), iv_vec3_cross(du, duv))
    jv = iv_vec3_add(iv_vec3_cross(duv, dv), iv_vec3_cross(du, dvv))
    ju_proj = iv_vec3_sub(ju, iv_vec3_scale(iv_vec3_dot(ju, n_raw), n_raw))
    jv_proj = iv_vec3_sub(jv, iv_vec3_scale(iv_vec3_dot(jv, n_raw), n_raw))
    nu = iv_vec3_scale(siv_mul(sign_iv, inv_j), ju_proj)
    nv = iv_vec3_scale(siv_mul(sign_iv, inv_j), jv_proj)

    kappa_max = 0.0
    if include_curvature:
        j2 = iv_vec3_norm_sq(iv_vec3_cross(du, dv))
        # First and second fundamental forms for exact principal curvature upper bound.
        e_ff = iv_vec3_dot(du, du)
        f_ff = iv_vec3_dot(du, dv)
        g_ff = iv_vec3_dot(dv, dv)
        l_ff = iv_vec3_dot(duu, n_unit)
        m_ff = iv_vec3_dot(duv, n_unit)
        n_ff = iv_vec3_dot(dvv, n_unit)
        num_h = siv_add(
            siv_sub(siv_mul(e_ff, n_ff), siv_mul((2.0, 2.0), siv_mul(f_ff, m_ff))),
            siv_mul(g_ff, l_ff),
        )
        h_mean = siv_div_pos(num_h, siv_mul((2.0, 2.0), j2))
        k_gauss = siv_div_pos(siv_sub(siv_mul(l_ff, n_ff), siv_mul(m_ff, m_ff)), j2)
        h_abs_hi = max(abs(h_mean[0]), abs(h_mean[1]))
        h2 = siv_mul(h_mean, h_mean)
        disc = siv_sub(h2, k_gauss)
        kappa_max = float(
            np.nextafter(
                h_abs_hi + siv_sqrt_nonneg((max(0.0, disc[0]), max(0.0, disc[1])))[1],
                np.inf,
            )
        )
    return _SurfaceJetEnclosure(
        su=du,
        sv=dv,
        normal=n_unit,
        nu=nu,
        nv=nv,
        j_lower=j_lower,
        kappa_max_upper=kappa_max,
    )


def _certify_bspline_offset_regularity(
    patch: BSplineSurfacePatch,
    orient: int,
    max_abs_offset: float,
    /,
    *,
    max_depth: int = 7,
    max_tiles: int = 1024,
) -> tuple[bool, float, float, str]:
    """Certify whole-domain regularity J > 0 and |d| * kappa_max < 1 via rational Bernstein Hessians."""
    spans = patch.prepare_spans()
    if not spans.spans:
        return False, 0.0, float("inf"), "B-spline surface has an empty parameter domain."
    min_j = float("inf")
    max_kappa = 0.0
    processed = 0
    for span in spans.spans:
        (raw_u0, raw_u1), (raw_v0, raw_v1) = span.parameter_bounds
        u0 = (
            raw_u0 if isinstance(raw_u0, Fraction) else Fraction.from_float(float(raw_u0))
        )
        u1 = (
            raw_u1 if isinstance(raw_u1, Fraction) else Fraction.from_float(float(raw_u1))
        )
        v0 = (
            raw_v0 if isinstance(raw_v0, Fraction) else Fraction.from_float(float(raw_v0))
        )
        v1 = (
            raw_v1 if isinstance(raw_v1, Fraction) else Fraction.from_float(float(raw_v1))
        )
        if u1 <= u0 or v1 <= v0:
            continue
        queue: deque[tuple[Fraction, Fraction, Fraction, Fraction, int]] = deque(
            ((u0, v0, u1, v1, 0),)
        )
        while queue:
            if processed >= max_tiles:
                return (
                    False,
                    0.0,
                    float("inf"),
                    "Offset regularity proof exceeded adaptive tile budget.",
                )
            tu0, tv0, tu1, tv1, depth = queue.popleft()
            processed += 1
            h_enc = span.enclose_hessian(((tu0, tu1), (tv0, tv1)))
            if not h_enc.positive_denominator:
                return (
                    False,
                    0.0,
                    float("inf"),
                    "B-spline surface denominator is not strictly positive.",
                )
            jet = _enclose_surface_jet(
                iv_vec3_from_fractions(h_enc.du_bounds),
                iv_vec3_from_fractions(h_enc.dv_bounds),
                iv_vec3_from_fractions(h_enc.duu_bounds),
                iv_vec3_from_fractions(h_enc.duv_bounds),
                iv_vec3_from_fractions(h_enc.dvv_bounds),
                orient,
            )
            if jet is not None and max_abs_offset * jet.kappa_max_upper < 1.0:
                min_j = min(min_j, jet.j_lower)
                max_kappa = max(max_kappa, jet.kappa_max_upper)
                continue
            # Check midpoint for concrete violation before splitting.
            um, vm = (tu0 + tu1) / 2, (tv0 + tv1) / 2
            mid_enc = span.enclose_hessian(((um, um), (vm, vm)))
            mid_jet = _enclose_surface_jet(
                iv_vec3_from_fractions(mid_enc.du_bounds),
                iv_vec3_from_fractions(mid_enc.dv_bounds),
                iv_vec3_from_fractions(mid_enc.duu_bounds),
                iv_vec3_from_fractions(mid_enc.duv_bounds),
                iv_vec3_from_fractions(mid_enc.dvv_bounds),
                orient,
            )
            if mid_jet is None:
                return (
                    False,
                    0.0,
                    float("inf"),
                    f"Base surface degenerates near (u={float(um):.4f}, v={float(vm):.4f}).",
                )
            if max_abs_offset * mid_jet.kappa_max_upper >= 1.0:
                return (
                    False,
                    0.0,
                    mid_jet.kappa_max_upper,
                    f"Offset distance |d|={max_abs_offset:g} violates regularity bound "
                    f"|d|*kappa_max < 1 (kappa_max >= {mid_jet.kappa_max_upper:.4g} near "
                    f"u={float(um):.4f}, v={float(vm):.4f}).",
                )
            if depth >= max_depth:
                return (
                    False,
                    0.0,
                    float("inf"),
                    f"Could not certify |d|*kappa_max < 1 on tile [{float(tu0):.4f}, {float(tu1):.4f}] x [{float(tv0):.4f}, {float(tv1):.4f}].",
                )
            queue.append((tu0, tv0, um, vm, depth + 1))
            queue.append((um, tv0, tu1, vm, depth + 1))
            queue.append((tu0, vm, um, tv1, depth + 1))
            queue.append((um, vm, tu1, tv1, depth + 1))

    if not (isfinite(min_j) and min_j > 0.0 and max_abs_offset * max_kappa < 1.0):
        return False, 0.0, max_kappa, "Failed to certify positive offset regularity."
    offset_j_lower = min_j * (1.0 - max_abs_offset * max_kappa) ** 2
    return True, offset_j_lower, max_kappa, ""


def _fit_offset_bspline_surface(
    base: BSplineSurfacePatch,
    orient: int,
    distance: float,
    u_spans: int,
    v_spans: int,
    degree_u: int,
    degree_v: int,
    /,
) -> BSplineSurfacePatch:
    """Interpolate S(u, v) + distance * n(u, v) at Greville abscissae."""
    u_k_exact = base.exact_u_knots
    v_k_exact = base.exact_v_knots
    u0_f = u_k_exact[base.u_degree]
    u1_f = u_k_exact[len(base.exact_control_points)]
    v0_f = v_k_exact[base.v_degree]
    v1_f = v_k_exact[len(base.exact_control_points[0])]

    def make_knots(
        a: Fraction,
        b: Fraction,
        deg: int,
        n_sp: int,
        base_knots: tuple[Fraction, ...],
    ) -> tuple[tuple[Fraction, ...], np.ndarray]:
        base_by_float = {float(v): v for v in base_knots if a < v < b}
        interior_list: list[Fraction] = []
        for k in range(1, n_sp):
            cand = a + (b - a) * Fraction(k, n_sp)
            cand_f = float(cand)
            if cand_f in base_by_float:
                interior_list.append(base_by_float[cand_f])
            else:
                interior_list.append(Fraction.from_float(cand_f))
        exact_k = (a,) * (deg + 1) + tuple(interior_list) + (b,) * (deg + 1)
        return exact_k, np.asarray([float(v) for v in exact_k], dtype=np.float64)

    uk_ex, uk_num = make_knots(u0_f, u1_f, degree_u, u_spans, u_k_exact)
    vk_ex, vk_num = make_knots(v0_f, v1_f, degree_v, v_spans, v_k_exact)
    nu = len(uk_num) - degree_u - 1
    nv = len(vk_num) - degree_v - 1

    u_grev = greville_abscissae(uk_num, degree_u)
    v_grev = greville_abscissae(vk_num, degree_v)
    u_grev[0], u_grev[-1] = float(u0_f), float(u1_f)
    v_grev[0], v_grev[-1] = float(v0_f), float(v1_f)

    base_pts_ro, base_nrms_ro = eval_bspline_surface_grid_and_normals(
        base, orient, u_grev, v_grev
    )
    base_pts = np.array(base_pts_ro, dtype=np.float64, copy=True)
    base_nrms = np.array(base_nrms_ro, dtype=np.float64, copy=True)
    # On C1-periodic seams, one-sided forward/backward FD normals differ by O(eps);
    # average them into a symmetric central normal so the fitted offset stays exact-closed.
    seam_scale = max(
        1.0, float(np.linalg.norm(np.ptp(base_pts.reshape((-1, 3)), axis=0)))
    )
    u_seam_c1 = (
        float(np.max(np.linalg.norm(base_pts[0] - base_pts[-1], axis=-1)))
        <= 1.0e-12 * seam_scale
        and float(np.max(np.linalg.norm(base_nrms[0] - base_nrms[-1], axis=-1))) <= 1.0e-3
    )
    if u_seam_c1:
        n_avg_u = base_nrms[0] + base_nrms[-1]
        n_avg_u = n_avg_u / np.linalg.norm(n_avg_u, axis=-1, keepdims=True)
        base_nrms[0] = n_avg_u
        base_nrms[-1] = n_avg_u
        p_avg_u = 0.5 * (base_pts[0] + base_pts[-1])
        base_pts[0] = p_avg_u
        base_pts[-1] = p_avg_u
    v_seam_c1 = (
        float(np.max(np.linalg.norm(base_pts[:, 0] - base_pts[:, -1], axis=-1)))
        <= 1.0e-12 * seam_scale
        and float(np.max(np.linalg.norm(base_nrms[:, 0] - base_nrms[:, -1], axis=-1)))
        <= 1.0e-3
    )
    if v_seam_c1:
        n_avg_v = base_nrms[:, 0] + base_nrms[:, -1]
        n_avg_v = n_avg_v / np.linalg.norm(n_avg_v, axis=-1, keepdims=True)
        base_nrms[:, 0] = n_avg_v
        base_nrms[:, -1] = n_avg_v
        p_avg_v = 0.5 * (base_pts[:, 0] + base_pts[:, -1])
        base_pts[:, 0] = p_avg_v
        base_pts[:, -1] = p_avg_v

    samples = base_pts + distance * base_nrms

    mat_u = bspline_basis_matrix(uk_num, degree_u, nu, u_grev)
    mat_v = bspline_basis_matrix(vk_num, degree_v, nv, v_grev)
    # Separable solve: solve along u, then along v.
    temp = np.linalg.solve(mat_u, samples.reshape((nu, nv * 3))).reshape((nu, nv, 3))
    ctrl = np.empty((nu, nv, 3), dtype=np.float64)
    for i in range(nu):
        ctrl[i] = np.linalg.solve(mat_v, temp[i])
    if u_seam_c1:
        ctrl[-1] = ctrl[0]
    if v_seam_c1:
        ctrl[:, -1] = ctrl[:, 0]

    wts = np.ones((nu, nv), dtype=np.float64)
    return BSplineSurfacePatch(
        ctrl,
        wts,
        uk_num,
        vk_num,
        degree_u,
        degree_v,
        exact_u_knots=uk_ex,
        exact_v_knots=vk_ex,
    )


@dataclass(frozen=True, slots=True)
class _SurfaceSpanGrid:
    """Indexed 2D grid of rational B-spline surface spans for O(log n) lookup."""

    u_starts: tuple[Fraction, ...]
    v_starts: tuple[Fraction, ...]
    cells: tuple[tuple[RationalBSplineSurfaceSpan | None, ...], ...]
    spans: tuple[RationalBSplineSurfaceSpan, ...]
    hom_nets: dict[int, tuple[np.ndarray, np.ndarray]]


def _extract_homogeneous_net_bounds(
    span: RationalBSplineSurfaceSpan, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded binary64 lower/upper arrays of a span's homogeneous Bernstein net."""
    net = span.homogeneous_bernstein_coefficients
    nu = len(net)
    nv = len(net[0])
    dim = len(net[0][0])
    lo = np.empty((nu, nv, dim), dtype=np.float64)
    hi = np.empty((nu, nv, dim), dtype=np.float64)
    for i in range(nu):
        for j in range(nv):
            pt = net[i][j]
            for c in range(dim):
                c_lo, c_hi = _exact_scalar_bounds(pt[c])
                lo[i, j, c] = c_lo
                hi[i, j, c] = c_hi
    return lo, hi


def _build_surface_span_grid(
    spans: Sequence[RationalBSplineSurfaceSpan],
    /,
    *,
    cache_homogeneous: bool = False,
) -> _SurfaceSpanGrid:
    span_tuple = tuple(spans)
    u_starts = tuple(
        sorted({_exact_scalar_fraction(sp.parameter_bounds[0][0]) for sp in span_tuple})
    )
    v_starts = tuple(
        sorted({_exact_scalar_fraction(sp.parameter_bounds[1][0]) for sp in span_tuple})
    )
    u_index = {val: idx for idx, val in enumerate(u_starts)}
    v_index = {val: idx for idx, val in enumerate(v_starts)}
    grid: list[list[RationalBSplineSurfaceSpan | None]] = [
        [None] * len(v_starts) for _ in range(len(u_starts))
    ]
    hom_nets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for sp in span_tuple:
        iu = u_index[_exact_scalar_fraction(sp.parameter_bounds[0][0])]
        iv = v_index[_exact_scalar_fraction(sp.parameter_bounds[1][0])]
        grid[iu][iv] = sp
        if cache_homogeneous:
            hom_nets[id(sp)] = _extract_homogeneous_net_bounds(sp)
    return _SurfaceSpanGrid(
        u_starts=u_starts,
        v_starts=v_starts,
        cells=tuple(tuple(row) for row in grid),
        spans=span_tuple,
        hom_nets=hom_nets,
    )


def _find_surface_span(
    grid: _SurfaceSpanGrid,
    u0: Fraction,
    u1: Fraction,
    v0: Fraction,
    v1: Fraction,
    /,
) -> RationalBSplineSurfaceSpan:
    """Locate the surface span containing tile midpoint ``(um, vm)`` in O(log n)."""
    um, vm = (u0 + u1) / 2, (v0 + v1) / 2
    iu = bisect_right(grid.u_starts, um) - 1
    iu = max(0, min(iu, len(grid.u_starts) - 1))
    iv = bisect_right(grid.v_starts, vm) - 1
    iv = max(0, min(iv, len(grid.v_starts) - 1))
    cand = grid.cells[iu][iv]
    if cand is not None:
        pb = cand.parameter_bounds
        if pb[0][0] <= um <= pb[0][1] and pb[1][0] <= vm <= pb[1][1]:
            return cand
    for sp in grid.spans:
        pb = sp.parameter_bounds
        if pb[0][0] <= um <= pb[0][1] and pb[1][0] <= vm <= pb[1][1]:
            return sp
    return grid.spans[0]


def _iv_de_casteljau_axis0(
    lo: np.ndarray, hi: np.ndarray, t_lo: float, t_hi: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 1D de Casteljau evaluation along axis 0 at parameter interval ``[t_lo, t_hi]``."""
    om_lo = max(0.0, math.nextafter(1.0 - t_hi, -math.inf))
    om_hi = min(1.0, math.nextafter(1.0 - t_lo, math.inf))
    cur_lo, cur_hi = lo, hi
    for _ in range(lo.shape[0] - 1):
        left_lo, left_hi = iv_mul(om_lo, om_hi, cur_lo[:-1], cur_hi[:-1])
        right_lo, right_hi = iv_mul(t_lo, t_hi, cur_lo[1:], cur_hi[1:])
        cur_lo, cur_hi = iv_add(left_lo, left_hi, right_lo, right_hi)
    return cur_lo[0], cur_hi[0]


def _enclose_span_point_value(
    grid: _SurfaceSpanGrid,
    span: RationalBSplineSurfaceSpan,
    um: Fraction,
    vm: Fraction,
    /,
) -> IntervalVec3 | None:
    """Outward-rounded point enclosure of a rational surface span without redundant derivative work."""
    net = grid.hom_nets.get(id(span))
    if net is None:
        enc = span.enclose(((um, um), (vm, vm)))
        if not enc.positive_denominator:
            return None
        return iv_vec3_from_fractions(enc.value_bounds)
    (su0, su1), (sv0, sv1) = span.parameter_bounds
    tu_lo, tu_hi = _exact_scalar_bounds((um - su0) / (su1 - su0))
    tv_lo, tv_hi = _exact_scalar_bounds((vm - sv0) / (sv1 - sv0))
    tu_lo, tu_hi = max(0.0, tu_lo), min(1.0, tu_hi)
    tv_lo, tv_hi = max(0.0, tv_lo), min(1.0, tv_hi)
    v_lo, v_hi = _iv_de_casteljau_axis0(net[0], net[1], tu_lo, tu_hi)
    pt_lo, pt_hi = _iv_de_casteljau_axis0(v_lo, v_hi, tv_lo, tv_hi)
    w_lo = max(float(pt_lo[3]), fraction_down(span.positive_denominator_lower_bound))
    w_hi = float(pt_hi[3])
    if w_lo <= 0.0 or not isfinite(w_hi):
        return None
    inv_w = siv_div_pos((1.0, 1.0), (w_lo, w_hi))
    return iv_vec3_scale(inv_w, (pt_lo[:3], pt_hi[:3]))


def _eval_offset_mvt_tile(
    base_grid: _SurfaceSpanGrid,
    off_grid: _SurfaceSpanGrid,
    orient: int,
    d_iv: IntervalScalar,
    u0: Fraction,
    v0: Fraction,
    u1: Fraction,
    v1: Fraction,
    /,
) -> tuple[float, float, float, float] | None:
    b_sp = _find_surface_span(base_grid, u0, u1, v0, v1)
    o_sp = _find_surface_span(off_grid, u0, u1, v0, v1)
    b_h = b_sp.enclose_hessian(((u0, u1), (v0, v1)))
    o_h = o_sp.enclose_hessian(((u0, u1), (v0, v1)))
    if not (b_h.positive_denominator and o_h.positive_denominator):
        return None
    b_jet = _enclose_surface_jet(
        iv_vec3_from_fractions(b_h.du_bounds),
        iv_vec3_from_fractions(b_h.dv_bounds),
        iv_vec3_from_fractions(b_h.duu_bounds),
        iv_vec3_from_fractions(b_h.duv_bounds),
        iv_vec3_from_fractions(b_h.dvv_bounds),
        orient,
        include_curvature=False,
    )
    o_jet = _enclose_surface_jet(
        iv_vec3_from_fractions(o_h.du_bounds),
        iv_vec3_from_fractions(o_h.dv_bounds),
        iv_vec3_from_fractions(o_h.duu_bounds),
        iv_vec3_from_fractions(o_h.duv_bounds),
        iv_vec3_from_fractions(o_h.dvv_bounds),
        orient,
        include_curvature=False,
    )
    if b_jet is None or o_jet is None:
        return None

    um, vm = (u0 + u1) / 2, (v0 + v1) / 2
    # Offset midpoint only needs value, 1st derivatives, and normal (no offset Hessian).
    o_mid = o_sp.enclose(((um, um), (vm, vm)))
    if not o_mid.positive_denominator:
        return None
    om_su = iv_vec3_from_fractions(o_mid.du_bounds)
    om_sv = iv_vec3_from_fractions(o_mid.dv_bounds)
    om_norm_res = _enclose_surface_normal(om_su, om_sv, orient)
    if om_norm_res is None:
        return None
    om_normal = om_norm_res[0]

    # Base midpoint needs Hessian for bm_jet.nu/nv; point value comes from cached homogeneous net.
    b_mid_h = b_sp.enclose_hessian(((um, um), (vm, vm)))
    if not b_mid_h.positive_denominator:
        return None
    bm_jet = _enclose_surface_jet(
        iv_vec3_from_fractions(b_mid_h.du_bounds),
        iv_vec3_from_fractions(b_mid_h.dv_bounds),
        iv_vec3_from_fractions(b_mid_h.duu_bounds),
        iv_vec3_from_fractions(b_mid_h.duv_bounds),
        iv_vec3_from_fractions(b_mid_h.dvv_bounds),
        orient,
        include_curvature=False,
    )
    if bm_jet is None:
        return None

    b_val_m = _enclose_span_point_value(base_grid, b_sp, um, vm)
    if b_val_m is None:
        return None
    o_val_m = iv_vec3_from_fractions(o_mid.value_bounds)
    target_m = iv_vec3_add(b_val_m, iv_vec3_scale(d_iv, bm_jet.normal))
    pos_mid = iv_vec3_norm_upper(iv_vec3_sub(o_val_m, target_m))

    hu = fraction_up((u1 - u0) / 2)
    hv = fraction_up((v1 - v0) / 2)
    hu_sym = (-hu, hu)
    hv_sym = (-hv, hv)

    du_mid = iv_vec3_sub(om_su, iv_vec3_add(bm_jet.su, iv_vec3_scale(d_iv, bm_jet.nu)))
    dv_mid = iv_vec3_sub(om_sv, iv_vec3_add(bm_jet.sv, iv_vec3_scale(d_iv, bm_jet.nv)))
    duu_diff = iv_vec3_sub(
        iv_vec3_from_fractions(o_h.duu_bounds),
        iv_vec3_from_fractions(b_h.duu_bounds),
    )
    duv_diff = iv_vec3_sub(
        iv_vec3_from_fractions(o_h.duv_bounds),
        iv_vec3_from_fractions(b_h.duv_bounds),
    )
    dvv_diff = iv_vec3_sub(
        iv_vec3_from_fractions(o_h.dvv_bounds),
        iv_vec3_from_fractions(b_h.dvv_bounds),
    )
    du_tight = iv_vec3_sub(
        iv_vec3_add(
            du_mid,
            iv_vec3_add(iv_vec3_scale(hu_sym, duu_diff), iv_vec3_scale(hv_sym, duv_diff)),
        ),
        iv_vec3_scale(d_iv, iv_vec3_sub(b_jet.nu, bm_jet.nu)),
    )
    dv_tight = iv_vec3_sub(
        iv_vec3_add(
            dv_mid,
            iv_vec3_add(iv_vec3_scale(hu_sym, duv_diff), iv_vec3_scale(hv_sym, dvv_diff)),
        ),
        iv_vec3_scale(d_iv, iv_vec3_sub(b_jet.nv, bm_jet.nv)),
    )
    du_upper = iv_vec3_norm_upper(du_tight)
    dv_upper = iv_vec3_norm_upper(dv_tight)
    pos_ub = siv_add(
        siv_add((pos_mid, pos_mid), siv_mul((hu, hu), (du_upper, du_upper))),
        siv_mul((hv, hv), (dv_upper, dv_upper)),
    )[1]
    n_mid = iv_vec3_norm_upper(iv_vec3_sub(om_normal, bm_jet.normal))
    nu_upper = iv_vec3_norm_upper(iv_vec3_sub(o_jet.nu, b_jet.nu))
    nv_upper = iv_vec3_norm_upper(iv_vec3_sub(o_jet.nv, b_jet.nv))
    chord_ub = siv_add(
        siv_add((n_mid, n_mid), siv_mul((hu, hu), (nu_upper, nu_upper))),
        siv_mul((hv, hv), (nv_upper, nv_upper)),
    )[1]
    ang_ub = (
        pi
        if chord_ub >= 2.0
        else float(np.nextafter(2.0 * asin(min(1.0, 0.5 * chord_ub)), np.inf))
    )
    ang_mid = (
        pi
        if n_mid >= 2.0
        else float(np.nextafter(2.0 * asin(min(1.0, 0.5 * n_mid)), np.inf))
    )
    return pos_ub, ang_ub, pos_mid, ang_mid


def _certify_offset_approximation_bounds(
    base: BSplineSurfacePatch,
    offset: BSplineSurfacePatch,
    orient: int,
    distance: float,
    pos_tol: float,
    ang_tol: float,
    /,
    *,
    max_tiles: int = 1024,
) -> tuple[bool, float, float]:
    """Certify continuous whole-domain position and normal-angle bounds via MVT intervals."""
    base_grid = _build_surface_span_grid(
        base.prepare_spans().spans, cache_homogeneous=True
    )
    off_grid = _build_surface_span_grid(offset.prepare_spans().spans)
    u_breaks = sorted(
        {
            k
            for k in (*base.exact_u_knots, *offset.exact_u_knots)
            if base.exact_u_knots[base.u_degree]
            <= k
            <= base.exact_u_knots[len(base.exact_control_points)]
        }
    )
    v_breaks = sorted(
        {
            k
            for k in (*base.exact_v_knots, *offset.exact_v_knots)
            if base.exact_v_knots[base.v_degree]
            <= k
            <= base.exact_v_knots[len(base.exact_control_points[0])]
        }
    )
    d_iv = (distance, distance)

    heap: list[
        tuple[float, int, Fraction, Fraction, Fraction, Fraction, float, float]
    ] = []
    counter = 0
    for i in range(len(u_breaks) - 1):
        for j in range(len(v_breaks) - 1):
            u0, u1 = u_breaks[i], u_breaks[i + 1]
            v0, v1 = v_breaks[j], v_breaks[j + 1]
            res = _eval_offset_mvt_tile(base_grid, off_grid, orient, d_iv, u0, v0, u1, v1)
            if res is None:
                return False, float("inf"), float("inf")
            pos_ub, ang_ub, _, _ = res
            score = max(pos_ub / pos_tol, ang_ub / ang_tol)
            heapq.heappush(heap, (-score, counter, u0, v0, u1, v1, pos_ub, ang_ub))
            counter += 1

    processed = len(heap)
    while heap:
        neg_score, _, u0, v0, u1, v1, pos_ub, ang_ub = heap[0]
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
            res = _eval_offset_mvt_tile(
                base_grid, off_grid, orient, d_iv, cu0, cv0, cu1, cv1
            )
            if res is None:
                return False, float("inf"), float("inf")
            c_pos, c_ang, c_pos_mid, c_ang_mid = res
            if c_pos_mid > pos_tol or c_ang_mid > ang_tol:
                return False, max(pos_ub, c_pos), max(ang_ub, c_ang)
            c_score = max(c_pos / pos_tol, c_ang / ang_tol)
            heapq.heappush(heap, (-c_score, counter, cu0, cv0, cu1, cv1, c_pos, c_ang))
            counter += 1
            processed += 1

    return False, float("inf"), float("inf")


# Exact 1D rational B-spline knot insertion & degree elevation for boundary unification.


def _insert_knot_1d(
    hom_pts: tuple[tuple[Fraction, ...], ...],
    knots: tuple[Fraction, ...],
    degree: int,
    t: Fraction,
    /,
) -> tuple[tuple[tuple[Fraction, ...], ...], tuple[Fraction, ...]]:
    n = len(hom_pts)
    k = max(
        i
        for i in range(degree, n)
        if knots[i] <= t and (i + 1 >= len(knots) or t < knots[i + 1])
    )
    new_knots = knots[: k + 1] + (t,) + knots[k + 1 :]
    dim = len(hom_pts[0])
    new_pts: list[tuple[Fraction, ...]] = []
    for i in range(n + 1):
        if i <= k - degree:
            new_pts.append(hom_pts[i])
        elif i >= k + 1:
            new_pts.append(hom_pts[i - 1])
        else:
            denom = knots[i + degree] - knots[i]
            alpha = (t - knots[i]) / denom
            one_m = _ONE - alpha
            new_pts.append(
                tuple(
                    one_m * hom_pts[i - 1][d] + alpha * hom_pts[i][d] for d in range(dim)
                )
            )
    return tuple(new_pts), new_knots


def _elevate_bezier_1d(
    seg: tuple[tuple[Fraction, ...], ...], target_deg: int, /
) -> tuple[tuple[Fraction, ...], ...]:
    pts = list(seg)
    dim = len(pts[0])
    while len(pts) - 1 < target_deg:
        p = len(pts) - 1
        nxt: list[tuple[Fraction, ...]] = []
        for i in range(p + 2):
            row = [_ZERO] * dim
            if i <= p:
                w = Fraction(p + 1 - i, p + 1)
                for d in range(dim):
                    row[d] += w * pts[i][d]
            if i > 0:
                w = Fraction(i, p + 1)
                for d in range(dim):
                    row[d] += w * pts[i - 1][d]
            nxt.append(tuple(row))
        pts = nxt
    return tuple(pts)


def _unify_1d_curves(
    first_pts: tuple[tuple[Fraction, ...], ...],
    first_knots: tuple[Fraction, ...],
    first_deg: int,
    second_pts: tuple[tuple[Fraction, ...], ...],
    second_knots: tuple[Fraction, ...],
    second_deg: int,
    /,
) -> tuple[
    tuple[tuple[Fraction, ...], ...],
    tuple[tuple[Fraction, ...], ...],
    tuple[Fraction, ...],
    int,
]:
    """Elevate & refine two 1D homogeneous B-spline curves on [a, b] to shared knots and degree."""
    target_deg = max(first_deg, second_deg)

    def to_c0_elevated(
        pts: tuple[tuple[Fraction, ...], ...],
        knots: tuple[Fraction, ...],
        deg: int,
    ) -> tuple[tuple[tuple[Fraction, ...], ...], tuple[Fraction, ...]]:
        if deg == target_deg:
            return pts, knots
        # Insert every interior knot to multiplicity deg for Bezier decomposition, then elevate each span.
        a, b = knots[deg], knots[len(pts)]
        interior = sorted({k for k in knots if a < k < b})
        cur_p, cur_k = pts, knots
        for k_val in interior:
            mult = sum(1 for kv in cur_k if kv == k_val)
            for _ in range(deg - mult):
                cur_p, cur_k = _insert_knot_1d(cur_p, cur_k, deg, k_val)
        n_spans = len(interior) + 1
        elev_pts: list[tuple[Fraction, ...]] = []
        for s in range(n_spans):
            seg = cur_p[s * deg : (s + 1) * deg + 1]
            e_seg = _elevate_bezier_1d(seg, target_deg)
            if s == 0:
                elev_pts.extend(e_seg)
            else:
                elev_pts.extend(e_seg[1:])
        new_k = [a] * (target_deg + 1)
        for k_val in interior:
            new_k.extend([k_val] * target_deg)
        new_k.extend([b] * (target_deg + 1))
        return tuple(elev_pts), tuple(new_k)

    p1, k1 = to_c0_elevated(first_pts, first_knots, first_deg)
    p2, k2 = to_c0_elevated(second_pts, second_knots, second_deg)

    # Merge knot multiplicities.
    all_vals = sorted(set(k1) | set(k2))
    a, b = all_vals[0], all_vals[-1]
    for kv in all_vals:
        if kv in (a, b):
            continue
        m1 = sum(1 for x in k1 if x == kv)
        m2 = sum(1 for x in k2 if x == kv)
        target_m = max(m1, m2)
        for _ in range(target_m - m1):
            p1, k1 = _insert_knot_1d(p1, k1, target_deg, kv)
        for _ in range(target_m - m2):
            p2, k2 = _insert_knot_1d(p2, k2, target_deg, kv)
    return p1, p2, k1, target_deg


def _exact_surface_boundary_hom(
    patch: BSplineSurfacePatch, axis: int, side: int, /
) -> tuple[tuple[tuple[Fraction, ...], ...], tuple[Fraction, ...], int]:
    ep = patch.exact_control_points
    ew = patch.exact_weights

    def to_frac(val: ExactScalar) -> Fraction:
        return val if isinstance(val, Fraction) else Fraction.from_float(float(val))

    if axis == 0:
        idx = 0 if side == 0 else len(ep) - 1
        pts_h = tuple(
            (
                to_frac(ep[idx][j][0]) * to_frac(ew[idx][j]),
                to_frac(ep[idx][j][1]) * to_frac(ew[idx][j]),
                to_frac(ep[idx][j][2]) * to_frac(ew[idx][j]),
                to_frac(ew[idx][j]),
            )
            for j in range(len(ep[idx]))
        )
        return pts_h, patch.exact_v_knots, patch.v_degree
    idx = 0 if side == 0 else len(ep[0]) - 1
    pts_h = tuple(
        (
            to_frac(ep[i][idx][0]) * to_frac(ew[i][idx]),
            to_frac(ep[i][idx][1]) * to_frac(ew[i][idx]),
            to_frac(ep[i][idx][2]) * to_frac(ew[i][idx]),
            to_frac(ew[i][idx]),
        )
        for i in range(len(ep))
    )
    return pts_h, patch.exact_u_knots, patch.u_degree


def _bspline_curve_from_hom(
    hom_pts: tuple[tuple[Fraction, ...], ...],
    knots: tuple[Fraction, ...],
    degree: int,
    /,
) -> BSplineCurve:
    pts_e = tuple((h[0] / h[3], h[1] / h[3], h[2] / h[3]) for h in hom_pts)
    wts_e = tuple(h[3] for h in hom_pts)
    pts_n = np.asarray([[float(c) for c in pt] for pt in pts_e], dtype=np.float64)
    wts_n = np.asarray([float(w) for w in wts_e], dtype=np.float64)
    k_n = np.asarray([float(k) for k in knots], dtype=np.float64)
    # Match exact shadow if binary64 equals exact; otherwise let BSplineCurve derive exact from binary64.
    pts_s = tuple(
        (
            Fraction.from_float(float(pts_n[i, 0])),
            Fraction.from_float(float(pts_n[i, 1])),
            Fraction.from_float(float(pts_n[i, 2])),
        )
        for i in range(len(pts_e))
    )
    wts_s = tuple(Fraction.from_float(float(wts_n[i])) for i in range(len(wts_e)))
    if pts_s == pts_e and wts_s == wts_e:
        return BSplineCurve(
            pts_n,
            wts_n,
            k_n,
            degree,
            exact_control_points=pts_e,
            exact_weights=wts_e,
            exact_knots=knots,
        )
    return BSplineCurve(pts_n, wts_n, k_n, degree, exact_knots=knots)


def _ruled_wall_patch_from_hom(
    c0_h: tuple[tuple[Fraction, ...], ...],
    c1_h: tuple[tuple[Fraction, ...], ...],
    u_knots: tuple[Fraction, ...],
    u_deg: int,
    /,
) -> BSplineSurfacePatch:
    n = len(c0_h)
    pts_n = np.empty((n, 2, 3), dtype=np.float64)
    wts_n = np.empty((n, 2), dtype=np.float64)
    pts_e: list[
        tuple[tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]
    ] = []
    wts_e: list[tuple[Fraction, Fraction]] = []
    for i in range(n):
        p0 = (c0_h[i][0] / c0_h[i][3], c0_h[i][1] / c0_h[i][3], c0_h[i][2] / c0_h[i][3])
        p1 = (c1_h[i][0] / c1_h[i][3], c1_h[i][1] / c1_h[i][3], c1_h[i][2] / c1_h[i][3])
        w0, w1 = c0_h[i][3], c1_h[i][3]
        pts_e.append((p0, p1))
        wts_e.append((w0, w1))
        pts_n[i, 0] = [float(c) for c in p0]
        pts_n[i, 1] = [float(c) for c in p1]
        wts_n[i, 0] = float(w0)
        wts_n[i, 1] = float(w1)
    vk_e = (_ZERO, _ZERO, _ONE, _ONE)
    uk_n = np.asarray([float(k) for k in u_knots], dtype=np.float64)
    vk_n = np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64)
    exact_match = all(
        Fraction.from_float(float(pts_n[i, j, ax])) == pts_e[i][j][ax]
        and Fraction.from_float(float(wts_n[i, j])) == wts_e[i][j]
        for i in range(n)
        for j in range(2)
        for ax in range(3)
    )
    if exact_match:
        return BSplineSurfacePatch(
            pts_n,
            wts_n,
            uk_n,
            vk_n,
            u_deg,
            1,
            exact_control_points=tuple(pts_e),
            exact_weights=tuple(wts_e),
            exact_u_knots=u_knots,
            exact_v_knots=vk_e,
        )
    return BSplineSurfacePatch(
        pts_n, wts_n, uk_n, vk_n, u_deg, 1, exact_u_knots=u_knots, exact_v_knots=vk_e
    )


def _unify_bspline_surfaces_pair(
    surf_lo: BSplineSurfacePatch, surf_hi: BSplineSurfacePatch, /
) -> tuple[BSplineSurfacePatch, BSplineSurfacePatch]:
    """Refine two BSplineSurfacePatch objects on the same UV domain to shared knots & degrees."""
    if (
        surf_lo.u_degree == surf_hi.u_degree
        and surf_lo.v_degree == surf_hi.v_degree
        and surf_lo.exact_u_knots == surf_hi.exact_u_knots
        and surf_lo.exact_v_knots == surf_hi.exact_v_knots
    ):
        return surf_lo, surf_hi

    def to_hom_grid(s: BSplineSurfacePatch) -> list[list[tuple[Fraction, ...]]]:
        ep, ew = s.exact_control_points, s.exact_weights

        def to_frac(val: ExactScalar) -> Fraction:
            return val if isinstance(val, Fraction) else Fraction.from_float(float(val))

        out: list[list[tuple[Fraction, ...]]] = []
        for i in range(len(ep)):
            row: list[tuple[Fraction, ...]] = []
            for j in range(len(ep[0])):
                w = to_frac(ew[i][j])
                c0 = to_frac(ep[i][j][0]) * w
                c1 = to_frac(ep[i][j][1]) * w
                c2 = to_frac(ep[i][j][2]) * w
                row.append((c0, c1, c2, w))
            out.append(row)
        return out

    g_lo = to_hom_grid(surf_lo)
    g_hi = to_hom_grid(surf_hi)
    # Unify along u (each v-column).
    u_lo_cols: list[tuple[tuple[Fraction, ...], ...]] = []
    u_hi_cols: list[tuple[tuple[Fraction, ...], ...]] = []
    uk_shared = surf_lo.exact_u_knots
    udeg_shared = max(surf_lo.u_degree, surf_hi.u_degree)
    # Use dummy first column of hi to unify each column of lo, and vice versa.
    ref_hi_col = tuple(g_hi[i][0] for i in range(len(g_hi)))
    ref_lo_col = tuple(g_lo[i][0] for i in range(len(g_lo)))
    for j in range(len(g_lo[0])):
        col = tuple(g_lo[i][j] for i in range(len(g_lo)))
        c1, _, uk_shared, udeg_shared = _unify_1d_curves(
            col,
            surf_lo.exact_u_knots,
            surf_lo.u_degree,
            ref_hi_col,
            surf_hi.exact_u_knots,
            surf_hi.u_degree,
        )
        u_lo_cols.append(c1)
    for j in range(len(g_hi[0])):
        col = tuple(g_hi[i][j] for i in range(len(g_hi)))
        _, c2, _, _ = _unify_1d_curves(
            ref_lo_col,
            surf_lo.exact_u_knots,
            surf_lo.u_degree,
            col,
            surf_hi.exact_u_knots,
            surf_hi.u_degree,
        )
        u_hi_cols.append(c2)

    nu = len(u_lo_cols[0])
    # Transpose to u-rows and unify along v.
    lo_rows_pre = [
        tuple(u_lo_cols[j][i] for j in range(len(u_lo_cols))) for i in range(nu)
    ]
    hi_rows_pre = [
        tuple(u_hi_cols[j][i] for j in range(len(u_hi_cols))) for i in range(nu)
    ]
    lo_rows: list[tuple[tuple[Fraction, ...], ...]] = []
    hi_rows: list[tuple[tuple[Fraction, ...], ...]] = []
    vk_shared = surf_lo.exact_v_knots
    vdeg_shared = max(surf_lo.v_degree, surf_hi.v_degree)
    for i in range(nu):
        r1, r2, vk_shared, vdeg_shared = _unify_1d_curves(
            lo_rows_pre[i],
            surf_lo.exact_v_knots,
            surf_lo.v_degree,
            hi_rows_pre[i],
            surf_hi.exact_v_knots,
            surf_hi.v_degree,
        )
        lo_rows.append(r1)
        hi_rows.append(r2)

    def from_hom_rows(
        rows: list[tuple[tuple[Fraction, ...], ...]],
    ) -> BSplineSurfacePatch:
        nv = len(rows[0])
        pts_n = np.empty((nu, nv, 3), dtype=np.float64)
        wts_n = np.empty((nu, nv), dtype=np.float64)
        for i in range(nu):
            for j in range(nv):
                h = rows[i][j]
                w = h[3]
                pts_n[i, j] = [float(h[0] / w), float(h[1] / w), float(h[2] / w)]
                wts_n[i, j] = float(w)
        return BSplineSurfacePatch(
            pts_n,
            wts_n,
            np.asarray([float(k) for k in uk_shared], dtype=np.float64),
            np.asarray([float(k) for k in vk_shared], dtype=np.float64),
            udeg_shared,
            vdeg_shared,
            exact_u_knots=uk_shared,
            exact_v_knots=vk_shared,
        )

    return from_hom_rows(lo_rows), from_hom_rows(hi_rows)


def _bspline_corner_exact(patch: BSplineSurfacePatch, i: int, j: int, /) -> _ExactVec3:
    p = patch.exact_control_points[i][j]
    return (
        _exact_scalar_fraction(p[0]),
        _exact_scalar_fraction(p[1]),
        _exact_scalar_fraction(p[2]),
    )


def _hom_boundaries_coincide(
    a: tuple[_ExactVec, ...],
    b: tuple[_ExactVec, ...],
    /,
) -> bool:
    if len(a) != len(b):
        return False
    if a == b:
        return True
    pts_a = np.asarray(
        [(float(r[0] / r[3]), float(r[1] / r[3]), float(r[2] / r[3])) for r in a],
        dtype=np.float64,
    )
    pts_b = np.asarray(
        [(float(r[0] / r[3]), float(r[1] / r[3]), float(r[2] / r[3])) for r in b],
        dtype=np.float64,
    )
    scale = max(1.0, float(np.linalg.norm(np.ptp(pts_a, axis=0))))
    return float(np.max(np.linalg.norm(pts_a - pts_b, axis=-1))) <= 1.0e-10 * scale


def _assemble_thickened_bspline_solid(
    surf_lo: BSplineSurfacePatch,
    surf_hi: BSplineSurfacePatch,
    orient: int,
    /,
    *,
    coordinate_contract: SpatialCoordinateContract,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
    u_closed: bool = False,
    v_closed: bool = False,
) -> tuple[BRepModel | None, frozenset[int], str]:
    """Assemble 2 compatible BSplineSurfacePatch faces + boundary walls (welding periodic seams)."""
    s_lo, s_hi = _unify_bspline_surfaces_pair(surf_lo, surf_hi)
    (u0, v0), (u1, v1) = s_lo.parameter_domain
    uv_box = np.asarray(((u0, v0), (u1, v1)), dtype=np.float64)

    lo_south, uk, udeg = _exact_surface_boundary_hom(s_lo, 1, 0)
    lo_north, _, _ = _exact_surface_boundary_hom(s_lo, 1, 1)
    lo_west, vk, vdeg = _exact_surface_boundary_hom(s_lo, 0, 0)
    lo_east, _, _ = _exact_surface_boundary_hom(s_lo, 0, 1)

    hi_south, _, _ = _exact_surface_boundary_hom(s_hi, 1, 0)
    hi_north, _, _ = _exact_surface_boundary_hom(s_hi, 1, 1)
    hi_west, _, _ = _exact_surface_boundary_hom(s_hi, 0, 0)
    hi_east, _, _ = _exact_surface_boundary_hom(s_hi, 0, 1)

    if u_closed and (
        not _hom_boundaries_coincide(lo_west, lo_east)
        or not _hom_boundaries_coincide(hi_west, hi_east)
    ):
        return (
            None,
            frozenset(),
            "Offset B-spline surface opened across periodic u-seam (non-C1 seam cannot be closed).",
        )
    if v_closed and (
        not _hom_boundaries_coincide(lo_south, lo_north)
        or not _hom_boundaries_coincide(hi_south, hi_north)
    ):
        return (
            None,
            frozenset(),
            "Offset B-spline surface opened across periodic v-seam (non-C1 seam cannot be closed).",
        )

    builder = _Builder()
    c_lo = tuple(
        _bspline_corner_exact(s_lo, i, j) for i, j in ((0, 0), (-1, 0), (-1, -1), (0, -1))
    )
    c_hi = tuple(
        _bspline_corner_exact(s_hi, i, j) for i, j in ((0, 0), (-1, 0), (-1, -1), (0, -1))
    )
    v_lo_0 = builder.vertex(
        (float(c_lo[0][0]), float(c_lo[0][1]), float(c_lo[0][2])), exact_point=c_lo[0]
    )
    v_lo_1 = (
        v_lo_0
        if u_closed
        else builder.vertex(
            (float(c_lo[1][0]), float(c_lo[1][1]), float(c_lo[1][2])), exact_point=c_lo[1]
        )
    )
    v_lo_3 = (
        v_lo_0
        if v_closed
        else builder.vertex(
            (float(c_lo[3][0]), float(c_lo[3][1]), float(c_lo[3][2])), exact_point=c_lo[3]
        )
    )
    v_lo_2 = (
        v_lo_3
        if u_closed
        else (
            v_lo_1
            if v_closed
            else builder.vertex(
                (float(c_lo[2][0]), float(c_lo[2][1]), float(c_lo[2][2])),
                exact_point=c_lo[2],
            )
        )
    )
    v_lo = (v_lo_0, v_lo_1, v_lo_2, v_lo_3)

    v_hi_0 = builder.vertex(
        (float(c_hi[0][0]), float(c_hi[0][1]), float(c_hi[0][2])), exact_point=c_hi[0]
    )
    v_hi_1 = (
        v_hi_0
        if u_closed
        else builder.vertex(
            (float(c_hi[1][0]), float(c_hi[1][1]), float(c_hi[1][2])), exact_point=c_hi[1]
        )
    )
    v_hi_3 = (
        v_hi_0
        if v_closed
        else builder.vertex(
            (float(c_hi[3][0]), float(c_hi[3][1]), float(c_hi[3][2])), exact_point=c_hi[3]
        )
    )
    v_hi_2 = (
        v_hi_3
        if u_closed
        else (
            v_hi_1
            if v_closed
            else builder.vertex(
                (float(c_hi[2][0]), float(c_hi[2][1]), float(c_hi[2][2])),
                exact_point=c_hi[2],
            )
        )
    )
    v_hi = (v_hi_0, v_hi_1, v_hi_2, v_hi_3)

    e_lo_south = builder.edge(
        _bspline_curve_from_hom(lo_south, uk, udeg), u0, u1, v_lo[0], v_lo[1]
    )
    e_lo_north = (
        e_lo_south
        if v_closed
        else builder.edge(
            _bspline_curve_from_hom(lo_north, uk, udeg), u0, u1, v_lo[3], v_lo[2]
        )
    )
    e_lo_west = builder.edge(
        _bspline_curve_from_hom(lo_west, vk, vdeg), v0, v1, v_lo[0], v_lo[3]
    )
    e_lo_east = (
        e_lo_west
        if u_closed
        else builder.edge(
            _bspline_curve_from_hom(lo_east, vk, vdeg), v0, v1, v_lo[1], v_lo[2]
        )
    )
    lo_edges = (e_lo_south, e_lo_east, e_lo_north, e_lo_west)

    e_hi_south = builder.edge(
        _bspline_curve_from_hom(hi_south, uk, udeg), u0, u1, v_hi[0], v_hi[1]
    )
    e_hi_north = (
        e_hi_south
        if v_closed
        else builder.edge(
            _bspline_curve_from_hom(hi_north, uk, udeg), u0, u1, v_hi[3], v_hi[2]
        )
    )
    e_hi_west = builder.edge(
        _bspline_curve_from_hom(hi_west, vk, vdeg), v0, v1, v_hi[0], v_hi[3]
    )
    e_hi_east = (
        e_hi_west
        if u_closed
        else builder.edge(
            _bspline_curve_from_hom(hi_east, vk, vdeg), v0, v1, v_hi[1], v_hi[2]
        )
    )
    hi_edges = (e_hi_south, e_hi_east, e_hi_north, e_hi_west)

    pc_uv = (
        LineCurve((0.0, v0), (1.0, 0.0)),
        LineCurve((u1, 0.0), (0.0, 1.0)),
        LineCurve((0.0, v1), (1.0, 0.0)),
        LineCurve((u0, 0.0), (0.0, 1.0)),
    )
    for face_patch, face_orient, face_tag, edges in (
        (s_lo, -orient, "thicken_bottom", lo_edges),
        (s_hi, orient, "thicken_top", hi_edges),
    ):
        builder.face(
            face_patch,
            uv_box,
            face_orient,
            face_tag,
            [
                [
                    builder.coedge(edges[0], 1, pc_uv[0]),
                    builder.coedge(edges[1], 1, pc_uv[1]),
                    builder.coedge(edges[2], -1, pc_uv[2]),
                    builder.coedge(edges[3], -1, pc_uv[3]),
                ]
            ],
        )

    created_walls: list[int] = []
    if not (u_closed and v_closed):
        ev0 = builder.edge(ExactLineCurve(c_lo[0], c_hi[0]), 0.0, 1.0, v_lo[0], v_hi[0])
        ev1 = (
            ev0
            if u_closed
            else builder.edge(
                ExactLineCurve(c_lo[1], c_hi[1]), 0.0, 1.0, v_lo[1], v_hi[1]
            )
        )
        ev3 = (
            ev0
            if v_closed
            else builder.edge(
                ExactLineCurve(c_lo[3], c_hi[3]), 0.0, 1.0, v_lo[3], v_hi[3]
            )
        )
        ev2 = (
            ev3
            if u_closed
            else (
                ev1
                if v_closed
                else builder.edge(
                    ExactLineCurve(c_lo[2], c_hi[2]), 0.0, 1.0, v_lo[2], v_hi[2]
                )
            )
        )
        u_box = np.asarray(((u0, 0.0), (u1, 1.0)), dtype=np.float64)
        v_box = np.asarray(((v0, 0.0), (v1, 1.0)), dtype=np.float64)
        pc_bot = LineCurve((0.0, 0.0), (1.0, 0.0))
        pc_top = LineCurve((0.0, 1.0), (1.0, 0.0))
        active_walls: list[
            tuple[
                str,
                BSplineSurfacePatch,
                np.ndarray,
                int,
                int,
                int,
                int,
                int,
                LineCurve,
                LineCurve,
            ]
        ] = []
        if not v_closed:
            active_walls.append(
                (
                    "south",
                    _ruled_wall_patch_from_hom(lo_south, hi_south, uk, udeg),
                    u_box,
                    orient,
                    lo_edges[0],
                    hi_edges[0],
                    ev1,
                    ev0,
                    LineCurve((u1, 0.0), (0.0, 1.0)),
                    LineCurve((u0, 0.0), (0.0, 1.0)),
                )
            )
            active_walls.append(
                (
                    "north",
                    _ruled_wall_patch_from_hom(lo_north, hi_north, uk, udeg),
                    u_box,
                    -orient,
                    lo_edges[2],
                    hi_edges[2],
                    ev2,
                    ev3,
                    LineCurve((u1, 0.0), (0.0, 1.0)),
                    LineCurve((u0, 0.0), (0.0, 1.0)),
                )
            )
        if not u_closed:
            active_walls.append(
                (
                    "east",
                    _ruled_wall_patch_from_hom(lo_east, hi_east, vk, vdeg),
                    v_box,
                    orient,
                    lo_edges[1],
                    hi_edges[1],
                    ev2,
                    ev1,
                    LineCurve((v1, 0.0), (0.0, 1.0)),
                    LineCurve((v0, 0.0), (0.0, 1.0)),
                )
            )
            active_walls.append(
                (
                    "west",
                    _ruled_wall_patch_from_hom(lo_west, hi_west, vk, vdeg),
                    v_box,
                    -orient,
                    lo_edges[3],
                    hi_edges[3],
                    ev3,
                    ev0,
                    LineCurve((v1, 0.0), (0.0, 1.0)),
                    LineCurve((v0, 0.0), (0.0, 1.0)),
                )
            )
        for (
            w_name,
            w_patch,
            w_box,
            w_orient,
            e_lo,
            e_hi,
            e_right,
            e_left,
            pc_r,
            pc_l,
        ) in active_walls:
            ok, _, reason = certify_surface_regularity(w_patch)
            if not ok:
                return (
                    None,
                    frozenset(),
                    f"Thickened B-spline {w_name} wall regularity failed: {reason}",
                )
            wf = builder.face(
                w_patch,
                w_box,
                w_orient,
                f"thicken_wall_{w_name}",
                [
                    [
                        builder.coedge(e_lo, 1, pc_bot),
                        builder.coedge(e_right, 1, pc_r),
                        builder.coedge(e_hi, -1, pc_top),
                        builder.coedge(e_left, -1, pc_l),
                    ]
                ],
            )
            created_walls.append(wf)
        shell_faces: tuple[tuple[int, ...], ...] | None = None
        shell_orients: tuple[tuple[int, ...], ...] | None = None
        solid_shells: tuple[tuple[int, ...], ...] | None = None
    else:
        shell_faces = ((1,), (0,))
        shell_orients = ((1,), (1,))
        solid_shells = ((0, 1),)

    geom, patches, bounds, orients, tags, trims = builder.geometry(
        solid=True,
        shell_faces=shell_faces,
        shell_orientations=shell_orients,
        solid_shells=solid_shells,
    )
    model = assemble_brep_model(
        geom,
        patches,
        bounds,
        orients,
        tags,
        coordinate_contract=coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=trims,
    )
    return model, frozenset(created_walls), ""


def _build_certified_bspline_offset(
    patch: BSplineSurfacePatch,
    orient: int,
    dist: float,
    approximation_policy: CertifiedApproximationPolicy,
    deg_u: int,
    deg_v: int,
    /,
) -> tuple[BSplineSurfacePatch | None, float, float, float, str]:
    if dist == 0.0:
        ok, j_b, msg = certify_surface_regularity(patch)
        if not ok:
            return None, float("inf"), float("inf"), 0.0, msg
        return patch, 0.0, 0.0, j_b, ""
    u_sp = max(2, len(set(patch.exact_u_knots)) - 1)
    v_sp = max(2, len(set(patch.exact_v_knots)) - 1)
    last_pos = float("inf")
    last_ang = float("inf")
    while (
        u_sp <= approximation_policy.max_spans and v_sp <= approximation_policy.max_spans
    ):
        cand = _fit_offset_bspline_surface(patch, orient, dist, u_sp, v_sp, deg_u, deg_v)
        ok_bounds, pos_b, ang_b = _certify_offset_approximation_bounds(
            patch,
            cand,
            orient,
            dist,
            approximation_policy.position_tolerance,
            approximation_policy.angular_tolerance,
        )
        last_pos, last_ang = pos_b, ang_b
        if ok_bounds:
            ok_reg, j_cand, reg_msg = certify_surface_regularity(cand)
            if ok_reg:
                return cand, pos_b, ang_b, j_cand, ""
            return None, pos_b, ang_b, 0.0, reg_msg
        if (
            u_sp * 2 > approximation_policy.max_spans
            or v_sp * 2 > approximation_policy.max_spans
        ):
            break
        u_sp *= 2
        v_sp *= 2
    return (
        None,
        last_pos,
        last_ang,
        0.0,
        f"Offset B-spline approximation could not meet tolerances within max_spans={approximation_policy.max_spans} "
        f"(position_bound={last_pos:.3e}, angular_bound={last_ang:.3e}).",
    )
