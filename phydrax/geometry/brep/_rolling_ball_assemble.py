#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Watertight B-Rep solid assembly and orchestration for certified rolling-ball blends."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Literal, SupportsFloat, TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from ..._meshcore import CadModel
from ..._validation import positive_finite_float
from ...typing import checked, parse
from .._meshing_domain import MeshingDomain
from ._bspline_ops import (
    bspline_basis_matrix,
    eval_curve_point_and_tangent_host,
    greville_abscissae,
)
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
)
from ._constructors import (
    _Builder,
    assemble_brep_model,
    BRepTessellationPolicy,
)
from ._coons_reparam import (
    _coons_reparameterize_4sided_face,
    _eval_pcurve_chain,
)
from ._differentiable import FixedTopologyBRepSource
from ._model import (
    _certify_edge_face_gap_bounds,
    BRepEntityId,
    BRepModel,
)
from ._native_bundle import (
    cad_geometry_bundle,
    CadBundleSupportError,
    coefficient_bounds,
)
from ._parameter_range import CertifiedParameterRange, unknown_parameter_range
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
)
from ._rolling_ball_certify import (
    _certify_bspline_ribbon_against_reference,
    _check_inter_ribbon_separation,
    _convert_and_recertify_quartic_ribbon,
    _validate_2d_uv_loop_non_self_intersecting,
)
from ._rolling_ball_coons import _build_corner_cap_for_vertex
from ._rolling_ball_trace import (
    _check_evidence_policy,
    _check_policy_patch_limits,
    _classify_edge_convexity,
    _CoonsFaceSpec,
    _CoonsSideSpec,
    _CornerCapData,
    _edge_arc_length,
    _edge_face_coedge_pair,
    _edges_are_g1_smooth_at_vertex,
    _eval_curve_batch_host,
    _extract_bspline_curve_subinterval,
    _extract_bspline_v_subsurface,
    _extrapolate_guide_curve,
    _fit_cubic_bspline_1d,
    _insert_knot_1d,
    _is_real_scalar,
    _native_result_to_patches,
    _NATIVE_STATUS_MAP,
    _plane_unit_normal,
    _plane_uv,
    _precompute_edge_classifications,
    _project_point_to_patch,
    _refit_trimmed_ribbon_to_planes,
    _reverse_bspline_curve,
    _ribbon_end_plane_gap,
    _RollingBallRealizationSpec,
    _split_bezier_half,
    _surface_point_and_normal,
    _trace_native_blend_ribbon,
    _TracedEdgeData,
    BlendProfileMode,
    BlendRadiusLaw,
    CornerBlendStrategy,
    propagate_g1_edge_chain,
)


if TYPE_CHECKING:
    from ._fillet import BRepBlendResult, BRepBlendSensitivityStatus, BRepBlendStatus


def _trim_unblended_curve(
    curve: AbstractCurve,
    t0: float,
    t1: float,
    p_start: np.ndarray,
    p_end: np.ndarray,
    /,
    *,
    exact_start: tuple[Fraction, ...] | None = None,
    exact_end: tuple[Fraction, ...] | None = None,
) -> tuple[AbstractCurve, float, float]:
    """Return curve and exact parameter subinterval [a, b] between p_start and p_end."""
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        if exact_start is None and exact_end is None:
            return LineCurve(p_start, p_end - p_start), 0.0, 1.0
        fa = (
            exact_start
            if exact_start is not None
            else tuple(Fraction.from_float(float(c)) for c in p_start)
        )
        fb = (
            exact_end
            if exact_end is not None
            else tuple(Fraction.from_float(float(c)) for c in p_end)
        )
        fd = tuple(b_c - a_c for a_c, b_c in zip(fa, fb, strict=True))
        return (
            LineCurve(
                np.asarray([float(c) for c in fa], dtype=np.float64),
                np.asarray([float(c) for c in fd], dtype=np.float64),
                origin_exact=fa,
                direction_exact=fd,
            ),
            0.0,
            1.0,
        )
    if isinstance(curve, CircleCurve):
        # Solve angle parameters nearest t0 and t1
        center = np.asarray(curve.center, dtype=np.float64)
        e1 = np.asarray(curve.first_axis, dtype=np.float64)
        e2 = np.asarray(curve.second_axis, dtype=np.float64)

        def nearest_angle(pt: np.ndarray, ref_t: float) -> float:
            d = pt - center
            ang = math.atan2(float(np.dot(d, e2)), float(np.dot(d, e1)))
            turns = round((ref_t - ang) / (2.0 * math.pi))
            return ang + turns * 2.0 * math.pi

        a = nearest_angle(p_start, t0)
        b = nearest_angle(p_end, t1)
        if b < a:
            b += 2.0 * math.pi
        return curve, a, b

    def project_1d(target: np.ndarray, t_init: float) -> float:
        t = float(np.clip(t_init, t0, t1))
        for _ in range(25):
            pt, dt = eval_curve_point_and_tangent_host(curve, t)
            diff = pt - target
            denom = float(np.dot(dt, dt))
            if denom <= 1.0e-26:
                break
            step = float(np.dot(diff, dt)) / denom
            t_new = float(np.clip(t - step, t0, t1))
            if abs(t_new - t) <= 1.0e-14:
                return t_new
            t = t_new
        return t

    a = project_1d(p_start, t0)
    b = project_1d(p_end, t1)
    if isinstance(curve, BSplineCurve):
        return _extract_bspline_curve_subinterval(curve, a, b, normalize=True), 0.0, 1.0
    return curve, a, b


def _project_curve_to_plane(
    curve: AbstractCurve,
    t0: float,
    t1: float,
    patch: PlanePatch,
    /,
    *,
    uv_start: np.ndarray | None = None,
    uv_end: np.ndarray | None = None,
) -> AbstractCurve:
    """Return exact 2D p-curve on patch whose lift matches curve over [t0, t1]."""
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        if uv_start is not None and uv_end is not None:
            if t0 == 0.0 and t1 == 1.0:
                return BSplineCurve(
                    np.stack((uv_start, uv_end), axis=0),
                    np.ones((2,), dtype=np.float64),
                    np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
                    1,
                )
            span = t1 - t0
            slope = (uv_end - uv_start) / span
            return LineCurve(uv_start - t0 * slope, slope)
        if isinstance(curve, LineCurve):
            o = np.asarray(curve.origin, dtype=np.float64)
            d = np.asarray(curve.direction, dtype=np.float64)
            u0 = _plane_uv(patch, o)
            u1 = _plane_uv(patch, o + d)
            return LineCurve(u0, u1 - u0)
        u0 = _plane_uv(patch, np.asarray(curve.first, dtype=np.float64))
        u1 = _plane_uv(patch, np.asarray(curve.last, dtype=np.float64))
        return ExactLineCurve(u0, u1)
    if isinstance(curve, BSplineCurve):
        ctrl3 = np.asarray(curve.control_points, dtype=np.float64)
        ctrl2 = np.stack([_plane_uv(patch, pt) for pt in ctrl3], axis=0)
        if uv_start is not None:
            ctrl2[0] = uv_start
        if uv_end is not None:
            ctrl2[-1] = uv_end
        return BSplineCurve(
            ctrl2,
            np.asarray(curve.weights, dtype=np.float64),
            np.asarray(curve.knots, dtype=np.float64),
            curve.degree,
        )
    if isinstance(curve, CircleCurve):
        c2 = _plane_uv(patch, np.asarray(curve.center, dtype=np.float64))
        o = np.asarray(patch.origin, dtype=np.float64)
        a1 = _plane_uv(patch, o + np.asarray(curve.first_axis, dtype=np.float64))
        a2 = _plane_uv(patch, o + np.asarray(curve.second_axis, dtype=np.float64))
        r = float(np.asarray(curve.radius, dtype=np.float64))
        n1 = float(np.linalg.norm(a1))
        n2 = float(np.linalg.norm(a2))
        if n1 > 1.0e-12 and n2 > 1.0e-12:
            u1 = a1 / n1
            u2 = a2 / n2
            if abs(float(np.dot(u1, u2))) <= 1.0e-11:
                if abs(n1 - n2) <= 1.0e-12 * max(1.0, n1, n2):
                    return CircleCurve(c2, u1, u2, r * n1)
                return EllipseCurve(c2, u1, u2, r * n1, r * n2)
    # Fallback: sample cubic B-spline p-curve over [t0, t1]
    ts = np.linspace(t0, t1, 13, dtype=np.float64)
    pts = _eval_curve_batch_host(curve, ts)
    uvs = np.stack([_plane_uv(patch, pt) for pt in pts], axis=0)
    if uv_start is not None:
        uvs[0] = uv_start
    if uv_end is not None:
        uvs[-1] = uv_end
    ctrl2, knots = _fit_cubic_bspline_1d(ts, uvs)
    if uv_start is not None:
        ctrl2[0] = uv_start
    if uv_end is not None:
        ctrl2[-1] = uv_end
    return BSplineCurve(ctrl2, np.ones((ctrl2.shape[0],), dtype=np.float64), knots, 3)


def _curve_is_affine_2d(curve: AbstractCurve, /) -> LineCurve | None:
    if isinstance(curve, LineCurve):
        return curve
    if isinstance(curve, ExactLineCurve):
        return LineCurve(
            np.asarray(curve.first, dtype=np.float64),
            np.asarray(curve.last, dtype=np.float64)
            - np.asarray(curve.first, dtype=np.float64),
        )
    if isinstance(curve, BSplineCurve):
        ctrl = np.asarray(curve.control_points, dtype=np.float64)
        w = np.asarray(curve.weights, dtype=np.float64)
        if np.max(np.abs(w - w[0])) > 1.0e-12:
            return None
        p0, p1 = ctrl[0], ctrl[-1]
        d = p1 - p0
        dlen = float(np.linalg.norm(d))
        if dlen <= 1.0e-14:
            return None
        knots = np.asarray(curve.knots, dtype=np.float64)
        lo, hi = float(knots[curve.degree]), float(knots[ctrl.shape[0]])
        ts = np.linspace(lo, hi, 11, dtype=np.float64)
        pts = _eval_curve_batch_host(curve, ts)
        fracs = (ts - lo) / (hi - lo)
        expected = p0[None, :] + fracs[:, None] * d[None, :]
        if float(np.max(np.linalg.norm(pts - expected, axis=-1))) > 1.0e-11 * max(
            1.0, dlen
        ):
            return None
        return LineCurve(p0 - (lo / (hi - lo)) * d, d / (hi - lo))
    return None


def _rebuild_closed_loop_edge_solid(
    model: BRepModel,
    td: _TracedEdgeData,
    policy: CertifiedApproximationPolicy,
    *,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> tuple[
    BRepModel | None,
    CertifiedApproximationEvidence | None,
    _RollingBallRealizationSpec | None,
    str,
]:
    """Rebuild a solid when blending a single closed periodic seam edge (start_v == end_v).

    Splits the closed ribbon and curved support wall at s = 0.5 into two open halves
    so the rebuilt solid has zero self-seam edges and passes exact gap certification.
    """
    # Split ribbon into half A [0, 0.5] and half B [0.5, 1.0]
    rib_a = _extract_bspline_v_subsurface(td.surface, 0.0, 0.5, normalize=True)
    rib_b = _extract_bspline_v_subsurface(td.surface, 0.5, 1.0, normalize=True)
    r1_a = _extract_bspline_curve_subinterval(td.rail1_curve, 0.0, 0.5, normalize=True)
    r1_b = _extract_bspline_curve_subinterval(td.rail1_curve, 0.5, 1.0, normalize=True)
    r1p_a = _extract_bspline_curve_subinterval(td.rail1_pcurve, 0.0, 0.5, normalize=True)
    r1p_b = _extract_bspline_curve_subinterval(td.rail1_pcurve, 0.5, 1.0, normalize=True)
    r2_a = _extract_bspline_curve_subinterval(td.rail2_curve, 0.0, 0.5, normalize=True)
    r2_b = _extract_bspline_curve_subinterval(td.rail2_curve, 0.5, 1.0, normalize=True)
    r2p_a = _extract_bspline_curve_subinterval(td.rail2_pcurve, 0.0, 0.5, normalize=True)
    r2p_b = _extract_bspline_curve_subinterval(td.rail2_pcurve, 0.5, 1.0, normalize=True)

    # Identify planar cap face and curved wall face (e.g. cylinder/cone/sphere)
    f_l, f_r = td.f_left, td.f_right
    p_l, p_r = model.patches[f_l], model.patches[f_r]
    orient = np.asarray(model.orientation, dtype=np.float64)
    g = model.geometry
    # General split-wall solid builder for closed-seam solids (e.g. cylinder/cone/sphere with 2 caps)
    if not (isinstance(p_l, PlanePatch) ^ isinstance(p_r, PlanePatch)):
        return (
            None,
            None,
            None,
            "Closed-seam blend requires one planar cap and one curved wall.",
        )
    cap_face = f_l if isinstance(p_l, PlanePatch) else f_r
    wall_face = f_r if cap_face == f_l else f_l
    cap_patch = model.patches[cap_face]
    wall_patch = model.patches[wall_face]
    if not isinstance(cap_patch, PlanePatch):
        return None, None, None, "Expected PlanePatch cap."

    # Find the other (bottom) closed edge on wall_face
    wall_edges = [
        g.coedge_edges[ce]
        for loop in g.face_loops[wall_face]
        for ce in loop
        if g.edge_curves[g.coedge_edges[ce]] >= 0 and g.coedge_edges[ce] != td.edge_index
    ]
    closed_other_edges = [
        e
        for e in dict.fromkeys(wall_edges)
        if g.edge_vertices[e][0] == g.edge_vertices[e][1]
    ]
    if len(closed_other_edges) != 1:
        return (
            None,
            None,
            None,
            "Closed-seam wall must have one opposite closed cap edge.",
        )
    bot_edge = closed_other_edges[0]
    bot_faces = [f for f in model.topology.edge_faces[bot_edge] if f != wall_face]
    if len(bot_faces) != 1 or not isinstance(model.patches[bot_faces[0]], PlanePatch):
        return None, None, None, "Closed-seam solid requires a planar opposite cap."
    bot_face = bot_faces[0]
    bot_patch = model.patches[bot_face]
    if not isinstance(bot_patch, PlanePatch):
        return None, None, None, "Expected PlanePatch opposite cap."

    # Rail curves on cap vs wall
    if cap_face == f_l:
        cap_r_a, cap_r_b = r1_a, r1_b
        wall_r_a, wall_r_b = r2_a, r2_b
        wall_rp_a, wall_rp_b = r2p_a, r2p_b
        cap_on_u0 = True
    else:
        cap_r_a, cap_r_b = r2_a, r2_b
        wall_r_a, wall_r_b = r1_a, r1_b
        wall_rp_a, wall_rp_b = r1p_a, r1p_b
        cap_on_u0 = False

    # Verify periodic closure across seam s = 0 / s = 1 (catches non-periodic laws like linear(r0, r1).)
    cap_seam_gap = float(
        np.linalg.norm(
            np.asarray(cap_r_b.control_points[-1], dtype=np.float64)
            - np.asarray(cap_r_a.control_points[0], dtype=np.float64)
        )
    )
    wall_seam_gap = float(
        np.linalg.norm(
            np.asarray(wall_r_b.control_points[-1], dtype=np.float64)
            - np.asarray(wall_r_a.control_points[0], dtype=np.float64)
        )
    )
    rib_seam_gap = float(
        np.max(
            np.linalg.norm(
                np.asarray(rib_b.control_points[:, -1, :], dtype=np.float64)
                - np.asarray(rib_a.control_points[:, 0, :], dtype=np.float64),
                axis=-1,
            )
        )
    )
    if max(cap_seam_gap, wall_seam_gap, rib_seam_gap) > max(
        1.0e-9, policy.position_tolerance
    ):
        return (
            None,
            None,
            None,
            "Closed-loop blend is not periodic at seam s=0/s=1 "
            f"(max seam gap={max(cap_seam_gap, wall_seam_gap, rib_seam_gap):.3e}); "
            "closed loops require a periodic radius law with R(0) == R(1).",
        )

    # Construct 2 Coons-reparameterized wall halves matching wall_r_a/b and bot_edge halves.
    bt0, bt1 = (float(v) for v in np.asarray(g.edge_ranges[bot_edge], dtype=np.float64))
    wall_bot_ce = next(
        ce
        for loop in g.face_loops[wall_face]
        for ce in loop
        if g.coedge_edges[ce] == bot_edge
    )
    wall_bot_pc = g.pcurves[wall_bot_ce]
    uv_top_0 = np.asarray(wall_rp_a.control_points[0], dtype=np.float64)
    uv_top_mid = np.asarray(wall_rp_a.control_points[-1], dtype=np.float64)
    uv_top_1 = np.asarray(wall_rp_b.control_points[-1], dtype=np.float64)
    uv_bot_start, uv_bot_mid, uv_bot_end = _eval_curve_batch_host(
        wall_bot_pc, np.asarray((bt0, 0.5 * (bt0 + bt1), bt1), dtype=np.float64)
    )
    # Detect periodic (loop) axis vs constant axial axis dynamically.
    span_top_u = abs(float(uv_top_1[0] - uv_top_0[0]))
    span_top_v = abs(float(uv_top_1[1] - uv_top_0[1]))
    periodic_axis = 0 if span_top_u >= span_top_v else 1
    axial_axis = 1 - periodic_axis
    # Verify bottom cap p-curve is constant along axial_axis
    bot_axial_var = max(
        abs(float(uv_bot_mid[axial_axis] - uv_bot_start[axial_axis])),
        abs(float(uv_bot_end[axial_axis] - uv_bot_start[axial_axis])),
    )
    if bot_axial_var > 1.0e-7:
        return (
            None,
            None,
            None,
            "Closed-seam opposite cap trim is not isoparametric on the curved wall.",
        )
    val_bot_ax = float(uv_bot_start[axial_axis])
    uv_b0 = np.empty((2,), dtype=np.float64)
    uv_bm = np.empty((2,), dtype=np.float64)
    uv_b1 = np.empty((2,), dtype=np.float64)
    uv_b0[periodic_axis], uv_b0[axial_axis] = float(uv_top_0[periodic_axis]), val_bot_ax
    uv_bm[periodic_axis], uv_bm[axial_axis] = float(uv_top_mid[periodic_axis]), val_bot_ax
    uv_b1[periodic_axis], uv_b1[axial_axis] = float(uv_top_1[periodic_axis]), val_bot_ax

    # Fit bottom 3D half curves as cubic B-splines; align wall_b seam knots/controls to wall_a.
    def fit_wall_half(
        rp_top: BSplineCurve,
        r3_top: BSplineCurve,
        uv_lo: np.ndarray,
        uv_hi: np.ndarray,
        west_3d: BSplineCurve | None = None,
        east_3d: BSplineCurve | None = None,
    ) -> tuple[BSplineSurfacePatch, BSplineCurve, float, float, float] | None:
        south_pc = LineCurve(uv_lo, uv_hi - uv_lo)
        east_pc = LineCurve(
            uv_hi, np.asarray(rp_top.control_points[-1], dtype=np.float64) - uv_hi
        )
        west_pc = LineCurve(
            uv_lo, np.asarray(rp_top.control_points[0], dtype=np.float64) - uv_lo
        )
        res = _coons_reparameterize_4sided_face(
            wall_patch,
            int(orient[wall_face]),
            (
                ((south_pc, 0.0, 1.0, False),),
                ((east_pc, 0.0, 1.0, False),),
                ((rp_top, 0.0, 1.0, False),),
                ((west_pc, 0.0, 1.0, False),),
            ),
            (None, east_3d, r3_top, west_3d),
            policy,
        )
        if res is None:
            return None
        w_patch, w_pos, w_ang, w_jac = res
        bot_ctrl = np.asarray(w_patch.control_points[:, 0, :], dtype=np.float64)
        bot_w = np.asarray(w_patch.weights[:, 0], dtype=np.float64)
        bot_crv = BSplineCurve(
            bot_ctrl,
            bot_w,
            np.asarray(w_patch.u_knots, dtype=np.float64),
            w_patch.u_degree,
        )
        return w_patch, bot_crv, w_pos, w_ang, w_jac

    half_a = fit_wall_half(wall_rp_a, wall_r_a, uv_b0, uv_bm)
    if half_a is None:
        return (
            None,
            None,
            None,
            "Failed to fit certified trimmed wall patch A for closed-seam blend.",
        )
    wall_a, bot_a, wa_pos, wa_ang, wa_jac = half_a
    t_knots_w = np.asarray(wall_a.v_knots, dtype=np.float64)
    crv_seam_0 = BSplineCurve(
        np.asarray(wall_a.control_points[0, :, :], dtype=np.float64),
        np.asarray(wall_a.weights[0, :], dtype=np.float64),
        t_knots_w,
        wall_a.v_degree,
    )
    crv_seam_m = BSplineCurve(
        np.asarray(wall_a.control_points[-1, :, :], dtype=np.float64),
        np.asarray(wall_a.weights[-1, :], dtype=np.float64),
        t_knots_w,
        wall_a.v_degree,
    )
    # Pin wall_b's west seam to crv_seam_m and east seam to crv_seam_0 so seams match identically.
    half_b = fit_wall_half(
        wall_rp_b, wall_r_b, uv_bm, uv_b1, west_3d=crv_seam_m, east_3d=crv_seam_0
    )
    if half_b is None:
        return (
            None,
            None,
            None,
            "Failed to fit certified trimmed wall patch B for closed-seam blend.",
        )
    wall_b, bot_b, wb_pos, wb_ang, wb_jac = half_b

    # Assemble 6-face watertight solid: cap, bot, wall_a, wall_b, rib_a, rib_b.
    builder = _Builder()
    v_cap_0 = builder.vertex(np.asarray(cap_r_a.control_points[0], dtype=np.float64))
    v_cap_m = builder.vertex(np.asarray(cap_r_a.control_points[-1], dtype=np.float64))
    v_wall_0 = builder.vertex(np.asarray(wall_r_a.control_points[0], dtype=np.float64))
    v_wall_m = builder.vertex(np.asarray(wall_r_a.control_points[-1], dtype=np.float64))
    v_bot_0 = builder.vertex(np.asarray(bot_a.control_points[0], dtype=np.float64))
    v_bot_m = builder.vertex(np.asarray(bot_a.control_points[-1], dtype=np.float64))

    e_cap_a = builder.edge(cap_r_a, 0.0, 1.0, v_cap_0, v_cap_m)
    e_cap_b = builder.edge(cap_r_b, 0.0, 1.0, v_cap_m, v_cap_0)
    e_wall_a = builder.edge(wall_r_a, 0.0, 1.0, v_wall_0, v_wall_m)
    e_wall_b = builder.edge(wall_r_b, 0.0, 1.0, v_wall_m, v_wall_0)
    e_bot_a = builder.edge(bot_a, 0.0, 1.0, v_bot_0, v_bot_m)
    e_bot_b = builder.edge(bot_b, 0.0, 1.0, v_bot_m, v_bot_0)

    # Cross-section seam edges between rib_a and rib_b at v=0 and v=1
    u_knots_r = np.asarray(rib_a.u_knots, dtype=np.float64)
    crv_rib_0 = BSplineCurve(
        np.asarray(rib_a.control_points[:, 0, :], dtype=np.float64),
        np.asarray(rib_a.weights[:, 0], dtype=np.float64),
        u_knots_r,
        rib_a.u_degree,
    )
    crv_rib_m = BSplineCurve(
        np.asarray(rib_a.control_points[:, -1, :], dtype=np.float64),
        np.asarray(rib_a.weights[:, -1], dtype=np.float64),
        u_knots_r,
        rib_a.u_degree,
    )
    if cap_on_u0:
        e_rib_0 = builder.edge(crv_rib_0, 0.0, 1.0, v_cap_0, v_wall_0)
        e_rib_m = builder.edge(crv_rib_m, 0.0, 1.0, v_cap_m, v_wall_m)
    else:
        e_rib_0 = builder.edge(crv_rib_0, 0.0, 1.0, v_wall_0, v_cap_0)
        e_rib_m = builder.edge(crv_rib_m, 0.0, 1.0, v_wall_m, v_cap_m)

    # Vertical seam edges between wall_a and wall_b (already aligned.)
    e_seam_0 = builder.edge(crv_seam_0, 0.0, 1.0, v_bot_0, v_wall_0)
    e_seam_m = builder.edge(crv_seam_m, 0.0, 1.0, v_bot_m, v_wall_m)

    # Helper to add a 4-sided [0, 1]^2 spline face with CCW UV loop:
    # bottom (t=0, s:0->1), right (s=1, t:0->1), top (t=1, s:1->0), left (s=0, t:1->0)
    def add_unit_spline_face(
        patch: BSplineSurfacePatch,
        face_orient: int,
        tag: str,
        e_bot: tuple[int, int],
        e_right: tuple[int, int],
        e_top: tuple[int, int],
        e_left: tuple[int, int],
    ) -> int:
        c0 = builder.coedge(
            e_bot[0],
            e_bot[1],
            LineCurve((0.0, 0.0), (1.0, 0.0))
            if e_bot[1] > 0
            else LineCurve((1.0, 0.0), (-1.0, 0.0)),
        )
        c1 = builder.coedge(
            e_right[0],
            e_right[1],
            LineCurve((1.0, 0.0), (0.0, 1.0))
            if e_right[1] > 0
            else LineCurve((1.0, 1.0), (0.0, -1.0)),
        )
        c2 = builder.coedge(
            e_top[0],
            e_top[1],
            LineCurve((1.0, 1.0), (-1.0, 0.0))
            if e_top[1] > 0
            else LineCurve((0.0, 1.0), (1.0, 0.0)),
        )
        c3 = builder.coedge(
            e_left[0],
            e_left[1],
            LineCurve((0.0, 1.0), (0.0, -1.0))
            if e_left[1] > 0
            else LineCurve((0.0, 0.0), (0.0, 1.0)),
        )
        return builder.face(
            patch,
            np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
            face_orient,
            tag,
            [[c0, c1, c2, c3]],
        )

    # Determine orientations of wall_a, wall_b, rib_a, rib_b by comparing raw normals with source outward normals
    _, _, _, n_wa = _surface_point_and_normal(
        wall_a, np.asarray((0.5, 0.5), dtype=np.float64)
    )
    mid_src_uv = np.empty((2,), dtype=np.float64)
    mid_src_uv[periodic_axis] = 0.5 * (uv_b0[periodic_axis] + uv_bm[periodic_axis])
    mid_src_uv[axial_axis] = 0.5 * (val_bot_ax + float(uv_top_0[axial_axis]))
    _, _, _, n_wsrc = _surface_point_and_normal(wall_patch, mid_src_uv)
    o_wall = 1 if float(np.dot(n_wa, float(orient[wall_face]) * n_wsrc)) >= 0.0 else -1

    _, _, _, n_ra = _surface_point_and_normal(
        rib_a, np.asarray((0.0, 0.5), dtype=np.float64)
    )
    n_f_l_out = (
        _plane_unit_normal(p_l, int(orient[f_l]))
        if isinstance(p_l, PlanePatch)
        else (
            float(orient[f_l])
            * _surface_point_and_normal(
                p_l,
                eval_curve_point_and_tangent_host(r1p_a, 0.5)[0],
            )[3]
        )
    )
    o_rib = 1 if float(np.dot(n_ra, n_f_l_out)) >= 0.0 else -1

    add_unit_spline_face(
        wall_a,
        o_wall,
        f"{model.physical_tags[wall_face]}:a",
        (e_bot_a, 1),
        (e_seam_m, 1),
        (e_wall_a, -1),
        (e_seam_0, -1),
    )
    add_unit_spline_face(
        wall_b,
        o_wall,
        f"{model.physical_tags[wall_face]}:b",
        (e_bot_b, 1),
        (e_seam_0, 1),
        (e_wall_b, -1),
        (e_seam_m, -1),
    )
    if cap_on_u0:
        add_unit_spline_face(
            rib_a,
            o_rib,
            f"blend:edge:{td.edge_index}:a",
            (e_rib_0, 1),
            (e_wall_a, 1),
            (e_rib_m, -1),
            (e_cap_a, -1),
        )
        add_unit_spline_face(
            rib_b,
            o_rib,
            f"blend:edge:{td.edge_index}:b",
            (e_rib_m, 1),
            (e_wall_b, 1),
            (e_rib_0, -1),
            (e_cap_b, -1),
        )
    else:
        add_unit_spline_face(
            rib_a,
            o_rib,
            f"blend:edge:{td.edge_index}:a",
            (e_rib_0, 1),
            (e_cap_a, 1),
            (e_rib_m, -1),
            (e_wall_a, -1),
        )
        add_unit_spline_face(
            rib_b,
            o_rib,
            f"blend:edge:{td.edge_index}:b",
            (e_rib_m, 1),
            (e_cap_b, 1),
            (e_rib_0, -1),
            (e_wall_b, -1),
        )

    def add_two_edge_plane_cap(
        patch: PlanePatch,
        tag: str,
        face_orient: int,
        ea: int,
        eb: int,
        ca: BSplineCurve,
        cb: BSplineCurve,
        desired_sense_a: int,
    ) -> int:
        va0, va1 = builder.edge_vertices[ea]
        vb0, vb1 = builder.edge_vertices[eb]
        pca = _project_curve_to_plane(
            ca,
            0.0,
            1.0,
            patch,
            uv_start=_plane_uv(patch, builder.vertices[va0]),
            uv_end=_plane_uv(patch, builder.vertices[va1]),
        )
        pcb = _project_curve_to_plane(
            cb,
            0.0,
            1.0,
            patch,
            uv_start=_plane_uv(patch, builder.vertices[vb0]),
            uv_end=_plane_uv(patch, builder.vertices[vb1]),
        )
        ts_cap = np.linspace(0.0, 1.0, 17, dtype=np.float64)
        pts_list = [
            _eval_curve_batch_host(pca, ts_cap),
            _eval_curve_batch_host(pcb, ts_cap),
        ]
        if isinstance(pca, BSplineCurve):
            pts_list.append(np.asarray(pca.control_points, dtype=np.float64))
        if isinstance(pcb, BSplineCurve):
            pts_list.append(np.asarray(pcb.control_points, dtype=np.float64))
        pts = np.concatenate(pts_list, axis=0)
        box = np.stack((pts.min(axis=0) - 1.0e-6, pts.max(axis=0) + 1.0e-6))
        if desired_sense_a > 0:
            loop = [builder.coedge(ea, 1, pca), builder.coedge(eb, 1, pcb)]
        else:
            loop = [builder.coedge(eb, -1, pcb), builder.coedge(ea, -1, pca)]
        return builder.face(patch, box, face_orient, tag, [loop])

    rib_cap_contrib = (-1 if cap_on_u0 else 1) * o_rib
    cap_orient = int(orient[cap_face])
    cap_sense = -rib_cap_contrib * cap_orient
    add_two_edge_plane_cap(
        cap_patch,
        model.physical_tags[cap_face],
        cap_orient,
        e_cap_a,
        e_cap_b,
        cap_r_a,
        cap_r_b,
        cap_sense,
    )
    bot_orient = int(orient[bot_face])
    bot_sense = -(1 * o_wall) * bot_orient
    add_two_edge_plane_cap(
        bot_patch,
        model.physical_tags[bot_face],
        bot_orient,
        e_bot_a,
        e_bot_b,
        bot_a,
        bot_b,
        bot_sense,
    )

    prov_geom, prov_patches, prov_bounds, _, _, _ = builder.geometry(
        solid=True, assembly_graph=g.assembly_graph
    )
    face_gaps = _certify_edge_face_gap_bounds(
        prov_geom,
        prov_patches,
        parameter_bounds=prov_bounds,
        exact_unsupported=True,
        certified_degenerate_coedges=True,
    )
    if face_gaps is None:
        return None, None, None, "Closed-seam blend failed exact face-gap certification."
    max_fg = max(face_gaps) if face_gaps else 0.0
    max_vg = (
        max(max(pair) for pair in prov_geom.edge_vertex_gap_bounds)
        if prov_geom.edge_vertex_gap_bounds is not None
        else 0.0
    )
    pos_bound = max(
        td.pos_bound,
        wa_pos,
        wb_pos,
        max_fg,
        max_vg,
        cap_seam_gap,
        wall_seam_gap,
        rib_seam_gap,
    )
    ang_bound = max(td.g1_bound, wa_ang, wb_ang)
    min_jac = min(td.min_jac_lb, wa_jac, wb_jac)
    pub_gaps = face_gaps if any(v > 0.0 for v in face_gaps) else None
    res_geom, res_patches, res_bounds, res_orients, res_tags, res_trims = (
        builder.geometry(
            solid=True, assembly_graph=g.assembly_graph, edge_face_gap_bounds=pub_gaps
        )
    )
    rebuilt = assemble_brep_model(
        res_geom,
        res_patches,
        res_bounds,
        res_orients,
        res_tags,
        coordinate_contract=model.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=res_trims,
    )
    ev = CertifiedApproximationEvidence(
        status="certified"
        if (min_jac > 0.0 or not policy.require_regularity_proof)
        else "unresolved",
        operation="brep_rolling_ball_blend",
        source_revisions=(model.source_revision,),
        target_revision=rebuilt.source_revision,
        policy_id=policy.policy_id,
        position_bound=pos_bound,
        angular_bound=ang_bound,
        curvature_bound=td.g2_bound,
        minimum_jacobian_lower_bound=max(0.0, min_jac),
        regularity_certified=min_jac > 0.0,
        non_self_intersection_certified=False,
        differentiable_fixed_topology=False,
        reason="",
    )
    ok_pol, reason_pol = _check_evidence_policy(
        ev, policy, (rib_a, rib_b, wall_a, wall_b)
    )
    if not ok_pol:
        return None, ev, None, reason_pol
    return rebuilt, ev, None, ""


def _sliver_boundary_knots_to_drop(
    vk: np.ndarray, v_deg: int, /
) -> tuple[np.ndarray, list[float]]:
    """Return ``(clean_vk, dropped)`` dropping simple knots in sliver end spans."""
    interior = vk[v_deg + 1 : -(v_deg + 1)]
    if interior.size == 0:
        return vk, []
    spans = np.diff(np.unique(vk))
    if spans.size < 2:
        return vk, []
    sliver_tol = 0.05 * float(np.median(spans))
    dropped: list[float] = []
    kept: list[float] = []
    for raw_k in interior:
        k_val = float(raw_k)
        is_simple = int(np.sum(np.abs(interior - k_val) <= 1.0e-12)) == 1
        near_end = k_val < sliver_tol or (1.0 - k_val) < sliver_tol
        if is_simple and near_end:
            dropped.append(k_val)
        else:
            kept.append(k_val)
    if not dropped:
        return vk, []
    clean_vk = np.concatenate(
        (vk[: v_deg + 1], np.asarray(kept, dtype=np.float64), vk[-(v_deg + 1) :])
    )
    if clean_vk.shape[0] - v_deg - 1 < v_deg + 1:
        return vk, []
    return clean_vk, dropped


def _remove_sliver_boundary_knots_group(
    rib: BSplineSurfacePatch,
    r1_3d: BSplineCurve,
    r1_uv: BSplineCurve,
    r2_3d: BSplineCurve,
    r2_uv: BSplineCurve,
    /,
) -> tuple[
    BSplineSurfacePatch,
    BSplineCurve,
    BSplineCurve,
    BSplineCurve,
    BSplineCurve,
]:
    """Drop certified-negligible simple knots next to trimmed v-endpoints.

    Smooth setback trims can land within a tiny fraction of a knot span from an
    existing interior knot, creating a microscopic boundary span that forces
    extreme aspect ratios during surface meshing. Re-collocation onto the
    cleaned Greville system is accepted only when exact Boehm knot re-insertion
    certifies continuous sup-norm and endpoint-tangent equivalence across the
    ribbon and all four rail curves.
    """
    v_deg = rib.v_degree
    vk = np.asarray(rib.v_knots, dtype=np.float64)
    rails = (r1_3d, r1_uv, r2_3d, r2_uv)
    if any(
        c.degree != v_deg
        or c.knots.shape != vk.shape
        or not np.allclose(
            np.asarray(c.knots, dtype=np.float64), vk, atol=1.0e-14, rtol=0.0
        )
        for c in rails
    ):
        return rib, r1_3d, r1_uv, r2_3d, r2_uv

    clean_vk, dropped = _sliver_boundary_knots_to_drop(vk, v_deg)
    if not dropped:
        return rib, r1_3d, r1_uv, r2_3d, r2_uv

    rib_c = np.asarray(rib.control_points, dtype=np.float64)
    rib_w = np.asarray(rib.weights, dtype=np.float64)
    nu, nv_orig, _ = rib_c.shape
    rib_hw = np.swapaxes(rib_c * rib_w[:, :, None], 0, 1).reshape((nv_orig, nu * 3))
    rib_w_v = rib_w.T

    blocks: list[np.ndarray] = [rib_hw, rib_w_v]
    rail_dims: list[int] = []
    for c in rails:
        cc = np.asarray(c.control_points, dtype=np.float64)
        cw = np.asarray(c.weights, dtype=np.float64)
        rail_dims.append(cc.shape[1])
        blocks.append(cc * cw[:, None])
        blocks.append(cw[:, None])
    orig_packed = np.concatenate(blocks, axis=1)

    nv_clean = clean_vk.shape[0] - v_deg - 1
    grev = greville_abscissae(clean_vk, v_deg)
    b_clean = bspline_basis_matrix(clean_vk, v_deg, nv_clean, grev)
    b_orig = bspline_basis_matrix(vk, v_deg, nv_orig, grev)
    clean_packed = np.linalg.solve(b_clean, b_orig @ orig_packed)
    if not np.all(np.isfinite(clean_packed)):
        return rib, r1_3d, r1_uv, r2_3d, r2_uv

    # Certify continuous sup-norm and endpoint-derivative equivalence via exact
    # Boehm re-insertion of the dropped knot(s) back onto the original knot vector.
    re_packed, re_k = clean_packed, clean_vk
    for k_drop in dropped:
        re_packed, re_k = _insert_knot_1d(re_packed, re_k, v_deg, k_drop)
    if re_packed.shape != orig_packed.shape or not np.allclose(
        re_k, vk, atol=1.0e-13, rtol=0.0
    ):
        return rib, r1_3d, r1_uv, r2_3d, r2_uv

    col_scale = np.maximum(1.0, np.max(np.abs(orig_packed), axis=0))
    if not np.all(np.abs(re_packed - orig_packed) <= 1.0e-9 * col_scale[None, :]):
        return rib, r1_3d, r1_uv, r2_3d, r2_uv
    d0_scale = float(v_deg) / max(1.0e-15, float(vk[v_deg + 1] - vk[1]))
    d1_scale = float(v_deg) / max(1.0e-15, float(vk[-(v_deg + 1)] - vk[-(v_deg + 2)]))
    d0_err = d0_scale * np.abs(
        (re_packed[1] - orig_packed[1]) - (re_packed[0] - orig_packed[0])
    )
    d1_err = d1_scale * np.abs(
        (re_packed[-1] - orig_packed[-1]) - (re_packed[-2] - orig_packed[-2])
    )
    if not (
        np.all(d0_err <= 1.0e-7 * col_scale) and np.all(d1_err <= 1.0e-7 * col_scale)
    ):
        return rib, r1_3d, r1_uv, r2_3d, r2_uv

    off = 0
    new_rib_hw = clean_packed[:, off : off + nu * 3].reshape((nv_clean, nu, 3))
    off += nu * 3
    new_rib_w = clean_packed[:, off : off + nu].T.copy()
    off += nu
    if float(np.min(new_rib_w)) <= 1.0e-12:
        return rib, r1_3d, r1_uv, r2_3d, r2_uv
    for i_u in range(nu):
        if np.all(rib_w[i_u] == rib_w[i_u, 0]):
            new_rib_w[i_u, :] = float(rib_w[i_u, 0])
    new_rib_c = (np.swapaxes(new_rib_hw, 0, 1) / new_rib_w[:, :, None]).copy()
    new_rib_c[:, 0, :] = rib_c[:, 0, :]
    new_rib_c[:, -1, :] = rib_c[:, -1, :]

    new_rails: list[BSplineCurve] = []
    for c_orig, dim in zip(rails, rail_dims, strict=True):
        hw = clean_packed[:, off : off + dim]
        off += dim
        w = clean_packed[:, off].copy()
        off += 1
        if float(np.min(w)) <= 1.0e-12:
            return rib, r1_3d, r1_uv, r2_3d, r2_uv
        cw_orig = np.asarray(c_orig.weights, dtype=np.float64)
        if np.all(cw_orig == cw_orig[0]):
            w[:] = float(cw_orig[0])
        cc_new = (hw / w[:, None]).copy()
        cc_orig = np.asarray(c_orig.control_points, dtype=np.float64)
        cc_new[0, :] = cc_orig[0, :]
        cc_new[-1, :] = cc_orig[-1, :]
        new_rails.append(BSplineCurve(cc_new, w, clean_vk, v_deg))

    new_rib = BSplineSurfacePatch(
        new_rib_c,
        new_rib_w,
        np.asarray(rib.u_knots, dtype=np.float64),
        clean_vk,
        rib.u_degree,
        v_deg,
    )
    return new_rib, new_rails[0], new_rails[1], new_rails[2], new_rails[3]


def _trim_edge_ribbons(
    traced: dict[int, _TracedEdgeData], ordered_edges: tuple[int, ...]
) -> tuple[
    dict[int, BSplineSurfacePatch],
    dict[int, BSplineCurve],
    dict[int, BSplineCurve],
    dict[int, BSplineCurve],
    dict[int, BSplineCurve],
]:
    trimmed_ribbons: dict[int, BSplineSurfacePatch] = {}
    trimmed_r1_3d: dict[int, BSplineCurve] = {}
    trimmed_r1_uv: dict[int, BSplineCurve] = {}
    trimmed_r2_3d: dict[int, BSplineCurve] = {}
    trimmed_r2_uv: dict[int, BSplineCurve] = {}
    for e_idx in ordered_edges:
        td = traced[e_idx]
        s0, s1 = td.s_trim_start, td.s_trim_end
        if s0 > 0.0 or s1 < 1.0:
            rib = _extract_bspline_v_subsurface(td.surface, s0, s1, normalize=True)
            r1_3d = _extract_bspline_curve_subinterval(
                td.rail1_curve, s0, s1, normalize=True
            )
            r1_uv = _extract_bspline_curve_subinterval(
                td.rail1_pcurve, s0, s1, normalize=True
            )
            r2_3d = _extract_bspline_curve_subinterval(
                td.rail2_curve, s0, s1, normalize=True
            )
            r2_uv = _extract_bspline_curve_subinterval(
                td.rail2_pcurve, s0, s1, normalize=True
            )
            rib, r1_3d, r1_uv, r2_3d, r2_uv = _remove_sliver_boundary_knots_group(
                rib, r1_3d, r1_uv, r2_3d, r2_uv
            )
            trimmed_ribbons[e_idx] = rib
            trimmed_r1_3d[e_idx] = r1_3d
            trimmed_r1_uv[e_idx] = r1_uv
            trimmed_r2_3d[e_idx] = r2_3d
            trimmed_r2_uv[e_idx] = r2_uv
        else:
            trimmed_ribbons[e_idx] = td.surface
            trimmed_r1_3d[e_idx] = td.rail1_curve
            trimmed_r1_uv[e_idx] = td.rail1_pcurve
            trimmed_r2_3d[e_idx] = td.rail2_curve
            trimmed_r2_uv[e_idx] = td.rail2_pcurve
    return (
        trimmed_ribbons,
        trimmed_r1_3d,
        trimmed_r1_uv,
        trimmed_r2_3d,
        trimmed_r2_uv,
    )


def _allocate_corner_cap_topology(
    builder: _Builder,
    traced: dict[int, _TracedEdgeData],
    corners: dict[int, _CornerCapData],
    rib_v_map: dict[tuple[int, int, int], int],
    policy: CertifiedApproximationPolicy,
    junction_gap_bound: float,
) -> (
    tuple[
        dict[tuple[int, int], tuple[tuple[int, int, float, float], ...]],
        dict[tuple[int, int], tuple[tuple[int, int, BSplineCurve, float, float], ...]],
        dict[int, list[int]],
        list[tuple[int, AbstractSurfacePatch, np.ndarray, int, str, list[list[int]]]],
        float,
        None,
    ]
    | tuple[None, None, None, None, float, str]
):
    ribbon_end_edges: dict[
        tuple[int, int], tuple[tuple[int, int, float, float], ...]
    ] = {}
    face_corner_segments: dict[
        tuple[int, int], tuple[tuple[int, int, BSplineCurve, float, float], ...]
    ] = {}
    corner_patch_face_indices: dict[int, list[int]] = {}
    cap_faces_to_add: list[
        tuple[int, AbstractSurfacePatch, np.ndarray, int, str, list[list[int]]]
    ] = []
    knots_5 = np.asarray((0.0,) * 6 + (1.0,) * 6, dtype=np.float64)
    ones_6 = np.ones((6,), dtype=np.float64)
    knots_3 = np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    ones_4 = np.ones((4,), dtype=np.float64)

    for v_idx in sorted(corners):
        cc = corners[v_idx]
        corner_patch_face_indices[v_idx] = []
        n_c = len(cc.ccw_edges)
        cap = cc.cap_result
        if cap is None:
            return (
                None,
                None,
                None,
                None,
                junction_gap_bound,
                f"Missing corner cap result at vertex {v_idx}.",
            )
        coeffs = np.asarray(cap.coefficients, dtype=np.float64)
        m_sides = coeffs.shape[0]
        has_setbacks = len(cc.setback_curves_uv) == n_c
        v_center = builder.vertex(coeffs[0, 0, 0])
        mid_vs = [builder.vertex(coeffs[s, 0, 5]) for s in range(m_sides)]
        corner_vs: list[int] = []
        if has_setbacks:
            for k, e_idx in enumerate(cc.ccw_edges):
                td = traced[e_idx]
                end_i = 0 if cc.edge_away_from_v[k] else 1
                f_before = cc.ccw_faces[(k - 1) % n_c]
                side_before = 0 if td.f_left == f_before else 1
                side_after = 1 - side_before
                v_c0 = rib_v_map[(e_idx, side_before, end_i)]
                v_c1 = rib_v_map[(e_idx, side_after, end_i)]
                for s_slot, v_cand in ((2 * k, v_c0), (2 * k + 1, v_c1)):
                    gap_c = float(
                        np.linalg.norm(builder.vertices[v_cand] - coeffs[s_slot, 5, 5])
                    )
                    if gap_c > policy.position_tolerance:
                        return (
                            None,
                            None,
                            None,
                            None,
                            junction_gap_bound,
                            f"Corner cap vertex gap {gap_c:.3e} at vertex {v_idx} "
                            f"exceeds position_tolerance={policy.position_tolerance:.3e}.",
                        )
                    junction_gap_bound = max(junction_gap_bound, gap_c)
                    corner_vs.append(v_cand)
        else:
            for k, e_idx in enumerate(cc.ccw_edges):
                td = traced[e_idx]
                end_i = 0 if cc.edge_away_from_v[k] else 1
                f_before = cc.ccw_faces[(k - 1) % n_c]
                side_before = 0 if td.f_left == f_before else 1
                v_cand = rib_v_map[(e_idx, side_before, end_i)]
                gap_c = float(np.linalg.norm(builder.vertices[v_cand] - coeffs[k, 5, 5]))
                if gap_c > policy.position_tolerance:
                    return (
                        None,
                        None,
                        None,
                        None,
                        junction_gap_bound,
                        f"Spherical corner cap vertex gap {gap_c:.3e} at vertex {v_idx} "
                        f"exceeds position_tolerance={policy.position_tolerance:.3e}.",
                    )
                junction_gap_bound = max(junction_gap_bound, gap_c)
                corner_vs.append(v_cand)

        spoke_edges = [
            builder.edge(
                BSplineCurve(coeffs[s, 0, :, :], ones_6, knots_5, 5),
                0.0,
                1.0,
                v_center,
                mid_vs[s],
            )
            for s in range(m_sides)
        ]
        first_halves: list[int] = []
        second_halves: list[int] = []
        for s in range(m_sides):
            sp1 = (s + 1) % m_sides
            c_first = BSplineCurve(coeffs[s, ::-1, 5, :], ones_6, knots_5, 5)
            c_second = BSplineCurve(coeffs[sp1, 5, :, :], ones_6, knots_5, 5)
            first_halves.append(builder.edge(c_first, 0.0, 1.0, corner_vs[s], mid_vs[s]))
            second_halves.append(
                builder.edge(c_second, 0.0, 1.0, mid_vs[s], corner_vs[sp1])
            )

        tag_prefix = "corner:sphere" if not has_setbacks else "corner:cap"
        for s in range(m_sides):
            sm1 = (s - 1) % m_sides
            ce0 = builder.coedge(spoke_edges[sm1], 1, LineCurve((0.0, 0.0), (1.0, 0.0)))
            ce1 = builder.coedge(second_halves[sm1], 1, LineCurve((1.0, 0.0), (0.0, 1.0)))
            ce2 = builder.coedge(first_halves[s], 1, LineCurve((1.0, 1.0), (-1.0, 0.0)))
            ce3 = builder.coedge(spoke_edges[s], -1, LineCurve((0.0, 0.0), (0.0, 1.0)))
            cap_faces_to_add.append(
                (
                    v_idx,
                    cap.patches[s],
                    np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
                    1,
                    f"{tag_prefix}:{v_idx}:{s}",
                    [[ce0, ce1, ce2, ce3]],
                )
            )

        for k, e_idx in enumerate(cc.ccw_edges):
            s_rib = 2 * k if has_setbacks else k
            end_i = 0 if cc.edge_away_from_v[k] else 1
            f_before = cc.ccw_faces[(k - 1) % n_c]
            td = traced[e_idx]
            if td.f_left == f_before:
                ribbon_end_edges[(e_idx, end_i)] = (
                    (first_halves[s_rib], 1, 0.0, 1.0),
                    (second_halves[s_rib], 1, 0.0, 1.0),
                )
            else:
                ribbon_end_edges[(e_idx, end_i)] = (
                    (second_halves[s_rib], -1, 0.0, 1.0),
                    (first_halves[s_rib], -1, 0.0, 1.0),
                )
            if has_setbacks:
                s_face = 2 * k + 1
                g_uv_full = cc.setback_curves_uv[k]
                uv_left_ctrl, uv_right_ctrl = _split_bezier_half(
                    np.asarray(g_uv_full.control_points, dtype=np.float64)
                )
                pc_first = BSplineCurve(uv_left_ctrl, ones_4, knots_3, 3)
                pc_second = BSplineCurve(uv_right_ctrl, ones_4, knots_3, 3)
                face_corner_segments[(v_idx, cc.ccw_faces[k])] = (
                    (second_halves[s_face], -1, pc_second, 0.0, 1.0),
                    (first_halves[s_face], -1, pc_first, 0.0, 1.0),
                )

    return (
        ribbon_end_edges,
        face_corner_segments,
        corner_patch_face_indices,
        cap_faces_to_add,
        junction_gap_bound,
        None,
    )


def _rebuild_coons_support_face(
    builder: _Builder,
    model: BRepModel,
    f_idx: int,
    src_patch: AbstractSurfacePatch,
    f_orient: int,
    oloop: list[tuple[int, int, AbstractCurve, float, float]],
    oorig: list[tuple[Literal["rail", "unblended", "corner"], int, int, int]],
    policy: CertifiedApproximationPolicy,
) -> (
    tuple[
        int,
        BSplineSurfacePatch,
        float,
        float,
        float,
        _CoonsFaceSpec | None,
        None,
    ]
    | tuple[None, None, float, float, float, None, str]
):
    if f_orient > 0:
        uv_loop = oloop
        uv_orig = oorig
    else:
        uv_loop = [
            (eid, -es, pc, t0_i, t1_i) for eid, es, pc, t0_i, t1_i in reversed(oloop)
        ]
        uv_orig = list(reversed(oorig))
    s_eid, s_s, s_pc, s_t0, s_t1 = uv_loop[0]
    e_eid, e_s, e_pc, e_t0, e_t1 = uv_loop[1]
    n_eid, n_s, n_pc, n_t0, n_t1 = uv_loop[2]
    w_eid, w_s, w_pc, w_t0, w_t1 = uv_loop[3]

    def maybe_bspline_3d(eid: int, rev: bool) -> BSplineCurve | None:
        crv = builder.curves[builder.edge_curves[eid]]
        if not isinstance(crv, BSplineCurve):
            return None
        return _reverse_bspline_curve(crv) if rev else crv

    coons_res = _coons_reparameterize_4sided_face(
        src_patch,
        f_orient,
        (
            ((s_pc, s_t0, s_t1, s_s < 0),),
            ((e_pc, e_t0, e_t1, e_s < 0),),
            ((n_pc, n_t0, n_t1, n_s > 0),),
            ((w_pc, w_t0, w_t1, w_s > 0),),
        ),
        (
            maybe_bspline_3d(s_eid, s_s < 0),
            maybe_bspline_3d(e_eid, e_s < 0),
            maybe_bspline_3d(n_eid, n_s > 0),
            maybe_bspline_3d(w_eid, w_s > 0),
        ),
        policy,
    )
    if coons_res is None:
        return (
            None,
            None,
            0.0,
            0.0,
            0.0,
            None,
            f"Coons reparameterization of trimmed curved face {f_idx} exceeded policy tolerances.",
        )
    fit_patch, fit_pos, fit_ang, fit_jac = coons_res
    p00_uv = _eval_pcurve_chain(((s_pc, s_t0, s_t1, s_s < 0),), 0.5)
    p11_uv = _eval_pcurve_chain(((n_pc, n_t0, n_t1, n_s > 0),), 0.5)
    mid_uv = 0.5 * (p00_uv + p11_uv)
    _, _, _, n_src = _surface_point_and_normal(src_patch, mid_uv)
    _, _, _, n_fit = _surface_point_and_normal(
        fit_patch, np.asarray((0.5, 0.5), dtype=np.float64)
    )
    fit_orient = 1 if float(np.dot(n_fit, float(f_orient) * n_src)) >= 0.0 else -1

    def unit_edge_pc(
        p_start: tuple[float, float],
        p_end: tuple[float, float],
        t_a: float,
        t_b: float,
        ce_sense: int,
    ) -> LineCurve:
        u0, u1 = (p_start, p_end) if ce_sense > 0 else (p_end, p_start)
        d = (u1[0] - u0[0], u1[1] - u0[1])
        span = t_b - t_a
        slope = (d[0] / span, d[1] / span)
        orig = (u0[0] - t_a * slope[0], u0[1] - t_a * slope[1])
        return LineCurve(orig, slope)

    s_flipped_coons = fit_orient != f_orient
    if not s_flipped_coons:
        c_s = builder.coedge(
            s_eid, s_s, unit_edge_pc((0.0, 0.0), (1.0, 0.0), s_t0, s_t1, s_s)
        )
        c_e = builder.coedge(
            e_eid, e_s, unit_edge_pc((1.0, 0.0), (1.0, 1.0), e_t0, e_t1, e_s)
        )
        c_n = builder.coedge(
            n_eid, n_s, unit_edge_pc((1.0, 1.0), (0.0, 1.0), n_t0, n_t1, n_s)
        )
        c_w = builder.coedge(
            w_eid, w_s, unit_edge_pc((0.0, 1.0), (0.0, 0.0), w_t0, w_t1, w_s)
        )
        ref_f_id = builder.face(
            fit_patch,
            np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
            fit_orient,
            model.physical_tags[f_idx],
            [[c_s, c_e, c_n, c_w]],
        )
        emitted_patch = fit_patch
    else:
        fit_flip = BSplineSurfacePatch(
            np.asarray(fit_patch.control_points, dtype=np.float64)[::-1],
            np.asarray(fit_patch.weights, dtype=np.float64)[::-1],
            1.0 - np.asarray(fit_patch.u_knots, dtype=np.float64)[::-1],
            np.asarray(fit_patch.v_knots, dtype=np.float64),
            fit_patch.u_degree,
            fit_patch.v_degree,
        )
        c_s = builder.coedge(
            s_eid, -s_s, unit_edge_pc((0.0, 0.0), (1.0, 0.0), s_t0, s_t1, -s_s)
        )
        c_w = builder.coedge(
            w_eid, -w_s, unit_edge_pc((1.0, 0.0), (1.0, 1.0), w_t0, w_t1, -w_s)
        )
        c_n = builder.coedge(
            n_eid, -n_s, unit_edge_pc((1.0, 1.0), (0.0, 1.0), n_t0, n_t1, -n_s)
        )
        c_e = builder.coedge(
            e_eid, -e_s, unit_edge_pc((0.0, 1.0), (0.0, 0.0), e_t0, e_t1, -e_s)
        )
        ref_f_id = builder.face(
            fit_flip,
            np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
            -fit_orient,
            model.physical_tags[f_idx],
            [[c_s, c_w, c_n, c_e]],
        )
        emitted_patch = fit_flip

    spec_item: _CoonsFaceSpec | None = None
    if all(orig[0] in ("rail", "unblended") for orig in uv_orig):
        side_revs = (s_s < 0, e_s < 0, n_s > 0, w_s > 0)
        side_eids = (s_eid, e_eid, n_eid, w_eid)
        side_pcs = (s_pc, e_pc, n_pc, w_pc)
        side_ts = ((s_t0, s_t1), (e_t0, e_t1), (n_t0, n_t1), (w_t0, w_t1))
        side_specs = tuple(
            _CoonsSideSpec(
                kind="rail" if uv_orig[k][0] == "rail" else "unblended",
                edge_index=uv_orig[k][1],
                rail_side=uv_orig[k][2],
                src_coedge=uv_orig[k][3],
                reversed_along_side=side_revs[k],
                ref_pcurve=side_pcs[k],
                ref_t0=side_ts[k][0],
                ref_t1=side_ts[k][1],
                pin_3d_bspline=isinstance(
                    builder.curves[builder.edge_curves[side_eids[k]]], BSplineCurve
                ),
            )
            for k in range(4)
        )
        spec_item = _CoonsFaceSpec(
            src_face=f_idx,
            ref_face=ref_f_id,
            s_flipped=s_flipped_coons,
            sides=(side_specs[0], side_specs[1], side_specs[2], side_specs[3]),
        )
    return ref_f_id, emitted_patch, fit_pos, fit_ang, fit_jac, spec_item, None


def _emit_direct_support_face(
    builder: _Builder,
    model: BRepModel,
    f_idx: int,
    src_patch: AbstractSurfacePatch,
    f_orient: int,
    rebuilt_outward_loops: list[list[tuple[int, int, AbstractCurve, float, float]]],
) -> tuple[int | None, str | None]:
    uv_loops_coedges: list[list[int]] = []
    uv_samples: list[np.ndarray] = []
    plane_vertex_uv: dict[int, np.ndarray] = {}
    if isinstance(src_patch, PlanePatch):
        for oloop in rebuilt_outward_loops:
            for eid, _, _, t0_i, t1_i in oloop:
                ev0, ev1 = builder.edge_vertices[eid]
                e_crv = builder.curves[builder.edge_curves[eid]]
                if isinstance(e_crv, CircleCurve):
                    circ_pc = _project_curve_to_plane(e_crv, t0_i, t1_i, src_patch)
                    uv_pair = _eval_curve_batch_host(
                        circ_pc, np.asarray((t0_i, t1_i), dtype=np.float64)
                    )
                    plane_vertex_uv[ev0] = uv_pair[0]
                    plane_vertex_uv[ev1] = uv_pair[1]
                else:
                    if ev0 not in plane_vertex_uv:
                        plane_vertex_uv[ev0] = _plane_uv(src_patch, builder.vertices[ev0])
                    if ev1 not in plane_vertex_uv:
                        plane_vertex_uv[ev1] = _plane_uv(src_patch, builder.vertices[ev1])

    src_box = np.asarray(model.parameter_bounds[f_idx], dtype=np.float64)
    curved_vertex_uv: dict[int, np.ndarray] = {}
    if not isinstance(src_patch, PlanePatch):
        for oloop in rebuilt_outward_loops:
            for eid, _, pc, t0_i, t1_i in oloop:
                ev0, ev1 = builder.edge_vertices[eid]
                if ev0 not in curved_vertex_uv:
                    u0_v = eval_curve_point_and_tangent_host(pc, t0_i)[0]
                    curved_vertex_uv[ev0] = np.clip(u0_v, src_box[0], src_box[1])
                if ev1 not in curved_vertex_uv:
                    u1_v = eval_curve_point_and_tangent_host(pc, t1_i)[0]
                    curved_vertex_uv[ev1] = np.clip(u1_v, src_box[0], src_box[1])

    for loop_idx, oloop in enumerate(rebuilt_outward_loops):
        uv_seq = (
            oloop
            if f_orient > 0
            else [
                (eid, -es, pc, t0_i, t1_i) for eid, es, pc, t0_i, t1_i in reversed(oloop)
            ]
        )
        resolved_uv_seq: list[tuple[int, int, AbstractCurve, float, float]] = []
        ce_list: list[int] = []
        for eid, ce_sense, pc, t0_i, t1_i in uv_seq:
            if isinstance(src_patch, PlanePatch):
                ev0, ev1 = builder.edge_vertices[eid]
                e_crv = builder.curves[builder.edge_curves[eid]]
                use_pc = _project_curve_to_plane(
                    e_crv,
                    t0_i,
                    t1_i,
                    src_patch,
                    uv_start=plane_vertex_uv[ev0],
                    uv_end=plane_vertex_uv[ev1],
                )
            else:
                ev0, ev1 = builder.edge_vertices[eid]
                uv0_c = curved_vertex_uv[ev0]
                uv1_c = curved_vertex_uv[ev1]
                affine_pc = _curve_is_affine_2d(pc)
                if affine_pc is not None:
                    if t0_i == 0.0 and t1_i == 1.0:
                        use_pc = BSplineCurve(
                            np.stack((uv0_c, uv1_c), axis=0),
                            np.ones((2,), dtype=np.float64),
                            np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
                            1,
                        )
                    else:
                        span_c = t1_i - t0_i
                        sl_c = (uv1_c - uv0_c) / span_c
                        use_pc = LineCurve(uv0_c - t0_i * sl_c, sl_c)
                elif isinstance(pc, BSplineCurve):
                    c_pts = np.asarray(pc.control_points, dtype=np.float64).copy()
                    w_pts = np.asarray(pc.weights, dtype=np.float64).copy()
                    kn_pts = np.asarray(pc.knots, dtype=np.float64).copy()
                    c_pts[0] = uv0_c
                    c_pts[-1] = uv1_c
                    for _ in range(4):
                        if np.all(c_pts >= src_box[0] - 1.0e-12) and np.all(
                            c_pts <= src_box[1] + 1.0e-12
                        ):
                            break
                        cw = np.concatenate(
                            (c_pts * w_pts[:, None], w_pts[:, None]), axis=-1
                        )
                        uniq = sorted(set(float(k) for k in kn_pts))
                        mids = [
                            0.5 * (uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)
                        ]
                        for mk in mids:
                            cw, kn_pts = _insert_knot_1d(cw, kn_pts, pc.degree, mk)
                        w_pts = cw[:, -1]
                        c_pts = cw[:, :-1] / w_pts[:, None]
                    c_pts = np.clip(c_pts, src_box[0], src_box[1])
                    c_pts[0] = uv0_c
                    c_pts[-1] = uv1_c
                    use_pc = BSplineCurve(c_pts, w_pts, kn_pts, pc.degree)
                else:
                    use_pc = pc
            resolved_uv_seq.append((eid, ce_sense, use_pc, t0_i, t1_i))
            ce_list.append(builder.coedge(eid, ce_sense, use_pc))
            ts_b = np.linspace(t0_i, t1_i, 9, dtype=np.float64)
            uv_samples.append(_eval_curve_batch_host(use_pc, ts_b))
            if isinstance(use_pc, BSplineCurve):
                uv_samples.append(np.asarray(use_pc.control_points, dtype=np.float64))
        if loop_idx == 0:
            loop_err = _validate_2d_uv_loop_non_self_intersecting(resolved_uv_seq)
            if loop_err is not None:
                return (
                    None,
                    f"Trimmed face {f_idx} failed UV loop validity: {loop_err}",
                )
        uv_loops_coedges.append(ce_list)
    all_uv = np.concatenate(uv_samples, axis=0)
    if isinstance(src_patch, PlanePatch):
        box_lo = all_uv.min(axis=0) - 1.0e-6
        box_hi = all_uv.max(axis=0) + 1.0e-6
    else:
        box_lo = src_box[0]
        box_hi = src_box[1]
    face_id = builder.face(
        src_patch,
        np.stack((box_lo, box_hi), axis=0),
        f_orient,
        model.physical_tags[f_idx],
        uv_loops_coedges,
    )
    return face_id, None


def _add_ribbon_faces(
    builder: _Builder,
    model: BRepModel,
    orient: np.ndarray,
    ordered_edges: tuple[int, ...],
    traced: dict[int, _TracedEdgeData],
    trimmed_ribbons: dict[int, BSplineSurfacePatch],
    trimmed_r1_uv: dict[int, BSplineCurve],
    rail_edge_id: dict[tuple[int, int], int],
    ribbon_end_edges: dict[tuple[int, int], tuple[tuple[int, int, float, float], ...]],
    synthesized_patches: list[BSplineSurfacePatch],
) -> tuple[dict[int, int] | None, str | None]:
    edge_ribbon_faces: dict[int, int] = {}
    for e_idx in ordered_edges:
        td = traced[e_idx]
        rib = trimmed_ribbons[e_idx]
        _, _, _, n_rib = _surface_point_and_normal(
            rib, np.asarray((0.0, 0.5), dtype=np.float64)
        )
        uv_l = eval_curve_point_and_tangent_host(trimmed_r1_uv[e_idx], 0.5)[0]
        _, _, _, n_l_raw = _surface_point_and_normal(model.patches[td.f_left], uv_l)
        n_l_out = float(orient[td.f_left]) * n_l_raw
        if float(np.dot(n_rib, n_l_out)) <= 0.0:
            return (
                None,
                f"Traced blend ribbon for edge {e_idx} has inverted surface orientation "
                f"relative to support face {td.f_left}.",
            )
        td.ribbon_orient = 1
        synthesized_patches.append(rib)

        ce_loop: list[int] = []
        start_segs = ribbon_end_edges[(e_idx, 0)]
        end_segs = ribbon_end_edges[(e_idx, 1)]
        n_st = len(start_segs)
        for idx_s, (se_id, se_s, st0, st1) in enumerate(start_segs):
            u_a = idx_s / n_st
            u_b = (idx_s + 1) / n_st
            u0_p, u1_p = (u_a, u_b) if se_s > 0 else (u_b, u_a)
            slope = (u1_p - u0_p) / (st1 - st0)
            orig = u0_p - st0 * slope
            ce_loop.append(
                builder.coedge(se_id, se_s, LineCurve((orig, 0.0), (slope, 0.0)))
            )
        ce_loop.append(
            builder.coedge(rail_edge_id[(e_idx, 1)], 1, LineCurve((1.0, 0.0), (0.0, 1.0)))
        )
        n_en = len(end_segs)
        for idx_s in range(n_en - 1, -1, -1):
            se_id, se_s, st0, st1 = end_segs[idx_s]
            u_a = (idx_s + 1) / n_en
            u_b = idx_s / n_en
            use_s = -se_s
            u0_p, u1_p = (u_a, u_b) if use_s > 0 else (u_b, u_a)
            slope = (u1_p - u0_p) / (st1 - st0)
            orig = u0_p - st0 * slope
            ce_loop.append(
                builder.coedge(se_id, use_s, LineCurve((orig, 1.0), (slope, 0.0)))
            )
        ce_loop.append(
            builder.coedge(
                rail_edge_id[(e_idx, 0)], -1, LineCurve((0.0, 0.0), (0.0, 1.0))
            )
        )
        edge_ribbon_faces[e_idx] = builder.face(
            rib,
            np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
            1,
            f"blend:edge:{e_idx}",
            [ce_loop],
        )
    return edge_ribbon_faces, None


def _build_rolling_ball_realization_spec(
    model: BRepModel,
    rebuilt: BRepModel,
    ordered_edges: tuple[int, ...],
    traced: dict[int, _TracedEdgeData],
    trimmed_ribbons: dict[int, BSplineSurfacePatch],
    edge_ribbon_faces: dict[int, int],
    corners: dict[int, _CornerCapData],
    corner_patch_face_indices: dict[int, list[int]],
    source_to_ref_face: list[int],
    coons_face_specs: list[_CoonsFaceSpec],
    corner_strategy: CornerBlendStrategy,
    setback_scale: float,
) -> _RollingBallRealizationSpec | None:
    if any(len(cc.setback_curves_uv) == 0 for cc in corners.values()):
        return None
    first_td = traced[ordered_edges[0]]
    station_s_list: list[np.ndarray] = []
    station_q0_list: list[np.ndarray] = []
    for e_idx in ordered_edges:
        td = traced[e_idx]
        smp = td.native_samples
        if smp.size > 0:
            s_arr = np.asarray(smp["s"], dtype=np.float64)
            q_arr = np.concatenate(
                (
                    np.asarray(smp["uv1"], dtype=np.float64),
                    np.asarray(smp["uv2"], dtype=np.float64),
                ),
                axis=-1,
            )
        else:
            s_arr = np.linspace(0.0, 1.0, 17, dtype=np.float64)
            q_arr = np.zeros((17, 4), dtype=np.float64)
        station_s_list.append(s_arr)
        station_q0_list.append(q_arr)

    ordered_corners = tuple(sorted(corners))
    return _RollingBallRealizationSpec(
        source=model,
        reference=rebuilt,
        edge_indices=ordered_edges,
        edge_f_left=tuple(traced[e].f_left for e in ordered_edges),
        edge_f_right=tuple(traced[e].f_right for e in ordered_edges),
        edge_signs=tuple(
            (traced[e].sign_left, traced[e].sign_right) for e in ordered_edges
        ),
        edge_ribbon_faces=tuple(edge_ribbon_faces[e] for e in ordered_edges),
        edge_ribbon_orients=tuple(traced[e].ribbon_orient for e in ordered_edges),
        edge_u_flipped=tuple(False for _ in ordered_edges),
        edge_station_s=tuple(station_s_list),
        edge_station_q0=tuple(station_q0_list),
        edge_v_knots=tuple(
            np.asarray(trimmed_ribbons[e].v_knots, dtype=np.float64)
            for e in ordered_edges
        ),
        edge_trim_v=tuple(
            (traced[e].s_trim_start, traced[e].s_trim_end) for e in ordered_edges
        ),
        edge_quartic=tuple(traced[e].quartic_converted for e in ordered_edges),
        edge_end_trim_active=tuple(traced[e].end_trim_active for e in ordered_edges),
        edge_end_trim_pad=tuple(traced[e].end_trim_pad for e in ordered_edges),
        edge_end_trim_planes=tuple(traced[e].end_trim_planes for e in ordered_edges),
        edge_end_trim_guide=tuple(traced[e].end_trim_guide for e in ordered_edges),
        edge_end_trim_guide_range=tuple(
            traced[e].end_trim_guide_range for e in ordered_edges
        ),
        edge_end_trim_samples=tuple(traced[e].end_trim_samples for e in ordered_edges),
        profile=first_td.profile,
        radius_laws=tuple(traced[e].radius_law for e in ordered_edges),
        chamfer_d1=first_td.chamfer_d1,
        chamfer_d2=first_td.chamfer_d2,
        chamfer_angle=first_td.chamfer_angle,
        corner_strategy=corner_strategy,
        setback_scale=setback_scale,
        corner_vertices=ordered_corners,
        corner_ccw_edges=tuple(corners[v].ccw_edges for v in ordered_corners),
        corner_ccw_faces=tuple(corners[v].ccw_faces for v in ordered_corners),
        corner_edge_away=tuple(corners[v].edge_away_from_v for v in ordered_corners),
        corner_patch_faces=tuple(
            tuple(corner_patch_face_indices[v]) for v in ordered_corners
        ),
        corner_face_diverging=tuple(corners[v].face_diverging for v in ordered_corners),
        source_to_ref_face=tuple(source_to_ref_face),
        coons_faces=tuple(coons_face_specs),
    )


def _reduce_rolling_ball_solid_evidence(
    traced: dict[int, _TracedEdgeData],
    corners: dict[int, _CornerCapData],
    coons_jac_lbs: list[float],
    extra_pos_bound: float,
    extra_ang_bound: float,
    max_face_gap: float,
    max_vertex_gap: float,
    ribbons_separated: bool,
) -> tuple[float, float, float | None, float, bool]:
    pos_bound = max(
        [extra_pos_bound, max_face_gap, max_vertex_gap]
        + [td.pos_bound for td in traced.values()]
        + [
            cc.cap_result.position_gap_bound + cc.sphere_radial_bound
            for cc in corners.values()
            if cc.cap_result is not None
        ]
    )
    ang_bound = max(
        [extra_ang_bound]
        + [td.g1_bound for td in traced.values()]
        + [
            cc.cap_result.g1_angle_bound
            for cc in corners.values()
            if cc.cap_result is not None
        ]
    )
    # Do NOT drop None G2 bounds: solid has a certified G2 bound only if EVERY ribbon & cap has one.
    all_curv: list[float | None] = [td.g2_bound for td in traced.values()] + [
        cc.cap_result.curvature_bound
        for cc in corners.values()
        if cc.cap_result is not None
    ]
    curv_bound: float | None = (
        None
        if (not all_curv or any(c is None for c in all_curv))
        else max(c for c in all_curv if c is not None)
    )
    jac_candidates = (
        [td.min_jac_lb for td in traced.values()]
        + [
            cc.cap_result.minimum_jacobian_lower_bound
            for cc in corners.values()
            if cc.cap_result is not None
        ]
        + coons_jac_lbs
    )
    min_jac = min(jac_candidates) if jac_candidates else 0.0

    # Honest non_self_intersection_certified: True ONLY if every ribbon is certified,
    # all ribbons are separated, NO uncertified corner caps exist, and NO Coons faces exist.
    all_ribbons_nsi = all(td.non_self_intersection_certified for td in traced.values())
    all_caps_nsi = all(
        cc.cap_result is not None
        and cc.cap_result.evidence.non_self_intersection_certified
        for cc in corners.values()
    )
    nsi_certified = bool(
        all_ribbons_nsi and ribbons_separated and all_caps_nsi and not coons_jac_lbs
    )
    return pos_bound, ang_bound, curv_bound, min_jac, nsi_certified


def _stage_unblended_source_edges(
    model: BRepModel,
    builder: _Builder,
    traced: dict[int, _TracedEdgeData],
    touched_vertices: set[int],
    resolve_unblended_endpoint: Callable[[int, int, tuple[int, ...]], int],
) -> dict[int, tuple[int, int, int, AbstractCurve, float, float]] | str:
    g = model.geometry
    unblended_edge_map: dict[int, tuple[int, int, int, AbstractCurve, float, float]] = {}
    for e_idx in range(g.topology.num_edges):
        if e_idx in traced or g.edge_curves[e_idx] < 0:
            continue
        v0, v1 = g.edge_vertices[e_idx]
        u_faces = model.topology.edge_faces[e_idx]
        nv0 = resolve_unblended_endpoint(e_idx, v0, u_faces)
        nv1 = resolve_unblended_endpoint(e_idx, v1, u_faces)
        if nv0 < 0 or nv1 < 0:
            return f"Unblended edge {e_idx} meets blended vertex ({v0}, {v1}) with no shared support face."
        t0, t1 = (float(v) for v in np.asarray(g.edge_ranges[e_idx], dtype=np.float64))
        src_crv = g.curves[g.edge_curves[e_idx]]
        if v0 not in touched_vertices and v1 not in touched_vertices:
            new_e = builder.edge(src_crv, t0, t1, nv0, nv1)
            unblended_edge_map[e_idx] = (new_e, nv0, nv1, src_crv, t0, t1)
        else:
            p0 = builder.vertices[nv0]
            p1 = builder.vertices[nv1]
            # Detect edge collapse / inversion when overlapping blends pass through each other.
            if nv0 == nv1:
                return f"Overlapping blends collapsed unblended edge {e_idx} to a single vertex."
            if isinstance(src_crv, (LineCurve, ExactLineCurve)):
                orig_p0 = np.asarray(g.vertex_points[v0], dtype=np.float64)
                orig_p1 = np.asarray(g.vertex_points[v1], dtype=np.float64)
                orig_vec = orig_p1 - orig_p0
                orig_len2 = float(np.dot(orig_vec, orig_vec))
                new_vec = p1 - p0
                if float(np.dot(new_vec, orig_vec)) <= 1.0e-12 * max(1.0e-12, orig_len2):
                    return f"Overlapping blends collapsed or inverted unblended edge {e_idx}."
            tr_crv, nt0, nt1 = _trim_unblended_curve(
                src_crv,
                t0,
                t1,
                p0,
                p1,
                exact_start=builder.vertex_exact_points[nv0],
                exact_end=builder.vertex_exact_points[nv1],
            )
            if nt1 <= nt0 + 1.0e-12:
                return f"Overlapping blends exhausted parametric span of unblended edge {e_idx}."
            new_e = builder.edge(tr_crv, nt0, nt1, nv0, nv1)
            unblended_edge_map[e_idx] = (new_e, nv0, nv1, tr_crv, nt0, nt1)
    return unblended_edge_map


def _assemble_general_blended_solid(
    model: BRepModel,
    traced: dict[int, _TracedEdgeData],
    corners: dict[int, _CornerCapData],
    policy: CertifiedApproximationPolicy,
    *,
    corner_strategy: CornerBlendStrategy,
    setback_scale: float,
    tessellation: BRepTessellationPolicy | None,
    source_id: str,
) -> tuple[
    BRepModel | None,
    CertifiedApproximationEvidence | None,
    _RollingBallRealizationSpec | None,
    str,
]:
    """Assemble trimmed support faces, rolling-ball ribbons, and corner caps into a
    watertight, oriented, certified BRepModel.
    """
    g = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)
    builder = _Builder()
    ordered_edges = tuple(sorted(traced))

    (
        trimmed_ribbons,
        trimmed_r1_3d,
        trimmed_r1_uv,
        trimmed_r2_3d,
        trimmed_r2_uv,
    ) = _trim_edge_ribbons(traced, ordered_edges)

    # Step 1b: Check pairwise 3D separation between non-adjacent trimmed ribbons.
    no_rib_col, ribbons_separated, col_reason = _check_inter_ribbon_separation(
        traced, trimmed_ribbons, corners
    )
    if not no_rib_col:
        return None, None, None, col_reason

    # Step 2: Allocate shared vertices using EXPLICIT TOPOLOGICAL IDENTITY (never scale-blind 1e-7).
    touched_vertices: set[int] = set()
    v_incident_traced: dict[int, list[int]] = {}
    for e_idx in ordered_edges:
        td = traced[e_idx]
        touched_vertices.add(td.v_start)
        touched_vertices.add(td.v_end)
        v_incident_traced.setdefault(td.v_start, []).append(e_idx)
        if td.v_end != td.v_start:
            v_incident_traced.setdefault(td.v_end, []).append(e_idx)

    trimmed_neighbor_vertices: set[int] = set()
    for e_i in range(g.topology.num_edges):
        if e_i in traced or g.edge_curves[e_i] < 0:
            continue
        ev0, ev1 = g.edge_vertices[e_i]
        if ev0 in touched_vertices or ev1 in touched_vertices:
            trimmed_neighbor_vertices.add(ev0)
            trimmed_neighbor_vertices.add(ev1)
    src_v_map: dict[int, int] = {}
    for v_idx in range(g.topology.num_vertices):
        if v_idx not in touched_vertices:
            keep_exact = (
                None
                if v_idx in trimmed_neighbor_vertices
                else g.vertex_exact_points[v_idx]
            )
            src_v_map[v_idx] = builder.vertex(
                np.asarray(g.vertex_points[v_idx], dtype=np.float64),
                exact_point=keep_exact,
            )

    # Ribbon endpoint vertices keyed explicitly by topological junction identity:
    # - Smooth G1 junction (2 blended edges meeting at v_src not in corners): shared by (v_src, face)
    # - Zero-setback analytic_sphere corner (v_src in corners with no setbacks): shared by (v_src, face)
    # - Free end or setback corner: unique dedicated vertex per (edge, side, end_i) — NEVER merged by Euclidean radius.
    rib_v_map: dict[tuple[int, int, int], int] = {}
    shared_junction_verts: dict[tuple[str, int, int], int] = {}
    junction_gap_bound = 0.0

    def alloc_ribbon_endpoint(
        e_idx: int, side: int, end_i: int, point: np.ndarray
    ) -> tuple[int, str | None]:
        nonlocal junction_gap_bound
        td = traced[e_idx]
        v_src = td.v_start if end_i == 0 else td.v_end
        face_id = td.f_left if side == 0 else td.f_right
        key: tuple[str, int, int] | None = None
        if v_src in corners and len(corners[v_src].setback_curves_uv) == 0:
            key = ("zero_corner", v_src, face_id)
        elif v_src not in corners and len(v_incident_traced.get(v_src, ())) == 2:
            # Verify whether the two incident blended edges share face_id (or meet smoothly)
            key = ("smooth", v_src, face_id)
        if key is not None:
            existing = shared_junction_verts.get(key)
            if existing is not None:
                gap = float(np.linalg.norm(builder.vertices[existing] - point))
                if gap > policy.position_tolerance:
                    return (
                        -1,
                        f"Smooth/corner rail endpoints at source vertex {v_src} (face {face_id}) "
                        f"differ by {gap:.3e}, exceeding position_tolerance={policy.position_tolerance:.3e}.",
                    )
                junction_gap_bound = max(junction_gap_bound, gap)
                return existing, None
            # For smooth junctions where adjacent faces differ (e.g., planar face meeting a cylinder face),
            # match against the other blended edge's rail on the matching side at v_src.
            if key[0] == "smooth":
                other_e = next(o for o in v_incident_traced[v_src] if o != e_idx)
                other_td = traced[other_e]
                other_end = 0 if other_td.v_start == v_src else 1
                best_other: tuple[float, int] | None = None
                for other_side in (0, 1):
                    ov = rib_v_map.get((other_e, other_side, other_end))
                    if ov is not None:
                        d_ov = float(np.linalg.norm(builder.vertices[ov] - point))
                        if best_other is None or d_ov < best_other[0]:
                            best_other = (d_ov, ov)
                if best_other is not None and best_other[0] <= policy.position_tolerance:
                    junction_gap_bound = max(junction_gap_bound, best_other[0])
                    shared_junction_verts[key] = best_other[1]
                    return best_other[1], None
            vid = builder.vertex(point)
            shared_junction_verts[key] = vid
            return vid, None
        return builder.vertex(point), None

    for e_idx in ordered_edges:
        r1 = trimmed_r1_3d[e_idx]
        r2 = trimmed_r2_3d[e_idx]
        c1 = np.asarray(r1.control_points, dtype=np.float64)
        c2 = np.asarray(r2.control_points, dtype=np.float64)
        for side, pt0, pt1 in ((0, c1[0], c1[-1]), (1, c2[0], c2[-1])):
            v_a, err_a = alloc_ribbon_endpoint(e_idx, side, 0, pt0)
            if err_a is not None:
                return None, None, None, err_a
            v_b, err_b = alloc_ribbon_endpoint(e_idx, side, 1, pt1)
            if err_b is not None:
                return None, None, None, err_b
            rib_v_map[(e_idx, side, 0)] = v_a
            rib_v_map[(e_idx, side, 1)] = v_b

    # Step 3: Allocate shared rail edges for every blended edge
    rail_edge_id: dict[tuple[int, int], int] = {}
    for e_idx in ordered_edges:
        rail_edge_id[(e_idx, 0)] = builder.edge(
            trimmed_r1_3d[e_idx],
            0.0,
            1.0,
            rib_v_map[(e_idx, 0, 0)],
            rib_v_map[(e_idx, 0, 1)],
        )
        rail_edge_id[(e_idx, 1)] = builder.edge(
            trimmed_r2_3d[e_idx],
            0.0,
            1.0,
            rib_v_map[(e_idx, 1, 0)],
            rib_v_map[(e_idx, 1, 1)],
        )

    (
        ribbon_end_edges,
        face_corner_segments,
        corner_patch_face_indices,
        cap_faces_to_add,
        junction_gap_bound,
        cap_err,
    ) = _allocate_corner_cap_topology(
        builder, traced, corners, rib_v_map, policy, junction_gap_bound
    )
    if (
        cap_err is not None
        or ribbon_end_edges is None
        or face_corner_segments is None
        or corner_patch_face_indices is None
        or cap_faces_to_add is None
    ):
        return None, None, None, cap_err or "Corner cap allocation failed."
    smooth_end_edge: dict[int, tuple[int, int, int]] = {}

    # 4b: Allocate end cross-section edges for free ends & smooth G1 junctions.
    for e_idx in ordered_edges:
        td = traced[e_idx]
        rib = trimmed_ribbons[e_idx]
        u_knots = np.asarray(rib.u_knots, dtype=np.float64)
        for end_i, v_end_src in ((0, td.v_start), (1, td.v_end)):
            if (e_idx, end_i) in ribbon_end_edges:
                continue
            va = rib_v_map[(e_idx, 0, end_i)]
            vb = rib_v_map[(e_idx, 1, end_i)]
            if v_end_src in smooth_end_edge:
                shared_e, sva, svb = smooth_end_edge[v_end_src]
                if va == sva and vb == svb:
                    s_dir = 1
                elif va == svb and vb == sva:
                    s_dir = -1
                else:
                    return (
                        None,
                        None,
                        None,
                        f"Smooth G1 junction cross-section endpoints failed to match at vertex {v_end_src}.",
                    )
                ribbon_end_edges[(e_idx, end_i)] = ((shared_e, s_dir, 0.0, 1.0),)
                continue
            col = 0 if end_i == 0 else -1
            end_crv = BSplineCurve(
                np.asarray(rib.control_points[:, col, :], dtype=np.float64),
                np.asarray(rib.weights[:, col], dtype=np.float64),
                u_knots,
                rib.u_degree,
            )
            e_new = builder.edge(end_crv, 0.0, 1.0, va, vb)
            ribbon_end_edges[(e_idx, end_i)] = ((e_new, 1, 0.0, 1.0),)
            inc_blended = [
                other
                for other in ordered_edges
                if other != e_idx
                and (
                    traced[other].v_start == v_end_src or traced[other].v_end == v_end_src
                )
            ]
            if inc_blended:
                smooth_end_edge[v_end_src] = (e_new, va, vb)

    # Step 5: Allocate all unblended source edges (shortened where an endpoint was blended.)
    def resolve_unblended_endpoint(
        u_edge: int, v_src: int, u_faces: tuple[int, ...]
    ) -> int:
        del u_edge
        if v_src not in touched_vertices:
            return src_v_map[v_src]
        for b_edge in ordered_edges:
            td = traced[b_edge]
            if td.v_start != v_src and td.v_end != v_src:
                continue
            end_i = 0 if td.v_start == v_src else 1
            if td.f_left in u_faces:
                return rib_v_map[(b_edge, 0, end_i)]
            if td.f_right in u_faces:
                return rib_v_map[(b_edge, 1, end_i)]
        return src_v_map.get(v_src, -1)

    unblended_edge_map = _stage_unblended_source_edges(
        model, builder, traced, touched_vertices, resolve_unblended_endpoint
    )
    if isinstance(unblended_edge_map, str):
        return None, None, None, unblended_edge_map

    # Step 6: Rebuild every source face (untouched, trimmed support, or free-end face).
    source_to_ref_face = [-1] * len(model.patches)
    extra_pos_bound = junction_gap_bound
    extra_ang_bound = 0.0
    coons_jac_lbs: list[float] = []
    coons_face_specs: list[_CoonsFaceSpec] = []
    synthesized_patches: list[BSplineSurfacePatch] = []
    end_edge_used_count: dict[tuple[int, int], int] = {}

    for f_idx, src_patch in enumerate(model.patches):
        f_orient = int(orient[f_idx])
        src_loops = g.face_loops[f_idx]
        face_edges_set = set(model.topology.face_edges[f_idx])
        face_verts = {v for e in face_edges_set for v in g.edge_vertices[e]}
        if not (
            face_edges_set.intersection(traced)
            or face_verts.intersection(touched_vertices)
        ):
            new_loops: list[list[int]] = []
            for loop in src_loops:
                ce_list: list[int] = []
                for ce in loop:
                    e_old = g.coedge_edges[ce]
                    e_new = unblended_edge_map[e_old][0]
                    ce_list.append(
                        builder.coedge(e_new, int(g.coedge_senses[ce]), g.pcurves[ce])
                    )
                new_loops.append(ce_list)
            source_to_ref_face[f_idx] = builder.face(
                src_patch,
                np.asarray(model.parameter_bounds[f_idx], dtype=np.float64),
                f_orient,
                model.physical_tags[f_idx],
                new_loops,
            )
            continue

        rebuilt_outward_loops: list[
            list[tuple[int, int, AbstractCurve, float, float]]
        ] = []
        rebuilt_side_origins: list[
            list[tuple[Literal["rail", "unblended", "corner"], int, int, int]]
        ] = []
        for loop in src_loops:
            ordered = loop if f_orient > 0 else tuple(reversed(loop))
            outward_items: list[tuple[int, int, AbstractCurve, float, float]] = []
            origin_items: list[
                tuple[Literal["rail", "unblended", "corner"], int, int, int]
            ] = []
            dir_edges: list[tuple[int, int, int, int, int]] = []
            for ce in ordered:
                e_old = g.coedge_edges[ce]
                eff = int(g.coedge_senses[ce]) * f_orient
                v0, v1 = g.edge_vertices[e_old]
                dir_edges.append(
                    (e_old, eff, v0, v1, ce) if eff > 0 else (e_old, eff, v1, v0, ce)
                )
            for pos, (e_old, eff, v_from, v_to, old_ce) in enumerate(dir_edges):
                e_prev = dir_edges[pos - 1][0]
                if v_from in corners and (v_from, f_idx) in face_corner_segments:
                    for c_eid, c_sense, c_pc, ct0, ct1 in face_corner_segments[
                        (v_from, f_idx)
                    ]:
                        outward_items.append((c_eid, c_sense, c_pc, ct0, ct1))
                        origin_items.append(("corner", v_from, -1, -1))
                elif (
                    v_from in touched_vertices
                    and e_prev not in traced
                    and e_old not in traced
                ):
                    b_edge = next(
                        (
                            be
                            for be in ordered_edges
                            if (
                                traced[be].v_start == v_from or traced[be].v_end == v_from
                            )
                            and traced[be].f_left != f_idx
                            and traced[be].f_right != f_idx
                        ),
                        None,
                    )
                    if b_edge is not None:
                        td_b = traced[b_edge]
                        end_i = 0 if td_b.v_start == v_from else 1
                        prev_end_v = resolve_unblended_endpoint(
                            e_prev, v_from, model.topology.edge_faces[e_prev]
                        )
                        next_start_v = resolve_unblended_endpoint(
                            e_old, v_from, model.topology.edge_faces[e_old]
                        )
                        if prev_end_v != next_start_v:
                            end_edge_used_count[(b_edge, end_i)] = (
                                end_edge_used_count.get((b_edge, end_i), 0) + 1
                            )
                            if end_edge_used_count[(b_edge, end_i)] > 1:
                                return (
                                    None,
                                    None,
                                    None,
                                    f"Ribbon end cross-section at vertex {v_from} meets multiple end faces.",
                                )
                            segs = ribbon_end_edges[(b_edge, end_i)]
                            va_seg = rib_v_map[(b_edge, 0, end_i)]
                            forward = prev_end_v == va_seg
                            seq = segs if forward else tuple(reversed(segs))
                            for se_id, se_s, st0, st1 in seq:
                                use_s = se_s if forward else -se_s
                                se_crv = builder.curves[builder.edge_curves[se_id]]
                                if isinstance(src_patch, PlanePatch):
                                    pc = _project_curve_to_plane(
                                        se_crv, st0, st1, src_patch
                                    )
                                else:
                                    ts_s = np.linspace(st0, st1, 13, dtype=np.float64)
                                    box_f = np.asarray(
                                        model.parameter_bounds[f_idx], dtype=np.float64
                                    )
                                    se_pts = _eval_curve_batch_host(se_crv, ts_s)
                                    uvs_s = np.stack(
                                        [
                                            _project_point_to_patch(
                                                src_patch, pt_s, box_f
                                            )
                                            for pt_s in se_pts
                                        ],
                                        axis=0,
                                    )
                                    c2, k2 = _fit_cubic_bspline_1d(ts_s, uvs_s)
                                    pc = BSplineCurve(
                                        c2,
                                        np.ones((c2.shape[0],), dtype=np.float64),
                                        k2,
                                        3,
                                    )
                                outward_items.append((se_id, use_s, pc, st0, st1))
                                origin_items.append(("corner", b_edge, end_i, -1))

                if e_old in traced:
                    td = traced[e_old]
                    side = 0 if td.f_left == f_idx else 1
                    r_eid = rail_edge_id[(e_old, side)]
                    r_pc = trimmed_r1_uv[e_old] if side == 0 else trimmed_r2_uv[e_old]
                    if isinstance(src_patch, PlanePatch):
                        r_pc = _project_curve_to_plane(
                            builder.curves[builder.edge_curves[r_eid]],
                            0.0,
                            1.0,
                            src_patch,
                        )
                    outward_items.append((r_eid, eff, r_pc, 0.0, 1.0))
                    origin_items.append(("rail", e_old, side, old_ce))
                else:
                    ne_id, _, _, ne_crv, nt0, nt1 = unblended_edge_map[e_old]
                    if isinstance(src_patch, PlanePatch):
                        pc = _project_curve_to_plane(ne_crv, nt0, nt1, src_patch)
                    else:
                        old_pc = g.pcurves[old_ce]
                        old_t0, old_t1 = (
                            float(v)
                            for v in np.asarray(g.edge_ranges[e_old], dtype=np.float64)
                        )
                        p_a, p_b = _eval_curve_batch_host(
                            ne_crv, np.asarray((nt0, nt1), dtype=np.float64)
                        )
                        box_f = np.asarray(
                            model.parameter_bounds[f_idx], dtype=np.float64
                        )
                        h_a, h_b = _eval_curve_batch_host(
                            old_pc, np.asarray((old_t0, old_t1), dtype=np.float64)
                        )
                        uv_a = _project_point_to_patch(src_patch, p_a, box_f, h_a)
                        uv_b = _project_point_to_patch(src_patch, p_b, box_f, h_b)
                        if isinstance(old_pc, (LineCurve, ExactLineCurve)) and isinstance(
                            ne_crv, (LineCurve, ExactLineCurve)
                        ):
                            pc = LineCurve(uv_a, (uv_b - uv_a) / (nt1 - nt0))
                        else:
                            ts_u = np.linspace(nt0, nt1, 13, dtype=np.float64)
                            ne_pts = _eval_curve_batch_host(ne_crv, ts_u)
                            uvs_u = np.empty((13, 2), dtype=np.float64)
                            prev_h = uv_a
                            for k_u in range(13):
                                prev_h = _project_point_to_patch(
                                    src_patch, ne_pts[k_u], box_f, prev_h
                                )
                                uvs_u[k_u] = prev_h
                            uvs_u[0] = uv_a
                            uvs_u[-1] = uv_b
                            c2_u, k2_u = _fit_cubic_bspline_1d(ts_u, uvs_u)
                            pc = BSplineCurve(
                                c2_u, np.ones((c2_u.shape[0],), dtype=np.float64), k2_u, 3
                            )
                    outward_items.append((ne_id, eff, pc, nt0, nt1))
                    origin_items.append(("unblended", e_old, -1, old_ce))
            rebuilt_outward_loops.append(outward_items)
            rebuilt_side_origins.append(origin_items)

        needs_reparam = not isinstance(src_patch, PlanePatch) and any(
            _curve_is_affine_2d(pc) is None
            for oloop in rebuilt_outward_loops
            for _, _, pc, _, _ in oloop
        )
        if (
            needs_reparam
            and len(rebuilt_outward_loops) == 1
            and len(rebuilt_outward_loops[0]) == 4
        ):
            (
                ref_f_id,
                emitted_patch,
                fit_pos,
                fit_ang,
                fit_jac,
                spec_item,
                coons_err,
            ) = _rebuild_coons_support_face(
                builder,
                model,
                f_idx,
                src_patch,
                f_orient,
                rebuilt_outward_loops[0],
                rebuilt_side_origins[0],
                policy,
            )
            if coons_err is not None or ref_f_id is None or emitted_patch is None:
                return None, None, None, coons_err or "Coons reparameterization failed."
            extra_pos_bound = max(extra_pos_bound, fit_pos)
            extra_ang_bound = max(extra_ang_bound, fit_ang)
            coons_jac_lbs.append(fit_jac)
            synthesized_patches.append(emitted_patch)
            source_to_ref_face[f_idx] = ref_f_id
            if spec_item is not None:
                coons_face_specs.append(spec_item)
            continue

        direct_f_id, direct_err = _emit_direct_support_face(
            builder, model, f_idx, src_patch, f_orient, rebuilt_outward_loops
        )
        if direct_err is not None or direct_f_id is None:
            return None, None, None, direct_err or "Trimmed face assembly failed."
        source_to_ref_face[f_idx] = direct_f_id

    edge_ribbon_faces, rib_err = _add_ribbon_faces(
        builder,
        model,
        orient,
        ordered_edges,
        traced,
        trimmed_ribbons,
        trimmed_r1_uv,
        rail_edge_id,
        ribbon_end_edges,
        synthesized_patches,
    )
    if rib_err is not None or edge_ribbon_faces is None:
        return None, None, None, rib_err or "Blend ribbon face assembly failed."

    # Step 8: Add all corner cap faces.
    for v_idx, c_patch, c_box, c_orient, c_tag, c_loops in cap_faces_to_add:
        f_new = builder.face(c_patch, c_box, c_orient, c_tag, c_loops)
        corner_patch_face_indices[v_idx].append(f_new)
        if isinstance(c_patch, BSplineSurfacePatch):
            synthesized_patches.append(c_patch)

    # Step 9: Certify exact edge-face gaps & assemble watertight BRepModel.
    prov_geom, prov_patches, prov_bounds, _, _, _ = builder.geometry(
        solid=True, assembly_graph=g.assembly_graph
    )
    try:
        face_gaps = _certify_edge_face_gap_bounds(
            prov_geom,
            prov_patches,
            parameter_bounds=prov_bounds,
            exact_unsupported=True,
            certified_degenerate_coedges=True,
        )
    except ValueError as err:
        return (
            None,
            None,
            None,
            f"Rolling-ball solid face-gap certification failed: {err}",
        )
    if face_gaps is None:
        return (
            None,
            None,
            None,
            "Rolling-ball solid lacks replayable exact face-gap proof.",
        )

    max_face_gap = max(face_gaps) if face_gaps else 0.0
    max_vertex_gap = (
        max(max(pair) for pair in prov_geom.edge_vertex_gap_bounds)
        if prov_geom.edge_vertex_gap_bounds is not None
        else 0.0
    )

    pos_bound, ang_bound, curv_bound, min_jac, nsi_certified = (
        _reduce_rolling_ball_solid_evidence(
            traced,
            corners,
            coons_jac_lbs,
            extra_pos_bound,
            extra_ang_bound,
            max_face_gap,
            max_vertex_gap,
            ribbons_separated,
        )
    )

    pub_gaps = face_gaps if any(v > 0.0 for v in face_gaps) else None
    res_geom, res_patches, res_bounds, res_orients, res_tags, res_trims = (
        builder.geometry(
            solid=True,
            assembly_graph=g.assembly_graph,
            edge_face_gap_bounds=pub_gaps,
        )
    )
    rebuilt = assemble_brep_model(
        res_geom,
        res_patches,
        res_bounds,
        res_orients,
        res_tags,
        coordinate_contract=model.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=res_trims,
    )

    ev = CertifiedApproximationEvidence(
        status="certified"
        if (min_jac > 0.0 or not policy.require_regularity_proof)
        else "unresolved",
        operation="brep_rolling_ball_blend",
        source_revisions=(model.source_revision,),
        target_revision=rebuilt.source_revision,
        policy_id=policy.policy_id,
        position_bound=pos_bound,
        angular_bound=ang_bound,
        curvature_bound=curv_bound,
        minimum_jacobian_lower_bound=max(0.0, min_jac),
        regularity_certified=min_jac > 0.0,
        non_self_intersection_certified=nsi_certified,
        differentiable_fixed_topology=False,
        reason="",
    )
    policy_ok, policy_reason = _check_evidence_policy(ev, policy, synthesized_patches)
    if not policy_ok:
        failed = CertifiedApproximationEvidence(
            status="unresolved",
            operation="brep_rolling_ball_blend",
            source_revisions=(model.source_revision,),
            target_revision="",
            policy_id=policy.policy_id,
            position_bound=pos_bound,
            angular_bound=ang_bound,
            curvature_bound=curv_bound,
            minimum_jacobian_lower_bound=max(0.0, min_jac),
            regularity_certified=min_jac > 0.0,
            non_self_intersection_certified=False,
            differentiable_fixed_topology=False,
            reason=policy_reason,
        )
        return None, failed, None, failed.reason

    spec = _build_rolling_ball_realization_spec(
        model,
        rebuilt,
        ordered_edges,
        traced,
        trimmed_ribbons,
        edge_ribbon_faces,
        corners,
        corner_patch_face_indices,
        source_to_ref_face,
        coons_face_specs,
        corner_strategy,
        setback_scale,
    )
    return rebuilt, ev, spec, ""


# ---------------------------------------------------------------------------
# Public solid-level APIs
# ---------------------------------------------------------------------------


def _blend_refusal(
    model: BRepModel,
    edges: tuple[BRepEntityId, ...],
    status: BRepBlendStatus,
    reason: str,
    *,
    parameter: str,
    evidence: CertifiedApproximationEvidence | None = None,
) -> BRepBlendResult:
    from ._fillet import BRepBlendResult

    return BRepBlendResult(
        status=status,
        reason=reason,
        source_model_id=model.source_revision,
        source_edges=edges,
        model=None,
        g1_angle_bounds=jnp.empty((0, 2), dtype=jnp.float64),
        parameter_range=unknown_parameter_range(parameter, reason),
        evidence=evidence,
    )


def _normalize_per_edge_laws(
    edge_count: int,
    radius: SupportsFloat | Sequence[SupportsFloat] | None,
    radius_law: BlendRadiusLaw | None,
    edge_radii: Sequence[SupportsFloat] | None,
    edge_radius_laws: Sequence[BlendRadiusLaw] | None,
    profile: BlendProfileMode,
    /,
) -> tuple[BlendRadiusLaw | None, ...]:
    is_chamfer = profile in ("chamfer_two_distance", "chamfer_distance_angle")
    provided = sum(
        val is not None for val in (radius, radius_law, edge_radii, edge_radius_laws)
    )
    if is_chamfer:
        if provided > 0:
            raise ValueError(
                "Chamfer profiles do not accept radius, radius_law, edge_radii, or edge_radius_laws."
            )
        return (None,) * edge_count
    if provided == 0:
        raise ValueError("A positive radius or radius_law is required for fillet blends.")
    if provided > 1:
        raise ValueError(
            "Specify exactly one of radius, radius_law, edge_radii, or edge_radius_laws."
        )
    if edge_radius_laws is not None:
        laws = tuple(edge_radius_laws)
        if len(laws) != edge_count:
            raise ValueError("edge_radius_laws must match the number of selected edges.")
        if not all(isinstance(item, BlendRadiusLaw) for item in laws):
            raise TypeError("edge_radius_laws entries must be BlendRadiusLaw instances.")
        return laws
    if edge_radii is not None:
        vals: list[float] = []
        for r in edge_radii:
            if not _is_real_scalar(r):
                raise TypeError("edge_radii entries must be real scalars.")
            vals.append(positive_finite_float(float(r), "edge_radius"))
        if len(vals) != edge_count:
            raise ValueError("edge_radii must match the number of selected edges.")
        return tuple(BlendRadiusLaw.constant(r) for r in vals)
    if radius_law is not None:
        if not isinstance(radius_law, BlendRadiusLaw):
            raise TypeError("radius_law must be a BlendRadiusLaw.")
        return (radius_law,) * edge_count
    if _is_real_scalar(radius):
        r_val = positive_finite_float(float(radius), "radius")
        return (BlendRadiusLaw.constant(r_val),) * edge_count
    if isinstance(radius, Sequence) and not isinstance(radius, (str, bytes, bytearray)):
        seq_vals: list[float] = []
        for r in radius:
            if not _is_real_scalar(r):
                raise TypeError("radius sequence entries must be real scalars.")
            seq_vals.append(positive_finite_float(float(r), "radius"))
        if len(seq_vals) != edge_count:
            raise ValueError("Sequence radius must match the number of selected edges.")
        return tuple(BlendRadiusLaw.constant(r) for r in seq_vals)
    raise TypeError("radius must be a real number or sequence of real numbers.")


def _partition_variable_law_across_chains(
    model: BRepModel,
    edge_indices: tuple[int, ...],
    law: BlendRadiusLaw,
    tangent_tolerance: float,
    /,
) -> tuple[BlendRadiusLaw, ...] | None:
    """Partition one non-constant ``BlendRadiusLaw`` smoothly across connected G1 chains by arc length."""
    if law.kind == "constant" or len(edge_indices) <= 1:
        return (law,) * len(edge_indices)
    g = model.geometry
    edge_set = set(edge_indices)
    # Build smooth adjacency among selected edges
    smooth_adj: dict[int, list[tuple[int, int]]] = {e: [] for e in edge_indices}
    v_to_e: dict[int, list[int]] = {}
    for e_i in edge_indices:
        v0, v1 = g.edge_vertices[e_i]
        v_to_e.setdefault(v0, []).append(e_i)
        if v1 != v0:
            v_to_e.setdefault(v1, []).append(e_i)
    for v_i in sorted(v_to_e):
        inc = v_to_e[v_i]
        if len(inc) == 2 and _edges_are_g1_smooth_at_vertex(
            model, inc[0], inc[1], v_i, tangent_tolerance
        ):
            smooth_adj[inc[0]].append((inc[1], v_i))
            smooth_adj[inc[1]].append((inc[0], v_i))

    assigned: dict[int, BlendRadiusLaw] = {}
    visited: set[int] = set()
    for start_seed in edge_indices:
        if start_seed in visited:
            continue
        # Walk backwards from start_seed to find chain start (degree <= 1 endpoint) if open
        cur = start_seed
        comp_seen = {cur}
        queue = [cur]
        while queue:
            u = queue.pop(0)
            for nb, _ in smooth_adj[u]:
                if nb not in comp_seen and nb in edge_set:
                    comp_seen.add(nb)
                    queue.append(nb)
        endpoints = [e for e in comp_seen if len(smooth_adj[e]) <= 1]
        is_closed_chain = len(endpoints) == 0
        if is_closed_chain:
            r0_v = float(np.asarray(law.evaluate(0.0), dtype=np.float64))
            r1_v = float(np.asarray(law.evaluate(1.0), dtype=np.float64))
            if abs(r1_v - r0_v) > 1.0e-9:
                return None
            head = start_seed
        else:
            # Prefer start_seed if it is an endpoint, else smallest index endpoint
            head = start_seed if start_seed in endpoints else min(endpoints)

        # Traverse ordered chain as (edge_idx, forward_flag)
        ordered_chain: list[tuple[int, bool]] = []
        v0_h, v1_h = g.edge_vertices[head]
        if smooth_adj[head]:
            first_nb, shared_v = smooth_adj[head][0]
            fwd_h = shared_v == v1_h
            cur_v = shared_v
            ordered_chain.append((head, fwd_h))
            visited.add(head)
            prev_e = head
            nxt_e: int | None = first_nb
            while nxt_e is not None and nxt_e not in visited:
                nv0, nv1 = g.edge_vertices[nxt_e]
                fwd_n = nv0 == cur_v
                cur_v = nv1 if fwd_n else nv0
                ordered_chain.append((nxt_e, fwd_n))
                visited.add(nxt_e)
                cand_next = [
                    nb for nb, sv in smooth_adj[nxt_e] if nb != prev_e and sv == cur_v
                ]
                prev_e = nxt_e
                nxt_e = cand_next[0] if cand_next else None
        else:
            ordered_chain.append((head, True))
            visited.add(head)

        lengths = [
            max(
                1.0e-12,
                _edge_arc_length(
                    g.curves[g.edge_curves[e_i]],
                    float(np.asarray(g.edge_ranges[e_i, 0], dtype=np.float64)),
                    float(np.asarray(g.edge_ranges[e_i, 1], dtype=np.float64)),
                ),
            )
            for e_i, _ in ordered_chain
        ]
        total_len = sum(lengths)
        acc = 0.0
        for (e_i, fwd), seg_len in zip(ordered_chain, lengths, strict=True):
            s0 = acc / total_len
            acc += seg_len
            s1 = min(1.0, acc / total_len)
            sub_law = law.subinterval(s0, s1)
            assigned[e_i] = sub_law if fwd else sub_law.reversed()

    return tuple(assigned[e_i] for e_i in edge_indices)


def _validate_chamfer_inputs(
    parsed_profile: BlendProfileMode,
    chamfer_setbacks: tuple[float, float] | None,
    chamfer_angle: float | None,
) -> tuple[float, float, float]:
    if parsed_profile == "chamfer_two_distance":
        if chamfer_setbacks is None or len(chamfer_setbacks) != 2:
            raise ValueError("chamfer_two_distance requires chamfer_setbacks=(d1, d2).")
        return (
            positive_finite_float(chamfer_setbacks[0], "chamfer_d1"),
            positive_finite_float(chamfer_setbacks[1], "chamfer_d2"),
            0.0,
        )
    if parsed_profile == "chamfer_distance_angle":
        if chamfer_setbacks is None or len(chamfer_setbacks) < 1:
            raise ValueError(
                "chamfer_distance_angle requires chamfer_setbacks=(d1, ...)."
            )
        if chamfer_angle is None:
            raise ValueError(
                "chamfer_distance_angle requires chamfer_angle in (0, pi/2)."
            )
        ch_d1 = positive_finite_float(chamfer_setbacks[0], "chamfer_d1")
        ch_ang = positive_finite_float(chamfer_angle, "chamfer_angle")
        if ch_ang >= 0.5 * math.pi - 1.0e-6:
            raise ValueError("chamfer_angle must lie strictly inside (0, pi/2).")
        return ch_d1, 0.0, ch_ang
    return 0.0, 0.0, 0.0


def _classify_blended_vertices(
    model: BRepModel,
    edge_indices: tuple[int, ...],
    tangent_tolerance: float,
) -> tuple[dict[int, list[int]], set[int], str | None]:
    g = model.geometry
    v_blended_inc: dict[int, list[int]] = {}
    v_all_inc: dict[int, set[int]] = {}
    for e_i, (v0, v1) in enumerate(g.edge_vertices):
        if g.edge_curves[e_i] < 0:
            continue
        v_all_inc.setdefault(v0, set()).add(e_i)
        v_all_inc.setdefault(v1, set()).add(e_i)
    for e_i in edge_indices:
        v0, v1 = g.edge_vertices[e_i]
        v_blended_inc.setdefault(v0, []).append(e_i)
        if v1 != v0:
            v_blended_inc.setdefault(v1, []).append(e_i)

    corner_vertex_set: set[int] = set()
    for v_idx in sorted(v_blended_inc):
        b_list = v_blended_inc[v_idx]
        all_e = v_all_inc.get(v_idx, set())
        if len(b_list) == 1:
            if len(all_e) > 3:
                return (
                    v_blended_inc,
                    corner_vertex_set,
                    f"Free-end blend at valence-{len(all_e)} vertex {v_idx} meets multiple "
                    f"end faces and is unsupported.",
                )
            continue
        if len(b_list) >= 2:
            if len(b_list) == 2 and _edges_are_g1_smooth_at_vertex(
                model, b_list[0], b_list[1], v_idx, tangent_tolerance
            ):
                continue
            if len(b_list) == len(all_e) and len(all_e) >= 3:
                corner_vertex_set.add(v_idx)
            else:
                return (
                    v_blended_inc,
                    corner_vertex_set,
                    f"Partial-valence non-smooth junction at vertex {v_idx} is unsupported.",
                )
    return v_blended_inc, corner_vertex_set, None


def _prepare_source_cad_bundle(
    model: BRepModel,
) -> tuple[CadModel, np.ndarray, np.ndarray, np.ndarray] | None:
    try:
        # Whole-solid prebuilding is an optional cache; valid B-Rep models whose
        # B-spline p-curves carry ~1e-16 UV endpoint roundoff are refused by
        # zero-tolerance MeshingDomain.from_brep and trace cleanly per edge.
        src_dom = MeshingDomain.from_brep(model)
    except ValueError:
        return None
    try:
        src_bundle = cad_geometry_bundle(src_dom)
        src_clo, src_chi = coefficient_bounds(src_bundle, src_dom)
    except CadBundleSupportError:
        return None
    return (
        src_bundle.model,
        src_bundle.edge_curve_rows,
        src_clo,
        src_chi,
    )


def _trace_surface_domain(
    patch_s: AbstractSurfacePatch,
    box_s: np.ndarray,
) -> tuple[tuple[float, float], tuple[float, float]]:
    lo0, lo1 = float(box_s[0, 0]), float(box_s[0, 1])
    hi0, hi1 = float(box_s[1, 0]), float(box_s[1, 1])
    if isinstance(patch_s, BSplineSurfacePatch):
        pdom = patch_s.parameter_domain
        return (
            (min(lo0, pdom[0][0]), min(lo1, pdom[0][1])),
            (max(hi0, pdom[1][0]), max(hi1, pdom[1][1])),
        )
    return ((lo0, lo1), (hi0, hi1))


def _ext_surface_domain(
    patch_s: AbstractSurfacePatch,
    dom_s: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    if isinstance(patch_s, PlanePatch):
        return (
            (dom_s[0][0] - 10.0, dom_s[0][1] - 10.0),
            (dom_s[1][0] + 10.0, dom_s[1][1] + 10.0),
        )
    if isinstance(patch_s, BSplineSurfacePatch):
        pdom = patch_s.parameter_domain
        return (
            (min(dom_s[0][0], pdom[0][0]), min(dom_s[0][1], pdom[0][1])),
            (max(dom_s[1][0], pdom[1][0]), max(dom_s[1][1], pdom[1][1])),
        )
    return dom_s


def _as_end_plane(model: BRepModel, face_id: int) -> PlanePatch | None:
    p = model.patches[face_id]
    if isinstance(p, PlanePatch):
        return p
    if isinstance(p, BSplineSurfacePatch):
        cp = np.asarray(p.control_points, dtype=np.float64).reshape((-1, 3))
        p0_c = cp[0]
        diffs = cp - p0_c[None, :]
        _, s_vals, vt = np.linalg.svd(diffs, full_matrices=False)
        if s_vals.shape[0] >= 3 and s_vals[2] <= 1.0e-11 * max(1.0, float(s_vals[0])):
            return PlanePatch(p0_c, vt[0], vt[1])
    return None


def _maybe_trim_free_ribbon_ends(
    model: BRepModel,
    e_idx: int,
    f_l: int,
    f_r: int,
    s_l: int,
    s_r: int,
    b_l: np.ndarray,
    b_r: np.ndarray,
    dom_l: tuple[tuple[float, float], tuple[float, float]],
    dom_r: tuple[tuple[float, float], tuple[float, float]],
    e_crv: AbstractCurve,
    t0: float,
    t1: float,
    v0: int,
    v1: int,
    law: BlendRadiusLaw | None,
    parsed_profile: BlendProfileMode,
    ch_d1: float,
    ch_d2: float,
    ch_ang: float,
    resolved_max: int,
    v_blended_inc: dict[int, list[int]],
    corner_vertex_set: set[int],
    approximation_policy: CertifiedApproximationPolicy,
    surf: BSplineSurfacePatch,
    r1_c: BSplineCurve,
    r1_p: BSplineCurve,
    r2_c: BSplineCurve,
    r2_p: BSplineCurve,
    pos_b: float,
    g1_b: float,
    g2_b: float | None,
    min_jac_e: float,
    nsi_e: bool,
) -> (
    tuple[
        BSplineSurfacePatch,
        BSplineCurve,
        BSplineCurve,
        BSplineCurve,
        BSplineCurve,
        float,
        float,
        float | None,
        float,
        bool,
        bool,
        tuple[float, float],
        tuple[PlanePatch | None, PlanePatch | None],
        AbstractCurve | None,
        tuple[float, float],
        np.ndarray | None,
        None,
    ]
    | tuple[
        None,
        None,
        None,
        None,
        None,
        float,
        float,
        None,
        float,
        bool,
        bool,
        tuple[float, float],
        tuple[PlanePatch | None, PlanePatch | None],
        None,
        tuple[float, float],
        None,
        str,
    ]
):
    end_trim_active = False
    end_trim_pad = (0.0, 0.0)
    end_trim_planes: tuple[PlanePatch | None, PlanePatch | None] = (None, None)
    end_trim_guide: AbstractCurve | None = None
    end_trim_guide_range = (0.0, 1.0)
    end_trim_samples: np.ndarray | None = None
    if v0 == v1:
        return (
            surf,
            r1_c,
            r1_p,
            r2_c,
            r2_p,
            pos_b,
            g1_b,
            g2_b,
            min_jac_e,
            nsi_e,
            end_trim_active,
            end_trim_pad,
            end_trim_planes,
            end_trim_guide,
            end_trim_guide_range,
            end_trim_samples,
            None,
        )

    g = model.geometry
    end_faces_0 = [
        f
        for f in range(len(model.patches))
        if f not in (f_l, f_r)
        and any(v0 in g.edge_vertices[ee] for ee in model.topology.face_edges[f])
    ]
    end_faces_1 = [
        f
        for f in range(len(model.patches))
        if f not in (f_l, f_r)
        and any(v1 in g.edge_vertices[ee] for ee in model.topology.face_edges[f])
    ]
    ep0 = (
        _as_end_plane(model, end_faces_0[0])
        if v0 not in corner_vertex_set
        and len(v_blended_inc.get(v0, ())) == 1
        and len(end_faces_0) == 1
        else None
    )
    ep1 = (
        _as_end_plane(model, end_faces_1[0])
        if v1 not in corner_vertex_set
        and len(v_blended_inc.get(v1, ())) == 1
        and len(end_faces_1) == 1
        else None
    )
    gap0 = _ribbon_end_plane_gap(surf, 0.0, ep0) if isinstance(ep0, PlanePatch) else 0.0
    gap1 = _ribbon_end_plane_gap(surf, 1.0, ep1) if isinstance(ep1, PlanePatch) else 0.0
    if gap0 <= 1.0e-9 and gap1 <= 1.0e-9:
        return (
            surf,
            r1_c,
            r1_p,
            r2_c,
            r2_p,
            pos_b,
            g1_b,
            g2_b,
            min_jac_e,
            nsi_e,
            end_trim_active,
            end_trim_pad,
            end_trim_planes,
            end_trim_guide,
            end_trim_guide_range,
            end_trim_samples,
            None,
        )

    pad0 = 0.15 if gap0 > 1.0e-9 else 0.0
    pad1 = 0.15 if gap1 > 1.0e-9 else 0.0
    ext_crv, ext_t0, ext_t1 = _extrapolate_guide_curve(e_crv, t0, t1, pad0, pad1)
    ext_law = law.extend_linear(pad0, pad1) if law is not None else None
    dom_l_ext = _ext_surface_domain(model.patches[f_l], dom_l)
    dom_r_ext = _ext_surface_domain(model.patches[f_r], dom_r)
    nat_ext = _trace_native_blend_ribbon(
        model.patches[f_l],
        model.patches[f_r],
        ext_crv,
        (ext_t0, ext_t1),
        domain1=dom_l_ext,
        domain2=dom_r_ext,
        radius_law=ext_law,
        profile=parsed_profile,
        chamfer_d1=ch_d1,
        chamfer_d2=ch_d2,
        chamfer_angle=ch_ang,
        sign1=s_l,
        sign2=s_r,
        seed_uv1_start=None,
        seed_uv2_start=None,
        seed_uv1_end=None,
        seed_uv2_end=None,
        min_samples=max(4, min(21, resolved_max)),
        max_samples=resolved_max,
        position_tolerance=0.45 * approximation_policy.position_tolerance,
        angular_tolerance=0.45 * approximation_policy.angular_tolerance,
        curvature_safety_factor=0.99,
    )
    if _NATIVE_STATUS_MAP.get(nat_ext.status, "unresolved") != "certified":
        return (
            None,
            None,
            None,
            None,
            None,
            pos_b,
            g1_b,
            None,
            min_jac_e,
            False,
            False,
            (0.0, 0.0),
            (None, None),
            None,
            (0.0, 1.0),
            None,
            f"Extended rolling-ball trace for end-plane trimming on edge {e_idx} "
            f"failed: {nat_ext.reason or 'uncertified extended trace'}.",
        )
    ext_s, _, ext_r1p, _, ext_r2p, _ = _native_result_to_patches(nat_ext)
    total_ext = 1.0 + pad0 + pad1
    nv_base = min(resolved_max, max(17, ext_s.control_points.shape[1]))
    nv_candidates = [nv_base]
    if min(resolved_max, 2 * nv_base - 3) > nv_base:
        nv_candidates.append(min(resolved_max, 2 * nv_base - 3))
    nv_quad = min(resolved_max, 4 * nv_base - 9)
    if nv_quad > nv_candidates[-1]:
        nv_candidates.append(nv_quad)
    last_refit_err = "End-plane refit failed."
    for nv_try in nv_candidates:
        refit_out = _refit_trimmed_ribbon_to_planes(
            ext_s,
            ext_r1p,
            ext_r2p,
            model.patches[f_l],
            model.patches[f_r],
            b_l,
            b_r,
            ep0 if isinstance(ep0, PlanePatch) else None,
            ep1 if isinstance(ep1, PlanePatch) else None,
            pad0 / total_ext,
            (1.0 + pad0) / total_ext,
            nv_override=nv_try,
        )
        if refit_out is None:
            last_refit_err = f"End-plane refit for edge {e_idx} failed (singular solve or non-positive weights)."
            continue
        cand_s, cand_r1c, cand_r1p, cand_r2c, cand_r2p, w_st, w_en, u_ref = refit_out
        pos_diff, ang_diff, refit_jac = _certify_bspline_ribbon_against_reference(
            cand_s,
            ext_s,
            pos_tol=max(
                1.0e-12,
                approximation_policy.position_tolerance
                - nat_ext.certified_position_bound,
            ),
            ang_tol=max(
                1.0e-12,
                approximation_policy.angular_tolerance - nat_ext.certified_g1_angle_bound,
            ),
            u_map_init="end_plane_refit",
            w_start_u=w_st,
            w_end_u=w_en,
            u_grid_ref=u_ref,
        )
        end_g0 = (
            _ribbon_end_plane_gap(cand_s, 0.0, ep0)
            if isinstance(ep0, PlanePatch)
            else 0.0
        )
        end_g1 = (
            _ribbon_end_plane_gap(cand_s, 1.0, ep1)
            if isinstance(ep1, PlanePatch)
            else 0.0
        )
        sum_pos = nat_ext.certified_position_bound + pos_diff + max(end_g0, end_g1)
        sum_ang = nat_ext.certified_g1_angle_bound + ang_diff
        if (
            math.isfinite(sum_pos)
            and math.isfinite(sum_ang)
            and sum_pos <= approximation_policy.position_tolerance
            and sum_ang <= approximation_policy.angular_tolerance
            and (refit_jac > 0.0 or not approximation_policy.require_regularity_proof)
            and _check_policy_patch_limits((cand_s,), approximation_policy) is None
        ):
            return (
                cand_s,
                cand_r1c,
                cand_r1p,
                cand_r2c,
                cand_r2p,
                sum_pos,
                sum_ang,
                None if parsed_profile == "quintic_g2" else g2_b,
                refit_jac,
                False,
                True,
                (pad0, pad1),
                (
                    ep0 if isinstance(ep0, PlanePatch) else None,
                    ep1 if isinstance(ep1, PlanePatch) else None,
                ),
                ext_crv,
                (ext_t0, ext_t1),
                nat_ext.samples,
                None,
            )
        last_refit_err = (
            f"End-plane refit recertification on edge {e_idx} exceeded policy: "
            f"pos={sum_pos:.3e}, ang={sum_ang:.3e}, jac_lb={refit_jac:.3e}."
        )
    return (
        None,
        None,
        None,
        None,
        None,
        pos_b,
        g1_b,
        None,
        min_jac_e,
        False,
        False,
        (0.0, 0.0),
        (None, None),
        None,
        (0.0, 1.0),
        None,
        last_refit_err,
    )


def _trace_selected_edges(
    model: BRepModel,
    edges_tuple: tuple[BRepEntityId, ...],
    edge_indices: tuple[int, ...],
    laws: tuple[BlendRadiusLaw | None, ...],
    parsed_profile: BlendProfileMode,
    ch_d1: float,
    ch_d2: float,
    ch_ang: float,
    v_blended_inc: dict[int, list[int]],
    corner_vertex_set: set[int],
    approximation_policy: CertifiedApproximationPolicy,
    param_name: str,
) -> tuple[dict[int, _TracedEdgeData] | None, BRepBlendResult | None]:
    g = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)
    source_cad_bundle = _prepare_source_cad_bundle(model)
    edge_classifications = _precompute_edge_classifications(model)
    traced: dict[int, _TracedEdgeData] = {}
    resolved_max = max(4, min(257, approximation_policy.max_spans + 3))
    resolved_min = max(4, min(17, resolved_max))

    for e_idx, law in zip(edge_indices, laws, strict=True):
        pair = _edge_face_coedge_pair(model, e_idx)
        if pair is None:
            return None, _blend_refusal(
                model,
                edges_tuple,
                "unsupported",
                f"Edge {e_idx} does not separate two distinct faces.",
                parameter=param_name,
            )
        (f_l, ce_l, _), (f_r, ce_r, _) = pair
        conv = _classify_edge_convexity(
            model,
            e_idx,
            f_l,
            ce_l,
            f_r,
            ce_r,
            edge_classifications=edge_classifications,
        )
        if conv not in ("convex", "concave"):
            return None, _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                f"Edge {e_idx} convexity is {conv}; rolling-ball blend requires uniform convex/concave edge.",
                parameter=param_name,
            )
        is_conv = conv == "convex"
        s_l = -int(orient[f_l]) if is_conv else int(orient[f_l])
        s_r = -int(orient[f_r]) if is_conv else int(orient[f_r])

        b_l = np.asarray(model.parameter_bounds[f_l], dtype=np.float64)
        b_r = np.asarray(model.parameter_bounds[f_r], dtype=np.float64)
        t0, t1 = (float(v) for v in np.asarray(g.edge_ranges[e_idx], dtype=np.float64))
        e_crv = g.curves[g.edge_curves[e_idx]]
        v0, v1 = g.edge_vertices[e_idx]
        dom_l = _trace_surface_domain(model.patches[f_l], b_l)
        dom_r = _trace_surface_domain(model.patches[f_r], b_r)

        prebuilt_for_edge: (
            tuple[CadModel, int, int, int, np.ndarray, np.ndarray] | None
        ) = None
        if source_cad_bundle is not None:
            cm, e_rows, clo, chi = source_cad_bundle
            e_row = int(e_rows[e_idx]) if e_idx < e_rows.shape[0] else -1
            if e_row >= 0:
                prebuilt_for_edge = (
                    cm,
                    int(cm.surface_nodes[f_l]),
                    int(cm.surface_nodes[f_r]),
                    int(cm.curve_nodes[e_row]),
                    clo,
                    chi,
                )

        native = _trace_native_blend_ribbon(
            model.patches[f_l],
            model.patches[f_r],
            e_crv,
            (t0, t1),
            domain1=dom_l,
            domain2=dom_r,
            radius_law=law,
            profile=parsed_profile,
            chamfer_d1=ch_d1,
            chamfer_d2=ch_d2,
            chamfer_angle=ch_ang,
            sign1=s_l,
            sign2=s_r,
            seed_uv1_start=None,
            seed_uv2_start=None,
            seed_uv1_end=None,
            seed_uv2_end=None,
            min_samples=resolved_min,
            max_samples=resolved_max,
            position_tolerance=approximation_policy.position_tolerance,
            angular_tolerance=approximation_policy.angular_tolerance,
            curvature_safety_factor=0.99,
            prebuilt_cad=prebuilt_for_edge,
        )
        r_status = _NATIVE_STATUS_MAP.get(native.status, "unresolved")
        if r_status != "certified":
            refusal_reason = (
                f"Edge {e_idx} blend failed ({r_status}, failure_s={native.failure_s:.6g}, "
                f"max_R*kappa={native.max_radius_curvature_product:.6g}): {native.reason}"
            )
            fail_ev = CertifiedApproximationEvidence(
                status="refused"
                if r_status in ("curvature_violation", "invalid_input")
                else "unresolved",
                operation="brep_rolling_ball_blend",
                source_revisions=(model.source_revision,),
                target_revision="",
                policy_id=approximation_policy.policy_id,
                position_bound=native.certified_position_bound
                if math.isfinite(native.certified_position_bound)
                else 1.0e30,
                angular_bound=native.certified_g1_angle_bound
                if math.isfinite(native.certified_g1_angle_bound)
                else math.pi,
                curvature_bound=native.certified_g2_curvature_bound
                if parsed_profile == "quintic_g2"
                and math.isfinite(native.certified_g2_curvature_bound)
                else None,
                minimum_jacobian_lower_bound=max(0.0, native.minimum_jacobian_lower_bound)
                if math.isfinite(native.minimum_jacobian_lower_bound)
                else 0.0,
                regularity_certified=False,
                non_self_intersection_certified=False,
                differentiable_fixed_topology=False,
                reason=refusal_reason,
            )
            return None, _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                refusal_reason,
                parameter=param_name,
                evidence=fail_ev,
            )

        surf, r1_c, r1_p, r2_c, r2_p, sp_c = _native_result_to_patches(native)
        g2_b: float | None = (
            native.certified_g2_curvature_bound
            if parsed_profile == "quintic_g2"
            else None
        )
        (
            surf_t,
            r1_ct,
            r1_pt,
            r2_ct,
            r2_pt,
            pos_b,
            g1_b,
            g2_b,
            min_jac_e,
            nsi_e,
            end_trim_active,
            end_trim_pad,
            end_trim_planes,
            end_trim_guide,
            end_trim_guide_range,
            end_trim_samples,
            trim_err,
        ) = _maybe_trim_free_ribbon_ends(
            model,
            e_idx,
            f_l,
            f_r,
            s_l,
            s_r,
            b_l,
            b_r,
            dom_l,
            dom_r,
            e_crv,
            t0,
            t1,
            v0,
            v1,
            law,
            parsed_profile,
            ch_d1,
            ch_d2,
            ch_ang,
            resolved_max,
            v_blended_inc,
            corner_vertex_set,
            approximation_policy,
            surf,
            r1_c,
            r1_p,
            r2_c,
            r2_p,
            native.certified_position_bound,
            native.certified_g1_angle_bound,
            g2_b,
            native.minimum_jacobian_lower_bound,
            bool(native.non_self_intersection_certified),
        )
        if (
            trim_err is not None
            or surf_t is None
            or r1_ct is None
            or r1_pt is None
            or r2_ct is None
            or r2_pt is None
        ):
            return None, _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                trim_err or "End-plane refit failed.",
                parameter=param_name,
            )

        traced[e_idx] = _TracedEdgeData(
            edge_index=e_idx,
            f_left=f_l,
            ce_left=ce_l,
            f_right=f_r,
            ce_right=ce_r,
            v_start=v0,
            v_end=v1,
            sign_left=s_l,
            sign_right=s_r,
            is_convex=is_conv,
            radius_law=law,
            profile=parsed_profile,
            chamfer_d1=ch_d1,
            chamfer_d2=ch_d2,
            chamfer_angle=ch_ang,
            surface=surf_t,
            rail1_curve=r1_ct,
            rail1_pcurve=r1_pt,
            rail2_curve=r2_ct,
            rail2_pcurve=r2_pt,
            spine_curve=sp_c,
            native_samples=native.samples,
            pos_bound=pos_b,
            g1_bound=g1_b,
            g2_bound=g2_b,
            min_jac_lb=min_jac_e,
            non_self_intersection_certified=nsi_e,
            is_closed_loop=(v0 == v1),
            end_trim_active=end_trim_active,
            end_trim_pad=end_trim_pad,
            end_trim_planes=end_trim_planes,
            end_trim_guide=end_trim_guide,
            end_trim_guide_range=end_trim_guide_range,
            end_trim_samples=end_trim_samples,
        )
    return traced, None


@checked
def brep_rolling_ball_blend(
    model: BRepModel,
    edges: Sequence[BRepEntityId],
    radius: SupportsFloat | Sequence[SupportsFloat] | None = None,
    /,
    *,
    radius_law: BlendRadiusLaw | None = None,
    edge_radii: Sequence[SupportsFloat] | None = None,
    edge_radius_laws: Sequence[BlendRadiusLaw] | None = None,
    profile: BlendProfileMode = "circular_g1",
    chamfer_setbacks: tuple[float, float] | None = None,
    chamfer_angle: float | None = None,
    propagate_tangent_chain: bool = False,
    corner_strategy: CornerBlendStrategy = "setback_biquintic_g1",
    setback_scale: float = 1.0,
    tangent_tolerance: float = 1.0e-3,
    approximation_policy: CertifiedApproximationPolicy | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-rolling-ball-blend",
    include_parameter_range: bool = False,
) -> BRepBlendResult:
    """Build a certified rolling-ball fillet, G2 blend, or curved chamfer solid."""
    from ._fillet import BRepBlendResult

    parsed_profile = parse(profile, BlendProfileMode, "profile")
    parsed_corner = parse(corner_strategy, CornerBlendStrategy, "corner_strategy")
    if not isinstance(propagate_tangent_chain, bool):
        raise TypeError(
            "brep_rolling_ball_blend.propagate_tangent_chain must be a boolean."
        )
    if not isinstance(include_parameter_range, bool):
        raise TypeError(
            "brep_rolling_ball_blend.include_parameter_range must be a boolean."
        )
    setback_scale_ = positive_finite_float(setback_scale, "setback_scale")
    is_chamfer = parsed_profile in ("chamfer_two_distance", "chamfer_distance_angle")
    param_name = "setback_scale" if is_chamfer else "radius"

    edges_tuple = tuple(edges)
    if not edges_tuple or len(set(edges_tuple)) != len(edges_tuple):
        raise ValueError(
            "brep_rolling_ball_blend.edges must contain distinct nonempty source identities."
        )
    source_edges = model.edge_ids
    if any(eid not in source_edges for eid in edges_tuple):
        raise ValueError(
            "brep_rolling_ball_blend.edges must belong to the source model revision."
        )

    if approximation_policy is None:
        raise ValueError(
            "Rolling-ball, variable-radius, G2, chamfer, or corner blends require an "
            "explicit CertifiedApproximationPolicy(mode='certified_bounded')."
        )
    if approximation_policy.mode != "certified_bounded":
        refusal_ev = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_rolling_ball_blend",
            source_revisions=(model.source_revision,),
            target_revision="",
            policy_id=approximation_policy.policy_id,
            position_bound=0.0,
            angular_bound=0.0,
            regularity_certified=False,
            reason="Policy mode 'exact_only' refuses certified rolling-ball blend.",
        )
        return _blend_refusal(
            model,
            edges_tuple,
            "unsupported",
            refusal_ev.reason,
            parameter=param_name,
            evidence=refusal_ev,
        )

    ch_d1, ch_d2, ch_ang = _validate_chamfer_inputs(
        parsed_profile, chamfer_setbacks, chamfer_angle
    )

    is_seq_radius_in = isinstance(radius, Sequence) and not isinstance(
        radius, (str, bytes, bytearray)
    )
    if propagate_tangent_chain and (
        is_seq_radius_in or edge_radii is not None or edge_radius_laws is not None
    ):
        raise ValueError(
            "Per-edge radii or radius laws cannot be combined with "
            "propagate_tangent_chain=True; pass a scalar radius or a single BlendRadiusLaw."
        )

    if propagate_tangent_chain:
        edges_tuple = propagate_g1_edge_chain(
            model, edges_tuple, angular_tolerance=tangent_tolerance
        )

    edge_indices = tuple(source_edges.index(eid) for eid in edges_tuple)
    laws = _normalize_per_edge_laws(
        len(edges_tuple), radius, radius_law, edge_radii, edge_radius_laws, parsed_profile
    )
    if (
        propagate_tangent_chain
        and radius_law is not None
        and radius_law.kind != "constant"
        and len(edge_indices) > 1
    ):
        partitioned = _partition_variable_law_across_chains(
            model, edge_indices, radius_law, tangent_tolerance
        )
        if partitioned is None:
            return _blend_refusal(
                model,
                edges_tuple,
                "unsupported",
                "Variable BlendRadiusLaw on a closed G1 tangent chain must satisfy R(0) == R(1).",
                parameter=param_name,
            )
        laws = partitioned

    v_blended_inc, corner_vertex_set, vertex_err = _classify_blended_vertices(
        model, edge_indices, tangent_tolerance
    )
    if vertex_err is not None:
        return _blend_refusal(
            model,
            edges_tuple,
            "unsupported",
            vertex_err,
            parameter=param_name,
        )

    traced, trace_refusal = _trace_selected_edges(
        model,
        edges_tuple,
        edge_indices,
        laws,
        parsed_profile,
        ch_d1,
        ch_d2,
        ch_ang,
        v_blended_inc,
        corner_vertex_set,
        approximation_policy,
        param_name,
    )
    if trace_refusal is not None or traced is None:
        return (
            trace_refusal
            if trace_refusal is not None
            else _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                "Rolling-ball edge tracing failed.",
                parameter=param_name,
            )
        )

    if any(td.is_closed_loop for td in traced.values()):
        if len(traced) != 1:
            return _blend_refusal(
                model,
                edges_tuple,
                "unsupported",
                "Blending multiple edges containing closed-loop seams simultaneously is unsupported.",
                parameter=param_name,
            )
        td_cl = next(iter(traced.values()))
        _convert_and_recertify_quartic_ribbon(td_cl, approximation_policy, required=False)
        rebuilt_cl, ev_cl, _, err_cl = _rebuild_closed_loop_edge_solid(
            model,
            td_cl,
            approximation_policy,
            tessellation=tessellation,
            source_id=source_id,
        )
        if rebuilt_cl is None or ev_cl is None:
            return _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                err_cl or "Closed-loop rolling-ball blend failed.",
                parameter=param_name,
                evidence=ev_cl,
            )
        param_range_cl: CertifiedParameterRange | None = (
            unknown_parameter_range(
                param_name,
                "Certified rolling-ball closed-seam blend does not compute a certified whole-interval parameter range.",
            )
            if include_parameter_range
            else None
        )
        return BRepBlendResult(
            status="certified",
            reason="certified rolling-ball closed-seam blend",
            source_model_id=model.source_revision,
            source_edges=edges_tuple,
            model=rebuilt_cl,
            g1_angle_bounds=jnp.asarray(
                ((0.0, ev_cl.angular_bound), (0.0, ev_cl.angular_bound)),
                dtype=jnp.float64,
            ),
            source=None,
            sensitivity_status="unsupported",
            sensitivity_reason="closed-loop split-wall rolling-ball sensitivity is not attached",
            parameter_range=param_range_cl,
            evidence=ev_cl,
        )

    corners: dict[int, _CornerCapData] = {}
    frozen_corners = frozenset(corner_vertex_set)
    for v_idx in sorted(corner_vertex_set):
        cc_data, err_msg = _build_corner_cap_for_vertex(
            model,
            v_idx,
            traced,
            corner_strategy=parsed_corner,
            setback_scale=setback_scale_,
            policy=approximation_policy,
            all_corner_vertices=frozen_corners,
        )
        if cc_data is None:
            return _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                err_msg,
                parameter=param_name,
            )
        corners[v_idx] = cc_data
        for k, e_idx in enumerate(cc_data.ccw_edges):
            td = traced[e_idx]
            if cc_data.edge_away_from_v[k]:
                td.s_trim_start = max(td.s_trim_start, cc_data.setback_params[k])
            else:
                td.s_trim_end = min(td.s_trim_end, 1.0 - cc_data.setback_params[k])

    analytic_sphere_edges = {
        e_i
        for cc in corners.values()
        if cc.strategy == "analytic_sphere"
        for e_i in cc.ccw_edges
    }
    for e_idx in sorted(traced):
        td = traced[e_idx]
        if e_idx not in analytic_sphere_edges:
            _convert_and_recertify_quartic_ribbon(
                td, approximation_policy, required=False
            )

    for e_idx in sorted(traced):
        td = traced[e_idx]
        if td.s_trim_end <= td.s_trim_start + 1.0e-5:
            return _blend_refusal(
                model,
                edges_tuple,
                "unresolved",
                f"Corner setbacks exhausted edge {e_idx} (trim [{td.s_trim_start:.4g}, {td.s_trim_end:.4g}]).",
                parameter=param_name,
            )

    rebuilt, evidence, spec, err = _assemble_general_blended_solid(
        model,
        traced,
        corners,
        approximation_policy,
        corner_strategy=parsed_corner,
        setback_scale=setback_scale_,
        tessellation=tessellation,
        source_id=source_id,
    )
    if rebuilt is None or evidence is None:
        return _blend_refusal(
            model,
            edges_tuple,
            "unresolved",
            err or "Rolling-ball solid assembly failed.",
            parameter=param_name,
            evidence=evidence,
        )

    source_obj: FixedTopologyBRepSource | None = None
    sens_status: BRepBlendSensitivityStatus = "unsupported"
    sens_reason = (
        "analytic_sphere corner sensitivity map is unsupported" if spec is None else ""
    )
    if spec is not None:
        try:
            from ._fillet_radius_map import RollingBallBlendParameterMap

            param_map = RollingBallBlendParameterMap(spec)
            source_obj = FixedTopologyBRepSource(rebuilt, parameter_map=param_map)
            sens_status = "available"
            sens_reason = ""
        except (TypeError, ValueError) as map_err:
            sens_status = "unsupported"
            sens_reason = str(map_err)

    final_evidence = CertifiedApproximationEvidence(
        status=evidence.status,
        operation=evidence.operation,
        source_revisions=evidence.source_revisions,
        target_revision=evidence.target_revision,
        policy_id=evidence.policy_id,
        position_bound=evidence.position_bound,
        angular_bound=evidence.angular_bound,
        curvature_bound=evidence.curvature_bound,
        minimum_jacobian_lower_bound=evidence.minimum_jacobian_lower_bound,
        regularity_certified=evidence.regularity_certified,
        non_self_intersection_certified=evidence.non_self_intersection_certified,
        differentiable_fixed_topology=(source_obj is not None),
        reason=evidence.reason,
    )

    g1_rows = (
        jnp.empty((0, 2), dtype=jnp.float64)
        if is_chamfer
        else jnp.asarray(
            tuple(
                (0.0, final_evidence.angular_bound) for _ in range(2 * len(edge_indices))
            ),
            dtype=jnp.float64,
        )
    )
    param_range: CertifiedParameterRange | None = (
        unknown_parameter_range(
            param_name,
            "Certified rolling-ball blend does not compute a certified whole-interval parameter range.",
        )
        if include_parameter_range
        else None
    )
    return BRepBlendResult(
        status="certified",
        reason="certified rolling-ball blend with continuous whole-domain evidence",
        source_model_id=model.source_revision,
        source_edges=edges_tuple,
        model=rebuilt,
        g1_angle_bounds=g1_rows,
        source=source_obj,
        sensitivity_status=sens_status,
        sensitivity_reason=sens_reason,
        parameter_range=param_range,
        evidence=final_evidence,
    )
