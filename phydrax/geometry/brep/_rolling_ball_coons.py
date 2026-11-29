#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Corner cap integration and 4-sided Coons reparameterization for curved blend support faces."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence

import numpy as np

from .._bernstein_interval import (
    iv_mul as _iv_mul,
    iv_sub as _iv_sub,
    iv_sum as _iv_sum,
    iv_vector_norm_upper as _iv_vector_norm_upper,
)
from ..surface._g1_multipatch import (
    _synthesize_spherical_octant_cap,
    ExtraordinaryCornerContinuity,
    synthesize_extraordinary_corner_cap,
)
from ._bspline_ops import (
    bspline_basis_matrix,
    eval_curve_point_and_tangent_host,
    eval_surface_patch_host,
    extract_bezier_spans_1d as _bspline_bezier_spans_1d,
    extract_bezier_spans_2d as _bspline_bezier_spans_2d,
)
from ._certified_approximation import CertifiedApproximationPolicy
from ._model import BRepModel
from ._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
    SpherePatch,
)
from ._rolling_ball_certify import (
    _analytic_patch_jet_box_2d,
    _bezier_spans_jet2_box_2d,
    _bspline_subpatch_box_2d,
    _certify_bspline_jacobian_lower_bound,
    _certify_bspline_sphere_radial_error,
    _convert_and_recertify_quartic_ribbon,
    _coons_exact_bernstein_box_2d,
    _iv_bezier_clip_axis0,
    _iv_cross_vec3,
    _iv_oriented_angle_upper_vec3,
)
from ._rolling_ball_trace import (
    _check_evidence_policy,
    _CornerCapData,
    _count_knot_spans,
    _edge_arc_length,
    _elevate_bezier,
    _eval_bspline_curve_host,
    _eval_ribbon_cross_section_and_deriv,
    _eval_ribbon_second_v_deriv,
    _extract_bspline_curve_subinterval_raw,
    _insert_knot_1d,
    _intersect_2d_bsplines,
    _plane_unit_normal,
    _plane_uv,
    _project_point_to_patch,
    _reverse_bspline_curve,
    _smooth_max_float,
    _smooth_min_float,
    _surface_point_and_normal,
    _surface_second_directional_deriv,
    _TracedEdgeData,
    CornerBlendStrategy,
)


def _vertex_ccw_fan(
    model: BRepModel, vertex_index: int, /
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Walk the exact outward-CCW cycle of (edges, faces) around vertex_index.

    Returns ``(ccw_edges, ccw_faces)`` where ``ccw_faces[k]`` lies between
    ``ccw_edges[k]`` and ``ccw_edges[(k + 1) % N]`` in CCW order when viewed
    from outside the solid.
    """
    g = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)
    # For each face incident to vertex_index, record (edge_leaving_v, edge_entering_v)
    # in the face's outward-CCW boundary loop.
    leave_to_face_enter: dict[int, tuple[int, int]] = {}
    incident_edges: set[int] = set()
    for face, loops in enumerate(g.face_loops):
        face_orient = int(orient[face])
        for loop in loops:
            n_ce = len(loop)
            if n_ce == 0:
                continue
            # Build outward-CCW directed edge list (edge_idx, start_v, end_v)
            directed: list[tuple[int, int, int]] = []
            ordered = loop if face_orient > 0 else tuple(reversed(loop))
            for ce in ordered:
                e_idx = g.coedge_edges[ce]
                if g.edge_curves[e_idx] < 0:
                    continue
                eff = int(g.coedge_senses[ce]) * face_orient
                v0, v1 = g.edge_vertices[e_idx]
                directed.append((e_idx, v0, v1) if eff > 0 else (e_idx, v1, v0))
            m = len(directed)
            for pos in range(m):
                e_prev, _, v_mid = directed[pos - 1]
                e_next, v_start, _ = directed[pos]
                if v_mid == vertex_index and v_start == vertex_index:
                    incident_edges.add(e_prev)
                    incident_edges.add(e_next)
                    if e_next in leave_to_face_enter:
                        return None
                    leave_to_face_enter[e_next] = (face, e_prev)
    if len(incident_edges) < 3 or len(leave_to_face_enter) != len(incident_edges):
        return None
    start_edge = min(incident_edges)
    ccw_edges: list[int] = []
    ccw_faces: list[int] = []
    cur = start_edge
    for _ in range(len(incident_edges)):
        ccw_edges.append(cur)
        step = leave_to_face_enter.get(cur)
        if step is None:
            return None
        face, nxt = step
        ccw_faces.append(face)
        cur = nxt
    if cur != start_edge or len(set(ccw_edges)) != len(incident_edges):
        return None
    return tuple(ccw_edges), tuple(ccw_faces)


def _build_face_setback_curve(
    patch: AbstractSurfacePatch,
    orient: int,
    uv_start: np.ndarray,
    t_start_uv: np.ndarray,
    uv_end: np.ndarray,
    t_end_uv: np.ndarray,
    uv_corner: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, BSplineCurve, BSplineCurve]:
    """Build cubic 2D/3D setback curve G(t) on patch from uv_start to uv_end
    with outward cross-derivative T_G(t) tangent to patch.

    Returns ``(ctrl_3d (4,3), cross_deg2_or_3 (d+1,3), curve_3d, pcurve_2d)``.
    """
    # Compute 2D tangent intersection for exact G1 meeting with both rails
    # uv_start + alpha * t_start_uv == uv_end - beta * t_end_uv
    alpha_blend = 2.0 / 3.0
    uv_c = uv_corner.copy()
    det = float(t_start_uv[0] * t_end_uv[1] - t_start_uv[1] * t_end_uv[0])
    if abs(det) > 1.0e-12:
        rhs = uv_end - uv_start
        a_s = float((rhs[0] * t_end_uv[1] - rhs[1] * t_end_uv[0]) / det)
        b_s = float((t_start_uv[0] * rhs[1] - t_start_uv[1] * rhs[0]) / det)
        cand = uv_start + a_s * t_start_uv
        if (
            a_s > 0.0
            and b_s > 0.0
            and float(np.linalg.norm(cand - uv_corner))
            < 2.0 * max(1.0e-6, float(np.linalg.norm(uv_end - uv_start)))
        ):
            uv_c = cand
    uv_ctrl = np.stack(
        (
            uv_start,
            (1.0 - alpha_blend) * uv_start + alpha_blend * uv_c,
            (1.0 - alpha_blend) * uv_end + alpha_blend * uv_c,
            uv_end,
        ),
        axis=0,
    )
    knots_3 = np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    ones_4 = np.ones((4,), dtype=np.float64)
    pcurve_2d = BSplineCurve(uv_ctrl, ones_4, knots_3, 3)

    if isinstance(patch, PlanePatch):
        origin = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ctrl_3d = (
            origin[None, :]
            + uv_ctrl[:, 0:1] * e1[None, :]
            + uv_ctrl[:, 1:2] * e2[None, :]
        )
        n_out = _plane_unit_normal(patch, orient)
        d_ctrl = 3.0 * (ctrl_3d[1:] - ctrl_3d[:-1])  # degree 2 exact derivative.
        cross_ctrl = np.cross(d_ctrl, n_out[None, :])
        curve_3d = BSplineCurve(ctrl_3d, ones_4, knots_3, 3)
        return ctrl_3d, cross_ctrl, curve_3d, pcurve_2d

    # General curved surface: Hermite-exact cubic 3D curve + degree-3 cross-derivative
    p0, du0, dv0, n0_raw = _surface_point_and_normal(patch, uv_ctrl[0])
    p3, du3, dv3, n3_raw = _surface_point_and_normal(patch, uv_ctrl[3])
    duv0 = 3.0 * (uv_ctrl[1] - uv_ctrl[0])
    duv3 = 3.0 * (uv_ctrl[3] - uv_ctrl[2])
    dp0 = duv0[0] * du0 + duv0[1] * dv0
    dp3 = duv3[0] * du3 + duv3[1] * dv3
    ctrl_3d = np.stack((p0, p0 + dp0 / 3.0, p3 - dp3 / 3.0, p3), axis=0)
    # Sample outward cross-tangent G'(t) x N_out(t) at 4 points and fit degree-3 Bezier.
    ts = np.asarray((0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0), dtype=np.float64)
    b3 = np.asarray(
        [
            [
                math.comb(3, i) * (float(t) ** i) * ((1.0 - float(t)) ** (3 - i))
                for i in range(4)
            ]
            for t in ts
        ],
        dtype=np.float64,
    )
    b2 = np.asarray(
        [
            [
                math.comb(2, i) * (float(t) ** i) * ((1.0 - float(t)) ** (2 - i))
                for i in range(3)
            ]
            for t in ts
        ],
        dtype=np.float64,
    )
    d_ctrl_3d = 3.0 * (ctrl_3d[1:] - ctrl_3d[:-1])
    cross_samples = np.empty((4, 3), dtype=np.float64)
    for idx, t in enumerate(ts):
        uv_t = b3[idx] @ uv_ctrl
        _, _, _, n_raw = _surface_point_and_normal(patch, uv_t)
        tang_t = b2[idx] @ d_ctrl_3d
        cross_samples[idx] = np.cross(tang_t, float(orient) * n_raw)
    cross_ctrl = np.linalg.solve(b3, cross_samples)
    curve_3d = BSplineCurve(ctrl_3d, ones_4, knots_3, 3)
    return ctrl_3d, cross_ctrl, curve_3d, pcurve_2d


def _check_analytic_sphere_corner(
    model: BRepModel,
    vertex_index: int,
    ccw_edges: tuple[int, ...],
    ccw_faces: tuple[int, ...],
    traced: dict[int, _TracedEdgeData],
    /,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray] | None:
    """Check if vertex_index is a 3-edge orthogonal equal-radius convex circular corner."""
    if len(ccw_edges) != 3:
        return None
    orient = np.asarray(model.orientation, dtype=np.float64)
    normals: list[np.ndarray] = []
    for f_idx in ccw_faces:
        patch = model.patches[f_idx]
        if not isinstance(patch, PlanePatch):
            return None
        normals.append(_plane_unit_normal(patch, int(orient[f_idx])))
    for i in range(3):
        if abs(float(np.dot(normals[i], normals[(i + 1) % 3]))) > 1.0e-11:
            return None
    radii: list[float] = []
    for e_idx in ccw_edges:
        td = traced[e_idx]
        if (
            td.profile != "circular_g1"
            or not td.is_convex
            or td.radius_law is None
            or td.radius_law.kind != "constant"
        ):
            return None
        radii.append(float(np.asarray(td.radius_law.r0, dtype=np.float64)))
    r0 = radii[0]
    if any(abs(r - r0) > 1.0e-12 for r in radii):
        return None
    v_pt = np.asarray(model.geometry.vertex_points[vertex_index], dtype=np.float64)
    n0, n1, n2 = normals[0], normals[1], normals[2]
    # Ensure right-handed frame (e1, e2, axis) matching outward orientation
    if float(np.dot(np.cross(n0, n1), n2)) < 0.0:
        n0, n1 = n1, n0
    center = v_pt - r0 * (n0 + n1 + n2)
    return center, r0, n0, n1, n2


def _check_diverging_rails_on_reflex_face(c1: BSplineCurve, c2: BSplineCurve, /) -> bool:
    """Return True if rails diverge from s=0 into a reflex face without crossing in [0,1]^2."""
    ctrl1 = np.asarray(c1.control_points, dtype=np.float64)
    w1 = np.asarray(c1.weights, dtype=np.float64)
    k1 = np.asarray(c1.knots, dtype=np.float64)
    ctrl2 = np.asarray(c2.control_points, dtype=np.float64)
    w2 = np.asarray(c2.weights, dtype=np.float64)
    k2 = np.asarray(c2.knots, dtype=np.float64)
    lo1 = float(k1[c1.degree])
    lo2 = float(k2[c2.degree])
    p1, dp1 = _eval_bspline_curve_host(ctrl1, w1, k1, c1.degree, lo1)
    p2, dp2 = _eval_bspline_curve_host(ctrl2, w2, k2, c2.degree, lo2)
    det = float(dp1[0] * (-dp2[1]) - (-dp2[0]) * dp1[1])
    if abs(det) <= 1.0e-14:
        return False
    diff = p2 - p1
    s1 = float((diff[0] * (-dp2[1]) - diff[1] * (-dp2[0])) / det)
    s2 = float((dp1[0] * diff[1] - dp1[1] * diff[0]) / det)
    return s1 <= 1.0e-9 and s2 <= 1.0e-9


def _build_corner_cap_for_vertex(
    model: BRepModel,
    vertex_index: int,
    traced: dict[int, _TracedEdgeData],
    *,
    corner_strategy: CornerBlendStrategy,
    setback_scale: float,
    policy: CertifiedApproximationPolicy,
    all_corner_vertices: frozenset[int],
) -> tuple[_CornerCapData | None, str]:
    """Compute setback parameters and corner cap patches for a full-valence vertex."""
    fan = _vertex_ccw_fan(model, vertex_index)
    if fan is None:
        return None, f"Vertex {vertex_index} does not have a valid manifold edge fan."
    ccw_edges, ccw_faces = fan
    n_sides = len(ccw_edges)
    if any(e_idx not in traced for e_idx in ccw_edges):
        return (
            None,
            f"Partial-valence corner at vertex {vertex_index} is unsupported; blend all incident edges.",
        )

    # Check if analytic_sphere applies (3-edge orthogonal equal-radius convex circular corner):
    # NEVER silently fall back when corner_strategy == "analytic_sphere" is explicitly requested.
    if corner_strategy == "analytic_sphere":
        sphere_info = _check_analytic_sphere_corner(
            model, vertex_index, ccw_edges, ccw_faces, traced
        )
        if sphere_info is None:
            return (
                None,
                f"corner_strategy='analytic_sphere' requires a 3-edge orthogonal "
                f"equal-radius convex circular planar corner at vertex {vertex_index}.",
            )
        center, rad, ax0, ax1, ax2 = sphere_info
        g = model.geometry
        away_flags: list[bool] = []
        s_trims: list[float] = []
        q_uvs: list[np.ndarray] = []
        for k, e_idx in enumerate(ccw_edges):
            td = traced[e_idx]
            away = td.v_start == vertex_index
            away_flags.append(away)
            t0, t1 = (
                float(v) for v in np.asarray(g.edge_ranges[e_idx], dtype=np.float64)
            )
            length = _edge_arc_length(g.curves[g.edge_curves[e_idx]], t0, t1)
            s_val = rad / length
            if s_val >= 0.48:
                return (
                    None,
                    f"Analytic sphere corner radius {rad} exceeds half edge length {length}.",
                )
            s_trims.append(s_val)
            f_k = ccw_faces[k]
            patch_k = model.patches[f_k]
            if not isinstance(patch_k, PlanePatch):
                return None, "Analytic sphere corner requires planar incident faces."
            n_k = _plane_unit_normal(
                patch_k, int(np.asarray(model.orientation, dtype=np.float64)[f_k])
            )
            q_uvs.append(_plane_uv(patch_k, center + rad * n_k))
            ok_q, err_q = _convert_and_recertify_quartic_ribbon(td, policy, required=True)
            if not ok_q:
                return None, err_q
        raw_c3: list[np.ndarray] = []
        raw_t3: list[np.ndarray] = []
        for k, e_idx in enumerate(ccw_edges):
            td = traced[e_idx]
            away = away_flags[k]
            v_eval = s_trims[k] if away else (1.0 - s_trims[k])
            v_dir = 1.0 if away else -1.0
            f_before = ccw_faces[(k - 1) % 3]
            flip_u = td.f_left != f_before
            c_k, tc_k = _eval_ribbon_cross_section_and_deriv(
                td.surface, v_eval, flip_u=flip_u, v_dir=v_dir
            )
            raw_c3.append(c_k)
            # Positive scalar G1 reparameterization of cylindrical cross-derivative matching
            # the spherical octant geodesic speed ratio at the arc midpoint (exact G1.).
            t_dir = tc_k[0] / max(1.0e-15, float(np.linalg.norm(tc_k[0])))
            raw_t3.append(np.stack((t_dir, 0.72 * t_dir, t_dir), axis=0))
        for k in range(3):
            raw_c3[(k + 1) % 3][0] = raw_c3[k][-1]
        c3_arr = np.stack(raw_c3, axis=0)
        t3_arr = np.stack(raw_t3, axis=0)
        # Fit 3-sector G1 biquintic octant cap onto the exact analytic sphere in the G1 subspace.
        oct_dir = (ax0 + ax1 + ax2) / math.sqrt(3.0)
        cap_sph = _synthesize_spherical_octant_cap(
            c3_arr,
            t3_arr,
            center,
            rad,
            oct_dir,
            policy=policy,
        )
        sph_rad_err = max(
            _certify_bspline_sphere_radial_error(patch, center, rad)
            for patch in cap_sph.patches
        )
        ok_sph, reason_sph = _check_evidence_policy(
            cap_sph.evidence, policy, cap_sph.patches
        )
        if (
            not ok_sph
            or (cap_sph.position_gap_bound + sph_rad_err) > policy.position_tolerance
        ):
            return (
                None,
                f"Spherical octant corner cap at vertex {vertex_index} exceeded policy: "
                f"pos={cap_sph.position_gap_bound:.3e}, sph_rad={sph_rad_err:.3e}, "
                f"g1={cap_sph.g1_angle_bound:.3e}, {reason_sph}",
            )
        return (
            _CornerCapData(
                vertex_index=vertex_index,
                ccw_edges=ccw_edges,
                ccw_faces=ccw_faces,
                edge_away_from_v=tuple(away_flags),
                setback_params=tuple(s_trims),
                rail_intersections_uv=tuple(q_uvs),
                strategy="analytic_sphere",
                setback_curves_3d=(),
                setback_curves_uv=(),
                cap_result=cap_sph,
                sphere_patch=SpherePatch(center, ax0, ax1, ax2, rad),
                sphere_radial_bound=sph_rad_err,
            ),
            "",
        )

    # General N >= 3 setback biquintic G1/G2 corner.
    g = model.geometry
    orient = np.asarray(model.orientation, dtype=np.float64)
    away_flags = []
    rail_on_face_after: list[BSplineCurve] = []
    rail_on_face_before: list[BSplineCurve] = []
    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        away = td.v_start == vertex_index
        away_flags.append(away)
        f_after = ccw_faces[k]
        f_before = ccw_faces[(k - 1) % n_sides]
        if td.f_left == f_after and td.f_right == f_before:
            p_after = td.rail1_pcurve
            p_before = td.rail2_pcurve
        elif td.f_right == f_after and td.f_left == f_before:
            p_after = td.rail2_pcurve
            p_before = td.rail1_pcurve
        else:
            return None, f"Face adjacency mismatch at corner vertex {vertex_index}."
        if not away:
            p_after = _reverse_bspline_curve(p_after)
            p_before = _reverse_bspline_curve(p_before)
        rail_on_face_after.append(p_after)
        rail_on_face_before.append(p_before)

    # Intersect adjacent rails on each face F_k: rail_on_face_after[k] with rail_on_face_before[k+1]
    s_left_hit = [0.0] * n_sides
    s_right_hit = [0.0] * n_sides
    q_uvs = []
    face_diverging: list[bool] = []
    v_pt_3d = np.asarray(g.vertex_points[vertex_index], dtype=np.float64)
    for k in range(n_sides):
        kp1 = (k + 1) % n_sides
        hit = _intersect_2d_bsplines(
            rail_on_face_after[k], rail_on_face_before[kp1], 0.2, 0.2
        )
        if hit is not None:
            s_k_right, s_kp1_left, uv_q = hit
            s_right_hit[k] = s_k_right
            s_left_hit[kp1] = s_kp1_left
            q_uvs.append(uv_q)
            face_diverging.append(False)
        elif _check_diverging_rails_on_reflex_face(
            rail_on_face_after[k], rail_on_face_before[kp1]
        ):
            # Mixed convex/concave reflex face: rails diverge away from V, so s_min = 0 on this face
            s_right_hit[k] = 0.0
            s_left_hit[kp1] = 0.0
            box_fk = np.asarray(model.parameter_bounds[ccw_faces[k]], dtype=np.float64)
            q_uvs.append(
                _project_point_to_patch(model.patches[ccw_faces[k]], v_pt_3d, box_fk)
            )
            face_diverging.append(True)
        else:
            return (
                None,
                f"Failed to intersect blend rails on face {ccw_faces[k]} at corner vertex {vertex_index}.",
            )

    # Compute C^inf smooth setback station s_k* > max(s_left_hit[k], s_right_hit[k]).
    # Using _smooth_max_float / _smooth_min_float eliminates the equal-radius AD kink.
    s_trims = []
    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        t0, t1 = (float(v) for v in np.asarray(g.edge_ranges[e_idx], dtype=np.float64))
        length = _edge_arc_length(g.curves[g.edge_curves[e_idx]], t0, t1)
        far_v = td.v_end if away_flags[k] else td.v_start
        s_max = 0.45 if far_v in all_corner_vertices else 0.78
        if td.radius_law is not None:
            r_loc = float(
                np.asarray(
                    td.radius_law.evaluate(0.0 if away_flags[k] else 1.0),
                    dtype=np.float64,
                )
            )
        else:
            tau_ch = 0.05 * (td.chamfer_d1 + td.chamfer_d2)
            r_loc = _smooth_max_float(td.chamfer_d1, td.chamfer_d2, tau_ch)
        margin_raw = setback_scale * (0.45 * r_loc / max(1.0e-12, length))
        tau_s = max(1.0e-5, 0.15 * margin_raw)
        s_min_k = _smooth_max_float(s_left_hit[k], s_right_hit[k], tau_s)
        if s_min_k >= s_max - 1.0e-4:
            return (
                None,
                f"Blend setback at corner vertex {vertex_index} exceeds available length on edge {e_idx}.",
            )
        avail = s_max - s_min_k
        tau_m = max(1.0e-6, 0.005 * avail)
        margin_s = _smooth_min_float(margin_raw, 0.55 * avail, tau_m)
        margin_s = _smooth_max_float(margin_s, 1.0e-3 * avail, 0.01 * tau_m)
        s_trims.append(s_min_k + margin_s)

    # Convert circular_g1 ribbons touching this corner to degree-4 polynomial cross-sections
    # with continuous recertification.
    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        ok_q, err_q = _convert_and_recertify_quartic_ribbon(td, policy, required=True)
        if not ok_q:
            return None, err_q

    # Assemble the 2N-sided boundary loop: (C_0, G_0, C_1, G_1, ..., C_{N-1}, G_{N-1})
    raw_curves: list[np.ndarray] = []
    raw_cross: list[np.ndarray] = []
    raw_second: list[np.ndarray] = []
    setback_curves_3d: list[BSplineCurve] = []
    setback_curves_uv: list[BSplineCurve] = []
    use_outer_g2 = corner_strategy == "setback_biquintic_g2" and all(
        traced[e_idx].profile == "quintic_g2" for e_idx in ccw_edges
    )

    for k, e_idx in enumerate(ccw_edges):
        td = traced[e_idx]
        away = away_flags[k]
        s_star = s_trims[k]
        v_eval = s_star if away else (1.0 - s_star)
        v_dir = 1.0 if away else -1.0
        f_before = ccw_faces[(k - 1) % n_sides]
        flip_u = td.f_left != f_before
        c_k, tc_k = _eval_ribbon_cross_section_and_deriv(
            td.surface, v_eval, flip_u=flip_u, v_dir=v_dir
        )
        if tc_k.shape[0] - 1 > 4:
            ts6 = np.linspace(0.0, 1.0, 6, dtype=np.float64)
            b5 = np.asarray(
                [
                    [
                        math.comb(5, i) * (float(t) ** i) * ((1.0 - float(t)) ** (5 - i))
                        for i in range(6)
                    ]
                    for t in ts6
                ],
                dtype=np.float64,
            )
            b3 = np.asarray(
                [
                    [
                        math.comb(3, i) * (float(t) ** i) * ((1.0 - float(t)) ** (3 - i))
                        for i in range(4)
                    ]
                    for t in ts6
                ],
                dtype=np.float64,
            )
            vals = b5 @ tc_k
            tc_fit = np.empty((4, 3), dtype=np.float64)
            tc_fit[0] = tc_k[0]
            tc_fit[3] = tc_k[-1]
            rhs = vals - (b3[:, 0:1] * tc_fit[0] + b3[:, 3:4] * tc_fit[3])
            mid_sol, *_ = np.linalg.lstsq(b3[:, 1:3], rhs, rcond=None)
            tc_fit[1:3] = mid_sol
            tc_k = tc_fit
        raw_curves.append(c_k)
        raw_cross.append(tc_k)
        if use_outer_g2:
            raw_second.append(
                _eval_ribbon_second_v_deriv(td.surface, v_eval, flip_u=flip_u)
            )

        kp1 = (k + 1) % n_sides
        uv_b, duv_b = _eval_bspline_curve_host(
            np.asarray(rail_on_face_after[k].control_points, dtype=np.float64),
            np.asarray(rail_on_face_after[k].weights, dtype=np.float64),
            np.asarray(rail_on_face_after[k].knots, dtype=np.float64),
            rail_on_face_after[k].degree,
            s_trims[k],
        )
        uv_a, duv_a = _eval_bspline_curve_host(
            np.asarray(rail_on_face_before[kp1].control_points, dtype=np.float64),
            np.asarray(rail_on_face_before[kp1].weights, dtype=np.float64),
            np.asarray(rail_on_face_before[kp1].knots, dtype=np.float64),
            rail_on_face_before[kp1].degree,
            s_trims[kp1],
        )
        g_ctrl, tg_ctrl, g_3d, g_uv = _build_face_setback_curve(
            model.patches[ccw_faces[k]],
            int(orient[ccw_faces[k]]),
            uv_b,
            -duv_b,
            uv_a,
            duv_a,
            q_uvs[k],
        )
        raw_curves.append(g_ctrl)
        raw_cross.append(tg_ctrl)
        if use_outer_g2:
            face_p = model.patches[ccw_faces[k]]
            if isinstance(face_p, PlanePatch):
                raw_second.append(np.zeros((4, 3), dtype=np.float64))
            else:
                ts4 = np.asarray((0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0), dtype=np.float64)
                b3_m = np.asarray(
                    [
                        [
                            math.comb(3, i)
                            * (float(t) ** i)
                            * ((1.0 - float(t)) ** (3 - i))
                            for i in range(4)
                        ]
                        for t in ts4
                    ],
                    dtype=np.float64,
                )
                bt_deg = tg_ctrl.shape[0] - 1
                bt_m = np.asarray(
                    [
                        [
                            math.comb(bt_deg, i)
                            * (float(t) ** i)
                            * ((1.0 - float(t)) ** (bt_deg - i))
                            for i in range(bt_deg + 1)
                        ]
                        for t in ts4
                    ],
                    dtype=np.float64,
                )
                uv_c_arr = np.asarray(g_uv.control_points, dtype=np.float64)
                k_samples = np.empty((4, 3), dtype=np.float64)
                for idx_t in range(4):
                    uv_t = b3_m[idx_t] @ uv_c_arr
                    dir_t = bt_m[idx_t] @ tg_ctrl
                    k_samples[idx_t] = _surface_second_directional_deriv(
                        face_p, uv_t, dir_t
                    )
                raw_second.append(np.linalg.solve(b3_m, k_samples))
        setback_curves_3d.append(g_3d)
        setback_curves_uv.append(g_uv)

    for k in range(n_sides):
        c_idx = 2 * k
        g_idx = 2 * k + 1
        next_c = (2 * (k + 1)) % (2 * n_sides)
        raw_curves[g_idx][0] = raw_curves[c_idx][-1]
        raw_curves[g_idx][-1] = raw_curves[next_c][0]
        g3 = setback_curves_3d[k]
        g3_ctrl = np.asarray(g3.control_points, dtype=np.float64).copy()
        g3_ctrl[0] = raw_curves[g_idx][0]
        g3_ctrl[-1] = raw_curves[g_idx][-1]
        setback_curves_3d[k] = BSplineCurve(
            g3_ctrl,
            np.asarray(g3.weights, dtype=np.float64),
            np.asarray(g3.knots, dtype=np.float64),
            g3.degree,
        )

    max_b_deg = max(c.shape[0] - 1 for c in raw_curves)
    max_t_deg = max(t.shape[0] - 1 for t in raw_cross)
    curves_arr = np.stack([_elevate_bezier(c, max_b_deg) for c in raw_curves], axis=0)
    cross_arr = np.stack([_elevate_bezier(t, max_t_deg) for t in raw_cross], axis=0)
    second_arr: np.ndarray | None = None
    if use_outer_g2 and raw_second:
        max_k_deg = max(s.shape[0] - 1 for s in raw_second)
        second_arr = np.stack([_elevate_bezier(s, max_k_deg) for s in raw_second], axis=0)

    continuity: ExtraordinaryCornerContinuity = (
        "G2" if corner_strategy == "setback_biquintic_g2" else "G1"
    )
    cap = synthesize_extraordinary_corner_cap(
        curves_arr,
        cross_arr,
        continuity=continuity,
        second_cross_derivatives=second_arr,
        policy=policy,
    )
    ok_cap, reason_cap = _check_evidence_policy(cap.evidence, policy, cap.patches)
    if not ok_cap:
        return (
            None,
            f"Corner cap at vertex {vertex_index} exceeded approximation policy: "
            f"pos={cap.position_gap_bound:.3e}, g1={cap.g1_angle_bound:.3e}, "
            f"jac_lb={cap.minimum_jacobian_lower_bound:.3e}, {reason_cap} {cap.evidence.reason}",
        )
    return (
        _CornerCapData(
            vertex_index=vertex_index,
            ccw_edges=ccw_edges,
            ccw_faces=ccw_faces,
            edge_away_from_v=tuple(away_flags),
            setback_params=tuple(s_trims),
            rail_intersections_uv=tuple(q_uvs),
            strategy=corner_strategy,
            setback_curves_3d=tuple(setback_curves_3d),
            setback_curves_uv=tuple(setback_curves_uv),
            cap_result=cap,
            face_diverging=tuple(face_diverging),
        ),
        "",
    )


# ---------------------------------------------------------------------------
# General Coons UV transfinite trimming for curved 4-sided support faces
# ---------------------------------------------------------------------------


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
        elif isinstance(curve, BSplineCurve):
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
            for ba, bb, bh in bspans:
                bw_s = bh[:, 2]
                if not np.all(bw_s > 0.0):
                    return None
                bc_s = bh[:, :2] / bw_s[:, None]
                v_lo = np.minimum(v_lo, np.nextafter(np.min(bc_s, axis=0), -np.inf))
                v_hi = np.maximum(v_hi, np.nextafter(np.max(bc_s, axis=0), np.inf))
                # Rational derivative enclosure on Bezier piece
                deg = curve.degree
                inv_span = 1.0 / max(1.0e-15, bb - ba)
                hp_lo, hp_hi = _iv_mul(
                    float(deg) * inv_span,
                    float(deg) * inv_span,
                    *_iv_sub(bh[1:, :2], bh[1:, :2], bh[:-1, :2], bh[:-1, :2]),
                )
                wp_lo, wp_hi = _iv_mul(
                    float(deg) * inv_span,
                    float(deg) * inv_span,
                    *_iv_sub(bw_s[1:], bw_s[1:], bw_s[:-1], bw_s[:-1]),
                )
                wmin, wmax = float(np.min(bw_s)), float(np.max(bw_s))
                inv_w_lo = math.nextafter(1.0 / wmax, -math.inf)
                inv_w_hi = math.nextafter(1.0 / wmin, math.inf)
                pt_b_lo = np.min(bc_s, axis=0)
                pt_b_hi = np.max(bc_s, axis=0)
                num_lo, num_hi = _iv_sub(
                    np.min(hp_lo, axis=0),
                    np.max(hp_hi, axis=0),
                    *_iv_mul(
                        float(np.min(wp_lo)), float(np.max(wp_hi)), pt_b_lo, pt_b_hi
                    ),
                )
                dp_lo, dp_hi = _iv_mul(num_lo, num_hi, inv_w_lo, inv_w_hi)
                sd_lo, sd_hi = _iv_mul(deriv_scale, deriv_scale, dp_lo, dp_hi)
                dv_lo = np.minimum(dv_lo, sd_lo)
                dv_hi = np.maximum(dv_hi, sd_hi)
        else:
            return None
        c_lo = np.minimum(c_lo, v_lo)
        c_hi = np.maximum(c_hi, v_hi)
        dc_lo = np.minimum(dc_lo, dv_lo)
        dc_hi = np.maximum(dc_hi, dv_hi)
    return c_lo, c_hi, dc_lo, dc_hi


type _PCurveChain = tuple[tuple[AbstractCurve, float, float, bool], ...]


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
    p00, p10, p01, p11 = corners
    s_b = _pcurve_chain_box_2d(south, sa, sb)
    n_b = _pcurve_chain_box_2d(north, sa, sb)
    w_b = _pcurve_chain_box_2d(west, ta, tb)
    e_b = _pcurve_chain_box_2d(east, ta, tb)
    if s_b is None or n_b is None or w_b is None or e_b is None:
        return None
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
    t1_lo, t1_hi = _iv_mul(omt_lo, omt_hi, dcs_lo, dcs_hi)
    t2_lo, t2_hi = _iv_mul(ta, tb, dcn_lo, dcn_hi)
    t3_lo, t3_hi = _iv_sub(ce_lo, ce_hi, cw_lo, cw_hi)
    t4_lo, t4_hi = _iv_mul(-omt_hi, -omt_lo, p10 - p00, p10 - p00)
    t5_lo, t5_hi = _iv_mul(-tb, -ta, p11 - p01, p11 - p01)
    phis_lo, phis_hi = _iv_sum(
        np.stack((t1_lo, t2_lo, t3_lo, t4_lo, t5_lo), axis=0),
        np.stack((t1_hi, t2_hi, t3_hi, t4_hi, t5_hi), axis=0),
        0,
    )
    u1_lo, u1_hi = _iv_mul(oms_lo, oms_hi, dcw_lo, dcw_hi)
    u2_lo, u2_hi = _iv_mul(sa, sb, dce_lo, dce_hi)
    u3_lo, u3_hi = _iv_sub(cn_lo, cn_hi, cs_lo, cs_hi)
    u4_lo, u4_hi = _iv_mul(-oms_hi, -oms_lo, p01 - p00, p01 - p00)
    u5_lo, u5_hi = _iv_mul(-sb, -sa, p11 - p10, p11 - p10)
    phit_lo, phit_hi = _iv_sum(
        np.stack((u1_lo, u2_lo, u3_lo, u4_lo, u5_lo), axis=0),
        np.stack((u1_hi, u2_hi, u3_hi, u4_hi, u5_hi), axis=0),
        0,
    )
    sm, tm = 0.5 * (sa + sb), 0.5 * (ta + tb)
    hs, ht = 0.5 * (sb - sa), 0.5 * (tb - ta)
    pm = _coons_phi(south, east, north, west, corners, sm, tm)
    rs_lo, rs_hi = _iv_mul(-hs, hs, phis_lo, phis_hi)
    rt_lo, rt_hi = _iv_mul(-ht, ht, phit_lo, phit_hi)
    uv_lo, uv_hi = _iv_sum(
        np.stack((pm, rs_lo, rt_lo), axis=0),
        np.stack((pm, rs_hi, rt_hi), axis=0),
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
    if net is not None:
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

    s_b = _pcurve_chain_jet2_box_2d(south, sa, sb)
    n_b = _pcurve_chain_jet2_box_2d(north, sa, sb)
    w_b = _pcurve_chain_jet2_box_2d(west, ta, tb)
    e_b = _pcurve_chain_jet2_box_2d(east, ta, tb)
    if s_b is None or n_b is None or w_b is None or e_b is None:
        return None
    p00, p10, p01, p11 = corners
    cs_lo, cs_hi, dcs_lo, dcs_hi, d2cs_lo, d2cs_hi = s_b
    cn_lo, cn_hi, dcn_lo, dcn_hi, d2cn_lo, d2cn_hi = n_b
    cw_lo, cw_hi, dcw_lo, dcw_hi, d2cw_lo, d2cw_hi = w_b
    ce_lo, ce_hi, dce_lo, dce_hi, d2ce_lo, d2ce_hi = e_b
    oms_lo, oms_hi = (
        math.nextafter(1.0 - sb, -math.inf),
        math.nextafter(1.0 - sa, math.inf),
    )
    omt_lo, omt_hi = (
        math.nextafter(1.0 - tb, -math.inf),
        math.nextafter(1.0 - ta, math.inf),
    )
    t1_lo, t1_hi = _iv_mul(omt_lo, omt_hi, dcs_lo, dcs_hi)
    t2_lo, t2_hi = _iv_mul(ta, tb, dcn_lo, dcn_hi)
    t3_lo, t3_hi = _iv_sub(ce_lo, ce_hi, cw_lo, cw_hi)
    t4_lo, t4_hi = _iv_mul(-omt_hi, -omt_lo, p10 - p00, p10 - p00)
    t5_lo, t5_hi = _iv_mul(-tb, -ta, p11 - p01, p11 - p01)
    phis_lo, phis_hi = _iv_sum(
        np.stack((t1_lo, t2_lo, t3_lo, t4_lo, t5_lo), axis=0),
        np.stack((t1_hi, t2_hi, t3_hi, t4_hi, t5_hi), axis=0),
        0,
    )
    u1_lo, u1_hi = _iv_mul(oms_lo, oms_hi, dcw_lo, dcw_hi)
    u2_lo, u2_hi = _iv_mul(sa, sb, dce_lo, dce_hi)
    u3_lo, u3_hi = _iv_sub(cn_lo, cn_hi, cs_lo, cs_hi)
    u4_lo, u4_hi = _iv_mul(-oms_hi, -oms_lo, p01 - p00, p01 - p00)
    u5_lo, u5_hi = _iv_mul(-sb, -sa, p11 - p10, p11 - p10)
    phit_lo, phit_hi = _iv_sum(
        np.stack((u1_lo, u2_lo, u3_lo, u4_lo, u5_lo), axis=0),
        np.stack((u1_hi, u2_hi, u3_hi, u4_hi, u5_hi), axis=0),
        0,
    )
    ss1_lo, ss1_hi = _iv_mul(omt_lo, omt_hi, d2cs_lo, d2cs_hi)
    ss2_lo, ss2_hi = _iv_mul(ta, tb, d2cn_lo, d2cn_hi)
    phiss_lo, phiss_hi = _iv_sum(
        np.stack((ss1_lo, ss2_lo), axis=0), np.stack((ss1_hi, ss2_hi), axis=0), 0
    )
    tt1_lo, tt1_hi = _iv_mul(oms_lo, oms_hi, d2cw_lo, d2cw_hi)
    tt2_lo, tt2_hi = _iv_mul(sa, sb, d2ce_lo, d2ce_hi)
    phitt_lo, phitt_hi = _iv_sum(
        np.stack((tt1_lo, tt2_lo), axis=0), np.stack((tt1_hi, tt2_hi), axis=0), 0
    )
    st1_lo, st1_hi = _iv_sub(dcn_lo, dcn_hi, dcs_lo, dcs_hi)
    st2_lo, st2_hi = _iv_sub(dce_lo, dce_hi, dcw_lo, dcw_hi)
    twist_c = p11 - p10 - p01 + p00
    phist_lo, phist_hi = _iv_sum(
        np.stack((st1_lo, st2_lo, -twist_c), axis=0),
        np.stack((st1_hi, st2_hi, -twist_c), axis=0),
        0,
    )
    sm, tm = 0.5 * (sa + sb), 0.5 * (ta + tb)
    hs, ht = 0.5 * (sb - sa), 0.5 * (tb - ta)
    pm = _coons_phi(south, east, north, west, corners, sm, tm)
    rs_lo, rs_hi = _iv_mul(-hs, hs, phis_lo, phis_hi)
    rt_lo, rt_hi = _iv_mul(-ht, ht, phit_lo, phit_hi)
    uv_lo, uv_hi = _iv_sum(
        np.stack((pm, rs_lo, rt_lo), axis=0), np.stack((pm, rs_hi, rt_hi), axis=0), 0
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
    ns = s_params.shape[0]
    nt = t_params.shape[0]
    mat_s = bspline_basis_matrix(s_knots, s_deg, ns, s_params)
    mat_t = bspline_basis_matrix(t_knots, t_deg, nt, t_params)
    south, east, north, west = side_chains_2d
    p00, p10, p01, p11 = corners
    cs_arr = np.stack([_eval_pcurve_chain(south, float(s)) for s in s_params], axis=0)
    cn_arr = np.stack([_eval_pcurve_chain(north, float(s)) for s in s_params], axis=0)
    cw_arr = np.stack([_eval_pcurve_chain(west, float(t)) for t in t_params], axis=0)
    ce_arr = np.stack([_eval_pcurve_chain(east, float(t)) for t in t_params], axis=0)
    sv = s_params[:, None, None]
    tv = t_params[None, :, None]
    uv_grid = (
        (1.0 - tv) * cs_arr[:, None, :]
        + tv * cn_arr[:, None, :]
        + (1.0 - sv) * cw_arr[None, :, :]
        + sv * ce_arr[None, :, :]
        - (1.0 - sv) * (1.0 - tv) * p00
        - sv * (1.0 - tv) * p10
        - (1.0 - sv) * tv * p01
        - sv * tv * p11
    )
    grid = eval_surface_patch_host(source_patch, uv_grid.reshape((-1, 2))).reshape(
        (ns, nt, 3)
    )
    tmp = np.empty((ns, nt, 3), dtype=np.float64)
    ctrl = np.empty((ns, nt, 3), dtype=np.float64)
    try:
        for c in range(3):
            tmp[:, :, c] = np.linalg.solve(mat_s, grid[:, :, c])
            ctrl[:, :, c] = np.linalg.solve(mat_t, tmp[:, :, c].T).T
    except np.linalg.LinAlgError:
        return None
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
    fitted = BSplineSurfacePatch(
        ctrl, np.ones((ns, nt), dtype=np.float64), s_knots, t_knots, s_deg, t_deg
    )
    return fitted, s_knots, s_deg, t_knots, t_deg


def _coons_box_bounds_jet2(
    pb2: tuple[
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
    ],
    fit_j2: tuple[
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
    ],
    src_j2: tuple[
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
    ],
    *,
    p_fit: np.ndarray,
    p_src: np.ndarray,
    fs_m: np.ndarray,
    ft_m: np.ndarray,
    su_m: np.ndarray,
    sv_m: np.ndarray,
    phis_m: np.ndarray,
    phit_m: np.ndarray,
    hs: float,
    ht: float,
    sa: float,
    sb: float,
    ta: float,
    tb: float,
    source_orient: int,
    expected_sign: float,
    pos_lb: float,
    ang_lb: float,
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
    (
        _,
        _,
        fsu_lo,
        fsu_hi,
        fsv_lo,
        fsv_hi,
        fss_lo,
        fss_hi,
        fst_lo,
        fst_hi,
        ftt_lo,
        ftt_hi,
    ) = fit_j2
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

    def _chain1(
        a_lo: float, a_hi: float, b_lo: float, b_hi: float
    ) -> tuple[np.ndarray, np.ndarray]:
        c1_lo, c1_hi = _iv_mul(a_lo, a_hi, ssu_lo, ssu_hi)
        c2_lo, c2_hi = _iv_mul(b_lo, b_hi, ssv_lo, ssv_hi)
        return _iv_sum(
            np.stack((c1_lo, c2_lo), axis=0), np.stack((c1_hi, c2_hi), axis=0), 0
        )

    def _chain2(
        a1_lo: float,
        a1_hi: float,
        b1_lo: float,
        b1_hi: float,
        a2_lo: float,
        a2_hi: float,
        b2_lo: float,
        b2_hi: float,
        aa_lo: float,
        aa_hi: float,
        bb_lo: float,
        bb_hi: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        p1_lo, p1_hi = _iv_mul(a1_lo, a1_hi, a2_lo, a2_hi)
        p2_lo, p2_hi = _iv_mul(a1_lo, a1_hi, b2_lo, b2_hi)
        p3_lo, p3_hi = _iv_mul(b1_lo, b1_hi, a2_lo, a2_hi)
        p4_lo, p4_hi = _iv_mul(b1_lo, b1_hi, b2_lo, b2_hi)
        pm_lo = math.nextafter(p2_lo + p3_lo, -math.inf)
        pm_hi = math.nextafter(p2_hi + p3_hi, math.inf)
        q1_lo, q1_hi = _iv_mul(p1_lo, p1_hi, suu_lo, suu_hi)
        q2_lo, q2_hi = _iv_mul(pm_lo, pm_hi, suv_lo, suv_hi)
        q3_lo, q3_hi = _iv_mul(p4_lo, p4_hi, svv_lo, svv_hi)
        q4_lo, q4_hi = _iv_mul(aa_lo, aa_hi, ssu_lo, ssu_hi)
        q5_lo, q5_hi = _iv_mul(bb_lo, bb_hi, ssv_lo, ssv_hi)
        return _iv_sum(
            np.stack((q1_lo, q2_lo, q3_lo, q4_lo, q5_lo), axis=0),
            np.stack((q1_hi, q2_hi, q3_hi, q4_hi, q5_hi), axis=0),
            0,
        )

    s_ds_lo, s_ds_hi = _chain1(
        float(phis_lo[0]), float(phis_hi[0]), float(phis_lo[1]), float(phis_hi[1])
    )
    s_ss_lo, s_ss_hi = _chain2(
        float(phis_lo[0]),
        float(phis_hi[0]),
        float(phis_lo[1]),
        float(phis_hi[1]),
        float(phis_lo[0]),
        float(phis_hi[0]),
        float(phis_lo[1]),
        float(phis_hi[1]),
        float(phiss_lo[0]),
        float(phiss_hi[0]),
        float(phiss_lo[1]),
        float(phiss_hi[1]),
    )
    s_st_lo, s_st_hi = _chain2(
        float(phis_lo[0]),
        float(phis_hi[0]),
        float(phis_lo[1]),
        float(phis_hi[1]),
        float(phit_lo[0]),
        float(phit_hi[0]),
        float(phit_lo[1]),
        float(phit_hi[1]),
        float(phist_lo[0]),
        float(phist_hi[0]),
        float(phist_lo[1]),
        float(phist_hi[1]),
    )
    s_tt_lo, s_tt_hi = _chain2(
        float(phit_lo[0]),
        float(phit_hi[0]),
        float(phit_lo[1]),
        float(phit_hi[1]),
        float(phit_lo[0]),
        float(phit_hi[0]),
        float(phit_lo[1]),
        float(phit_hi[1]),
        float(phitt_lo[0]),
        float(phitt_hi[0]),
        float(phitt_lo[1]),
        float(phitt_hi[1]),
    )

    dss_lo, dss_hi = _iv_sub(fss_lo, fss_hi, s_ss_lo, s_ss_hi)
    dst_lo, dst_hi = _iv_sub(fst_lo, fst_hi, s_st_lo, s_st_hi)
    dtt_lo, dtt_hi = _iv_sub(ftt_lo, ftt_hi, s_tt_lo, s_tt_hi)

    ss_m = su_m * float(phis_m[0]) + sv_m * float(phis_m[1])
    st_m = su_m * float(phit_m[0]) + sv_m * float(phit_m[1])
    d0_m = p_fit - p_src
    ds_m = fs_m - ss_m
    dt_m = ft_m - st_m
    d0_lo, d0_hi = np.nextafter(d0_m, -np.inf), np.nextafter(d0_m, np.inf)
    dsm_lo, dsm_hi = np.nextafter(ds_m, -np.inf), np.nextafter(ds_m, np.inf)
    dtm_lo, dtm_hi = np.nextafter(dt_m, -np.inf), np.nextafter(dt_m, np.inf)

    hss_hi = math.nextafter(0.5 * hs * hs, math.inf)
    htt_hi = math.nextafter(0.5 * ht * ht, math.inf)
    hst_hi = math.nextafter(hs * ht, math.inf)
    l1_lo, l1_hi = _iv_mul(-hs, hs, dsm_lo, dsm_hi)
    l2_lo, l2_hi = _iv_mul(-ht, ht, dtm_lo, dtm_hi)
    r1_lo, r1_hi = _iv_mul(0.0, hss_hi, dss_lo, dss_hi)
    r2_lo, r2_hi = _iv_mul(-hst_hi, hst_hi, dst_lo, dst_hi)
    r3_lo, r3_hi = _iv_mul(0.0, htt_hi, dtt_lo, dtt_hi)
    tot_lo, tot_hi = _iv_sum(
        np.stack((d0_lo, l1_lo, l2_lo, r1_lo, r2_lo, r3_lo), axis=0),
        np.stack((d0_hi, l1_hi, l2_hi, r1_hi, r2_hi, r3_hi), axis=0),
        0,
    )
    pos_ub = float(_iv_vector_norm_upper(tot_lo, tot_hi))

    eds1_lo, eds1_hi = _iv_mul(-hs, hs, dss_lo, dss_hi)
    eds2_lo, eds2_hi = _iv_mul(-ht, ht, dst_lo, dst_hi)
    ds_lo, ds_hi = _iv_sum(
        np.stack((dsm_lo, eds1_lo, eds2_lo), axis=0),
        np.stack((dsm_hi, eds1_hi, eds2_hi), axis=0),
        0,
    )
    edt1_lo, edt1_hi = _iv_mul(-hs, hs, dst_lo, dst_hi)
    edt2_lo, edt2_hi = _iv_mul(-ht, ht, dtt_lo, dtt_hi)
    dt_lo, dt_hi = _iv_sum(
        np.stack((dtm_lo, edt1_lo, edt2_lo), axis=0),
        np.stack((dtm_hi, edt1_hi, edt2_hi), axis=0),
        0,
    )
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
        dn1_lo, dn1_hi = _iv_cross_vec3(ds_lo, ds_hi, fsv_lo, fsv_hi)
        dn2_lo, dn2_hi = _iv_cross_vec3(s_ds_lo, s_ds_hi, dt_lo, dt_hi)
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
    s_contrib = float(_iv_vector_norm_upper(eds1_lo, eds1_hi)) + float(
        _iv_vector_norm_upper(edt1_lo, edt1_hi)
    )
    t_contrib = float(_iv_vector_norm_upper(eds2_lo, eds2_hi)) + float(
        _iv_vector_norm_upper(edt2_lo, edt2_hi)
    )
    split_s = s_contrib > t_contrib or (s_contrib == t_contrib and (sb - sa) >= (tb - ta))
    return pos_ub, ang_ub, pos_lb, ang_lb, split_s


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
    south, east, north, west = side_chains_2d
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
    fitted, s_knots, s_deg, t_knots, t_deg = fit_out
    ns = fitted.control_points.shape[0]
    nt = fitted.control_points.shape[1]
    jac_lb = _certify_bspline_jacobian_lower_bound(fitted)
    if policy.require_regularity_proof and jac_lb <= 0.0:
        return None

    _, _, _, n_src_mid = _surface_point_and_normal(
        source_patch, _coons_phi(south, east, north, west, corners, 0.5, 0.5)
    )
    _, _, _, n_fit_mid = _surface_point_and_normal(
        fitted, np.asarray((0.5, 0.5), dtype=np.float64)
    )
    dot_mid = float(np.dot(n_fit_mid, float(source_orient) * n_src_mid))
    if not math.isfinite(dot_mid) or abs(dot_mid) <= 1.0e-12:
        return None
    expected_sign = 1.0 if dot_mid > 0.0 else -1.0

    south_cubic = _precompute_pcurve_chain_cubic_spans(south)
    north_cubic = _precompute_pcurve_chain_cubic_spans(north)
    west_cubic = _precompute_pcurve_chain_cubic_spans(west)
    east_cubic = _precompute_pcurve_chain_cubic_spans(east)
    all_sides_cubic = (
        south_cubic is not None
        and north_cubic is not None
        and west_cubic is not None
        and east_cubic is not None
    )

    fitted_spans = _bspline_bezier_spans_2d(fitted)
    src_spans: list[tuple[float, float, float, float, np.ndarray, np.ndarray]] | None = (
        None
    )
    src_u_dom = (0.0, 0.0)
    src_v_dom = (0.0, 0.0)
    if isinstance(source_patch, BSplineSurfacePatch) and np.allclose(
        np.asarray(source_patch.weights, dtype=np.float64), 1.0, rtol=0.0, atol=1.0e-14
    ):
        src_spans = _bspline_bezier_spans_2d(source_patch)
        (su_a, sv_a), (su_b, sv_b) = source_patch.parameter_domain
        src_u_dom = (su_a, su_b)
        src_v_dom = (sv_a, sv_b)

    def coons_box_bounds(
        sa: float, sb: float, ta: float, tb: float
    ) -> tuple[float, float, float, float, bool]:
        sm, tm = 0.5 * (sa + sb), 0.5 * (ta + tb)
        hs, ht = 0.5 * (sb - sa), 0.5 * (tb - ta)
        uv_m, phis_m, phit_m = _coons_phi_with_deriv(
            south, east, north, west, corners, sm, tm
        )
        p_src, su_m, sv_m, n_src_r = _surface_point_and_normal(source_patch, uv_m)
        p_fit, fs_m, ft_m, n_fit_r = _surface_point_and_normal(
            fitted, np.asarray((sm, tm), dtype=np.float64)
        )
        pos_lb = float(np.linalg.norm(p_fit - p_src))
        n_f = expected_sign * n_fit_r
        n_s = float(source_orient) * n_src_r
        ang_lb = math.atan2(
            float(np.linalg.norm(np.cross(n_f, n_s))), float(np.dot(n_f, n_s))
        )

        p_net = (
            _coons_phi_cubic_net(
                south_cubic, east_cubic, north_cubic, west_cubic, corners, sa, sb, ta, tb
            )
            if src_spans is not None
            else None
        )
        if p_net is not None and src_spans is not None:
            exact_b = _coons_exact_bernstein_box_2d(
                p_net[0],
                p_net[1],
                sa,
                sb,
                ta,
                tb,
                fitted_spans,
                s_deg,
                t_deg,
                src_spans,
                src_u_dom,
                src_v_dom,
                source_orient,
                expected_sign,
            )
            if exact_b is not None:
                return exact_b[0], exact_b[1], pos_lb, ang_lb, exact_b[2]

        pb2 = (
            _coons_phi_jet2_box(south, east, north, west, corners, sa, sb, ta, tb, p_net)
            if src_spans is not None
            else None
        )
        if (
            pb2 is not None
            and src_spans is not None
            and isinstance(source_patch, BSplineSurfacePatch)
        ):
            uv_lo, uv_hi = pb2[0], pb2[1]
            in_dom = (
                float(uv_lo[0]) >= src_u_dom[0] - 1.0e-12
                and float(uv_hi[0]) <= src_u_dom[1] + 1.0e-12
                and float(uv_lo[1]) >= src_v_dom[0] - 1.0e-12
                and float(uv_hi[1]) <= src_v_dom[1] + 1.0e-12
            )
            fit_j2 = (
                _bezier_spans_jet2_box_2d(fitted_spans, s_deg, t_deg, sa, sb, ta, tb)
                if in_dom
                else None
            )
            src_j2 = (
                _bezier_spans_jet2_box_2d(
                    src_spans,
                    source_patch.u_degree,
                    source_patch.v_degree,
                    max(src_u_dom[0], float(uv_lo[0])),
                    min(src_u_dom[1], float(uv_hi[0])),
                    max(src_v_dom[0], float(uv_lo[1])),
                    min(src_v_dom[1], float(uv_hi[1])),
                )
                if fit_j2 is not None
                else None
            )
            if fit_j2 is not None and src_j2 is not None:
                return _coons_box_bounds_jet2(
                    pb2,
                    fit_j2,
                    src_j2,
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
                    source_orient=source_orient,
                    expected_sign=expected_sign,
                    pos_lb=pos_lb,
                    ang_lb=ang_lb,
                )

        pb = _coons_phi_box(south, east, north, west, corners, sa, sb, ta, tb)
        if pb is None:
            return float("inf"), math.pi, pos_lb, ang_lb, (sb - sa) >= (tb - ta)
        uv_lo, uv_hi, phis_lo, phis_hi, phit_lo, phit_hi = pb
        fit_jb = _bspline_subpatch_box_2d(fitted, sa, sb, ta, tb)
        src_jb = _analytic_patch_jet_box_2d(
            source_patch,
            float(uv_lo[0]),
            float(uv_hi[0]),
            float(uv_lo[1]),
            float(uv_hi[1]),
        )
        if fit_jb is None or src_jb is None:
            return float("inf"), math.pi, pos_lb, ang_lb, (sb - sa) >= (tb - ta)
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

        d0_lo, d0_hi = _iv_sub(p_fit, p_fit, p_src, p_src)
        ds_diff_lo, ds_diff_hi = _iv_sub(fsu_lo, fsu_hi, s_ds_lo, s_ds_hi)
        dt_diff_lo, dt_diff_hi = _iv_sub(fsv_lo, fsv_hi, s_dt_lo, s_dt_hi)
        rs_lo, rs_hi = _iv_mul(-hs, hs, ds_diff_lo, ds_diff_hi)
        rt_lo, rt_hi = _iv_mul(-ht, ht, dt_diff_lo, dt_diff_hi)
        tot_lo, tot_hi = _iv_sum(
            np.stack((d0_lo, rs_lo, rt_lo), axis=0),
            np.stack((d0_hi, rs_hi, rt_hi), axis=0),
            0,
        )
        pos_ub = float(_iv_vector_norm_upper(tot_lo, tot_hi))

        nf_raw_lo, nf_raw_hi = _iv_cross_vec3(fsu_lo, fsu_hi, fsv_lo, fsv_hi)
        ns_raw_lo, ns_raw_hi = _iv_cross_vec3(ssu_lo, ssu_hi, ssv_lo, ssv_hi)
        nf_lo, nf_hi = _iv_mul(expected_sign, expected_sign, nf_raw_lo, nf_raw_hi)
        ns_lo, ns_hi = _iv_mul(
            float(source_orient), float(source_orient), ns_raw_lo, ns_raw_hi
        )
        ang_ub = _iv_oriented_angle_upper_vec3(nf_lo, nf_hi, ns_lo, ns_hi)
        split_s_fb = float(_iv_vector_norm_upper(rs_lo, rs_hi)) >= float(
            _iv_vector_norm_upper(rt_lo, rt_hi)
        )
        return pos_ub, ang_ub, pos_lb, ang_lb, split_s_fb

    s_break_set = {float(k) for k in s_knots[s_deg : ns + 1]}
    t_break_set = {float(k) for k in t_knots[t_deg : nt + 1]}
    if all_sides_cubic:
        for sp_list, target_set in (
            (south_cubic, s_break_set),
            (north_cubic, s_break_set),
            (west_cubic, t_break_set),
            (east_cubic, t_break_set),
        ):
            if sp_list is not None:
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
    heap: list[tuple[float, int, float, float, float, float, float, float, bool]] = []
    cnt = 0
    best_pos_lb = 0.0
    best_ang_lb = 0.0
    for si in range(len(s_breaks) - 1):
        for ti in range(len(t_breaks) - 1):
            sa, sb = s_breaks[si], s_breaks[si + 1]
            ta, tb = t_breaks[ti], t_breaks[ti + 1]
            if sb - sa <= 1.0e-14 or tb - ta <= 1.0e-14:
                continue
            pub, aub, plb, alb, spl_s = coons_box_bounds(sa, sb, ta, tb)
            best_pos_lb = max(best_pos_lb, plb)
            best_ang_lb = max(best_ang_lb, alb)
            if plb > policy.position_tolerance or alb > policy.angular_tolerance:
                return None
            prio = max(
                pub / policy.position_tolerance,
                aub / policy.angular_tolerance,
            )
            heapq.heappush(heap, (-prio, cnt, sa, sb, ta, tb, pub, aub, spl_s))
            cnt += 1

    for _ in range(4096):
        if not heap:
            break
        neg_prio, _, sa, sb, ta, tb, pub, aub, spl_s = heap[0]
        if -neg_prio <= 1.0:
            break
        if (
            best_pos_lb > policy.position_tolerance
            or best_ang_lb > policy.angular_tolerance
        ):
            return None
        heapq.heappop(heap)
        if spl_s:
            sm = 0.5 * (sa + sb)
            children = ((sa, sm, ta, tb), (sm, sb, ta, tb))
        else:
            tm = 0.5 * (ta + tb)
            children = ((sa, sb, ta, tm), (sa, sb, tm, tb))
        for csa, csb, cta, ctb in children:
            cpub, caub, cplb, calb, cspl = coons_box_bounds(csa, csb, cta, ctb)
            best_pos_lb = max(best_pos_lb, cplb)
            best_ang_lb = max(best_ang_lb, calb)
            if cplb > policy.position_tolerance or calb > policy.angular_tolerance:
                return None
            cprio = max(
                cpub / policy.position_tolerance,
                caub / policy.angular_tolerance,
            )
            heapq.heappush(heap, (-cprio, cnt, csa, csb, cta, ctb, cpub, caub, cspl))
            cnt += 1

    max_pos = max((item[6] for item in heap), default=float("inf"))
    max_ang = max((item[7] for item in heap), default=math.pi)
    if (
        not (math.isfinite(max_pos) and math.isfinite(max_ang))
        or max_pos > policy.position_tolerance
        or max_ang > policy.angular_tolerance
    ):
        return None
    return fitted, max_pos, max_ang, jac_lb
