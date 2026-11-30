#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Corner cap integration and 4-sided Coons reparameterization for curved blend support faces."""

from __future__ import annotations

import math

import numpy as np

from ..surface._g1_multipatch import (
    _synthesize_spherical_octant_cap,
    ExtraordinaryCornerContinuity,
    synthesize_extraordinary_corner_cap,
)
from ._certified_approximation import CertifiedApproximationPolicy
from ._model import BRepModel
from ._patches import (
    AbstractSurfacePatch,
    BSplineCurve,
    PlanePatch,
    SpherePatch,
)
from ._rolling_ball_certify import (
    _certify_bspline_sphere_radial_error,
    _convert_and_recertify_quartic_ribbon,
)
from ._rolling_ball_trace import (
    _check_evidence_policy,
    _CornerCapData,
    _edge_arc_length,
    _elevate_bezier,
    _eval_bspline_curve_host,
    _eval_ribbon_cross_section_and_deriv,
    _eval_ribbon_second_v_deriv,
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
