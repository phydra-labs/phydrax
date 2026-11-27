#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Contract tests covering _g1_multipatch, _rolling_ball, _fillet, and _fillet_radius_map."""

from __future__ import annotations

import math
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep._certified_approximation import CertifiedApproximationPolicy
from phydrax.geometry.brep._constructors import (
    _Builder,
    assemble_brep_model,
    brep_box,
    brep_cylinder,
)
from phydrax.geometry.brep._differentiable import (
    _FixedTopologyBRepKernel,
    _RealizedBSplineSurfacePatch,
)
from phydrax.geometry.brep._fillet import brep_chamfer, brep_fillet
from phydrax.geometry.brep._model import (
    _certify_edge_face_gap_bounds,
    BRepEntityId,
    BRepModel,
)
from phydrax.geometry.brep._patches import (
    BSplineCurve,
    BSplineSurfacePatch,
    LineCurve,
    PlanePatch,
)
from phydrax.geometry.brep._rolling_ball import (
    _convert_and_recertify_quartic_ribbon,
    _coons_reparameterize_4sided_face,
    _partition_variable_law_across_chains,
    _rational_quadratic_arc_to_quartic,
    _TracedEdgeData,
    BlendRadiusLaw,
    brep_rolling_ball_blend,
)
from phydrax.geometry.surface._g1_multipatch import (
    _central_and_spoke_g2_mismatch,
    _central_g2_mismatch_certified,
    _certify_g1_angle_bound_1d,
    _interval_atan2_upper,
    synthesize_extraordinary_corner_cap,
)


_CONTRACT = SpatialCoordinateContract.si()

_POLICY_G1 = CertifiedApproximationPolicy(
    mode="certified_bounded",
    position_tolerance=1.0e-5,
    angular_tolerance=1.0e-3,
)


def _box_model(
    lo: tuple[float, float, float] = (0.0, 0.0, 0.0),
    hi: tuple[float, float, float] = (2.0, 3.0, 4.0),
) -> BRepModel:
    return brep_box(lo, hi, coordinate_contract=_CONTRACT)


def _corner_edge_ids(box: BRepModel, vertex_index: int = 7) -> tuple[BRepEntityId, ...]:
    return tuple(
        box.edge_ids[i]
        for i, (a, b) in enumerate(box.geometry.edge_vertices)
        if vertex_index in (a, b)
    )


def _pyramid_model() -> tuple[BRepModel, tuple[BRepEntityId, ...]]:
    builder = _Builder()
    verts = [
        builder.vertex(np.asarray(pt, dtype=np.float64))
        for pt in (
            (-1.0, -1.0, 0.0),
            (1.0, -1.0, 0.0),
            (1.0, 1.0, 0.0),
            (-1.0, 1.0, 0.0),
            (0.0, 0.0, 2.5),
        )
    ]
    v0, v1, v2, v3, v_apex = verts
    base_vs = (v0, v1, v2, v3)
    e_base = [
        builder.edge(
            LineCurve(
                builder.vertices[base_vs[i]],
                builder.vertices[base_vs[(i + 1) % 4]] - builder.vertices[base_vs[i]],
            ),
            0.0,
            1.0,
            base_vs[i],
            base_vs[(i + 1) % 4],
        )
        for i in range(4)
    ]
    e_apex = [
        builder.edge(
            LineCurve(
                builder.vertices[base_vs[i]],
                builder.vertices[v_apex] - builder.vertices[base_vs[i]],
            ),
            0.0,
            1.0,
            base_vs[i],
            v_apex,
        )
        for i in range(4)
    ]

    def make_plane(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> PlanePatch:
        e1 = (p1 - p0) / float(np.linalg.norm(p1 - p0))
        normal = np.cross(p1 - p0, p2 - p0)
        normal = normal / float(np.linalg.norm(normal))
        return PlanePatch(p0, e1, np.cross(normal, e1))

    def seg2(patch: PlanePatch, a: np.ndarray, b: np.ndarray) -> LineCurve:
        origin = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        u0 = np.asarray(
            (float(np.dot(a - origin, e1)), float(np.dot(a - origin, e2))),
            dtype=np.float64,
        )
        u1 = np.asarray(
            (float(np.dot(b - origin, e1)), float(np.dot(b - origin, e2))),
            dtype=np.float64,
        )
        return LineCurve(u0, u1 - u0)

    pl_base = make_plane(builder.vertices[v0], builder.vertices[v3], builder.vertices[v2])
    base_loop = [
        builder.coedge(
            e_base[idx],
            -1,
            seg2(
                pl_base,
                builder.vertices[builder.edge_vertices[e_base[idx]][0]],
                builder.vertices[builder.edge_vertices[e_base[idx]][1]],
            ),
        )
        for idx in (3, 2, 1, 0)
    ]
    builder.face(
        pl_base,
        np.asarray(((-3.0, -3.0), (3.0, 3.0)), dtype=np.float64),
        1,
        "base",
        [base_loop],
    )
    for i in range(4):
        ip1 = (i + 1) % 4
        pl = make_plane(
            builder.vertices[base_vs[i]],
            builder.vertices[base_vs[ip1]],
            builder.vertices[v_apex],
        )
        builder.face(
            pl,
            np.asarray(((-4.0, -4.0), (4.0, 4.0)), dtype=np.float64),
            1,
            f"side:{i}",
            [
                [
                    builder.coedge(
                        e_base[i],
                        1,
                        seg2(
                            pl,
                            builder.vertices[base_vs[i]],
                            builder.vertices[base_vs[ip1]],
                        ),
                    ),
                    builder.coedge(
                        e_apex[ip1],
                        1,
                        seg2(
                            pl, builder.vertices[base_vs[ip1]], builder.vertices[v_apex]
                        ),
                    ),
                    builder.coedge(
                        e_apex[i],
                        -1,
                        seg2(pl, builder.vertices[base_vs[i]], builder.vertices[v_apex]),
                    ),
                ]
            ],
        )
    pg, pp, pb, po, pt, ptr = builder.geometry(solid=True)
    gaps = _certify_edge_face_gap_bounds(
        pg,
        pp,
        parameter_bounds=pb,
        exact_unsupported=True,
        certified_degenerate_coedges=True,
    )
    pub_gaps = gaps if (gaps is not None and any(v > 0.0 for v in gaps)) else None
    pg, pp, pb, po, pt, ptr = builder.geometry(solid=True, edge_face_gap_bounds=pub_gaps)
    model = assemble_brep_model(
        pg,
        pp,
        pb,
        po,
        pt,
        coordinate_contract=_CONTRACT,
        source_id="contract-pyramid",
        trim_domains=ptr,
    )
    return model, tuple(model.edge_ids[e] for e in e_apex)


def _asymmetric_n4_loop() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a smooth non-planar N=4 corner cap boundary with consistent curvature data."""
    radii = (1.0, 1.2, 0.95, 1.15)
    angles = np.linspace(0.0, 2.0 * math.pi, 5, dtype=np.float64)[:-1]
    corners = np.asarray(
        [(r * math.cos(a), r * math.sin(a)) for r, a in zip(radii, angles, strict=True)],
        dtype=np.float64,
    )

    def surf_z(x: float, y: float) -> float:
        return -0.06 * (x * x + 0.8 * y * y) + 0.02 * x * y

    def surf_grad(x: float, y: float) -> tuple[float, float]:
        return (-0.12 * x + 0.02 * y, -0.096 * y + 0.02 * x)

    def surf_hess_dir(dx: float, dy: float) -> float:
        return -0.12 * dx * dx + 0.04 * dx * dy - 0.096 * dy * dy

    ts = np.linspace(0.0, 1.0, 4, dtype=np.float64)
    b3 = np.asarray(
        [
            [math.comb(3, i) * (t**i) * ((1.0 - t) ** (3 - i)) for i in range(4)]
            for t in ts
        ],
        dtype=np.float64,
    )
    curves = np.empty((4, 4, 3), dtype=np.float64)
    cross = np.empty((4, 4, 3), dtype=np.float64)
    second = np.empty((4, 4, 3), dtype=np.float64)
    for k in range(4):
        p0 = corners[k]
        p1 = corners[(k + 1) % 4]
        e_vec = p1 - p0
        outward_xy = np.asarray((e_vec[1], -e_vec[0]), dtype=np.float64)
        outward_xy = outward_xy / float(np.linalg.norm(outward_xy))
        pts_s = np.empty((4, 3), dtype=np.float64)
        tan_s = np.empty((4, 3), dtype=np.float64)
        sec_s = np.empty((4, 3), dtype=np.float64)
        for idx, t in enumerate(ts):
            xy = (1.0 - float(t)) * p0 + float(t) * p1
            zx, zy = surf_grad(float(xy[0]), float(xy[1]))
            pts_s[idx] = (xy[0], xy[1], surf_z(float(xy[0]), float(xy[1])))
            dz = outward_xy[0] * zx + outward_xy[1] * zy
            tan_s[idx] = (outward_xy[0], outward_xy[1], dz)
            sec_s[idx] = (
                0.0,
                0.0,
                surf_hess_dir(float(outward_xy[0]), float(outward_xy[1])),
            )
        curves[k] = np.linalg.solve(b3, pts_s)
        cross[k] = np.linalg.solve(b3, tan_s)
        second[k] = np.linalg.solve(b3, sec_s)
    return curves, cross, second


# ---------------------------------------------------------------------------
# 1. _g1_multipatch.py contracts
# ---------------------------------------------------------------------------


def test_interval_atan2_upper_handles_negative_dot_soundly() -> None:
    """Negative dot lower bound with cross crossing zero must return pi, never pi/2."""
    c_zero = 0.31415926535
    c_lo = np.asarray(
        ((-1000.0 * c_zero, 0.0, 0.0), (1000.0 * (1.0 - c_zero), 0.0, 0.0)),
        dtype=np.float64,
    )
    d_lo = np.asarray((-1.0e-8, -1.0e-8), dtype=np.float64)
    bound = _certify_g1_angle_bound_1d(c_lo, c_lo, d_lo, d_lo)
    assert bound == pytest.approx(math.pi, abs=1.0e-12)
    # Strictly positive cross norm with negative dot must exceed pi/2
    obtuse = _interval_atan2_upper(1.0, 2.0, -1.0)
    assert obtuse > 0.5 * math.pi
    assert obtuse >= math.atan2(1.0, -1.0) - 1.0e-15
    # Non-finite input must fail closed to pi
    assert _interval_atan2_upper(float("nan"), 1.0, 1.0) == math.pi


def test_g2_certification_refuses_nan_and_degenerate_sector() -> None:
    """Degenerate zero sector must return inf G2 mismatch, never 0.0 via NaN-swallowing max."""
    curves, cross, _ = _asymmetric_n4_loop()
    cap = synthesize_extraordinary_corner_cap(curves, cross, continuity="G2")
    bad_coeffs = np.asarray(cap.coefficients, dtype=np.float64).copy()
    bad_coeffs[1] = 0.0
    central_err = _central_g2_mismatch_certified(bad_coeffs)
    central_err2, seam_err = _central_and_spoke_g2_mismatch(bad_coeffs)
    assert not math.isfinite(central_err) and central_err == float("inf")
    assert not math.isfinite(central_err2) and central_err2 == float("inf")
    assert not math.isfinite(seam_err) and seam_err == float("inf")


def test_continuous_spoke_g2_catches_localized_interior_bump() -> None:
    """Continuous Bernstein G2 certification catches curvature bumps strictly between 9-point samples."""
    t_grid = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    uu, vv = np.meshgrid(t_grid, t_grid, indexing="ij")
    # Flat 4-sector C2 symmetric quad net
    angles = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
    coeffs = np.zeros((4, 6, 6, 3), dtype=np.float64)
    for k, ang in enumerate(angles):
        e1 = np.asarray((math.cos(ang), math.sin(ang), 0.0), dtype=np.float64)
        e2 = np.asarray((-math.sin(ang), math.cos(ang), 0.0), dtype=np.float64)
        coeffs[k] = uu[:, :, None] * e1 + vv[:, :, None] * e2
    _, flat_spoke_err = _central_and_spoke_g2_mismatch(coeffs)
    assert flat_spoke_err <= 1.0e-12
    # Inject a z-bump on sector 0's 2nd row off the v=0 spoke (leaves G0/G1 exact, breaks G2!)
    perturbed = coeffs.copy()
    perturbed[0, 2, 2, 2] = 0.05
    _, g2_err = _central_and_spoke_g2_mismatch(perturbed)
    assert math.isfinite(g2_err) and g2_err > 1.0e-2


def test_outer_boundary_g2_joint_solve_and_policy_enforcement() -> None:
    """Outer G2 fairing solves jointly, verifies outer G2 continuously, and enforces policy."""
    curves, cross, second = _asymmetric_n4_loop()
    cap_g2 = synthesize_extraordinary_corner_cap(
        curves, cross, second_cross_derivatives=second, continuity="G2"
    )
    assert cap_g2.seam_evidence.outer_g2_curvature_mismatch is not None
    assert math.isfinite(cap_g2.seam_evidence.outer_g2_curvature_mismatch)
    assert cap_g2.curvature_bound is not None
    assert cap_g2.curvature_bound >= cap_g2.seam_evidence.outer_g2_curvature_mismatch
    assert cap_g2.g1_angle_bound < 1.0e-6

    # Policy requiring max_degree < 5 must refuse biquintic cap!
    low_deg_policy = CertifiedApproximationPolicy(max_degree=4)
    cap_low = synthesize_extraordinary_corner_cap(
        curves, cross, continuity="G1", policy=low_deg_policy
    )
    assert cap_low.evidence.status == "unresolved"

    # Policy requiring G2 even with curvature_tolerance=None must refuse G1 cap!
    g2_no_tol = CertifiedApproximationPolicy(
        required_continuity="G2", curvature_tolerance=None
    )
    cap_g1_refused = synthesize_extraordinary_corner_cap(
        curves, cross, continuity="G1", policy=g2_no_tol
    )
    assert cap_g1_refused.evidence.status == "unresolved"


# ---------------------------------------------------------------------------
# 2. _rolling_ball.py contracts
# ---------------------------------------------------------------------------


def test_bspline_radius_law_exact_endpoint_derivatives_and_ad() -> None:
    """B-spline radius law derivative must be exact at s=0 and s=1 (not halved by clip)."""
    knots = (0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0)
    ctrl = jnp.asarray((0.1, 0.2, 0.15, 0.25, 0.15), dtype=jnp.float64)
    law = BlendRadiusLaw.bspline(3, knots, ctrl)
    # Exact Piegl & Tiller endpoint derivatives: p/(u_{p+1}-u_1)*(P_1-P_0) = 3/0.5*(0.2-0.1) = 0.6
    assert float(law.derivative(0.0)) == pytest.approx(0.6, abs=1.0e-12)
    assert float(law.derivative(1.0)) == pytest.approx(-0.6, abs=1.0e-12)

    # Verify JVP and VJP w.r.t. control_values match central FD at endpoints & interior!
    for s_val in (0.0, 0.25, 0.5, 1.0):
        s_j = jnp.asarray(s_val, dtype=jnp.float64)

        def eval_d(c_v: Array, s_arg: Array = s_j) -> Array:
            return BlendRadiusLaw.bspline(3, knots, c_v).derivative(s_arg)

        g_fwd = np.asarray(jax.jacfwd(eval_d)(ctrl), dtype=np.float64)
        g_rev = np.asarray(jax.jacrev(eval_d)(ctrl), dtype=np.float64)
        eps = 1.0e-6
        g_fd = np.empty_like(g_fwd)
        for i in range(ctrl.shape[0]):
            e_i = jnp.zeros_like(ctrl).at[i].set(eps)
            g_fd[i] = float((eval_d(ctrl + e_i) - eval_d(ctrl - e_i)) / (2.0 * eps))
        assert np.allclose(g_fwd, g_fd, atol=1.0e-7, rtol=1.0e-6)
        assert np.allclose(g_rev, g_fd, atol=1.0e-7, rtol=1.0e-6)


def test_quartic_conversion_refuses_small_weight_and_sums_error_bounds() -> None:
    """Near-zero w1 must return inf error (not straight line with 0.0), and errors combine by SUM."""
    p0 = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    p1 = np.asarray((1.0, 1.0, 0.0), dtype=np.float64)
    p2 = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    _, err_small = _rational_quadratic_arc_to_quartic(p0, p1, p2, 1.0e-7)
    assert err_small == float("inf")

    # w1 == 1.0 must elevate quadratic rather than collapsing to straight line
    q_elev, err_poly = _rational_quadratic_arc_to_quartic(p0, p1, p2, 1.0)
    assert err_poly <= 1.0e-14
    mid_q = 0.25 * p0 + 0.5 * p1 + 0.25 * p2
    mid_elev = (
        q_elev[0] + 4.0 * q_elev[1] + 6.0 * q_elev[2] + 4.0 * q_elev[3] + q_elev[4]
    ) / 16.0
    assert np.allclose(mid_elev, mid_q, atol=1.0e-13)

    # Verify _convert_and_recertify_quartic_ribbon combines bounds by SUM, never max!
    kn_u = np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64)
    kn_v = np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    w_arc = math.sqrt(0.5)
    ctrl_arc = np.zeros((3, 4, 3), dtype=np.float64)
    w_mat = np.ones((3, 4), dtype=np.float64)
    w_mat[1, :] = w_arc
    for j, z in enumerate((0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)):
        ctrl_arc[0, j] = (0.2, 0.0, z)
        ctrl_arc[1, j] = (0.2, 0.2, z)
        ctrl_arc[2, j] = (0.0, 0.2, z)
    surf_arc = BSplineSurfacePatch(ctrl_arc, w_mat, kn_u, kn_v, 2, 3)
    dummy_c = BSplineCurve(ctrl_arc[0], np.ones((4,), dtype=np.float64), kn_v, 3)
    dummy_p = BSplineCurve(
        np.zeros((4, 2), dtype=np.float64), np.ones((4,), dtype=np.float64), kn_v, 3
    )
    orig_pos = 3.0e-6
    td = _TracedEdgeData(
        edge_index=0,
        f_left=0,
        ce_left=0,
        f_right=1,
        ce_right=1,
        v_start=0,
        v_end=1,
        sign_left=-1,
        sign_right=-1,
        is_convex=True,
        radius_law=BlendRadiusLaw.constant(0.2),
        profile="circular_g1",
        chamfer_d1=0.0,
        chamfer_d2=0.0,
        chamfer_angle=0.0,
        surface=surf_arc,
        rail1_curve=dummy_c,
        rail1_pcurve=dummy_p,
        rail2_curve=dummy_c,
        rail2_pcurve=dummy_p,
        spine_curve=dummy_c,
        native_samples=np.empty((0,), dtype=np.float64),
        pos_bound=orig_pos,
        g1_bound=1.0e-12,
        g2_bound=None,
        min_jac_lb=0.2,
    )
    ok_q, err_msg = _convert_and_recertify_quartic_ribbon(td, _POLICY_G1, required=True)
    assert ok_q, err_msg
    # Strictly greater than orig_pos (summed, not max!)
    assert td.pos_bound > orig_pos


def test_coons_reparameterize_rejects_folded_or_inverted_patch() -> None:
    """Coons certification must preserve normal sign and reject folded / degenerate patches."""
    plane = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    # Folded bow-tie sides in UV so Jacobian vanishes/flips sign!
    south = ((LineCurve((0.0, 0.0), (1.0, 0.0)), 0.0, 1.0, False),)
    north = ((LineCurve((1.0, 1.0), (-1.0, 0.0)), 0.0, 1.0, False),)  # reversed!
    west = ((LineCurve((0.0, 0.0), (1.0, 1.0)), 0.0, 1.0, False),)
    east = ((LineCurve((1.0, 0.0), (-1.0, 1.0)), 0.0, 1.0, False),)
    res = _coons_reparameterize_4sided_face(
        plane, 1, (south, east, north, west), (None, None, None, None), _POLICY_G1
    )
    assert res is None


def test_thin_box_overlapping_ribbons_refused() -> None:
    """Opposite parallel edges on a thin box with 2R > width must be refused, never certified."""
    thin = _box_model((0.0, 0.0, 0.0), (1.0, 0.2, 1.0))
    g = thin.geometry
    # Select the two top edges running along x at y=0 and y=0.2 (z=1)
    top_x_edges: list[BRepEntityId] = []
    for e_i, (a, b) in enumerate(g.edge_vertices):
        pa = np.asarray(g.vertex_points[a], dtype=np.float64)
        pb = np.asarray(g.vertex_points[b], dtype=np.float64)
        if (
            abs(pa[2] - 1.0) < 1.0e-9
            and abs(pb[2] - 1.0) < 1.0e-9
            and abs(pa[0] - pb[0]) > 0.5
        ):
            top_x_edges.append(thin.edge_ids[e_i])
    assert len(top_x_edges) == 2
    res = brep_fillet(thin, tuple(top_x_edges), 0.15, approximation_policy=_POLICY_G1)
    assert res.status != "certified"


def test_analytic_sphere_refuses_unequal_radii_and_sets_honest_flags() -> None:
    """analytic_sphere must refuse unequal radii (no silent fallback) and report differentiable=False."""
    box = _box_model()
    corner_ids = _corner_edge_ids(box)
    unequal = brep_rolling_ball_blend(
        box,
        corner_ids,
        (0.12, 0.18, 0.22),
        corner_strategy="analytic_sphere",
        approximation_policy=_POLICY_G1,
    )
    assert unequal.status != "certified"

    equal = brep_rolling_ball_blend(
        box,
        corner_ids,
        0.2,
        corner_strategy="analytic_sphere",
        approximation_policy=_POLICY_G1,
    )
    assert equal.status == "certified", equal.reason
    assert equal.evidence is not None
    assert equal.source is None
    assert equal.evidence.differentiable_fixed_topology is False


def test_policy_max_degree_max_spans_and_g2_enforced() -> None:
    """Policy max_degree, max_spans, and required_continuity='G2' must all be enforced."""
    box = _box_model()
    e0 = (box.edge_ids[0],)
    low_deg = CertifiedApproximationPolicy(max_degree=1)
    assert brep_fillet(box, e0, 0.15, approximation_policy=low_deg).status != "certified"

    # Single-span budget on straight constant-R edge must keep ribbon within 1 span
    low_spans = CertifiedApproximationPolicy(max_spans=1)
    res_one_span = brep_fillet(box, e0, 0.15, approximation_policy=low_spans)
    assert res_one_span.status == "certified", res_one_span.reason
    assert res_one_span.model is not None
    rib_p = next(
        p
        for p, tag in zip(
            res_one_span.model.patches, res_one_span.model.physical_tags, strict=True
        )
        if tag.startswith("blend:") and isinstance(p, BSplineSurfacePatch)
    )
    u_brks = np.unique(
        np.asarray(rib_p.u_knots, dtype=np.float64)[
            rib_p.u_degree : rib_p.control_points.shape[0] + 1
        ]
    )
    v_brks = np.unique(
        np.asarray(rib_p.v_knots, dtype=np.float64)[
            rib_p.v_degree : rib_p.control_points.shape[1] + 1
        ]
    )
    assert u_brks.size - 1 <= 1 and v_brks.size - 1 <= 1

    # Single-span budget on a multi-span oscillating B-spline radius law must refuse!
    wavy_law = BlendRadiusLaw.bspline(
        3,
        (0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0),
        (0.10, 0.24, 0.09, 0.22, 0.12),
    )
    assert (
        brep_fillet(box, e0, radius_law=wavy_law, approximation_policy=low_spans).status
        != "certified"
    )

    g2_no_tol = CertifiedApproximationPolicy(
        required_continuity="G2", curvature_tolerance=None
    )
    assert (
        brep_fillet(
            box, e0, 0.15, profile="circular_g1", approximation_policy=g2_no_tol
        ).status
        != "certified"
    )


def test_valence_four_free_end_returns_clean_refusal() -> None:
    """Blending one apex edge of a 4-sided pyramid must return clean unsupported refusal (no KeyError)."""
    pyr, apex_edges = _pyramid_model()
    res = brep_fillet(pyr, (apex_edges[0],), 0.08, approximation_policy=_POLICY_G1)
    assert res.status == "unsupported"


def test_micro_scale_box_no_1e7_vertex_collapse() -> None:
    """Micro-scale box (1e-6) with R=1e-7 must not collapse vertices via scale-blind 1e-7 merging."""
    micro = _box_model((0.0, 0.0, 0.0), (1.0e-6, 1.0e-6, 1.0e-6))
    policy_micro = CertifiedApproximationPolicy(
        mode="certified_bounded",
        position_tolerance=1.0e-10,
        angular_tolerance=1.0e-3,
    )
    res = brep_fillet(
        micro, (micro.edge_ids[0],), 1.0e-7, approximation_policy=policy_micro
    )
    assert res.status == "certified", res.reason
    assert res.model is not None
    assert len(res.model.patches) == 7


def test_multi_closed_loop_and_non_periodic_law_refused() -> None:
    """Multi-closed-loop cylinder blend and non-periodic closed-loop law must both be refused."""
    cyl = brep_cylinder(
        1.0,
        2.0,
        base_center=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        coordinate_contract=_CONTRACT,
    )
    closed_edges = tuple(
        cyl.edge_ids[i] for i, (a, b) in enumerate(cyl.geometry.edge_vertices) if a == b
    )
    assert len(closed_edges) >= 2
    res_multi = brep_fillet(
        cyl, (closed_edges[0], closed_edges[-1]), 0.1, approximation_policy=_POLICY_G1
    )
    assert res_multi.status == "unsupported"

    res_non_per = brep_fillet(
        cyl,
        (closed_edges[0],),
        radius_law=BlendRadiusLaw.linear(0.05, 0.12),
        approximation_policy=_POLICY_G1,
    )
    assert res_non_per.status != "certified"


def test_brep_rolling_ball_blend_rejects_mixed_law_and_scalar_sequence() -> None:
    """Mixed (scalar, BlendRadiusLaw) sequences must raise TypeError, not drop the law."""
    box = _box_model()
    corner_ids = _corner_edge_ids(box)
    with pytest.raises(TypeError, match="real scalars"):
        brep_rolling_ball_blend(
            box,
            corner_ids,
            (0.1, BlendRadiusLaw.constant(0.1), 0.1),  # ty: ignore[invalid-argument-type]
            approximation_policy=_POLICY_G1,
        )


def test_variable_radius_chain_partition_and_sequence_rejection() -> None:
    """Variable radius laws partition continuously across tangent chains; sequence+propagate raises."""
    box = _box_model()
    law = BlendRadiusLaw.linear(0.05, 0.15)
    # Partition across 2 consecutive box edges sharing a vertex
    e0_idx = 0
    v_end = box.geometry.edge_vertices[e0_idx][1]
    e1_idx = next(
        i
        for i, (a, b) in enumerate(box.geometry.edge_vertices)
        if i != e0_idx and v_end in (a, b)
    )
    sub_laws = _partition_variable_law_across_chains(box, (e0_idx, e1_idx), law, math.pi)
    assert sub_laws is not None
    assert len(sub_laws) == 2
    # Match values continuously at the shared chain junction vertex!
    nv0, _ = box.geometry.edge_vertices[e1_idx]
    e1_shared_s = 0.0 if nv0 == v_end else 1.0
    e1_far_s = 1.0 - e1_shared_s
    v_at_junction_0 = float(sub_laws[0].evaluate(1.0))
    v_at_junction_1 = float(sub_laws[1].evaluate(e1_shared_s))
    assert v_at_junction_0 == pytest.approx(v_at_junction_1, abs=1.0e-12)
    assert float(sub_laws[0].evaluate(0.0)) == pytest.approx(0.05, abs=1.0e-12)
    assert float(sub_laws[1].evaluate(e1_far_s)) == pytest.approx(0.15, abs=1.0e-12)

    with pytest.raises(ValueError, match="propagate_tangent_chain"):
        brep_fillet(
            box,
            (box.edge_ids[e0_idx], box.edge_ids[e1_idx]),
            (0.1, 0.12),
            propagate_tangent_chain=True,
            approximation_policy=_POLICY_G1,
        )


# ---------------------------------------------------------------------------
# 3. _fillet.py contracts
# ---------------------------------------------------------------------------


def test_exact_fillet_accepts_real_scalars_and_rejects_bool_complex() -> None:
    """Exact analytic fillet accepts np.float32, np.int64, Fraction and rejects bool/complex."""
    # Exact analytic cylinder top-rim fillet supports np.float32, np.int64(1), and Fraction.
    cyl = brep_cylinder(3.0, 3.0, coordinate_contract=_CONTRACT)
    edge_faces: dict[int, set[int]] = {}
    for f_i, loops in enumerate(cyl.geometry.face_loops):
        for lp in loops:
            for ce in lp:
                edge_faces.setdefault(cyl.geometry.coedge_edges[ce], set()).add(f_i)
    pts_c = np.asarray(cyl.geometry.vertex_points, dtype=np.float64)
    top_rim_idx = next(
        i
        for i, (a, b) in enumerate(cyl.geometry.edge_vertices)
        if a == b and len(edge_faces.get(i, ())) == 2 and abs(pts_c[a, 2] - 3.0) < 1.0e-9
    )
    top_rim = (cyl.edge_ids[top_rim_idx],)
    for r_val in (np.float32(0.25), np.int64(1), Fraction(1, 4)):
        res = brep_fillet(cyl, top_rim, r_val)
        assert res.status == "certified", f"Failed for {type(r_val)}: {res.reason}"
    # Unit-axis box on the exact analytic path also accepts float32 and Fraction
    unit_box = _box_model((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    for r_val in (np.float32(0.125), Fraction(1, 8)):
        res_b = brep_fillet(unit_box, (unit_box.edge_ids[0],), r_val)
        assert res_b.status == "certified", (
            f"Box exact fillet failed for {type(r_val)}: {res_b.reason}"
        )
    for bad in (True, np.bool_(True), 1.0 + 0.0j):
        with pytest.raises(TypeError):
            brep_fillet(cyl, top_rim, bad)  # ty: ignore[invalid-argument-type]


def test_fillet_corner_strategy_parameter_range_and_validation() -> None:
    """Verify corner_strategy, include_parameter_range, and conflicting argument validation."""
    box = _box_model()
    e0 = (box.edge_ids[0],)

    # Non-default corner_strategy without policy raises ValueError (no silent exact-path ignore)
    with pytest.raises(ValueError, match="CertifiedApproximationPolicy"):
        brep_fillet(box, e0, 0.15, corner_strategy="setback_biquintic_g2")

    # Non-default corner_strategy with exact_only refuses cleanly
    exact_pol = CertifiedApproximationPolicy(mode="exact_only")
    res_exact = brep_fillet(
        box,
        e0,
        0.15,
        corner_strategy="setback_biquintic_g2",
        approximation_policy=exact_pol,
    )
    assert res_exact.status == "unsupported"

    # include_parameter_range=True on certified rolling-ball blends populates parameter_range
    res_pr = brep_fillet(
        box, e0, 0.15, include_parameter_range=True, approximation_policy=_POLICY_G1
    )
    assert res_pr.status == "certified", res_pr.reason
    assert res_pr.parameter_range is not None

    # Conflicting arguments rejected cleanly
    with pytest.raises(ValueError, match="either radius or radius_law"):
        brep_fillet(
            box,
            e0,
            0.15,
            radius_law=BlendRadiusLaw.constant(0.15),
            approximation_policy=_POLICY_G1,
        )
    with pytest.raises(ValueError, match="chamfer"):
        brep_fillet(
            box, e0, 0.15, profile="chamfer_two_distance", approximation_policy=_POLICY_G1
        )
    with pytest.raises(ValueError, match="second distinct setback"):
        brep_chamfer(
            box,
            e0,
            (0.15, 0.25),
            chamfer_angle=math.pi / 6.0,
            approximation_policy=_POLICY_G1,
        )
    with pytest.raises(TypeError, match="propagate_tangent_chain"):
        brep_fillet(
            box,
            e0,
            0.15,
            propagate_tangent_chain=1,  # ty: ignore[invalid-argument-type]
            approximation_policy=_POLICY_G1,
        )


# ---------------------------------------------------------------------------
# 4. _fillet_radius_map.py contracts
# ---------------------------------------------------------------------------


def test_variable_radius_end_plane_realize_primal_jit_and_ad() -> None:
    """End-plane trimmed variable-radius realize() must match reference, JIT cleanly, and match FD."""
    box = _box_model()
    law = BlendRadiusLaw.linear(0.08, 0.22)
    res = brep_fillet(
        box, (box.edge_ids[0],), radius_law=law, approximation_policy=_POLICY_G1
    )
    assert res.status == "certified", res.reason
    assert res.model is not None and res.source is not None

    compiled = res.source.compile()
    kernel = compiled.kernel
    assert isinstance(kernel, _FixedTopologyBRepKernel)
    st0 = compiled.state

    # Pure-JAX JIT realization (proves zero hidden host sync!)
    geom0 = jax.jit(lambda s: kernel.realize(s).parameter_geometry)(st0)
    for p_ref, p_real in zip(res.model.patches, geom0.patches, strict=True):
        if isinstance(p_real, _RealizedBSplineSurfacePatch) and isinstance(
            p_ref, BSplineSurfacePatch
        ):
            ctrl_diff = float(
                np.max(
                    np.abs(
                        np.asarray(p_real.control_points, dtype=np.float64)
                        - np.asarray(p_ref.control_points, dtype=np.float64)
                    )
                )
            )
            w_diff = float(
                np.max(
                    np.abs(
                        np.asarray(p_real.weights, dtype=np.float64)
                        - np.asarray(p_ref.weights, dtype=np.float64)
                    )
                )
            )
            assert ctrl_diff < 1.0e-10
            assert w_diff < 1.0e-10
            # End rows strictly on x=0 and x=2 end planes!
            assert (
                float(np.max(np.abs(np.asarray(p_real.control_points)[:, 0, 0])))
                < 1.0e-12
            )
            assert (
                float(np.max(np.abs(np.asarray(p_real.control_points)[:, -1, 0] - 2.0)))
                < 1.0e-12
            )

    # Check JVP and VJP match central FD AND d(x_end)/d(r0) == 0!
    train_idx = [i for i, spec in enumerate(st0.schema.specs) if spec.trainable]
    x0 = jnp.asarray([st0.values[i] for i in train_idx], dtype=jnp.float64)

    def end_x_and_obj(x: Array) -> tuple[Array, Array]:
        st = st0
        for j, idx in enumerate(train_idx):
            st = st.replace_at(idx, x[j])
        g = kernel.realize(st).parameter_geometry
        total = jnp.sum(g.vertex_points**2)
        end_x = jnp.asarray(0.0, dtype=jnp.float64)
        for p in g.patches:
            if isinstance(p, _RealizedBSplineSurfacePatch):
                total = total + jnp.sum(p.control_points**2) + jnp.sum(p.weights**2)
                end_x = jnp.mean(p.control_points[:, 0, 0])
        return total, end_x

    def obj_only(x: Array) -> Array:
        return end_x_and_obj(x)[0]

    def end_x_only(x: Array) -> Array:
        return end_x_and_obj(x)[1]

    g_fwd = np.asarray(jax.jacfwd(obj_only)(x0), dtype=np.float64)
    g_rev = np.asarray(jax.jacrev(obj_only)(x0), dtype=np.float64)
    dx_dr = np.asarray(jax.jacfwd(end_x_only)(x0), dtype=np.float64)
    assert float(np.max(np.abs(dx_dr))) < 1.0e-12
    eps = 1.0e-6
    g_fd = np.empty_like(g_fwd)
    for k_i in range(x0.shape[0]):
        delta = jnp.zeros_like(x0).at[k_i].set(eps)
        g_fd[k_i] = float((obj_only(x0 + delta) - obj_only(x0 - delta)) / (2.0 * eps))
    scale = np.maximum(1.0, np.abs(g_fd))
    assert float(np.max(np.abs(g_fwd - g_fd) / scale)) < 1.0e-5
    assert float(np.max(np.abs(g_rev - g_fd) / scale)) < 1.0e-5


def test_equal_radius_corner_smooth_ad_no_kink_and_jit() -> None:
    """Equal-radius setback corner must have smooth AD with zero kink (Left FD == Right FD == JVP == VJP)."""
    box = _box_model()
    corner_ids = _corner_edge_ids(box)
    res = brep_rolling_ball_blend(
        box,
        corner_ids,
        0.12,
        corner_strategy="setback_biquintic_g1",
        approximation_policy=_POLICY_G1,
    )
    assert res.status == "certified", res.reason
    assert res.source is not None
    compiled = res.source.compile()
    kernel = compiled.kernel
    assert isinstance(kernel, _FixedTopologyBRepKernel)
    st0 = compiled.state

    # Must trace under jax.jit cleanly (zero host sync!)
    _ = jax.jit(lambda s: kernel.realize(s).parameter_geometry)(st0)

    train_idx = [i for i, spec in enumerate(st0.schema.specs) if spec.trainable]
    x0 = jnp.asarray([st0.values[i] for i in train_idx], dtype=jnp.float64)

    def obj(x: Array) -> Array:
        st = st0
        for j, idx in enumerate(train_idx):
            st = st.replace_at(idx, x[j])
        g = kernel.realize(st).parameter_geometry
        total = jnp.sum(g.vertex_points**2)
        for p in g.patches:
            if isinstance(p, _RealizedBSplineSurfacePatch):
                total = total + jnp.sum(p.control_points**2)
        return total

    g_fwd = np.asarray(jax.jacfwd(obj)(x0), dtype=np.float64)
    g_rev = np.asarray(jax.jacrev(obj)(x0), dtype=np.float64)
    f0 = float(obj(x0))
    eps = 1.0e-6
    for k_i in range(x0.shape[0]):
        delta = jnp.zeros_like(x0).at[k_i].set(eps)
        fd_r = (float(obj(x0 + delta)) - f0) / eps
        fd_l = (f0 - float(obj(x0 - delta))) / eps
        fd_c = 0.5 * (fd_r + fd_l)
        scale = max(1.0, abs(fd_c))
        # Left and right derivatives agree closely (no kink!)
        assert abs(fd_r - fd_l) / scale < 1.0e-3
        assert abs(g_fwd[k_i] - fd_c) / scale < 1.0e-5
        assert abs(g_rev[k_i] - fd_c) / scale < 1.0e-5


def test_coons_curved_support_face_updates_watertight_with_ad() -> None:
    """Curved Coons support face must move with radius r, stay watertight, JIT cleanly, and match FD."""
    # Construct a watertight curved-top box whose NURBS top surface has knots extending beyond
    # [0, 1]^2 (e.g. [-0.25, 1.25]) so the blended face domain [0, 1]^2 lies strictly interior.
    kn_ext = np.asarray(
        (-0.25, -0.25, -0.25, -0.25, -0.25, 1.25, 1.25, 1.25, 1.25, 1.25),
        dtype=np.float64,
    )
    kn_lin = np.asarray((-0.25, -0.25, 1.25, 1.25), dtype=np.float64)
    # Exact degree-(1, 4) arch: z(u, v) = 4.0 + 1.6 * v^2 * (1 - v)^2 * (1 + 0.3 * u)
    # so dz/dv = 0 at v = 0, 1 while cross-slope varies along v (non-affine rail -> Coons!).
    ts5 = np.linspace(-0.25, 1.25, 5, dtype=np.float64)
    from phydrax.geometry.brep._rolling_ball import _bspline_basis_row

    m5 = np.stack([_bspline_basis_row(kn_ext, 4, 5, float(v)) for v in ts5], axis=0)
    y_vals = 3.0 * ts5
    bump = 1.6 * (ts5**2) * ((1.0 - ts5) ** 2)
    c_top = np.empty((2, 5, 3), dtype=np.float64)
    for i, (u_val, x_u) in enumerate(((-0.25, -0.5), (1.25, 2.5))):
        z_vals = 4.0 + bump * (1.0 + 0.3 * u_val)
        yz_ctrl = np.linalg.solve(m5, np.stack((y_vals, z_vals), axis=-1))
        c_top[i, :, 0] = x_u
        c_top[i, :, 1] = yz_ctrl[:, 0]
        c_top[i, :, 2] = yz_ctrl[:, 1]
    p_top = BSplineSurfacePatch(
        c_top, np.ones((2, 5), dtype=np.float64), kn_lin, kn_ext, 1, 4
    )

    # Extract exact edge curves on u in [0, 1] x v in [0, 1] via Greville interpolation
    ts_v = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    kn_v01 = np.asarray(
        (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64
    )
    mv01 = np.stack([_bspline_basis_row(kn_v01, 4, 5, float(v)) for v in ts_v], axis=0)
    w5 = np.ones((5,), dtype=np.float64)

    def eval_top_curve(u_const: float) -> BSplineCurve:
        pts = np.asarray(
            [
                np.asarray(
                    p_top.evaluate(jnp.asarray((u_const, float(v)), dtype=jnp.float64)),
                    dtype=np.float64,
                )
                for v in ts_v
            ],
            dtype=np.float64,
        )
        return BSplineCurve(np.linalg.solve(mv01, pts), w5, kn_v01, 4)

    c_right_top = eval_top_curve(1.0)
    c_left_top = eval_top_curve(0.0)
    builder = _Builder()
    vs8 = [
        builder.vertex(np.asarray(pt, dtype=np.float64))
        for pt in (
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (2.0, 3.0, 0.0),
            (0.0, 3.0, 0.0),
            (0.0, 0.0, 4.0),
            (2.0, 0.0, 4.0),
            (2.0, 3.0, 4.0),
            (0.0, 3.0, 4.0),
        )
    ]

    def lin_e(a: int, b: int) -> int:
        return builder.edge(
            LineCurve(builder.vertices[a], builder.vertices[b] - builder.vertices[a]),
            0.0,
            1.0,
            a,
            b,
        )

    e01 = lin_e(vs8[0], vs8[1])
    e12 = lin_e(vs8[1], vs8[2])
    e23 = lin_e(vs8[2], vs8[3])
    e30 = lin_e(vs8[3], vs8[0])
    e45 = lin_e(vs8[4], vs8[5])
    e56 = builder.edge(c_right_top, 0.0, 1.0, vs8[5], vs8[6])
    e67 = lin_e(vs8[6], vs8[7])
    e74 = builder.edge(
        BSplineCurve(
            np.asarray(c_left_top.control_points, dtype=np.float64)[::-1],
            w5,
            kn_v01,
            4,
        ),
        0.0,
        1.0,
        vs8[7],
        vs8[4],
    )
    e04 = lin_e(vs8[0], vs8[4])
    e15 = lin_e(vs8[1], vs8[5])
    e26 = lin_e(vs8[2], vs8[6])
    e37 = lin_e(vs8[3], vs8[7])

    def pl_pc(patch: PlanePatch, e_id: int) -> BSplineCurve | LineCurve:
        crv = builder.curves[builder.edge_curves[e_id]]
        o = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        if isinstance(crv, LineCurve):
            p0 = np.asarray(crv.origin, dtype=np.float64)
            d = np.asarray(crv.direction, dtype=np.float64)
            u0 = np.asarray((np.dot(p0 - o, e1), np.dot(p0 - o, e2)), dtype=np.float64)
            du = np.asarray((np.dot(d, e1), np.dot(d, e2)), dtype=np.float64)
            return LineCurve(u0, du)
        if isinstance(crv, BSplineCurve):
            cp = np.asarray(crv.control_points, dtype=np.float64)
            uv = np.stack(((cp - o[None, :]) @ e1, (cp - o[None, :]) @ e2), axis=-1)
            return BSplineCurve(
                uv,
                np.asarray(crv.weights, dtype=np.float64),
                np.asarray(crv.knots, dtype=np.float64),
                crv.degree,
            )
        raise TypeError("Unexpected curve type.")

    pl_bot = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0))
    pl_front = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    pl_back = PlanePatch((2.0, 3.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    pl_right = PlanePatch((2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    pl_left = PlanePatch((0.0, 3.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))

    # Top NURBS face on [0, 1]^2 (strictly interior to [-0.25, 1.25]^2!)
    builder.face(
        p_top,
        np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
        1,
        "top",
        [
            [
                builder.coedge(e45, 1, LineCurve((0.0, 0.0), (1.0, 0.0))),
                builder.coedge(e56, 1, LineCurve((1.0, 0.0), (0.0, 1.0))),
                builder.coedge(e67, 1, LineCurve((1.0, 1.0), (-1.0, 0.0))),
                builder.coedge(e74, 1, LineCurve((0.0, 1.0), (0.0, -1.0))),
            ]
        ],
    )
    for pl, tag, loop_spec in (
        (pl_bot, "bot", ((e01, -1), (e30, -1), (e23, -1), (e12, -1))),
        (pl_front, "front", ((e01, 1), (e15, 1), (e45, -1), (e04, -1))),
        (pl_back, "back", ((e23, 1), (e37, 1), (e67, -1), (e26, -1))),
        (pl_right, "right", ((e12, 1), (e26, 1), (e56, -1), (e15, -1))),
        (pl_left, "left", ((e30, 1), (e04, 1), (e74, -1), (e37, -1))),
    ):
        builder.face(
            pl,
            np.asarray(((-4.0, -4.0), (5.0, 5.0)), dtype=np.float64),
            1,
            tag,
            [[builder.coedge(eid, s, pl_pc(pl, eid)) for eid, s in loop_spec]],
        )

    pg, pp, pb, po, pt, ptr = builder.geometry(solid=True)
    gaps = _certify_edge_face_gap_bounds(
        pg,
        pp,
        parameter_bounds=pb,
        exact_unsupported=True,
        certified_degenerate_coedges=True,
    )
    pub_gaps = gaps if (gaps is not None and any(v > 0.0 for v in gaps)) else None
    pg, pp, pb, po, pt, ptr = builder.geometry(solid=True, edge_face_gap_bounds=pub_gaps)
    model = assemble_brep_model(
        pg,
        pp,
        pb,
        po,
        pt,
        coordinate_contract=_CONTRACT,
        source_id="curved-top-coons-box",
        trim_domains=ptr,
    )

    res = brep_fillet(
        model, (model.edge_ids[e56],), 0.12, approximation_policy=_POLICY_G1
    )
    assert res.status == "certified", res.reason
    assert res.model is not None and res.source is not None

    compiled = res.source.compile()
    kernel = compiled.kernel
    assert isinstance(kernel, _FixedTopologyBRepKernel)
    st0 = compiled.state
    g0 = jax.jit(lambda s: kernel.realize(s).parameter_geometry)(st0)

    # Identify the Coons top face (physical tag "top") and ribbon face ("blend:edge:...")!
    top_f = res.model.physical_tags.index("top")
    rib_f = next(
        i for i, tag in enumerate(res.model.physical_tags) if tag.startswith("blend:")
    )
    p_top_0 = g0.patches[top_f]
    assert isinstance(p_top_0, _RealizedBSplineSurfacePatch)
    ref_top = res.model.patches[top_f]
    assert isinstance(ref_top, BSplineSurfacePatch)
    assert (
        float(
            np.max(
                np.abs(
                    np.asarray(p_top_0.control_points, dtype=np.float64)
                    - np.asarray(ref_top.control_points, dtype=np.float64)
                )
            )
        )
        < 1.0e-11
    )

    # Perturb radius r -> r + 0.02: curved Coons top face MUST move AND stay watertight with ribbon!
    train_idx = [i for i, spec in enumerate(st0.schema.specs) if spec.trainable]
    assert len(train_idx) == 1
    st_pert = st0.replace_at(
        train_idx[0],
        jnp.asarray(float(st0.values[train_idx[0]]) + 0.02, dtype=jnp.float64),
    )
    g1 = kernel.realize(st_pert).parameter_geometry
    p_top_1 = g1.patches[top_f]
    p_rib_1 = g1.patches[rib_f]
    assert isinstance(p_top_1, _RealizedBSplineSurfacePatch)
    assert isinstance(p_rib_1, _RealizedBSplineSurfacePatch)
    top_motion = float(
        np.max(
            np.abs(
                np.asarray(p_top_1.control_points, dtype=np.float64)
                - np.asarray(p_top_0.control_points, dtype=np.float64)
            )
        )
    )
    assert top_motion > 1.0e-3, (
        "Curved Coons support face stayed frozen under radius motion!"
    )

    # Verify watertightness along the shared rail edge between Coons top face and ribbon at r + 0.02!
    orig_g = res.model.geometry
    shared_e = next(
        e_i
        for e_i in range(len(orig_g.edge_curves))
        if any(
            orig_g.coedge_edges[ce] == e_i for lp in orig_g.face_loops[top_f] for ce in lp
        )
        and any(
            orig_g.coedge_edges[ce] == e_i for lp in orig_g.face_loops[rib_f] for ce in lp
        )
    )
    ce_top = next(
        ce
        for lp in orig_g.face_loops[top_f]
        for ce in lp
        if orig_g.coedge_edges[ce] == shared_e
    )
    ce_rib = next(
        ce
        for lp in orig_g.face_loops[rib_f]
        for ce in lp
        if orig_g.coedge_edges[ce] == shared_e
    )
    t0_e, t1_e = (
        float(v) for v in np.asarray(g1.edge_ranges[shared_e], dtype=np.float64)
    )
    ts_chk = jnp.linspace(t0_e, t1_e, 11, dtype=jnp.float64)
    pts_top = jax.vmap(lambda t: p_top_1.evaluate(g1.pcurves[ce_top].evaluate(t)))(ts_chk)
    pts_rib = jax.vmap(lambda t: p_rib_1.evaluate(g1.pcurves[ce_rib].evaluate(t)))(ts_chk)
    assert float(jnp.max(jnp.linalg.norm(pts_top - pts_rib, axis=-1))) < 1.0e-10

    # Verify JVP and VJP of the Coons top face control points match central FD!
    r0_j = jnp.asarray(st0.values[train_idx[0]], dtype=jnp.float64)

    def top_obj(r_v: Array) -> Array:
        gg = kernel.realize(st0.replace_at(train_idx[0], r_v)).parameter_geometry
        pt_p = gg.patches[top_f]
        assert isinstance(pt_p, _RealizedBSplineSurfacePatch)
        return jnp.sum(pt_p.control_points**2)

    df_fwd = float(jax.jacfwd(top_obj)(r0_j))
    df_rev = float(jax.jacrev(top_obj)(r0_j))
    eps = 1.0e-6
    df_fd = float((top_obj(r0_j + eps) - top_obj(r0_j - eps)) / (2.0 * eps))
    assert abs(df_fd) > 1.0e-3
    assert abs(df_fwd - df_fd) / max(1.0, abs(df_fd)) < 1.0e-5
    assert abs(df_rev - df_fd) / max(1.0, abs(df_fd)) < 1.0e-5
