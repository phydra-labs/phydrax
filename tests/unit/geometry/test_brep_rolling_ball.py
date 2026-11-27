#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase 3B verification: certified Tier-2 rolling-ball fillets, variable-radius
blends, G2 quintic blends, curved chamfers, smooth G1 chains, blend-on-blend,
N-sided setback corners, curvature-limit refusal, and differentiable blend maps.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._meshcore import cad_mesh_solid, MeshcoreStatus
from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry._meshing_domain import MeshingDomain
from phydrax.geometry.brep._certified_approximation import (
    CertifiedApproximationPolicy,
)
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
from phydrax.geometry.brep._fillet import brep_chamfer, brep_fillet, BRepBlendResult
from phydrax.geometry.brep._measure import brep_mass_properties
from phydrax.geometry.brep._model import (
    _certify_edge_face_gap_bounds,
    BRepEntityId,
    BRepModel,
)
from phydrax.geometry.brep._patches import (
    BSplineCurve,
    BSplineSurfacePatch,
    CylinderPatch,
    LineCurve,
    PlanePatch,
)
from phydrax.geometry.brep._rolling_ball import (
    BlendProfileMode,
    BlendRadiusLaw,
    brep_corner_blend,
    brep_fillet_chain,
    CornerBlendStrategy,
    propagate_g1_edge_chain,
    trace_certified_blend_ribbon,
)
from phydrax.meshing.providers._native_cad_bundle import cad_geometry_bundle


_CONTRACT = SpatialCoordinateContract.si()

_POLICY = CertifiedApproximationPolicy(
    mode="certified_bounded",
    position_tolerance=1.0e-5,
    angular_tolerance=1.0e-3,
)

_G2_POLICY = CertifiedApproximationPolicy(
    mode="certified_bounded",
    position_tolerance=1.0e-5,
    angular_tolerance=1.0e-3,
    curvature_tolerance=1.0e-2,
    required_continuity="G2",
)

_WAVY_POLICY = CertifiedApproximationPolicy(
    mode="certified_bounded",
    position_tolerance=2.0e-5,
    angular_tolerance=1.0e-3,
)


def _box_model() -> BRepModel:
    return brep_box((0.0, 0.0, 0.0), (2.0, 3.0, 4.0), coordinate_contract=_CONTRACT)


def _corner_edge_ids(box: BRepModel, vertex_index: int = 7) -> tuple[BRepEntityId, ...]:
    return tuple(
        box.edge_ids[i]
        for i, (a, b) in enumerate(box.geometry.edge_vertices)
        if vertex_index in (a, b)
    )


def _pyramid_model() -> tuple[BRepModel, tuple[BRepEntityId, ...]]:
    """Build a watertight 4-sided square pyramid whose apex has valence 4."""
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
        source_id="square-pyramid",
        trim_domains=ptr,
    )
    return model, tuple(model.edge_ids[e] for e in e_apex)


def _smooth_nurbs_box(
    bump_top: float = 0.25, bump_right: float = 0.0
) -> tuple[BRepModel, BRepEntityId]:
    """Build a watertight solid with smooth cubic B-spline top (and optional right) face."""
    kn5 = np.asarray((0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    kn4 = np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    w5 = np.ones((5,), dtype=np.float64)
    w4 = np.ones((4,), dtype=np.float64)
    u4 = np.asarray((0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0), dtype=np.float64)
    v5 = np.asarray((0.0, 1.0 / 6.0, 0.5, 5.0 / 6.0, 1.0), dtype=np.float64)
    z_prof = np.asarray((4.0, 4.0, 4.0 + bump_top, 4.0, 4.0), dtype=np.float64)
    x_prof = np.asarray((2.0, 2.0, 2.0 + bump_right, 2.0, 2.0), dtype=np.float64)

    c_top = np.asarray(
        [[(2.0 * u4[i], 3.0 * v5[j], z_prof[j]) for j in range(5)] for i in range(4)],
        dtype=np.float64,
    )
    c_right = np.asarray(
        [
            [(x_prof[j], 3.0 * v5[i], v5[j] * z_prof[i]) for j in range(5)]
            for i in range(5)
        ],
        dtype=np.float64,
    )
    c_left = np.asarray(
        [
            [(0.0, 3.0 * (1.0 - v5[i]), u4[j] * z_prof[4 - i]) for j in range(4)]
            for i in range(5)
        ],
        dtype=np.float64,
    )
    p_top = BSplineSurfacePatch(c_top, np.ones((4, 5), dtype=np.float64), kn4, kn5, 3, 3)
    p_right = BSplineSurfacePatch(
        c_right, np.ones((5, 5), dtype=np.float64), kn5, kn5, 3, 3
    )
    p_left = BSplineSurfacePatch(
        c_left, np.ones((5, 4), dtype=np.float64), kn5, kn4, 3, 3
    )
    pl_front = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    pl_back = PlanePatch((2.0, 3.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    pl_bot = PlanePatch((0.0, 3.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0))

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
    e01 = builder.edge(
        BSplineCurve(
            np.stack(
                (
                    2.0 * u4,
                    np.zeros((4,), dtype=np.float64),
                    np.zeros((4,), dtype=np.float64),
                ),
                axis=-1,
            ),
            w4,
            kn4,
            3,
        ),
        0.0,
        1.0,
        vs8[0],
        vs8[1],
    )
    e12 = builder.edge(
        BSplineCurve(c_right[:, 0, :], w5, kn5, 3), 0.0, 1.0, vs8[1], vs8[2]
    )
    e23 = builder.edge(
        BSplineCurve(
            np.stack(
                (
                    2.0 * (1.0 - u4),
                    np.full((4,), 3.0, dtype=np.float64),
                    np.zeros((4,), dtype=np.float64),
                ),
                axis=-1,
            ),
            w4,
            kn4,
            3,
        ),
        0.0,
        1.0,
        vs8[2],
        vs8[3],
    )
    e30 = builder.edge(
        BSplineCurve(c_left[:, 0, :], w5, kn5, 3), 0.0, 1.0, vs8[3], vs8[0]
    )
    e45 = builder.edge(BSplineCurve(c_top[:, 0, :], w4, kn4, 3), 0.0, 1.0, vs8[4], vs8[5])
    e56 = builder.edge(
        BSplineCurve(c_top[-1, :, :], w5, kn5, 3), 0.0, 1.0, vs8[5], vs8[6]
    )
    e67 = builder.edge(
        BSplineCurve(c_top[::-1, -1, :], w4, kn4, 3), 0.0, 1.0, vs8[6], vs8[7]
    )
    e74 = builder.edge(
        BSplineCurve(c_top[0, ::-1, :], w5, kn5, 3), 0.0, 1.0, vs8[7], vs8[4]
    )
    e04 = builder.edge(
        BSplineCurve(c_left[-1, :, :], w4, kn4, 3), 0.0, 1.0, vs8[0], vs8[4]
    )
    e15 = builder.edge(
        BSplineCurve(c_right[0, :, :], w5, kn5, 3), 0.0, 1.0, vs8[1], vs8[5]
    )
    e26 = builder.edge(
        BSplineCurve(c_right[-1, :, :], w5, kn5, 3), 0.0, 1.0, vs8[2], vs8[6]
    )
    e37 = builder.edge(
        BSplineCurve(c_left[0, :, :], w4, kn4, 3), 0.0, 1.0, vs8[3], vs8[7]
    )

    def add_unit_face(
        patch: BSplineSurfacePatch,
        tag: str,
        bot_e: tuple[int, int],
        right_e: tuple[int, int],
        top_e: tuple[int, int],
        left_e: tuple[int, int],
    ) -> None:
        def pc(a: tuple[float, float], b_: tuple[float, float], s: int) -> LineCurve:
            p0, p1 = (a, b_) if s > 0 else (b_, a)
            return LineCurve(p0, (p1[0] - p0[0], p1[1] - p0[1]))

        builder.face(
            patch,
            np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
            1,
            tag,
            [
                [
                    builder.coedge(
                        bot_e[0], bot_e[1], pc((0.0, 0.0), (1.0, 0.0), bot_e[1])
                    ),
                    builder.coedge(
                        right_e[0], right_e[1], pc((1.0, 0.0), (1.0, 1.0), right_e[1])
                    ),
                    builder.coedge(
                        top_e[0], top_e[1], pc((1.0, 1.0), (0.0, 1.0), top_e[1])
                    ),
                    builder.coedge(
                        left_e[0], left_e[1], pc((0.0, 1.0), (0.0, 0.0), left_e[1])
                    ),
                ]
            ],
        )

    def plane_pc(patch: PlanePatch, eid: int) -> BSplineCurve:
        crv = builder.curves[builder.edge_curves[eid]]
        if not isinstance(crv, BSplineCurve):
            raise TypeError("Expected BSplineCurve edge.")
        c3 = np.asarray(crv.control_points, dtype=np.float64)
        o = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        c2 = np.stack(((c3 - o) @ e1, (c3 - o) @ e2), axis=-1)
        return BSplineCurve(
            c2,
            np.asarray(crv.weights, dtype=np.float64),
            np.asarray(crv.knots, dtype=np.float64),
            crv.degree,
        )

    if bump_right == 0.0:
        pl_r = PlanePatch((2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        builder.face(
            pl_r,
            np.asarray(((-0.1, -0.1), (3.1, 4.6)), dtype=np.float64),
            1,
            "right",
            [
                [
                    builder.coedge(e12, 1, plane_pc(pl_r, e12)),
                    builder.coedge(e26, 1, plane_pc(pl_r, e26)),
                    builder.coedge(e56, -1, plane_pc(pl_r, e56)),
                    builder.coedge(e15, -1, plane_pc(pl_r, e15)),
                ]
            ],
        )
    else:
        add_unit_face(p_right, "right", (e12, 1), (e26, 1), (e56, -1), (e15, -1))
    add_unit_face(p_top, "top", (e45, 1), (e56, 1), (e67, 1), (e74, 1))
    add_unit_face(p_left, "left", (e30, 1), (e04, 1), (e74, -1), (e37, -1))
    builder.face(
        pl_front,
        np.asarray(((-0.1, -0.1), (2.6, 4.5)), dtype=np.float64),
        1,
        "front",
        [
            [
                builder.coedge(e01, 1, plane_pc(pl_front, e01)),
                builder.coedge(e15, 1, plane_pc(pl_front, e15)),
                builder.coedge(e45, -1, plane_pc(pl_front, e45)),
                builder.coedge(e04, -1, plane_pc(pl_front, e04)),
            ]
        ],
    )
    builder.face(
        pl_back,
        np.asarray(((-0.6, -0.1), (2.1, 4.5)), dtype=np.float64),
        1,
        "back",
        [
            [
                builder.coedge(e23, 1, plane_pc(pl_back, e23)),
                builder.coedge(e37, 1, plane_pc(pl_back, e37)),
                builder.coedge(e67, -1, plane_pc(pl_back, e67)),
                builder.coedge(e26, -1, plane_pc(pl_back, e26)),
            ]
        ],
    )
    builder.face(
        pl_bot,
        np.asarray(((-0.1, -0.1), (2.5, 3.1)), dtype=np.float64),
        1,
        "bot",
        [
            [
                builder.coedge(e23, -1, plane_pc(pl_bot, e23)),
                builder.coedge(e12, -1, plane_pc(pl_bot, e12)),
                builder.coedge(e01, -1, plane_pc(pl_bot, e01)),
                builder.coedge(e30, -1, plane_pc(pl_bot, e30)),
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
        source_id="smooth-nurbs-box",
        trim_domains=ptr,
    )
    return model, model.edge_ids[e56]


def _assert_ad_matches_central_fd(
    result: BRepBlendResult, *, rtol: float = 1.0e-5
) -> None:
    """Verify both reverse-mode (VJP) and forward-mode (JVP) sensitivities match central FD."""
    assert result.status == "certified", result.reason
    assert result.sensitivity_status == "available", result.sensitivity_reason
    assert result.source is not None
    compiled = result.source.compile()
    kernel = compiled.kernel
    if not isinstance(kernel, _FixedTopologyBRepKernel):
        raise AssertionError("Expected _FixedTopologyBRepKernel.")
    st0 = compiled.state
    train_idx = [i for i, spec in enumerate(st0.schema.specs) if spec.trainable]
    assert train_idx, "Expected at least one trainable parameter."
    shapes = [np.asarray(st0.values[i]).shape for i in train_idx]
    sizes = [int(np.prod(sh)) if sh else 1 for sh in shapes]
    x0 = jnp.concatenate(
        [jnp.asarray(st0.values[i], dtype=jnp.float64).reshape((-1,)) for i in train_idx]
    )

    def objective(x: Array) -> Array:
        st = st0
        off = 0
        for idx, sh, sz in zip(train_idx, shapes, sizes, strict=True):
            val = x[off : off + sz].reshape(sh) if sh else x[off]
            st = st.replace_at(idx, val)
            off += sz
        geom = kernel.realize(st).parameter_geometry
        total = jnp.sum(geom.vertex_points**2)
        for patch in geom.patches:
            if isinstance(patch, (BSplineSurfacePatch, _RealizedBSplineSurfacePatch)):
                total = total + jnp.sum(patch.control_points**2)
        return total

    g_rev = np.asarray(jax.grad(objective)(x0), dtype=np.float64)
    g_fwd = np.asarray(jax.jacfwd(objective)(x0), dtype=np.float64)
    eps = 1.0e-6
    g_fd = np.zeros_like(g_rev)
    for k in range(x0.shape[0]):
        delta = jnp.zeros_like(x0).at[k].set(eps)
        g_fd[k] = float((objective(x0 + delta) - objective(x0 - delta)) / (2.0 * eps))
    scale = np.maximum(1.0, np.abs(g_fd))
    assert np.all(np.isfinite(g_rev)) and np.all(np.isfinite(g_fwd))
    assert float(np.max(np.abs(g_rev - g_fd) / scale)) < rtol
    assert float(np.max(np.abs(g_fwd - g_fd) / scale)) < rtol


# ---------------------------------------------------------------------------
# 1. Fail-closed Tier-1 / Tier-2 boundary & BlendRadiusLaw contract
# ---------------------------------------------------------------------------


def test_tier1_exact_analytic_path_unchanged_without_policy() -> None:
    box = _box_model()
    vert_idx = next(
        i
        for i, (a, b) in enumerate(box.geometry.edge_vertices)
        if abs(
            float(box.geometry.vertex_points[a][2])
            - float(box.geometry.vertex_points[b][2])
        )
        > 3.0
    )
    res = brep_fillet(box, (box.edge_ids[vert_idx],), 0.2)
    assert res.status == "certified", res.reason
    assert res.approximation_evidence is None
    assert res.model is not None
    assert any(isinstance(p, CylinderPatch) for p in res.model.patches)

    ch = brep_chamfer(box, (box.edge_ids[vert_idx],), (0.15, 0.25))
    assert ch.status == "certified", ch.reason
    assert ch.approximation_evidence is None
    assert ch.model is not None


def test_fail_closed_defaults_require_explicit_approximation_policy() -> None:
    box = _box_model()
    corner_ids = _corner_edge_ids(box)
    # 3-edge corner without policy refuses on Tier-1!
    res_corner = brep_fillet(box, corner_ids, 0.15)
    assert res_corner.status == "unsupported"
    assert res_corner.model is None

    # NURBS edge without policy refuses on Tier-1!
    nurbs_box, nurbs_edge = _smooth_nurbs_box(0.25, 0.0)
    res_nurbs = brep_fillet(nurbs_box, (nurbs_edge,), 0.2)
    assert res_nurbs.status == "unsupported"
    assert res_nurbs.model is None

    # Tier-2 options without approximation_policy raise explicit ValueError!
    law = BlendRadiusLaw.linear(0.15, 0.25)
    with pytest.raises(ValueError, match="CertifiedApproximationPolicy"):
        brep_fillet(box, (box.edge_ids[0],), radius_law=law)
    with pytest.raises(ValueError, match="CertifiedApproximationPolicy"):
        brep_fillet(box, (box.edge_ids[0],), 0.2, profile="quintic_g2")
    with pytest.raises(ValueError, match="CertifiedApproximationPolicy"):
        brep_fillet(box, (box.edge_ids[0],), 0.2, propagate_tangent_chain=True)
    with pytest.raises(ValueError, match="CertifiedApproximationPolicy"):
        brep_chamfer(box, (box.edge_ids[0],), (0.15, 0.15), chamfer_angle=math.pi / 6.0)

    # exact_only policy explicitly refuses Tier-2 requests with refusal evidence!
    exact_policy = CertifiedApproximationPolicy(mode="exact_only")
    refused = brep_fillet(
        box,
        (box.edge_ids[0],),
        0.2,
        profile="quintic_g2",
        approximation_policy=exact_policy,
    )
    assert refused.status == "unsupported"
    assert refused.model is None
    assert refused.approximation_evidence is not None
    assert refused.approximation_evidence.status == "refused"


def test_blend_radius_law_constructors_and_jax_differentiability() -> None:
    s_grid = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64)
    law_c = BlendRadiusLaw.constant(0.2)
    np.testing.assert_allclose(law_c.evaluate(s_grid), 0.2, atol=1.0e-14)

    law_l = BlendRadiusLaw.linear(0.1, 0.3)
    np.testing.assert_allclose(
        law_l.evaluate(s_grid), np.linspace(0.1, 0.3, 5, dtype=np.float64), atol=1.0e-14
    )

    law_h = BlendRadiusLaw.cubic_hermite(0.15, 0.25, 0.05, -0.05)
    assert math.isclose(float(law_h.evaluate(0.0)), 0.15, abs_tol=1.0e-14)
    assert math.isclose(float(law_h.evaluate(1.0)), 0.25, abs_tol=1.0e-14)

    knots = (0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0)
    ctrl0 = jnp.asarray((0.14, 0.24, 0.12, 0.22, 0.16), dtype=jnp.float64)

    def eval_mid(ctrl: Array) -> Array:
        return BlendRadiusLaw.bspline(3, knots, ctrl).evaluate(0.5)

    grad_mid = np.asarray(jax.grad(eval_mid)(ctrl0), dtype=np.float64)
    assert np.all(np.isfinite(grad_mid))
    assert math.isclose(float(np.sum(grad_mid)), 1.0, abs_tol=1.0e-12)


# ---------------------------------------------------------------------------
# 2. 3-edge equal/unequal setback corners, analytic_sphere & native meshing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "strategy",
    ("analytic_sphere", "setback_biquintic_g1", "setback_biquintic_g2"),
    ids=("analytic_sphere", "setback_g1", "setback_g2"),
)
def test_three_edge_equal_radius_box_corner(strategy: CornerBlendStrategy) -> None:
    box = _box_model()
    corner_ids = _corner_edge_ids(box)
    res = brep_corner_blend(
        box, corner_ids, 0.2, corner_strategy=strategy, approximation_policy=_POLICY
    )
    assert res.status == "certified", res.reason
    assert res.model is not None
    assert res.approximation_evidence is not None
    assert res.approximation_evidence.within_policy(_POLICY)
    dom = MeshingDomain.from_brep(res.model)
    expected_faces = 12 if strategy == "analytic_sphere" else 15
    assert len(dom.patches) == expected_faces
    mp = brep_mass_properties(res.model, relative_tolerance=1.0e-3)
    assert mp.status == ("certified",)
    vol = float(np.asarray(mp.volume, dtype=np.float64)[0])
    assert 23.85 < vol < 23.95


def test_three_edge_unequal_radius_setback_corner_and_native_meshing() -> None:
    box = _box_model()
    corner_ids = _corner_edge_ids(box)
    res = brep_corner_blend(
        box,
        corner_ids,
        (0.12, 0.18, 0.25),
        corner_strategy="setback_biquintic_g1",
        approximation_policy=_POLICY,
    )
    assert res.status == "certified", res.reason
    assert res.model is not None
    assert res.approximation_evidence is not None
    assert res.approximation_evidence.within_policy(_POLICY)

    mp = brep_mass_properties(res.model, relative_tolerance=1.0e-3)
    assert mp.status == ("certified",)
    vol = float(np.asarray(mp.volume, dtype=np.float64)[0])
    assert 23.80 < vol < 23.98

    dom = MeshingDomain.from_brep(res.model)
    assert len(dom.patches) == 15
    bundle = cad_geometry_bundle(dom)
    nf, nc = len(dom.patches), len(dom.curves)
    solid = cad_mesh_solid(
        bundle.model,
        np.full((nf,), 0.15, dtype=np.float64),
        np.full((nf,), 5.0e-3, dtype=np.float64),
        np.full((nc,), 5.0e-3, dtype=np.float64),
    )
    assert solid.status == MeshcoreStatus.OK
    assert solid.surface.status == MeshcoreStatus.OK
    assert solid.surface.triangles.shape[0] > 0
    assert solid.volume.tetrahedra.shape[0] > 0


def test_four_edge_unequal_radius_pyramid_apex_setback_corner() -> None:
    pyr, apex_edges = _pyramid_model()
    res = brep_corner_blend(
        pyr,
        apex_edges,
        (0.08, 0.11, 0.14, 0.10),
        corner_strategy="setback_biquintic_g1",
        approximation_policy=_POLICY,
    )
    assert res.status == "certified", res.reason
    assert res.model is not None
    assert res.approximation_evidence is not None
    assert res.approximation_evidence.within_policy(_POLICY)
    assert res.approximation_evidence.position_bound < 1.0e-6
    assert res.approximation_evidence.angular_bound < 1.0e-10
    dom = MeshingDomain.from_brep(res.model)
    # 5 source faces + 4 ribbons + 8 biquintic cap patches
    assert len(dom.patches) == 17


# ---------------------------------------------------------------------------
# 3. NURBS-to-plane, NURBS-to-NURBS (G1 & G2), wavy variable radius, chamfers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", ("circular_g1", "quintic_g2"))
def test_nurbs_to_plane_rolling_ball_fillet(profile: BlendProfileMode) -> None:
    model, edge_id = _smooth_nurbs_box(bump_top=0.25, bump_right=0.0)
    policy = _G2_POLICY if profile == "quintic_g2" else _POLICY
    res = brep_fillet(
        model, (edge_id,), 0.2, profile=profile, approximation_policy=policy
    )
    assert res.status == "certified", res.reason
    assert res.model is not None
    assert res.approximation_evidence is not None
    assert res.approximation_evidence.within_policy(policy)
    dom = MeshingDomain.from_brep(res.model)
    assert len(dom.patches) == 7


@pytest.mark.parametrize("profile", ("circular_g1", "quintic_g2"))
def test_nurbs_to_nurbs_rolling_ball_fillet(profile: BlendProfileMode) -> None:
    model, edge_id = _smooth_nurbs_box(bump_top=0.25, bump_right=0.20)
    policy = _G2_POLICY if profile == "quintic_g2" else _POLICY
    res = brep_fillet(
        model, (edge_id,), 0.2, profile=profile, approximation_policy=policy
    )
    assert res.status == "certified", res.reason
    assert res.model is not None
    assert res.approximation_evidence is not None
    assert res.approximation_evidence.within_policy(policy)
    dom = MeshingDomain.from_brep(res.model)
    assert len(dom.patches) == 7


def test_variable_radius_wavy_and_curved_chamfers_on_nurbs_edge() -> None:
    model, edge_id = _smooth_nurbs_box(bump_top=0.25, bump_right=0.20)
    law_hermite = BlendRadiusLaw.cubic_hermite(0.16, 0.22, 0.0, 0.0)
    r_var = brep_fillet(
        model, (edge_id,), radius_law=law_hermite, approximation_policy=_POLICY
    )
    assert r_var.status == "certified", r_var.reason
    assert r_var.model is not None and r_var.approximation_evidence is not None
    assert r_var.approximation_evidence.within_policy(_POLICY)
    assert len(MeshingDomain.from_brep(r_var.model).patches) == 7

    r_ch2 = brep_chamfer(model, (edge_id,), (0.15, 0.25), approximation_policy=_POLICY)
    assert r_ch2.status == "certified", r_ch2.reason
    assert r_ch2.model is not None and r_ch2.approximation_evidence is not None
    assert r_ch2.approximation_evidence.within_policy(_POLICY)

    r_cha = brep_chamfer(
        model,
        (edge_id,),
        (0.18, 0.18),
        chamfer_angle=math.pi / 6.0,
        approximation_policy=_POLICY,
    )
    assert r_cha.status == "certified", r_cha.reason
    assert r_cha.model is not None and r_cha.approximation_evidence is not None
    assert r_cha.approximation_evidence.within_policy(_POLICY)

    # Wavy B-spline radius law on a straight edge (exercises end-plane refitting when dR != 0)
    box = _box_model()
    law_bs = BlendRadiusLaw.bspline(
        3,
        (0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0),
        (0.14, 0.24, 0.12, 0.22, 0.16),
    )
    r_wavy = brep_fillet(
        box, (box.edge_ids[0],), radius_law=law_bs, approximation_policy=_WAVY_POLICY
    )
    assert r_wavy.status == "certified", r_wavy.reason
    assert r_wavy.model is not None and r_wavy.approximation_evidence is not None
    assert r_wavy.approximation_evidence.within_policy(_WAVY_POLICY)
    assert len(MeshingDomain.from_brep(r_wavy.model).patches) == 7


# ---------------------------------------------------------------------------
# 4. Smooth G1 tangent chain propagation & sequential blend-on-blend
# ---------------------------------------------------------------------------


def test_smooth_g1_chain_propagation_and_blend_on_blend() -> None:
    box = _box_model()
    vert_idx = next(
        i
        for i, (a, b) in enumerate(box.geometry.edge_vertices)
        if abs(
            float(box.geometry.vertex_points[a][2])
            - float(box.geometry.vertex_points[b][2])
        )
        > 3.0
    )
    first = brep_fillet(box, (box.edge_ids[vert_idx],), 0.2, approximation_policy=_POLICY)
    assert first.status == "certified" and first.model is not None

    # Find the curved blend arc edge on the top cap z = 4 and propagate its G1 chain!
    top_edges = [
        i
        for i, (a, b) in enumerate(first.model.geometry.edge_vertices)
        if abs(float(first.model.geometry.vertex_points[a][2]) - 4.0) < 1.0e-6
        and abs(float(first.model.geometry.vertex_points[b][2]) - 4.0) < 1.0e-6
    ]
    arc_edge = next(
        first.model.edge_ids[i]
        for i in top_edges
        if isinstance(
            first.model.geometry.curves[first.model.geometry.edge_curves[i]],
            BSplineCurve,
        )
    )
    chain = propagate_g1_edge_chain(first.model, (arc_edge,))
    assert len(chain) == 3

    second = brep_fillet_chain(
        first.model, (arc_edge,), 0.08, approximation_policy=_POLICY
    )
    assert second.status == "certified", second.reason
    assert second.model is not None
    assert second.approximation_evidence is not None
    assert second.approximation_evidence.within_policy(_POLICY)
    dom = MeshingDomain.from_brep(second.model)
    assert len(dom.patches) == 10


# ---------------------------------------------------------------------------
# 5. Curvature-limit refusal (R > R_cyl) with failure_s
# ---------------------------------------------------------------------------


def test_curvature_limit_refusal_reports_failure_s_and_rk_product() -> None:
    cyl = brep_cylinder(0.5, 2.0, coordinate_contract=_CONTRACT)
    top_edge = next(
        cyl.edge_ids[i]
        for i, (a, b) in enumerate(cyl.geometry.edge_vertices)
        if a == b and abs(float(cyl.geometry.vertex_points[a][2]) - 2.0) < 1.0e-6
    )
    e_idx = cyl.edge_ids.index(top_edge)
    f0, f1 = cyl.topology.edge_faces[e_idx]
    b0 = np.asarray(cyl.parameter_bounds[f0], dtype=np.float64)
    b1 = np.asarray(cyl.parameter_bounds[f1], dtype=np.float64)
    t0, t1 = (
        float(v) for v in np.asarray(cyl.geometry.edge_ranges[e_idx], dtype=np.float64)
    )
    e_crv = cyl.geometry.curves[cyl.geometry.edge_curves[e_idx]]

    ribbon = trace_certified_blend_ribbon(
        cyl.patches[f0],
        cyl.patches[f1],
        e_crv,
        (t0, t1),
        domain1=((float(b0[0, 0]), float(b0[0, 1])), (float(b0[1, 0]), float(b0[1, 1]))),
        domain2=((float(b1[0, 0]), float(b1[0, 1])), (float(b1[1, 0]), float(b1[1, 1]))),
        radius_law=BlendRadiusLaw.constant(0.6),
        sign1=-int(cyl.orientation[f0]),
        sign2=-int(cyl.orientation[f1]),
        approximation_policy=_POLICY,
    )
    assert ribbon.status == "curvature_violation"
    assert ribbon.surface is None
    assert ribbon.max_radius_curvature_product >= 0.99
    assert math.isfinite(ribbon.failure_s)

    solid_res = brep_fillet(cyl, (top_edge,), 0.6, approximation_policy=_POLICY)
    assert solid_res.status == "unresolved"
    assert solid_res.model is None
    assert solid_res.approximation_evidence is not None
    assert solid_res.approximation_evidence.status == "refused"
    assert "curvature_violation" in solid_res.reason


# ---------------------------------------------------------------------------
# 6. Differentiable RollingBallBlendParameterMap (JVP & VJP vs central FD)
# ---------------------------------------------------------------------------


def test_differentiable_rolling_ball_ad_constant_and_g2() -> None:
    box = _box_model()
    r_g1 = brep_fillet(box, (box.edge_ids[0],), 0.2, approximation_policy=_POLICY)
    _assert_ad_matches_central_fd(r_g1)

    r_g2 = brep_fillet(
        box,
        (box.edge_ids[0],),
        0.2,
        profile="quintic_g2",
        approximation_policy=_G2_POLICY,
    )
    _assert_ad_matches_central_fd(r_g2)


def test_differentiable_rolling_ball_ad_variable_bspline_and_chamfers() -> None:
    box = _box_model()
    law_bs = BlendRadiusLaw.bspline(
        3,
        (0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0),
        (0.14, 0.24, 0.12, 0.22, 0.16),
    )
    r_var = brep_fillet(
        box, (box.edge_ids[0],), radius_law=law_bs, approximation_policy=_WAVY_POLICY
    )
    _assert_ad_matches_central_fd(r_var)

    r_ch2 = brep_chamfer(
        box, (box.edge_ids[0],), (0.15, 0.25), approximation_policy=_POLICY
    )
    _assert_ad_matches_central_fd(r_ch2)

    r_cha = brep_chamfer(
        box,
        (box.edge_ids[0],),
        (0.18, 0.18),
        chamfer_angle=math.pi / 6.0,
        approximation_policy=_POLICY,
    )
    _assert_ad_matches_central_fd(r_cha)


def test_differentiable_rolling_ball_ad_unequal_setback_corner() -> None:
    box = _box_model()
    corner_ids = _corner_edge_ids(box)
    r_corner = brep_corner_blend(
        box,
        corner_ids,
        (0.12, 0.18, 0.25),
        corner_strategy="setback_biquintic_g1",
        approximation_policy=_POLICY,
    )
    _assert_ad_matches_central_fd(r_corner)
