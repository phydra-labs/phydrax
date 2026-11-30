#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Tests for exact NURBS conversion, certified CAD untrimming, and curved BRepSource area."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import get_args

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry import GeometryCapability
from phydrax.geometry.brep import (
    brep_box,
    brep_cone,
    brep_cylinder,
    brep_extrusion,
    brep_offset,
    brep_revolution,
    brep_sphere,
    brep_torus,
    BRepMeasureRefusal,
    BRepModel,
    BRepSource,
    BSplineCurve,
    BSplineSurfacePatch,
    CertifiedApproximationPolicy,
    CircleCurve,
    ConePatch,
    curve_to_nurbs,
    CylinderPatch,
    EllipseCurve,
    ExtrusionSurface,
    HyperbolaCurve,
    LineCurve,
    OffsetSurface,
    ParabolaCurve,
    PlanarProfile,
    PlanePatch,
    prepare_nurbs_quadrature,
    ProfileCurveUse,
    ProfileLoop,
    ProfilePlane,
    RevolutionSurface,
    RuledSurface,
    SpherePatch,
    surface_patch_to_nurbs,
    TorusPatch,
    untrim_brep_model,
    UntrimmedPatchAdjacency,
    UntrimPolicy,
    UntrimRegularizationPolicy,
    UntrimStatus,
)
from phydrax.geometry.brep._constructors import _Builder, assemble_brep_model
from phydrax.geometry.brep._patches import (
    AbstractCurve,
    ExactLineCurve,
    SurfaceIsoparametricCurve,
)
from phydrax.geometry.brep._placed import PlacedCurve, PlacedSurface


_SI = SpatialCoordinateContract.si()


def _sample_curve_error(
    source_curve: AbstractCurve,
    nurbs: BSplineCurve,
    t0: float,
    t1: float,
    /,
    *,
    num_samples: int = 17,
) -> float:
    ts = np.linspace(t0, t1, num_samples, dtype=np.float64)
    src_pts = np.asarray(
        source_curve.evaluate(jnp.asarray(ts, dtype=jnp.float64)),
        dtype=np.float64,
    )
    us = np.linspace(0.0, 1.0, 401, dtype=np.float64)
    nurbs_pts = np.asarray(
        nurbs.evaluate(jnp.asarray(us, dtype=jnp.float64)), dtype=np.float64
    )
    end_err = max(
        float(np.linalg.norm(src_pts[0] - nurbs_pts[0])),
        float(np.linalg.norm(src_pts[-1] - nurbs_pts[-1])),
    )
    # Orthogonal point-to-polyline projection onto dense NURBS curve segments
    seg_a = nurbs_pts[:-1]
    seg_vec = nurbs_pts[1:] - seg_a
    seg_len_sq = np.maximum(np.sum(seg_vec * seg_vec, axis=-1), 1.0e-30)
    rel = src_pts[:, None, :] - seg_a[None, :, :]
    proj = np.clip(
        np.sum(rel * seg_vec[None, :, :], axis=-1) / seg_len_sq[None, :], 0.0, 1.0
    )
    closest = seg_a[None, :, :] + proj[..., None] * seg_vec[None, :, :]
    dists = np.linalg.norm(src_pts[:, None, :] - closest, axis=-1)
    interior_err = float(np.max(np.min(dists, axis=1)))
    return max(end_err, interior_err)


def _make_unit_tetrahedron() -> BRepModel:
    builder = _Builder()
    p0 = (0.0, 0.0, 0.0)
    p1 = (1.0, 0.0, 0.0)
    p2 = (0.0, 1.0, 0.0)
    p3 = (0.0, 0.0, 1.0)
    v0 = builder.vertex(p0)
    v1 = builder.vertex(p1)
    v2 = builder.vertex(p2)
    v3 = builder.vertex(p3)
    e01 = builder.edge(ExactLineCurve(p0, p1), 0.0, 1.0, v0, v1)
    e12 = builder.edge(ExactLineCurve(p1, p2), 0.0, 1.0, v1, v2)
    e20 = builder.edge(ExactLineCurve(p2, p0), 0.0, 1.0, v2, v0)
    e03 = builder.edge(ExactLineCurve(p0, p3), 0.0, 1.0, v0, v3)
    e13 = builder.edge(ExactLineCurve(p1, p3), 0.0, 1.0, v1, v3)
    e23 = builder.edge(ExactLineCurve(p2, p3), 0.0, 1.0, v2, v3)
    unit_bounds = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)

    def add_tri_face(
        pa: tuple[float, float, float],
        pb: tuple[float, float, float],
        pc: tuple[float, float, float],
        coedges: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
        tag: str,
    ) -> None:
        u_axis = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        v_axis = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
        patch = PlanePatch(pa, u_axis, v_axis)
        uv_pairs = (
            ((0.0, 0.0), (1.0, 0.0)),
            ((1.0, 0.0), (0.0, 1.0)),
            ((0.0, 1.0), (0.0, 0.0)),
        )
        ces = [
            builder.coedge(
                e_id,
                sense,
                ExactLineCurve(uv_b, uv_a) if sense < 0 else ExactLineCurve(uv_a, uv_b),
            )
            for (e_id, sense), (uv_a, uv_b) in zip(coedges, uv_pairs, strict=True)
        ]
        builder.face(patch, unit_bounds, 1, tag, [ces])

    add_tri_face(p0, p2, p1, ((e20, -1), (e12, -1), (e01, -1)), "tet_bottom")
    add_tri_face(p0, p1, p3, ((e01, 1), (e13, 1), (e03, -1)), "tet_xz")
    add_tri_face(p0, p3, p2, ((e03, 1), (e23, -1), (e20, 1)), "tet_yz")
    add_tri_face(p1, p2, p3, ((e12, 1), (e23, 1), (e13, -1)), "tet_slant")
    geometry, patches, bounds, orientations, tags, _ = builder.geometry(solid=True)
    return assemble_brep_model(
        geometry,
        patches,
        bounds,
        orientations,
        tags,
        coordinate_contract=_SI,
        source_id="unit-tetrahedron",
    )


def _make_trimmed_curved_dome_triangle() -> BRepModel:
    """Quadratic paraboloid dome S(u,v) = (u, v, 0.25*(u^2 + v^2)) trimmed to u+v <= 1."""
    ctrl = np.zeros((3, 3, 3), dtype=np.float64)
    u_lin = (0.0, 0.5, 1.0)
    u_sq = (0.0, 0.0, 1.0)
    for i in range(3):
        for j in range(3):
            ctrl[i, j, 0] = u_lin[i]
            ctrl[i, j, 1] = u_lin[j]
            ctrl[i, j, 2] = 0.25 * (u_sq[i] + u_sq[j])
    kn2 = np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64)
    dome = BSplineSurfacePatch(ctrl, np.ones((3, 3), dtype=np.float64), kn2, kn2, 2, 2)
    c0 = BSplineCurve(
        np.asarray(
            ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.25)), dtype=np.float64
        ),
        np.ones(3, dtype=np.float64),
        kn2,
        2,
    )
    c1 = BSplineCurve(
        np.asarray(
            ((1.0, 0.0, 0.25), (0.5, 0.5, 0.0), (0.0, 1.0, 0.25)), dtype=np.float64
        ),
        np.ones(3, dtype=np.float64),
        kn2,
        2,
    )
    c2 = BSplineCurve(
        np.asarray(
            ((0.0, 1.0, 0.25), (0.0, 0.5, 0.0), (0.0, 0.0, 0.0)), dtype=np.float64
        ),
        np.ones(3, dtype=np.float64),
        kn2,
        2,
    )
    builder = _Builder()
    v0 = builder.vertex((0.0, 0.0, 0.0))
    v1 = builder.vertex((1.0, 0.0, 0.25))
    v2 = builder.vertex((0.0, 1.0, 0.25))
    e0 = builder.edge(c0, 0.0, 1.0, v0, v1)
    e1 = builder.edge(c1, 0.0, 1.0, v1, v2)
    e2 = builder.edge(c2, 0.0, 1.0, v2, v0)
    ce0 = builder.coedge(e0, 1, ExactLineCurve((0.0, 0.0), (1.0, 0.0)))
    ce1 = builder.coedge(e1, 1, ExactLineCurve((1.0, 0.0), (0.0, 1.0)))
    ce2 = builder.coedge(e2, 1, ExactLineCurve((0.0, 1.0), (0.0, 0.0)))
    builder.face(
        dome,
        np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
        1,
        "dome_triangle",
        [[ce0, ce1, ce2]],
    )
    geometry, patches, bounds, orientations, tags, _ = builder.geometry(solid=False)
    return assemble_brep_model(
        geometry,
        patches,
        bounds,
        orientations,
        tags,
        coordinate_contract=_SI,
        source_id="trimmed-curved-dome",
    )


def _curve_carrier_case(kind: str) -> tuple[AbstractCurve, tuple[float, float], bool]:
    if kind == "line":
        return LineCurve((1.0, 2.0, 3.0), (2.0, -1.0, 0.5)), (0.2, 1.4), True
    if kind == "exact_line":
        return ExactLineCurve((0.0, 1.0, 0.0), (3.0, 1.0, 2.0)), (0.0, 1.0), True
    if kind == "circle":
        return (
            CircleCurve((1.0, -2.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2.5),
            (0.0, 0.5 * math.pi),
            False,
        )
    if kind == "ellipse":
        return (
            EllipseCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 3.0, 1.5),
            (0.0, math.pi),
            False,
        )
    if kind == "parabola":
        return (
            ParabolaCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2.0),
            (-1.0, 2.0),
            True,
        )
    if kind == "hyperbola":
        return (
            HyperbolaCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2.0, 1.0),
            (-0.8, 1.1),
            False,
        )
    if kind == "bspline_subinterval":
        ctrl = np.asarray(
            ((0.0, 0.0, 0.0), (1.0, 2.0, 0.0), (2.0, 1.0, 1.0), (3.0, 0.0, 0.5)),
            dtype=np.float64,
        )
        return (
            BSplineCurve(
                ctrl,
                np.asarray((1.0, 1.5, 0.8, 1.0), dtype=np.float64),
                np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64),
                3,
            ),
            (0.25, 0.75),
            True,
        )
    if kind == "placed_circle":
        circle = CircleCurve((1.0, -2.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2.5)
        rot = np.asarray(
            ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64
        )
        shift = np.asarray((1.0, 2.0, 3.0), dtype=np.float64)
        return PlacedCurve(circle, rot, shift), (0.0, 0.5 * math.pi), False
    if kind == "iso_cylinder":
        cyl_patch = CylinderPatch(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 2.0
        )
        return SurfaceIsoparametricCurve(cyl_patch, 1, 1.25), (0.0, math.pi), False
    raise ValueError(f"Unknown curve carrier case {kind!r}.")


@pytest.mark.parametrize(
    "kind",
    [
        "line",
        "exact_line",
        "circle",
        "ellipse",
        "parabola",
        "hyperbola",
        "bspline_subinterval",
        "placed_circle",
        "iso_cylinder",
    ],
)
def test_curve_to_nurbs_exact_carrier(kind: str) -> None:
    curve, (t0, t1), same_param = _curve_carrier_case(kind)
    nurbs = curve_to_nurbs(curve, (t0, t1))
    ts = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    actual = np.asarray(
        nurbs.evaluate(jnp.asarray(ts, dtype=jnp.float64)), dtype=np.float64
    )
    if same_param:
        expected = np.asarray(
            curve.evaluate(jnp.asarray(t0 + (t1 - t0) * ts, dtype=jnp.float64)),
            dtype=np.float64,
        )
        assert float(np.max(np.linalg.norm(actual - expected, axis=-1))) < 1.0e-13
    else:
        assert _sample_curve_error(curve, nurbs, t0, t1, num_samples=17) < 2.0e-4
        if kind == "circle":
            radii = np.linalg.norm(actual - np.asarray((1.0, -2.0, 0.5)), axis=-1)
            assert float(np.max(np.abs(radii - 2.5))) < 1.0e-13
        elif kind == "ellipse":
            implicit = (actual[:, 0] / 3.0) ** 2 + (actual[:, 1] / 1.5) ** 2
            assert float(np.max(np.abs(implicit - 1.0))) < 1.0e-13
        elif kind == "hyperbola":
            implicit = (actual[:, 0] / 2.0) ** 2 - (actual[:, 1] / 1.0) ** 2
            assert float(np.max(np.abs(implicit - 1.0))) < 1.0e-13
        elif kind == "placed_circle":
            rot = np.asarray(
                ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64
            )
            expected_center = np.asarray((1.0, -2.0, 0.5)) @ rot.T + np.asarray(
                (1.0, 2.0, 3.0)
            )
            assert (
                float(
                    np.max(
                        np.abs(np.linalg.norm(actual - expected_center, axis=-1) - 2.5)
                    )
                )
                < 1.0e-13
            )
        elif kind == "iso_cylinder":
            assert float(np.max(np.abs(actual[:, 2] - 1.25))) < 1.0e-13
            assert (
                float(np.max(np.abs(np.hypot(actual[:, 0], actual[:, 1]) - 2.0)))
                < 1.0e-13
            )


@pytest.mark.strict_jax
def test_surface_isoparametric_curve_ruled_boundaries_and_narrow_bspline() -> None:
    c1 = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0)
    c2 = CircleCurve((0.0, 0.0, 2.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2.0)
    ruled = RuledSurface(c1, c2)
    ts = np.linspace(0.0, 1.0, 13, dtype=np.float64)
    for v_fixed, expected_r, expected_z in (
        (0.0, 1.0, 0.0),
        (0.5, 1.5, 1.0),
        (1.0, 2.0, 2.0),
    ):
        iso = SurfaceIsoparametricCurve(ruled, 1, v_fixed)
        nurbs = curve_to_nurbs(iso, (0.0, 0.5 * math.pi))
        pts = np.asarray(
            nurbs.evaluate(jnp.asarray(ts, dtype=jnp.float64)), dtype=np.float64
        )
        assert (
            float(np.max(np.abs(np.hypot(pts[:, 0], pts[:, 1]) - expected_r))) < 1.0e-13
        )
        assert float(np.max(np.abs(pts[:, 2] - expected_z))) < 1.0e-13

    # Narrow-domain BSplineSurfacePatch: zero padding & exact Fraction metadata preserved
    narrow_knots = np.asarray((0.0, 0.0, 1.0e-5, 1.0e-5), dtype=np.float64)
    narrow_ctrl = np.asarray(
        (
            ((0.0, 0.0, 0.0), (0.0, 1.0e-5, 0.5e-5)),
            ((1.0e-5, 0.0, 0.25e-5), (1.0e-5, 1.0e-5, 0.75e-5)),
        ),
        dtype=np.float64,
    )
    narrow_patch = BSplineSurfacePatch(
        narrow_ctrl, np.ones((2, 2), dtype=np.float64), narrow_knots, narrow_knots, 1, 1
    )
    iso_narrow = SurfaceIsoparametricCurve(narrow_patch, 1, 0.5e-5)
    n_narrow = curve_to_nurbs(iso_narrow, (0.0, 1.0e-5))
    assert n_narrow.exact_control_point_bank is not None
    assert n_narrow.exact_knot_bank is not None
    assert n_narrow.exact_weight_bank is not None
    pts_got = np.asarray(
        n_narrow.evaluate(jnp.asarray(ts, dtype=jnp.float64)), dtype=np.float64
    )
    pts_ref = np.asarray(
        iso_narrow.evaluate(jnp.asarray(1.0e-5 * ts, dtype=jnp.float64)), dtype=np.float64
    )
    assert float(np.max(np.linalg.norm(pts_got - pts_ref, axis=-1))) < 1.0e-18


def test_nurbs_conversion_normalize_domain_false() -> None:
    line = LineCurve((1.0, 2.0, 3.0), (2.0, -1.0, 0.5))
    n_line = curve_to_nurbs(line, (0.25, 1.75), normalize_domain=False)
    knots = np.asarray(n_line.knots, dtype=np.float64)
    assert float(knots[0]) == pytest.approx(0.25)
    assert float(knots[-1]) == pytest.approx(1.75)
    ts = jnp.asarray((0.25, 1.0, 1.75), dtype=jnp.float64)
    assert (
        float(jnp.max(jnp.linalg.norm(n_line.evaluate(ts) - line.evaluate(ts), axis=-1)))
        < 1.0e-13
    )

    plane = PlanePatch((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    (n_plane,) = surface_patch_to_nurbs(
        plane, ((0.5, -1.0), (2.5, 3.0)), normalize_domain=False
    )
    ku = np.asarray(n_plane.u_knots, dtype=np.float64)
    kv = np.asarray(n_plane.v_knots, dtype=np.float64)
    assert (float(ku[0]), float(ku[-1])) == pytest.approx((0.5, 2.5))
    assert (float(kv[0]), float(kv[-1])) == pytest.approx((-1.0, 3.0))
    probe = jnp.asarray((1.25, 0.75), dtype=jnp.float64)
    assert (
        float(jnp.linalg.norm(n_plane.evaluate(probe) - plane.evaluate(probe))) < 1.0e-13
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "kind",
    [
        "plane_orientation",
        "cylinder",
        "cone",
        "sphere",
        "torus",
        "extrusion",
        "revolution",
        "placed_plane",
        "offset_sphere",
    ],
)
def test_surface_patch_to_nurbs_exact_carrier(kind: str) -> None:
    if kind == "plane_orientation":
        plane = PlanePatch((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        (p_pos,) = surface_patch_to_nurbs(plane, ((0.0, 0.0), (2.0, 3.0)), orientation=1)
        (p_neg,) = surface_patch_to_nurbs(plane, ((0.0, 0.0), (2.0, 3.0)), orientation=-1)
        uv = jnp.asarray((0.5, 0.5), dtype=jnp.float64)
        du_pos = np.asarray(
            p_pos.evaluate(jnp.asarray((1.0, 0.5), dtype=jnp.float64))
            - p_pos.evaluate(jnp.asarray((0.0, 0.5), dtype=jnp.float64))
        )
        dv_pos = np.asarray(
            p_pos.evaluate(jnp.asarray((0.5, 1.0), dtype=jnp.float64))
            - p_pos.evaluate(jnp.asarray((0.5, 0.0), dtype=jnp.float64))
        )
        du_neg = np.asarray(
            p_neg.evaluate(jnp.asarray((1.0, 0.5), dtype=jnp.float64))
            - p_neg.evaluate(jnp.asarray((0.0, 0.5), dtype=jnp.float64))
        )
        dv_neg = np.asarray(
            p_neg.evaluate(jnp.asarray((0.5, 1.0), dtype=jnp.float64))
            - p_neg.evaluate(jnp.asarray((0.5, 0.0), dtype=jnp.float64))
        )
        assert float(np.cross(du_pos, dv_pos)[2]) > 0.0
        assert float(np.cross(du_neg, dv_neg)[2]) < 0.0
        assert np.allclose(np.asarray(p_pos.evaluate(uv)), np.asarray(p_neg.evaluate(uv)))
        return

    if kind == "cylinder":
        cyl = CylinderPatch(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.25
        )
        (n_cyl,) = surface_patch_to_nurbs(cyl, ((0.0, 0.0), (math.pi, 2.0)))
        pts = np.asarray(
            n_cyl.evaluate(jnp.asarray(((0.25, 0.5), (0.75, 0.25)), dtype=jnp.float64)),
            dtype=np.float64,
        )
        assert float(np.max(np.abs(np.hypot(pts[:, 0], pts[:, 1]) - 1.25))) < 1.0e-13
        return

    if kind == "cone":
        cone = ConePatch(
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            1.0,
            math.atan(0.5),
        )
        (n_cone,) = surface_patch_to_nurbs(cone, ((0.0, 0.0), (math.pi, 1.0)))
        pts = np.asarray(
            n_cone.evaluate(jnp.asarray(((0.5, 0.5),), dtype=jnp.float64)),
            dtype=np.float64,
        )
        assert (
            abs(float(np.hypot(pts[0, 0], pts[0, 1])) - (1.0 + 0.5 * float(pts[0, 2])))
            < 1.0e-12
        )
        return

    if kind == "sphere":
        sph = SpherePatch(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 2.0
        )
        (n_sph,) = surface_patch_to_nurbs(
            sph, ((0.0, -0.5 * math.pi), (math.pi, 0.5 * math.pi))
        )
        pts = np.asarray(
            n_sph.evaluate(jnp.asarray(((0.3, 0.4), (0.7, 0.6)), dtype=jnp.float64)),
            dtype=np.float64,
        )
        assert float(np.max(np.abs(np.linalg.norm(pts, axis=-1) - 2.0))) < 1.0e-13
        return

    if kind == "torus":
        tor = TorusPatch(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 3.0, 0.75
        )
        (n_tor,) = surface_patch_to_nurbs(tor, ((0.0, 0.0), (math.pi, math.pi)))
        pts = np.asarray(
            n_tor.evaluate(jnp.asarray(((0.3, 0.4),), dtype=jnp.float64)),
            dtype=np.float64,
        )
        rho = float(np.hypot(pts[0, 0], pts[0, 1]))
        assert abs(math.hypot(rho - 3.0, float(pts[0, 2])) - 0.75) < 1.0e-13
        return

    if kind == "extrusion":
        c_arc = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0)
        ext = ExtrusionSurface(c_arc, (0.0, 0.0, 2.0))
        (n_ext,) = surface_patch_to_nurbs(ext, ((0.0, 0.0), (0.5 * math.pi, 1.0)))
        pts = np.asarray(
            n_ext.evaluate(jnp.asarray(((0.5, 0.5),), dtype=jnp.float64)),
            dtype=np.float64,
        )
        assert abs(float(np.hypot(pts[0, 0], pts[0, 1])) - 1.0) < 1.0e-13
        assert abs(float(pts[0, 2]) - 1.0) < 1.0e-13
        return

    if kind == "revolution":
        prof = LineCurve((1.0, 0.0, 0.0), (0.0, 0.0, 2.0))
        rev = RevolutionSurface(prof, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        (n_rev,) = surface_patch_to_nurbs(rev, ((0.0, 0.0), (0.5 * math.pi, 1.0)))
        p_rev = np.asarray(
            n_rev.evaluate(jnp.asarray((0.5, 0.5), dtype=jnp.float64)), dtype=np.float64
        )
        assert abs(float(np.hypot(p_rev[0], p_rev[1])) - 1.0) < 1.0e-13
        assert abs(float(p_rev[2]) - 1.0) < 1.0e-13
        return

    if kind == "placed_plane":
        plane = PlanePatch((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        placed_s = PlacedSurface(
            plane, np.eye(3, dtype=np.float64), np.asarray((0.0, 0.0, 5.0))
        )
        (n_pl,) = surface_patch_to_nurbs(placed_s, ((0.0, 0.0), (1.0, 1.0)))
        assert (
            abs(float(n_pl.evaluate(jnp.asarray((0.5, 0.5), dtype=jnp.float64))[2]) - 5.0)
            < 1.0e-13
        )
        return

    if kind == "offset_sphere":
        sph = SpherePatch(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 2.0
        )
        off_sph = OffsetSurface(sph, 0.5)
        (n_off,) = surface_patch_to_nurbs(
            off_sph, ((0.0, -0.5 * math.pi), (math.pi, 0.5 * math.pi))
        )
        pts_off = np.asarray(
            n_off.evaluate(jnp.asarray(((0.4, 0.5),), dtype=jnp.float64)),
            dtype=np.float64,
        )
        assert abs(float(np.linalg.norm(pts_off[0])) - 2.5) < 1.0e-13
        return

    raise ValueError(f"Unknown surface carrier case {kind!r}.")


def test_ruled_surface_to_nurbs_compatible_and_incompatible_rails() -> None:
    # 1. Compatible trig rails (different radii including irrational sqrt(2) and offset centers)
    c_bot = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0)
    c_top = CircleCurve(
        (0.5, -0.25, 2.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), math.sqrt(2.0)
    )
    ruled_trig = RuledSurface(c_bot, c_top)
    for u0, u1 in ((0.0, 0.5 * math.pi), (0.15, 1.4)):
        (n_trig,) = surface_patch_to_nurbs(ruled_trig, ((u0, 0.0), (u1, 1.0)))
        for s_val in (0.1, 0.35, 0.5, 0.85):
            # Recover exact source angle u(s) from the bottom circle rail at t=0
            p_bot = np.asarray(
                n_trig.evaluate(jnp.asarray((s_val, 0.0), dtype=jnp.float64)),
                dtype=np.float64,
            )
            u_angle = math.atan2(float(p_bot[1]), float(p_bot[0]))
            if u_angle < u0 - 1.0e-9:
                u_angle += 2.0 * math.pi
            for t_val in (0.0, 0.3, 0.7, 1.0):
                got = np.asarray(
                    n_trig.evaluate(jnp.asarray((s_val, t_val), dtype=jnp.float64)),
                    dtype=np.float64,
                )
                ref = np.asarray(
                    ruled_trig.evaluate(jnp.asarray((u_angle, t_val), dtype=jnp.float64)),
                    dtype=np.float64,
                )
                assert float(np.linalg.norm(got - ref)) < 1.0e-12

    # 2. Compatible affine rails: rational BSplineCurve + LineCurve (exact same u(s))
    bs_ctrl = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 1.5, 0.0), (2.0, 0.0, 0.0)), dtype=np.float64
    )
    c_bs = BSplineCurve(
        bs_ctrl,
        np.asarray((1.0, 1.75, 1.0), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        2,
    )
    c_line = LineCurve((0.0, 0.5, 2.0), (2.0, 0.0, 0.5))
    ruled_aff = RuledSurface(c_bs, c_line)
    (n_aff,) = surface_patch_to_nurbs(ruled_aff, ((0.0, 0.0), (1.0, 1.0)))
    for s_val in (0.15, 0.5, 0.85):
        for t_val in (0.2, 0.65):
            got = np.asarray(
                n_aff.evaluate(jnp.asarray((s_val, t_val), dtype=jnp.float64)),
                dtype=np.float64,
            )
            ref = np.asarray(
                ruled_aff.evaluate(jnp.asarray((s_val, t_val), dtype=jnp.float64)),
                dtype=np.float64,
            )
            assert float(np.linalg.norm(got - ref)) < 1.0e-13

    # 3. Incompatible rail parameterizations MUST fail closed with NotImplementedError
    c_hyp = HyperbolaCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2.0, 1.0)
    for bad_ruled in (
        RuledSurface(c_bot, c_line),
        RuledSurface(c_hyp, c_bot),
        RuledSurface(c_hyp, c_line),
    ):
        with pytest.raises(
            NotImplementedError, match="incompatible rail parameterizations"
        ):
            surface_patch_to_nurbs(bad_ruled, ((0.0, 0.0), (0.5, 1.0)))


@pytest.mark.strict_jax
def test_surface_patch_to_nurbs_refuses_non_analytic_offset() -> None:
    curved_bs = BSplineSurfacePatch(
        np.asarray(
            (
                ((0.0, 0.0, 0.0), (0.0, 1.0, 0.2), (0.0, 2.0, 0.0)),
                ((1.0, 0.0, 0.2), (1.0, 1.0, 0.6), (1.0, 2.0, 0.2)),
                ((2.0, 0.0, 0.0), (2.0, 1.0, 0.2), (2.0, 2.0, 0.0)),
            ),
            dtype=np.float64,
        ),
        np.ones((3, 3), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        2,
        2,
    )
    with pytest.raises(NotImplementedError):
        surface_patch_to_nurbs(OffsetSurface(curved_bs, 0.1), ((0.0, 0.0), (1.0, 1.0)))


@pytest.mark.parametrize(
    ("name", "model_fn", "expected_area", "expected_volume"),
    [
        (
            "box",
            lambda: brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_SI),
            22.0,
            6.0,
        ),
        (
            "cylinder",
            lambda: brep_cylinder(1.0, 2.0, coordinate_contract=_SI),
            2.0 * math.pi * 1.0 * (1.0 + 2.0),
            math.pi * 1.0**2 * 2.0,
        ),
        (
            "cone_pointed",
            lambda: brep_cone(1.0, 0.0, 2.0, coordinate_contract=_SI),
            math.pi * 1.0 * math.hypot(1.0, 2.0) + math.pi * 1.0**2,
            math.pi * 1.0**2 * 2.0 / 3.0,
        ),
        (
            "cone_frustum",
            lambda: brep_cone(1.0, 0.5, 2.0, coordinate_contract=_SI),
            math.pi * 1.5 * math.hypot(0.5, 2.0) + math.pi * (1.0 + 0.25),
            math.pi * 2.0 * (1.0 + 0.5 + 0.25) / 3.0,
        ),
        (
            "sphere",
            lambda: brep_sphere(1.5, coordinate_contract=_SI),
            4.0 * math.pi * 1.5**2,
            (4.0 / 3.0) * math.pi * 1.5**3,
        ),
        (
            "torus",
            lambda: brep_torus(2.0, 0.5, coordinate_contract=_SI),
            4.0 * math.pi**2 * 2.0 * 0.5,
            2.0 * math.pi**2 * 2.0 * 0.5**2,
        ),
    ],
    ids=["box", "cylinder", "cone_pointed", "cone_frustum", "sphere", "torus"],
)
def test_untrim_standard_solids_watertight_and_exact(
    name: str,
    model_fn: Callable[[], BRepModel],
    expected_area: float,
    expected_volume: float,
) -> None:
    del name
    model = model_fn()
    atlas = untrim_brep_model(model)
    atlas_repeat = untrim_brep_model(model)
    assert atlas.atlas_id == atlas_repeat.atlas_id
    assert atlas.evidence.accepted
    assert atlas.evidence.watertight
    assert atlas.evidence.max_position_error == 0.0
    assert atlas.evidence.max_normal_angle_error == 0.0
    assert all(status == "exact" for status in atlas.evidence.statuses)

    realized = atlas.realize_patches()
    assert len(realized) == atlas.num_patches
    uv_probe = jnp.asarray((0.35, 0.65), dtype=jnp.float64)
    for orig, dyn in zip(atlas.patches, realized, strict=True):
        assert (
            float(jnp.linalg.norm(orig.evaluate(uv_probe) - dyn.evaluate(uv_probe)))
            < 1.0e-13
        )

    boundary_atlas = atlas.to_boundary_atlas()
    assert boundary_atlas.num_charts == atlas.num_patches
    assert all(trim is None for trim in boundary_atlas.trim_domains)

    quad = prepare_nurbs_quadrature(atlas, rule="gauss_legendre", order=8).evaluate(atlas)
    assert bool(quad.finite)
    assert abs(float(quad.surface_area) - expected_area) < 1.0e-7 * expected_area
    assert abs(float(quad.enclosed_volume) - expected_volume) < 1.0e-7 * expected_volume

    untrimmed_model = atlas.to_brep_model()
    assert len(untrimmed_model.patches) == atlas.num_patches
    assert bool(untrimmed_model.geometry.solid_shells)


def test_untrim_unit_tetrahedron_watertight_and_exact() -> None:
    tet = _make_unit_tetrahedron()
    atlas = untrim_brep_model(tet)
    assert atlas.evidence.accepted
    assert atlas.evidence.watertight
    assert all(status == "exact" for status in atlas.evidence.statuses)
    quad = prepare_nurbs_quadrature(atlas, rule="gauss_legendre", order=4).evaluate(atlas)
    assert bool(quad.finite)
    expected_area = 1.5 + 0.5 * math.sqrt(3.0)
    expected_volume = 1.0 / 6.0
    assert abs(float(quad.surface_area) - expected_area) < 1.0e-12
    assert abs(float(quad.enclosed_volume) - expected_volume) < 1.0e-12
    bm = atlas.to_brep_model()
    assert len(bm.patches) == atlas.num_patches
    assert bool(bm.geometry.solid_shells)


def test_untrim_multi_loop_plate_with_hole_and_triangular_prism() -> None:
    xy = ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    outer = ProfileLoop.polygon(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)))
    hole = ProfileLoop.polygon(((1.0, 1.0), (1.0, 3.0), (3.0, 3.0), (3.0, 1.0)))
    plate = brep_extrusion(
        PlanarProfile(xy, outer, (hole,)), (0.0, 0.0, 1.0), coordinate_contract=_SI
    )
    atlas_plate = untrim_brep_model(plate)
    assert atlas_plate.evidence.accepted
    assert atlas_plate.evidence.watertight
    q_plate = prepare_nurbs_quadrature(atlas_plate, order=4).evaluate(atlas_plate)
    assert abs(float(q_plate.enclosed_volume) - 12.0) < 1.0e-12
    assert abs(float(q_plate.surface_area) - 48.0) < 1.0e-12
    bm_plate = atlas_plate.to_brep_model()
    assert bool(bm_plate.geometry.solid_shells)

    tri = ProfileLoop.polygon(((0.0, 0.0), (2.0, 0.0), (0.0, 2.0)))
    prism = brep_extrusion(
        PlanarProfile(xy, tri), (0.0, 0.0, 3.0), coordinate_contract=_SI
    )
    atlas_prism = untrim_brep_model(prism)
    assert atlas_prism.evidence.accepted
    assert atlas_prism.evidence.watertight
    q_prism = prepare_nurbs_quadrature(atlas_prism, order=4).evaluate(atlas_prism)
    assert abs(float(q_prism.enclosed_volume) - 6.0) < 1.0e-12
    assert abs(float(q_prism.surface_area) - (16.0 + 6.0 * math.sqrt(2.0))) < 1.0e-12
    bm_prism = atlas_prism.to_brep_model()
    assert bool(bm_prism.geometry.solid_shells)


def test_untrim_plate_with_circular_hole_watertight() -> None:
    xy = ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    outer = ProfileLoop.polygon(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)))
    circ_hole = ProfileLoop.circle((2.0, 2.0), 0.75)
    plate = brep_extrusion(
        PlanarProfile(xy, outer, (circ_hole,)), (0.0, 0.0, 1.0), coordinate_contract=_SI
    )
    atlas = untrim_brep_model(plate)
    assert atlas.evidence.accepted
    assert atlas.evidence.watertight
    q = prepare_nurbs_quadrature(atlas, order=6).evaluate(atlas)
    expected_volume = (16.0 - math.pi * 0.75**2) * 1.0
    assert abs(float(q.enclosed_volume) - expected_volume) < 1.0e-8 * expected_volume
    bm = atlas.to_brep_model()
    assert bool(bm.geometry.solid_shells)


@pytest.mark.parametrize("regularization", ["tikhonov", "none"])
def test_untrim_trimmed_curved_coons_both_regularizations(
    regularization: UntrimRegularizationPolicy,
) -> None:
    dome = _make_trimmed_curved_dome_triangle()
    policy = UntrimPolicy(
        regularization=regularization,
        approximation=CertifiedApproximationPolicy(
            mode="certified_bounded",
            position_tolerance=1.0e-6,
            angular_tolerance=1.0e-4,
            max_spans=8,
        ),
    )
    atlas = untrim_brep_model(dome, policy=policy)
    assert atlas.evidence.accepted
    assert atlas.num_patches == 3
    assert all(status == "certified" for status in atlas.evidence.statuses)
    assert atlas.evidence.max_position_error <= 1.0e-6
    assert atlas.evidence.max_normal_angle_error <= 1.0e-4
    # Independent numerical area reference: integral_{u>=0, v>=0, u+v<=1} sqrt(1 + 0.25*(u^2 + v^2)) du dv
    nodes, weights = np.polynomial.legendre.leggauss(12)
    s_nodes = 0.5 * (nodes + 1.0)
    s_weights = 0.5 * weights
    ref_area = 0.0
    for ui, wu in zip(s_nodes, s_weights, strict=True):
        for vj, wv in zip(s_nodes, s_weights, strict=True):
            v_val = (1.0 - ui) * vj
            ref_area += float(
                wu * wv * (1.0 - ui) * math.sqrt(1.0 + 0.25 * (ui * ui + v_val * v_val))
            )
    quad = prepare_nurbs_quadrature(atlas, order=6).evaluate(atlas)
    assert bool(quad.finite)
    assert abs(float(quad.surface_area) - ref_area) < 1.0e-7 * ref_area


def test_untrim_refusal_preserves_diagnostics_and_selector_validation() -> None:
    cyl = brep_cylinder(1.0, 2.0, coordinate_contract=_SI)
    strict_cap = UntrimPolicy(max_patches_per_face=1)
    refused = untrim_brep_model(cyl, policy=strict_cap)
    assert not refused.evidence.accepted
    assert "refused" in refused.evidence.statuses
    assert any("max_patches_per_face" in reason for reason in refused.evidence.reasons)
    assert refused.evidence.position_error_bounds.shape == (refused.num_patches,)
    assert refused.evidence.normal_angle_bounds.shape == (refused.num_patches,)
    assert refused.evidence.jacobian_lower_bounds.shape == (refused.num_patches,)
    assert refused.evidence.collocation_condition_numbers.shape == (refused.num_patches,)

    assert get_args(UntrimStatus) == ("certified", "exact", "refused")
    assert get_args(UntrimRegularizationPolicy) == ("none", "tikhonov")

    with pytest.raises(ValueError):
        UntrimPolicy(regularization="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        UntrimmedPatchAdjacency(
            left_patch=True,
            left_side=0,
            right_patch=1,
            right_side=2,
            orientation_sign=1,
            shared_edge_index=0,
            dihedral_angle_rad=0.0,
        )
    line = LineCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    with pytest.raises(TypeError):
        curve_to_nurbs(line, (False, 1.0))
    with pytest.raises(TypeError):
        curve_to_nurbs(line, ("0.0", "1.0"))  # ty: ignore[invalid-argument-type]


def test_brep_source_curved_boundary_measure() -> None:
    cyl = brep_cylinder(1.0, 2.0, coordinate_contract=_SI)
    compiled_cyl = BRepSource(cyl, measure_relative_tolerance=1.0e-6).compile()
    assert GeometryCapability.BOUNDARY_MEASURE in compiled_cyl.kernel.capabilities
    area_cyl = float(compiled_cyl.kernel.boundary_measure(compiled_cyl.state))
    expected_cyl = 2.0 * math.pi * 1.0 * (1.0 + 2.0)
    assert abs(area_cyl - expected_cyl) <= 1.0e-6 * expected_cyl

    sph = brep_sphere(1.25, coordinate_contract=_SI)
    compiled_sph = BRepSource(sph, measure_relative_tolerance=1.0e-6).compile()
    assert GeometryCapability.BOUNDARY_MEASURE in compiled_sph.kernel.capabilities
    area_sph = float(compiled_sph.kernel.boundary_measure(compiled_sph.state))
    expected_sph = 4.0 * math.pi * 1.25**2
    assert abs(area_sph - expected_sph) <= 1.0e-6 * expected_sph


@pytest.mark.strict_jax
def test_brep_source_curved_offset_boundary_measure_refusal() -> None:
    ellipse = EllipseCurve((2.0, 0.0), (1.0, 0.0), (0.0, 1.0), 0.5, 0.25)
    profile = PlanarProfile(
        ProfilePlane(),
        ProfileLoop(
            ((2.5, 0.0),),
            (ProfileCurveUse(ellipse, 0.0, float(2.0 * math.pi)),),
        ),
    )
    rev_solid = brep_revolution(profile, (0.0, 0.0), (0.0, 1.0), coordinate_contract=_SI)
    offset_result = brep_offset(
        rev_solid, 0.2, source_id="elliptic-revolution-offset-refusal"
    )
    assert offset_result.model is not None
    compiled = BRepSource(
        offset_result.model, measure_relative_tolerance=1.0e-4
    ).compile()
    assert GeometryCapability.BOUNDARY_MEASURE not in compiled.kernel.capabilities
    with pytest.raises(BRepMeasureRefusal) as refusal:
        _ = compiled.kernel.boundary_measure(compiled.state)
    assert refusal.value.status == "unsupported"
