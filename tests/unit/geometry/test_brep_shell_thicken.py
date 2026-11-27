#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Unit tests for certified 3D B-Rep shelling and open-sheet thickening."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep._certified_approximation import (
    CertifiedApproximationPolicy,
)
from phydrax.geometry.brep._constructors import (
    _Builder,
    assemble_brep_model,
    brep_box,
    brep_cone,
    brep_cylinder,
    brep_extrusion,
    brep_planar_face,
    brep_sphere,
    PlanarProfile,
    ProfileLoop,
    ProfilePlane,
)
from phydrax.geometry.brep._measure import brep_mass_properties
from phydrax.geometry.brep._model import BRepEntityId, BRepModel
from phydrax.geometry.brep._patches import (
    BSplineCurve,
    BSplineSurfacePatch,
    CylinderPatch,
    LineCurve,
    PlanePatch,
    RevolutionSurface,
    SurfaceIsoparametricCurve,
)
from phydrax.geometry.brep._shell_thicken import (
    brep_shell,
    brep_thicken,
    BRepShellResult,
    BRepThickenResult,
    ShellDirection,
)


def _si() -> SpatialCoordinateContract:
    return SpatialCoordinateContract.si()


def _policy(
    *,
    position_tolerance: float = 1.0e-3,
    angular_tolerance: float = 2.0e-2,
    max_spans: int = 32,
    max_degree: int = 5,
) -> CertifiedApproximationPolicy:
    return CertifiedApproximationPolicy(
        mode="certified_bounded",
        position_tolerance=position_tolerance,
        angular_tolerance=angular_tolerance,
        required_continuity="G1",
        max_degree=max_degree,
        max_spans=max_spans,
        require_regularity_proof=True,
    )


def _box_face_by_normal(
    model: BRepModel, target_normal: tuple[float, float, float]
) -> BRepEntityId:
    target = np.asarray(target_normal, dtype=np.float64)
    orientations = np.asarray(model.orientation, dtype=np.float64)
    for idx, patch in enumerate(model.patches):
        if not isinstance(patch, PlanePatch):
            continue
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        normal = orientations[idx] * np.cross(e1, e2)
        normal = normal / float(np.linalg.norm(normal))
        if float(np.dot(normal, target)) > 1.0 - 1.0e-9:
            return model.face_ids[idx]
    raise AssertionError(f"Face with normal {target_normal} not found.")


def _cylinder_cap_faces(model: BRepModel) -> tuple[BRepEntityId, BRepEntityId]:
    """Return (bottom_cap_face_id, top_cap_face_id) for an axis-aligned cylinder."""
    caps: list[tuple[float, BRepEntityId]] = []
    for idx, patch in enumerate(model.patches):
        if not isinstance(patch, RevolutionSurface):
            continue
        b = np.asarray(model.parameter_bounds[idx], dtype=np.float64)
        witness = patch.exact_quadric_witness((float(b[0, 1]), float(b[1, 1])))
        if (
            witness is not None
            and witness.family == "plane"
            and witness.axial_origin_exact is not None
        ):
            caps.append((float(witness.axial_origin_exact), model.face_ids[idx]))
    caps.sort(key=lambda item: item[0])
    assert len(caps) == 2
    return caps[0][1], caps[1][1]


def _make_bspline_bump_sheet(
    amplitude: float = 0.08,
) -> BRepModel:
    """Create a smooth quadratic BSplineSurfacePatch open sheet on [0, 1] x [0, 1]."""
    u_k = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    v_k = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    ctrl = np.asarray(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5 * amplitude], [0.0, 1.0, 0.0]],
            [
                [0.5, 0.0, 0.5 * amplitude],
                [0.5, 0.5, amplitude],
                [0.5, 1.0, 0.5 * amplitude],
            ],
            [[1.0, 0.0, 0.0], [1.0, 0.5, 0.5 * amplitude], [1.0, 1.0, 0.0]],
        ],
        dtype=np.float64,
    )
    wts = np.ones((3, 3), dtype=np.float64)
    patch = BSplineSurfacePatch(ctrl, wts, u_k, v_k, 2, 2)

    builder = _Builder()
    v00 = builder.vertex(ctrl[0, 0])
    v10 = builder.vertex(ctrl[2, 0])
    v11 = builder.vertex(ctrl[2, 2])
    v01 = builder.vertex(ctrl[0, 2])
    e_s = builder.edge(
        BSplineCurve(ctrl[:, 0, :], np.ones(3), u_k, 2), 0.0, 1.0, v00, v10
    )
    e_e = builder.edge(
        BSplineCurve(ctrl[2, :, :], np.ones(3), v_k, 2), 0.0, 1.0, v10, v11
    )
    e_n = builder.edge(
        BSplineCurve(ctrl[:, 2, :], np.ones(3), u_k, 2), 0.0, 1.0, v01, v11
    )
    e_w = builder.edge(
        BSplineCurve(ctrl[0, :, :], np.ones(3), v_k, 2), 0.0, 1.0, v00, v01
    )
    pc_s = LineCurve((0.0, 0.0), (1.0, 0.0))
    pc_e = LineCurve((1.0, 0.0), (0.0, 1.0))
    pc_n = LineCurve((0.0, 1.0), (1.0, 0.0))
    pc_w = LineCurve((0.0, 0.0), (0.0, 1.0))
    builder.face(
        patch,
        np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
        1,
        "bump_sheet",
        [
            [
                builder.coedge(e_s, 1, pc_s),
                builder.coedge(e_e, 1, pc_e),
                builder.coedge(e_n, -1, pc_n),
                builder.coedge(e_w, -1, pc_w),
            ]
        ],
    )
    geom, patches, bounds, orients, tags, trims = builder.geometry(solid=False)
    return assemble_brep_model(
        geom,
        patches,
        bounds,
        orients,
        tags,
        coordinate_contract=_si(),
        source_id="test-bump-sheet",
        trim_domains=trims,
    )


def _make_partial_cylinder_sheet(radius: float, height: float, angle: float) -> BRepModel:
    """Create a partial CylinderPatch open sheet on u in [0, angle], z in [0, height]."""
    patch = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), radius
    )
    corners = np.asarray(
        patch.evaluate(
            jnp.asarray(
                ((0.0, 0.0), (angle, 0.0), (angle, height), (0.0, height)),
                dtype=jnp.float64,
            )
        ),
        dtype=np.float64,
    )
    p00 = (float(corners[0, 0]), float(corners[0, 1]), float(corners[0, 2]))
    p10 = (float(corners[1, 0]), float(corners[1, 1]), float(corners[1, 2]))
    p11 = (float(corners[2, 0]), float(corners[2, 1]), float(corners[2, 2]))
    p01 = (float(corners[3, 0]), float(corners[3, 1]), float(corners[3, 2]))

    builder = _Builder()
    v00 = builder.vertex(p00)
    v10 = builder.vertex(p10)
    v11 = builder.vertex(p11)
    v01 = builder.vertex(p01)
    e_bot = builder.edge(
        SurfaceIsoparametricCurve(patch, 1, 0.0, parameter_range=(0.0, angle)),
        0.0,
        angle,
        v00,
        v10,
    )
    e_right = builder.edge(
        SurfaceIsoparametricCurve(patch, 0, angle, parameter_range=(0.0, height)),
        0.0,
        height,
        v10,
        v11,
    )
    e_top = builder.edge(
        SurfaceIsoparametricCurve(patch, 1, height, parameter_range=(0.0, angle)),
        0.0,
        angle,
        v01,
        v11,
    )
    e_left = builder.edge(
        SurfaceIsoparametricCurve(patch, 0, 0.0, parameter_range=(0.0, height)),
        0.0,
        height,
        v00,
        v01,
    )
    pc_bot = LineCurve((0.0, 0.0), (1.0, 0.0))
    pc_right = LineCurve((angle, 0.0), (0.0, 1.0))
    pc_top = LineCurve((0.0, height), (1.0, 0.0))
    pc_left = LineCurve((0.0, 0.0), (0.0, 1.0))
    builder.face(
        patch,
        np.asarray(((0.0, 0.0), (angle, height)), dtype=np.float64),
        1,
        "cyl_sheet",
        [
            [
                builder.coedge(e_bot, 1, pc_bot),
                builder.coedge(e_right, 1, pc_right),
                builder.coedge(e_top, -1, pc_top),
                builder.coedge(e_left, -1, pc_left),
            ]
        ],
    )
    geom, patches, bounds, orients, tags, trims = builder.geometry(solid=False)
    return assemble_brep_model(
        geom,
        patches,
        bounds,
        orients,
        tags,
        coordinate_contract=_si(),
        source_id="test-cyl-sheet",
        trim_domains=trims,
    )


def _steiner_volume_numerical(
    patch: BSplineSurfacePatch, d_lo: float, d_hi: float, n_grid: int = 48
) -> float:
    """Independent midpoint-quadrature Steiner volume integral for test reference."""
    us = np.linspace(0.5 / n_grid, 1.0 - 0.5 / n_grid, n_grid, dtype=np.float64)
    vs = np.linspace(0.5 / n_grid, 1.0 - 0.5 / n_grid, n_grid, dtype=np.float64)
    du = 1.0 / n_grid
    dv = 1.0 / n_grid
    eps = 1.0e-5
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    shifts = (
        (0.0, 0.0),
        (eps, 0.0),
        (-eps, 0.0),
        (0.0, eps),
        (0.0, -eps),
        (eps, eps),
        (eps, -eps),
        (-eps, eps),
        (-eps, -eps),
    )
    grids = np.stack(
        [np.stack((uu + du_s, vv + dv_s), axis=-1) for du_s, dv_s in shifts], axis=0
    )
    vals = np.asarray(
        patch.evaluate(jnp.asarray(grids, dtype=jnp.float64)), dtype=np.float64
    )
    p0, pu_p, pu_m, pv_p, pv_m, puv_pp, puv_pm, puv_mp, puv_mm = vals
    su = (pu_p - pu_m) / (2.0 * eps)
    sv = (pv_p - pv_m) / (2.0 * eps)
    suu = (pu_p - 2.0 * p0 + pu_m) / (eps * eps)
    svv = (pv_p - 2.0 * p0 + pv_m) / (eps * eps)
    suv = (puv_pp - puv_pm - puv_mp + puv_mm) / (4.0 * eps * eps)
    j_vec = np.cross(su, sv)
    j_norm = np.linalg.norm(j_vec, axis=-1)
    n = j_vec / j_norm[..., None]
    e_ff = np.sum(su * su, axis=-1)
    f_ff = np.sum(su * sv, axis=-1)
    g_ff = np.sum(sv * sv, axis=-1)
    l_ff = np.sum(suu * n, axis=-1)
    m_ff = np.sum(suv * n, axis=-1)
    n_ff = np.sum(svv * n, axis=-1)
    h_mean = (e_ff * n_ff - 2.0 * f_ff * m_ff + g_ff * l_ff) / (2.0 * j_norm * j_norm)
    k_gauss = (l_ff * n_ff - m_ff * m_ff) / (j_norm * j_norm)
    da = j_norm * du * dv
    area = float(np.sum(da))
    m_int = float(np.sum(h_mean * da))
    k_int = float(np.sum(k_gauss * da))
    return (
        (d_hi - d_lo) * area
        - (d_hi * d_hi - d_lo * d_lo) * m_int
        + (d_hi**3 - d_lo**3) * k_int / 3.0
    )


# ---------------------------------------------------------------------------
# Box shelling tests


def test_brep_shell_box_open_top_exact_volume() -> None:
    w, d, h, t = 4.0, 3.0, 2.5, 0.25
    box = brep_box((0.0, 0.0, 0.0), (w, d, h), coordinate_contract=_si())
    top = _box_face_by_normal(box, (0.0, 0.0, 1.0))

    result = brep_shell(box, removed_faces=(top,), thickness=t)
    assert isinstance(result, BRepShellResult)
    assert result.status == "certified"
    assert result.model is not None
    assert result.association_graph is not None
    assert result.removed_faces == (top,)
    assert len(result.model.geometry.shell_faces) == 1

    measured = brep_mass_properties(result.model, relative_tolerance=1.0e-8)
    assert measured.status == ("certified",)
    assert measured.exact == (True,)
    expected = w * d * h - (w - 2.0 * t) * (d - 2.0 * t) * (h - t)
    lo, hi = (float(v) for v in measured.volume_enclosures[0])
    assert lo <= expected <= hi
    np.testing.assert_allclose(
        float(measured.volume[0]), expected, rtol=0.0, atol=1.0e-12
    )


def test_brep_shell_box_two_adjacent_and_two_opposite_removed_faces() -> None:
    w, d, h, t = 4.0, 3.0, 2.0, 0.25
    box = brep_box((0.0, 0.0, 0.0), (w, d, h), coordinate_contract=_si())
    top = _box_face_by_normal(box, (0.0, 0.0, 1.0))
    bottom = _box_face_by_normal(box, (0.0, 0.0, -1.0))
    right = _box_face_by_normal(box, (1.0, 0.0, 0.0))

    # 2 adjacent removed faces (corner cutout: top + right removed)
    res_adj = brep_shell(box, removed_faces=(top, right), thickness=t)
    assert res_adj.status == "certified"
    assert res_adj.model is not None
    mp_adj = brep_mass_properties(res_adj.model, relative_tolerance=1.0e-8)
    assert mp_adj.status == ("certified",)
    assert mp_adj.exact == (True,)
    expected_adj = w * d * h - (w - t) * (d - 2.0 * t) * (h - t)
    np.testing.assert_allclose(
        float(mp_adj.volume[0]), expected_adj, rtol=0.0, atol=1.0e-12
    )

    # 2 opposite removed faces (open-ended rectangular tube: top + bottom removed)
    res_opp = brep_shell(box, removed_faces=(top, bottom), thickness=t)
    assert res_opp.status == "certified"
    assert res_opp.model is not None
    mp_opp = brep_mass_properties(res_opp.model, relative_tolerance=1.0e-8)
    assert mp_opp.status == ("certified",)
    assert mp_opp.exact == (True,)
    expected_opp = w * d * h - (w - 2.0 * t) * (d - 2.0 * t) * h
    np.testing.assert_allclose(
        float(mp_opp.volume[0]), expected_opp, rtol=0.0, atol=1.0e-12
    )


def test_brep_shell_box_per_face_thickness_exact_volume() -> None:
    w, d, h = 4.0, 3.0, 2.5
    t_wall, t_floor = 0.25, 0.5
    box = brep_box((0.0, 0.0, 0.0), (w, d, h), coordinate_contract=_si())
    top = _box_face_by_normal(box, (0.0, 0.0, 1.0))
    bottom = _box_face_by_normal(box, (0.0, 0.0, -1.0))

    result = brep_shell(
        box,
        removed_faces=(top,),
        thickness=t_wall,
        per_face_thickness={bottom: t_floor},
    )
    assert result.status == "certified"
    assert result.model is not None
    mp = brep_mass_properties(result.model, relative_tolerance=1.0e-8)
    assert mp.status == ("certified",)
    assert mp.exact == (True,)
    expected = w * d * h - (w - 2.0 * t_wall) * (d - 2.0 * t_wall) * (h - t_floor)
    np.testing.assert_allclose(float(mp.volume[0]), expected, rtol=0.0, atol=1.0e-12)


def test_brep_shell_box_zero_removed_faces_hollow_cavity() -> None:
    w, d, h, t = 4.0, 3.0, 2.0, 0.25
    box = brep_box((0.0, 0.0, 0.0), (w, d, h), coordinate_contract=_si())

    result = brep_shell(box, removed_faces=(), thickness=t)
    assert result.status == "certified"
    assert result.model is not None
    assert len(result.model.geometry.shell_faces) == 2
    assert result.model.geometry.solid_shells == ((0, 1),)

    mp = brep_mass_properties(result.model, relative_tolerance=1.0e-8)
    assert mp.status == ("certified",)
    assert mp.exact == (True,)
    expected = w * d * h - (w - 2.0 * t) * (d - 2.0 * t) * (h - 2.0 * t)
    np.testing.assert_allclose(float(mp.volume[0]), expected, rtol=0.0, atol=1.0e-12)


def test_brep_shell_box_outward_round_corners_exact_minkowski_volume() -> None:
    w, d, h, t = 2.0, 3.0, 1.5, 0.25
    box = brep_box((0.0, 0.0, 0.0), (w, d, h), coordinate_contract=_si())
    top = _box_face_by_normal(box, (0.0, 0.0, 1.0))

    # Open-top outward rounded box:
    # 5 face prisms + 8 quarter-cylinders + 4 octant-spheres!
    res_open = brep_shell(
        box,
        removed_faces=(top,),
        thickness=t,
        corner_mode="round",
        direction="outward",
    )
    assert res_open.status == "certified"
    assert res_open.corner_mode == "round"
    assert res_open.model is not None
    assert res_open.association_graph is not None
    mp_open = brep_mass_properties(res_open.model, relative_tolerance=1.0e-5)
    assert mp_open.status == ("certified",)
    assert mp_open.exact == (True,)
    expected_open = (
        t * (w * d + 2.0 * w * h + 2.0 * d * h)
        + 0.5 * math.pi * t * t * (2.0 * h + w + d)
        + (2.0 / 3.0) * math.pi * (t**3)
    )
    np.testing.assert_allclose(float(mp_open.volume[0]), expected_open, rtol=1.0e-6)

    # Closed hollow outward rounded box (removed_faces=(), 2 shells):
    res_closed = brep_shell(
        box,
        removed_faces=(),
        thickness=t,
        corner_mode="round",
        direction="outward",
    )
    assert res_closed.status == "certified"
    assert res_closed.model is not None
    assert len(res_closed.model.geometry.shell_faces) == 2
    mp_closed = brep_mass_properties(res_closed.model, relative_tolerance=1.0e-5)
    assert mp_closed.status == ("certified",)
    assert mp_closed.exact == (True,)
    expected_closed = (
        t * (2.0 * w * d + 2.0 * w * h + 2.0 * d * h)
        + math.pi * t * t * (w + d + h)
        + (4.0 / 3.0) * math.pi * (t**3)
    )
    np.testing.assert_allclose(float(mp_closed.volume[0]), expected_closed, rtol=1.0e-6)


def test_brep_shell_concave_l_bracket_exact_volume() -> None:
    # L-bracket in XY: 4x4 square minus top-right 2x2 cutout -> area = 12, height = 2.
    l_loop = ProfileLoop.polygon(
        np.asarray(
            ((0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0)),
            dtype=np.float64,
        )
    )
    bracket = brep_extrusion(
        PlanarProfile(ProfilePlane((0.0, 0.0, 0.0)), l_loop),
        (0.0, 0.0, 2.0),
        coordinate_contract=_si(),
    )
    top = _box_face_by_normal(bracket, (0.0, 0.0, 1.0))
    t = 0.25
    result = brep_shell(bracket, removed_faces=(top,), thickness=t)
    assert result.status == "certified"
    assert result.model is not None
    mp = brep_mass_properties(result.model, relative_tolerance=1.0e-8)
    assert mp.status == ("certified",)
    assert mp.exact == (True,)
    # Inner L-profile vertices: (0.25,0.25),(3.75,0.25),(3.75,1.75),(1.75,1.75),(1.75,3.75),(0.25,3.75)
    # Area of inner L = 3.5*3.5 - 2.0*2.0 = 12.25 - 4.0 = 8.25, height = 2.0 - 0.25 = 1.75.
    expected = 12.0 * 2.0 - 8.25 * 1.75
    np.testing.assert_allclose(float(mp.volume[0]), expected, rtol=0.0, atol=1.0e-12)


# ---------------------------------------------------------------------------
# Axisymmetric (cylinder, cone, sphere) shelling tests


def test_brep_shell_cylinder_cup_pipe_and_closed_cavity() -> None:
    r, h, t = 2.0, 4.0, 0.4
    cyl = brep_cylinder(r, h, coordinate_contract=_si())
    bottom_cap, top_cap = _cylinder_cap_faces(cyl)

    # 1. Open cup (top face removed)
    res_cup = brep_shell(cyl, removed_faces=(top_cap,), thickness=t)
    assert res_cup.status == "certified"
    assert res_cup.model is not None
    mp_cup = brep_mass_properties(res_cup.model, relative_tolerance=1.0e-6)
    assert mp_cup.status == ("certified",)
    expected_cup = math.pi * (r * r * h - (r - t) ** 2 * (h - t))
    np.testing.assert_allclose(float(mp_cup.volume[0]), expected_cup, rtol=1.0e-6)

    # 2. Open pipe (both caps removed)
    res_pipe = brep_shell(cyl, removed_faces=(bottom_cap, top_cap), thickness=t)
    assert res_pipe.status == "certified"
    assert res_pipe.model is not None
    mp_pipe = brep_mass_properties(res_pipe.model, relative_tolerance=1.0e-6)
    assert mp_pipe.status == ("certified",)
    expected_pipe = math.pi * (r * r - (r - t) ** 2) * h
    np.testing.assert_allclose(float(mp_pipe.volume[0]), expected_pipe, rtol=1.0e-6)

    # 3. Closed hollow cylinder (removed_faces=(), 2 shells)
    res_hollow = brep_shell(cyl, removed_faces=(), thickness=t)
    assert res_hollow.status == "certified"
    assert res_hollow.model is not None
    assert len(res_hollow.model.geometry.shell_faces) == 2
    mp_hollow = brep_mass_properties(res_hollow.model, relative_tolerance=1.0e-6)
    assert mp_hollow.status == ("certified",)
    expected_hollow = math.pi * (r * r * h - (r - t) ** 2 * (h - 2.0 * t))
    np.testing.assert_allclose(float(mp_hollow.volume[0]), expected_hollow, rtol=1.0e-6)


def test_brep_shell_cone_and_sphere() -> None:
    cone = brep_cone(2.0, 1.0, 3.0, coordinate_contract=_si())
    bottom_cap, top_cap = _cylinder_cap_faces(cone)
    res_cone = brep_shell(cone, removed_faces=(bottom_cap, top_cap), thickness=0.2)
    assert res_cone.status == "certified"
    assert res_cone.model is not None
    mp_cone = brep_mass_properties(res_cone.model, relative_tolerance=1.0e-5)
    assert mp_cone.status == ("certified",)
    assert float(mp_cone.volume[0]) > 0.0

    sphere = brep_sphere(2.0, coordinate_contract=_si())
    res_sphere = brep_shell(sphere, removed_faces=(), thickness=0.5)
    assert res_sphere.status == "certified"
    assert res_sphere.model is not None
    assert len(res_sphere.model.geometry.shell_faces) == 2


# ---------------------------------------------------------------------------
# Shell refusal & fail-closed tests


def test_brep_shell_over_thickness_and_non_positive_refusal() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 4.0, 6.0), coordinate_contract=_si())
    top = _box_face_by_normal(box, (0.0, 0.0, 1.0))

    # Opposite walls collide at t == min_dim / 2 = 1.0 and beyond (1.25)
    for bad_t in (1.0, 1.25):
        refused = brep_shell(box, removed_faces=(top,), thickness=bad_t)
        assert refused.status == "unresolved"
        assert refused.model is None
        assert refused.reason

    # Non-positive thickness fails closed cleanly
    non_pos = brep_shell(box, removed_faces=(top,), thickness=0.0)
    assert non_pos.status == "unresolved"
    assert non_pos.model is None

    # Cylinder radial collapse fails closed cleanly
    cyl = brep_cylinder(1.0, 3.0, coordinate_contract=_si())
    _, top_cap = _cylinder_cap_faces(cyl)
    cyl_refused = brep_shell(cyl, removed_faces=(top_cap,), thickness=1.0)
    assert cyl_refused.status == "unresolved"
    assert cyl_refused.model is None


# ---------------------------------------------------------------------------
# Open-sheet thickening tests


@pytest.mark.parametrize("direction", ("outward", "inward", "symmetric"))
def test_brep_thicken_planar_polygon_with_hole_all_directions(
    direction: ShellDirection,
) -> None:
    profile = PlanarProfile(
        ProfilePlane((0.0, 0.0, 1.0)),
        ProfileLoop.polygon(
            np.asarray(((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)), dtype=np.float64)
        ),
        holes=(
            ProfileLoop.polygon(
                np.asarray(
                    ((1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)), dtype=np.float64
                )
            ),
        ),
    )
    sheet = brep_planar_face(profile, coordinate_contract=_si())
    t = 0.5
    result = brep_thicken(sheet, t, direction=direction)
    assert isinstance(result, BRepThickenResult)
    assert result.status == "certified"
    assert result.direction == direction
    assert result.model is not None
    assert result.association_graph is not None

    mp = brep_mass_properties(result.model, relative_tolerance=1.0e-8)
    assert mp.status == ("certified",)
    assert mp.exact == (True,)
    expected_vol = (4.0 * 3.0 - 1.0 * 1.0) * t
    np.testing.assert_allclose(float(mp.volume[0]), expected_vol, rtol=0.0, atol=1.0e-12)

    z_coords = np.asarray(result.model.geometry.vertex_points, dtype=np.float64)[:, 2]
    if direction == "outward":
        np.testing.assert_allclose((z_coords.min(), z_coords.max()), (1.0, 1.5))
    elif direction == "inward":
        np.testing.assert_allclose((z_coords.min(), z_coords.max()), (0.5, 1.0))
    else:
        np.testing.assert_allclose((z_coords.min(), z_coords.max()), (0.75, 1.25))


def test_brep_thicken_cylindrical_sheet_exact_volume_and_cusp_refusal() -> None:
    r, h, angle = 2.0, 3.0, 0.5 * math.pi
    sheet = _make_partial_cylinder_sheet(r, h, angle)

    res_out = brep_thicken(sheet, 0.5, direction="outward")
    assert res_out.status == "certified"
    assert res_out.model is not None
    mp_out = brep_mass_properties(res_out.model, relative_tolerance=1.0e-6)
    assert mp_out.status == ("certified",)
    expected_out = 0.5 * angle * ((r + 0.5) ** 2 - r**2) * h
    np.testing.assert_allclose(float(mp_out.volume[0]), expected_out, rtol=1.0e-6)

    res_sym = brep_thicken(sheet, 0.4, direction="symmetric")
    assert res_sym.status == "certified"
    assert res_sym.model is not None
    mp_sym = brep_mass_properties(res_sym.model, relative_tolerance=1.0e-6)
    assert mp_sym.status == ("certified",)
    expected_sym = 0.5 * angle * ((r + 0.2) ** 2 - (r - 0.2) ** 2) * h
    np.testing.assert_allclose(float(mp_sym.volume[0]), expected_sym, rtol=1.0e-6)

    # Inward thickness >= R must fail closed with unresolved status!
    refused = brep_thicken(sheet, 2.0, direction="inward")
    assert refused.status == "unresolved"
    assert refused.model is None


def test_brep_thicken_curved_bspline_sheet_certified_and_policy_gated() -> None:
    sheet = _make_bspline_bump_sheet(amplitude=0.08)
    patch = sheet.patches[0]
    assert isinstance(patch, BSplineSurfacePatch)

    # 1. Missing policy or exact_only mode refuses curved B-spline approximation.
    no_pol = brep_thicken(sheet, 0.1)
    assert no_pol.status == "unsupported"
    assert no_pol.model is None

    exact_only = brep_thicken(
        sheet,
        0.1,
        approximation_policy=CertifiedApproximationPolicy(mode="exact_only"),
    )
    assert exact_only.status == "unsupported"
    assert exact_only.evidence is not None
    assert exact_only.evidence.status == "refused"

    # 2. Certified-bounded thickening certifies regularity + position/angular bounds + exact volume!
    policy = _policy(position_tolerance=1.0e-3, angular_tolerance=2.0e-2)
    t = 0.12
    res = brep_thicken(sheet, t, direction="outward", approximation_policy=policy)
    assert res.status == "certified", res.reason
    assert res.model is not None
    assert res.evidence is not None
    assert res.evidence.status == "certified"
    assert res.evidence.regularity_certified
    assert res.evidence.non_self_intersection_certified
    assert res.evidence.minimum_jacobian_lower_bound > 0.0
    assert res.evidence.within_policy(policy)
    assert res.association_graph is not None

    mp = brep_mass_properties(res.model, relative_tolerance=1.0e-6)
    assert mp.status == ("certified",)
    assert mp.exact == (True,)
    ref_vol = _steiner_volume_numerical(patch, 0.0, t)
    np.testing.assert_allclose(float(mp.volume[0]), ref_vol, rtol=2.0e-3)

    # 3. Excessive thickness crossing focal surface (|d| * kappa_max >= 1) fails closed!
    # For z = 0.08 * (u(1-u) + v(1-v)), apex curvature is kappa_max = 0.16 (focal radius 6.25).
    # Thickness 8.0 strictly violates |d| * kappa_max < 1!
    cusp = brep_thicken(sheet, 8.0, direction="outward", approximation_policy=policy)
    assert cusp.status == "unresolved"
    assert cusp.model is None
    assert cusp.evidence is not None
    assert not cusp.evidence.regularity_certified


def test_shell_thicken_selector_and_pytree_contracts() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_si())
    with pytest.raises(ValueError, match="corner_mode"):
        brep_shell(box, thickness=0.2, corner_mode="chamfer")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="direction"):
        brep_shell(box, thickness=0.2, direction="sideways")  # ty: ignore[invalid-argument-type]

    # Closed solid passed to brep_thicken returns unsupported cleanly
    thicken_solid = brep_thicken(box, 0.2)
    assert thicken_solid.status == "unsupported"
    assert thicken_solid.model is None

    # Open sheet passed to brep_shell returns unsupported cleanly
    sheet = brep_planar_face(
        PlanarProfile(
            ProfilePlane(),
            ProfileLoop.polygon(
                np.asarray(((0, 0), (2, 0), (2, 2), (0, 2)), dtype=np.float64)
            ),
        ),
        coordinate_contract=_si(),
    )
    shell_sheet = brep_shell(sheet, thickness=0.2)
    assert shell_sheet.status == "unsupported"
    assert shell_sheet.model is None

    # Verify PyTree traversal works cleanly on certified results
    res = brep_shell(box, removed_faces=(), thickness=0.25)
    assert res.status == "certified"
    leaves = jax.tree_util.tree_leaves(res)
    assert len(leaves) > 0
