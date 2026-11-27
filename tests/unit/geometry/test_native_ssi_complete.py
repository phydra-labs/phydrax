#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase 2B complete native C++20 certified SSI integration tests."""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._interpolation import TMesh2D
from phydrax._meshcore import meshcore_available
from phydrax.geometry.brep._certified_approximation import (
    CertifiedApproximationPolicy,
)
from phydrax.geometry.brep._intersection import (
    intersect_surface_regions,
    SurfaceIntersectionResult,
)
from phydrax.geometry.brep._intersection_curve import (
    IntersectionCurve,
    SurfaceRegion,
)
from phydrax.geometry.brep._native_ssi import (
    fit_intersection_branches,
    FittedIntersectionBranch,
    intersect_surfaces_native,
)
from phydrax.geometry.brep._patches import (
    BSplineSurfacePatch,
    ConePatch,
    CylinderPatch,
    OffsetSurface,
    PlanePatch,
    SpherePatch,
    TorusPatch,
)
from phydrax.geometry.brep._placed import PlacedSurface
from phydrax.geometry.brep._tspline import TSplineSurfacePatch
from phydrax.interchange._cad import CadCurveFitPolicy


pytestmark = pytest.mark.skipif(
    not meshcore_available(),
    reason="native meshcore library is not loaded",
)

type _PointMap = Callable[[Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]


def _paraboloid_bspline(z0: float, curvature: float, /) -> BSplineSurfacePatch:
    """Exact biquadratic B-spline paraboloid z = z0 + curvature * (u^2 + v^2) on [-1, 1]^2."""
    u_ctrl = np.asarray((-1.0, 0.0, 1.0), dtype=np.float64)
    sq_ctrl = np.asarray((1.0, -1.0, 1.0), dtype=np.float64)
    points = np.empty((3, 3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            points[i, j, 0] = u_ctrl[i]
            points[i, j, 1] = u_ctrl[j]
            points[i, j, 2] = z0 + curvature * (sq_ctrl[i] + sq_ctrl[j])
    knots = np.asarray((-1.0, -1.0, -1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    weights = np.ones((3, 3), dtype=np.float64)
    return BSplineSurfacePatch(points, weights, knots, knots, 2, 2)


def _tspline_patch(point_map: _PointMap, /) -> TSplineSurfacePatch:
    knots = tuple(Fraction(index, 4) for index in range(5))
    mesh = TMesh2D.tensor_product(knots, knots)
    parameters = tuple(anchor.local_knots.greville_parameter for anchor in mesh.anchors)
    points = tuple(point_map(u, v) for u, v in parameters)
    weights = tuple(Fraction(1) for _ in parameters)
    return TSplineSurfacePatch(
        mesh,
        np.asarray(
            [[float(value) for value in point] for point in points], dtype=np.float64
        ),
        np.ones((len(points),), dtype=np.float64),
        exact_control_points=points,
        exact_weights=weights,
    )


def _assert_branches_on_surfaces(
    result: SurfaceIntersectionResult,
    first: SurfaceRegion,
    second: SurfaceRegion,
    /,
    *,
    samples_per_branch: int = 33,
    tol: float = 1.0e-7,
) -> None:
    assert result.complete
    assert result.unresolved == ()
    for curve in result.curves:
        assert isinstance(curve, IntersectionCurve)
        assert curve.fully_certified
        assert np.all(np.asarray(curve.contractions, dtype=np.float64) < 1.0)
        parameters = jnp.linspace(
            0.0,
            float(curve.num_charts),
            samples_per_branch,
            endpoint=not curve.closed,
            dtype=jnp.float64,
        )
        coupled = curve.evaluate_coupled(parameters)
        p1 = first.patch.evaluate(coupled.first_parameters)
        p2 = second.patch.evaluate(coupled.second_parameters)
        np.testing.assert_allclose(p1, coupled.point, rtol=0.0, atol=tol)
        np.testing.assert_allclose(p2, coupled.point, rtol=0.0, atol=tol)
        np.testing.assert_allclose(coupled.gap, 0.0, rtol=0.0, atol=tol)
        if curve.closed:
            start_pt = curve.evaluate(jnp.asarray(0.0, dtype=jnp.float64))
            end_pt = curve.evaluate(
                jnp.asarray(float(curve.num_charts), dtype=jnp.float64)
            )
            np.testing.assert_allclose(start_pt, end_pt, rtol=0.0, atol=1.0e-6)


def test_equal_radius_orthogonal_cylinders_hyperbolic_x_junction() -> None:
    cyl_z = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    cyl_x = CylinderPatch(
        (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.0
    )
    box = np.asarray(((0.0, -2.0), (math.tau, 2.0)), dtype=np.float64)
    first = SurfaceRegion(cyl_z, box)
    second = SurfaceRegion(cyl_x, box)

    result = intersect_surfaces_native(first, second, step_size=0.15)
    assert result is not None
    assert result.complete
    assert result.unresolved == ()
    assert len(result.points) == 2
    assert len(result.curves) == 4
    singular = sorted(result.points, key=lambda pt: float(pt.point[1]))
    assert [pt.kind for pt in singular] == ["singular_point", "singular_point"]
    assert [pt.branch_count for pt in singular] == [4, 4]
    np.testing.assert_allclose(singular[0].point, (0.0, -1.0, 0.0), rtol=0.0, atol=1.0e-8)
    np.testing.assert_allclose(singular[1].point, (0.0, 1.0, 0.0), rtol=0.0, atol=1.0e-8)
    for curve in result.curves:
        assert not curve.closed
        assert curve.start_kind == "singular"
        assert curve.end_kind == "singular"
    _assert_branches_on_surfaces(result, first, second)


def test_unequal_orthogonal_and_oblique_cylinders() -> None:
    cyl_z = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    cyl_x = CylinderPatch(
        (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 0.5
    )
    box2 = np.asarray(((0.0, -2.0), (math.tau, 2.0)), dtype=np.float64)
    first_ortho = SurfaceRegion(cyl_z, box2)
    second_ortho = SurfaceRegion(cyl_x, box2)

    ortho_res = intersect_surfaces_native(first_ortho, second_ortho, step_size=0.15)
    assert ortho_res is not None
    assert ortho_res.complete
    assert ortho_res.points == ()
    assert len(ortho_res.curves) == 2
    assert all(curve.closed for curve in ortho_res.curves)
    _assert_branches_on_surfaces(ortho_res, first_ortho, second_ortho)

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    cyl_oblique = CylinderPatch(
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (-inv_sqrt2, 0.0, inv_sqrt2),
        (inv_sqrt2, 0.0, inv_sqrt2),
        0.5,
    )
    box3 = np.asarray(((0.0, -3.0), (math.tau, 3.0)), dtype=np.float64)
    first_obl = SurfaceRegion(cyl_z, box3)
    second_obl = SurfaceRegion(cyl_oblique, box3)

    obl_res = intersect_surface_regions(first_obl, second_obl)
    assert obl_res.complete
    assert obl_res.unresolved == ()
    assert len(obl_res.curves) == 2
    assert all(curve.closed for curve in obl_res.curves)
    _assert_branches_on_surfaces(obl_res, first_obl, second_obl)


def test_viviani_figure_eight_hyperbolic_singularity() -> None:
    sphere = SpherePatch(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        2.0,
    )
    cylinder = CylinderPatch(
        (1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        1.0,
    )
    first = SurfaceRegion(
        sphere, np.asarray(((-math.pi, -1.0), (math.pi, 1.0)), dtype=np.float64)
    )
    second = SurfaceRegion(
        cylinder, np.asarray(((-math.pi, -2.2), (math.pi, 2.2)), dtype=np.float64)
    )

    result = intersect_surface_regions(first, second)
    assert result.complete
    assert result.unresolved == ()
    assert len(result.points) == 1
    assert result.points[0].kind == "singular_point"
    np.testing.assert_allclose(
        result.points[0].point, (2.0, 0.0, 0.0), rtol=0.0, atol=1.0e-8
    )
    assert len(result.curves) == 2
    for curve in result.curves:
        assert not curve.closed
        assert curve.start_kind == "singular"
        assert curve.end_kind == "singular"
    _assert_branches_on_surfaces(result, first, second)


def test_tangent_spheres_elliptic_and_tangent_cylinder_plane_parabolic() -> None:
    sphere_low = SpherePatch(
        (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), 1.0
    )
    sphere_high = SpherePatch(
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), 1.0
    )
    s_box = np.asarray(((-1.0, -1.0), (1.0, 1.0)), dtype=np.float64)
    elliptic = intersect_surfaces_native(
        SurfaceRegion(sphere_low, s_box),
        SurfaceRegion(sphere_high, s_box),
        step_size=0.1,
    )
    assert elliptic is not None
    assert elliptic.complete
    assert elliptic.unresolved == ()
    assert elliptic.curves == ()
    assert len(elliptic.points) == 1
    assert elliptic.points[0].kind == "tangent_point"
    assert elliptic.points[0].branch_count == 0
    np.testing.assert_allclose(
        elliptic.points[0].point, (0.0, 0.0, 0.0), rtol=0.0, atol=1.0e-8
    )

    cyl_tan = CylinderPatch(
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    plane_y0 = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    c_box = np.asarray(((-1.0, -1.0), (1.0, 1.0)), dtype=np.float64)
    p_box = np.asarray(((-1.0, -1.0), (1.0, 1.0)), dtype=np.float64)
    cyl_region = SurfaceRegion(cyl_tan, c_box)
    plane_region = SurfaceRegion(plane_y0, p_box)

    parabolic = intersect_surface_regions(cyl_region, plane_region)
    assert parabolic.complete
    assert parabolic.unresolved == ()
    assert len(parabolic.points) == 1
    assert parabolic.points[0].kind == "tangent_curve"
    assert len(parabolic.curves) == 1
    _assert_branches_on_surfaces(parabolic, cyl_region, plane_region)
    branch = parabolic.curves[0]
    p_start = np.asarray(
        branch.evaluate(jnp.asarray(0.0, dtype=jnp.float64)), dtype=np.float64
    )
    p_end = np.asarray(
        branch.evaluate(jnp.asarray(float(branch.num_charts), dtype=jnp.float64)),
        dtype=np.float64,
    )
    np.testing.assert_allclose(p_start[:2], (0.0, 0.0), rtol=0.0, atol=1.0e-8)
    np.testing.assert_allclose(p_end[:2], (0.0, 0.0), rtol=0.0, atol=1.0e-8)
    assert sorted((round(float(p_start[2]), 6), round(float(p_end[2]), 6))) == [-1.0, 1.0]


@pytest.mark.parametrize(
    (
        "case_id",
        "partner_factory",
        "partner_box",
        "expected_branches",
        "expected_sings",
        "all_closed",
    ),
    (
        (
            "horizontal-plane",
            lambda: PlanePatch((0.0, 0.0, 0.25), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ((-4.0, -4.0), (4.0, 4.0)),
            2,
            0,
            True,
        ),
        (
            "tilted-cassini-plane",
            lambda: PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.1), (0.0, 1.0, 0.0)),
            ((-4.0, -4.0), (4.0, 4.0)),
            2,
            0,
            True,
        ),
        (
            "bitangent-villarceau-plane",
            lambda: PlanePatch(
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.5 / math.sqrt(2.0 * 2.0 - 0.5 * 0.5)),
                (0.0, 1.0, 0.0),
            ),
            ((-4.0, -4.0), (4.0, 4.0)),
            4,
            2,
            False,
        ),
        (
            "cylinder",
            lambda: CylinderPatch(
                (2.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.35
            ),
            ((-math.pi, -1.5), (math.pi, 1.5)),
            2,
            0,
            True,
        ),
        (
            "cone",
            lambda: ConePatch(
                (2.0, 0.0, -1.0),
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
                0.15,
                0.15,
            ),
            ((-math.pi, 0.0), (math.pi, 2.0)),
            2,
            0,
            True,
        ),
        (
            "sphere",
            lambda: SpherePatch(
                (2.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.8
            ),
            ((-math.pi, -1.4), (math.pi, 1.4)),
            2,
            0,
            True,
        ),
        (
            "torus",
            lambda: TorusPatch(
                (4.4, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
                2.0,
                0.5,
            ),
            ((-math.pi, -math.pi), (math.pi, math.pi)),
            1,
            0,
            True,
        ),
    ),
    ids=(
        "horizontal-plane",
        "tilted-cassini-plane",
        "bitangent-villarceau-plane",
        "cylinder",
        "cone",
        "sphere",
        "torus",
    ),
)
def test_torus_complete_ssi_matrix(
    case_id: str,
    partner_factory: Callable[
        [], PlanePatch | CylinderPatch | ConePatch | SpherePatch | TorusPatch
    ],
    partner_box: tuple[tuple[float, float], tuple[float, float]],
    expected_branches: int,
    expected_sings: int,
    all_closed: bool,
) -> None:
    torus = TorusPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 2.0, 0.5
    )
    first = SurfaceRegion(
        torus, np.asarray(((-math.pi, -math.pi), (math.pi, math.pi)), dtype=np.float64)
    )
    second = SurfaceRegion(partner_factory(), np.asarray(partner_box, dtype=np.float64))

    result = intersect_surface_regions(first, second)
    assert result.complete, f"{case_id} was not complete"
    assert result.unresolved == ()
    assert len(result.curves) == expected_branches
    assert len(result.points) == expected_sings
    if expected_sings > 0:
        assert all(pt.kind == "singular_point" for pt in result.points)
    if all_closed:
        assert all(curve.closed for curve in result.curves)
    _assert_branches_on_surfaces(result, first, second)


def test_freeform_nurbs_interior_closed_loops_zero_boundary_crossings() -> None:
    dome = _paraboloid_bspline(1.0, -1.0)
    bowl = _paraboloid_bspline(-0.2, 0.5)
    plane_z05 = PlanePatch((0.0, 0.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    box = np.asarray(((-1.0, -1.0), (1.0, 1.0)), dtype=np.float64)
    dome_region = SurfaceRegion(dome, box)
    plane_region = SurfaceRegion(plane_z05, box)
    bowl_region = SurfaceRegion(bowl, box)

    dome_plane = intersect_surface_regions(dome_region, plane_region)
    assert dome_plane.complete
    assert dome_plane.unresolved == ()
    assert len(dome_plane.curves) == 1
    assert dome_plane.curves[0].closed
    _assert_branches_on_surfaces(dome_plane, dome_region, plane_region)
    pts_dp = np.asarray(
        dome_plane.curves[0].evaluate(
            jnp.linspace(
                0.0, float(dome_plane.curves[0].num_charts), 41, dtype=jnp.float64
            )
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        pts_dp[:, 0] ** 2 + pts_dp[:, 1] ** 2, 0.5, rtol=0.0, atol=1.0e-7
    )
    np.testing.assert_allclose(pts_dp[:, 2], 0.5, rtol=0.0, atol=1.0e-7)

    dome_bowl = intersect_surface_regions(dome_region, bowl_region)
    assert dome_bowl.complete
    assert dome_bowl.unresolved == ()
    assert len(dome_bowl.curves) == 1
    assert dome_bowl.curves[0].closed
    _assert_branches_on_surfaces(dome_bowl, dome_region, bowl_region)
    pts_db = np.asarray(
        dome_bowl.curves[0].evaluate(
            jnp.linspace(
                0.0, float(dome_bowl.curves[0].num_charts), 41, dtype=jnp.float64
            )
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        pts_db[:, 0] ** 2 + pts_db[:, 1] ** 2, 0.8, rtol=0.0, atol=1.0e-7
    )
    np.testing.assert_allclose(pts_db[:, 2], 0.2, rtol=0.0, atol=1.0e-7)


def test_tspline_nurbs_transverse_and_turning_point_closed_loop() -> None:
    ts_flat = _tspline_patch(lambda u, v: (2 * u - 1, 2 * v - 1, Fraction(0)))
    ts_bowl = _tspline_patch(
        lambda u, v: (
            2 * u - 1,
            2 * v - 1,
            (2 * u - 1) ** 2 + (2 * v - 1) ** 2 - Fraction(9, 25),
        )
    )
    u_ctrl = np.asarray((-1.0, 0.0, 1.0), dtype=np.float64)
    knots = np.asarray((-1.0, -1.0, -1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    weights = np.ones((3, 3), dtype=np.float64)
    nurbs_tilted = BSplineSurfacePatch(
        np.asarray(
            [[[u_ctrl[i], u_ctrl[j], u_ctrl[j]] for j in range(3)] for i in range(3)],
            dtype=np.float64,
        ),
        weights,
        knots,
        knots,
        2,
        2,
    )
    nurbs_z0 = BSplineSurfacePatch(
        np.asarray(
            [[[u_ctrl[i], u_ctrl[j], 0.0] for j in range(3)] for i in range(3)],
            dtype=np.float64,
        ),
        weights,
        knots,
        knots,
        2,
        2,
    )
    ts_box = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)
    nurbs_box = np.asarray(((-1.0, -1.0), (1.0, 1.0)), dtype=np.float64)

    # Transverse T-spline x NURBS curve
    trans_first = SurfaceRegion(ts_flat, ts_box)
    trans_second = SurfaceRegion(nurbs_tilted, nurbs_box)
    trans_res = intersect_surfaces_native(trans_first, trans_second, step_size=0.15)
    assert trans_res is not None
    assert trans_res.complete
    assert trans_res.unresolved == ()
    assert len(trans_res.curves) == 1
    assert not trans_res.curves[0].closed
    _assert_branches_on_surfaces(trans_res, trans_first, trans_second)
    pts_t = np.asarray(
        trans_res.curves[0].evaluate(
            jnp.linspace(
                0.0, float(trans_res.curves[0].num_charts), 25, dtype=jnp.float64
            )
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(pts_t[:, 1], 0.0, rtol=0.0, atol=1.0e-7)
    np.testing.assert_allclose(pts_t[:, 2], 0.0, rtol=0.0, atol=1.0e-7)

    # Interior closed loop with turning points (no artificial turning-point refusal!)
    loop_first = SurfaceRegion(ts_bowl, ts_box)
    loop_second = SurfaceRegion(nurbs_z0, nurbs_box)
    loop_res = intersect_surfaces_native(loop_first, loop_second, step_size=0.15)
    assert loop_res is not None
    assert loop_res.complete
    assert loop_res.unresolved == ()
    assert len(loop_res.curves) == 1
    assert loop_res.curves[0].closed
    _assert_branches_on_surfaces(loop_res, loop_first, loop_second)
    pts_l = np.asarray(
        loop_res.curves[0].evaluate(
            jnp.linspace(0.0, float(loop_res.curves[0].num_charts), 41, dtype=jnp.float64)
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(pts_l[:, 2], 0.0, rtol=0.0, atol=1.0e-7)
    # Independent root check along the symmetry line v = 0.5 (exact turning points of x(u))
    from scipy.optimize import brentq

    def bowl_z(u_val: float, /) -> float:
        pt = np.asarray(
            ts_bowl.evaluate(jnp.asarray((u_val, 0.5), dtype=jnp.float64)),
            dtype=np.float64,
        )
        return float(pt[2])

    u_left = float(brentq(bowl_z, 0.0, 0.5, xtol=1.0e-14))
    u_right = float(brentq(bowl_z, 0.5, 1.0, xtol=1.0e-14))
    x_left = float(
        np.asarray(ts_bowl.evaluate(jnp.asarray((u_left, 0.5), dtype=jnp.float64)))[0]
    )
    x_right = float(
        np.asarray(ts_bowl.evaluate(jnp.asarray((u_right, 0.5), dtype=jnp.float64)))[0]
    )
    assert np.min(pts_l[:, 0]) <= x_left + 1.0e-2
    assert np.max(pts_l[:, 0]) >= x_right - 1.0e-2
    # Verify the closed loop genuinely wraps around the origin in XY
    angles = np.arctan2(pts_l[:, 1], pts_l[:, 0])
    assert float(np.max(angles) - np.min(angles)) > 1.5 * math.pi


def test_offset_surface_and_placed_surface_intersections() -> None:
    cyl_base = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    offset_cyl = OffsetSurface(cyl_base, 0.25)
    plane_z05 = PlanePatch((0.0, 0.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    cyl_x06 = CylinderPatch(
        (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 0.6
    )

    off_plane_first = SurfaceRegion(
        offset_cyl, np.asarray(((-math.pi, -1.0), (math.pi, 1.0)), dtype=np.float64)
    )
    off_plane_second = SurfaceRegion(
        plane_z05, np.asarray(((-2.0, -2.0), (2.0, 2.0)), dtype=np.float64)
    )
    res_op = intersect_surface_regions(off_plane_first, off_plane_second)
    assert res_op.complete
    assert len(res_op.curves) == 1
    assert res_op.curves[0].closed
    _assert_branches_on_surfaces(res_op, off_plane_first, off_plane_second)
    pts_op = np.asarray(
        res_op.curves[0].evaluate(
            jnp.linspace(0.0, float(res_op.curves[0].num_charts), 33, dtype=jnp.float64)
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        np.hypot(pts_op[:, 0], pts_op[:, 1]), 1.25, rtol=0.0, atol=1.0e-7
    )
    np.testing.assert_allclose(pts_op[:, 2], 0.5, rtol=0.0, atol=1.0e-7)

    off_cyl_first = SurfaceRegion(
        offset_cyl, np.asarray(((-math.pi, -2.0), (math.pi, 2.0)), dtype=np.float64)
    )
    off_cyl_second = SurfaceRegion(
        cyl_x06, np.asarray(((-math.pi, -2.0), (math.pi, 2.0)), dtype=np.float64)
    )
    res_oc = intersect_surface_regions(off_cyl_first, off_cyl_second)
    assert res_oc.complete
    assert len(res_oc.curves) == 2
    assert all(curve.closed for curve in res_oc.curves)
    _assert_branches_on_surfaces(res_oc, off_cyl_first, off_cyl_second)

    # PlacedSurface with differing poses resolved through intersect_surface_regions
    rot_y90 = np.asarray(
        ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)), dtype=np.float64
    )
    placed_cyl = PlacedSurface(
        CylinderPatch(
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.5
        ),
        rot_y90,
        np.asarray((0.0, 0.0, 0.0), dtype=np.float64),
    )
    placed_first = SurfaceRegion(
        cyl_base, np.asarray(((0.0, -2.0), (math.tau, 2.0)), dtype=np.float64)
    )
    placed_second = SurfaceRegion(
        placed_cyl, np.asarray(((0.0, -2.0), (math.tau, 2.0)), dtype=np.float64)
    )
    res_placed = intersect_surface_regions(placed_first, placed_second)
    assert res_placed.complete
    assert len(res_placed.curves) == 2
    assert all(curve.closed for curve in res_placed.curves)
    _assert_branches_on_surfaces(res_placed, placed_first, placed_second)


def test_overlapping_coincident_curved_surfaces() -> None:
    cyl_a = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.5
    )
    cyl_b = CylinderPatch(
        (0.0, 0.0, 0.5), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.5
    )
    c_box = np.asarray(((0.0, -1.0), (3.0, 1.5)), dtype=np.float64)
    res_cyl = intersect_surface_regions(
        SurfaceRegion(cyl_a, c_box), SurfaceRegion(cyl_b, c_box)
    )
    assert res_cyl.complete
    assert res_cyl.unresolved == ()
    assert res_cyl.curves == ()
    assert len(res_cyl.coincident) == 1
    assert not np.any(res_cyl.coincident[0].partial)
    assert res_cyl.coincident[0].distance_bound <= 1.0e-8

    dome_a = _paraboloid_bspline(1.0, -1.0)
    dome_b = _paraboloid_bspline(1.0, -1.0)
    res_bsp = intersect_surface_regions(
        SurfaceRegion(dome_a, np.asarray(((-1.0, -1.0), (1.0, 1.0)), dtype=np.float64)),
        SurfaceRegion(dome_b, np.asarray(((-0.6, -0.6), (0.8, 0.8)), dtype=np.float64)),
    )
    assert res_bsp.complete
    assert res_bsp.unresolved == ()
    assert res_bsp.curves == ()
    assert len(res_bsp.coincident) == 1
    assert not np.any(res_bsp.coincident[0].partial)
    assert res_bsp.coincident[0].distance_bound <= 1.0e-6


def test_certified_spline_fitting_bounds_and_dense_residuals() -> None:
    torus = TorusPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 2.0, 0.5
    )
    plane_tilt = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.1), (0.0, 1.0, 0.0))
    torus_region = SurfaceRegion(
        torus, np.asarray(((-math.pi, -math.pi), (math.pi, math.pi)), dtype=np.float64)
    )
    plane_region = SurfaceRegion(
        plane_tilt, np.asarray(((-4.0, -4.0), (4.0, 4.0)), dtype=np.float64)
    )
    cad_policy = CadCurveFitPolicy(tolerance=1.0e-6)
    fitted = fit_intersection_branches(
        torus_region, plane_region, fit_policy=cad_policy, step_size=0.25
    )
    assert len(fitted) == 2
    ts = jnp.linspace(0.0, 1.0, 101, dtype=jnp.float64)
    for item in fitted:
        assert isinstance(item, FittedIntersectionBranch)
        assert item.closed
        assert item.evidence.status == "certified"
        assert item.evidence.position_bound <= 1.0e-6
        assert item.evidence.angular_bound <= 1.0e-4
        assert item.evidence.regularity_certified
        assert item.evidence.minimum_jacobian_lower_bound > 0.0
        assert item.evidence.differentiable_fixed_topology
        assert item.curve_3d.degree == 3
        c3 = np.asarray(item.curve_3d.evaluate(ts), dtype=np.float64)
        uv1 = item.pcurve_first.evaluate(ts)
        uv2 = item.pcurve_second.evaluate(ts)
        p1 = np.asarray(torus.evaluate(uv1), dtype=np.float64)
        p2 = np.asarray(plane_tilt.evaluate(uv2), dtype=np.float64)
        err1 = float(np.max(np.linalg.norm(c3 - p1, axis=1)))
        err2 = float(np.max(np.linalg.norm(c3 - p2, axis=1)))
        assert err1 <= item.evidence.position_bound + 1.0e-12
        assert err2 <= item.evidence.position_bound + 1.0e-12

    # Also verify CertifiedApproximationPolicy contract + within_policy() on NURBS dome x Plane
    dome = _paraboloid_bspline(1.0, -1.0)
    plane_z05 = PlanePatch((0.0, 0.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    box = np.asarray(((-1.0, -1.0), (1.0, 1.0)), dtype=np.float64)
    approx_policy = CertifiedApproximationPolicy(
        position_tolerance=1.0e-6, angular_tolerance=1.0e-4
    )
    fitted_dome = fit_intersection_branches(
        SurfaceRegion(dome, box),
        SurfaceRegion(plane_z05, box),
        fit_policy=approx_policy,
        step_size=0.25,
    )
    assert len(fitted_dome) == 1
    assert fitted_dome[0].evidence.within_policy(approx_policy)
    c3_d = np.asarray(fitted_dome[0].curve_3d.evaluate(ts), dtype=np.float64)
    p1_d = np.asarray(
        dome.evaluate(fitted_dome[0].pcurve_first.evaluate(ts)), dtype=np.float64
    )
    p2_d = np.asarray(
        plane_z05.evaluate(fitted_dome[0].pcurve_second.evaluate(ts)), dtype=np.float64
    )
    assert float(np.max(np.linalg.norm(c3_d - p1_d, axis=1))) <= (
        fitted_dome[0].evidence.position_bound + 1.0e-12
    )
    assert float(np.max(np.linalg.norm(c3_d - p2_d, axis=1))) <= (
        fitted_dome[0].evidence.position_bound + 1.0e-12
    )

    with pytest.raises(ValueError, match="certified_bounded"):
        fit_intersection_branches(
            torus_region,
            plane_region,
            fit_policy=CertifiedApproximationPolicy(mode="exact_only"),
        )


def test_fixed_topology_jax_jvp_and_vjp_parameter_and_geometry_derivatives() -> None:
    # 1. Torus x Tilted Plane: dC/dt, dC/d(minor_radius), dC/d(plane.origin)
    torus = TorusPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 2.0, 0.5
    )
    plane_tilt = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.1), (0.0, 1.0, 0.0))
    torus_region = SurfaceRegion(
        torus, np.asarray(((-math.pi, -math.pi), (math.pi, math.pi)), dtype=np.float64)
    )
    plane_region = SurfaceRegion(
        plane_tilt, np.asarray(((-4.0, -4.0), (4.0, 4.0)), dtype=np.float64)
    )
    res_tp = intersect_surfaces_native(torus_region, plane_region, step_size=0.2)
    assert res_tp is not None and res_tp.complete and len(res_tp.curves) == 2
    curve_tp = res_tp.curves[0]
    t0 = jnp.asarray(float(curve_tp.num_charts // 3) + 0.5, dtype=jnp.float64)
    eps = 1.0e-6

    # Parameter derivative dC/dt via jacfwd & jacrev
    d_dt_fwd = jax.jacfwd(curve_tp.evaluate)(t0)
    d_dt_rev = jax.jacrev(curve_tp.evaluate)(t0)
    d_dt_fd = (curve_tp.evaluate(t0 + eps) - curve_tp.evaluate(t0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(d_dt_fwd, d_dt_fd, rtol=1.0e-6, atol=1.0e-7)
    np.testing.assert_allclose(d_dt_rev, d_dt_fd, rtol=1.0e-6, atol=1.0e-7)

    # Geometric perturbation wrt torus minor_radius
    def eval_minor_radius(minor_r: Array) -> Array:
        perturbed = eqx.tree_at(lambda c: c.first.patch.minor_radius, curve_tp, minor_r)
        return perturbed.evaluate(t0)

    r0 = jnp.asarray(0.5, dtype=jnp.float64)
    d_dr_fwd = jax.jacfwd(eval_minor_radius)(r0)
    d_dr_rev = jax.jacrev(eval_minor_radius)(r0)
    d_dr_fd = (eval_minor_radius(r0 + eps) - eval_minor_radius(r0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(d_dr_fwd, d_dr_fd, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(d_dr_rev, d_dr_fd, rtol=1.0e-5, atol=1.0e-6)

    # Geometric perturbation wrt plane origin (3D vector)
    def eval_plane_origin(origin: Array) -> Array:
        perturbed = eqx.tree_at(lambda c: c.second.patch.origin, curve_tp, origin)
        return perturbed.evaluate(t0)

    o0 = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64)
    d_do_fwd = jax.jacfwd(eval_plane_origin)(o0)
    d_do_rev = jax.jacrev(eval_plane_origin)(o0)
    d_do_fd = np.empty((3, 3), dtype=np.float64)
    for k in range(3):
        delta = jnp.zeros((3,), dtype=jnp.float64).at[k].set(eps)
        d_do_fd[:, k] = np.asarray(
            (eval_plane_origin(o0 + delta) - eval_plane_origin(o0 - delta)) / (2.0 * eps),
            dtype=np.float64,
        )
    np.testing.assert_allclose(d_do_fwd, d_do_fd, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(d_do_rev, d_do_fd, rtol=1.0e-5, atol=1.0e-6)

    # 2. Freeform NURBS dome x Plane: geometric perturbation wrt BSpline control points!
    dome = _paraboloid_bspline(1.0, -1.0)
    plane_z05 = PlanePatch((0.0, 0.0, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    box = np.asarray(((-1.0, -1.0), (1.0, 1.0)), dtype=np.float64)
    res_dp = intersect_surfaces_native(
        SurfaceRegion(dome, box), SurfaceRegion(plane_z05, box), step_size=0.15
    )
    assert res_dp is not None and res_dp.complete and len(res_dp.curves) == 1
    curve_dp = res_dp.curves[0]
    td = jnp.asarray(float(curve_dp.num_charts // 4) + 0.5, dtype=jnp.float64)

    def eval_ctrl_shift(dz: Array) -> Array:
        shifted = dome.control_points.at[:, :, 2].add(dz)
        perturbed = eqx.tree_at(lambda c: c.first.patch.control_points, curve_dp, shifted)
        return perturbed.evaluate(td)

    dz0 = jnp.asarray(0.0, dtype=jnp.float64)
    d_dz_fwd = jax.jacfwd(eval_ctrl_shift)(dz0)
    d_dz_rev = jax.jacrev(eval_ctrl_shift)(dz0)
    d_dz_fd = (eval_ctrl_shift(dz0 + eps) - eval_ctrl_shift(dz0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(d_dz_fwd, d_dz_fd, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(d_dz_rev, d_dz_fd, rtol=1.0e-5, atol=1.0e-6)


def test_parallelism_bit_identical_branches() -> None:
    torus = TorusPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 2.0, 0.5
    )
    plane_tilt = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.1), (0.0, 1.0, 0.0))
    first = SurfaceRegion(
        torus, np.asarray(((-math.pi, -math.pi), (math.pi, math.pi)), dtype=np.float64)
    )
    second = SurfaceRegion(
        plane_tilt, np.asarray(((-4.0, -4.0), (4.0, 4.0)), dtype=np.float64)
    )

    ref = intersect_surfaces_native(first, second, step_size=0.2, parallelism=1)
    assert ref is not None and ref.complete
    for workers in (2, 4):
        other = intersect_surfaces_native(
            first, second, step_size=0.2, parallelism=workers
        )
        assert other is not None
        assert [c.branch_id for c in other.curves] == [c.branch_id for c in ref.curves]
