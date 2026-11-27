#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Unit tests for certified multi-section loft, Gordon synthesis, and guide-rail sweep."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep._certified_approximation import (
    CertifiedApproximationPolicy,
)
from phydrax.geometry.brep._constructors import (
    PlanarProfile,
    ProfileLoop,
    ProfilePlane,
)
from phydrax.geometry.brep._loft_sweep import (
    brep_loft,
    brep_sweep,
    BRepLoftSpec,
    BRepSweepSpec,
    certify_surface_regularity,
    unify_bspline_curves,
)
from phydrax.geometry.brep._measure import brep_mass_properties
from phydrax.geometry.brep._patches import (
    BSplineCurve,
    CircleCurve,
    ExactLineCurve,
    LineCurve,
)


def _si() -> SpatialCoordinateContract:
    return SpatialCoordinateContract.si()


def _policy(
    *,
    position_tolerance: float = 1.0e-4,
    angular_tolerance: float = 1.0e-2,
    max_spans: int = 64,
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


def _square_profile(
    half_width: float, z: float, *, rotation: float = 0.0
) -> PlanarProfile:
    angles = [rotation + 0.25 * math.pi + 0.5 * math.pi * k for k in range(4)]
    r = half_width * math.sqrt(2.0)
    verts = [(r * math.cos(a), r * math.sin(a)) for a in angles]
    return PlanarProfile(
        ProfilePlane(origin=(0.0, 0.0, z)),
        ProfileLoop.polygon(np.asarray(verts, dtype=np.float64)),
    )


def _regular_polygon_profile(
    n_sides: int, radius: float, z: float, *, rotation: float = 0.0
) -> PlanarProfile:
    angles = [rotation + 2.0 * math.pi * k / n_sides for k in range(n_sides)]
    verts = [(radius * math.cos(a), radius * math.sin(a)) for a in angles]
    return PlanarProfile(
        ProfilePlane(origin=(0.0, 0.0, z)),
        ProfileLoop.polygon(np.asarray(verts, dtype=np.float64)),
    )


def _cubic_helix_bspline(
    radius: float, pitch: float, turns: float, *, n_samples: int = 17
) -> BSplineCurve:
    """Create a smooth clamped cubic B-spline interpolating a 3D helix."""
    thetas = np.linspace(0.0, 2.0 * math.pi * turns, n_samples, dtype=np.float64)
    pts = np.stack(
        (
            radius * np.cos(thetas),
            radius * np.sin(thetas),
            pitch * (thetas / (2.0 * math.pi)),
        ),
        axis=-1,
    )
    degree = 3
    params = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    knots = np.concatenate(
        (
            np.zeros((degree + 1,), dtype=np.float64),
            np.asarray(
                [np.mean(params[j : j + degree]) for j in range(1, n_samples - degree)],
                dtype=np.float64,
            ),
            np.ones((degree + 1,), dtype=np.float64),
        )
    )
    # Build collocation matrix using de Boor recursion on host.
    mat = np.zeros((n_samples, n_samples), dtype=np.float64)
    for row, u in enumerate(params.tolist()):
        span = (
            n_samples - 1
            if u >= 1.0
            else max(degree, int(np.searchsorted(knots, u, side="right")) - 1)
        )
        basis = np.zeros((degree + 1,), dtype=np.float64)
        basis[0] = 1.0
        for p in range(1, degree + 1):
            next_b = np.zeros((degree + 1,), dtype=np.float64)
            for r in range(p):
                left = u - knots[span - p + 1 + r]
                right = knots[span + 1 + r] - u
                denom = right + left
                saved = basis[r] / denom
                next_b[r] += right * saved
                next_b[r + 1] += left * saved
            basis = next_b
        mat[row, span - degree : span + 1] = basis
    ctrl = np.linalg.solve(mat, pts)
    return BSplineCurve(ctrl, np.ones((n_samples,), dtype=np.float64), knots, degree)


# ---------------------------------------------------------------------------
# Unification & exact compatibility tests


def test_unify_bspline_curves_preserves_circle_and_line_geometry() -> None:
    circle = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2.0)
    square = _square_profile(1.0, 3.0)
    line = LineCurve((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))

    unified = unify_bspline_curves((square, circle, line))
    assert len(unified) == 3
    assert all(c.degree == 2 for c in unified)
    knots0 = np.asarray(unified[0].knots, dtype=np.float64)
    for curve in unified[1:]:
        np.testing.assert_allclose(
            np.asarray(curve.knots, dtype=np.float64), knots0, atol=0.0
        )
        assert curve.control_points.shape == unified[0].control_points.shape

    # Rational circle preserves exact radius 2.0 across the entire domain.
    ts = jnp.linspace(0.0, 1.0, 65, dtype=jnp.float64)
    circle_pts = np.asarray(unified[1].evaluate(ts), dtype=np.float64)
    radii = np.linalg.norm(circle_pts[:, :2], axis=-1)
    np.testing.assert_allclose(radii, 2.0, rtol=0.0, atol=1.0e-13)
    assert np.min(np.asarray(unified[1].weights, dtype=np.float64)) < 1.0


# ---------------------------------------------------------------------------
# Loft & Gordon surface tests


def test_two_section_ruled_loft_exact_frustum_volume() -> None:
    # Bottom 2x2 square (area 4) at z=0, top 1x1 square (area 1) at z=3.
    # Exact frustum volume = H/3 * (A1 + sqrt(A1*A2) + A2) = 1 * (4 + 2 + 1) = 7.0.
    bottom = PlanarProfile(
        ProfilePlane(origin=(0.0, 0.0, 0.0)),
        ProfileLoop.polygon(
            np.asarray(
                ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)), dtype=np.float64
            )
        ),
    )
    top = PlanarProfile(
        ProfilePlane(origin=(0.0, 0.0, 3.0)),
        ProfileLoop.polygon(
            np.asarray(
                ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)), dtype=np.float64
            )
        ),
    )
    # Exact ruled loft works without CertifiedApproximationPolicy.
    result = brep_loft(
        (bottom, top),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(ruled=True, closed=True),
    )
    assert result.status == "certified"
    assert result.regularity_certified
    assert result.minimum_jacobian_lower_bound > 0.0
    assert result.model is not None
    assert len(result.surface_patches) == 1

    measure = brep_mass_properties(result.model, relative_tolerance=1.0e-8)
    assert measure.status == ("certified",)
    assert measure.exact == (True,)
    lo, hi = (float(v) for v in measure.volume_enclosures[0])
    assert lo <= 7.0 <= hi
    np.testing.assert_allclose(float(measure.volume[0]), 7.0, rtol=0.0, atol=1.0e-12)


def test_non_ruled_loft_requires_explicit_approximation_policy() -> None:
    sections = (
        _square_profile(1.0, 0.0),
        _square_profile(1.4, 1.5),
        _square_profile(1.0, 3.0),
    )
    refused_none = brep_loft(
        sections,
        coordinate_contract=_si(),
        spec=BRepLoftSpec(ruled=False, closed=True),
    )
    assert refused_none.status == "unsupported"
    assert refused_none.model is None

    exact_only = CertifiedApproximationPolicy(mode="exact_only")
    refused_exact = brep_loft(
        sections,
        coordinate_contract=_si(),
        spec=BRepLoftSpec(ruled=False, closed=True, approximation_policy=exact_only),
    )
    assert refused_exact.status == "unsupported"
    assert refused_exact.evidence is not None
    assert refused_exact.evidence.status == "refused"


def test_three_section_smooth_curved_loft_with_seam_alignment_and_volume() -> None:
    # Square -> rotated octagon (shifted start angle!) -> square; seam alignment removes twist.
    s0 = _square_profile(1.0, 0.0, rotation=0.0)
    s1 = _regular_polygon_profile(8, 1.5, 1.5, rotation=math.pi + 0.125 * math.pi)
    s2 = _square_profile(1.0, 3.0, rotation=math.pi)

    result = brep_loft(
        (s0, s1, s2),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(
            parameterization="centripetal",
            ruled=False,
            closed=True,
            align_seams=True,
            approximation_policy=_policy(),
        ),
    )
    assert result.status == "certified"
    assert result.regularity_certified
    assert result.minimum_jacobian_lower_bound > 0.0
    assert result.model is not None

    measure = brep_mass_properties(result.model, relative_tolerance=1.0e-6)
    assert measure.status == ("certified",)
    assert measure.exact == (True,)
    vol = float(measure.volume[0])
    # Volume must sit strictly between inner square prism (4*3=12) and outer octagon prism.
    assert 12.0 < vol < 24.0


def test_three_section_square_to_circle_to_square_loft_regularity() -> None:
    s0 = _square_profile(1.0, 0.0)
    s1 = CircleCurve((0.0, 0.0, 1.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.4)
    s2 = _square_profile(1.0, 3.0)

    result = brep_loft(
        (s0, s1, s2),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(
            parameterization="chord",
            closed=True,
            align_seams=True,
            approximation_policy=_policy(),
        ),
    )
    assert result.status == "certified"
    assert result.regularity_certified
    assert result.minimum_jacobian_lower_bound > 0.0
    assert result.model is not None
    # Verify exact mid-section interpolation at v = 0.5 lies on radius 1.4 circle.
    patch = result.surface_patches[0]
    us = jnp.linspace(0.0, 1.0, 33, dtype=jnp.float64)
    uv = jnp.stack((us, jnp.full_like(us, 0.5)), axis=-1)
    mid_pts = np.asarray(patch.evaluate(uv), dtype=np.float64)
    np.testing.assert_allclose(mid_pts[:, 2], 1.5, atol=1.0e-10)
    np.testing.assert_allclose(np.linalg.norm(mid_pts[:, :2], axis=-1), 1.4, atol=1.0e-10)


def test_g1_end_tangent_loft_matches_declared_boundary_directions() -> None:
    s0 = _square_profile(1.0, 0.0)
    s1 = _square_profile(1.5, 2.0)
    start_tan = jnp.asarray((0.3, 0.0, 1.0), dtype=jnp.float64)
    end_tan = jnp.asarray((-0.2, 0.0, 1.0), dtype=jnp.float64)

    result = brep_loft(
        (s0, s1),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(
            ruled=False,
            closed=True,
            start_continuity="G1",
            end_continuity="G1",
            start_tangent=start_tan,
            end_tangent=end_tan,
            approximation_policy=_policy(),
        ),
    )
    assert result.status == "certified"
    assert result.regularity_certified
    assert result.model is not None

    patch = result.surface_patches[0]
    assert patch.v_degree == 3
    expected_start = np.asarray(start_tan, dtype=np.float64)
    expected_start = expected_start / np.linalg.norm(expected_start)
    expected_end = np.asarray(end_tan, dtype=np.float64)
    expected_end = expected_end / np.linalg.norm(expected_end)

    for u_val in (0.1, 0.35, 0.65, 0.9):
        jac0 = np.asarray(
            jax.jacfwd(patch.evaluate)(jnp.asarray((u_val, 0.0), dtype=jnp.float64)),
            dtype=np.float64,
        )
        sv0 = jac0[:, 1] / np.linalg.norm(jac0[:, 1])
        np.testing.assert_allclose(sv0, expected_start, atol=1.0e-11)

        jac1 = np.asarray(
            jax.jacfwd(patch.evaluate)(jnp.asarray((u_val, 1.0), dtype=jnp.float64)),
            dtype=np.float64,
        )
        sv1 = jac1[:, 1] / np.linalg.norm(jac1[:, 1])
        np.testing.assert_allclose(sv1, expected_end, atol=1.0e-11)

    measure = brep_mass_properties(result.model, relative_tolerance=1.0e-6)
    assert measure.status == ("certified",)
    assert float(measure.volume[0]) > 8.0


def test_two_guide_rail_gordon_loft_interpolates_both_sections_and_guides() -> None:
    # 3 curved open sections across u in [0, 1] at v = 0, 0.5, 1
    # intersected by 2 curved guide rails at u = 0 and u = 1.
    knots2 = np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64)
    w2 = np.ones((3,), dtype=np.float64)

    sec0 = BSplineCurve(
        np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.3), (2.0, 0.0, 0.0)), dtype=np.float64),
        w2,
        knots2,
        2,
    )
    sec1 = BSplineCurve(
        np.asarray(
            ((-0.2, 1.0, 0.1), (1.0, 1.0, 0.6), (2.2, 1.0, 0.2)), dtype=np.float64
        ),
        w2,
        knots2,
        2,
    )
    sec2 = BSplineCurve(
        np.asarray(((0.0, 2.0, 0.0), (1.0, 2.0, 0.2), (2.0, 2.0, 0.0)), dtype=np.float64),
        w2,
        knots2,
        2,
    )

    # Guide rails passing through sec0(0)->sec1(0)->sec2(0) and sec0(1)->sec1(1)->sec2(1).
    # For quadratic Bezier on [0, 1], value at 0.5 is 0.25*P0 + 0.5*P1 + 0.25*P2.
    # Solve P1 = 2*M - 0.5*(P0 + P2) so guide(0.5) == sec1 endpoint EXACTLY!
    p1_left = 2.0 * np.asarray((-0.2, 1.0, 0.1)) - 0.5 * (
        np.asarray((0.0, 0.0, 0.0)) + np.asarray((0.0, 2.0, 0.0))
    )
    p1_right = 2.0 * np.asarray((2.2, 1.0, 0.2)) - 0.5 * (
        np.asarray((2.0, 0.0, 0.0)) + np.asarray((2.0, 2.0, 0.0))
    )
    guide_left = BSplineCurve(
        np.asarray(((0.0, 0.0, 0.0), tuple(p1_left), (0.0, 2.0, 0.0)), dtype=np.float64),
        w2,
        knots2,
        2,
    )
    guide_right = BSplineCurve(
        np.asarray(((2.0, 0.0, 0.0), tuple(p1_right), (2.0, 2.0, 0.0)), dtype=np.float64),
        w2,
        knots2,
        2,
    )

    result = brep_loft(
        (sec0, sec1, sec2),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(
            parameterization="uniform",
            closed=False,
            approximation_policy=_policy(),
        ),
        guide_rails=(guide_left, guide_right),
    )
    assert result.status == "certified"
    assert result.regularity_certified
    assert result.minimum_jacobian_lower_bound > 0.0
    assert result.model is not None

    patch = result.surface_patches[0]
    ts = jnp.linspace(0.0, 1.0, 25, dtype=jnp.float64)
    # Exact interpolation of all 3 sections at v = 0, 0.5, 1.
    for v_val, sec in ((0.0, sec0), (0.5, sec1), (1.0, sec2)):
        uv = jnp.stack((ts, jnp.full_like(ts, v_val)), axis=-1)
        np.testing.assert_allclose(
            np.asarray(patch.evaluate(uv), dtype=np.float64),
            np.asarray(sec.evaluate(ts), dtype=np.float64),
            atol=1.0e-12,
        )
    # Exact interpolation of BOTH guide rails at u = 0 and u = 1.
    for u_val, rail in ((0.0, guide_left), (1.0, guide_right)):
        uv = jnp.stack((jnp.full_like(ts, u_val), ts), axis=-1)
        np.testing.assert_allclose(
            np.asarray(patch.evaluate(uv), dtype=np.float64),
            np.asarray(rail.evaluate(ts), dtype=np.float64),
            atol=1.0e-12,
        )


# ---------------------------------------------------------------------------
# Guide-rail sweep tests (all 4 frame modes, laws, corners, cusp refusal)


def test_sweep_rotation_minimizing_along_3d_helix_watertight_volume() -> None:
    profile = ProfileLoop.polygon(
        np.asarray(((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)), dtype=np.float64)
    )
    helix = _cubic_helix_bspline(radius=2.5, pitch=2.0, turns=0.5, n_samples=17)

    result = brep_sweep(
        profile,
        helix,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="rotation_minimizing",
            capped=True,
            approximation_policy=_policy(
                position_tolerance=5.0e-3, angular_tolerance=5.0e-2
            ),
        ),
    )
    assert result.status == "certified"
    assert result.regularity_certified
    assert result.minimum_jacobian_lower_bound > 0.0
    assert result.model is not None

    # Exact volume by Pappus's theorem = cross_section_area * helix_arc_length.
    area = 0.16
    helix_len = 0.5 * math.sqrt((2.0 * math.pi * 2.5) ** 2 + 2.0**2)
    expected_vol = area * helix_len

    measure = brep_mass_properties(result.model, relative_tolerance=1.0e-5)
    assert measure.status == ("certified",)
    assert measure.exact == (True,)
    np.testing.assert_allclose(float(measure.volume[0]), expected_vol, rtol=2.0e-2)


def test_sweep_frenet_along_helix_and_inflection_refusal() -> None:
    profile = ProfileLoop.polygon(
        np.asarray(
            ((-0.15, -0.15), (0.15, -0.15), (0.15, 0.15), (-0.15, 0.15)), dtype=np.float64
        )
    )
    helix = _cubic_helix_bspline(radius=2.0, pitch=1.5, turns=0.5, n_samples=17)
    res_ok = brep_sweep(
        profile,
        helix,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="frenet",
            capped=True,
            approximation_policy=_policy(
                position_tolerance=5.0e-3, angular_tolerance=5.0e-2
            ),
        ),
    )
    assert res_ok.status == "certified"
    assert res_ok.regularity_certified
    assert res_ok.model is not None

    # Inflection / straight line MUST be refused by Frenet frame cleanly.
    straight = ExactLineCurve((0.0, 0.0, 0.0), (0.0, 0.0, 3.0))
    res_bad = brep_sweep(
        profile,
        straight,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="frenet",
            capped=True,
            approximation_policy=_policy(),
        ),
    )
    assert res_bad.status != "certified"
    assert not res_bad.regularity_certified
    assert res_bad.model is None


def test_sweep_fixed_direction_and_parallel_tangent_refusal() -> None:
    profile = ProfileLoop.polygon(
        np.asarray(((-0.2, -0.1), (0.2, -0.1), (0.2, 0.1), (-0.2, 0.1)), dtype=np.float64)
    )
    arc = (
        CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 3.0),
        0.0,
        0.5 * math.pi,
    )
    res_ok = brep_sweep(
        profile,
        arc,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="fixed_direction",
            fixed_direction=jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
            capped=True,
            approximation_policy=_policy(
                position_tolerance=1.0e-3, angular_tolerance=2.0e-2
            ),
        ),
    )
    assert res_ok.status == "certified"
    assert res_ok.regularity_certified
    assert res_ok.model is not None

    # Pappus volume = area (0.08) * quarter-circle arc length (3 * pi / 2).
    measure = brep_mass_properties(res_ok.model, relative_tolerance=1.0e-5)
    assert measure.status == ("certified",)
    expected_vol = 0.08 * (1.5 * math.pi)
    np.testing.assert_allclose(float(measure.volume[0]), expected_vol, rtol=1.0e-2)

    # Spine tangent parallel to fixed_direction MUST fail closed!
    vertical = ExactLineCurve((0.0, 0.0, 0.0), (0.0, 0.0, 3.0))
    res_parallel = brep_sweep(
        profile,
        vertical,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="fixed_direction",
            fixed_direction=jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
            capped=True,
            approximation_policy=_policy(),
        ),
    )
    assert res_parallel.status != "certified"
    assert res_parallel.model is None


def test_sweep_guide_normal_birail_and_missing_guide_refusal() -> None:
    profile = ProfileLoop.polygon(
        np.asarray(((-0.2, -0.1), (0.2, -0.1), (0.2, 0.1), (-0.2, 0.1)), dtype=np.float64)
    )
    spine = ExactLineCurve((0.0, 0.0, 0.0), (0.0, 0.0, 4.0))
    # Guide rail spirals smoothly around the straight z-axis spine, driving frame rotation.
    guide = _cubic_helix_bspline(radius=1.5, pitch=16.0, turns=0.25, n_samples=13)

    res_missing = brep_sweep(
        profile,
        spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="guide_normal",
            capped=True,
            approximation_policy=_policy(),
        ),
    )
    assert res_missing.status == "unsupported"

    res_ok = brep_sweep(
        profile,
        spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="guide_normal",
            capped=True,
            approximation_policy=_policy(
                position_tolerance=2.0e-3, angular_tolerance=5.0e-2
            ),
        ),
        guide_rail=guide,
    )
    assert res_ok.status == "certified"
    assert res_ok.regularity_certified
    assert res_ok.model is not None

    # Rotating a rectangle along a straight spine preserves exact cross-sectional area at every z!
    measure = brep_mass_properties(res_ok.model, relative_tolerance=1.0e-5)
    assert measure.status == ("certified",)
    np.testing.assert_allclose(float(measure.volume[0]), 0.08 * 4.0, rtol=1.0e-2)


def test_sweep_twisted_and_tapered_laws() -> None:
    # 1x1 square (area 1.0) swept along z in [0, 4] with twist pi/2 and end_scale 0.5.
    # At height z, cross-section area is (1 - 0.5*(z/4))^2, so exact volume:
    # int_0^4 (1 - z/8)^2 dz = 4 * (1 + 0.5 + 0.25) / 3 = 7/3.
    profile = ProfileLoop.polygon(
        np.asarray(((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)), dtype=np.float64)
    )
    spine = ExactLineCurve((0.0, 0.0, 0.0), (0.0, 0.0, 4.0))
    result = brep_sweep(
        profile,
        spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="rotation_minimizing",
            twist_radians=0.5 * math.pi,
            end_scale=0.5,
            capped=True,
            approximation_policy=_policy(
                position_tolerance=2.0e-3, angular_tolerance=5.0e-2
            ),
        ),
    )
    assert result.status == "certified"
    assert result.regularity_certified
    assert result.model is not None

    measure = brep_mass_properties(result.model, relative_tolerance=1.0e-5)
    assert measure.status == ("certified",)
    np.testing.assert_allclose(float(measure.volume[0]), 7.0 / 3.0, rtol=2.0e-2)


def test_sweep_piecewise_g0_l_spine_miter_and_round_corners() -> None:
    # 1x1 square swept along 90-degree L-spine: (0,0,0) -> (5,0,0) -> (5,5,0).
    profile = ProfileLoop.polygon(
        np.asarray(((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)), dtype=np.float64)
    )
    l_spine = (
        ExactLineCurve((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)),
        ExactLineCurve((5.0, 0.0, 0.0), (5.0, 5.0, 0.0)),
    )

    # 1. Exact mitered sweep (no approximation policy required).
    miter = brep_sweep(
        profile,
        l_spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="rotation_minimizing",
            corner_mode="miter",
            capped=True,
        ),
    )
    assert miter.status == "certified"
    assert miter.regularity_certified
    assert miter.model is not None
    assert len(miter.surface_patches) == 2

    mp_miter = brep_mass_properties(miter.model, relative_tolerance=1.0e-8)
    assert mp_miter.status == ("certified",)
    assert mp_miter.exact == (True,)
    # Exact mitered L-pipe volume = area (1.0) * (5.0 + 5.0) = 10.0!
    np.testing.assert_allclose(float(mp_miter.volume[0]), 10.0, rtol=0.0, atol=1.0e-12)

    # 2. Certified round-corner sweep (3 patches: leg1 + quarter-torus arc + leg2).
    rounded = brep_sweep(
        profile,
        l_spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="rotation_minimizing",
            corner_mode="round",
            capped=True,
            approximation_policy=_policy(
                position_tolerance=2.0e-3, angular_tolerance=5.0e-2
            ),
        ),
    )
    assert rounded.status == "certified"
    assert rounded.regularity_certified
    assert rounded.model is not None
    assert len(rounded.surface_patches) == 3

    mp_round = brep_mass_properties(rounded.model, relative_tolerance=1.0e-5)
    assert mp_round.status == ("certified",)
    # Rounding removes the outer corner excess, so round volume < miter volume (10.0).
    assert 8.5 < float(mp_round.volume[0]) < 10.0


def test_regularity_refusal_tight_radius_sweep_detects_cusp() -> None:
    # Profile radius R_profile = 1.0 swept along circular arc with R_spine = 0.5 < R_profile!
    # The inner wall passes through the center of curvature causing a true surface cusp/fold
    # where S_v == 0 and |S_u x S_v| == 0. Continuous interval certification MUST fail closed!
    profile = ProfileLoop.polygon(
        np.asarray(((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)), dtype=np.float64)
    )
    tight_arc = (
        CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5),
        0.0,
        0.5 * math.pi,
    )
    result = brep_sweep(
        profile,
        tight_arc,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="fixed_direction",
            fixed_direction=jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
            capped=True,
            approximation_policy=_policy(
                position_tolerance=5.0e-3, angular_tolerance=0.1
            ),
        ),
    )
    assert result.status != "certified"
    assert not result.regularity_certified
    assert result.model is None
    assert result.minimum_jacobian_lower_bound == 0.0
    assert result.evidence is not None
    assert not result.evidence.regularity_certified
    assert result.evidence.status == "refused"


def test_regularity_refusal_folded_ruled_loft() -> None:
    # Lofting between opposite-oriented (180-deg twisted) squares with align_seams=False
    # passes through a zero-area pinch plane at v = 0.5 -> continuous interval refusal!
    s0 = PlanarProfile(
        ProfilePlane(origin=(0.0, 0.0, 0.0)),
        ProfileLoop.polygon(
            np.asarray(
                ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)), dtype=np.float64
            )
        ),
    )
    s1 = PlanarProfile(
        ProfilePlane(origin=(0.0, 0.0, 2.0)),
        ProfileLoop.polygon(
            np.asarray(
                ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)), dtype=np.float64
            )
        ),
    )
    result = brep_loft(
        (s0, s1),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(ruled=True, closed=False, align_seams=False),
    )
    assert result.status != "certified"
    assert not result.regularity_certified
    assert result.model is None


def test_fixed_topology_jax_jvp_differentiation_through_control_points() -> None:
    # Verify exact forward-mode JAX JVP differentiation through constructed surface control points.
    s0 = _square_profile(1.0, 0.0)
    s1 = _square_profile(1.5, 1.5)
    s2 = _square_profile(1.0, 3.0)
    result = brep_loft(
        (s0, s1, s2),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(
            parameterization="uniform",
            closed=True,
            approximation_policy=_policy(),
        ),
    )
    assert result.status == "certified"
    assert result.evidence is not None
    assert result.evidence.differentiable_fixed_topology

    patch = result.surface_patches[0]
    uv = jnp.asarray(((0.25, 0.3), (0.6, 0.7), (0.85, 0.5)), dtype=jnp.float64)
    ctrl0 = patch.control_points
    direction = jnp.linspace(0.1, 0.5, ctrl0.size, dtype=jnp.float64).reshape(ctrl0.shape)

    def eval_surface(ctrl: jax.Array) -> jax.Array:
        updated = eqx.tree_at(lambda p: p.control_points, patch, ctrl)
        return updated.evaluate(uv)

    primal, jvp_tangent = jax.jvp(eval_surface, (ctrl0,), (direction,))
    eps = 1.0e-6
    fd_tangent = (
        eval_surface(ctrl0 + eps * direction) - eval_surface(ctrl0 - eps * direction)
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        np.asarray(primal, dtype=np.float64),
        np.asarray(patch.evaluate(uv), dtype=np.float64),
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        np.asarray(jvp_tangent, dtype=np.float64),
        np.asarray(fd_tangent, dtype=np.float64),
        rtol=1.0e-6,
        atol=1.0e-8,
    )

    # Also verify certify_surface_regularity directly on the certified patch.
    ok, min_jac, reason = certify_surface_regularity(patch)
    assert ok
    assert min_jac > 0.0
    assert reason == ""


def test_spec_validation_rejects_invalid_selectors_and_parameters() -> None:
    with pytest.raises(ValueError):
        BRepLoftSpec(parameterization="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        BRepLoftSpec(start_continuity="C3")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        BRepSweepSpec(frame="fixed_direction", fixed_direction=None)
    with pytest.raises(ValueError):
        BRepSweepSpec(end_scale=0.0)
    with pytest.raises(ValueError):
        BRepSweepSpec(corner_mode="bevel")  # ty: ignore[invalid-argument-type]


def test_g2_continuity_loft_smooth_and_certified() -> None:
    s0 = _square_profile(1.0, 0.0)
    s1 = _square_profile(1.3, 2.5)
    result = brep_loft(
        (s0, s1),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(
            closed=True,
            start_continuity="G2",
            end_continuity="G2",
            start_tangent=jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
            end_tangent=jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
            approximation_policy=_policy(max_degree=5),
        ),
    )
    assert result.status == "certified"
    assert result.regularity_certified
    assert result.surface_patches[0].v_degree == 5
    assert result.model is not None
    measure = brep_mass_properties(result.model, relative_tolerance=1.0e-6)
    assert measure.status == ("certified",)
    assert float(measure.volume[0]) > 10.0


def test_single_guide_rail_gordon_loft_and_open_shell_sweep() -> None:
    knots1 = np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64)
    w1 = np.ones((2,), dtype=np.float64)
    sec0 = BSplineCurve(
        np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)), dtype=np.float64), w1, knots1, 1
    )
    sec1 = BSplineCurve(
        np.asarray(((0.0, 2.0, 0.0), (2.0, 2.0, 0.0)), dtype=np.float64), w1, knots1, 1
    )
    knots2 = np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64)
    guide = BSplineCurve(
        np.asarray(((0.0, 0.0, 0.0), (0.0, 1.0, 0.8), (0.0, 2.0, 0.0)), dtype=np.float64),
        np.ones((3,), dtype=np.float64),
        knots2,
        2,
    )
    loft = brep_loft(
        (sec0, sec1),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(closed=False, approximation_policy=_policy()),
        guide_rails=(guide,),
    )
    assert loft.status == "certified"
    assert loft.regularity_certified
    ts = jnp.linspace(0.0, 1.0, 17, dtype=jnp.float64)
    uv_g = jnp.stack((jnp.zeros_like(ts), ts), axis=-1)
    np.testing.assert_allclose(
        np.asarray(loft.surface_patches[0].evaluate(uv_g), dtype=np.float64),
        np.asarray(guide.evaluate(ts), dtype=np.float64),
        atol=1.0e-12,
    )

    # Open-shell sweep with curved spine requires policy and builds faceless-solid shell.
    arc = (
        CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 3.0),
        0.0,
        0.5 * math.pi,
    )
    open_prof = LineCurve((0.0, -0.3), (0.0, 0.6))
    refused = brep_sweep(
        open_prof,
        arc,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(capped=False),
    )
    assert refused.status == "unsupported"

    open_res = brep_sweep(
        open_prof,
        arc,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            frame="rotation_minimizing",
            capped=False,
            approximation_policy=_policy(
                position_tolerance=2.0e-3, angular_tolerance=5.0e-2
            ),
        ),
    )
    assert open_res.status == "certified"
    assert open_res.regularity_certified
    assert open_res.model is not None
    assert open_res.model.geometry.topology.num_solids == 0
    assert open_res.model.geometry.topology.num_faces == 1
