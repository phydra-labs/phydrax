#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.discretization.particle import (
    AbstractSPHSmoothingKernel,
    AdaptiveParticleState,
    CubicSplineSPHKernel,
    DenseBipartiteParticleNeighborhoodPlan,
    flat_wall_kernel_integral,
    He2014SurfaceTensionPlan,
    HybridCharacteristicOutletPlan,
    ImplicitSurfaceTensionSolver,
    Jeske2023ImplicitSurfaceTensionPlan,
    MDBC2BoundaryPlan,
    ParticleSetPlan,
    query_sdf_curvature,
    SDFCurvatureQuery,
    SplitPattern3D,
    TubeMapBoundaryPlan,
    VacondioAdaptiveParticlePlan,
    WaveRelaxationZonePlan,
    WendlandC2SPHKernel,
)


pytestmark = pytest.mark.strict_jax


def _disk_particles_2d(radius: float, spacing: float) -> Array:
    coords = np.arange(-radius, radius + 0.5 * spacing, spacing, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    pts = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    keep = np.sum(pts * pts, axis=-1) <= (radius + 1e-12) ** 2
    return jnp.asarray(pts[keep], dtype=jnp.float64)


def _sphere_particles_3d(radius: float, spacing: float) -> Array:
    coords = np.arange(-radius, radius + 0.5 * spacing, spacing, dtype=np.float64)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    pts = np.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), axis=-1)
    keep = np.sum(pts * pts, axis=-1) <= (radius + 1e-12) ** 2
    return jnp.asarray(pts[keep], dtype=jnp.float64)


def _quadrature_boundary_integral_2d(
    point: np.ndarray,
    solid_predicate: np.ndarray,
    grid_points: np.ndarray,
    cell_area: float,
    kernel: AbstractSPHSmoothingKernel,
    h: float,
) -> tuple[float, np.ndarray]:
    solid_pts = grid_points[solid_predicate]
    disp = point[None, :] - solid_pts
    dist = np.sqrt(np.sum(disp * disp, axis=-1))
    inside = dist < float(kernel.support_radius(h))
    disp_in = jnp.asarray(disp[inside], dtype=jnp.float64)
    dist_in = jnp.asarray(dist[inside], dtype=jnp.float64)
    w_vals = np.asarray(kernel.value(dist_in, h), dtype=np.float64)
    grad_vals = np.asarray(kernel.gradient(disp_in, dist_in, h), dtype=np.float64)
    return float(np.sum(w_vals) * cell_area), np.sum(grad_vals, axis=0) * cell_area


def _exact_radial_solid_integral(
    dimension: int,
    radius: float,
    phi: float,
    outside_obstacle: bool,
    kernel: AbstractSPHSmoothingKernel,
    h: float,
) -> tuple[float, float]:
    """High-order polar/spherical quadrature for circle (2D) or sphere (3D) solid wall."""
    r_supp = float(kernel.support_radius(h))
    gl_t, gl_w = np.polynomial.legendre.leggauss(48)
    if outside_obstacle:
        rx = radius + phi
        ry_lo, ry_hi = rx - r_supp, radius
        n_radial = 1.0
    else:
        rx = radius - phi
        ry_lo, ry_hi = radius, rx + r_supp
        n_radial = -1.0
    ry_nodes = 0.5 * (ry_hi - ry_lo) * gl_t + 0.5 * (ry_hi + ry_lo)
    ry_weights = 0.5 * (ry_hi - ry_lo) * gl_w
    vb = 0.0
    gn = 0.0
    for ry, wry in zip(ry_nodes, ry_weights, strict=True):
        cos_max = (rx * rx + ry * ry - r_supp * r_supp) / (2.0 * rx * ry)
        th_max = float(np.arccos(np.clip(cos_max, -1.0, 1.0)))
        th_nodes = 0.5 * th_max * (gl_t + 1.0)
        th_weights = 0.5 * th_max * gl_w
        dist = np.sqrt(
            np.maximum(rx * rx + ry * ry - 2.0 * rx * ry * np.cos(th_nodes), 1e-30)
        )
        dist_j = jnp.asarray(dist, dtype=jnp.float64)
        w_vals = np.asarray(kernel.value(dist_j, h), dtype=np.float64)
        dw_vals = np.asarray(kernel.radial_derivative(dist_j, h), dtype=np.float64)
        dir_n = n_radial * (rx - ry * np.cos(th_nodes)) / dist
        if dimension == 2:
            vb += float(wry * 2.0 * np.sum(th_weights * w_vals) * ry)
            gn += float(wry * 2.0 * np.sum(th_weights * dw_vals * dir_n) * ry)
        else:
            sin_th = np.sin(th_nodes)
            vb += float(
                wry * 2.0 * np.pi * np.sum(th_weights * w_vals * sin_th) * ry * ry
            )
            gn += float(
                wry
                * 2.0
                * np.pi
                * np.sum(th_weights * dw_vals * dir_n * sin_th)
                * ry
                * ry
            )
    return vb, gn


# ---------------------------------------------------------------------------
# 1. TubeMapBoundaryPlan & SDFCurvatureQuery tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kernel_cls", "dimension"),
    [
        pytest.param(WendlandC2SPHKernel, 2, id="wendland-2d"),
        pytest.param(CubicSplineSPHKernel, 2, id="cubic-2d"),
        pytest.param(WendlandC2SPHKernel, 3, id="wendland-3d"),
        pytest.param(CubicSplineSPHKernel, 3, id="cubic-3d"),
    ],
)
def test_tube_map_flat_wall_matches_high_res_quadrature_and_analytic_poly(
    kernel_cls: type[WendlandC2SPHKernel] | type[CubicSplineSPHKernel],
    dimension: int,
) -> None:
    kernel = kernel_cls(dimension)
    h = 0.25
    plan = TubeMapBoundaryPlan(kernel, h, reference_density=1000.0, mode="tube-map")
    vol_plan = TubeMapBoundaryPlan(kernel, h, reference_density=1000.0, mode="volume-map")

    # Flat wall: phi(x) = x_0 > 0 in fluid, x_0 < 0 in solid.
    def flat_sdf(point: Array) -> Array:
        return point[0]

    phis = jnp.asarray([0.0, 0.1, 0.25, 0.4, 0.6], dtype=jnp.float64)
    pts = jnp.zeros((phis.shape[0], dimension), dtype=jnp.float64).at[:, 0].set(phis)

    res_tube = plan.evaluate(pts, sdf=flat_sdf)
    res_vol = vol_plan.evaluate(pts, sdf=flat_sdf)
    flat_v, flat_dv = flat_wall_kernel_integral(kernel, phis, h)

    assert bool(res_tube.successful)
    assert bool(res_vol.successful)
    np.testing.assert_allclose(res_tube.kernel_integral, flat_v, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(res_vol.kernel_integral, flat_v, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(
        res_tube.kernel_gradient[:, 0], flat_dv, rtol=1e-11, atol=1e-12
    )
    # Half-space integral at phi = 0 is exactly 0.5; outside support (phi >= 2h = 0.5) is 0.
    np.testing.assert_allclose(res_tube.kernel_integral[0], 0.5, atol=1e-13)
    np.testing.assert_allclose(res_tube.kernel_integral[-1], 0.0, atol=1e-15)
    np.testing.assert_allclose(
        res_tube.boundary_density, 1000.0 * res_tube.kernel_integral, rtol=1e-13
    )

    if dimension == 2:
        # Independent 2D boundary-particle quadrature check at phi = 0.15.
        test_pt = np.array([0.15, 0.0], dtype=np.float64)
        dx = 0.004
        xs = np.arange(-0.6, 0.0, dx, dtype=np.float64) + 0.5 * dx
        ys = np.arange(-0.6, 0.6, dx, dtype=np.float64) + 0.5 * dx
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        grid = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
        vb_quad, grad_quad = _quadrature_boundary_integral_2d(
            test_pt, np.ones((grid.shape[0],), dtype=np.bool_), grid, dx * dx, kernel, h
        )
        res_pt = plan.evaluate(jnp.asarray(test_pt[None, :]), sdf=flat_sdf)
        np.testing.assert_allclose(res_pt.kernel_integral[0], vb_quad, rtol=1e-4)
        np.testing.assert_allclose(
            res_pt.kernel_gradient[0], grad_quad, rtol=1e-4, atol=1e-4
        )


@pytest.mark.parametrize(
    ("dimension", "outside_obstacle"),
    [
        pytest.param(2, True, id="2d-cylinder-outside"),
        pytest.param(2, False, id="2d-cylinder-cavity"),
        pytest.param(3, True, id="3d-sphere-outside"),
        pytest.param(3, False, id="3d-sphere-cavity"),
    ],
)
def test_tube_map_curved_cylinder_and_sphere_matches_exact_quadrature(
    dimension: int,
    outside_obstacle: bool,
) -> None:
    kernel = WendlandC2SPHKernel(dimension)
    h = 0.3
    radius = 2.0
    phi_val = 0.22
    plan = TubeMapBoundaryPlan(kernel, h, quadrature_order=24, mode="tube-map")
    vol_plan = TubeMapBoundaryPlan(kernel, h, quadrature_order=24, mode="volume-map")

    def sdf(point: Array) -> Array:
        r = jnp.sqrt(jnp.sum(point * point))
        return (r - radius) if outside_obstacle else (radius - r)

    r_point = (radius + phi_val) if outside_obstacle else (radius - phi_val)
    pt = jnp.zeros((1, dimension), dtype=jnp.float64).at[0, 0].set(r_point)

    res_tube = plan.evaluate(pt, sdf=sdf)
    res_vol = vol_plan.evaluate(pt, sdf=sdf)
    vb_exact, gn_exact = _exact_radial_solid_integral(
        dimension, radius, phi_val, outside_obstacle, kernel, h
    )

    expected_sign = -1.0 if outside_obstacle else 1.0
    expected_mean_h = expected_sign / r_point
    expected_gauss_k = 0.0 if dimension == 2 else 1.0 / (r_point * r_point)

    assert bool(res_tube.successful)
    np.testing.assert_allclose(res_tube.query.signed_distance[0], phi_val, atol=1e-14)
    np.testing.assert_allclose(
        res_tube.query.mean_curvature[0], expected_mean_h, rtol=1e-12
    )
    np.testing.assert_allclose(
        res_tube.query.gaussian_curvature[0], expected_gauss_k, rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(res_tube.kernel_integral[0], vb_exact, rtol=1e-11)
    expected_grad = (
        jnp.zeros((dimension,), dtype=jnp.float64)
        .at[0]
        .set(gn_exact * (1.0 if outside_obstacle else -1.0))
    )
    np.testing.assert_allclose(
        res_tube.kernel_gradient[0], expected_grad, rtol=1e-10, atol=1e-12
    )

    # Curvature-corrected tube map is strictly more accurate than curvature-blind volume map.
    tube_err = abs(float(res_tube.kernel_integral[0]) - vb_exact)
    vol_err = abs(float(res_vol.kernel_integral[0]) - vb_exact)
    assert tube_err < 1e-8 * vol_err

    # Verify SDFCurvatureQuery.from_arrays reproduces identical result.
    direct_query = SDFCurvatureQuery.from_arrays(
        res_tube.query.signed_distance,
        res_tube.query.normal,
        res_tube.query.mean_curvature,
        res_tube.query.gaussian_curvature,
    )
    res_direct = plan.evaluate(pt, query=direct_query)
    np.testing.assert_allclose(
        res_direct.kernel_integral, res_tube.kernel_integral, rtol=1e-13, atol=1e-14
    )


def test_tube_map_end_to_end_autodiff_position_and_sdf_radius_parameter() -> None:
    """Verify jax.grad wrt both fluid position x and SDF radius matches central FD < 1e-6."""
    kernel = WendlandC2SPHKernel(3)
    h = 0.3
    plan = TubeMapBoundaryPlan(kernel, h, quadrature_order=20, mode="tube-map")

    def eval_vb_sum(positions: Array, radius: Array) -> Array:
        def sphere_sdf(point: Array) -> Array:
            return jnp.sqrt(jnp.sum(point * point)) - radius

        result = plan.evaluate(positions, sdf=sphere_sdf)
        return jnp.sum(result.kernel_integral)

    pos0 = jnp.asarray([[2.25, 0.1, -0.05], [-1.6, 1.55, 0.2]], dtype=jnp.float64)
    rad0 = jnp.asarray(2.0, dtype=jnp.float64)
    grad_pos, grad_rad = jax.jit(jax.grad(eval_vb_sum, argnums=(0, 1)))(pos0, rad0)

    eps = 1e-6
    fd_rad = (eval_vb_sum(pos0, rad0 + eps) - eval_vb_sum(pos0, rad0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(grad_rad, fd_rad, rtol=1e-6, atol=1e-7)

    fd_pos = np.zeros_like(np.asarray(pos0))
    for i in range(pos0.shape[0]):
        for a in range(pos0.shape[1]):
            delta = jnp.zeros_like(pos0).at[i, a].set(eps)
            fd_pos[i, a] = float(
                (eval_vb_sum(pos0 + delta, rad0) - eval_vb_sum(pos0 - delta, rad0))
                / (2.0 * eps)
            )
    np.testing.assert_allclose(grad_pos, fd_pos, rtol=1e-6, atol=1e-7)

    # Also check analytic kernel_gradient matches exact jax.grad(V_b)(x)!
    res = plan.evaluate(pos0, sdf=lambda p: jnp.sqrt(jnp.sum(p * p)) - rad0)
    np.testing.assert_allclose(res.kernel_gradient, grad_pos, rtol=1e-8, atol=1e-9)


def test_tube_map_focal_surface_singularity_guard_and_volume_map_forces() -> None:
    kernel = WendlandC2SPHKernel(3)
    h = 0.4
    plan = TubeMapBoundaryPlan(
        kernel, h, reference_density=1000.0, kinematic_viscosity=0.05, mode="tube-map"
    )

    # Tiny solid sphere of radius 0.25 with support radius R = 0.8: focal center lies inside support!
    def tiny_sphere(point: Array) -> Array:
        return jnp.sqrt(jnp.sum(point * point)) - jnp.asarray(0.25, dtype=point.dtype)

    pts_near_focal = jnp.asarray([[0.4, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=jnp.float64)
    res_focal = plan.evaluate(pts_near_focal, sdf=tiny_sphere)
    assert not bool(res_focal.admissible[0])
    assert bool(res_focal.admissible[1])
    assert not bool(res_focal.successful)
    assert bool(jnp.all(jnp.isfinite(res_focal.kernel_integral)))
    assert bool(jnp.all(jnp.isfinite(res_focal.kernel_gradient)))

    # Volume-map mode virtual contact point, boundary volume, and wall forces on flat wall.
    vol_plan = TubeMapBoundaryPlan(
        kernel, h, reference_density=1000.0, kinematic_viscosity=0.05, mode="volume-map"
    )
    pts_flat = jnp.asarray([[0.15, 0.5, -0.2]], dtype=jnp.float64)
    res_force = vol_plan.evaluate(
        pts_flat,
        sdf=lambda p: p[0],
        fluid_mass=jnp.asarray([1.0], dtype=jnp.float64),
        fluid_density=jnp.asarray([1000.0], dtype=jnp.float64),
        fluid_pressure=jnp.asarray([500.0], dtype=jnp.float64),
        fluid_velocity=jnp.asarray([[0.0, 2.0, 0.0]], dtype=jnp.float64),
    )
    assert bool(res_force.successful)
    np.testing.assert_allclose(
        res_force.contact_position[0], [0.0, 0.5, -0.2], atol=1e-14
    )
    w0 = float(kernel.value(jnp.asarray(0.0, dtype=jnp.float64), h))
    np.testing.assert_allclose(
        res_force.boundary_volume[0], res_force.kernel_integral[0] / w0, rtol=1e-13
    )
    assert res_force.pressure_force is not None
    assert res_force.viscous_force is not None
    assert res_force.total_force is not None
    # Positive pressure pushes fluid away from wall (+x); no-slip viscosity opposes +y tangential motion.
    assert float(res_force.pressure_force[0, 0]) > 0.0
    assert float(res_force.viscous_force[0, 1]) < 0.0


# ---------------------------------------------------------------------------
# 2. MDBC2BoundaryPlan tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dimension", [pytest.param(2, id="2d"), pytest.param(3, id="3d")]
)
def test_mdbc2_exact_linear_field_recovery_and_bipartite_equivalence(
    dimension: int,
) -> None:
    kernel = WendlandC2SPHKernel(dimension)
    spacing = 0.1
    h = 1.5 * spacing
    plan = MDBC2BoundaryPlan(
        kernel,
        h,
        max_condition=1e3,
        min_completeness=0.5,
        reference_density=1000.0,
        reference_pressure=0.0,
    )

    # Regular fluid lattice in x_0 > 0 covering the ghost node neighborhood thoroughly.
    if dimension == 2:
        xs = np.arange(0.05, 0.85, spacing, dtype=np.float64)
        ys = np.arange(-0.4, 0.45, spacing, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        fluid_pos = jnp.asarray(np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1))
        grad_rho_true = jnp.asarray([12.5, -7.25], dtype=jnp.float64)
        grad_p_true = jnp.asarray([-9810.0, 420.0], dtype=jnp.float64)
        b_pos = jnp.asarray([[-0.05, 0.0], [-0.15, 0.05]], dtype=jnp.float64)
        b_norm = jnp.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=jnp.float64)
        b_dist = jnp.asarray([0.25, 0.35], dtype=jnp.float64)
    else:
        xs = np.arange(0.05, 0.75, spacing, dtype=np.float64)
        ys = np.arange(-0.35, 0.4, spacing, dtype=np.float64)
        zs = np.arange(-0.35, 0.4, spacing, dtype=np.float64)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        fluid_pos = jnp.asarray(
            np.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), axis=-1)
        )
        grad_rho_true = jnp.asarray([8.0, -3.0, 5.5], dtype=jnp.float64)
        grad_p_true = jnp.asarray([-9810.0, 150.0, -240.0], dtype=jnp.float64)
        b_pos = jnp.asarray([[-0.05, 0.0, 0.0]], dtype=jnp.float64)
        b_norm = jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64)
        b_dist = jnp.asarray([0.22], dtype=jnp.float64)

    fluid_vol = jnp.full((fluid_pos.shape[0],), spacing**dimension, dtype=jnp.float64)
    rho0 = 1000.0
    p0 = 5000.0
    fluid_rho = rho0 + jnp.sum(fluid_pos * grad_rho_true[None, :], axis=-1)
    fluid_p = p0 + jnp.sum(fluid_pos * grad_p_true[None, :], axis=-1)

    res = plan.evaluate(b_pos, b_norm, b_dist, fluid_pos, fluid_vol, fluid_rho, fluid_p)
    expected_rho = rho0 + jnp.sum(b_pos * grad_rho_true[None, :], axis=-1)
    expected_p = p0 + jnp.sum(b_pos * grad_p_true[None, :], axis=-1)

    assert bool(res.successful)
    assert bool(jnp.all(res.taylor_active))
    assert not bool(jnp.any(res.conditioning_failed))
    assert not bool(jnp.any(res.submergence_failed))
    np.testing.assert_allclose(res.density, expected_rho, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res.pressure, expected_p, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(
        res.pressure_gradient,
        jnp.broadcast_to(grad_p_true[None, :], res.pressure_gradient.shape),
        rtol=1e-10,
        atol=1e-9,
    )

    if dimension == 2:
        # Verify identical output through BipartiteNeighborhoodState (target=fluid, source=boundary).
        fluid_disc = ParticleSetPlan(
            jnp.arange(fluid_pos.shape[0], dtype=jnp.int32),
            fluid_vol,
            ambient_dimension=2,
            name="fluid",
        ).prepare()
        wall_disc = ParticleSetPlan(
            jnp.arange(b_pos.shape[0], dtype=jnp.int32),
            jnp.ones((b_pos.shape[0],), dtype=jnp.float64),
            ambient_dimension=2,
            name="wall",
        ).prepare()
        bipartite = DenseBipartiteParticleNeighborhoodPlan(
            fluid_pos.shape[0] * b_pos.shape[0]
        ).prepare(
            fluid_disc,
            wall_disc,
            target_population_id="fluid",
            source_population_id="wall",
        )
        rel_state = bipartite.build(fluid_pos, res.ghost_positions)
        res_bip = plan.evaluate(
            b_pos,
            b_norm,
            b_dist,
            fluid_pos,
            fluid_vol,
            fluid_rho,
            fluid_p,
            relation_state=rel_state,
        )
        np.testing.assert_allclose(res_bip.density, res.density, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res_bip.pressure, res.pressure, rtol=1e-12, atol=1e-11)


def test_mdbc2_conditioning_and_submergence_gates_fallback_to_hydrostatic_shepard() -> (
    None
):
    kernel = WendlandC2SPHKernel(2)
    h = 0.2
    gravity = jnp.asarray([0.0, -9.81], dtype=jnp.float64)
    plan = MDBC2BoundaryPlan(
        kernel,
        h,
        max_condition=50.0,
        min_completeness=0.5,
        reference_density=1000.0,
        reference_pressure=101325.0,
    )

    # Boundary particle 0: collinear fluid neighbors (rank-deficient / ill-conditioned Taylor system).
    # Boundary particle 1: only 1 distant neighbor -> under-submerged (completeness < 0.5).
    # Boundary particle 2: zero fluid neighbors -> falls back to reference_density / reference_pressure.
    b_pos = jnp.asarray(
        [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]],
        dtype=jnp.float64,
    )
    b_norm = jnp.asarray([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=jnp.float64)
    b_dist = jnp.asarray([0.05, 0.05, 0.05], dtype=jnp.float64)

    # Collinear points along y = 0.1 (ghost 0 is at (0, 0.1)) -> zero spread in y -> singular!
    collinear_x = np.linspace(-0.2, 0.2, 7, dtype=np.float64)
    collinear_pts = np.stack((collinear_x, np.full_like(collinear_x, 0.1)), axis=-1)
    sparse_pt = np.array([[5.0, 0.25]], dtype=np.float64)
    fluid_pos = jnp.asarray(np.concatenate((collinear_pts, sparse_pt), axis=0))
    fluid_vol = jnp.full((fluid_pos.shape[0],), 0.015, dtype=jnp.float64)
    fluid_rho = jnp.full((fluid_pos.shape[0],), 1000.0, dtype=jnp.float64)
    # Exact hydrostatic pressure field p(x, y) = 2000 - 1000 * 9.81 * y.
    fluid_p = 2000.0 + fluid_rho * jnp.sum(fluid_pos * gravity[None, :], axis=-1)

    res = plan.evaluate(
        b_pos, b_norm, b_dist, fluid_pos, fluid_vol, fluid_rho, fluid_p, gravity=gravity
    )
    assert bool(res.successful)
    assert not bool(jnp.any(res.taylor_active))
    assert bool(res.conditioning_failed[0])
    assert bool(res.submergence_failed[1])
    assert bool(res.submergence_failed[2])
    # Hydrostatic Shepard fallback recovers exact hydrostatic pressure at y = 0 (2000 Pa)!
    np.testing.assert_allclose(res.pressure[0], 2000.0, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(res.pressure[1], 2000.0, rtol=1e-12, atol=1e-10)
    # Isolated dry boundary particle falls back to reference atmospheric pressure & density.
    np.testing.assert_allclose(res.pressure[2], 101325.0, atol=1e-12)
    np.testing.assert_allclose(res.density[2], 1000.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. HybridCharacteristicOutletPlan tests
# ---------------------------------------------------------------------------


def test_hybrid_characteristic_outlet_attenuates_acoustic_reflection_below_5_percent() -> (
    None
):
    """1D acoustic pulse hitting outlet: hybrid characteristic reflects < 5% vs 100% for rigid/fixed-p."""
    rho0 = 1000.0
    c0 = 20.0
    z0 = rho0 * c0
    n_cells = 120
    dx = 0.05
    dt = 0.4 * dx / c0
    x = (np.arange(n_cells, dtype=np.float64) + 0.5) * dx
    outlet = HybridCharacteristicOutletPlan(
        [1.0],
        reference_density=rho0,
        sound_speed=c0,
        reference_pressure=0.0,
        reference_velocity=0.0,
        energy_threshold=1e-6,
    )

    def run_wave_tube(bc_kind: str) -> float:
        # Pure right-going Gaussian acoustic pulse: dp = +rho0 * c0 * du.
        pulse_u = 0.05 * np.exp(-(((x - 2.5) / 0.35) ** 2))
        p = jnp.asarray(z0 * pulse_u, dtype=jnp.float64)
        u = jnp.asarray(pulse_u, dtype=jnp.float64)
        initial_energy = float(jnp.sum(0.5 * (p * p / (rho0 * c0 * c0) + rho0 * u * u)))

        # Upwind characteristic (Riemann) 1D linear acoustics scheme.
        steps = 260
        for _ in range(steps):
            j_plus = p / z0 + u
            j_minus = p / z0 - u
            cfl = c0 * dt / dx
            j_plus_next = j_plus.at[1:].set(j_plus[1:] - cfl * (j_plus[1:] - j_plus[:-1]))
            j_plus_next = j_plus_next.at[0].set(0.0)
            j_minus_next = j_minus.at[:-1].set(
                j_minus[:-1] + cfl * (j_minus[1:] - j_minus[:-1])
            )
            p = 0.5 * z0 * (j_plus_next + j_minus_next)
            u = 0.5 * (j_plus_next - j_minus_next)
            if bc_kind == "fixed-pressure":
                p = p.at[-1].set(0.0)
            elif bc_kind == "rigid":
                u = u.at[-1].set(0.0)
            else:
                out = outlet.apply(p[-1:], u[-1:, None])
                p = p.at[-1].set(out.pressure[0])
                u = u.at[-1].set(out.velocity[0, 0])

        final_energy = float(jnp.sum(0.5 * (p * p / (rho0 * c0 * c0) + rho0 * u * u)))
        return float(np.sqrt(final_energy / initial_energy))

    refl_hybrid = run_wave_tube("hybrid")
    refl_fixed_p = run_wave_tube("fixed-pressure")
    refl_rigid = run_wave_tube("rigid")

    assert refl_hybrid < 0.05
    assert refl_fixed_p > 0.7
    assert refl_rigid > 0.7
    assert refl_hybrid < 0.1 * refl_fixed_p


def test_hybrid_characteristic_outlet_calm_relaxation_and_tangential_preservation() -> (
    None
):
    outlet = HybridCharacteristicOutletPlan(
        [1.0, 0.0],
        reference_density=1000.0,
        sound_speed=10.0,
        reference_pressure=100.0,
        reference_velocity=1.5,
        energy_threshold=1.0,
        relaxation_factor=0.8,
    )
    # Particle 0: strong acoustic wave (E_acu >> E_thr) -> characteristic gate ~ 1, J2_out ~ 0.
    # Particle 1: calm perturbation (E_acu << E_thr) -> gate ~ 0, relaxes toward p_ref/v_ref.
    # Particle 2: masked out -> untouched.
    p = jnp.asarray([100.0 + 10000.0 * 0.5, 100.05, 500.0], dtype=jnp.float64)
    v = jnp.asarray([[1.5 + 0.5, 3.0], [1.5001, -2.5], [4.0, 1.0]], dtype=jnp.float64)
    mask = jnp.asarray([True, True, False], dtype=jnp.bool_)
    res = outlet.apply(p, v, mask=mask)

    assert bool(res.successful)
    assert float(res.characteristic_gate[0]) > 0.99
    assert abs(float(res.reflected_invariant[0])) < 1e-3
    assert float(res.characteristic_gate[1]) < 1e-6
    np.testing.assert_allclose(res.pressure[1], 100.01, atol=1e-4)
    np.testing.assert_allclose(res.velocity[0, 1], 3.0, atol=1e-14)
    np.testing.assert_allclose(res.velocity[1, 1], -2.5, atol=1e-14)
    np.testing.assert_allclose(res.pressure[2], 500.0, atol=1e-14)
    np.testing.assert_allclose(res.velocity[2], [4.0, 1.0], atol=1e-14)


# ---------------------------------------------------------------------------
# 4. WaveRelaxationZonePlan tests
# ---------------------------------------------------------------------------


def test_wave_relaxation_zone_all_three_modes() -> None:
    positions = jnp.asarray(
        [[0.0, 0.0], [4.0, 0.0], [5.0, 0.0], [6.0, 0.0], [8.0, 0.0], [9.0, 0.0]],
        dtype=jnp.float64,
    )
    velocities = jnp.asarray(
        [[1.0, 0.2], [1.0, 0.2], [1.0, 0.2], [1.0, 0.2], [1.0, 0.2], [1.0, 0.2]],
        dtype=jnp.float64,
    )
    target_v = jnp.broadcast_to(
        jnp.asarray([[0.25, -0.1]], dtype=jnp.float64), velocities.shape
    )

    # Mode 1: tanh-relaxation across [4.0, 8.0]
    tanh_plan = WaveRelaxationZonePlan(
        "tanh-relaxation", 4.0, 8.0, direction=[1.0, 0.0], steepness=3.5
    )
    res_tanh = tanh_plan.apply(positions, velocities, target_velocities=target_v)
    assert bool(res_tanh.successful)
    np.testing.assert_allclose(res_tanh.velocity[:2], velocities[:2], atol=1e-14)
    np.testing.assert_allclose(res_tanh.velocity[4:], target_v[4:], atol=1e-14)
    # Monotonically increasing weight across the relaxation zone.
    weights = np.asarray(res_tanh.damping_weight)
    assert np.all(np.diff(weights) >= -1e-15)
    assert 0.45 < weights[3] < 0.55

    # Mode 2: exponential-sponge unconditional stability & monotonic kinetic energy decay
    sponge_plan = WaveRelaxationZonePlan(
        "exponential-sponge",
        4.0,
        8.0,
        direction=[1.0, 0.0],
        damping_coefficient=10.0,
        exponent=2.0,
    )
    res_sponge = sponge_plan.apply(positions, velocities, step_size=0.1)
    assert bool(res_sponge.successful)
    assert float(res_sponge.energy_ratio) < 1.0
    np.testing.assert_allclose(res_sponge.velocity[:2], velocities[:2], atol=1e-14)
    # Huge timestep dt = 1e5 must remain strictly non-oscillatory (same sign, bounded amplitude).
    res_huge = sponge_plan.apply(positions, velocities, step_size=1e5)
    assert bool(res_huge.successful)
    assert bool(jnp.all(res_huge.velocity[:, 0] >= 0.0))
    assert bool(jnp.all(res_huge.velocity[:, 0] <= velocities[:, 0] + 1e-15))
    assert float(res_huge.velocity[-1, 0]) < 1e-5

    # Mode 3: active-absorption (AWAS) exact paddle velocity response
    g_val = 9.81
    depth = 1.25
    awas_plan = WaveRelaxationZonePlan(
        "active-absorption",
        4.0,
        8.0,
        direction=[1.0, 0.0],
        gravity=g_val,
        water_depth=depth,
    )
    eta_meas = jnp.full((positions.shape[0],), 0.12, dtype=jnp.float64)
    eta_targ = jnp.full((positions.shape[0],), 0.04, dtype=jnp.float64)
    res_awas = awas_plan.apply(
        positions,
        velocities,
        target_velocities=target_v,
        measured_elevation=eta_meas,
        target_elevation=eta_targ,
    )
    assert bool(res_awas.successful)
    assert res_awas.piston_velocity is not None
    expected_u_piston = 0.25 - np.sqrt(g_val / depth) * (0.12 - 0.04)
    np.testing.assert_allclose(res_awas.piston_velocity, expected_u_piston, rtol=1e-13)
    # Outside zone unchanged, inside zone updated to u_piston along wave axis.
    np.testing.assert_allclose(res_awas.velocity[:2], velocities[:2], atol=1e-14)
    np.testing.assert_allclose(res_awas.velocity[2:, 0], expected_u_piston, rtol=1e-13)
    np.testing.assert_allclose(res_awas.velocity[2:, 1], velocities[2:, 1], atol=1e-14)


# ---------------------------------------------------------------------------
# 5. VacondioAdaptiveParticlePlan tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dimension", "pattern_3d", "expected_daughters"),
    [
        pytest.param(2, "cubic-9", 7, id="2d-hex-7"),
        pytest.param(3, "tetra-5", 5, id="3d-tetra-5"),
        pytest.param(3, "cubic-9", 9, id="3d-cubic-9"),
        pytest.param(3, "fcc-13", 13, id="3d-fcc-13"),
    ],
)
def test_vacondio_fixed_capacity_split_conservation_and_l2_density_accuracy(
    dimension: int,
    pattern_3d: SplitPattern3D,
    expected_daughters: int,
) -> None:
    plan = VacondioAdaptiveParticlePlan(dimension, pattern_3d=pattern_3d)
    capacity = 32
    pos = np.zeros((capacity, dimension), dtype=np.float64)
    vel = np.zeros((capacity, dimension), dtype=np.float64)
    masses = np.zeros((capacity,), dtype=np.float64)
    hs = np.ones((capacity,), dtype=np.float64)
    active = np.zeros((capacity,), dtype=np.bool_)

    # Place 2 active particles; split particle 0, keep particle 1 untouched.
    pos[0] = np.linspace(0.2, 0.2 * dimension, dimension)
    pos[1] = np.linspace(-1.0, -1.0 * dimension, dimension)
    vel[0] = np.linspace(1.5, -0.5, dimension)
    vel[1] = np.linspace(-0.3, 0.9, dimension)
    masses[0] = 2.4
    masses[1] = 1.1
    hs[0] = 0.4
    hs[1] = 0.5
    active[:2] = True

    state = AdaptiveParticleState(pos, vel, masses, hs, active)
    split_mask = jnp.zeros((capacity,), dtype=jnp.bool_).at[0].set(True)

    # Compile strictly under jax.jit to verify fixed-capacity XLA compatibility.
    res = jax.jit(plan.split)(state, split_mask)
    assert bool(res.successful)
    assert not bool(res.pool_overflow)
    assert int(res.split_count) == 1
    assert int(res.active_count) == 1 + expected_daughters
    assert float(res.mass_conservation_error) < 1e-13
    assert float(res.momentum_conservation_error) < 1e-13

    # Exact center-of-mass preservation!
    com_before = jnp.sum(
        jnp.where(state.active_mask, state.masses, 0.0)[:, None] * state.positions, axis=0
    ) / jnp.sum(jnp.where(state.active_mask, state.masses, 0.0))
    com_after = jnp.sum(
        jnp.where(res.state.active_mask, res.state.masses, 0.0)[:, None]
        * res.state.positions,
        axis=0,
    ) / jnp.sum(jnp.where(res.state.active_mask, res.state.masses, 0.0))
    np.testing.assert_allclose(com_after, com_before, atol=1e-13)

    # L2 density-field approximation error of split particle 0 vs parent kernel < 5%
    # and strictly better than a non-optimal splitting distance (eps = 0.9).
    if dimension == 2:
        grid_1d = np.linspace(-1.0, 1.0, 61, dtype=np.float64)
        gx, gy = np.meshgrid(grid_1d, grid_1d, indexing="ij")
        eval_pts = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1) + pos[0]
    else:
        grid_1d = np.linspace(-0.9, 0.9, 25, dtype=np.float64)
        gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
        eval_pts = (
            np.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), axis=-1) + pos[0]
        )

    def field_from_state(st: AdaptiveParticleState, exclude_idx: int) -> np.ndarray:
        act = np.asarray(st.active_mask, dtype=np.bool_).copy()
        act[exclude_idx] = False
        p_act = np.asarray(st.positions)[act]
        m_act = np.asarray(st.masses)[act]
        h_act = np.asarray(st.smoothing_lengths)[act]
        total = np.zeros((eval_pts.shape[0],), dtype=np.float64)
        for p_i, m_i, h_i in zip(p_act, m_act, h_act, strict=True):
            r = np.sqrt(np.sum((eval_pts - p_i[None, :]) ** 2, axis=-1))
            total += m_i * np.asarray(
                plan.kernel.value(jnp.asarray(r), h_i), dtype=np.float64
            )
        return total

    rho_parent = field_from_state(state, exclude_idx=1)
    rho_opt = field_from_state(res.state, exclude_idx=1)
    bad_plan = VacondioAdaptiveParticlePlan(
        dimension, pattern_3d=pattern_3d, split_distance_factor=0.9, smoothing_ratio=0.6
    )
    rho_bad = field_from_state(bad_plan.split(state, split_mask).state, exclude_idx=1)
    rel_l2_opt = float(np.linalg.norm(rho_opt - rho_parent) / np.linalg.norm(rho_parent))
    rel_l2_bad = float(np.linalg.norm(rho_bad - rho_parent) / np.linalg.norm(rho_parent))
    assert rel_l2_opt < 0.05
    assert rel_l2_opt < 0.25 * rel_l2_bad


def test_vacondio_coalescing_and_fail_closed_pool_overflow() -> None:
    plan = VacondioAdaptiveParticlePlan(2, max_coalesce_distance=1.5)
    capacity = 10
    pos = np.zeros((capacity, 2), dtype=np.float64)
    vel = np.zeros((capacity, 2), dtype=np.float64)
    masses = np.zeros((capacity,), dtype=np.float64)
    hs = np.full((capacity,), 0.4, dtype=np.float64)
    active = np.zeros((capacity,), dtype=np.bool_)

    # Two close pairs (0, 1) and (2, 3), plus one distant particle 4.
    pos[:5] = [[0.0, 0.0], [0.2, 0.0], [3.0, 0.0], [3.0, 0.25], [8.0, 8.0]]
    vel[:5] = [[1.0, 0.5], [-0.4, 0.2], [0.0, 2.0], [0.5, -1.0], [0.3, 0.3]]
    masses[:5] = [1.0, 2.0, 1.5, 1.5, 0.8]
    active[:5] = True

    state = AdaptiveParticleState(pos, vel, masses, hs, active)
    coal_mask = jnp.asarray(active, dtype=jnp.bool_)
    res_coal = jax.jit(plan.coalesce)(state, coal_mask)

    assert bool(res_coal.successful)
    assert int(res_coal.coalesce_count) == 2
    assert int(res_coal.active_count) == 3
    assert float(res_coal.mass_conservation_error) < 1e-13
    assert float(res_coal.momentum_conservation_error) < 1e-13
    # Verify exact COM and merged L2 smoothing length h* > h for separated pair (0, 1).
    np.testing.assert_allclose(res_coal.state.masses[0], 3.0, atol=1e-14)
    np.testing.assert_allclose(res_coal.state.positions[0], [0.4 / 3.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(
        res_coal.state.velocities[0], [(1.0 - 0.8) / 3.0, (0.5 + 0.4) / 3.0], atol=1e-14
    )
    assert float(res_coal.state.smoothing_lengths[0]) > 0.4

    # Pool overflow test: capacity = 10, 5 active => 5 free slots, splitting 1 parent needs 6 free slots!
    split_mask = jnp.zeros((capacity,), dtype=jnp.bool_).at[0].set(True)
    res_overflow = plan.split(state, split_mask)
    assert bool(res_overflow.pool_overflow)
    assert not bool(res_overflow.successful)
    assert int(res_overflow.needed_slots) == 6
    assert int(res_overflow.available_slots) == 5
    assert int(res_overflow.split_count) == 0
    assert float(res_overflow.mass_conservation_error) < 1e-14
    np.testing.assert_allclose(res_overflow.state.positions, state.positions, atol=1e-15)

    # Combined adapt(): coalescing first frees 2 slots (5 -> 7 free), enabling the 1->7 split!
    res_adapt = plan.adapt(
        state,
        jnp.zeros((capacity,), dtype=jnp.bool_).at[4].set(True),
        coal_mask,
    )
    assert bool(res_adapt.successful)
    assert not bool(res_adapt.pool_overflow)
    assert int(res_adapt.coalesce_count) == 2
    assert int(res_adapt.split_count) == 1
    assert int(res_adapt.active_count) == 9
    assert float(res_adapt.mass_conservation_error) < 1e-13
    assert float(res_adapt.momentum_conservation_error) < 1e-13


# ---------------------------------------------------------------------------
# 6. He2014SurfaceTensionPlan & Jeske2023ImplicitSurfaceTensionPlan tests
# ---------------------------------------------------------------------------


def test_he2014_surface_tension_conservation_inward_pull_and_laplace_scaling() -> None:
    sigma = 0.0728
    dx = 0.05
    h = 1.3 * dx
    rho0 = 1000.0
    plan_2d = He2014SurfaceTensionPlan(WendlandC2SPHKernel(2), h, sigma)

    laplace_pressures: list[float] = []
    for radius in (0.4, 0.8):
        pts = _disk_particles_2d(radius, dx)
        count = pts.shape[0]
        masses = jnp.full((count,), rho0 * dx * dx, dtype=jnp.float64)
        density = jnp.full((count,), rho0, dtype=jnp.float64)
        res = plan_2d.evaluate(pts, masses, density)

        assert bool(res.successful)
        # Strict linear-momentum conservation (sum F == 0) to machine precision.
        assert float(jnp.linalg.norm(res.net_force)) < 1e-13
        # Strict angular-momentum conservation (sum x x F == 0) to machine precision.
        torque = jnp.sum(pts[:, 0] * res.force[:, 1] - pts[:, 1] * res.force[:, 0])
        assert abs(float(torque)) < 1e-13
        # Surface particles pulled strictly inward.
        radii = jnp.sqrt(jnp.sum(pts * pts, axis=-1))
        outer = radii > 0.85 * radius
        radial_dot = jnp.sum(
            res.force[outer] * (pts[outer] / radii[outer, None]), axis=-1
        )
        assert float(jnp.mean(radial_dot)) < 0.0
        assert float(res.virial_laplace_pressure) > 0.0
        laplace_pressures.append(float(res.virial_laplace_pressure))

    # Laplace pressure scales inversely with droplet radius: dp(0.4) / dp(0.8) ~ 2.0.
    ratio = laplace_pressures[0] / laplace_pressures[1]
    assert 1.7 < ratio < 2.3

    # 3D spherical droplet check.
    dx3 = 0.12
    h3 = 1.3 * dx3
    pts3 = _sphere_particles_3d(0.45, dx3)
    plan_3d = He2014SurfaceTensionPlan(WendlandC2SPHKernel(3), h3, sigma)
    m3 = jnp.full((pts3.shape[0],), rho0 * (dx3**3), dtype=jnp.float64)
    rho3 = jnp.full((pts3.shape[0],), rho0, dtype=jnp.float64)
    res3 = plan_3d.evaluate(pts3, m3, rho3)
    assert bool(res3.successful)
    assert float(jnp.linalg.norm(res3.net_force)) < 1e-13
    assert float(res3.virial_laplace_pressure) > 0.0


@pytest.mark.parametrize(
    "solver", [pytest.param("cg", id="cg"), pytest.param("gmres", id="gmres")]
)
def test_jeske2023_implicit_surface_tension_spd_conservation_and_10x_cfl_stability(
    solver: ImplicitSurfaceTensionSolver,
) -> None:
    sigma = 0.5
    dx = 0.08
    h = 1.3 * dx
    rho0 = 1000.0
    pts = _disk_particles_2d(0.32, dx)
    count = pts.shape[0]
    # Use slight mass variation across particles to verify exact SPD with variable masses.
    masses = jnp.full((count,), rho0 * dx * dx, dtype=jnp.float64) * (
        1.0 + 0.05 * jnp.sin(jnp.arange(count, dtype=jnp.float64))
    )
    density = jnp.full((count,), rho0, dtype=jnp.float64)
    vel0 = jnp.zeros_like(pts)

    plan = Jeske2023ImplicitSurfaceTensionPlan(
        WendlandC2SPHKernel(2),
        h,
        sigma,
        solver=solver,
        relative_tolerance=1e-11,
        absolute_tolerance=1e-13,
        maximum_iterations=500,
    )
    dt_cap = float(plan.capillary_timestep(rho0))
    dt_large = 10.0 * dt_cap

    # Verify matrix-free operator is strictly symmetric positive definite on small subset.
    op_small, _, _ = plan.build_operator(pts[:12], masses[:12], density[:12], dt_large)
    basis_small = jnp.eye(pts[:12].size, dtype=jnp.float64)
    dense_mat = np.asarray(
        jax.vmap(lambda e: op_small.mv(e.reshape(pts[:12].shape)).reshape((-1,)))(
            basis_small
        ).T,
        dtype=np.float64,
    )
    np.testing.assert_allclose(dense_mat, dense_mat.T, atol=1e-13)
    min_eig = float(np.min(np.linalg.eigvalsh(dense_mat)))
    assert min_eig > 0.0

    # Single step at 10x explicit capillary CFL: converged, conservative, inward droplet pull.
    res = plan.step(pts, vel0, masses, density, dt_large)
    assert bool(res.successful)
    assert bool(res.solve_result.successful)
    assert float(jnp.linalg.norm(res.net_force)) < 1e-13
    radii = jnp.sqrt(jnp.sum(pts * pts, axis=-1))
    outer = radii > 0.8 * 0.32
    radial_vel = jnp.sum(res.velocity[outer] * (pts[outer] / radii[outer, None]), axis=-1)
    assert float(jnp.mean(radial_vel)) < 0.0

    # Multi-step unconditional stability at 10x capillary CFL vs explicit Euler blowup!
    if solver == "cg":
        op_init, _, _ = plan.build_operator(pts, masses, density, dt_large)
        x_imp, v_imp = pts, vel0
        x_exp, v_exp = pts, vel0
        for _ in range(5):
            # Compute current step's SPD Laplacian operator L^n and verify exact
            # backward-Euler discrete energy dissipation for each step.
            op_step, _, surf_e_before = plan.build_operator(
                x_imp, masses, density, dt_large
            )
            ke_before = 0.5 * float(jnp.sum(masses[:, None] * v_imp**2))
            step_res = plan.step(x_imp, v_imp, masses, density, dt_large)
            assert bool(step_res.successful)
            assert bool(jnp.all(jnp.isfinite(step_res.position)))
            assert float(jnp.linalg.norm(step_res.net_force)) < 1e-13
            ke_after = 0.5 * float(jnp.sum(masses[:, None] * step_res.velocity**2))
            # Evaluate 0.5 * sigma * <x^{n+1}, L^n x^{n+1}> using the step's operator.
            sigma_l_x_next = (
                op_step.mv(step_res.position) - masses[:, None] * step_res.position
            ) / (dt_large**2)
            surf_e_after = 0.5 * float(jnp.sum(step_res.position * sigma_l_x_next))
            assert (ke_after + surf_e_after) <= (ke_before + float(surf_e_before)) + 1e-10
            x_imp, v_imp = step_res.position, step_res.velocity

            # Explicit Euler step at the exact same 10x capillary CFL timestep!
            lap_x = (op_init.mv(x_exp) - masses[:, None] * x_exp) / (dt_large**2)
            v_exp = v_exp + dt_large * (-lap_x / masses[:, None])
            x_exp = x_exp + dt_large * v_exp

        # Explicit Euler blows up catastrophically by orders of magnitude at 10x dt_cap,
        # while Jeske2023 implicit solver stays bounded and strictly energy-dissipative!
        explicit_ke = 0.5 * float(jnp.sum(masses[:, None] * v_exp**2))
        implicit_ke = 0.5 * float(jnp.sum(masses[:, None] * v_imp**2))
        assert explicit_ke > 1e6 * max(implicit_ke, 1e-12)
        # Droplet radius contracts smoothly without blowing up.
        assert float(jnp.max(jnp.sqrt(jnp.sum(x_imp * x_imp, axis=-1)))) < 0.35


# ---------------------------------------------------------------------------
# 7. Fail-closed constructor and input validation tests
# ---------------------------------------------------------------------------


def test_wave1_plans_fail_closed_on_invalid_inputs() -> None:
    kernel_2d = WendlandC2SPHKernel(2)
    with pytest.raises(ValueError, match="mode"):
        TubeMapBoundaryPlan(kernel_2d, 0.2, mode="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="smoothing_length"):
        TubeMapBoundaryPlan(kernel_2d, -0.1)
    with pytest.raises(ValueError, match="max_condition"):
        MDBC2BoundaryPlan(kernel_2d, 0.2, max_condition=0.5)
    with pytest.raises(ValueError, match="outward_normal"):
        HybridCharacteristicOutletPlan([0.0, 0.0])
    with pytest.raises(ValueError, match="mode"):
        WaveRelaxationZonePlan("invalid", 0.0, 1.0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="pattern_3d"):
        VacondioAdaptiveParticlePlan(3, pattern_3d="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="solver"):
        Jeske2023ImplicitSurfaceTensionPlan(
            kernel_2d,
            0.2,
            0.1,
            solver="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="exactly one"):
        TubeMapBoundaryPlan(kernel_2d, 0.2).evaluate(jnp.zeros((1, 2), dtype=jnp.float64))
    with pytest.raises(ValueError, match="step_size"):
        WaveRelaxationZonePlan("exponential-sponge", 0.0, 1.0).apply(
            jnp.zeros((2, 2), dtype=jnp.float64), jnp.zeros((2, 2), dtype=jnp.float64)
        )
    with pytest.raises(ValueError, match="measured_elevation"):
        WaveRelaxationZonePlan("active-absorption", 0.0, 1.0).apply(
            jnp.zeros((2, 2), dtype=jnp.float64), jnp.zeros((2, 2), dtype=jnp.float64)
        )
    with pytest.raises(TypeError, match="sdf"):
        query_sdf_curvature(123, jnp.zeros((1, 2), dtype=jnp.float64))  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# 8. Wave 1B Audit Regression Tests (Jeske Flat Slab & Laplace, He2014 Calibration,
#    Hybrid Outlet FP32 Overflow, MDBC2 Smooth Gate & Singular AD)
# ---------------------------------------------------------------------------


def test_jeske2023_flat_slab_zero_traction_and_young_laplace_pressure() -> None:
    sigma = 1.0
    rho0 = 1000.0

    # 1. 2D flat slab (kappa == 0) must produce ZERO surface-tension traction on its flat faces!
    dx = 0.05
    h = 1.5 * dx
    xs = np.arange(-0.4, 0.4 + 0.5 * dx, dx, dtype=np.float64)
    ys = np.arange(-0.6, 0.6 + 0.5 * dx, dx, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    slab_pts = jnp.asarray(np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1))
    slab_m = jnp.full((slab_pts.shape[0],), rho0 * dx**2, dtype=jnp.float64)
    slab_rho = jnp.full((slab_pts.shape[0],), rho0, dtype=jnp.float64)
    plan_2d = Jeske2023ImplicitSurfaceTensionPlan(WendlandC2SPHKernel(2), h, sigma)
    dt_small = jnp.asarray(1.0e-5, dtype=jnp.float64)
    res_slab = plan_2d.step(
        slab_pts, jnp.zeros_like(slab_pts), slab_m, slab_rho, dt_small
    )
    assert bool(res_slab.successful)
    flat_face = (jnp.abs(slab_pts[:, 0]) > 0.35) & (jnp.abs(slab_pts[:, 1]) < 0.35)
    assert int(jnp.sum(flat_face)) > 0
    assert float(jnp.max(jnp.abs(res_slab.force[flat_face]))) < 1e-11

    # 2. 2D circular disk (R = 0.5): virial Young-Laplace pressure matches sigma / R = 2.0!
    disk_pts = _disk_particles_2d(0.5, dx)
    disk_m = jnp.full((disk_pts.shape[0],), rho0 * dx**2, dtype=jnp.float64)
    disk_rho = jnp.full((disk_pts.shape[0],), rho0, dtype=jnp.float64)
    res_disk = plan_2d.step(
        disk_pts, jnp.zeros_like(disk_pts), disk_m, disk_rho, dt_small
    )
    assert bool(res_disk.successful)
    vol_2d = float(jnp.sum(disk_m / disk_rho))
    dp_2d = float(-jnp.sum(disk_pts * res_disk.force)) / (2.0 * vol_2d)
    np.testing.assert_allclose(dp_2d, sigma / 0.5, rtol=0.10)

    # 3. 3D sphere (R = 0.5): virial Young-Laplace pressure matches 2 * sigma / R = 4.0!
    dx3 = 0.08
    h3 = 1.5 * dx3
    sphere_pts = _sphere_particles_3d(0.5, dx3)
    sphere_m = jnp.full((sphere_pts.shape[0],), rho0 * dx3**3, dtype=jnp.float64)
    sphere_rho = jnp.full((sphere_pts.shape[0],), rho0, dtype=jnp.float64)
    plan_3d = Jeske2023ImplicitSurfaceTensionPlan(WendlandC2SPHKernel(3), h3, sigma)
    res_sphere = plan_3d.step(
        sphere_pts, jnp.zeros_like(sphere_pts), sphere_m, sphere_rho, dt_small
    )
    assert bool(res_sphere.successful)
    vol_3d = float(jnp.sum(sphere_m / sphere_rho))
    dp_3d = float(-jnp.sum(sphere_pts * res_sphere.force)) / (3.0 * vol_3d)
    np.testing.assert_allclose(dp_3d, 2.0 * sigma / 0.5, rtol=0.20)


def test_he2014_surface_tension_calibrated_energy_and_laplace_accuracy() -> None:
    sigma = 1.0
    radius = 0.5
    dx = 0.025
    h = 1.5 * dx
    rho0 = 1000.0
    pts = _disk_particles_2d(radius, dx)
    masses = jnp.full((pts.shape[0],), rho0 * dx**2, dtype=jnp.float64)
    density = jnp.full((pts.shape[0],), rho0, dtype=jnp.float64)
    plan = He2014SurfaceTensionPlan(WendlandC2SPHKernel(2), h, sigma)
    res = plan.evaluate(pts, masses, density)
    assert bool(res.successful)
    # Calibrated total surface energy matches 2*pi*R*sigma within 5% (previously +12.4%),
    # and calibrated virial Laplace pressure matches sigma/R within 5% (previously -26.3%).
    np.testing.assert_allclose(
        float(res.total_surface_energy), 2.0 * np.pi * radius * sigma, rtol=0.05
    )
    np.testing.assert_allclose(
        float(res.virial_laplace_pressure), sigma / radius, rtol=0.05
    )


def test_hybrid_characteristic_outlet_float32_extreme_pressure_no_overflow() -> None:
    outlet = HybridCharacteristicOutletPlan(
        [1.0, 0.0],
        reference_density=1000.0,
        sound_speed=20.0,
        reference_pressure=0.0,
        reference_velocity=0.0,
        energy_threshold=1.0e-6,
    )
    p_extreme = jnp.asarray([1.0e13], dtype=jnp.float32)
    v_extreme = jnp.asarray([[1.0, 0.5]], dtype=jnp.float32)
    res = outlet.apply(p_extreme, v_extreme)
    assert bool(res.successful)
    assert res.pressure.dtype == jnp.float32
    assert res.characteristic_gate.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(res.pressure)))
    assert bool(jnp.all(jnp.isfinite(res.velocity)))
    np.testing.assert_allclose(
        np.asarray(res.characteristic_gate),
        np.asarray([1.0], dtype=np.float32),
        atol=1e-6,
    )


def test_mdbc2_smooth_transition_gradient_scaling_and_singular_ad_safety() -> None:
    kernel = WendlandC2SPHKernel(2)
    h = 0.2
    plan = MDBC2BoundaryPlan(
        kernel,
        h,
        max_condition=50.0,
        min_completeness=0.5,
        transition_width=0.2,
        reference_density=1000.0,
        reference_pressure=0.0,
    )
    # Collinear fluid neighbors => rank-deficient singular Taylor matrix (gate_weight == 0).
    b_pos = jnp.asarray([[0.0, 0.0]], dtype=jnp.float64)
    b_norm = jnp.asarray([[0.0, 1.0]], dtype=jnp.float64)
    b_dist = jnp.asarray([0.05], dtype=jnp.float64)
    xs = np.linspace(-0.2, 0.2, 7, dtype=np.float64)
    fluid_pos = jnp.asarray(np.stack((xs, np.full_like(xs, 0.1)), axis=-1))
    fluid_vol = jnp.full((fluid_pos.shape[0],), 0.015, dtype=jnp.float64)
    fluid_rho = jnp.full((fluid_pos.shape[0],), 1000.0, dtype=jnp.float64)
    fluid_p = jnp.full((fluid_pos.shape[0],), 2500.0, dtype=jnp.float64)

    res = plan.evaluate(b_pos, b_norm, b_dist, fluid_pos, fluid_vol, fluid_rho, fluid_p)
    assert bool(res.successful)
    assert float(res.gate_weight[0]) == 0.0
    np.testing.assert_allclose(np.asarray(res.pressure_gradient), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(res.density_gradient), 0.0, atol=1e-15)

    # Reverse-mode AD on singular row must produce zero NaNs (no 0 * NaN leakage!).
    g_p, g_rho = jax.grad(
        lambda p, r: jnp.sum(
            plan.evaluate(b_pos, b_norm, b_dist, fluid_pos, fluid_vol, r, p).pressure
            + plan.evaluate(b_pos, b_norm, b_dist, fluid_pos, fluid_vol, r, p).density
        ),
        argnums=(0, 1),
    )(fluid_p, fluid_rho)
    assert bool(jnp.all(jnp.isfinite(g_p)))
    assert bool(jnp.all(jnp.isfinite(g_rho)))
