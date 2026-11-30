#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for multi-fidelity BEM/MRS <-> LBM/MAC-IBM hydrodynamic defect correction."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
import phydrax.geometry as geom
from phydrax import config as pxconfig
from phydrax.discretization.lattice_boltzmann import (
    BGKCollisionPlan,
    D3Q19,
    GuoForcingPlan,
    ImmersedBoundaryForcingPlan,
    LatticeBoltzmannBoundaryPlan,
    LatticeBoltzmannGeometrySnapshot,
    LatticeBoltzmannMethodPlan,
    LatticeBoltzmannPlan,
    LatticeBoltzmannRuntimeParameters,
    LatticeBoltzmannScaling,
    PreparedLatticeBoltzmannDynamics,
)
from phydrax.operators.integral.layer_potential._confined_stokes3d import (
    CircularTubeStokesWall3D,
    FreeSpaceStokesWall3D,
    generate_unit_tube_stokes_table,
    PlaneWallBlakeKernel3D,
)
from phydrax.operators.integral.layer_potential._regularized_stokes3d import (
    RegularizedStokesKernel3D,
)
from phydrax.solver._hydrodynamic_defect_correction import (
    _extrapolate_wall_velocity_defect_with_status,
    _scaled_resistance_rel_change,
    _spread_cosine_point_forces,
    _trilinear_interpolate_grid_velocity,
    ConfinedDefectCorrectionPlan,
    ConfinedDefectCorrectionResult,
    DefectCorrectionShellSpec,
    evaluate_mrs_free_velocity,
    extrapolate_wall_velocity_defect,
    fibonacci_sphere_directions,
    make_analytical_wall_velocity_solver,
    make_lbm_walled_velocity_solver,
)
from phydrax.solver._ib_lbm_rigid import ib_lbm_acceleration
from phydrax.solver._stokes_hydrodynamics import MRSHydrodynamicResistancePlan


def _sphere_mrs_plan(
    radius: float,
    viscosity: float,
    *,
    spacing: float = 0.25,
    quadrature_refinement: int = 2,
    blob_ratio: float = 0.2,
    formulation: str = "separated-quadrature",
    wall: PlaneWallBlakeKernel3D | CircularTubeStokesWall3D | None = None,
) -> MRSHydrodynamicResistancePlan:
    sphere = geom.Capsule((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, radius).compile()
    mode = (
        "separated-quadrature"
        if formulation == "separated-quadrature"
        else "quasi-uniform-voronoi"
    )
    disc = geom.SurfaceQuadraturePlan(
        spacing,
        mode=mode,
        quadrature_refinement=quadrature_refinement,
        chunk_size=32,
    ).prepare(sphere)
    return MRSHydrodynamicResistancePlan(
        sphere,
        disc,
        viscosity=viscosity,
        blob_ratio=blob_ratio,
        wall=wall,
        formulation="separated-quadrature"
        if formulation == "separated-quadrature"
        else "point-force",
    )


@pytest.mark.strict_jax
def test_extrapolate_wall_velocity_defect_cubic_exact_and_linear_control() -> None:
    ratios = jnp.asarray((1.25, 1.5, 1.75, 2.0, 2.5, 3.0), dtype=jnp.float64)
    xi = jnp.asarray(1.0, dtype=jnp.float64) / ratios

    # Exact cubic multipole expansion: c0 + c1*(a/R) + c2*(a/R)^2 + c3*(a/R)^3
    c0 = jnp.asarray((-0.12, 0.05, -0.30), dtype=jnp.float64)
    c1 = jnp.asarray((-0.45, 0.18, -0.62), dtype=jnp.float64)
    c2 = jnp.asarray((0.35, -0.22, 0.48), dtype=jnp.float64)
    c3 = jnp.asarray((-0.28, 0.31, -0.41), dtype=jnp.float64)
    expected_at_body = c0 + c1 + c2 + c3

    shell_defects = (
        c0[None, :]
        + xi[:, None] * c1[None, :]
        + (xi * xi)[:, None] * c2[None, :]
        + (xi * xi * xi)[:, None] * c3[None, :]
    )

    extrap_cubic, residual_cubic = extrapolate_wall_velocity_defect(
        shell_defects, ratios, polynomial_order=3
    )
    assert extrap_cubic.shape == (3,)
    assert residual_cubic.shape == ()
    np.testing.assert_allclose(
        np.asarray(extrap_cubic),
        np.asarray(expected_at_body),
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    assert float(residual_cubic) < 1.0e-13

    # Batched multi-column defects (M, 3, 2) preserve trailing axes identically
    batched = jnp.stack((shell_defects, -2.0 * shell_defects), axis=-1)
    extrap_batch, residual_batch = extrapolate_wall_velocity_defect(
        batched, ratios, polynomial_order=3
    )
    assert extrap_batch.shape == (3, 2)
    np.testing.assert_allclose(
        np.asarray(extrap_batch[:, 0]),
        np.asarray(expected_at_body),
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    np.testing.assert_allclose(
        np.asarray(extrap_batch[:, 1]),
        np.asarray(-2.0 * expected_at_body),
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    assert float(residual_batch) < 1.0e-13

    # Planted linear-only control (polynomial_order=1) fails to capture cubic stresslet/dipole terms
    extrap_linear, residual_linear = extrapolate_wall_velocity_defect(
        shell_defects, ratios, polynomial_order=1
    )
    linear_err = float(jnp.linalg.norm(extrap_linear - expected_at_body))
    assert linear_err > 5.0e-2
    assert float(residual_linear) > 5.0e-3

    # Underdetermined polynomial order is refused
    with pytest.raises(ValueError, match="polynomial_order"):
        extrapolate_wall_velocity_defect(shell_defects, ratios, polynomial_order=6)
    with pytest.raises(ValueError, match="nonnegative"):
        extrapolate_wall_velocity_defect(shell_defects, ratios, polynomial_order=-1)


@pytest.mark.strict_jax
def test_evaluate_mrs_free_velocity_chunking_and_stokeslet_agreement() -> None:
    mu = 1.3
    eps = 0.08
    dirs = fibonacci_sphere_directions(37)
    eval_pts = 1.6 * dirs + jnp.asarray((0.1, -0.2, 0.3), dtype=jnp.float64)[None, :]
    src_pts = 0.5 * fibonacci_sphere_directions(16)
    forces = jnp.stack(
        (
            jnp.linspace(-0.4, 0.7, 16, dtype=jnp.float64),
            jnp.linspace(0.5, -0.3, 16, dtype=jnp.float64),
            jnp.linspace(0.1, 0.9, 16, dtype=jnp.float64),
        ),
        axis=-1,
    )

    kernel = RegularizedStokesKernel3D(mu, eps)
    blocks = kernel.stokeslet(eval_pts, src_pts)
    expected = jnp.sum(blocks * forces[None, :, None, :], axis=(1, 3))

    direct = evaluate_mrs_free_velocity(
        eval_pts, src_pts, forces, mu, eps, chunk_size=128
    )
    chunked = evaluate_mrs_free_velocity(eval_pts, src_pts, forces, mu, eps, chunk_size=7)
    np.testing.assert_allclose(
        np.asarray(direct), np.asarray(expected), rtol=1.0e-13, atol=1.0e-14
    )
    np.testing.assert_allclose(
        np.asarray(chunked), np.asarray(direct), rtol=1.0e-14, atol=1.0e-14
    )

    # Multi-RHS batched force evaluation
    forces_batch = jnp.stack((forces, 0.5 * forces), axis=-1)
    batched = evaluate_mrs_free_velocity(
        eval_pts, src_pts, forces_batch, mu, eps, chunk_size=10
    )
    assert batched.shape == (37, 3, 2)
    np.testing.assert_allclose(
        np.asarray(batched[:, :, 0]), np.asarray(direct), rtol=1.0e-14
    )
    np.testing.assert_allclose(
        np.asarray(batched[:, :, 1]), np.asarray(0.5 * direct), rtol=1.0e-14
    )

    # Analytical wall solver with FreeSpaceStokesWall3D reproduces free velocity identically
    free_oracle = make_analytical_wall_velocity_solver(
        FreeSpaceStokesWall3D(), mu, eps, chunk_size=11
    )
    u_oracle = free_oracle(src_pts, forces, eval_pts)
    np.testing.assert_allclose(
        np.asarray(u_oracle), np.asarray(direct), rtol=1.0e-14, atol=1.0e-14
    )


@pytest.mark.strict_jax
def test_plane_wall_blake_defect_correction_convergence_and_naive_control() -> None:
    mu = 1.0
    a = 0.5
    wall_plane = PlaneWallBlakeKernel3D(
        jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
    )
    plan_free = _sphere_mrs_plan(a, mu, spacing=0.25, quadrature_refinement=2)
    plan_direct = _sphere_mrs_plan(
        a, mu, spacing=0.25, quadrature_refinement=2, wall=wall_plane
    )
    eps = plan_free.body_cache.evaluate().blob_radius
    oracle = make_analytical_wall_velocity_solver(wall_plane, mu, eps)

    # 1. Moderate confinement h / a = 2.5: geometric convergence in < 10 iterations
    pos_25 = jnp.asarray((0.0, 0.0, 2.5 * a), dtype=jnp.float64)
    rot = jnp.eye(3, dtype=jnp.float64)
    shell_25 = DefectCorrectionShellSpec(
        a, (1.2, 1.4, 1.6, 1.8, 2.0, 2.2), num_directions=64, polynomial_order=3
    )
    dc_25 = ConfinedDefectCorrectionPlan(
        plan_free,
        shell_25,
        under_relaxation=0.9,
        max_iterations=12,
        relative_tolerance=1.0e-3,
        wall_backend="callable-walled-velocity",
    )
    res_25 = dc_25.solve_confined_resistance(pos_25, rot, oracle)
    dir_25 = plan_direct.evaluate(pos_25, rot)
    free_25 = plan_free.evaluate(pos_25, rot)

    assert isinstance(res_25, ConfinedDefectCorrectionResult)
    assert bool(res_25.converged)
    assert res_25.iteration_count < 10
    assert res_25.wall_backend == "callable-walled-velocity"
    assert bool(res_25.resistance_result.is_spd)
    assert bool(res_25.admissibility.globally_eligible)
    # Geometric contraction across active iterations; post-convergence slots are zero-padded.
    n_iter_25 = int(res_25.iteration_count)
    hist_25 = np.asarray(res_25.relative_change_history)
    active_hist_25 = hist_25[:n_iter_25]
    assert np.all(np.diff(active_hist_25) < 0.0)
    assert float(active_hist_25[-1]) < 1.0e-3
    assert np.all(hist_25[n_iter_25:] == 0.0)
    assert float(jnp.max(res_25.extrapolation_residuals)) < 1.0e-2

    r_dc_25 = np.asarray(res_25.resistance_result.resistance_6x6)
    r_dir_25 = np.asarray(dir_25.resistance_6x6)
    r_free_25 = np.asarray(free_25.resistance_6x6)
    assert abs(r_dc_25[0, 0] - r_dir_25[0, 0]) / r_dir_25[0, 0] < 0.015
    assert abs(r_dc_25[2, 2] - r_dir_25[2, 2]) / r_dir_25[2, 2] < 0.015

    # Faxen parallel & Brenner normal drag enhancement at h / a = 2.5
    lam_25 = 1.0 / 2.5
    faxen_par = 1.0 / (1.0 - (9.0 / 16.0) * lam_25 + (1.0 / 8.0) * (lam_25**3))
    brenner_perp = 1.0 / (1.0 - (9.0 / 8.0) * lam_25 + (1.0 / 2.0) * (lam_25**3))
    assert abs((r_dc_25[0, 0] / r_free_25[0, 0]) - faxen_par) / faxen_par < 0.05
    assert abs((r_dc_25[2, 2] / r_free_25[2, 2]) - brenner_perp) / brenner_perp < 0.08

    # 2. High confinement h / a = 2.0 + planted naive non-iterative control (max_iterations=1)
    pos_20 = jnp.asarray((0.0, 0.0, 2.0 * a), dtype=jnp.float64)
    shell_20 = DefectCorrectionShellSpec(
        a, (1.15, 1.3, 1.45, 1.6, 1.75, 1.9), num_directions=64, polynomial_order=3
    )
    dc_20 = ConfinedDefectCorrectionPlan(
        plan_free,
        shell_20,
        under_relaxation=1.0,
        max_iterations=12,
        relative_tolerance=1.0e-3,
    )
    dc_naive = ConfinedDefectCorrectionPlan(
        plan_free,
        shell_20,
        under_relaxation=1.0,
        max_iterations=1,
        relative_tolerance=1.0e-3,
    )
    u_const = jnp.asarray((0.35, -0.2, 0.5), dtype=jnp.float64)
    res_20 = dc_20.solve_confined_resistance(
        pos_20, rot, oracle, background_velocity_fn=lambda _x: u_const
    )
    res_naive = dc_naive.solve_confined_resistance(pos_20, rot, oracle)
    dir_20 = plan_direct.evaluate(pos_20, rot)

    assert bool(res_20.converged)
    assert res_20.iteration_count < 10
    assert bool(res_20.resistance_result.is_spd)
    assert bool(res_20.admissibility.globally_eligible)

    r_dc_20 = np.asarray(res_20.resistance_result.resistance_6x6)
    r_dir_20 = np.asarray(dir_20.resistance_6x6)
    r_naive_20 = np.asarray(res_naive.resistance_result.resistance_6x6)
    assert abs(r_dc_20[0, 0] - r_dir_20[0, 0]) / r_dir_20[0, 0] < 0.02
    assert abs(r_dc_20[2, 2] - r_dir_20[2, 2]) / r_dir_20[2, 2] < 0.05

    # Exact uniform-flow background wrench linearity: W_bg == R @ [u_const, 0]
    expected_bg = res_20.resistance_result.resistance_6x6 @ jnp.concatenate(
        (u_const, jnp.zeros((3,), dtype=jnp.float64))
    )
    np.testing.assert_allclose(
        np.asarray(res_20.resistance_result.background_wrench_6),
        np.asarray(expected_bg),
        rtol=1.0e-11,
        atol=1.0e-11,
    )

    # Naive 1-iteration control fails to converge and severely underestimates high-confinement drag
    assert not bool(res_naive.converged)
    assert res_naive.iteration_count == 1
    assert not bool(res_naive.admissibility.globally_eligible)
    naive_underest = (r_dc_20[2, 2] - r_naive_20[2, 2]) / r_dc_20[2, 2]
    assert naive_underest > 0.20

    # 3. Point-force MRS formulation also converges cleanly
    plan_pf = _sphere_mrs_plan(
        a,
        mu,
        spacing=0.35,
        quadrature_refinement=2,
        blob_ratio=0.45,
        formulation="point-force",
    )
    eps_pf = plan_pf.body_cache.evaluate().blob_radius
    oracle_pf = make_analytical_wall_velocity_solver(wall_plane, mu, eps_pf)
    dc_pf = ConfinedDefectCorrectionPlan(
        plan_pf,
        shell_25,
        under_relaxation=0.9,
        max_iterations=12,
        relative_tolerance=1.0e-3,
    )
    res_pf = dc_pf.solve_confined_resistance(pos_25, rot, oracle_pf)
    assert bool(res_pf.converged)
    assert bool(res_pf.resistance_result.is_spd)
    assert (
        float(res_pf.resistance_result.resistance_6x6[2, 2])
        > float(plan_pf.evaluate(pos_25, rot).resistance_6x6[2, 2]) * 1.5
    )


@pytest.mark.strict_jax
def test_circular_tube_bohlin_defect_correction_convergence() -> None:
    mu = 1.0
    a = 0.5
    r_tube = 2.5  # lam = a / R_tube = 0.2
    lam = a / r_tube

    table, _ = generate_unit_tube_stokes_table(
        rho_knots=np.linspace(0.0, 0.75, 7, dtype=np.float64),
        dphi_knots=np.linspace(0.0, math.pi, 7, dtype=np.float64),
        dz_knots=np.linspace(0.0, 2.0, 8, dtype=np.float64),
        n_max=8,
        n_k=24,
        verify=False,
    )
    wall_tube = CircularTubeStokesWall3D(
        jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
        r_tube,
        table=table,
    )
    plan_free = _sphere_mrs_plan(a, mu, spacing=0.25, quadrature_refinement=2)
    plan_direct = _sphere_mrs_plan(
        a, mu, spacing=0.25, quadrature_refinement=2, wall=wall_tube
    )
    eps = plan_free.body_cache.evaluate().blob_radius
    oracle = make_analytical_wall_velocity_solver(wall_tube, mu, eps)

    shell = DefectCorrectionShellSpec(
        a, (1.15, 1.3, 1.45, 1.6, 1.75, 1.9), num_directions=64, polynomial_order=3
    )
    dc_plan = ConfinedDefectCorrectionPlan(
        plan_free,
        shell,
        under_relaxation=1.0,
        max_iterations=12,
        relative_tolerance=1.0e-3,
    )
    dc_naive = ConfinedDefectCorrectionPlan(
        plan_free,
        shell,
        under_relaxation=1.0,
        max_iterations=1,
        relative_tolerance=1.0e-3,
    )

    pos = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64)
    rot = jnp.eye(3, dtype=jnp.float64)
    res_dc = dc_plan.solve_confined_resistance(pos, rot, oracle)
    res_naive = dc_naive.solve_confined_resistance(pos, rot, oracle)
    res_dir = plan_direct.evaluate(pos, rot)
    res_free = plan_free.evaluate(pos, rot)

    assert bool(res_dc.converged)
    assert res_dc.iteration_count < 10
    assert bool(res_dc.resistance_result.is_spd)
    assert bool(res_dc.admissibility.globally_eligible)
    n_iter_tube = int(res_dc.iteration_count)
    hist = np.asarray(res_dc.relative_change_history)
    assert np.all(np.diff(hist[:n_iter_tube]) < 0.0)
    assert np.all(hist[n_iter_tube:] == 0.0)

    r_dc = np.asarray(res_dc.resistance_result.resistance_6x6)
    r_dir = np.asarray(res_dir.resistance_6x6)
    r_free = np.asarray(res_free.resistance_6x6)
    r_naive = np.asarray(res_naive.resistance_result.resistance_6x6)

    # Tight match to direct confined tube MRS
    assert abs(r_dc[0, 0] - r_dir[0, 0]) / r_dir[0, 0] < 0.015
    assert abs(r_dc[2, 2] - r_dir[2, 2]) / r_dir[2, 2] < 0.015

    # Match to Bohlin (1960) analytical axial drag enhancement factor
    bohlin = 1.0 / (1.0 - 2.10443 * lam + 2.08877 * (lam**3) - 0.94813 * (lam**5))
    ratio_axial = r_dc[2, 2] / r_free[2, 2]
    assert abs(ratio_axial - bohlin) / bohlin < 0.04

    # Naive non-iterative control significantly underestimates tube confinement drag
    assert not bool(res_naive.converged)
    assert (r_dc[2, 2] - r_naive[2, 2]) / r_dc[2, 2] > 0.12


@pytest.mark.strict_jax
def test_cosine_spreading_and_trilinear_interpolation_strict_jax() -> None:
    nx, ny, nz = 10, 10, 12
    dx = 0.1
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(nx, periodic=False),
            phx.discretization.UniformCellAxisSpec(ny, periodic=False),
            phx.discretization.UniformCellAxisSpec(nz, periodic=True),
        ),
        axis_names=("x", "y", "z"),
    ).prepare(jnp.asarray(((-0.5, -0.5, -0.6), (0.5, 0.5, 0.6)), dtype=jnp.float64))
    lbm_disc = LatticeBoltzmannPlan(grid, D3Q19()).prepare()
    ib = ImmersedBoundaryForcingPlan(lbm_disc, iteration_count=1, kernel_radius=2.0)
    mask = jnp.ones((nx, ny, nz), dtype=jnp.bool_)

    # 1. Cosine spreading preserves total integrated force to machine precision
    pts = jnp.asarray(
        ((0.02, -0.05, 0.11), (-0.08, 0.07, -0.15), (0.04, 0.03, 0.0)),
        dtype=jnp.float64,
    )
    forces = jnp.asarray(
        ((1.2, -0.4, 0.8), (-0.3, 0.9, 0.2), (0.5, -0.1, -0.6)),
        dtype=jnp.float64,
    )
    force_density = _spread_cosine_point_forces(ib, pts, forces, mask)
    integrated = jnp.sum(force_density, axis=(0, 1, 2)) * jnp.asarray(
        dx**3, dtype=jnp.float64
    )
    np.testing.assert_allclose(
        np.asarray(integrated),
        np.asarray(jnp.sum(forces, axis=0)),
        rtol=1.0e-13,
        atol=1.0e-13,
    )

    # 2. Trilinear interpolation reproduces any 3D affine velocity field exactly
    coords = grid.points.reshape((nx, ny, nz, 3))
    offset = jnp.asarray((0.3, -0.2, 0.5), dtype=jnp.float64)
    grad_mat = jnp.asarray(
        ((1.2, -0.4, 0.0), (0.3, 0.7, 0.0), (-0.5, 0.6, 0.0)), dtype=jnp.float64
    )
    affine_field = offset[None, None, None, :] + jnp.matmul(coords, grad_mat.T)
    eval_pts = jnp.asarray(
        ((0.13, -0.17, 0.22), (-0.21, 0.09, -0.58), (0.0, 0.0, 0.57)),
        dtype=jnp.float64,
    )
    interp = _trilinear_interpolate_grid_velocity(
        affine_field, eval_pts, grid, lbm_disc.periodic, lbm_disc.cell_size
    )
    expected = offset[None, :] + jnp.matmul(eval_pts, grad_mat.T)
    np.testing.assert_allclose(
        np.asarray(interp), np.asarray(expected), rtol=1.0e-13, atol=1.0e-13
    )


def test_lbm_walled_velocity_adapter_pipe_drag_enhancement_and_convergence() -> None:
    # Pre-existing D3Q19 LBM collision kernels require rank_promotion="allow".
    with pxconfig.context(
        pxconfig.NumericsConfig(dtype_promotion="strict", rank_promotion="allow")
    ):
        nx, ny, nz = 12, 12, 14
        dx = 0.1
        lx, ly, lz = nx * dx, ny * dx, nz * dx
        r_pipe = 0.48
        a = 0.16
        grid = phx.discretization.TensorGridPlan(
            (
                phx.discretization.UniformCellAxisSpec(nx, periodic=False),
                phx.discretization.UniformCellAxisSpec(ny, periodic=False),
                phx.discretization.UniformCellAxisSpec(nz, periodic=True),
            ),
            axis_names=("x", "y", "z"),
        ).prepare(
            jnp.asarray(
                ((-0.5 * lx, -0.5 * ly, -0.5 * lz), (0.5 * lx, 0.5 * ly, 0.5 * lz)),
                dtype=jnp.float64,
            )
        )
        lbm_disc = LatticeBoltzmannPlan(grid, D3Q19()).prepare()
        coords = grid.points.reshape((nx, ny, nz, 3))
        rho_xy = jnp.sqrt(coords[..., 0] ** 2 + coords[..., 1] ** 2)
        pipe_mask = rho_xy <= jnp.asarray(r_pipe, dtype=jnp.float64)
        geom_snap = LatticeBoltzmannGeometrySnapshot(
            lbm_disc, pipe_mask, source_id="lbm-pipe-dc-smoke"
        )
        boundary = LatticeBoltzmannBoundaryPlan(geometry=geom_snap).prepare(lbm_disc)
        dt = 0.01
        rho0 = 1.0
        nu = (1.0 / 3.0) * (dx * dx / dt)
        mu = rho0 * nu
        scaling = LatticeBoltzmannScaling(dx, dt, rho0)
        method = LatticeBoltzmannMethodPlan(BGKCollisionPlan(), forcing=GuoForcingPlan())
        dynamics = PreparedLatticeBoltzmannDynamics(
            lbm_disc,
            scaling,
            method,
            boundary,
            acceleration=ib_lbm_acceleration,
            acceleration_id="dc-lbm-pipe-smoke",
        )
        ib_forcing = ImmersedBoundaryForcingPlan(
            lbm_disc, iteration_count=1, kernel_radius=2.0
        )
        runtime_params = LatticeBoltzmannRuntimeParameters(
            jnp.asarray(nu, dtype=jnp.float64)
        )
        lbm_oracle = make_lbm_walled_velocity_solver(
            dynamics,
            ib_forcing,
            runtime_params,
            rho0,
            dt,
            warmup_steps=45,
            warm_start_steps=15,
            fluid_mask=pipe_mask,
        )

        plan_free = _sphere_mrs_plan(
            a, mu, spacing=0.14, quadrature_refinement=2, blob_ratio=0.25
        )
        shell = DefectCorrectionShellSpec(
            a, (1.3, 1.6, 1.9, 2.2, 2.5), num_directions=24, polynomial_order=3
        )
        dc_plan = ConfinedDefectCorrectionPlan(
            plan_free,
            shell,
            under_relaxation=0.9,
            max_iterations=18,
            relative_tolerance=1.5e-2,
            wall_backend="lbm-immersed",
        )

        pos = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64)
        rot = jnp.eye(3, dtype=jnp.float64)
        res_free = plan_free.evaluate(pos, rot)
        res_lbm = dc_plan.solve_confined_resistance(pos, rot, lbm_oracle)

        assert res_lbm.wall_backend == "lbm-immersed"
        assert bool(res_lbm.converged)
        assert bool(jnp.all(jnp.isfinite(res_lbm.resistance_result.resistance_6x6)))
        assert bool(jnp.all(jnp.isfinite(res_lbm.relative_change_history)))
        assert bool(jnp.all(jnp.isfinite(res_lbm.extrapolation_residuals)))
        assert float(res_lbm.resistance_result.min_eigenvalue) > 0.0

        r_lbm = np.asarray(res_lbm.resistance_result.resistance_6x6)
        r_free = np.asarray(res_free.resistance_6x6)
        # Positive pipe-wall drag enhancement over free space along all 3 axes
        assert r_lbm[0, 0] > 1.5 * r_free[0, 0]
        assert r_lbm[1, 1] > 1.5 * r_free[1, 1]
        assert r_lbm[2, 2] > 1.3 * r_free[2, 2]
        # Transverse squeeze toward the pipe wall exceeds axial drag along the pipe axis
        assert r_lbm[0, 0] > r_lbm[2, 2]
        assert r_lbm[1, 1] > r_lbm[2, 2]


@pytest.mark.strict_jax
def test_defect_correction_validation_and_refusals() -> None:
    a = 0.5
    mu = 1.0
    wall_plane = PlaneWallBlakeKernel3D(
        jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
    )
    plan_free = _sphere_mrs_plan(a, mu, spacing=0.35, quadrature_refinement=2)
    plan_walled = _sphere_mrs_plan(
        a, mu, spacing=0.35, quadrature_refinement=2, wall=wall_plane
    )
    shell = DefectCorrectionShellSpec(a)

    # Refuses double-counting a non-free-space MRS plan
    with pytest.raises(ValueError, match="free-space"):
        ConfinedDefectCorrectionPlan(plan_walled, shell)

    # Refuses invalid under_relaxation, max_iterations, relative_tolerance, wall_backend
    with pytest.raises(ValueError, match="under_relaxation"):
        ConfinedDefectCorrectionPlan(plan_free, shell, under_relaxation=0.0)
    with pytest.raises(ValueError, match="under_relaxation"):
        ConfinedDefectCorrectionPlan(plan_free, shell, under_relaxation=1.2)
    with pytest.raises(TypeError, match="under_relaxation"):
        ConfinedDefectCorrectionPlan(plan_free, shell, under_relaxation=True)
    with pytest.raises(ValueError, match="max_iterations"):
        ConfinedDefectCorrectionPlan(plan_free, shell, max_iterations=0)
    with pytest.raises(ValueError, match="relative_tolerance"):
        ConfinedDefectCorrectionPlan(plan_free, shell, relative_tolerance=-1.0e-3)
    with pytest.raises(ValueError, match="wall_backend"):
        ConfinedDefectCorrectionPlan(
            plan_free,
            shell,
            wall_backend="invalid-backend",  # ty: ignore[invalid-argument-type]
        )

    # All closed wall_backend selector members parse cleanly
    for backend in ("callable-walled-velocity", "lbm-immersed", "mac-immersed"):
        p = ConfinedDefectCorrectionPlan(plan_free, shell, wall_backend=backend)
        assert p.wall_backend == backend

    # Refuses invalid shell_radius_ratios and direction counts
    with pytest.raises(ValueError, match="1.1"):
        DefectCorrectionShellSpec(a, (1.05, 1.5, 2.0, 2.5))
    with pytest.raises(ValueError, match="strictly increasing"):
        DefectCorrectionShellSpec(a, (1.25, 1.5, 1.5, 2.0))
    with pytest.raises(ValueError, match="polynomial_order"):
        DefectCorrectionShellSpec(a, (1.25, 1.5, 2.0), polynomial_order=3)
    with pytest.raises(ValueError, match="12"):
        DefectCorrectionShellSpec(a, num_directions=8)
    with pytest.raises(ValueError, match="body_radius_m"):
        DefectCorrectionShellSpec(-0.5)

    # Checked nominal runtime boundary refusals
    with pytest.raises(TypeError):
        ConfinedDefectCorrectionPlan(
            "not-a-plan",  # ty: ignore[invalid-argument-type]
            shell,
        )
    with pytest.raises(TypeError):
        make_analytical_wall_velocity_solver(
            "not-a-wall",  # ty: ignore[invalid-argument-type]
            mu,
            0.05,
        )
    dc = ConfinedDefectCorrectionPlan(plan_free, shell)
    with pytest.raises(TypeError):
        dc.solve_confined_resistance(
            (0.0, 0.0, 0.0),
            jnp.eye(3, dtype=jnp.float64),
            "not-callable",  # ty: ignore[invalid-argument-type]
        )


@pytest.mark.strict_jax
def test_defect_correction_jit_parity_microscale_rotational_curl_and_norm() -> None:
    """H8: Eager==JIT parity, rotational curl dipole near wall, and 10 um norm scaling."""
    mu = 1.0e-3
    a = 1.0e-5  # 10 um microfluidic sphere
    wall_plane = PlaneWallBlakeKernel3D(
        jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
    )
    plan_free = _sphere_mrs_plan(
        a, mu, spacing=0.5 * a, quadrature_refinement=2, blob_ratio=0.25
    )
    plan_direct = _sphere_mrs_plan(
        a,
        mu,
        spacing=0.5 * a,
        quadrature_refinement=2,
        blob_ratio=0.25,
        wall=wall_plane,
    )
    eps = plan_free.body_cache.evaluate().blob_radius
    oracle = make_analytical_wall_velocity_solver(wall_plane, mu, eps)

    pos = jnp.asarray((0.0, 0.0, 2.0 * a), dtype=jnp.float64)
    rot = jnp.eye(3, dtype=jnp.float64)
    shell = DefectCorrectionShellSpec(
        a, (1.15, 1.3, 1.45, 1.6, 1.75, 1.9), num_directions=48, polynomial_order=3
    )
    dc = ConfinedDefectCorrectionPlan(
        plan_free,
        shell,
        under_relaxation=1.0,
        max_iterations=12,
        relative_tolerance=1.0e-3,
    )

    # 1. Eager and jax.jit execute identically with zero host synchronization.
    res_eager = dc.solve_confined_resistance(pos, rot, oracle)
    res_jit = jax.jit(lambda p, r: dc.solve_confined_resistance(p, r, oracle))(pos, rot)
    assert bool(res_eager.converged) and bool(res_jit.converged)
    assert int(res_eager.iteration_count) == int(res_jit.iteration_count)
    assert int(res_eager.iteration_count) < 12
    np.testing.assert_allclose(
        np.asarray(res_eager.resistance_result.resistance_6x6),
        np.asarray(res_jit.resistance_result.resistance_6x6),
        rtol=1.0e-11,
        atol=1.0e-22,
    )
    np.testing.assert_allclose(
        np.asarray(res_eager.relative_change_history),
        np.asarray(res_jit.relative_change_history),
        rtol=1.0e-13,
        atol=1.0e-15,
    )

    # 2. Rotational shell curl dipole moves BOTH R_zz and R_rxrx toward exact confined values.
    r_dc = np.asarray(res_eager.resistance_result.resistance_6x6)
    r_dir = np.asarray(plan_direct.evaluate(pos, rot).resistance_6x6)
    r_free = np.asarray(plan_free.evaluate(pos, rot).resistance_6x6)
    assert r_dc[2, 2] > 1.5 * r_free[2, 2]
    assert abs(r_dc[2, 2] - r_dir[2, 2]) / r_dir[2, 2] < 0.05
    assert r_dc[3, 3] > r_free[3, 3]
    err_rot_free = abs(r_free[3, 3] - r_dir[3, 3]) / r_dir[3, 3]
    err_rot_dc = abs(r_dc[3, 3] - r_dir[3, 3]) / r_dir[3, 3]
    assert err_rot_dc < 0.5 * err_rot_free

    # 3. Dimensionally scaled convergence norm is sensitive to R_RR perturbations at a = 10 um.
    inv_a = jnp.asarray(1.0 / a, dtype=jnp.float64)
    scale_vec = jnp.asarray((1.0, 1.0, 1.0, inv_a, inv_a, inv_a), dtype=jnp.float64)
    scale_mat = scale_vec[:, None] * scale_vec[None, :]
    r_base = res_eager.resistance_result.resistance_6x6
    r_rot_perturbed = r_base.at[3:, 3:].set(r_base[3:, 3:] * 1.1)
    scaled_rel = float(_scaled_resistance_rel_change(r_rot_perturbed, r_base, scale_mat))
    assert scaled_rel > 0.05

    # 4. SVD extrapolation status propagates False on nonfinite shell defects.
    nan_defects = jnp.full((5, 3), jnp.nan, dtype=jnp.float64)
    ratios = jnp.asarray((1.15, 1.3, 1.45, 1.6, 1.7), dtype=jnp.float64)
    _, _, ok_nan = _extrapolate_wall_velocity_defect_with_status(
        nan_defects, ratios, polynomial_order=3
    )
    assert not bool(ok_nan)


def test_lbm_warm_start_cache_isolates_distinct_body_poses() -> None:
    """M16: Reusing one LBM oracle across different poses does not leak warm-start state."""
    with pxconfig.context(
        pxconfig.NumericsConfig(dtype_promotion="strict", rank_promotion="allow")
    ):
        nx, ny, nz = 10, 10, 10
        dx = 0.1
        grid = phx.discretization.TensorGridPlan(
            (
                phx.discretization.UniformCellAxisSpec(nx, periodic=False),
                phx.discretization.UniformCellAxisSpec(ny, periodic=False),
                phx.discretization.UniformCellAxisSpec(nz, periodic=True),
            ),
            axis_names=("x", "y", "z"),
        ).prepare(jnp.asarray(((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)), dtype=jnp.float64))
        lbm_disc = LatticeBoltzmannPlan(grid, D3Q19()).prepare()
        mask = jnp.ones((nx, ny, nz), dtype=jnp.bool_)
        geom_snap = LatticeBoltzmannGeometrySnapshot(
            lbm_disc, mask, source_id="lbm-warm-pose-iso"
        )
        boundary = LatticeBoltzmannBoundaryPlan(geometry=geom_snap).prepare(lbm_disc)
        dt = 0.01
        rho0 = 1.0
        nu = (1.0 / 3.0) * (dx * dx / dt)
        scaling = LatticeBoltzmannScaling(dx, dt, rho0)
        method = LatticeBoltzmannMethodPlan(BGKCollisionPlan(), forcing=GuoForcingPlan())
        dynamics = PreparedLatticeBoltzmannDynamics(
            lbm_disc,
            scaling,
            method,
            boundary,
            acceleration=ib_lbm_acceleration,
            acceleration_id="dc-lbm-pose-iso",
        )
        ib_forcing = ImmersedBoundaryForcingPlan(
            lbm_disc, iteration_count=1, kernel_radius=2.0
        )
        runtime_params = LatticeBoltzmannRuntimeParameters(
            jnp.asarray(nu, dtype=jnp.float64)
        )
        shared_oracle = make_lbm_walled_velocity_solver(
            dynamics,
            ib_forcing,
            runtime_params,
            rho0,
            dt,
            warmup_steps=12,
            warm_start_steps=4,
            fluid_mask=mask,
        )
        fresh_oracle = make_lbm_walled_velocity_solver(
            dynamics,
            ib_forcing,
            runtime_params,
            rho0,
            dt,
            warmup_steps=12,
            warm_start_steps=4,
            fluid_mask=mask,
        )
        pose_a = jnp.asarray(((-0.15, -0.1, 0.0), (-0.1, -0.1, 0.0)), dtype=jnp.float64)
        pose_b = jnp.asarray(((0.15, 0.1, 0.0), (0.2, 0.1, 0.0)), dtype=jnp.float64)
        forces = jnp.asarray(((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)), dtype=jnp.float64)
        eval_pts = jnp.asarray(((0.0, 0.0, 0.0), (0.15, 0.1, 0.1)), dtype=jnp.float64)

        _ = shared_oracle(pose_a, forces, eval_pts)
        vel_b_shared = shared_oracle(pose_b, forces, eval_pts)
        vel_b_fresh = fresh_oracle(pose_b, forces, eval_pts)
        np.testing.assert_allclose(
            np.asarray(vel_b_shared),
            np.asarray(vel_b_fresh),
            rtol=1.0e-14,
            atol=1.0e-15,
        )
