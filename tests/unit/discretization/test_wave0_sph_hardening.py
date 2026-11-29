#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.discretization.particle import (
    IISPHMatrixFreeOperator,
    solve_iisph_krylov,
)


def _disk_grid_2d(radius: float, spacing: float) -> Array:
    coords = np.arange(-radius, radius + 0.5 * spacing, spacing, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    pts = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    keep = np.sum(pts * pts, axis=-1) <= (radius + 1e-12) ** 2
    return jnp.asarray(pts[keep], dtype=jnp.float64)


def _make_2d_iisph(
    positions: Array,
    *,
    reference_density: float = 1000.0,
    spacing: float = 0.1,
    smoothing_factor: float = 1.3,
    maximum_iterations: int = 80,
    tolerance: float = 1e-4,
    relaxation: float = 0.5,
    compressibility_modulus: float | None = None,
    warm_start_factor: float = 0.5,
    maximum_pressure: float | None = None,
    free_surface: phx.discretization.FreeSurfaceDetectionPlan | None = None,
    box: phx.discretization.ParticleBox | None = None,
) -> phx.discretization.PreparedIISPH:
    count = positions.shape[0]
    mass = reference_density * (spacing**2)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        jnp.full((count,), mass, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    neighborhood = phx.discretization.DenseParticleNeighborhoodPlan(
        max(count * (count - 1) // 2, 1),
        box=box,
    ).prepare(particles)
    kernel = phx.discretization.WendlandC2SPHKernel(2)
    plan = phx.discretization.IISPHMethodPlan(
        reference_density,
        maximum_iterations=maximum_iterations,
        tolerance=tolerance,
        relaxation=relaxation,
        compressibility_modulus=compressibility_modulus,
        warm_start_factor=warm_start_factor,
        maximum_pressure=maximum_pressure,
    )
    return phx.discretization.PreparedIISPH(
        particles,
        neighborhood,
        kernel,
        smoothing_factor * spacing,
        plan,
        free_surface=free_surface,
    )


def _make_2d_dfsph(
    positions: Array,
    *,
    reference_density: float = 1.0,
    spacing: float = 0.1,
    smoothing_factor: float = 1.3,
    divergence_iterations: int = 40,
    density_iterations: int = 40,
    divergence_tolerance: float = 1e-3,
    density_tolerance: float = 1e-3,
    relaxation: float = 0.5,
    warm_start_factor: float = 0.5,
    maximum_multiplier: float | None = None,
    box: phx.discretization.ParticleBox | None = None,
) -> phx.discretization.PreparedDFSPH:
    count = positions.shape[0]
    mass = reference_density * (spacing**2)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        jnp.full((count,), mass, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    neighborhood = phx.discretization.DenseParticleNeighborhoodPlan(
        max(count * (count - 1) // 2, 1),
        box=box,
    ).prepare(particles)
    kernel = phx.discretization.WendlandC2SPHKernel(2)
    plan = phx.discretization.DFSPHMethodPlan(
        reference_density,
        divergence_iterations=divergence_iterations,
        density_iterations=density_iterations,
        divergence_tolerance=divergence_tolerance,
        density_tolerance=density_tolerance,
        relaxation=relaxation,
        warm_start_factor=warm_start_factor,
        maximum_multiplier=maximum_multiplier,
    )
    return phx.discretization.PreparedDFSPH(
        particles,
        neighborhood,
        kernel,
        smoothing_factor * spacing,
        plan,
    )


def _make_wall(
    positions: Array, normals: Array, volumes: Array
) -> phx.discretization.PreparedWallParticles:
    count, dimension = positions.shape
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        volumes,
        ambient_dimension=dimension,
        name="test-wall",
    ).prepare()
    quality = phx.discretization.WallParticleQualityReport(
        count,
        jnp.min(volumes),
        jnp.max(volumes),
        jnp.asarray(0.1, dtype=positions.dtype),
        jnp.asarray(0.0, dtype=positions.dtype),
        "test-wall-quality",
    )
    return phx.discretization.PreparedWallParticles(
        positions,
        normals,
        volumes,
        particles,
        quality,
        "test-wall-prepared",
    )


def _make_wcsph_phase_2d(
    name: str,
    positions: Array,
    *,
    density_reference: float = 1.0,
    spacing: float = 0.1,
    smoothing_factor: float = 1.5,
    box: phx.discretization.ParticleBox | None = None,
) -> tuple[phx.discretization.PhaseDefinition, Array]:
    count = positions.shape[0]
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        jnp.full((count,), density_reference * spacing**2, dtype=jnp.float64),
        ambient_dimension=2,
        name=name,
    ).prepare()
    method = phx.discretization.WeaklyCompressibleSPHMethodPlan(
        phx.discretization.WendlandC2SPHKernel(2),
        smoothing_factor * spacing,
        density=phx.discretization.ContinuityDensityPlan(),
    )
    compiled = phx.equations.compile_weakly_compressible_sph_problem(
        phx.equations.WeaklyCompressibleFluidProblemIR(
            name, phx.equations.TaitBarotropicMaterial(density_reference, 10.0)
        ),
        particles,
        method,
        neighborhood=phx.discretization.DenseParticleNeighborhoodPlan(
            max(count * (count - 1) // 2, 1), box=box
        ),
    )
    state = compiled.initialize_state(positions, jnp.zeros_like(positions))
    return phx.discretization.PhaseDefinition(name, compiled.dynamics), state


# ---------------------------------------------------------------------------
# 1. IISPH / ICSPH tests
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_iisph_exact_negative_diagonal_matches_assembled_operator() -> None:
    spacing = 0.1
    gx, gy = np.meshgrid(
        np.arange(3, dtype=np.float64) * spacing,
        np.arange(3, dtype=np.float64) * spacing,
        indexing="ij",
    )
    positions = jnp.asarray(
        np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
        + np.asarray([[0.01 * (i % 3), -0.007 * (i % 2)] for i in range(9)]),
        dtype=jnp.float64,
    )
    iisph = _make_2d_iisph(positions, reference_density=1000.0, spacing=spacing)
    dt = jnp.asarray(1e-3, dtype=jnp.float64)
    oracle = phx.discretization.assemble_iisph_operator(iisph, positions, dt)
    operator = IISPHMatrixFreeOperator(iisph, positions, dt)

    assert oracle.action_error < 1e-12
    assert jnp.all(operator.diagonal < 0.0)
    np.testing.assert_allclose(
        np.asarray(operator.diagonal),
        np.asarray(jnp.diag(oracle.matrix)),
        rtol=1e-12,
        atol=1e-14,
    )


def test_iisph_compressibility_modulus_shifts_diagonal_and_recovers_eos() -> None:
    spacing = 0.1
    # Slightly compressed 3x3 periodic patch (domain 0.285 < 0.30) so rho_adv > rho0.
    box = phx.discretization.ParticleBox(
        jnp.asarray([0.0, 0.0]), jnp.asarray([0.285, 0.285])
    )
    coords = (jnp.arange(3, dtype=jnp.float64) + 0.5) * (0.285 / 3.0)
    gx, gy = jnp.meshgrid(coords, coords, indexing="ij")
    positions = jnp.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    rho0 = 1000.0
    bulk_modulus = 2.0e6
    dt = jnp.asarray(1e-4, dtype=jnp.float64)
    incompressible = _make_2d_iisph(
        positions,
        reference_density=rho0,
        spacing=spacing,
        smoothing_factor=1.3,
        maximum_iterations=120,
        tolerance=1e-5,
        box=box,
    )
    compressible = _make_2d_iisph(
        positions,
        reference_density=rho0,
        spacing=spacing,
        smoothing_factor=1.3,
        maximum_iterations=120,
        tolerance=1e-5,
        compressibility_modulus=bulk_modulus,
        box=box,
    )
    op_inc = IISPHMatrixFreeOperator(incompressible, positions, dt)
    op_comp = IISPHMatrixFreeOperator(compressible, positions, dt)
    expected_shift = -rho0 / bulk_modulus
    np.testing.assert_allclose(
        np.asarray(op_comp.diagonal - op_inc.diagonal),
        expected_shift,
        rtol=1e-12,
        atol=1e-15,
    )
    # Incompressible + compressible acoustic limit: (A - rho0/K I) p = rho0 - rho_adv.
    velocity = jnp.zeros_like(positions).at[4, 0].set(0.3)
    state = compressible.initialize_state(positions, velocity)
    result = compressible.step_detailed(jnp.asarray(0.0), state, dt)
    assert bool(result.successful)
    assert jnp.all(jnp.isfinite(result.pressure))
    assert jnp.all(result.pressure > 0.0)
    expected_rho = rho0 + (rho0 / bulk_modulus) * result.pressure
    np.testing.assert_allclose(
        np.asarray(result.corrected_density),
        np.asarray(expected_rho),
        rtol=1e-5,
        atol=1e-4,
    )
    with pytest.raises(ValueError, match="compressibility_modulus"):
        phx.discretization.IISPHMethodPlan(rho0, compressibility_modulus=0.0)


@pytest.mark.strict_jax
def test_iisph_compression_relaxation_converges_and_enforces_wall() -> None:
    spacing = 0.1
    # Fluid particle with full wall support below y = 0 moving straight into the wall.
    positions = jnp.asarray([[0.0, 0.05]], dtype=jnp.float64)
    velocity = jnp.asarray([[0.0, -2.0]], dtype=jnp.float64)
    wx, wy = np.meshgrid(
        np.arange(-0.3, 0.31, spacing, dtype=np.float64),
        np.arange(-0.2, 0.01, spacing, dtype=np.float64),
        indexing="ij",
    )
    wall_x = jnp.asarray(np.stack((wx.reshape(-1), wy.reshape(-1)), axis=-1))
    # Give fluid particle mass corresponding to a packed region plus 3-layer rigid wall
    # so fluid+wall summation density exceeds rho0 upon impact.
    wall_vol = jnp.full((wall_x.shape[0],), 2.5 * spacing**2, dtype=jnp.float64)
    iisph = _make_2d_iisph(
        positions,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.5,
        maximum_iterations=60,
        tolerance=1e-4,
        relaxation=0.5,
    )
    dt = jnp.asarray(1e-3, dtype=jnp.float64)
    state = iisph.initialize_state(positions, velocity)
    result = iisph.step_detailed(
        jnp.asarray(0.0),
        state,
        dt,
        wall_positions=wall_x,
        wall_volumes=wall_vol,
    )
    _, corrected_v, _ = iisph.layout.unpack(result.candidate_state)
    assert bool(result.successful)
    assert float(result.pressure[0]) > 0.0
    # Wall pressure impulse must push the approaching fluid particle back (+y).
    assert float(corrected_v[0, 1]) > float(velocity[0, 1])
    assert float(result.residual) < 1e-4


@pytest.mark.strict_jax
def test_iisph_zero_neighbor_splash_particle_and_warm_start_clamping() -> None:
    spacing = 0.1
    # Two compressed neighbors plus one isolated splash particle far away.
    positions = jnp.asarray(
        [[0.0, 0.0], [0.06, 0.0], [5.0, 5.0]],
        dtype=jnp.float64,
    )
    velocity = jnp.asarray(
        [[1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]],
        dtype=jnp.float64,
    )
    iisph = _make_2d_iisph(
        positions,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.5,
        maximum_iterations=40,
        tolerance=1e-2,
        maximum_pressure=1e5,
    )
    state = iisph.initialize_state(
        positions, velocity, jnp.asarray([1e8, -50.0, 999.0], dtype=jnp.float64)
    )
    result = iisph.step_detailed(
        jnp.asarray(0.0),
        state,
        jnp.asarray(1e-3, dtype=jnp.float64),
        previous_step_size=jnp.asarray(2e-3, dtype=jnp.float64),
    )
    assert jnp.all(jnp.isfinite(result.candidate_state))
    assert float(result.pressure[2]) == 0.0
    assert jnp.all((result.pressure >= 0.0) & (result.pressure <= 1e5))


def test_iisph_frozen_active_custom_vjp_matches_finite_differences() -> None:
    spacing = 0.1
    # Compressed 3x3 periodic patch so interior particles have active pressure > 0.
    box = phx.discretization.ParticleBox(
        jnp.asarray([0.0, 0.0]), jnp.asarray([0.28, 0.28])
    )
    coords = (jnp.arange(3, dtype=jnp.float64) + 0.5) * (0.28 / 3.0)
    gx, gy = jnp.meshgrid(coords, coords, indexing="ij")
    positions = jnp.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    velocities = jnp.zeros_like(positions)
    velocities = velocities.at[0].set(jnp.asarray([0.4, 0.2]))
    velocities = velocities.at[4].set(jnp.asarray([-0.3, 0.5]))
    velocities = velocities.at[8].set(jnp.asarray([0.1, -0.4]))
    # Compressible ICSPH ensures the frozen-active linear system is strictly invertible
    # and converges cleanly to tight tolerance for exact IFT vs finite-difference check.
    iisph = _make_2d_iisph(
        positions,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.3,
        maximum_iterations=300,
        tolerance=1e-9,
        relaxation=0.5,
        compressibility_modulus=2.0e5,
        box=box,
    )
    dt = jnp.asarray(1e-3, dtype=jnp.float64)
    weights = jnp.linspace(0.5, 1.5, 9, dtype=jnp.float64)

    def objective(vel: Array) -> Array:
        state = iisph.initialize_state(positions, vel)
        res = iisph.step_detailed(jnp.asarray(0.0), state, dt)
        return jnp.sum(weights * res.pressure)

    primal_res = iisph.step_detailed(
        jnp.asarray(0.0), iisph.initialize_state(positions, velocities), dt
    )
    assert jnp.all(primal_res.pressure > 0.0)
    assert float(primal_res.residual) < 1e-8

    grad_ad = jax.jit(jax.grad(objective))(velocities)
    assert jnp.all(jnp.isfinite(grad_ad))
    assert float(jnp.linalg.norm(grad_ad)) > 0.0

    eps = 1e-6
    grad_fd = np.zeros_like(np.asarray(velocities))
    vel_np = np.asarray(velocities)
    for row in range(vel_np.shape[0]):
        for col in range(vel_np.shape[1]):
            plus = vel_np.copy()
            minus = vel_np.copy()
            plus[row, col] += eps
            minus[row, col] -= eps
            grad_fd[row, col] = (
                float(objective(jnp.asarray(plus))) - float(objective(jnp.asarray(minus)))
            ) / (2.0 * eps)

    np.testing.assert_allclose(np.asarray(grad_ad), grad_fd, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. DFSPH tests
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_dfsph_factor_and_step_invariant_between_rho_1_and_1000() -> None:
    spacing = 0.1
    positions = jnp.asarray(
        [[0.0, 0.0], [0.08, 0.0], [0.0, 0.08], [0.08, 0.08]],
        dtype=jnp.float64,
    )
    velocity = jnp.asarray(
        [[0.4, 0.3], [-0.4, 0.2], [0.2, -0.4], [-0.3, -0.3]],
        dtype=jnp.float64,
    )
    dt = jnp.asarray(1e-3, dtype=jnp.float64)
    dfsph_1 = _make_2d_dfsph(
        positions,
        reference_density=1.0,
        spacing=spacing,
        smoothing_factor=1.5,
        divergence_iterations=20,
        density_iterations=20,
        divergence_tolerance=1.0,
        density_tolerance=1.0,
    )
    dfsph_1000 = _make_2d_dfsph(
        positions,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.5,
        divergence_iterations=20,
        density_iterations=20,
        divergence_tolerance=1.0,
        density_tolerance=1.0,
    )
    f1 = dfsph_1.factor(positions)
    f1000 = dfsph_1000.factor(positions)
    np.testing.assert_allclose(
        np.asarray(f1.alpha), np.asarray(f1000.alpha), rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(
        np.asarray(f1.denominator),
        np.asarray(f1000.denominator),
        rtol=1e-12,
        atol=1e-14,
    )
    r1 = dfsph_1.step_detailed(
        jnp.asarray(0.0), dfsph_1.initialize_state(positions, velocity), dt
    )
    r1000 = dfsph_1000.step_detailed(
        jnp.asarray(0.0), dfsph_1000.initialize_state(positions, velocity), dt
    )
    q1, v1, kd1, kv1 = dfsph_1.layout.unpack(r1.candidate_state)
    q1000, v1000, kd1000, kv1000 = dfsph_1000.layout.unpack(r1000.candidate_state)
    np.testing.assert_allclose(np.asarray(q1), np.asarray(q1000), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(v1), np.asarray(v1000), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        np.asarray(kd1), np.asarray(kd1000), rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(
        np.asarray(kv1), np.asarray(kv1000), rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(
        float(r1.density_residual), float(r1000.density_residual), rtol=1e-12, atol=1e-14
    )


@pytest.mark.strict_jax
def test_dfsph_dt_scaling_and_density_convergence() -> None:
    spacing = 0.1
    # Compressed pair so density > rho0; density solve must scale as 1/dt^2
    # so both dt=1e-3 and dt=1e-4 eliminate the density excess accurately.
    positions = jnp.asarray([[0.0, 0.0], [0.06, 0.0]], dtype=jnp.float64)
    velocity = jnp.zeros_like(positions)
    dfsph = _make_2d_dfsph(
        positions,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.6,
        divergence_iterations=10,
        density_iterations=30,
        divergence_tolerance=1e-4,
        density_tolerance=1e-4,
    )
    state = dfsph.initialize_state(positions, velocity)
    res_coarse = dfsph.step_detailed(
        jnp.asarray(0.0), state, jnp.asarray(1e-3, dtype=jnp.float64)
    )
    res_fine = dfsph.step_detailed(
        jnp.asarray(0.0), state, jnp.asarray(1e-4, dtype=jnp.float64)
    )
    _, v_coarse, kd_coarse, _ = dfsph.layout.unpack(res_coarse.candidate_state)
    _, v_fine, kd_fine, _ = dfsph.layout.unpack(res_fine.candidate_state)
    assert bool(res_coarse.successful)
    assert bool(res_fine.successful)
    assert float(res_coarse.density_residual) < 1e-4
    assert float(res_fine.density_residual) < 1e-4
    # Velocity impulse for density removal scales as 1/dt; multiplier scales as 1/dt^2.
    np.testing.assert_allclose(
        np.asarray(v_fine), 10.0 * np.asarray(v_coarse), rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        np.asarray(kd_fine), 100.0 * np.asarray(kd_coarse), rtol=1e-6, atol=1e-8
    )


@pytest.mark.strict_jax
def test_dfsph_deficient_splash_particle_and_wall_support() -> None:
    spacing = 0.1
    # Particle 0 approaches a rigid wall; particle 1 is an isolated splash particle.
    positions = jnp.asarray([[0.0, 0.08], [5.0, 5.0]], dtype=jnp.float64)
    velocity = jnp.asarray([[0.0, -1.5], [0.2, -0.5]], dtype=jnp.float64)
    wall_x = jnp.asarray([[-0.1, 0.0], [0.0, 0.0], [0.1, 0.0]], dtype=jnp.float64)
    wall_vol = jnp.full((3,), spacing**2, dtype=jnp.float64)
    dfsph = _make_2d_dfsph(
        positions,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.5,
        divergence_iterations=30,
        density_iterations=30,
        divergence_tolerance=1e-3,
        density_tolerance=1e-3,
    )
    state = dfsph.initialize_state(
        positions,
        velocity,
        jnp.asarray([-10.0, 1e12], dtype=jnp.float64),
        jnp.asarray([1e12, -5.0], dtype=jnp.float64),
    )
    result = dfsph.step_detailed(
        jnp.asarray(0.0),
        state,
        jnp.asarray(1e-3, dtype=jnp.float64),
        previous_step_size=jnp.asarray(2e-3, dtype=jnp.float64),
        wall_positions=wall_x,
        wall_volumes=wall_vol,
    )
    _, corrected_v, kd, kv = dfsph.layout.unpack(result.candidate_state)
    assert not bool(result.factor.deficient[0])
    assert bool(result.factor.deficient[1])
    assert float(result.factor.alpha[1]) == 0.0
    assert bool(result.successful)
    assert jnp.all(jnp.isfinite(result.candidate_state))
    # Wall repulsion slows/reverses particle 0; isolated splash particle 1 keeps its velocity.
    assert float(corrected_v[0, 1]) > float(velocity[0, 1])
    np.testing.assert_allclose(
        np.asarray(corrected_v[1]), np.asarray(velocity[1]), atol=1e-12
    )
    assert float(kd[1]) == 0.0
    assert float(kv[1]) == 0.0


# ---------------------------------------------------------------------------
# 3. Production projection (matrix-free operator, Krylov, LCP, Anderson)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_iisph_matrix_free_operator_krylov_and_frozen_active_tangent() -> None:
    spacing = 0.1
    positions = jnp.asarray(
        [[0.0, 0.0], [0.08, 0.0], [0.04, 0.075], [0.12, 0.075]],
        dtype=jnp.float64,
    )
    iisph = _make_2d_iisph(
        positions,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.5,
        compressibility_modulus=1.0e5,
    )
    dt = jnp.asarray(1e-3, dtype=jnp.float64)
    oracle = phx.discretization.assemble_iisph_operator(iisph, positions, dt)
    operator = IISPHMatrixFreeOperator(iisph, positions, dt)
    probe = jnp.asarray([1.0, -2.0, 0.5, 3.0], dtype=jnp.float64)

    np.testing.assert_allclose(
        np.asarray(operator.mv(probe)),
        np.asarray(oracle.matrix @ probe),
        rtol=1e-12,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(operator.transpose_mv(probe)),
        np.asarray(oracle.matrix.T @ probe),
        rtol=1e-12,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(phx.linalg.assemble_diagonal(operator)),
        np.asarray(jnp.diag(oracle.matrix)),
        rtol=1e-12,
        atol=1e-14,
    )

    rhs = operator.mv(probe)
    krylov = solve_iisph_krylov(operator, rhs)
    assert bool(krylov.successful)
    np.testing.assert_allclose(
        np.asarray(krylov.value), np.asarray(probe), rtol=1e-10, atol=1e-10
    )

    active_mask = jnp.asarray([True, True, False, True], dtype=jnp.bool_)
    drhs = jnp.asarray([0.3, -0.4, 9.9, 0.2], dtype=jnp.float64)
    tangent_dense = phx.discretization.iisph_frozen_active_tangent(
        oracle, drhs, active_mask
    )
    tangent_mf = phx.discretization.iisph_frozen_active_tangent(
        operator, drhs, active_mask
    )
    assert bool(tangent_dense.successful)
    assert bool(tangent_mf.successful)
    assert float(tangent_mf.tangent[2]) == 0.0
    np.testing.assert_allclose(
        np.asarray(tangent_mf.tangent),
        np.asarray(tangent_dense.tangent),
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.strict_jax
def test_solve_projected_pressure_lcp_active_boundary_and_anderson() -> None:
    # SPD matrix with active lower bound p[0] == 0 (where (A p - b)[0] > 0).
    spd_matrix = jnp.asarray(
        [
            [4.0, -1.0, 0.0, 0.0],
            [-1.0, 4.0, -1.0, 0.0],
            [0.0, -1.0, 4.0, -1.0],
            [0.0, 0.0, -1.0, 4.0],
        ],
        dtype=jnp.float64,
    )
    spd_rhs = jnp.asarray([-3.0, 2.0, 1.0, 3.0], dtype=jnp.float64)
    spd_oracle = phx.discretization.IISPHAssembledOracle(
        spd_matrix, jnp.asarray(0.0), jnp.asarray(True)
    )
    plan_aa = phx.discretization.ProductionProjectedSolvePlan(
        maximum_iterations=60,
        tolerance=1e-9,
        acceleration=phx.discretization.ProjectedIterationAccelerationPlan(
            "anderson",
            relaxation_minimum=0.4,
            relaxation_maximum=0.8,
            window_size=4,
        ),
    )
    res_spd = phx.discretization.solve_projected_pressure(
        plan_aa, spd_oracle, spd_rhs, jnp.zeros((4,), dtype=jnp.float64)
    )
    assert bool(res_spd.converged)
    assert bool(res_spd.successful)
    assert float(res_spd.value[0]) == 0.0
    assert float((spd_matrix @ res_spd.value - spd_rhs)[0]) > 0.0
    assert float(res_spd.residual) < 1e-9
    assert float(res_spd.complementarity) < 1e-9

    # NSD IISPH-like system with active boundary (A p - b)[0] < 0 at p[0] == 0.
    nsd_oracle = phx.discretization.IISPHAssembledOracle(
        -spd_matrix, jnp.asarray(0.0), jnp.asarray(True)
    )
    res_nsd = phx.discretization.solve_projected_pressure(
        plan_aa, nsd_oracle, -spd_rhs, jnp.zeros((4,), dtype=jnp.float64)
    )
    assert bool(res_nsd.converged)
    assert bool(res_nsd.successful)
    np.testing.assert_allclose(
        np.asarray(res_nsd.value), np.asarray(res_spd.value), rtol=1e-9, atol=1e-9
    )

    # Compare Anderson vs reference Jacobi on an ill-conditioned 1D Laplacian LCP.
    n = 12
    lap = (
        2.0 * jnp.eye(n, dtype=jnp.float64)
        - jnp.eye(n, k=1, dtype=jnp.float64)
        - jnp.eye(n, k=-1, dtype=jnp.float64)
    )
    rhs_lap = jnp.linspace(-0.5, 2.0, n, dtype=jnp.float64)
    oracle_lap = phx.discretization.IISPHAssembledOracle(
        lap, jnp.asarray(0.0), jnp.asarray(True)
    )
    res_ref = phx.discretization.solve_projected_pressure(
        phx.discretization.ProductionProjectedSolvePlan(
            maximum_iterations=30,
            tolerance=1e-10,
            acceleration=phx.discretization.ProjectedIterationAccelerationPlan(
                "reference", relaxation_minimum=0.6, relaxation_maximum=0.6
            ),
        ),
        oracle_lap,
        rhs_lap,
        jnp.zeros((n,), dtype=jnp.float64),
    )
    res_anderson = phx.discretization.solve_projected_pressure(
        phx.discretization.ProductionProjectedSolvePlan(
            maximum_iterations=30,
            tolerance=1e-10,
            acceleration=phx.discretization.ProjectedIterationAccelerationPlan(
                "anderson", relaxation_minimum=0.6, relaxation_maximum=0.6, window_size=4
            ),
        ),
        oracle_lap,
        rhs_lap,
        jnp.zeros((n,), dtype=jnp.float64),
    )
    assert float(res_anderson.residual) < 0.05 * float(res_ref.residual)

    # Verify pressure_complementarity_residual works under jit with jnp.bool_ mask.
    comp = jax.jit(phx.discretization.pressure_complementarity_residual)(
        jnp.asarray([0.0, 2.0], dtype=jnp.float64),
        jnp.asarray([-1.5, 0.0], dtype=jnp.float64),
    )
    assert float(comp) == 0.0


# ---------------------------------------------------------------------------
# 4. Stabilization (density diffusion conservation & one-sided-corrected)
# ---------------------------------------------------------------------------


def test_sph_density_diffusion_exact_conservation_and_one_sided_policy() -> None:
    count = 10
    spacing = 1.0 / count
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        jnp.full((count,), spacing, dtype=jnp.float64),
        ambient_dimension=1,
    ).prepare()
    box = phx.discretization.ParticleBox(
        jnp.asarray([0.0]), jnp.asarray([1.0]), periodic_axes=(False,)
    )
    kernel = phx.discretization.WendlandC2SPHKernel(1)
    position = (jnp.arange(count, dtype=jnp.float64) + 0.5)[:, None] * spacing
    neighborhood = (
        phx.discretization.DenseParticleNeighborhoodPlan(
            count * (count - 1) // 2, box=box
        )
        .prepare(particles)
        .build(position)
    )
    geometry = phx.discretization.particle_pair_geometry(
        position, neighborhood.pair_relation, box=box
    )
    h = 1.5 * spacing
    physical = geometry.valid & (geometry.distance < kernel.support_radius(h))
    density = 1.0 + 0.1 * jnp.exp(-((position[:, 0] - 0.5) ** 2) / 0.03)
    sound = jnp.full((count,), 10.0, dtype=jnp.float64)
    volumes = particles.safe_masses / density
    execution = phx.discretization.ParticleExecutionPolicy()

    mc = phx.discretization.sph_density_diffusion_rate(
        phx.discretization.MolteniColagrossiDensityDiffusionPlan(0.1),
        particles,
        density,
        sound,
        neighborhood.pair_relation,
        geometry,
        physical,
        kernel,
        h,
        execution,
    )
    # Exact volume-weighted discrete conservation: sum_i V_i * (drho/dt)_i == 0.
    assert abs(float(jnp.sum(volumes * mc.rate))) < 1e-13
    # Diffusive smoothing reduces density variance strictly.
    assert float(mc.variance_rate) < 0.0

    # Mark boundary endpoints as free-surface (weight=1), interior as weight=0.
    fs_weight = jnp.asarray([1.0] + [0.0] * (count - 2) + [1.0], dtype=jnp.float64)
    antuono_one_sided = phx.discretization.sph_density_diffusion_rate(
        phx.discretization.AntuonoDeltaSPHDiffusionPlan(
            0.1, free_surface_policy="one-sided-corrected"
        ),
        particles,
        density,
        sound,
        neighborhood.pair_relation,
        geometry,
        physical,
        kernel,
        h,
        execution,
        free_surface_weight=fs_weight,
    )
    antuono_disabled = phx.discretization.sph_density_diffusion_rate(
        phx.discretization.AntuonoDeltaSPHDiffusionPlan(
            0.1, free_surface_policy="disable"
        ),
        particles,
        density,
        sound,
        neighborhood.pair_relation,
        geometry,
        physical,
        kernel,
        h,
        execution,
        free_surface_weight=fs_weight,
    )
    assert jnp.all(jnp.isfinite(antuono_one_sided.rate))
    assert abs(float(jnp.sum(volumes * antuono_one_sided.rate))) < 1e-13
    assert float(antuono_disabled.rate[0]) == 0.0
    assert float(antuono_one_sided.rate[0]) != 0.0


# ---------------------------------------------------------------------------
# 5. Free-surface curvature & balanced multiphase curvature/contact angle/CSS
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_reconstruct_free_surface_curvature_on_2d_disk_and_3d_sphere() -> None:
    # 1. Exactness check on a full-support patch around (R, 0): kappa = 1 / R to < 0.5%.
    radius = 1.0
    spacing_exact = 0.05
    h_exact = 1.5 * spacing_exact
    gx_e, gy_e = np.meshgrid(
        np.arange(0.5, 1.51, spacing_exact, dtype=np.float64),
        np.arange(-0.5, 0.51, spacing_exact, dtype=np.float64),
        indexing="ij",
    )
    pts_e = jnp.asarray(np.stack((gx_e.reshape(-1), gy_e.reshape(-1)), axis=-1))
    r_e = jnp.sqrt(jnp.sum(pts_e**2, axis=-1))
    n_e = pts_e.shape[0]
    surf_e = phx.discretization.FreeSurfaceState(
        completeness=jnp.ones((n_e,), dtype=jnp.float64),
        normal=pts_e / r_e[:, None],
        normal_magnitude=jnp.ones((n_e,), dtype=jnp.float64),
        maximum_cone_projection=jnp.zeros((n_e,), dtype=jnp.float64),
        neighbor_count=jnp.full((n_e,), 16, dtype=jnp.int32),
        hard_mask=jnp.ones((n_e,), dtype=jnp.bool_),
        smooth_weight=jnp.ones((n_e,), dtype=jnp.float64),
        ambiguous_mask=jnp.zeros((n_e,), dtype=jnp.bool_),
    )
    rec_e = phx.discretization.reconstruct_free_surface(
        phx.discretization.FreeSurfaceReconstructionPlan(),
        pts_e,
        surf_e,
        h_exact,
        volumes=jnp.full((n_e,), spacing_exact**2, dtype=jnp.float64),
    )
    center_idx = int(
        jnp.argmin(
            jnp.linalg.norm(
                pts_e - jnp.asarray([[radius, 0.0]], dtype=jnp.float64), axis=-1
            )
        )
    )
    assert abs(float(rec_e.curvature[center_idx]) - 1.0 / radius) < 0.005

    # 2. Truncated 2D disk with masked deep interior (low-support interior -> curvature 0).
    spacing = 0.06
    h = 1.5 * spacing
    positions_2d = _disk_grid_2d(radius, spacing)
    r_2d = jnp.sqrt(jnp.sum(positions_2d**2, axis=-1))
    band = r_2d > (radius - 3.0 * h)
    normals_2d = jnp.where(
        band[:, None],
        positions_2d / jnp.where(r_2d > 0.0, r_2d, 1.0)[:, None],
        0.0,
    )
    normal_mag_2d = jnp.where(band, 1.0, 0.0)
    surface_2d = phx.discretization.FreeSurfaceState(
        completeness=jnp.where(r_2d > radius - 0.5 * spacing, 0.5, 1.0),
        normal=normals_2d,
        normal_magnitude=normal_mag_2d,
        maximum_cone_projection=jnp.zeros_like(r_2d),
        neighbor_count=jnp.full((positions_2d.shape[0],), 8, dtype=jnp.int32),
        hard_mask=r_2d > radius - 0.75 * spacing,
        smooth_weight=jnp.where(band, 1.0, 0.0),
        ambiguous_mask=jnp.zeros((positions_2d.shape[0],), dtype=jnp.bool_),
    )
    reconstructed_2d = phx.discretization.reconstruct_free_surface(
        phx.discretization.FreeSurfaceReconstructionPlan(),
        positions_2d,
        surface_2d,
        h,
        volumes=jnp.full((positions_2d.shape[0],), spacing**2, dtype=jnp.float64),
    )
    interior = ~band
    assert jnp.all(reconstructed_2d.curvature[interior] == 0.0)
    rim = r_2d > radius - 0.75 * spacing
    mean_kappa_2d = float(jnp.mean(reconstructed_2d.curvature[rim]))
    assert abs(mean_kappa_2d - 1.0 / radius) / (1.0 / radius) < 0.22

    # 3. Flat free surface must have identically zero curvature.
    flat_normals = jnp.broadcast_to(
        jnp.asarray([[0.0, 1.0]], dtype=jnp.float64), positions_2d.shape
    )
    flat_surface = eqx.tree_at(lambda s: s.normal, surface_2d, flat_normals)
    reconstructed_flat = phx.discretization.reconstruct_free_surface(
        phx.discretization.FreeSurfaceReconstructionPlan(),
        positions_2d,
        flat_surface,
        h,
        volumes=jnp.full((positions_2d.shape[0],), spacing**2, dtype=jnp.float64),
    )
    np.testing.assert_allclose(np.asarray(reconstructed_flat.curvature), 0.0, atol=1e-14)

    # 4. 3D sphere of radius R: mean curvature kappa = 2 / R.
    radius_3d = 0.6
    spacing_3d = 0.12
    h_3d = 1.5 * spacing_3d
    axis_3d = np.arange(
        -radius_3d, radius_3d + 0.5 * spacing_3d, spacing_3d, dtype=np.float64
    )
    gx, gy, gz = np.meshgrid(axis_3d, axis_3d, axis_3d, indexing="ij")
    pts_3d = np.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), axis=-1)
    pts_3d = pts_3d[np.sum(pts_3d**2, axis=-1) <= (radius_3d + 1e-12) ** 2]
    positions_3d = jnp.asarray(pts_3d, dtype=jnp.float64)
    r_3d = jnp.sqrt(jnp.sum(positions_3d**2, axis=-1))
    band_3d = r_3d > (radius_3d - 3.0 * h_3d)
    normals_3d = jnp.where(
        band_3d[:, None],
        positions_3d / jnp.where(r_3d > 0.0, r_3d, 1.0)[:, None],
        0.0,
    )
    surface_3d = phx.discretization.FreeSurfaceState(
        completeness=jnp.where(r_3d > radius_3d - 0.6 * spacing_3d, 0.5, 1.0),
        normal=normals_3d,
        normal_magnitude=jnp.where(band_3d, 1.0, 0.0),
        maximum_cone_projection=jnp.zeros_like(r_3d),
        neighbor_count=jnp.full((positions_3d.shape[0],), 12, dtype=jnp.int32),
        hard_mask=r_3d > radius_3d - 0.6 * spacing_3d,
        smooth_weight=jnp.where(band_3d, 1.0, 0.0),
        ambiguous_mask=jnp.zeros((positions_3d.shape[0],), dtype=jnp.bool_),
    )
    reconstructed_3d = phx.discretization.reconstruct_free_surface(
        phx.discretization.FreeSurfaceReconstructionPlan(),
        positions_3d,
        surface_3d,
        h_3d,
        volumes=jnp.full((positions_3d.shape[0],), spacing_3d**3, dtype=jnp.float64),
    )
    rim_3d = r_3d > radius_3d - 0.6 * spacing_3d
    mean_kappa_3d = float(jnp.mean(reconstructed_3d.curvature[rim_3d]))
    assert abs(mean_kappa_3d - 2.0 / radius_3d) / (2.0 / radius_3d) < 0.25


@pytest.mark.strict_jax
def test_balanced_multiphase_curvature_contact_angle_and_css_volume_factor() -> None:
    spacing = 0.08
    radius = 0.32
    coords = np.arange(-0.56, 0.56 + 0.5 * spacing, spacing, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    pts = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    r = np.sqrt(np.sum(pts**2, axis=-1))
    target_pts = jnp.asarray(pts[r < radius], dtype=jnp.float64)
    source_pts = jnp.asarray(pts[(r >= radius) & (r <= 0.56)], dtype=jnp.float64)

    target, target_state = _make_wcsph_phase_2d(
        "droplet", target_pts, spacing=spacing, smoothing_factor=1.5
    )
    source, source_state = _make_wcsph_phase_2d(
        "ambient", source_pts, spacing=spacing, smoothing_factor=1.5
    )
    relation = (
        phx.discretization.DenseBipartiteParticleNeighborhoodPlan(
            target_pts.shape[0] * source_pts.shape[0]
        )
        .prepare(
            target.dynamics.particles,
            source.dynamics.particles,
            target_population_id=target.phase_id,
            source_population_id=source.phase_id,
        )
        .build(target_pts, source_pts)
    )
    geom = phx.discretization.corrected_phase_interface_geometry(
        target, source, relation, target_state, source_state
    )
    # Non-zero curvature with positive sign on convex droplet, negative on concave outer fluid.
    target_iface = geom.target_delta > 1e-2
    source_iface = geom.source_delta > 1e-2
    assert bool(jnp.any(target_iface))
    assert float(jnp.mean(geom.target_curvature[target_iface])) > 1.0
    assert float(jnp.mean(geom.source_curvature[source_iface])) < -1.0

    # Test contact angle normal rotation near a solid bottom wall at y = -0.32.
    wall_pts = jnp.asarray(
        [[x, -radius] for x in np.arange(-0.4, 0.41, spacing, dtype=np.float64)],
        dtype=jnp.float64,
    )
    wall_normals = jnp.broadcast_to(
        jnp.asarray([[0.0, 1.0]], dtype=jnp.float64), wall_pts.shape
    )
    wall = _make_wall(wall_pts, wall_normals, jnp.full((wall_pts.shape[0],), spacing**2))
    contact_angle = phx.discretization.ContactAnglePlan(math.pi / 3.0)
    geom_wall = phx.discretization.corrected_phase_interface_geometry(
        target,
        source,
        relation,
        target_state,
        source_state,
        contact_angle=contact_angle,
        wall=wall,
    )
    # Particles near the wall on the interface have normal.wall_normal == cos(pi/3) = 0.5.
    near_triple = target_iface & (target_pts[:, 1] < -radius + 1.5 * spacing)
    assert bool(jnp.any(near_triple))
    dots = geom_wall.target_normal[near_triple, 1]
    np.testing.assert_allclose(np.asarray(dots), math.cos(math.pi / 3.0), atol=1e-6)

    # Balanced CSS surface force preserves exact Newton's 3rd law and scales with V^2.
    plan = phx.discretization.BalancedInterfaceForcePlan(
        phx.discretization.MultiphaseWCSPHPlan(),
        phx.discretization.ContinuumSurfaceStressPlan(0.07),
        contact_angle=contact_angle,
    )
    res_base = phx.discretization.balanced_interface_force(
        plan, target, source, relation, target_state, source_state, wall=wall
    )
    np.testing.assert_allclose(
        np.asarray(res_base.total_action_reaction_defect), 0.0, atol=1e-13
    )
    assert float(jnp.linalg.norm(res_base.target_surface_force)) > 0.0

    # Doubling density at fixed masses halves V_i -> CSS pair forces scale by (1/2)^2 = 1/4
    # (note delta also scales by 1/2, so total CSS force scales by 1/8 = V^3).
    target_state_2x = target_state.at[:, -1].set(2.0 * target_state[:, -1])
    source_state_2x = source_state.at[:, -1].set(2.0 * source_state[:, -1])
    res_half_vol = phx.discretization.balanced_interface_force(
        plan, target, source, relation, target_state_2x, source_state_2x
    )
    res_no_wall = phx.discretization.balanced_interface_force(
        plan, target, source, relation, target_state, source_state
    )
    np.testing.assert_allclose(
        np.asarray(res_half_vol.target_surface_force),
        0.125 * np.asarray(res_no_wall.target_surface_force),
        rtol=1e-12,
        atol=1e-14,
    )


# ---------------------------------------------------------------------------
# 6. Wall interactions (jit, periodic hydrostatic, rotating motion, torque)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_evaluate_wall_interaction_jittable_and_propagates_failure() -> None:
    kernel = phx.discretization.WendlandC2SPHKernel(2)
    wall = _make_wall(
        jnp.asarray([[0.0, 0.0], [0.1, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0], [0.0, 1.0]], dtype=jnp.float64),
        jnp.asarray([0.01, 0.01], dtype=jnp.float64),
    )
    fluid = phx.discretization.ParticleSetPlan(
        jnp.asarray([0, 1], dtype=jnp.int32),
        jnp.asarray([0.01, 0.01], dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    bipartite = phx.discretization.DenseBipartiteParticleNeighborhoodPlan(4).prepare(
        fluid, wall.particles, target_population_id="fluid", source_population_id="wall"
    )
    fluid_x = jnp.asarray([[0.0, 0.08], [0.1, 0.08]], dtype=jnp.float64)
    relation = bipartite.build(fluid_x, wall.positions)
    failed_relation = eqx.tree_at(
        lambda state: state.successful, relation, jnp.asarray(False)
    )
    material = phx.equations.TaitBarotropicMaterial(1.0, 10.0)
    plan = phx.discretization.AdamiWallBoundaryPlan(material, slip="no-slip")

    eval_jit = jax.jit(
        lambda rel: phx.discretization.evaluate_wall_interaction(
            plan,
            wall,
            rel,
            fluid_x,
            jnp.zeros_like(fluid_x),
            jnp.ones((2,), dtype=jnp.float64),
            jnp.full((2,), 5.0, dtype=jnp.float64),
            jnp.asarray([0.01, 0.01], dtype=jnp.float64),
            kernel,
            0.15,
        )
    )
    ok_res = eval_jit(relation)
    bad_res = eval_jit(failed_relation)
    assert bool(ok_res.successful)
    assert not bool(bad_res.successful)
    np.testing.assert_allclose(np.asarray(bad_res.fluid_force), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(bad_res.wall_reaction), 0.0, atol=1e-15)


def test_wall_hydrostatic_preserves_periodic_minimum_image() -> None:
    kernel = phx.discretization.WendlandC2SPHKernel(2)
    box = phx.discretization.ParticleBox(
        jnp.asarray([0.0, 0.0]),
        jnp.asarray([1.0, 1.0]),
        periodic_axes=(True, True),
    )
    # Wall at y = 0.95 is 0.10 BELOW fluid at y = 0.05 across the periodic seam.
    wall_wrapped = _make_wall(
        jnp.asarray([[0.5, 0.95]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0]], dtype=jnp.float64),
        jnp.asarray([0.01], dtype=jnp.float64),
    )
    wall_direct = _make_wall(
        jnp.asarray([[0.5, 0.40]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0]], dtype=jnp.float64),
        jnp.asarray([0.01], dtype=jnp.float64),
    )
    fluid = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([0.01], dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    rel_wrapped = (
        phx.discretization.DenseBipartiteParticleNeighborhoodPlan(1)
        .prepare(
            fluid,
            wall_wrapped.particles,
            target_population_id="f",
            source_population_id="w",
        )
        .build(jnp.asarray([[0.5, 0.05]]), wall_wrapped.positions)
    )
    rel_direct = (
        phx.discretization.DenseBipartiteParticleNeighborhoodPlan(1)
        .prepare(
            fluid,
            wall_direct.particles,
            target_population_id="f",
            source_population_id="w",
        )
        .build(jnp.asarray([[0.5, 0.50]]), wall_direct.positions)
    )
    plan = phx.discretization.AdamiWallBoundaryPlan(
        phx.equations.TaitBarotropicMaterial(1000.0, 20.0)
    )
    gravity = jnp.asarray([0.0, -9.81], dtype=jnp.float64)
    res_wrapped = phx.discretization.evaluate_wall_interaction(
        plan,
        wall_wrapped,
        rel_wrapped,
        jnp.asarray([[0.5, 0.05]], dtype=jnp.float64),
        jnp.zeros((1, 2), dtype=jnp.float64),
        jnp.asarray([1000.0], dtype=jnp.float64),
        jnp.asarray([100.0], dtype=jnp.float64),
        jnp.asarray([10.0], dtype=jnp.float64),
        kernel,
        0.15,
        gravity=gravity,
        box=box,
    )
    res_direct = phx.discretization.evaluate_wall_interaction(
        plan,
        wall_direct,
        rel_direct,
        jnp.asarray([[0.5, 0.50]], dtype=jnp.float64),
        jnp.zeros((1, 2), dtype=jnp.float64),
        jnp.asarray([1000.0], dtype=jnp.float64),
        jnp.asarray([100.0], dtype=jnp.float64),
        jnp.asarray([10.0], dtype=jnp.float64),
        kernel,
        0.15,
        gravity=gravity,
        box=box,
    )
    expected_pressure = 100.0 + 1000.0 * 9.81 * 0.10
    np.testing.assert_allclose(
        np.asarray(res_wrapped.wall_pressure), expected_pressure, rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(res_wrapped.wall_pressure),
        np.asarray(res_direct.wall_pressure),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(res_wrapped.fluid_force),
        np.asarray(res_direct.fluid_force),
        rtol=1e-12,
    )


@pytest.mark.strict_jax
def test_rotating_wall_motion_kinematics_and_torque_2d_3d() -> None:
    # 2D rotation kinematics match autodiff time derivatives to machine precision.
    center_2d = jnp.asarray([1.0, -0.5], dtype=jnp.float64)
    omega_2d = 2.5
    motion_2d = phx.discretization.PrescribedWallMotion.rotating(center_2d, omega_2d)
    ref_2d = jnp.asarray([[2.0, -0.5], [1.0, 0.5]], dtype=jnp.float64)
    t = jnp.asarray(0.37, dtype=jnp.float64)
    pos_2d = motion_2d.position(t, ref_2d, None)
    vel_2d = motion_2d.velocity(t, ref_2d, None)
    acc_2d = motion_2d.acceleration(t, ref_2d, None)
    vel_ad_2d = jax.jacfwd(lambda time: motion_2d.position(time, ref_2d, None))(t)
    acc_ad_2d = jax.jacfwd(lambda time: motion_2d.velocity(time, ref_2d, None))(t)
    np.testing.assert_allclose(np.asarray(vel_2d), np.asarray(vel_ad_2d), atol=1e-12)
    np.testing.assert_allclose(np.asarray(acc_2d), np.asarray(acc_ad_2d), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(jnp.linalg.norm(pos_2d - center_2d[None, :], axis=-1)),
        np.asarray(jnp.linalg.norm(ref_2d - center_2d[None, :], axis=-1)),
        atol=1e-12,
    )

    # 3D rotation kinematics (non-axial omega AND zero-omega smoothness).
    center_3d = jnp.asarray([0.2, -0.3, 0.5], dtype=jnp.float64)
    omega_3d = jnp.asarray([1.1, -0.7, 2.3], dtype=jnp.float64)
    motion_3d = phx.discretization.PrescribedWallMotion.rotating(center_3d, omega_3d)
    ref_3d = jnp.asarray([[1.2, 0.4, -0.1], [-0.5, 0.8, 1.3]], dtype=jnp.float64)
    pos_3d = motion_3d.position(t, ref_3d, None)
    vel_3d = motion_3d.velocity(t, ref_3d, None)
    acc_3d = motion_3d.acceleration(t, ref_3d, None)
    vel_ad_3d = jax.jacfwd(lambda time: motion_3d.position(time, ref_3d, None))(t)
    acc_ad_3d = jax.jacfwd(lambda time: motion_3d.velocity(time, ref_3d, None))(t)
    np.testing.assert_allclose(np.asarray(vel_3d), np.asarray(vel_ad_3d), atol=1e-12)
    np.testing.assert_allclose(np.asarray(acc_3d), np.asarray(acc_ad_3d), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(jnp.linalg.norm(pos_3d - center_3d[None, :], axis=-1)),
        np.asarray(jnp.linalg.norm(ref_3d - center_3d[None, :], axis=-1)),
        atol=1e-12,
    )

    # Zero angular velocity in 3D remains finite and exact.
    motion_3d_zero = phx.discretization.PrescribedWallMotion.rotating(
        center_3d, jnp.zeros((3,), dtype=jnp.float64)
    )
    np.testing.assert_allclose(
        np.asarray(motion_3d_zero.position(t, ref_3d, None)),
        np.asarray(ref_3d),
        atol=1e-15,
    )

    # Verify WallInteractionResult.torque in both 2D and 3D with viscous shear.
    kernel_2d = phx.discretization.WendlandC2SPHKernel(2)
    wall_2d = _make_wall(
        jnp.asarray([[1.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([0.01], dtype=jnp.float64),
    )
    fluid_2d = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([0.01], dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    rel_2d = (
        phx.discretization.DenseBipartiteParticleNeighborhoodPlan(1)
        .prepare(
            fluid_2d,
            wall_2d.particles,
            target_population_id="f",
            source_population_id="w",
        )
        .build(jnp.asarray([[1.08, 0.0]]), wall_2d.positions)
    )
    visc_plan = phx.discretization.AdamiWallBoundaryPlan(
        phx.equations.TaitBarotropicMaterial(1.0, 10.0),
        slip="no-slip",
        kinematic_viscosity=0.2,
    )
    res_2d = phx.discretization.evaluate_wall_interaction(
        visc_plan,
        wall_2d,
        rel_2d,
        jnp.asarray([[1.08, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0]], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([0.01], dtype=jnp.float64),
        kernel_2d,
        0.15,
    )
    torque_2d = res_2d.torque(jnp.asarray([0.0, 0.0], dtype=jnp.float64))
    assert torque_2d.shape == ()
    # Tangential fluid velocity (+y) drags wall particle at (1, 0) in +y -> positive z-torque!
    assert float(torque_2d) > 0.0
    np.testing.assert_allclose(
        float(torque_2d), float(res_2d.wall_reaction[0, 1]), rtol=1e-12
    )

    # 3D torque vector check.
    kernel_3d = phx.discretization.WendlandC2SPHKernel(3)
    wall_3d = _make_wall(
        jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([0.001], dtype=jnp.float64),
    )
    fluid_3d = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([0.001], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    rel_3d = (
        phx.discretization.DenseBipartiteParticleNeighborhoodPlan(1)
        .prepare(
            fluid_3d,
            wall_3d.particles,
            target_population_id="f",
            source_population_id="w",
        )
        .build(jnp.asarray([[1.08, 0.0, 0.0]]), wall_3d.positions)
    )
    res_3d = phx.discretization.evaluate_wall_interaction(
        visc_plan,
        wall_3d,
        rel_3d,
        jnp.asarray([[1.08, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([0.001], dtype=jnp.float64),
        kernel_3d,
        0.15,
    )
    torque_3d = res_3d.torque(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64))
    assert torque_3d.shape == (3,)
    assert float(torque_3d[2]) > 0.0
    np.testing.assert_allclose(np.asarray(torque_3d[:2]), 0.0, atol=1e-13)


# ---------------------------------------------------------------------------
# 7. Wave 0A Audit Regression Tests (DFSPH LCP, IISPH, Projection, Wall, CSS, AD)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_dfsph_quiescent_warm_start_overshoot_unwinds_and_maximum_multiplier_syncs() -> (
    None
):
    spacing = 0.1
    # 4 quiescent under-compressed particles (rho < rho0, v = 0, g = 0) with huge stale multipliers.
    positions = jnp.asarray(
        [[0.0, 0.0], [0.11, 0.0], [0.0, 0.11], [0.11, 0.11]],
        dtype=jnp.float64,
    )
    velocity = jnp.zeros_like(positions)
    dfsph = _make_2d_dfsph(
        positions,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.3,
        divergence_iterations=60,
        density_iterations=60,
        divergence_tolerance=1e-8,
        density_tolerance=1e-8,
        warm_start_factor=0.5,
    )
    state = dfsph.initialize_state(
        positions,
        velocity,
        jnp.full((4,), 100.0, dtype=jnp.float64),
        jnp.full((4,), 50.0, dtype=jnp.float64),
    )
    dt = jnp.asarray(1e-3, dtype=jnp.float64)
    res = dfsph.step_detailed(jnp.asarray(0.0, dtype=jnp.float64), state, dt)
    _, corrected_v, kd1, kv1 = dfsph.layout.unpack(res.candidate_state)
    assert bool(res.successful)
    # Oversized warm-start multipliers MUST unwind cleanly to 0 with zero spurious velocity blast!
    assert float(jnp.max(jnp.abs(corrected_v))) < 1e-8
    np.testing.assert_allclose(np.asarray(kd1), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(kv1), 0.0, atol=1e-7)
    assert float(res.divergence_residual) < 1e-8
    assert float(res.density_residual) < 1e-8

    # Verify maximum_multiplier clips BEFORE velocity update: once saturated at 5.0,
    # extra density iterations must NOT keep injecting unclipped velocity increments!
    comp_axis = np.arange(3, dtype=np.float64) * 0.06
    gx_c, gy_c = np.meshgrid(comp_axis, comp_axis, indexing="ij")
    pos_comp = jnp.asarray(
        np.stack((gx_c.reshape(-1), gy_c.reshape(-1)), axis=-1), dtype=jnp.float64
    )
    dfsph_cap_10 = _make_2d_dfsph(
        pos_comp,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.5,
        divergence_iterations=1,
        density_iterations=10,
        divergence_tolerance=1e-9,
        density_tolerance=1e-9,
        maximum_multiplier=5.0,
    )
    dfsph_cap_30 = _make_2d_dfsph(
        pos_comp,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.5,
        divergence_iterations=1,
        density_iterations=30,
        divergence_tolerance=1e-9,
        density_tolerance=1e-9,
        maximum_multiplier=5.0,
    )
    st_cap = dfsph_cap_10.initialize_state(pos_comp, jnp.zeros_like(pos_comp))
    res_cap_10 = dfsph_cap_10.step_detailed(
        jnp.asarray(0.0, dtype=jnp.float64), st_cap, dt
    )
    res_cap_30 = dfsph_cap_30.step_detailed(
        jnp.asarray(0.0, dtype=jnp.float64), st_cap, dt
    )
    _, v_cap_10, kd_cap_10, _ = dfsph_cap_10.layout.unpack(res_cap_10.candidate_state)
    _, v_cap_30, kd_cap_30, _ = dfsph_cap_30.layout.unpack(res_cap_30.candidate_state)
    assert float(jnp.max(kd_cap_10)) == pytest.approx(5.0, rel=1e-12)
    assert float(jnp.max(kd_cap_30)) == pytest.approx(5.0, rel=1e-12)
    np.testing.assert_allclose(
        np.asarray(v_cap_30), np.asarray(v_cap_10), rtol=1e-12, atol=1e-12
    )


@pytest.mark.strict_jax
def test_iisph_dimensionless_lcp_complementarity_and_density_scale_invariance() -> None:
    spacing = 0.1
    positions = jnp.asarray(
        [[0.0, 0.0], [0.075, 0.0], [0.0, 0.075], [0.075, 0.075]],
        dtype=jnp.float64,
    )
    velocity = jnp.asarray(
        [[0.3, 0.2], [-0.2, 0.1], [0.1, -0.3], [-0.2, -0.1]],
        dtype=jnp.float64,
    )
    dt = jnp.asarray(1e-3, dtype=jnp.float64)
    iisph_1 = _make_2d_iisph(
        positions,
        reference_density=1.0,
        spacing=spacing,
        smoothing_factor=1.5,
        maximum_iterations=80,
        tolerance=1e-5,
    )
    iisph_1000 = _make_2d_iisph(
        positions,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.5,
        maximum_iterations=80,
        tolerance=1e-5,
    )
    res_1 = iisph_1.step_detailed(
        jnp.asarray(0.0, dtype=jnp.float64),
        iisph_1.initialize_state(positions, velocity),
        dt,
    )
    res_1000 = iisph_1000.step_detailed(
        jnp.asarray(0.0, dtype=jnp.float64),
        iisph_1000.initialize_state(positions, velocity),
        dt,
    )
    assert bool(res_1.successful) and bool(res_1000.successful)
    np.testing.assert_allclose(
        float(res_1.residual), float(res_1000.residual), rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(res_1000.pressure),
        1000.0 * np.asarray(res_1.pressure),
        rtol=1e-10,
        atol=1e-10,
    )

    # Active-set overshoot check: over-pressurized warm-start (p > 0 with rho < rho0) MUST
    # report a strictly positive LCP complementarity residual when iterations == 1 cannot finish unwinding.
    pos_loose = jnp.asarray([[0.0, 0.0], [0.12, 0.0]], dtype=jnp.float64)
    iisph_overshoot = _make_2d_iisph(
        pos_loose,
        reference_density=1000.0,
        spacing=spacing,
        smoothing_factor=1.4,
        maximum_iterations=1,
        tolerance=1e-6,
        relaxation=0.1,
        warm_start_factor=1.0,
    )
    st_over = iisph_overshoot.initialize_state(
        pos_loose,
        jnp.zeros_like(pos_loose),
        jnp.full((2,), 1.0e8, dtype=jnp.float64),
    )
    res_over = iisph_overshoot.step_detailed(
        jnp.asarray(0.0, dtype=jnp.float64), st_over, dt
    )
    assert float(res_over.residual) > 1e-4
    assert not bool(res_over.converged)


@pytest.mark.strict_jax
def test_production_projection_tiny_negative_diagonal_and_with_active_mask_restoration() -> (
    None
):
    # Tiny negative NSD diagonal (-5e-15) must NOT flip sign or stall in solve_projected_pressure.
    tiny_diag = -5.0e-15
    mat = jnp.diag(jnp.asarray([tiny_diag, tiny_diag], dtype=jnp.float64))
    rhs = jnp.asarray([-1.0e-14, -2.0e-14], dtype=jnp.float64)
    oracle = phx.discretization.IISPHAssembledOracle(
        mat, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(True)
    )
    plan = phx.discretization.ProductionProjectedSolvePlan(
        maximum_iterations=20,
        tolerance=1e-12,
        acceleration=phx.discretization.ProjectedIterationAccelerationPlan(
            "reference", relaxation_minimum=1.0, relaxation_maximum=1.0
        ),
    )
    res = phx.discretization.solve_projected_pressure(
        plan, oracle, rhs, jnp.zeros((2,), dtype=jnp.float64)
    )
    assert bool(res.converged) and bool(res.successful)
    np.testing.assert_allclose(
        np.asarray(res.value), np.asarray([2.0, 4.0], dtype=np.float64), rtol=1e-10
    )

    # IISPHMatrixFreeOperator.with_active_mask must restore raw_diagonal on reactivated rows
    # and update operator_id consistently with direct active_mask construction.
    positions = jnp.asarray(
        [[0.0, 0.0], [0.08, 0.0], [0.04, 0.075], [0.12, 0.075]],
        dtype=jnp.float64,
    )
    iisph = _make_2d_iisph(
        positions,
        reference_density=1000.0,
        spacing=0.1,
        smoothing_factor=1.5,
        compressibility_modulus=1.0e5,
    )
    dt = jnp.asarray(1e-3, dtype=jnp.float64)
    op = IISPHMatrixFreeOperator(iisph, positions, dt)
    mask1 = jnp.asarray([True, False, True, True], dtype=jnp.bool_)
    mask2 = jnp.asarray([True, True, False, True], dtype=jnp.bool_)
    op1 = op.with_active_mask(mask1)
    op2 = op1.with_active_mask(mask2)
    op1_direct = IISPHMatrixFreeOperator(iisph, positions, dt, active_mask=mask1)

    assert op1.operator_id != op.operator_id
    assert op1.operator_id == op1_direct.operator_id
    assert float(op1.diagonal[1]) == 1.0
    np.testing.assert_allclose(
        float(op2.diagonal[1]), float(op.raw_diagonal[1]), rtol=1e-14, atol=1e-15
    )
    assert float(op2.diagonal[2]) == 1.0


@pytest.mark.strict_jax
def test_wall_adami_viscous_half_factor_rotating_normal_dry_wall_and_3d_ad_at_zero() -> (
    None
):
    kernel = phx.discretization.WendlandC2SPHKernel(2)
    h = 0.15
    nu = 0.2
    rho0 = 1000.0
    vol = 0.01
    mass = rho0 * vol

    # 1. Exact Adami (2012) Eq. (8) 0.5 viscous factor matches Morris ghost force 1:1.
    wall_1 = _make_wall(
        jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0]], dtype=jnp.float64),
        jnp.asarray([vol], dtype=jnp.float64),
    )
    fluid_1 = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([mass], dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    fluid_x = jnp.asarray([[0.0, 0.08]], dtype=jnp.float64)
    fluid_v = jnp.asarray([[1.5, 0.0]], dtype=jnp.float64)
    rel_1 = (
        phx.discretization.DenseBipartiteParticleNeighborhoodPlan(1)
        .prepare(
            fluid_1, wall_1.particles, target_population_id="f", source_population_id="w"
        )
        .build(fluid_x, wall_1.positions)
    )
    mat = phx.equations.TaitBarotropicMaterial(rho0, 20.0)
    plan_visc = phx.discretization.AdamiWallBoundaryPlan(
        mat, slip="no-slip", kinematic_viscosity=nu
    )
    res_visc = phx.discretization.evaluate_wall_interaction(
        plan_visc,
        wall_1,
        rel_1,
        fluid_x,
        fluid_v,
        jnp.asarray([rho0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([mass], dtype=jnp.float64),
        kernel,
        h,
    )
    # Exact Morris formula between fluid i and ghost wall particle j with v_j = -v_i:
    # F_visc = m_i * m_j * (2 * nu / rho) * (x_ij . grad W_ij) / (r^2 + eta^2) * (v_i - v_j).
    disp = fluid_x[0] - wall_1.positions[0]
    dist = jnp.sqrt(jnp.sum(disp * disp))
    grad_w = kernel.gradient(disp, dist, h)
    radial = jnp.sum(disp * grad_w)
    denom = dist * dist + 0.01 * h * h
    expected_morris_fx = float(
        mass
        * mass
        * (2.0 * nu / rho0)
        * (radial / denom)
        * (fluid_v[0, 0] - (-fluid_v[0, 0]))
    )
    np.testing.assert_allclose(
        float(res_visc.fluid_force[0, 0]), expected_morris_fx, rtol=1e-12
    )

    # 2. Rotating wall normal in PrescribedWallMotion.rotating & free-slip reflection.
    motion_rot = phx.discretization.PrescribedWallMotion.rotating(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64), 0.5 * math.pi
    )
    t1 = jnp.asarray(1.0, dtype=jnp.float64)
    rot_norm = motion_rot.normal(t1, wall_1.normals, None)
    np.testing.assert_allclose(
        np.asarray(rot_norm), np.asarray([[-1.0, 0.0]], dtype=jnp.float64), atol=1e-13
    )
    # Fluid adjacent to rotated wall (x=-0.08, y=0) with normal (-1, 0):
    # velocity (0, 1) is TANGENTIAL to rotated normal (-1, 0), whereas (1, 0) is NORMAL.
    fluid_x_rot = jnp.asarray([[-0.08, 0.0]], dtype=jnp.float64)
    fluid_v_rot = jnp.asarray([[0.0, 1.5]], dtype=jnp.float64)
    rel_rot = (
        phx.discretization.DenseBipartiteParticleNeighborhoodPlan(1)
        .prepare(
            fluid_1, wall_1.particles, target_population_id="f", source_population_id="w"
        )
        .build(fluid_x_rot, motion_rot.position(t1, wall_1.positions, None))
    )
    plan_freeslip = phx.discretization.AdamiWallBoundaryPlan(
        mat, slip="free-slip", kinematic_viscosity=nu
    )
    res_rot = phx.discretization.evaluate_wall_interaction(
        plan_freeslip,
        wall_1,
        rel_rot,
        fluid_x_rot,
        fluid_v_rot,
        jnp.asarray([rho0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([mass], dtype=jnp.float64),
        kernel,
        h,
        motion=motion_rot,
        time=t1,
    )
    # Purely tangential motion wrt rotated free-slip wall => zero tangential viscous drag!
    np.testing.assert_allclose(float(res_rot.fluid_force[0, 1]), 0.0, atol=1e-12)

    # 3. Dry wall particle does NOT fail successful=True.
    wall_dry = _make_wall(
        jnp.asarray([[0.0, 0.0], [10.0, 10.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0], [0.0, 1.0]], dtype=jnp.float64),
        jnp.asarray([vol, vol], dtype=jnp.float64),
    )
    rel_dry = (
        phx.discretization.DenseBipartiteParticleNeighborhoodPlan(2)
        .prepare(
            fluid_1,
            wall_dry.particles,
            target_population_id="f",
            source_population_id="w",
        )
        .build(fluid_x, wall_dry.positions)
    )
    plan_atm = phx.discretization.AdamiWallBoundaryPlan(
        mat, slip="no-slip", atmospheric_pressure=101325.0
    )
    res_dry = phx.discretization.evaluate_wall_interaction(
        plan_atm,
        wall_dry,
        rel_dry,
        fluid_x,
        fluid_v,
        jnp.asarray([rho0], dtype=jnp.float64),
        jnp.asarray([500.0], dtype=jnp.float64),
        jnp.asarray([mass], dtype=jnp.float64),
        kernel,
        h,
    )
    assert bool(res_dry.successful)
    np.testing.assert_allclose(float(res_dry.wall_pressure[1]), 101325.0, atol=1e-12)

    # 4. 3D rotating wall AD at elapsed == 0 is finite and exact (no sqrt(0) NaN).
    center_3d = jnp.asarray([0.1, -0.2, 0.3], dtype=jnp.float64)
    omega_3d = jnp.asarray([0.8, -1.2, 1.5], dtype=jnp.float64)
    ref_3d = jnp.asarray([[1.1, 0.5, -0.4], [-0.3, 0.9, 1.2]], dtype=jnp.float64)
    motion_3d = phx.discretization.PrescribedWallMotion.rotating(
        center_3d, omega_3d, reference_time=0.5
    )
    t0 = jnp.asarray(0.5, dtype=jnp.float64)
    vel_ad_t0 = jax.jacfwd(lambda tm: motion_3d.position(tm, ref_3d, None))(t0)
    vel_analytic_t0 = motion_3d.velocity(t0, ref_3d, None)
    grad_rev_t0 = jax.grad(lambda tm: jnp.sum(motion_3d.position(tm, ref_3d, None)))(t0)
    assert bool(jnp.all(jnp.isfinite(vel_ad_t0)))
    assert bool(jnp.isfinite(grad_rev_t0))
    np.testing.assert_allclose(
        np.asarray(vel_ad_t0), np.asarray(vel_analytic_t0), atol=1e-12
    )


@pytest.mark.strict_jax
def test_balanced_multiphase_same_phase_css_recovers_droplet_laplace_force_and_ad() -> (
    None
):
    spacing = 0.05
    radius = 0.45
    sigma = 1.0
    coords = np.arange(-0.75, 0.75 + 0.5 * spacing, spacing, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    pts = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    r = np.sqrt(np.sum(pts * pts, axis=-1))
    target_pts = jnp.asarray(pts[r < radius], dtype=jnp.float64)
    source_pts = jnp.asarray(pts[(r >= radius) & (r <= 0.75)], dtype=jnp.float64)

    target, target_state = _make_wcsph_phase_2d(
        "droplet", target_pts, spacing=spacing, smoothing_factor=1.5
    )
    source, source_state = _make_wcsph_phase_2d(
        "ambient", source_pts, spacing=spacing, smoothing_factor=1.5
    )
    # Two-phase continuum droplet + ambient have uniform density rho = 1.0 across the interface.
    target_state = target_state.at[:, -1].set(1.0)
    source_state = source_state.at[:, -1].set(1.0)
    relation = (
        phx.discretization.DenseBipartiteParticleNeighborhoodPlan(
            target_pts.shape[0] * source_pts.shape[0]
        )
        .prepare(
            target.dynamics.particles,
            source.dynamics.particles,
            target_population_id=target.phase_id,
            source_population_id=source.phase_id,
        )
        .build(target_pts, source_pts)
    )
    plan = phx.discretization.BalancedInterfaceForcePlan(
        phx.discretization.MultiphaseWCSPHPlan(),
        phx.discretization.ContinuumSurfaceStressPlan(sigma),
    )
    res = phx.discretization.balanced_interface_force(
        plan, target, source, relation, target_state, source_state
    )
    np.testing.assert_allclose(
        np.asarray(res.total_action_reaction_defect), 0.0, atol=1e-12
    )
    # Total inward radial force over droplet + ambient interface matches -2 * pi * sigma.
    r_t = jnp.sqrt(jnp.maximum(jnp.sum(target_pts**2, axis=-1), 1e-30))
    r_s = jnp.sqrt(jnp.maximum(jnp.sum(source_pts**2, axis=-1), 1e-30))
    u_t = jnp.where(r_t[:, None] > 1e-12, target_pts / r_t[:, None], 0.0)
    u_s = source_pts / r_s[:, None]
    total_radial = float(
        jnp.sum(jnp.sum(res.target_surface_force * u_t, axis=-1))
        + jnp.sum(jnp.sum(res.source_surface_force * u_s, axis=-1))
    )
    expected_radial = -2.0 * math.pi * sigma
    assert abs(total_radial - expected_radial) / abs(expected_radial) < 0.08

    # Reverse-mode AD wrt phase state is 100% finite even on interior particles with delta == 0.
    small_t = target_pts[:16]
    small_s = source_pts[:16]
    t_small, st_t = _make_wcsph_phase_2d("d_ad", small_t, spacing=spacing)
    s_small, st_s = _make_wcsph_phase_2d("a_ad", small_s, spacing=spacing)
    rel_small = (
        phx.discretization.DenseBipartiteParticleNeighborhoodPlan(16 * 16)
        .prepare(
            t_small.dynamics.particles,
            s_small.dynamics.particles,
            target_population_id="d_ad",
            source_population_id="a_ad",
        )
        .build(small_t, small_s)
    )
    grad_t = jax.grad(
        lambda st: jnp.sum(
            phx.discretization.balanced_interface_force(
                plan, t_small, s_small, rel_small, st, st_s
            ).target_surface_force
            ** 2
        )
    )(st_t)
    assert bool(jnp.all(jnp.isfinite(grad_t)))


@pytest.mark.strict_jax
def test_reconstruct_free_surface_autodiff_finite_on_2d_disk() -> None:
    spacing = 0.12
    h = 1.5 * spacing
    positions = _disk_grid_2d(0.4, spacing)
    r = jnp.sqrt(jnp.maximum(jnp.sum(positions * positions, axis=-1), 1e-30))
    normals = jnp.where(r[:, None] > 1e-12, positions / r[:, None], 0.0)
    count = positions.shape[0]
    surface = phx.discretization.FreeSurfaceState(
        completeness=jnp.ones((count,), dtype=jnp.float64),
        normal=normals,
        normal_magnitude=jnp.ones((count,), dtype=jnp.float64),
        maximum_cone_projection=jnp.zeros((count,), dtype=jnp.float64),
        neighbor_count=jnp.full((count,), 8, dtype=jnp.int32),
        hard_mask=jnp.ones((count,), dtype=jnp.bool_),
        smooth_weight=jnp.ones((count,), dtype=jnp.float64),
        ambiguous_mask=jnp.zeros((count,), dtype=jnp.bool_),
    )
    plan = phx.discretization.FreeSurfaceReconstructionPlan()
    volumes = jnp.full((count,), spacing**2, dtype=jnp.float64)

    grad_pos = jax.grad(
        lambda pos: jnp.sum(
            phx.discretization.reconstruct_free_surface(
                plan, pos, surface, h, volumes=volumes
            ).curvature
            ** 2
        )
    )(positions)
    assert bool(jnp.all(jnp.isfinite(grad_pos)))
