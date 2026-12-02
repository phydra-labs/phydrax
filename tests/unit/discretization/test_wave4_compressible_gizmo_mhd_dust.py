#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit and physics verification tests for Wave 4 compressible, GIZMO, SPMHD, and dust methods."""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.discretization.particle import (
    adaptive_h_implicit_tangent,
    adaptive_smoothing_state,
    AdaptiveHRootPlan,
    AlgebraicSmoothingLengthPlan,
    asph_kernel_value_and_gradient,
    ballabio_from_dust_fractions,
    borve_tensile_ramp,
    CompSPHPlan,
    CoupledSummationSmoothingLengthPlan,
    crk_reproducing_gradient,
    CRKSPHPlan,
    CubicSplineSPHKernel,
    CullenDehnenSwitch,
    DenseParticleNeighborhoodPlan,
    DensityEnergySPHPlan,
    dust_fractions_from_ballabio,
    evaluate_compsph,
    evaluate_crksph,
    evaluate_cullen_dehnen_switch,
    evaluate_density_energy_sph,
    evaluate_gizmo_mfm,
    evaluate_gizmo_mfv,
    evaluate_magma2_entropy_trigger,
    evaluate_multigrain_one_fluid_dust,
    evaluate_nonideal_mhd_two_pass,
    evaluate_owen_asph_tensor,
    evaluate_pressure_energy_sph,
    evaluate_read_hayfield_switch,
    evaluate_remix_gdfr_sph,
    evaluate_sphenix_conductivity,
    evaluate_spmhd,
    evaluate_tricco_price_cleaning,
    gizmo_face_geometry,
    gizmo_limited_face_states,
    GizmoMFMPlan,
    GizmoMFVPlan,
    MAGMA2EntropyTrigger,
    MultiGrainOneFluidDustPlan,
    OwenASPHTensorPlan,
    particle_pair_geometry,
    ParticleBox,
    ParticleDiscretization,
    ParticleExecutionPolicy,
    ParticlePairGeometry,
    ParticlePairRelation,
    ParticleSetPlan,
    ParticleSPMHDPlan,
    PressureEnergySPHPlan,
    ReadHayfieldSwitch,
    REMIXGDFRSPHPlan,
    SemiImplicitTwoFluidDragPlan,
    solve_adaptive_h_root,
    SPHENIXShockGatedConductivity,
    step_compsph,
    step_sph_two_fluid_drag,
    step_two_fluid_drag,
    variable_h_density,
    variable_h_number_density,
    variable_h_pressure_gradient,
    WendlandC2SPHKernel,
    WendlandC4SPHKernel,
)
from phydrax.sparse import EdgeRelation


def _periodic_1d_cloud(
    count: int = 32,
    *,
    masses: Array | None = None,
    jitter: float = 0.0,
    periodic: bool = True,
) -> tuple[
    ParticleDiscretization,
    Array,
    ParticlePairRelation,
    ParticlePairGeometry,
    ParticleBox,
    float,
]:
    spacing = 1.0 / count
    mass_arr = (
        jnp.full((count,), spacing, dtype=jnp.float64) if masses is None else masses
    )
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int64),
        mass_arr,
        ambient_dimension=1,
    ).prepare()
    box = ParticleBox(
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        periodic_axes=(periodic,),
    )
    pos = (jnp.arange(count, dtype=jnp.float64) + 0.5)[:, None] * spacing
    if jitter != 0.0:
        pos = pos + jitter * spacing * jnp.sin(4.0 * jnp.pi * pos)
    neighborhood = (
        DenseParticleNeighborhoodPlan(count * (count - 1) // 2, box=box)
        .prepare(particles)
        .build(pos)
    )
    pairs = neighborhood.pair_relation
    geom = particle_pair_geometry(pos, pairs, box=box)
    return particles, pos, pairs, geom, box, spacing


def _periodic_2d_cloud(
    nx: int = 8,
    ny: int = 8,
    *,
    jitter: float = 0.0,
) -> tuple[
    ParticleDiscretization,
    Array,
    ParticlePairRelation,
    ParticlePairGeometry,
    ParticleBox,
    float,
]:
    count = nx * ny
    dx = 1.0 / nx
    dy = 1.0 / ny
    gx = (jnp.arange(nx, dtype=jnp.float64) + 0.5) * dx
    gy = (jnp.arange(ny, dtype=jnp.float64) + 0.5) * dy
    xx, yy = jnp.meshgrid(gx, gy, indexing="ij")
    pos = jnp.stack((xx.reshape((-1,)), yy.reshape((-1,))), axis=-1)
    if jitter != 0.0:
        shift_x = jitter * dx * jnp.sin(2.0 * jnp.pi * pos[:, 1])
        shift_y = jitter * dy * jnp.cos(2.0 * jnp.pi * pos[:, 0])
        pos = pos + jnp.stack((shift_x, shift_y), axis=-1)
    masses = jnp.full((count,), dx * dy, dtype=jnp.float64)
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int64),
        masses,
        ambient_dimension=2,
    ).prepare()
    box = ParticleBox(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        periodic_axes=(True, True),
    )
    neighborhood = (
        DenseParticleNeighborhoodPlan(count * (count - 1) // 2, box=box)
        .prepare(particles)
        .build(pos)
    )
    pairs = neighborhood.pair_relation
    geom = particle_pair_geometry(pos, pairs, box=box)
    return particles, pos, pairs, geom, box, dx


# ---------------------------------------------------------------------------
# 1. Unequal-mass two-kernel adaptive smoothing, implicit AD, & Owen ASPH
# ---------------------------------------------------------------------------


def test_unequal_mass_two_kernel_uniform_neighbors_and_variational_factors() -> None:
    count = 24
    spacing = 1.0 / count
    # 10:1 particle mass jump on a uniform lattice.
    unequal_masses = jnp.where(
        jnp.arange(count) < count // 2,
        10.0 * spacing,
        1.0 * spacing,
    )
    particles, _, pairs, geom, _, _ = _periodic_1d_cloud(count, masses=unequal_masses)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()

    plan_num = CoupledSummationSmoothingLengthPlan(
        1.25,
        0.5 * spacing,
        6.0 * spacing,
        tolerance=1e-10,
        maximum_iterations=30,
        weight_mode="number-density-unequal-mass",
    )
    state_num = adaptive_smoothing_state(
        plan_num,
        particles,
        pairs,
        geom,
        kernel,
        execution,
        initial_h=jnp.full((count,), 1.4 * spacing),
    )
    assert bool(state_num.converged)
    assert float(state_num.residual) < 1e-10
    # Under number-density mode, smoothing length stays uniform across the 10:1 mass jump.
    h_spread = float(
        jnp.max(state_num.smoothing_length) - jnp.min(state_num.smoothing_length)
    )
    assert h_spread < 1e-11
    # Verify exact identity zeta_i == (rho_i / n_i) * (1 - omega_i).
    expected_zeta = (state_num.density / state_num.number_density) * (
        1.0 - state_num.omega
    )
    assert jnp.allclose(state_num.zeta, expected_zeta, atol=1e-12)

    # Compare against mass-density mode on the same 10:1 jump (h varies strongly across jump).
    plan_mass = AdaptiveHRootPlan(
        1.25, 1, 0.2 * spacing, 8.0 * spacing, weight_mode="mass-density"
    )
    state_mass = adaptive_smoothing_state(
        plan_mass,
        particles,
        pairs,
        geom,
        kernel,
        execution,
        initial_h=jnp.full((count,), 1.4 * spacing),
    )
    assert (
        float(jnp.max(state_mass.smoothing_length) / jnp.min(state_mass.smoothing_length))
        > 1.5
    )

    # Two-kernel variational pressure gradient conserves momentum identically.
    pressure = jnp.linspace(0.8, 1.4, count, dtype=jnp.float64)
    grad_p = variable_h_pressure_gradient(
        particles, state_num.density, pressure, state_num, pairs, geom, kernel, execution
    )
    assert jnp.allclose(jnp.sum(grad_p, axis=0), 0.0, atol=1e-13)

    # For equal masses, number-density-unequal-mass collapses identically onto mass-density.
    eq_particles, _, eq_pairs, eq_geom, _, _ = _periodic_1d_cloud(count, jitter=0.15)
    st_m = adaptive_smoothing_state(
        AdaptiveHRootPlan(
            1.25, 1, 0.5 * spacing, 4.0 * spacing, weight_mode="mass-density"
        ),
        eq_particles,
        eq_pairs,
        eq_geom,
        kernel,
        execution,
    )
    st_n = adaptive_smoothing_state(
        AdaptiveHRootPlan(
            1.25,
            1,
            0.5 * spacing,
            4.0 * spacing,
            weight_mode="number-density-unequal-mass",
        ),
        eq_particles,
        eq_pairs,
        eq_geom,
        kernel,
        execution,
    )
    assert jnp.allclose(st_m.smoothing_length, st_n.smoothing_length, atol=1e-10)
    gp_m = variable_h_pressure_gradient(
        eq_particles, st_m.density, pressure, st_m, eq_pairs, eq_geom, kernel, execution
    )
    gp_n = variable_h_pressure_gradient(
        eq_particles, st_n.density, pressure, st_n, eq_pairs, eq_geom, kernel, execution
    )
    assert jnp.allclose(gp_m, gp_n, atol=1e-10)


@pytest.mark.parametrize(
    "weight_mode",
    ["mass-density", "number-density-unequal-mass"],
)
def test_adaptive_h_root_implicit_ad_matches_fd(
    weight_mode: str,
) -> None:
    count = 16
    spacing = 1.0 / count
    masses = jnp.where(jnp.arange(count) < count // 2, 3.0 * spacing, 1.0 * spacing)
    particles, pos0, pairs, _, box, _ = _periodic_1d_cloud(
        count, masses=masses, jitter=0.1
    )
    kernel = WendlandC4SPHKernel(1)
    execution = ParticleExecutionPolicy()
    plan = AdaptiveHRootPlan(
        1.3,
        1,
        0.2 * spacing,
        5.0 * spacing,
        tolerance=1e-11,
        maximum_iterations=35,
        weight_mode=weight_mode,  # ty: ignore[invalid-argument-type]
    )
    h_init = jnp.full((count,), 1.4 * spacing, dtype=jnp.float64)
    weights = jnp.linspace(0.5, 1.5, count, dtype=jnp.float64)

    def solve_from_positions(positions: Array) -> Array:
        geom = particle_pair_geometry(positions, pairs, box=box)
        res = solve_adaptive_h_root(
            plan,
            masses,
            lambda h: variable_h_density(particles, pairs, geom, kernel, h, execution),
            h_init,
            number_density_function=lambda h: variable_h_number_density(
                particles, pairs, geom, kernel, h, execution
            ),
        )
        return jnp.sum(weights * res.smoothing_length)

    grad_ad = jax.grad(solve_from_positions)(pos0)
    eps = 1e-6
    grad_fd = jnp.zeros_like(pos0)
    for idx in range(count):
        delta = jnp.zeros_like(pos0).at[idx, 0].set(eps)
        fd = (solve_from_positions(pos0 + delta) - solve_from_positions(pos0 - delta)) / (
            2.0 * eps
        )
        grad_fd = grad_fd.at[idx, 0].set(fd)

    assert jnp.all(jnp.isfinite(grad_ad))
    assert jnp.allclose(grad_ad, grad_fd, rtol=1e-5, atol=1e-6)

    # Also verify explicit adaptive_h_implicit_tangent matches finite differences along direction v.
    direction = jnp.sin(2.0 * jnp.pi * pos0)
    geom0 = particle_pair_geometry(pos0, pairs, box=box)
    root0 = solve_adaptive_h_root(
        plan,
        masses,
        lambda h: variable_h_density(particles, pairs, geom0, kernel, h, execution),
        h_init,
        number_density_function=lambda h: variable_h_number_density(
            particles, pairs, geom0, kernel, h, execution
        ),
    )
    assert bool(root0.successful)

    def residual_at_positions(positions: Array) -> Array:
        geom = particle_pair_geometry(positions, pairs, box=box)
        h_fixed = root0.smoothing_length
        if weight_mode == "mass-density":
            rho = variable_h_density(particles, pairs, geom, kernel, h_fixed, execution)
            return h_fixed - plan.eta * (masses / rho)
        num = variable_h_number_density(
            particles, pairs, geom, kernel, h_fixed, execution
        )
        return h_fixed - plan.eta / num

    _, dr_dp = jax.jvp(residual_at_positions, (pos0,), (direction,))
    tangent = adaptive_h_implicit_tangent(root0, dr_dp)
    _, dh_fd_ad = jax.jvp(
        lambda positions: (
            solve_adaptive_h_root(
                plan,
                masses,
                lambda h: variable_h_density(
                    particles,
                    pairs,
                    particle_pair_geometry(positions, pairs, box=box),
                    kernel,
                    h,
                    execution,
                ),
                h_init,
                number_density_function=lambda h: variable_h_number_density(
                    particles,
                    pairs,
                    particle_pair_geometry(positions, pairs, box=box),
                    kernel,
                    h,
                    execution,
                ),
            ).smoothing_length
        ),
        (pos0,),
        (direction,),
    )
    assert jnp.allclose(tangent, dh_fd_ad, rtol=1e-6, atol=1e-7)


@pytest.mark.strict_jax
def test_owen_asph_tensor_spd_shear_alignment_bounds_and_kernel_grad() -> None:
    plan_2d = OwenASPHTensorPlan(2, 0.05, 0.5, maximum_anisotropy=3.0, quality_target=0.1)
    h0 = 0.2
    eye2 = jnp.eye(2, dtype=jnp.float64)[None, :, :]
    tensor_init = jnp.broadcast_to((1.0 / h0) * eye2, (4, 2, 2))
    # Pure shear v = (gamma_dot * y, 0): L = [[0, gamma_dot], [0, 0]].
    vel_grad = jnp.broadcast_to(
        jnp.asarray([[0.0, 2.0], [0.0, 0.0]], dtype=jnp.float64)[None, :, :],
        (4, 2, 2),
    )
    state = evaluate_owen_asph_tensor(plan_2d, tensor_init, vel_grad, 0.25)
    assert jnp.all(state.successful)
    # Strictly symmetric positive definite.
    h_mat = state.smoothing_tensor
    assert jnp.allclose(h_mat, jnp.swapaxes(h_mat, -1, -2), atol=1e-13)
    assert jnp.all(state.principal_scales > 0.0)
    assert jnp.all(state.anisotropy_ratio <= plan_2d.maximum_anisotropy + 1e-12)
    # Incompressible pure shear preserves det(H) = 1 / h0^2.
    assert jnp.allclose(state.determinant, 1.0 / (h0 * h0), rtol=1e-5)
    # Principal stretching axis (+45 deg = (1, 1)/sqrt(2)) has smaller H-eigenvalue (larger h).
    e_stretch = jnp.asarray([1.0, 1.0], dtype=jnp.float64) / jnp.sqrt(2.0)
    e_compress = jnp.asarray([-1.0, 1.0], dtype=jnp.float64) / jnp.sqrt(2.0)
    scale_stretch = float(e_stretch @ h_mat[0] @ e_stretch)
    scale_compress = float(e_compress @ h_mat[0] @ e_compress)
    assert scale_stretch < 1.0 / h0 < scale_compress
    assert jnp.all(state.psi_gradient_norm > 0.0)

    # Extreme shear stays smoothly bounded below maximum_anisotropy.
    extreme = evaluate_owen_asph_tensor(plan_2d, tensor_init, 50.0 * vel_grad, 1.0)
    assert jnp.all(extreme.successful)
    assert jnp.all(extreme.anisotropy_ratio <= plan_2d.maximum_anisotropy + 1e-12)
    assert jnp.all(extreme.effective_h >= plan_2d.minimum_h - 1e-12)
    assert jnp.all(extreme.effective_h <= plan_2d.maximum_h + 1e-12)

    # 3D SPD check and differentiability.
    plan_3d = OwenASPHTensorPlan(3, 0.05, 0.5, maximum_anisotropy=2.5)
    t3 = jnp.broadcast_to(5.0 * jnp.eye(3, dtype=jnp.float64)[None, :, :], (2, 3, 3))
    l3 = jnp.broadcast_to(
        jnp.asarray(
            [[-0.3, 1.2, 0.0], [0.0, 0.2, -0.4], [0.1, 0.0, 0.1]], dtype=jnp.float64
        )[None, :, :],
        (2, 3, 3),
    )
    st3 = evaluate_owen_asph_tensor(plan_3d, t3, l3, 0.2)
    assert jnp.all(st3.successful)
    assert jnp.all(st3.anisotropy_ratio <= 2.5 + 1e-12)
    grad_l3 = jax.grad(
        lambda lg: jnp.sum(
            evaluate_owen_asph_tensor(plan_3d, t3, lg, 0.2).smoothing_tensor
        )
    )(l3)
    assert jnp.all(jnp.isfinite(grad_l3))

    # ASPH kernel gradient matches jax.grad of W(r, H) wrt r.
    kernel_2d = WendlandC2SPHKernel(2)
    r_vec = jnp.asarray([0.07, -0.04], dtype=jnp.float64)
    h_single = h_mat[0]
    val, grad_analytic, psi_h = asph_kernel_value_and_gradient(kernel_2d, r_vec, h_single)
    grad_ad = jax.grad(
        lambda r: asph_kernel_value_and_gradient(kernel_2d, r, h_single)[0]
    )(r_vec)
    assert float(val) > 0.0
    assert jnp.allclose(psi_h, h_single @ r_vec, atol=1e-14)
    assert jnp.allclose(grad_analytic, grad_ad, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. Compressible SPH flavors & dissipation switches
# ---------------------------------------------------------------------------


def test_all_five_compressible_sph_flavors_conservation_and_sod_shock() -> None:
    count = 32
    particles, pos, pairs, geom, box, spacing = _periodic_1d_cloud(
        count, jitter=0.05, periodic=False
    )
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.5 * spacing, dtype=jnp.float64)
    gamma = 1.4

    # Non-symmetric shock-tube initial condition with non-zero velocity.
    left_side = pos[:, 0] < 0.5
    rho = jnp.where(left_side, 1.0, 0.25)
    pressure = jnp.where(left_side, 1.0, 0.1)
    u = pressure / ((gamma - 1.0) * rho)
    vel = (-0.3 * jnp.sin(2.0 * jnp.pi * pos[:, 0]))[:, None]
    cond = SPHENIXShockGatedConductivity(alpha_u_max=0.5)

    res_de = evaluate_density_energy_sph(
        DensityEnergySPHPlan(gamma=gamma),
        particles,
        rho,
        vel,
        u,
        h,
        pairs,
        geom,
        kernel,
        execution,
        conductivity=cond,
    )
    res_pe = evaluate_pressure_energy_sph(
        PressureEnergySPHPlan(gamma=gamma),
        particles,
        vel,
        u,
        h,
        pairs,
        geom,
        kernel,
        execution,
        conductivity=cond,
    )
    res_remix = evaluate_remix_gdfr_sph(
        REMIXGDFRSPHPlan(gamma=gamma),
        particles,
        vel,
        u,
        h,
        pairs,
        geom,
        kernel,
        execution,
        conductivity=cond,
    )
    res_comp = evaluate_compsph(
        CompSPHPlan(gamma=gamma),
        particles,
        rho,
        vel,
        u,
        h,
        pairs,
        geom,
        kernel,
        execution,
        conductivity=cond,
    )
    res_crk = evaluate_crksph(
        CRKSPHPlan(gamma=gamma),
        particles,
        rho,
        vel,
        u,
        h,
        pairs,
        geom,
        kernel,
        execution,
        conductivity=cond,
    )

    for res in (res_de, res_pe, res_remix, res_comp, res_crk):
        assert bool(res.successful)
        assert jnp.allclose(res.net_force, 0.0, atol=1e-12)
        assert float(jnp.abs(res.total_energy_rate)) < 1e-12
        assert float(res.viscous_heating_rate) >= -1e-15

    # Short 1D Sod shock evolution with DensityEnergySPH verifies rightward shock acceleration.
    sod_vel = jnp.zeros((count, 1), dtype=jnp.float64)
    sod_pos = pos
    sod_u = u
    sod_masses = jnp.where(left_side, 1.0 * spacing, 0.25 * spacing)
    sod_particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int64), sod_masses, ambient_dimension=1
    ).prepare()
    sod_plan = DensityEnergySPHPlan(gamma=gamma, alpha_viscosity=1.0, beta_viscosity=2.0)
    dt = 0.002
    for _ in range(5):
        sod_geom = particle_pair_geometry(sod_pos, pairs, box=box)
        sod_rho = variable_h_density(sod_particles, pairs, sod_geom, kernel, h, execution)
        sod_res = evaluate_density_energy_sph(
            sod_plan,
            sod_particles,
            sod_rho,
            sod_vel,
            sod_u,
            h,
            pairs,
            sod_geom,
            kernel,
            execution,
        )
        sod_vel = sod_vel + dt * sod_res.acceleration
        sod_u = sod_u + dt * sod_res.internal_energy_rate
        sod_pos = sod_pos + dt * sod_vel
    # Particles near the diaphragm (x ~ 0.5) must accelerate strictly to the right (+x).
    mid = count // 2
    assert float(jnp.mean(sod_vel[mid - 2 : mid + 2, 0])) > 0.01
    assert jnp.all(sod_u > 0.0)


def test_pressure_energy_contact_and_remix_1e4_density_jump_zero_pressure_blip() -> None:
    count = 32
    spacing = 1.0 / count
    gamma = 5.0 / 3.0
    p0 = 1.0
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.5 * spacing, dtype=jnp.float64)

    # 1. Pressure-Energy SPH across 10:1 contact discontinuity at constant P = p0.
    is_left = jnp.arange(count) < count // 2
    masses_10 = jnp.where(is_left, 10.0 * spacing, 1.0 * spacing)
    p10, _, pairs10, geom10, _, _ = _periodic_1d_cloud(count, masses=masses_10)
    rho_true_10 = jnp.where(is_left, 10.0, 1.0)
    u_10 = p0 / ((gamma - 1.0) * rho_true_10)
    vel_0 = jnp.zeros((count, 1), dtype=jnp.float64)

    rho_sph_10 = variable_h_density(p10, pairs10, geom10, kernel, h, execution)
    # Naive density-energy SPH has a large pressure blip at the contact discontinuity.
    p_naive_10 = (gamma - 1.0) * rho_sph_10 * u_10
    assert float(jnp.max(jnp.abs(p_naive_10 - p0))) > 0.5

    # Pressure-Energy SPH eliminates the pressure blip completely (uniform pressure across 10:1 jump).
    pe_res = evaluate_pressure_energy_sph(
        PressureEnergySPHPlan(gamma=gamma),
        p10,
        vel_0,
        u_10,
        h,
        pairs10,
        geom10,
        kernel,
        execution,
    )
    assert float(jnp.max(pe_res.pressure) - jnp.min(pe_res.pressure)) < 1e-12
    assert float(jnp.max(jnp.abs(pe_res.pressure - p0))) < 0.01
    assert float(jnp.max(jnp.abs(pe_res.force))) < 1e-11

    # 2. REMIX across a 10^4 multi-material planetary density jump at constant P = p0.
    masses_1e4 = jnp.where(is_left, 1.0e4 * spacing, 1.0 * spacing)
    p1e4, _, pairs4, geom4, _, _ = _periodic_1d_cloud(count, masses=masses_1e4)
    rho_true_4 = jnp.where(is_left, 1.0e4, 1.0)
    u_4 = p0 / ((gamma - 1.0) * rho_true_4)
    mat_ids = jnp.where(is_left, 0, 1).astype(jnp.int32)

    remix_res = evaluate_remix_gdfr_sph(
        REMIXGDFRSPHPlan(gamma=gamma, cross_material_conductivity=0.0),
        p1e4,
        vel_0,
        u_4,
        h,
        pairs4,
        geom4,
        kernel,
        execution,
        material_ids=mat_ids,
        conductivity=SPHENIXShockGatedConductivity(alpha_u_max=1.0),
    )
    assert bool(remix_res.successful)
    # Zero pressure blip across the 10^4 density jump (strictly uniform pressure!).
    assert float(jnp.max(remix_res.pressure) - jnp.min(remix_res.pressure)) < 1e-11
    assert float(jnp.max(jnp.abs(remix_res.pressure - p0))) < 0.01
    assert float(jnp.max(jnp.abs(remix_res.force))) < 1e-11
    # Material-ID gate prevents any heat bleed across the 10^4 interface.
    assert float(jnp.max(jnp.abs(remix_res.conductivity_rate))) < 1e-12


@pytest.mark.parametrize("weight_mode", ["owen-entropy", "pressure-weighted", "equal"])
def test_compsph_exact_discrete_finite_step_total_energy_conservation(
    weight_mode: str,
) -> None:
    count = 24
    particles, pos, pairs, geom, _, spacing = _periodic_1d_cloud(count, jitter=0.12)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.5 * spacing, dtype=jnp.float64)
    rho = 1.0 + 0.3 * jnp.cos(2.0 * jnp.pi * pos[:, 0])
    vel = (0.8 * jnp.sin(2.0 * jnp.pi * pos[:, 0]))[:, None]
    u = 1.5 + 0.6 * jnp.sin(4.0 * jnp.pi * pos[:, 0])

    plan = CompSPHPlan(
        gamma=5.0 / 3.0,
        alpha_viscosity=1.0,
        beta_viscosity=2.0,
        weight_mode=weight_mode,  # ty: ignore[invalid-argument-type]
    )
    step = step_compsph(
        plan,
        particles,
        pos,
        rho,
        vel,
        u,
        h,
        pairs,
        geom,
        kernel,
        execution,
        0.02,
    )
    assert bool(step.successful)
    assert float(jnp.abs(step.total_energy_drift)) < 1e-12
    assert jnp.allclose(step.net_force, 0.0, atol=1e-12)


def test_crksph_exact_linear_gradient_reproduction_and_van_leer_limiter() -> None:
    particles, pos, pairs, geom, _, dx = _periodic_2d_cloud(7, 7, jitter=0.18)
    kernel = WendlandC2SPHKernel(2)
    execution = ParticleExecutionPolicy()
    count = particles.capacity
    h = jnp.full((count,), 1.8 * dx, dtype=jnp.float64)
    volume = jnp.full((count,), dx * dx, dtype=jnp.float64)

    # Non-periodic interior linear field test (avoid periodic wrap discontinuity).
    non_per_box = ParticleBox(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        periodic_axes=(False, False),
    )
    geom_np = particle_pair_geometry(pos, pairs, box=non_per_box)
    slope = jnp.asarray([2.3, -1.7], dtype=jnp.float64)
    linear_scalar = 0.5 + pos @ slope
    grad_est = crk_reproducing_gradient(
        particles,
        linear_scalar,
        volume,
        h,
        pairs,
        geom_np,
        kernel,
        execution,
        quality_target=0.05,
    )
    assert jnp.allclose(grad_est, jnp.broadcast_to(slope, (count, 2)), atol=1e-11)

    # Smooth linear converging velocity field: van Leer limiter kills spurious artificial viscosity.
    vel_linear = -0.8 * pos
    rho = jnp.ones((count,), dtype=jnp.float64)
    u = jnp.full((count,), 1.5, dtype=jnp.float64)
    res_vl = evaluate_crksph(
        CRKSPHPlan(use_van_leer_limiter=True, quality_target=0.05),
        particles,
        rho,
        vel_linear,
        u,
        h,
        pairs,
        geom_np,
        kernel,
        execution,
        volume=volume,
    )
    res_no_vl = evaluate_crksph(
        CRKSPHPlan(use_van_leer_limiter=False, quality_target=0.05),
        particles,
        rho,
        vel_linear,
        u,
        h,
        pairs,
        geom_np,
        kernel,
        execution,
        volume=volume,
    )
    assert float(res_vl.viscous_heating_rate) < 1e-11
    assert float(res_no_vl.viscous_heating_rate) > 1e-3
    assert jnp.allclose(res_vl.net_force, 0.0, atol=1e-12)
    assert float(jnp.abs(res_vl.total_energy_rate)) < 1e-12
    del geom


def test_shock_switches_zero_in_pure_shear_and_active_in_shock() -> None:
    particles, pos, pairs, _, _, dx = _periodic_2d_cloud(7, 7, jitter=0.05)
    box_np = ParticleBox(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        periodic_axes=(False, False),
    )
    geom = particle_pair_geometry(pos, pairs, box=box_np)
    kernel = WendlandC2SPHKernel(2)
    execution = ParticleExecutionPolicy()
    count = particles.capacity
    h = jnp.full((count,), 1.8 * dx, dtype=jnp.float64)
    rho = jnp.ones((count,), dtype=jnp.float64)
    pressure = jnp.ones((count,), dtype=jnp.float64)
    cs = jnp.ones((count,), dtype=jnp.float64)
    zero_acc = jnp.zeros((count, 2), dtype=jnp.float64)

    # Pure linear shear v = (3.0 * y, 0.0): div(v) == 0 everywhere.
    vel_shear = jnp.stack(
        (3.0 * pos[:, 1], jnp.zeros((count,), dtype=jnp.float64)), axis=-1
    )
    cd_plan = CullenDehnenSwitch(alpha_min=0.0, alpha_max=2.0, quality_target=0.05)
    rh_plan = ReadHayfieldSwitch(alpha_min=0.0, alpha_max=2.0, quality_target=0.05)
    m2_plan = MAGMA2EntropyTrigger(alpha_min=0.0, alpha_max=2.0, quality_target=0.05)

    cd_shear = evaluate_cullen_dehnen_switch(
        cd_plan,
        particles,
        rho,
        vel_shear,
        zero_acc,
        cs,
        h,
        pairs,
        geom,
        kernel,
        execution,
    )
    rh_shear = evaluate_read_hayfield_switch(
        rh_plan, particles, rho, vel_shear, cs, h, pairs, geom, kernel, execution
    )
    m2_shear = evaluate_magma2_entropy_trigger(
        m2_plan,
        particles,
        rho,
        vel_shear,
        pressure,
        cs,
        h,
        pairs,
        geom,
        kernel,
        execution,
    )
    assert float(jnp.max(cd_shear.alpha)) < 1e-8
    assert float(jnp.max(rh_shear.alpha)) < 1e-8
    assert float(jnp.max(m2_shear.alpha)) < 1e-8

    # Strong converging shock profile v_x = -6 * tanh((x - 0.5) / 0.1).
    vx_shock = -6.0 * jnp.tanh((pos[:, 0] - 0.5) / 0.1)
    vel_shock = jnp.stack((vx_shock, jnp.zeros((count,), dtype=jnp.float64)), axis=-1)
    cd_shock = evaluate_cullen_dehnen_switch(
        cd_plan,
        particles,
        rho,
        vel_shock,
        zero_acc,
        cs,
        h,
        pairs,
        geom,
        kernel,
        execution,
    )
    rh_shock = evaluate_read_hayfield_switch(
        rh_plan, particles, rho, vel_shock, cs, h, pairs, geom, kernel, execution
    )
    m2_shock = evaluate_magma2_entropy_trigger(
        m2_plan,
        particles,
        rho,
        vel_shock,
        pressure,
        cs,
        h,
        pairs,
        geom,
        kernel,
        execution,
    )
    assert float(jnp.max(cd_shock.alpha)) > 0.5
    assert float(jnp.max(rh_shock.alpha)) > 0.5
    assert float(jnp.max(m2_shock.alpha)) > 0.5

    # Exponential post-shock decay when transitioning from active alpha back to shear.
    cd_decay = evaluate_cullen_dehnen_switch(
        cd_plan,
        particles,
        rho,
        vel_shear,
        zero_acc,
        cs,
        h,
        pairs,
        geom,
        kernel,
        execution,
        previous_alpha=cd_shock.alpha,
        dt=0.5,
    )
    assert float(jnp.max(cd_decay.alpha)) < float(jnp.max(cd_shock.alpha))


def test_sphenix_shock_gated_conductivity_hydrostatic_and_shock() -> None:
    count = 24
    particles, pos, pairs, _, _, spacing = _periodic_1d_cloud(count, periodic=False)
    box_np = ParticleBox(
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        periodic_axes=(False,),
    )
    geom = particle_pair_geometry(pos, pairs, box=box_np)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.5 * spacing, dtype=jnp.float64)

    # Hydrostatic equilibrium: rho = 1.0, g = -1.0, dP/dx = rho * g => P(x) = 2.0 - x.
    rho = jnp.ones((count,), dtype=jnp.float64)
    grav = jnp.full((count, 1), -1.0, dtype=jnp.float64)
    pressure = 2.0 - pos[:, 0]
    u = pressure / ((5.0 / 3.0 - 1.0) * rho)
    vel_0 = jnp.zeros((count, 1), dtype=jnp.float64)

    cond_plan = SPHENIXShockGatedConductivity(alpha_u_max=1.0)
    # 1) Gravity-balanced hydrostatic equilibrium -> exact zero conductivity!
    cond_grav = evaluate_sphenix_conductivity(
        cond_plan,
        particles,
        rho,
        pressure,
        u,
        vel_0,
        h,
        pairs,
        geom,
        kernel,
        execution,
        gravity=grav,
    )
    assert float(jnp.max(jnp.abs(cond_grav.rate))) < 1e-13

    # 2) Shock-alpha-gated hydrostatic equilibrium (shock_alpha == 0) -> exact zero conductivity!
    cond_gated = evaluate_sphenix_conductivity(
        cond_plan,
        particles,
        rho,
        pressure,
        u,
        vel_0,
        h,
        pairs,
        geom,
        kernel,
        execution,
        shock_alpha=jnp.zeros((count,), dtype=jnp.float64),
    )
    assert float(jnp.max(jnp.abs(cond_gated.rate))) < 1e-13

    # 3) Active shock (shock_alpha = 1.0, no gravity): smooths heat, conserves energy, produces entropy!
    cond_shock = evaluate_sphenix_conductivity(
        cond_plan,
        particles,
        rho,
        pressure,
        u,
        vel_0,
        h,
        pairs,
        geom,
        kernel,
        execution,
        shock_alpha=jnp.ones((count,), dtype=jnp.float64),
    )
    assert float(jnp.max(jnp.abs(cond_shock.rate))) > 1e-2
    assert float(jnp.abs(cond_shock.total_energy_rate)) < 1e-13
    assert float(cond_shock.entropy_production_rate) > 0.0

    # 4) Full CRKSPH + SPHENIX hydrostatic equilibrium force balance (a_hydro + g == 0 in interior).
    crk_hs = evaluate_crksph(
        CRKSPHPlan(gamma=5.0 / 3.0, alpha_viscosity=1.0, quality_target=0.05),
        particles,
        rho,
        vel_0,
        u,
        h,
        pairs,
        geom,
        kernel,
        execution,
        conductivity=cond_plan,
        gravity=grav,
    )
    assert bool(crk_hs.successful)
    interior = slice(4, count - 4)
    assert float(jnp.max(jnp.abs(crk_hs.acceleration[interior] + grav[interior]))) < 1e-11
    assert float(jnp.max(jnp.abs(crk_hs.conductivity_rate))) < 1e-13


# ---------------------------------------------------------------------------
# 3. GIZMO MFM & MFV (Euler, Ideal MHD, GLM MHD, Sod shock, smooth AD)
# ---------------------------------------------------------------------------


def test_gizmo_mfm_and_mfv_conservation_and_uniform_flow() -> None:
    particles, pos, pairs, geom, _, dx = _periodic_2d_cloud(7, 7)
    kernel = CubicSplineSPHKernel(2)
    execution = ParticleExecutionPolicy()
    count = particles.capacity
    # Kernel support 2h = 3.0 * dx < 3.5 * dx = L / 2 (strictly inside periodic Nyquist radius).
    h = jnp.full((count,), 1.5 * dx, dtype=jnp.float64)

    # Uniform flow preservation (zero drift).
    rho_u = jnp.full((count,), 1.3, dtype=jnp.float64)
    vel_u = jnp.broadcast_to(jnp.asarray([1.5, -0.7], dtype=jnp.float64), (count, 2))
    p_u = jnp.full((count,), 2.2, dtype=jnp.float64)

    mfm_euler = GizmoMFMPlan(gamma=1.4, physics_mode="euler")
    mfv_euler = GizmoMFVPlan(gamma=1.4, physics_mode="euler")
    res_u_mfm = evaluate_gizmo_mfm(
        mfm_euler, particles, rho_u, vel_u, p_u, h, pairs, geom, kernel, execution
    )
    res_u_mfv = evaluate_gizmo_mfv(
        mfv_euler, particles, rho_u, vel_u, p_u, h, pairs, geom, kernel, execution
    )
    for res in (res_u_mfm, res_u_mfv):
        assert bool(res.successful)
        assert float(jnp.max(jnp.abs(res.mass_rate))) < 1e-12
        assert float(jnp.max(jnp.abs(res.momentum_rate))) < 1e-12
        assert float(jnp.max(jnp.abs(res.total_energy_rate))) < 1e-12

    # Non-uniform shocked Euler state: exact conservation in MFM and MFV.
    rho_s = 1.0 + 0.5 * jnp.sin(2.0 * jnp.pi * pos[:, 0])
    vel_s = jnp.stack(
        (
            0.6 * jnp.cos(2.0 * jnp.pi * pos[:, 0]),
            -0.4 * jnp.sin(2.0 * jnp.pi * pos[:, 1]),
        ),
        axis=-1,
    )
    p_s = 1.2 + 0.7 * jnp.cos(2.0 * jnp.pi * (pos[:, 0] + pos[:, 1]))
    res_s_mfm = evaluate_gizmo_mfm(
        mfm_euler, particles, rho_s, vel_s, p_s, h, pairs, geom, kernel, execution
    )
    res_s_mfv = evaluate_gizmo_mfv(
        mfv_euler, particles, rho_s, vel_s, p_s, h, pairs, geom, kernel, execution
    )
    assert bool(res_s_mfm.successful) and bool(res_s_mfv.successful)
    # MFM has exact zero mass flux; MFV has non-zero mass exchange summing to zero.
    assert float(jnp.max(jnp.abs(res_s_mfm.mass_rate))) == 0.0
    assert float(jnp.max(jnp.abs(res_s_mfv.mass_rate))) > 1e-4
    assert float(jnp.abs(res_s_mfv.net_mass_rate)) < 1e-13
    assert jnp.allclose(res_s_mfm.net_momentum_rate, 0.0, atol=1e-13)
    assert jnp.allclose(res_s_mfv.net_momentum_rate, 0.0, atol=1e-13)
    assert float(jnp.abs(res_s_mfm.net_energy_rate)) < 1e-13
    assert float(jnp.abs(res_s_mfv.net_energy_rate)) < 1e-13

    # Ideal MHD & GLM MHD conservation via HLLD.
    mag = jnp.stack(
        (
            jnp.full((count,), 0.8, dtype=jnp.float64),
            0.3 * jnp.sin(2.0 * jnp.pi * pos[:, 0]),
            0.2 * jnp.cos(2.0 * jnp.pi * pos[:, 1]),
        ),
        axis=-1,
    )
    psi_glm = 0.1 * jnp.sin(2.0 * jnp.pi * pos[:, 0])
    res_mhd_mfm = evaluate_gizmo_mfm(
        GizmoMFMPlan(gamma=5.0 / 3.0, physics_mode="ideal-mhd"),
        particles,
        rho_s,
        vel_s,
        p_s,
        h,
        pairs,
        geom,
        kernel,
        execution,
        magnetic_field=mag,
    )
    res_glm_mfv = evaluate_gizmo_mfv(
        GizmoMFVPlan(gamma=5.0 / 3.0, physics_mode="glm-mhd", cleaning_speed=2.0),
        particles,
        rho_s,
        vel_s,
        p_s,
        h,
        pairs,
        geom,
        kernel,
        execution,
        magnetic_field=mag,
        glm_scalar=psi_glm,
    )
    assert bool(res_mhd_mfm.successful) and bool(res_glm_mfv.successful)
    assert float(jnp.max(jnp.abs(res_mhd_mfm.mass_rate))) == 0.0
    assert jnp.allclose(res_mhd_mfm.net_momentum_rate, 0.0, atol=1e-13)
    assert float(jnp.abs(res_mhd_mfm.net_energy_rate)) < 1e-13
    assert res_mhd_mfm.net_magnetic_flux_rate is not None
    assert jnp.allclose(res_mhd_mfm.net_magnetic_flux_rate, 0.0, atol=1e-13)
    assert float(jnp.abs(res_glm_mfv.net_mass_rate)) < 1e-13
    assert jnp.allclose(res_glm_mfv.net_momentum_rate, 0.0, atol=1e-13)
    assert float(jnp.abs(res_glm_mfv.net_energy_rate)) < 1e-13
    assert res_glm_mfv.net_magnetic_flux_rate is not None
    assert jnp.allclose(res_glm_mfv.net_magnetic_flux_rate, 0.0, atol=1e-13)
    assert res_glm_mfv.glm_rate is not None and jnp.all(
        jnp.isfinite(res_glm_mfv.glm_rate)
    )


def test_gizmo_mfm_sod_shock_tube_and_dual_limiter_monotonicity() -> None:
    count = 40
    spacing = 1.0 / count
    gamma = 1.4
    pos = (jnp.arange(count, dtype=jnp.float64) + 0.5)[:, None] * spacing
    is_left = pos[:, 0] < 0.5
    rho_init = jnp.where(is_left, 1.0, 0.125)
    p_init = jnp.where(is_left, 1.0, 0.1)
    masses = rho_init * spacing
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int64), masses, ambient_dimension=1
    ).prepare()
    box = ParticleBox(
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        periodic_axes=(False,),
    )
    pairs = (
        DenseParticleNeighborhoodPlan(count * (count - 1) // 2, box=box)
        .prepare(particles)
        .build(pos)
        .pair_relation
    )
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.5 * spacing, dtype=jnp.float64)
    geom0 = particle_pair_geometry(pos, pairs, box=box)

    # Check dual slope limiter creates ZERO new extrema across the Sod discontinuity.
    face_geom = gizmo_face_geometry(particles, pairs, geom0, kernel, h, execution)
    prim0 = jnp.stack((rho_init, jnp.zeros((count,), dtype=jnp.float64), p_init), axis=-1)
    q_l, q_r, _ = gizmo_limited_face_states(
        particles,
        prim0,
        h,
        pairs,
        geom0,
        face_geom,
        kernel,
        execution,
        use_dual_limiter=True,
    )
    assert float(jnp.min(q_l[:, 0])) >= 0.125 - 1e-14
    assert float(jnp.max(q_l[:, 0])) <= 1.0 + 1e-14
    assert float(jnp.min(q_r[:, 2])) >= 0.1 - 1e-14
    assert float(jnp.max(q_r[:, 2])) <= 1.0 + 1e-14

    # Advance 10 conservative Lagrangian MFM steps and verify conservation + shock capture.
    plan = GizmoMFMPlan(gamma=gamma, physics_mode="euler", use_dual_limiter=True)
    momentum = jnp.zeros((count, 1), dtype=jnp.float64)
    total_energy = masses * (p_init / ((gamma - 1.0) * rho_init))
    e0_sum = float(jnp.sum(total_energy))
    dt = 0.0025
    cur_pos = pos
    for _ in range(10):
        geom = particle_pair_geometry(cur_pos, pairs, box=box)
        fg = gizmo_face_geometry(particles, pairs, geom, kernel, h, execution)
        rho = masses / fg.volume
        vel = momentum / masses[:, None]
        u_spec = jnp.maximum(
            total_energy / masses - 0.5 * jnp.sum(vel * vel, axis=-1), 1e-6
        )
        pres = (gamma - 1.0) * rho * u_spec
        res = evaluate_gizmo_mfm(
            plan, particles, rho, vel, pres, h, pairs, geom, kernel, execution
        )
        momentum = momentum + dt * res.momentum_rate
        total_energy = total_energy + dt * res.total_energy_rate
        cur_pos = cur_pos + dt * vel

    assert abs(float(jnp.sum(momentum))) < 1e-12
    assert abs(float(jnp.sum(total_energy)) - e0_sum) < 1e-12
    vel_final = momentum / masses[:, None]
    mid = count // 2
    # Rightward shock wave develops in the center.
    assert float(jnp.mean(vel_final[mid - 2 : mid + 3, 0])) > 0.05


def test_gizmo_smooth_differentiability_across_distorted_particles() -> None:
    # Near-collinear 2D particle layout (severe anisotropy where Frobenius cliff fails).
    count = 8
    xs = jnp.linspace(0.1, 0.9, count, dtype=jnp.float64)
    ys = 0.5 + 1e-5 * jnp.sin(3.0 * jnp.pi * xs)
    pos = jnp.stack((xs, ys), axis=-1)
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int64),
        jnp.full((count,), 0.02, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    box = ParticleBox(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        periodic_axes=(False, False),
    )
    pairs = (
        DenseParticleNeighborhoodPlan(count * (count - 1) // 2, box=box)
        .prepare(particles)
        .build(pos)
        .pair_relation
    )
    kernel = WendlandC2SPHKernel(2)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 0.25, dtype=jnp.float64)
    rho = jnp.linspace(0.8, 1.2, count, dtype=jnp.float64)
    vel = jnp.zeros((count, 2), dtype=jnp.float64)
    pres = jnp.linspace(1.0, 1.5, count, dtype=jnp.float64)
    plan = GizmoMFMPlan(gamma=1.4, quality_target=0.1, use_dual_limiter=False)

    def loss(positions: Array) -> Array:
        geom = particle_pair_geometry(positions, pairs, box=box)
        res = evaluate_gizmo_mfm(
            plan, particles, rho, vel, pres, h, pairs, geom, kernel, execution
        )
        return jnp.sum(res.momentum_rate * res.momentum_rate)

    grad_pos = jax.grad(loss)(pos)
    geom0 = particle_pair_geometry(pos, pairs, box=box)
    fg0 = gizmo_face_geometry(particles, pairs, geom0, kernel, h, execution)
    assert jnp.all(fg0.successful)
    # Cubic ridge adds positive shift on the nearly-1D collinear layout.
    assert float(jnp.min(fg0.regularization_shift)) > 0.0
    assert jnp.all(jnp.isfinite(grad_pos))
    # Verify reverse-mode AD matches central finite differences across coordinates.
    eps = 1.0e-7
    grad_fd = np.zeros_like(np.asarray(pos))
    pos_np = np.asarray(pos)
    for i in range(pos_np.shape[0]):
        for d in range(pos_np.shape[1]):
            delta = jnp.zeros_like(pos).at[i, d].set(eps)
            grad_fd[i, d] = float((loss(pos + delta) - loss(pos - delta)) / (2.0 * eps))
    np.testing.assert_allclose(np.asarray(grad_pos), grad_fd, rtol=1.0e-5, atol=1.0e-6)


# ---------------------------------------------------------------------------
# 4. Price et al. (2018) SPMHD, Multi-Grain 1-Fluid Dust, & Semi-Implicit 2-Fluid Drag
# ---------------------------------------------------------------------------


def test_spmhd_tricco_price_energy_monotone_across_wave_speed_jump() -> None:
    count = 32
    particles, pos, pairs, geom, _, spacing = _periodic_1d_cloud(count)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.6 * spacing, dtype=jnp.float64)

    # Sharp 10x density jump and 5x cleaning-speed jump!
    is_left = pos[:, 0] < 0.5
    rho = jnp.where(is_left, 10.0, 1.0)
    c_h = jnp.where(is_left, 5.0, 1.0)
    b = jnp.stack(
        (
            1.0 + 0.5 * jnp.sin(2.0 * jnp.pi * pos[:, 0]),
            0.3 * jnp.cos(2.0 * jnp.pi * pos[:, 0]),
            jnp.zeros((count,), dtype=jnp.float64),
        ),
        axis=-1,
    )
    psi_t = 0.4 * jnp.cos(4.0 * jnp.pi * pos[:, 0])

    # Undamped Tricco-Price cleaning conserves magnetic + cleaning energy identically.
    undamped_plan = ParticleSPMHDPlan(cleaning_damping_ratio=0.0)
    res_undamped = evaluate_tricco_price_cleaning(
        undamped_plan, particles, rho, b, psi_t, c_h, h, pairs, geom, kernel, execution
    )
    assert float(jnp.abs(res_undamped.cleaning_energy_rate)) < 1e-13

    # Damped Tricco-Price cleaning strictly dissipates energy across the jump: E(t) <= E(0).
    damped_plan = ParticleSPMHDPlan(cleaning_damping_ratio=0.8)
    res_damped = evaluate_tricco_price_cleaning(
        damped_plan, particles, rho, b, psi_t, c_h, h, pairs, geom, kernel, execution
    )
    assert float(res_damped.cleaning_energy_rate) < -1e-4

    # Integrate 20 SSP-RK2 steps and verify E(t_n) <= E(0) strictly at every step.
    e0 = float(res_damped.magnetic_cleaning_energy)
    b_cur = b
    psi_cur = psi_t
    dt = 0.001
    prev_e = e0
    for _ in range(20):
        k1 = evaluate_tricco_price_cleaning(
            damped_plan,
            particles,
            rho,
            b_cur,
            psi_cur,
            c_h,
            h,
            pairs,
            geom,
            kernel,
            execution,
        )
        b_1 = b_cur + dt * k1.magnetic_rate
        psi_1 = psi_cur + dt * k1.psi_tilde_rate
        k2 = evaluate_tricco_price_cleaning(
            damped_plan,
            particles,
            rho,
            b_1,
            psi_1,
            c_h,
            h,
            pairs,
            geom,
            kernel,
            execution,
        )
        b_cur = 0.5 * (b_cur + b_1 + dt * k2.magnetic_rate)
        psi_cur = 0.5 * (psi_cur + psi_1 + dt * k2.psi_tilde_rate)
        e_now = float(
            evaluate_tricco_price_cleaning(
                damped_plan,
                particles,
                rho,
                b_cur,
                psi_cur,
                c_h,
                h,
                pairs,
                geom,
                kernel,
                execution,
            ).magnetic_cleaning_energy
        )
        assert e_now <= prev_e + 1e-12
        prev_e = e_now
    assert prev_e < e0


def test_spmhd_borve_beta_ramp_and_momentum_conservation() -> None:
    # Exact analytical beta-ramp check.
    b_unit = jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64), (5, 3))
    # beta = 2 P / B^2 -> P = [0.25, 0.5, 0.75, 1.0, 2.0] gives beta = [0.5, 1.0, 1.5, 2.0, 4.0].
    p_vals = jnp.asarray([0.25, 0.5, 0.75, 1.0, 2.0], dtype=jnp.float64)
    chi, beta = borve_tensile_ramp(p_vals, b_unit, mu_0=1.0)
    assert jnp.allclose(beta, jnp.asarray([0.5, 1.0, 1.5, 2.0, 4.0]), atol=1e-14)
    assert jnp.allclose(chi, jnp.asarray([1.0, 1.0, 0.5, 0.0, 0.0]), atol=1e-14)

    # Zero magnetic field -> chi == 0 safely without NaN.
    chi_zero, _ = borve_tensile_ramp(
        jnp.asarray([1.0], dtype=jnp.float64), jnp.zeros((1, 3), dtype=jnp.float64)
    )
    assert float(chi_zero[0]) == 0.0

    # High-beta SPMHD flow: tensile_force == 0 identically, exact momentum conservation!
    count = 24
    particles, pos, pairs, geom, _, spacing = _periodic_1d_cloud(count)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.5 * spacing, dtype=jnp.float64)
    rho = jnp.ones((count,), dtype=jnp.float64)
    vel = jnp.zeros((count, 1), dtype=jnp.float64)
    b = jnp.stack(
        (
            1.0 + 0.2 * jnp.sin(2.0 * jnp.pi * pos[:, 0]),
            0.3 * jnp.cos(2.0 * jnp.pi * pos[:, 0]),
            jnp.zeros((count,), dtype=jnp.float64),
        ),
        axis=-1,
    )
    psi_t = jnp.zeros((count,), dtype=jnp.float64)
    plan = ParticleSPMHDPlan(enable_borve_tensile=True)

    # High-beta: P = 5.0 => beta > 6 >= 2 => chi == 0, tensile == 0, net_force == 0.
    high_beta = evaluate_spmhd(
        plan,
        particles,
        rho,
        vel,
        jnp.full((count,), 5.0),
        b,
        psi_t,
        h,
        pairs,
        geom,
        kernel,
        execution,
    )
    assert jnp.all(high_beta.borve_chi == 0.0)
    assert float(jnp.max(jnp.abs(high_beta.tensile_force))) == 0.0
    assert jnp.allclose(high_beta.net_force, 0.0, atol=1e-13)

    # Low-beta: P = 0.1 => beta < 0.3 <= 1 => chi == 1, tensile activates!
    low_beta = evaluate_spmhd(
        plan,
        particles,
        rho,
        vel,
        jnp.full((count,), 0.1),
        b,
        psi_t,
        h,
        pairs,
        geom,
        kernel,
        execution,
    )
    assert jnp.all(low_beta.borve_chi == 1.0)
    assert float(jnp.max(jnp.abs(low_beta.tensile_force))) > 1e-2
    assert jnp.allclose(low_beta.net_conservative_force, 0.0, atol=1e-13)


def test_spmhd_nonideal_ohmic_hall_ambipolar_and_transverse_resistivity() -> None:
    count = 32
    particles, pos, pairs, geom, _, spacing = _periodic_1d_cloud(count)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.6 * spacing, dtype=jnp.float64)
    rho = jnp.ones((count,), dtype=jnp.float64)
    plan = ParticleSPMHDPlan(mu_0=1.0, alpha_resistivity=1.0)
    k = 2.0 * jnp.pi
    x = pos[:, 0]

    # Sinusoidal transverse field B = (B0, sin(kx), cos(kx)) along x.
    b_wave = jnp.stack((jnp.full((count,), 1.0), jnp.sin(k * x), jnp.cos(k * x)), axis=-1)

    # 1. Pure Ohmic diffusion: dE_mag/dt < 0, d(E_mag + E_th)/dt == 0, dampens sin(kx).
    ohmic = evaluate_nonideal_mhd_two_pass(
        plan, particles, rho, b_wave, h, pairs, geom, kernel, execution, eta_ohmic=0.2
    )
    assert float(ohmic.magnetic_energy_rate) < -1e-2
    assert float(jnp.abs(ohmic.total_energy_rate)) < 1e-13
    assert jnp.all(ohmic.joule_heating_rate >= 0.0)
    # Check diffusive sign: dB_y/dt opposes B_y (negative correlation).
    assert float(jnp.sum(b_wave[:, 1] * ohmic.magnetic_rate[:, 1])) < -1.0

    # 2. Pure Hall effect: EXACT zero magnetic energy dissipation, quadratic whistler dispersion!
    # For B = (1, sin(kx), 0): J = (0, 0, k cos(kx)), E_H = eta_H (J x b_hat) -> y-component!
    # So -curl(E_H) induces dB_z/dt proportional to +sin(kx) (90-degree circular phase rotation!).
    b_hall = jnp.stack(
        (jnp.full((count,), 1.0), 0.05 * jnp.sin(k * x), jnp.zeros((count,))), axis=-1
    )
    hall = evaluate_nonideal_mhd_two_pass(
        plan, particles, rho, b_hall, h, pairs, geom, kernel, execution, eta_hall=0.3
    )
    assert float(jnp.abs(hall.magnetic_energy_rate)) < 1e-13
    assert float(jnp.max(jnp.abs(hall.joule_heating_rate))) == 0.0
    # Circularly polarized Hall dispersion couples B_y -> dB_z/dt (in phase with sin(kx)).
    assert float(jnp.sum(jnp.sin(k * x) * hall.magnetic_rate[:, 2])) > 1e-2

    # 3. Pure Ambipolar diffusion: dissipates J_perp, vanishes when J || B!
    # For B = (0, sin(kx), cos(kx)): J = (0, k sin(kx), k cos(kx)) = k * B => J || B (force-free!).
    b_force_free = jnp.stack(
        (jnp.zeros((count,)), jnp.sin(k * x), jnp.cos(k * x)), axis=-1
    )
    ambi_ff = evaluate_nonideal_mhd_two_pass(
        plan,
        particles,
        rho,
        b_force_free,
        h,
        pairs,
        geom,
        kernel,
        execution,
        eta_ambipolar=0.2,
    )
    assert float(jnp.max(jnp.abs(ambi_ff.joule_heating_rate))) < 1e-10

    # When B = (1, 0.2 sin(kx), 0), J is along z (orthogonal to B) -> strong ambipolar damping!
    ambi_perp = evaluate_nonideal_mhd_two_pass(
        plan, particles, rho, b_hall, h, pairs, geom, kernel, execution, eta_ambipolar=0.2
    )
    assert float(ambi_perp.magnetic_energy_rate) < -1e-4
    assert float(jnp.abs(ambi_perp.total_energy_rate)) < 1e-13

    # 4. Transverse artificial resistivity leaves purely longitudinal B_x(x) untouched.
    b_long = jnp.stack(
        (1.0 + 0.5 * jnp.sin(k * x), jnp.zeros((count,)), jnp.zeros((count,))), axis=-1
    )
    res_long = evaluate_spmhd(
        ParticleSPMHDPlan(alpha_resistivity=1.0, cleaning_damping_ratio=0.0),
        particles,
        rho,
        jnp.zeros((count, 1)),
        jnp.ones((count,)),
        b_long,
        jnp.zeros((count,)),
        h,
        pairs,
        geom,
        kernel,
        execution,
    )
    assert float(jnp.max(jnp.abs(res_long.resistive_heating_rate))) < 1e-14


def test_multigrain_one_fluid_dust_ballabio_bounds_and_conservation() -> None:
    # Arbitrary unconstrained real s_k (negative, zero, huge) ALWAYS map to valid fractions!
    wild_s = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [-1e4, 0.5, 1e3],
            [0.1, -0.2, 0.3],
            [1e-8, 1e2, -5.0],
        ],
        dtype=jnp.float64,
    )
    eps, eps_g = dust_fractions_from_ballabio(wild_s)
    assert jnp.all(eps >= 0.0)
    assert jnp.all(jnp.sum(eps, axis=-1) < 1.0)
    assert jnp.all(eps_g > 0.0)
    assert jnp.allclose(jnp.sum(eps, axis=-1) + eps_g, 1.0, atol=1e-14)

    # Round-trip bijection on positive s.
    s_pos = jnp.asarray([[0.2, 0.5, 0.1], [0.0, 1.2, 0.3]], dtype=jnp.float64)
    eps_rt, _ = dust_fractions_from_ballabio(s_pos)
    s_rt = ballabio_from_dust_fractions(eps_rt)
    assert jnp.allclose(s_rt, s_pos, atol=1e-13)

    # Full multi-grain 1-fluid SPH evaluation with K = 3 grain species (including s_k = 0).
    count = 24
    particles, pos, pairs, geom, _, spacing = _periodic_1d_cloud(count)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.5 * spacing, dtype=jnp.float64)
    rho = jnp.ones((count,), dtype=jnp.float64)
    # Pressure bump peaked at x = 0.5.
    pressure = 1.0 + 0.5 * jnp.exp(-(((pos[:, 0] - 0.5) / 0.15) ** 2))
    s_init = jnp.stack(
        (
            jnp.full((count,), 0.2),
            jnp.where(pos[:, 0] < 0.5, 0.0, 0.3),
            0.15 + 0.05 * jnp.sin(2.0 * jnp.pi * pos[:, 0]),
        ),
        axis=-1,
    )
    ts = jnp.broadcast_to(jnp.asarray([0.01, 0.05, 0.1], dtype=jnp.float64), (count, 3))

    plan = MultiGrainOneFluidDustPlan(3)
    res = evaluate_multigrain_one_fluid_dust(
        plan, particles, rho, pressure, s_init, ts, h, pairs, geom, kernel, execution
    )
    assert bool(res.successful)
    # Exact per-species dust mass conservation, gas mass conservation, and momentum conservation!
    assert jnp.allclose(res.net_dust_mass_rate, 0.0, atol=1e-13)
    assert float(jnp.abs(res.net_gas_mass_rate)) < 1e-13
    assert jnp.allclose(res.net_force, 0.0, atol=1e-13)

    # Verify exact Ballabio chain rule: JVP of dust_fractions_from_ballabio(s) along ds/dt == deps/dt!
    _, deps_from_chain = jax.jvp(
        lambda s_val: dust_fractions_from_ballabio(s_val)[0],
        (s_init,),
        (res.ballabio_s_rate,),
    )
    assert jnp.allclose(deps_from_chain, res.dust_fraction_rate, atol=1e-13)


@pytest.mark.strict_jax
def test_semi_implicit_two_fluid_drag_conservation_stability_and_terminal_limit() -> None:
    plan = SemiImplicitTwoFluidDragPlan()
    m_g = jnp.asarray([1.0, 2.0, 0.5], dtype=jnp.float64)
    m_d = jnp.asarray([0.01, 0.5, 0.25], dtype=jnp.float64)
    v_g = jnp.asarray([[1.0, -0.5], [0.2, 0.8], [-1.5, 0.3]], dtype=jnp.float64)
    v_d = jnp.asarray([[-0.5, 1.2], [1.5, -0.4], [0.8, -0.9]], dtype=jnp.float64)
    a_g = jnp.asarray([[-2.0, 0.5], [1.0, -1.0], [0.5, 0.2]], dtype=jnp.float64)
    a_d = jnp.asarray([[0.0, 0.0], [0.2, 0.1], [-0.3, 0.0]], dtype=jnp.float64)

    # Test across extreme Stokes numbers down to St = 1e-8!
    for st in (1e1, 1.0, 1e-3, 1e-6, 1e-8):
        dt = 1.0
        res = step_two_fluid_drag(
            plan,
            m_g,
            m_d,
            v_g,
            v_d,
            jnp.full((3,), st, dtype=jnp.float64),
            dt,
            gas_acceleration=a_g,
            dust_acceleration=a_d,
        )
        assert bool(res.successful)
        assert jnp.allclose(res.momentum_error, 0.0, atol=1e-13)
        assert jnp.all(res.drag_heating >= 0.0)
        if st <= 1e-6:
            # Exact terminal velocity limit dv -> (a_d - a_g) * t_s!
            expected_dv = (a_d - a_g) * st
            assert jnp.allclose(res.relative_velocity, expected_dv, atol=1e-13)

    # Pairwise SPH bipartite 2-fluid drag: exact momentum conservation & stiff stability.
    n_g, n_d = 12, 10
    gas_p = ParticleSetPlan(
        jnp.arange(n_g, dtype=jnp.int64),
        jnp.full((n_g,), 1.0 / n_g, dtype=jnp.float64),
        ambient_dimension=1,
    ).prepare()
    dust_p = ParticleSetPlan(
        jnp.arange(n_d, dtype=jnp.int64),
        jnp.full((n_d,), 0.1 / n_d, dtype=jnp.float64),
        ambient_dimension=1,
    ).prepare()
    pos_g = (jnp.arange(n_g, dtype=jnp.float64) + 0.5)[:, None] / n_g
    pos_d = (jnp.arange(n_d, dtype=jnp.float64) + 0.5)[:, None] / n_d
    # All-pairs bipartite relation (left = gas, right = dust).
    gi, di = jnp.meshgrid(
        jnp.arange(n_g, dtype=jnp.int32), jnp.arange(n_d, dtype=jnp.int32), indexing="ij"
    )
    left_idx = gi.reshape((-1,))
    right_idx = di.reshape((-1,))
    valid = jnp.ones_like(left_idx, dtype=jnp.bool_)
    edge = EdgeRelation(
        left_idx, right_idx, source_size=n_g, target_size=n_d, valid=valid
    )
    pairs = ParticlePairRelation(
        edge,
        gas_p.particle_ids[left_idx],
        dust_p.particle_ids[right_idx],
        source_support_id=gas_p.support.support_id,
        target_support_id=dust_p.support.support_id,
        same_set=False,
        unordered=False,
    )
    disp = pos_g[left_idx] - pos_d[right_idx]
    dist = jnp.abs(disp[:, 0])
    direction = jnp.where(
        dist[:, None] > 0.0, disp / jnp.where(dist > 0.0, dist, 1.0)[:, None], 0.0
    )
    geom = ParticlePairGeometry(
        disp,
        dist,
        direction,
        valid,
        relation_schema_id=pairs.relation_schema_id,
        box_id=None,
    )
    vg_sph = jnp.sin(2.0 * jnp.pi * pos_g)
    vd_sph = -jnp.cos(2.0 * jnp.pi * pos_d)
    sph_res = step_sph_two_fluid_drag(
        plan,
        gas_p,
        dust_p,
        vg_sph,
        vd_sph,
        pairs,
        geom,
        WendlandC2SPHKernel(1),
        0.2,
        1e-8,
        0.5,
        ParticleExecutionPolicy(),
    )
    assert bool(sph_res.successful)
    assert jnp.allclose(sph_res.momentum_error, 0.0, atol=1e-13)
    assert float(jnp.max(jnp.abs(sph_res.gas_velocity))) <= 1.0 + 1e-12
    assert float(jnp.max(jnp.abs(sph_res.dust_velocity))) <= 1.0 + 1e-12


@pytest.mark.strict_jax
def test_wave4_input_validation_and_selector_errors() -> None:
    with pytest.raises(ValueError):
        AdaptiveHRootPlan(
            1.2,
            1,
            0.1,
            1.0,
            weight_mode="bad-mode",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError):
        AlgebraicSmoothingLengthPlan(
            1.2,
            0.1,
            1.0,
            weight_mode="bad-mode",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError):
        OwenASPHTensorPlan(4, 0.1, 1.0)
    with pytest.raises(ValueError):
        OwenASPHTensorPlan(2, 0.1, 1.0, maximum_anisotropy=0.5)
    with pytest.raises(ValueError):
        DensityEnergySPHPlan(gamma=1.0)
    with pytest.raises(ValueError):
        CompSPHPlan(weight_mode="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        SPHENIXShockGatedConductivity(
            signal_mode="invalid"  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError):
        GizmoMFMPlan(physics_mode="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        GizmoMFVPlan(quality_target=1.0)
    with pytest.raises(ValueError):
        ParticleSPMHDPlan(mu_0=0.0)
    with pytest.raises(ValueError):
        MultiGrainOneFluidDustPlan(0)
    with pytest.raises(ValueError):
        SemiImplicitTwoFluidDragPlan(minimum_stopping_time=0.0)
    # Keep phx import actively checked for existing public smoothing facade compatibility.
    assert hasattr(phx.discretization, "adaptive_smoothing_state")


# ---------------------------------------------------------------------------
# 5. Audited Regressions: SPMHD rho!=1, GIZMO MHD/psi_1, Pressure-Energy,
#    Owen ASPH fixed-point, sqrt(0) AD safety, 2-fluid scope, and JIT parity
# ---------------------------------------------------------------------------


def test_spmhd_ideal_induction_density_invariance_at_non_unit_rho() -> None:
    count = 32
    spacing = 1.0 / count
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.8 * spacing, dtype=jnp.float64)
    plan = ParticleSPMHDPlan(
        gamma=5.0 / 3.0, alpha_resistivity=0.0, cleaning_damping_ratio=0.0
    )

    rates: list[Array] = []
    for scale in (1.0, 10.0):
        masses = jnp.full((count,), scale * spacing, dtype=jnp.float64)
        particles, pos, pairs, geom, _, _ = _periodic_1d_cloud(count, masses=masses)
        rho = variable_h_density(particles, pairs, geom, kernel, h, execution)
        vel = 0.4 * jnp.sin(2.0 * jnp.pi * pos)
        pres = jnp.full((count,), scale, dtype=jnp.float64)
        b_field = jnp.stack(
            (
                jnp.full((count,), 0.6, dtype=jnp.float64),
                0.35 * jnp.cos(2.0 * jnp.pi * pos[:, 0]),
                jnp.zeros((count,), dtype=jnp.float64),
            ),
            axis=-1,
        )
        psi_t = jnp.zeros((count,), dtype=jnp.float64)
        res = evaluate_spmhd(
            plan,
            particles,
            rho,
            vel,
            pres,
            b_field,
            psi_t,
            h,
            pairs,
            geom,
            kernel,
            execution,
        )
        assert bool(res.successful)
        rates.append(res.magnetic_rate)

    max_1 = float(jnp.max(jnp.abs(rates[0])))
    max_10 = float(jnp.max(jnp.abs(rates[1])))
    assert max_1 > 1.0e-2
    assert abs(max_10 / max_1 - 1.0) < 1.0e-12
    np.testing.assert_allclose(np.asarray(rates[0]), np.asarray(rates[1]), atol=1.0e-12)


def test_gizmo_mhd_uniform_flow_asymmetric_honeycomb_and_energy_rates() -> None:
    # 2D periodic honeycomb lattice: exact C3 closed cells (sum A_k == 0) with NO
    # point-inversion symmetry, exposing any broken normal induction boost.
    bond = 0.1
    sqrt3 = float(np.sqrt(3.0))
    nx, ny = 3, 3
    lx = 3.0 * bond * nx
    ly = sqrt3 * bond * ny
    basis = (
        (0.0, 0.0),
        (bond, 0.0),
        (1.5 * bond, 0.5 * sqrt3 * bond),
        (2.5 * bond, 0.5 * sqrt3 * bond),
    )
    coords = [
        (ix * 3.0 * bond + bx, iy * sqrt3 * bond + by)
        for ix in range(nx)
        for iy in range(ny)
        for bx, by in basis
    ]
    pos = jnp.asarray(coords, dtype=jnp.float64)
    count = pos.shape[0]
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int64),
        jnp.full((count,), (lx * ly) / count, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    box = ParticleBox(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([lx, ly], dtype=jnp.float64),
        periodic_axes=(True, True),
    )
    pairs = (
        DenseParticleNeighborhoodPlan(count * (count - 1) // 2, box=box)
        .prepare(particles)
        .build(pos)
        .pair_relation
    )
    geom = particle_pair_geometry(pos, pairs, box=box)
    kernel = CubicSplineSPHKernel(2)
    execution = ParticleExecutionPolicy()
    # Support 2h = 1.4 * bond lies strictly between 1st (1.0) and 2nd (sqrt3) shells.
    h = jnp.full((count,), 0.7 * bond, dtype=jnp.float64)

    rho = jnp.full((count,), 1.0, dtype=jnp.float64)
    vel = jnp.broadcast_to(jnp.asarray([2.5, 0.0], dtype=jnp.float64), (count, 2))
    pres = jnp.full((count,), 1.0, dtype=jnp.float64)
    mag = jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64), (count, 3))
    psi_zero = jnp.zeros((count,), dtype=jnp.float64)

    for mode in ("ideal-mhd", "glm-mhd"):
        res_mfm = evaluate_gizmo_mfm(
            GizmoMFMPlan(gamma=5.0 / 3.0, physics_mode=mode),
            particles,
            rho,
            vel,
            pres,
            h,
            pairs,
            geom,
            kernel,
            execution,
            magnetic_field=mag,
            glm_scalar=psi_zero if mode == "glm-mhd" else None,
        )
        res_mfv = evaluate_gizmo_mfv(
            GizmoMFVPlan(gamma=5.0 / 3.0, physics_mode=mode),
            particles,
            rho,
            vel,
            pres,
            h,
            pairs,
            geom,
            kernel,
            execution,
            magnetic_field=mag,
            glm_scalar=psi_zero if mode == "glm-mhd" else None,
        )
        for res in (res_mfm, res_mfv):
            assert bool(res.successful)
            assert res.magnetic_flux_rate is not None
            assert float(jnp.max(jnp.abs(res.momentum_rate))) < 1.0e-12
            assert float(jnp.max(jnp.abs(res.total_energy_rate))) < 1.0e-12
            assert float(jnp.max(jnp.abs(res.magnetic_flux_rate))) < 1.0e-12

    # Magnetic energy rate subtraction in internal_energy_rate & Tricco-Price
    # compression -0.5 * V * psi_tilde * div(v) under uniform expansion v = alpha * x.
    n1 = 9
    dx = 1.0 / n1
    xs = (jnp.arange(n1, dtype=jnp.float64) + 0.5) * dx
    gx, gy = jnp.meshgrid(xs, xs, indexing="ij")
    pos_exp = jnp.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    n_exp = pos_exp.shape[0]
    p_exp = ParticleSetPlan(
        jnp.arange(n_exp, dtype=jnp.int64),
        jnp.full((n_exp,), dx * dx, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    box_open = ParticleBox(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        periodic_axes=(False, False),
    )
    pairs_exp = (
        DenseParticleNeighborhoodPlan(n_exp * (n_exp - 1) // 2, box=box_open)
        .prepare(p_exp)
        .build(pos_exp)
        .pair_relation
    )
    geom_exp = particle_pair_geometry(pos_exp, pairs_exp, box=box_open)
    h_exp = jnp.full((n_exp,), 1.1 * dx, dtype=jnp.float64)
    alpha_exp = 0.6
    vel_exp = alpha_exp * pos_exp
    rho_exp = jnp.ones((n_exp,), dtype=jnp.float64)
    pres_exp = jnp.full((n_exp,), 1.5, dtype=jnp.float64)
    b_zero = jnp.zeros((n_exp, 3), dtype=jnp.float64)
    b_const = jnp.broadcast_to(
        jnp.asarray([1.2, -0.7, 0.5], dtype=jnp.float64), (n_exp, 3)
    )
    psi_const = jnp.full((n_exp,), 0.4, dtype=jnp.float64)

    res_b0 = evaluate_gizmo_mfm(
        GizmoMFMPlan(gamma=5.0 / 3.0, physics_mode="ideal-mhd", use_dual_limiter=False),
        p_exp,
        rho_exp,
        vel_exp,
        pres_exp,
        h_exp,
        pairs_exp,
        geom_exp,
        kernel,
        execution,
        magnetic_field=b_zero,
    )
    res_b1 = evaluate_gizmo_mfm(
        GizmoMFMPlan(gamma=5.0 / 3.0, physics_mode="ideal-mhd", use_dual_limiter=False),
        p_exp,
        rho_exp,
        vel_exp,
        pres_exp,
        h_exp,
        pairs_exp,
        geom_exp,
        kernel,
        execution,
        magnetic_field=b_const,
    )
    res_glm = evaluate_gizmo_mfm(
        GizmoMFMPlan(
            gamma=5.0 / 3.0,
            physics_mode="glm-mhd",
            damping_rate=0.0,
            use_dual_limiter=False,
        ),
        p_exp,
        rho_exp,
        vel_exp,
        pres_exp,
        h_exp,
        pairs_exp,
        geom_exp,
        kernel,
        execution,
        magnetic_field=b_zero,
        glm_scalar=psi_const,
    )
    # Center interior particle (index 4*9 + 4 = 40) has strictly interior neighbors.
    center = 4 * n1 + 4
    np.testing.assert_allclose(
        float(res_b1.internal_energy_rate[center]),
        float(res_b0.internal_energy_rate[center]),
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    assert res_glm.glm_rate is not None
    expected_glm = (
        -0.5 * float(res_glm.face_geometry.volume[center]) * 0.4 * (2.0 * alpha_exp)
    )
    np.testing.assert_allclose(
        float(res_glm.glm_rate[center]), expected_glm, rtol=1.0e-11, atol=1.0e-11
    )

    # Verify psi_1 actively controls Hopkins (2015) Appendix B pairwise face limiter.
    fg = gizmo_face_geometry(p_exp, pairs_exp, geom_exp, kernel, h_exp, execution)
    curved = (
        jnp.sin(2.0 * jnp.pi * pos_exp[:, 0]) * jnp.cos(2.0 * jnp.pi * pos_exp[:, 1])
    )[:, None]
    ql_0, qr_0, _ = gizmo_limited_face_states(
        p_exp, curved, h_exp, pairs_exp, geom_exp, fg, kernel, execution, psi_1=0.0
    )
    ql_hi, qr_hi, _ = gizmo_limited_face_states(
        p_exp, curved, h_exp, pairs_exp, geom_exp, fg, kernel, execution, psi_1=0.5
    )
    assert float(jnp.max(jnp.abs(ql_hi - ql_0)) + jnp.max(jnp.abs(qr_hi - qr_0))) > 1e-4
    assert float(jnp.min(ql_hi)) >= float(jnp.min(curved)) - 1.0e-14
    assert float(jnp.max(ql_hi)) <= float(jnp.max(curved)) + 1.0e-14


def test_pressure_energy_sph_mass_density_unequal_mass_variational_parity() -> None:
    count = 8
    masses = jnp.asarray([1.0, 3.0, 0.7, 2.5, 1.2, 4.0, 0.9, 1.8], dtype=jnp.float64)
    particles, pos, pairs, geom, _, spacing = _periodic_1d_cloud(count, masses=masses)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    gamma = 5.0 / 3.0
    vel = 0.5 * jnp.sin(2.0 * jnp.pi * pos)
    u = 1.2 + 0.4 * jnp.cos(2.0 * jnp.pi * pos[:, 0])

    for mode in ("mass-density", "number-density-unequal-mass"):
        h_plan = AdaptiveHRootPlan(
            1.4,
            1,
            0.2 * spacing,
            6.0 * spacing,
            tolerance=1.0e-11,
            maximum_iterations=40,
            weight_mode=mode,
        )
        adaptive = adaptive_smoothing_state(
            h_plan,
            particles,
            pairs,
            geom,
            kernel,
            execution,
            initial_h=jnp.full((count,), 1.5 * spacing, dtype=jnp.float64),
        )
        assert bool(adaptive.converged)
        assert int(adaptive.iterations) < 40

        pe_plan = PressureEnergySPHPlan(
            gamma=gamma, alpha_viscosity=0.0, beta_viscosity=0.0
        )
        res = evaluate_pressure_energy_sph(
            pe_plan,
            particles,
            vel,
            u,
            adaptive.smoothing_length,
            pairs,
            geom,
            kernel,
            execution,
            adaptive=adaptive,
        )
        assert bool(res.successful)

        # Exact variational work parity: -sum F_i . v_i == (gamma-1) sum (m u / P_bar) dP_bar/dt
        # computed directly via JVP of P_bar(x) along velocity v.
        def eval_p_bar(positions: Array) -> Array:
            g = particle_pair_geometry(
                positions,
                pairs,
                box=ParticleBox(
                    jnp.asarray([0.0], dtype=jnp.float64),
                    jnp.asarray([1.0], dtype=jnp.float64),
                    periodic_axes=(True,),
                ),
            )
            st = adaptive_smoothing_state(
                h_plan,
                particles,
                pairs,
                g,
                kernel,
                execution,
                initial_h=adaptive.smoothing_length,
            )
            return evaluate_pressure_energy_sph(
                pe_plan,
                particles,
                vel,
                u,
                st.smoothing_length,
                pairs,
                g,
                kernel,
                execution,
                adaptive=st,
            ).pressure

        p_bar, dp_bar_dt = jax.jvp(eval_p_bar, (pos,), (vel,))
        lhs = -float(jnp.sum(res.force * vel))
        rhs = float((gamma - 1.0) * jnp.sum((masses * u / p_bar) * dp_bar_dt))
        assert abs(rhs) > 1.0e-3
        assert abs(lhs - rhs) / abs(rhs) < 1.0e-8


@pytest.mark.strict_jax
def test_owen_asph_fixed_point_invariance_and_zero_vel_grad_ad() -> None:
    plan = OwenASPHTensorPlan(2, 0.05, 5.0, maximum_anisotropy=4.0)
    h0 = jnp.asarray([[[1.0, 0.0], [0.0, 2.0]]], dtype=jnp.float64)
    zero_grad = jnp.zeros((1, 2, 2), dtype=jnp.float64)

    st_zero = evaluate_owen_asph_tensor(plan, h0, zero_grad, 0.0)
    assert bool(jnp.all(st_zero.successful))
    np.testing.assert_allclose(
        np.asarray(st_zero.smoothing_tensor), np.asarray(h0), atol=1e-14
    )
    np.testing.assert_allclose(float(st_zero.anisotropy_ratio[0]), 2.0, atol=1e-14)

    # Repeated substeps in a static fluid must not drift toward isotropic.
    cur = h0
    for _ in range(10):
        cur = evaluate_owen_asph_tensor(plan, cur, zero_grad, 0.1).smoothing_tensor
    np.testing.assert_allclose(np.asarray(cur), np.asarray(h0), atol=1e-13)

    # AD wrt velocity_gradient at zero must be finite (no sqrt(0) NaN).
    grad_vg = jax.grad(
        lambda lg: jnp.sum(evaluate_owen_asph_tensor(plan, h0, lg, 0.1).psi_gradient_norm)
    )(zero_grad)
    assert bool(jnp.all(jnp.isfinite(grad_vg)))


def test_wave4_particle_sqrt0_ad_safety() -> None:
    count = 8
    spacing = 1.0 / count
    pos = (jnp.arange(count, dtype=jnp.float64) + 0.5)[:, None] * spacing
    masses = jnp.full((count,), spacing, dtype=jnp.float64)
    active = jnp.asarray([True] * (count - 1) + [False], dtype=jnp.bool_)
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int64),
        masses,
        ambient_dimension=1,
        active_mask=active,
    ).prepare()
    box = ParticleBox(
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        periodic_axes=(True,),
    )
    pairs = (
        DenseParticleNeighborhoodPlan(count * (count - 1) // 2, box=box)
        .prepare(particles)
        .build(pos)
        .pair_relation
    )
    geom = particle_pair_geometry(pos, pairs, box=box)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.6 * spacing, dtype=jnp.float64)
    rho = jnp.where(active, 1.0, 0.0)
    vel_zero = jnp.zeros((count, 1), dtype=jnp.float64)
    pres = jnp.where(active, 1.0, 0.0)
    cs = jnp.where(active, 1.0, 0.0)
    # Inactive slot has u == 0.0; sound speed sqrt must stay AD-safe.
    u = jnp.where(active, 1.5, 0.0)

    # 1) Shock switches at zero velocity / constant entropy.
    grad_cd = jax.grad(
        lambda v: jnp.sum(
            evaluate_cullen_dehnen_switch(
                CullenDehnenSwitch(),
                particles,
                rho,
                v,
                jnp.zeros_like(v),
                cs,
                h,
                pairs,
                geom,
                kernel,
                execution,
            ).alpha
        )
    )(vel_zero)
    grad_rh = jax.grad(
        lambda v: jnp.sum(
            evaluate_read_hayfield_switch(
                ReadHayfieldSwitch(),
                particles,
                rho,
                v,
                cs,
                h,
                pairs,
                geom,
                kernel,
                execution,
            ).alpha
        )
    )(vel_zero)
    grad_m2 = jax.grad(
        lambda v: jnp.sum(
            evaluate_magma2_entropy_trigger(
                MAGMA2EntropyTrigger(),
                particles,
                rho,
                v,
                pres,
                cs,
                h,
                pairs,
                geom,
                kernel,
                execution,
            ).alpha
        )
    )(vel_zero)
    assert bool(jnp.all(jnp.isfinite(grad_cd)))
    assert bool(jnp.all(jnp.isfinite(grad_rh)))
    assert bool(jnp.all(jnp.isfinite(grad_m2)))

    # 2) All 5 compressible SPH flavors with inactive u == 0.
    grad_de = jax.grad(
        lambda u_in: jnp.sum(
            evaluate_density_energy_sph(
                DensityEnergySPHPlan(),
                particles,
                rho,
                vel_zero,
                u_in,
                h,
                pairs,
                geom,
                kernel,
                execution,
            ).force
        )
    )(u)
    grad_pe = jax.grad(
        lambda u_in: jnp.sum(
            evaluate_pressure_energy_sph(
                PressureEnergySPHPlan(),
                particles,
                vel_zero,
                u_in,
                h,
                pairs,
                geom,
                kernel,
                execution,
            ).force
        )
    )(u)
    grad_rmx = jax.grad(
        lambda u_in: jnp.sum(
            evaluate_remix_gdfr_sph(
                REMIXGDFRSPHPlan(),
                particles,
                vel_zero,
                u_in,
                h,
                pairs,
                geom,
                kernel,
                execution,
            ).force
        )
    )(u)
    grad_cmp = jax.grad(
        lambda u_in: jnp.sum(
            evaluate_compsph(
                CompSPHPlan(),
                particles,
                rho,
                vel_zero,
                u_in,
                h,
                pairs,
                geom,
                kernel,
                execution,
            ).force
        )
    )(u)
    grad_crk = jax.grad(
        lambda u_in: jnp.sum(
            evaluate_crksph(
                CRKSPHPlan(),
                particles,
                rho,
                vel_zero,
                u_in,
                h,
                pairs,
                geom,
                kernel,
                execution,
            ).force
        )
    )(u)
    for g in (grad_de, grad_pe, grad_rmx, grad_cmp, grad_crk):
        assert bool(jnp.all(jnp.isfinite(g)))

    # 3) SPMHD at v == 0, B == 0 and Ballabio inverse map at eps_k == 0.
    b_zero = jnp.zeros((count, 3), dtype=jnp.float64)
    psi_zero = jnp.zeros((count,), dtype=jnp.float64)
    grad_b, grad_v = jax.grad(
        lambda b_in, v_in: jnp.sum(
            evaluate_spmhd(
                ParticleSPMHDPlan(),
                particles,
                rho,
                v_in,
                pres,
                b_in,
                psi_zero,
                h,
                pairs,
                geom,
                kernel,
                execution,
            ).resistive_heating_rate
        ),
        argnums=(0, 1),
    )(b_zero, vel_zero)
    assert bool(jnp.all(jnp.isfinite(grad_b)))
    assert bool(jnp.all(jnp.isfinite(grad_v)))

    eps_zero = jnp.asarray([[0.0, 0.1], [0.2, 0.0]], dtype=jnp.float64)
    grad_eps = jax.grad(lambda e: jnp.sum(ballabio_from_dust_fractions(e)))(eps_zero)
    assert bool(jnp.all(jnp.isfinite(grad_eps)))


@pytest.mark.strict_jax
def test_sph_two_fluid_drag_explicit_scope_when_pair_count_equals_particle_count() -> (
    None
):
    # Deliberately construct pairs.capacity == gas.capacity == dust.capacity == 4
    # so shape equality CANNOT distinguish per-particle vs per-pair arrays.
    n = 4
    pos_g = jnp.asarray([[0.1], [0.3], [0.5], [0.7]], dtype=jnp.float64)
    pos_d = jnp.asarray([[0.12], [0.32], [0.52], [0.72]], dtype=jnp.float64)
    gas_p = ParticleSetPlan(
        jnp.arange(n, dtype=jnp.int64),
        jnp.ones((n,), dtype=jnp.float64),
        ambient_dimension=1,
    ).prepare()
    dust_p = ParticleSetPlan(
        jnp.arange(n, dtype=jnp.int64),
        jnp.full((n,), 0.5, dtype=jnp.float64),
        ambient_dimension=1,
    ).prepare()
    # Non-identity pair ordering so [left]/[right] differs from direct pair index!
    left_idx = jnp.asarray([3, 2, 1, 0], dtype=jnp.int32)
    right_idx = jnp.asarray([3, 2, 1, 0], dtype=jnp.int32)
    valid = jnp.ones((n,), dtype=jnp.bool_)
    pairs = ParticlePairRelation(
        EdgeRelation(left_idx, right_idx, source_size=n, target_size=n, valid=valid),
        gas_p.particle_ids[left_idx],
        dust_p.particle_ids[right_idx],
        source_support_id=gas_p.support.support_id,
        target_support_id=dust_p.support.support_id,
        same_set=False,
        unordered=False,
    )
    disp = pos_g[left_idx] - pos_d[right_idx]
    dist = jnp.abs(disp[:, 0])
    direction = jnp.where(
        dist[:, None] > 0.0, disp / jnp.where(dist > 0.0, dist, 1.0)[:, None], 0.0
    )
    geom = ParticlePairGeometry(
        disp,
        dist,
        direction,
        valid,
        relation_schema_id=pairs.relation_schema_id,
        box_id=None,
    )
    vg = jnp.asarray([[1.0], [2.0], [3.0], [4.0]], dtype=jnp.float64)
    vd = jnp.zeros((n, 1), dtype=jnp.float64)
    ts_vals = jnp.asarray([0.05, 0.2, 1.0, 5.0], dtype=jnp.float64)
    plan = SemiImplicitTwoFluidDragPlan()
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()

    # With stopping_time_scope="pair", pair 0 (gas 3, dust 3) gets ts_vals[0]=0.05.
    res_pair = step_sph_two_fluid_drag(
        plan,
        gas_p,
        dust_p,
        vg,
        vd,
        pairs,
        geom,
        kernel,
        jnp.full((n,), 0.2, dtype=jnp.float64),
        ts_vals,
        0.5,
        execution,
        smoothing_length_scope="pair",
        stopping_time_scope="pair",
    )
    # With stopping_time_scope="dust", pair 0 (gas 3, dust 3) gets ts_vals[3]=5.0.
    res_dust = step_sph_two_fluid_drag(
        plan,
        gas_p,
        dust_p,
        vg,
        vd,
        pairs,
        geom,
        kernel,
        jnp.full((n,), 0.2, dtype=jnp.float64),
        ts_vals,
        0.5,
        execution,
        smoothing_length_scope="gas",
        stopping_time_scope="dust",
    )
    assert bool(res_pair.successful) and bool(res_dust.successful)
    # Reversed ts_vals under "dust" must exactly equal forward ts_vals under "pair".
    res_dust_rev = step_sph_two_fluid_drag(
        plan,
        gas_p,
        dust_p,
        vg,
        vd,
        pairs,
        geom,
        kernel,
        jnp.full((n,), 0.2, dtype=jnp.float64),
        ts_vals[::-1],
        0.5,
        execution,
        smoothing_length_scope="gas",
        stopping_time_scope="dust",
    )
    np.testing.assert_allclose(
        np.asarray(res_pair.gas_velocity),
        np.asarray(res_dust_rev.gas_velocity),
        atol=1e-14,
    )
    assert float(jnp.max(jnp.abs(res_pair.gas_velocity - res_dust.gas_velocity))) > 0.1

    with pytest.raises(ValueError, match="smoothing_length_scope"):
        step_sph_two_fluid_drag(
            plan,
            gas_p,
            dust_p,
            vg,
            vd,
            pairs,
            geom,
            kernel,
            0.2,
            0.1,
            0.5,
            execution,
            smoothing_length_scope="invalid",  # ty: ignore[invalid-argument-type]
        )


def test_wave4_jit_parity_gizmo_spmhd_and_dust() -> None:
    count = 16
    particles, pos, pairs, geom, _, spacing = _periodic_1d_cloud(count)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.6 * spacing, dtype=jnp.float64)
    rho = variable_h_density(particles, pairs, geom, kernel, h, execution)
    vel = 0.3 * jnp.sin(2.0 * jnp.pi * pos)
    pres = 1.0 + 0.2 * jnp.cos(2.0 * jnp.pi * pos[:, 0])
    mag = jnp.stack(
        (
            jnp.full((count,), 0.5, dtype=jnp.float64),
            0.2 * jnp.sin(2.0 * jnp.pi * pos[:, 0]),
            jnp.zeros((count,), dtype=jnp.float64),
        ),
        axis=-1,
    )
    psi_t = 0.05 * jnp.cos(2.0 * jnp.pi * pos[:, 0])

    # 1) GIZMO-MFM under eqx.filter_jit.
    gizmo_plan = GizmoMFMPlan(gamma=5.0 / 3.0, physics_mode="glm-mhd")
    g_eager = evaluate_gizmo_mfm(
        gizmo_plan,
        particles,
        rho,
        vel,
        pres,
        h,
        pairs,
        geom,
        kernel,
        execution,
        magnetic_field=mag,
        glm_scalar=psi_t,
    )
    g_jit = eqx.filter_jit(
        lambda r, v, p, b, psi: evaluate_gizmo_mfm(
            gizmo_plan,
            particles,
            r,
            v,
            p,
            h,
            pairs,
            geom,
            kernel,
            execution,
            magnetic_field=b,
            glm_scalar=psi,
        )
    )(rho, vel, pres, mag, psi_t)
    np.testing.assert_allclose(
        np.asarray(g_jit.momentum_rate), np.asarray(g_eager.momentum_rate), atol=1e-13
    )
    assert g_jit.magnetic_flux_rate is not None and g_eager.magnetic_flux_rate is not None
    np.testing.assert_allclose(
        np.asarray(g_jit.magnetic_flux_rate),
        np.asarray(g_eager.magnetic_flux_rate),
        atol=1e-13,
    )

    # 2) SPMHD under eqx.filter_jit.
    spmhd_plan = ParticleSPMHDPlan()
    s_eager = evaluate_spmhd(
        spmhd_plan,
        particles,
        rho,
        vel,
        pres,
        mag,
        psi_t,
        h,
        pairs,
        geom,
        kernel,
        execution,
    )
    s_jit = eqx.filter_jit(
        lambda r, v, p, b, psi: evaluate_spmhd(
            spmhd_plan,
            particles,
            r,
            v,
            p,
            b,
            psi,
            h,
            pairs,
            geom,
            kernel,
            execution,
        )
    )(rho, vel, pres, mag, psi_t)
    np.testing.assert_allclose(
        np.asarray(s_jit.magnetic_rate),
        np.asarray(s_eager.magnetic_rate),
        atol=1e-13,
    )

    # 3) Multi-grain 1-fluid dust & 2-fluid drag under eqx.filter_jit.
    dust_plan = MultiGrainOneFluidDustPlan(2)
    s_ball = ballabio_from_dust_fractions(
        jnp.broadcast_to(jnp.asarray([0.05, 0.08], dtype=jnp.float64), (count, 2))
    )
    ts_dust = jnp.broadcast_to(jnp.asarray([0.02, 0.1], dtype=jnp.float64), (count, 2))
    d_eager = evaluate_multigrain_one_fluid_dust(
        dust_plan,
        particles,
        rho,
        pres,
        s_ball,
        ts_dust,
        h,
        pairs,
        geom,
        kernel,
        execution,
    )
    d_jit = eqx.filter_jit(
        lambda r, p, sb: evaluate_multigrain_one_fluid_dust(
            dust_plan, particles, r, p, sb, ts_dust, h, pairs, geom, kernel, execution
        )
    )(rho, pres, s_ball)
    np.testing.assert_allclose(
        np.asarray(d_jit.ballabio_s_rate), np.asarray(d_eager.ballabio_s_rate), atol=1e-13
    )

    drag_plan = SemiImplicitTwoFluidDragPlan()
    dr_eager = step_two_fluid_drag(
        drag_plan,
        jnp.ones((count,), dtype=jnp.float64),
        jnp.full((count,), 0.2, dtype=jnp.float64),
        vel,
        -vel,
        1.0e-3,
        0.1,
    )
    dr_jit = eqx.filter_jit(
        lambda vg, vd: step_two_fluid_drag(
            drag_plan,
            jnp.ones((count,), dtype=jnp.float64),
            jnp.full((count,), 0.2, dtype=jnp.float64),
            vg,
            vd,
            1.0e-3,
            0.1,
        )
    )(vel, -vel)
    np.testing.assert_allclose(
        np.asarray(dr_jit.gas_velocity), np.asarray(dr_eager.gas_velocity), atol=1e-14
    )


@dataclass(frozen=True)
class _StrictParticleCase:
    particles: ParticleDiscretization
    pairs: ParticlePairRelation
    geom: ParticlePairGeometry
    kernel: WendlandC2SPHKernel
    execution: ParticleExecutionPolicy
    h: Array
    rho: Array
    vel: Array
    u: Array
    dx: float


def _strict_particle_case() -> _StrictParticleCase:
    count = 12
    dx = 1.0 / count
    pos = (jnp.arange(count, dtype=jnp.float64) + 0.5)[:, None] * dx
    masses = jnp.full((count,), dx, dtype=jnp.float64)
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int64), masses, ambient_dimension=1
    ).prepare()
    pairs = (
        DenseParticleNeighborhoodPlan(count * (count - 1) // 2)
        .prepare(particles)
        .build(pos)
        .pair_relation
    )
    geom = particle_pair_geometry(pos, pairs)
    kernel = WendlandC2SPHKernel(1)
    execution = ParticleExecutionPolicy()
    h = jnp.full((count,), 1.6 * dx, dtype=jnp.float64)
    rho = variable_h_density(particles, pairs, geom, kernel, h, execution)
    vel = 0.25 * jnp.sin(2.0 * jnp.pi * pos)
    u = jnp.full((count,), 1.5, dtype=jnp.float64)
    return _StrictParticleCase(
        particles, pairs, geom, kernel, execution, h, rho, vel, u, dx
    )


@pytest.mark.strict_jax
def test_strict_jax_adaptive_smoothing_supports_pressure_energy_sph() -> None:
    case = _strict_particle_case()
    adapt = adaptive_smoothing_state(
        AdaptiveHRootPlan(1.4, 1, 0.2 * case.dx, 8.0 * case.dx, tolerance=1.0e-9),
        case.particles,
        case.pairs,
        case.geom,
        case.kernel,
        case.execution,
        initial_h=case.h,
    )
    assert bool(adapt.converged)
    assert bool(
        evaluate_pressure_energy_sph(
            PressureEnergySPHPlan(),
            case.particles,
            case.vel,
            case.u,
            case.h,
            case.pairs,
            case.geom,
            case.kernel,
            case.execution,
            adaptive=adapt,
        ).successful
    )


@pytest.mark.strict_jax
def test_strict_jax_compressible_sph_formulations_produce_success_status() -> None:
    case = _strict_particle_case()
    assert bool(
        evaluate_density_energy_sph(
            DensityEnergySPHPlan(),
            case.particles,
            case.rho,
            case.vel,
            case.u,
            case.h,
            case.pairs,
            case.geom,
            case.kernel,
            case.execution,
            conductivity=SPHENIXShockGatedConductivity(),
        ).successful
    )
    assert bool(
        evaluate_remix_gdfr_sph(
            REMIXGDFRSPHPlan(),
            case.particles,
            case.vel,
            case.u,
            case.h,
            case.pairs,
            case.geom,
            case.kernel,
            case.execution,
        ).successful
    )
    assert bool(
        evaluate_compsph(
            CompSPHPlan(),
            case.particles,
            case.rho,
            case.vel,
            case.u,
            case.h,
            case.pairs,
            case.geom,
            case.kernel,
            case.execution,
        ).successful
    )
    assert bool(
        evaluate_crksph(
            CRKSPHPlan(),
            case.particles,
            case.rho,
            case.vel,
            case.u,
            case.h,
            case.pairs,
            case.geom,
            case.kernel,
            case.execution,
        ).successful
    )


@pytest.mark.strict_jax
def test_strict_jax_shock_switches_produce_finite_coefficients() -> None:
    case = _strict_particle_case()
    pres = (5.0 / 3.0 - 1.0) * case.rho * case.u
    cs = jnp.sqrt((5.0 / 3.0) * (5.0 / 3.0 - 1.0) * case.u)
    assert bool(
        jnp.all(
            jnp.isfinite(
                evaluate_cullen_dehnen_switch(
                    CullenDehnenSwitch(),
                    case.particles,
                    case.rho,
                    case.vel,
                    jnp.zeros_like(case.vel),
                    cs,
                    case.h,
                    case.pairs,
                    case.geom,
                    case.kernel,
                    case.execution,
                ).alpha
            )
        )
    )
    assert bool(
        jnp.all(
            jnp.isfinite(
                evaluate_read_hayfield_switch(
                    ReadHayfieldSwitch(),
                    case.particles,
                    case.rho,
                    case.vel,
                    cs,
                    case.h,
                    case.pairs,
                    case.geom,
                    case.kernel,
                    case.execution,
                ).alpha
            )
        )
    )
    assert bool(
        jnp.all(
            jnp.isfinite(
                evaluate_magma2_entropy_trigger(
                    MAGMA2EntropyTrigger(),
                    case.particles,
                    case.rho,
                    case.vel,
                    pres,
                    cs,
                    case.h,
                    case.pairs,
                    case.geom,
                    case.kernel,
                    case.execution,
                ).alpha
            )
        )
    )


@pytest.mark.strict_jax
def test_strict_jax_meshless_and_sph_mhd_formulations_produce_success_status() -> None:
    case = _strict_particle_case()
    count = case.rho.size
    pres = (5.0 / 3.0 - 1.0) * case.rho * case.u
    mag = jnp.broadcast_to(jnp.asarray([0.5, 0.2, 0.0], dtype=jnp.float64), (count, 3))
    psi = jnp.zeros((count,), dtype=jnp.float64)
    assert bool(
        evaluate_gizmo_mfm(
            GizmoMFMPlan(physics_mode="glm-mhd"),
            case.particles,
            case.rho,
            case.vel,
            pres,
            case.h,
            case.pairs,
            case.geom,
            case.kernel,
            case.execution,
            magnetic_field=mag,
            glm_scalar=psi,
        ).successful
    )
    assert bool(
        evaluate_gizmo_mfv(
            GizmoMFVPlan(physics_mode="ideal-mhd"),
            case.particles,
            case.rho,
            case.vel,
            pres,
            case.h,
            case.pairs,
            case.geom,
            case.kernel,
            case.execution,
            magnetic_field=mag,
        ).successful
    )
    assert bool(
        evaluate_spmhd(
            ParticleSPMHDPlan(),
            case.particles,
            case.rho,
            case.vel,
            pres,
            mag,
            psi,
            case.h,
            case.pairs,
            case.geom,
            case.kernel,
            case.execution,
            eta_ohmic=0.01,
            eta_hall=0.01,
            eta_ambipolar=0.01,
        ).successful
    )


@pytest.mark.strict_jax
def test_strict_jax_multigrain_dust_produces_success_status() -> None:
    case = _strict_particle_case()
    count = case.rho.size
    pres = (5.0 / 3.0 - 1.0) * case.rho * case.u
    assert bool(
        evaluate_multigrain_one_fluid_dust(
            MultiGrainOneFluidDustPlan(2),
            case.particles,
            case.rho,
            pres,
            ballabio_from_dust_fractions(jnp.full((count, 2), 0.05, dtype=jnp.float64)),
            jnp.full((count, 2), 0.1, dtype=jnp.float64),
            case.h,
            case.pairs,
            case.geom,
            case.kernel,
            case.execution,
        ).successful
    )
