#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for Wave 1C SPH schemes: WCSPH extensions, Dual-Criteria, Riemann, and EDAC."""

from __future__ import annotations

import math
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import ArrayLike

from phydrax.discretization import DiscretizationKey, PreparationReport
from phydrax.discretization.particle import (
    AbstractParticleNeighborhoodPlan,
    AbstractPreparedParticleNeighborhood,
    AbstractSPHSmoothingKernel,
    AcousticRiemannSPHPlan,
    AdamiWallBoundaryPlan,
    ALEShiftingFluxPlan,
    compute_average_pressure,
    ContinuityDensityPlan,
    DenseBipartiteParticleNeighborhoodPlan,
    DenseParticleNeighborhoodPlan,
    detect_marrone_umbrella_free_surface,
    DeviatoricStressDivergencePlan,
    DualCriteriaWCSPHPlan,
    EDACSPHPlan,
    fourtakas_hydrostatic_density_diffusion,
    FourtakasDensityDiffusionPlan,
    GTVFTransportPlan,
    HarmonicApparentViscosityPlan,
    ImplicitParticleShiftingPlan,
    ImplicitWeilerViscosityPlan,
    MarroneUmbrellaFreeSurfacePlan,
    MolteniColagrossiDensityDiffusionPlan,
    MorrisViscosityPlan,
    OneSidedRiemannWallPlan,
    pade11_density_step,
    particle_pair_geometry,
    ParticleBox,
    ParticleDiscretization,
    ParticleExecutionPolicy,
    ParticleNeighborhoodState,
    ParticlePairGeometry,
    ParticlePairRelation,
    ParticlePrecisionPolicy,
    ParticleSetPlan,
    PreparedDenseParticleNeighborhood,
    PreparedWallParticles,
    PreparedWeaklyCompressibleSPHDynamics,
    PrescribedWallMotion,
    sph_density_diffusion_rate,
    WallBoundaryState,
    WallParticleQualityReport,
    WeaklyCompressibleSPHMethodPlan,
    WendlandC2SPHKernel,
    WendlandC4SPHKernel,
)
from phydrax.equations import (
    compile_weakly_compressible_sph_problem,
    LinearBarotropicMaterial,
    TaitBarotropicMaterial,
    WeaklyCompressibleFluidProblemIR,
)
from phydrax.rheology import GeneralizedNewtonianLaw, MuILaw, MuIParameters


def _regular_cloud(
    dimension: int,
    grid_n: int,
    *,
    length: float = 1.0,
    jitter: float = 0.0,
    seed: int = 17,
    smoothing_factor: float = 1.5,
    reference_density: float = 1000.0,
    periodic: bool = True,
    kernel_order: int = 2,
) -> tuple[
    ParticleDiscretization,
    Array,
    ParticleBox | None,
    PreparedDenseParticleNeighborhood,
    ParticlePairRelation,
    ParticlePairGeometry,
    Array,
    AbstractSPHSmoothingKernel,
    float,
    ParticleExecutionPolicy,
    ParticlePrecisionPolicy,
]:
    spacing = length / grid_n
    coords_1d = (np.arange(grid_n, dtype=np.float64) + 0.5) * spacing
    grids = np.meshgrid(*([coords_1d] * dimension), indexing="ij")
    pts = np.stack([g.reshape(-1) for g in grids], axis=-1)
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        pts = pts + rng.uniform(-jitter * spacing, jitter * spacing, size=pts.shape)
        if periodic:
            pts = np.mod(pts, length)
    count = pts.shape[0]
    masses = np.full((count,), reference_density * (spacing**dimension), dtype=np.float64)
    particles = ParticleSetPlan(
        np.arange(count, dtype=np.int64),
        masses,
        ambient_dimension=dimension,
    ).prepare()
    box = (
        ParticleBox(
            np.zeros((dimension,), dtype=np.float64),
            np.full((dimension,), length, dtype=np.float64),
            periodic_axes=(True,) * dimension,
        )
        if periodic
        else None
    )
    position = jnp.asarray(pts, dtype=jnp.float64)
    prepared_nb = DenseParticleNeighborhoodPlan(
        max(count * (count - 1) // 2, 1), box=box
    ).prepare(particles)
    nb_state = prepared_nb.build(position)
    geometry = particle_pair_geometry(position, nb_state.pair_relation, box=box)
    kernel: AbstractSPHSmoothingKernel = (
        WendlandC4SPHKernel(dimension)
        if kernel_order == 4
        else WendlandC2SPHKernel(dimension)
    )
    h = smoothing_factor * spacing
    physical = geometry.valid & (geometry.distance < kernel.support_radius(h))
    execution = ParticleExecutionPolicy(accumulation="deterministic")
    precision = ParticlePrecisionPolicy()
    return (
        particles,
        position,
        box,
        prepared_nb,
        nb_state.pair_relation,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    )


def _make_wall_particles(
    positions: Array, normals: Array, volumes: Array
) -> PreparedWallParticles:
    count, dimension = positions.shape
    wall_particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        volumes,
        ambient_dimension=dimension,
        name="wall-boundary",
    ).prepare()
    quality = WallParticleQualityReport(
        count,
        jnp.min(volumes),
        jnp.max(volumes),
        jnp.asarray(0.05, dtype=positions.dtype),
        jnp.asarray(0.0, dtype=positions.dtype),
        "wall-quality-test",
    )
    return PreparedWallParticles(
        positions,
        normals,
        volumes,
        wall_particles,
        quality,
        "wall-prepared-test",
    )


def _disk_points(radius: float, spacing: float) -> Array:
    coords = np.arange(-radius, radius + 0.5 * spacing, spacing, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    pts = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    keep = np.sum(pts * pts, axis=-1) <= (radius + 1e-12) ** 2
    return jnp.asarray(pts[keep], dtype=jnp.float64)


# ---------------------------------------------------------------------------
# 1. WCSPH generalized physical viscosity, wall coupling, and wall torque
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_wcsph_generalized_viscosity_and_wall_torque_observable() -> None:
    kernel = WendlandC2SPHKernel(2)
    h = 0.18
    material = TaitBarotropicMaterial(1000.0, 20.0)

    # Preserve Morris fingerprint and accept generalized rheology & implicit plans.
    morris_a = WeaklyCompressibleSPHMethodPlan(
        kernel,
        h,
        density=ContinuityDensityPlan(),
        physical_viscosity=MorrisViscosityPlan(0.01),
    )
    morris_b = WeaklyCompressibleSPHMethodPlan(
        kernel,
        h,
        density=ContinuityDensityPlan(),
        physical_viscosity=MorrisViscosityPlan(0.01),
    )
    assert morris_a.method_id == morris_b.method_id

    carreau_low = GeneralizedNewtonianLaw(
        "carreau-yasuda",
        zero_shear_viscosity_pa_s=2.0,
        infinite_shear_viscosity_pa_s=0.5,
        time_constant_s=1.0,
        power_index=0.6,
    )
    carreau_high = GeneralizedNewtonianLaw(
        "carreau-yasuda",
        zero_shear_viscosity_pa_s=8.0,
        infinite_shear_viscosity_pa_s=2.0,
        time_constant_s=1.0,
        power_index=0.6,
    )
    fluid_pos = jnp.asarray(
        [[1.08, -0.06], [1.08, 0.0], [1.08, 0.06], [1.16, 0.0]],
        dtype=jnp.float64,
    )
    fluid_vel = jnp.asarray(
        [[0.0, 1.2], [0.0, 1.5], [0.0, 1.2], [0.0, 2.0]],
        dtype=jnp.float64,
    )
    fluid_rho = jnp.full((4,), 1000.0, dtype=jnp.float64)
    particles = ParticleSetPlan(
        jnp.arange(4, dtype=jnp.int32),
        jnp.full((4,), 1000.0 * 0.08**2, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    neighborhood = DenseParticleNeighborhoodPlan(6).prepare(particles)

    wall_pos = jnp.asarray(
        [[1.0, -0.08], [1.0, 0.0], [1.0, 0.08]],
        dtype=jnp.float64,
    )
    wall_norm = jnp.broadcast_to(
        jnp.asarray([[1.0, 0.0]], dtype=jnp.float64), wall_pos.shape
    )
    wall_vol = jnp.full((3,), 0.08**2, dtype=jnp.float64)
    wall = _make_wall_particles(wall_pos, wall_norm, wall_vol)
    wall_plan = AdamiWallBoundaryPlan(material, slip="no-slip", kinematic_viscosity=0.0)
    origin = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    wall_state = WallBoundaryState(
        wall,
        wall_plan,
        torque_reference=origin,
        non_newtonian_wall_shear=True,
    )

    # Check HarmonicApparentViscosityPlan + WallBoundaryState.
    method_harm_low = WeaklyCompressibleSPHMethodPlan(
        kernel,
        h,
        density=ContinuityDensityPlan(),
        physical_viscosity=HarmonicApparentViscosityPlan(carreau_low),
    )
    method_harm_high = WeaklyCompressibleSPHMethodPlan(
        kernel,
        h,
        density=ContinuityDensityPlan(),
        physical_viscosity=HarmonicApparentViscosityPlan(carreau_high),
    )
    dyn_low = PreparedWeaklyCompressibleSPHDynamics(
        particles, neighborhood, method_harm_low, material, wall_boundary=wall_state
    )
    dyn_high = PreparedWeaklyCompressibleSPHDynamics(
        particles, neighborhood, method_harm_high, material, wall_boundary=wall_state
    )
    state = dyn_low.initialize_state(fluid_pos, fluid_vel, fluid_rho)
    diag_low = dyn_low.diagnostics(0.0, state)
    diag_high = dyn_high.diagnostics(0.0, state)
    torque_low = dyn_low.wall_torque(0.0, state, origin)
    torque_high = dyn_high.wall_torque(0.0, state, origin)

    assert diag_low.wall_interaction is not None
    assert diag_low.wall_torque is not None
    assert diag_high.wall_torque is not None
    assert diag_low.net_wall_reaction_force is not None
    assert bool(diag_low.wall_interaction.successful)
    np.testing.assert_allclose(
        np.asarray(diag_low.wall_interaction.ledger.action_reaction_defect),
        0.0,
        atol=1e-13,
    )
    np.testing.assert_allclose(float(torque_low), float(diag_low.wall_torque), rtol=1e-13)
    np.testing.assert_allclose(
        float(torque_high), float(diag_high.wall_torque), rtol=1e-13
    )
    # Fluid flowing in +y along wall at x=1 exerts positive z-torque; higher viscosity -> larger torque.
    assert float(torque_low) > 0.0
    assert float(torque_high) > float(torque_low)

    # Non-Newtonian wall shear path must trace cleanly under jax.jit without host sync.
    diag_low_jit = jax.jit(lambda s: dyn_low.diagnostics(0.0, s))(state)
    assert diag_low_jit.wall_torque is not None
    np.testing.assert_allclose(
        float(diag_low_jit.wall_torque), float(diag_low.wall_torque), rtol=1e-13
    )

    # Check DeviatoricStressDivergencePlan + direct (wall, wall_plan) wiring.
    method_dev = WeaklyCompressibleSPHMethodPlan(
        kernel,
        h,
        density=ContinuityDensityPlan(),
        physical_viscosity=DeviatoricStressDivergencePlan(
            carreau_low, solvent_viscosity_pa_s=0.5
        ),
    )
    dyn_dev = PreparedWeaklyCompressibleSPHDynamics(
        particles,
        neighborhood,
        method_dev,
        material,
        wall=wall,
        wall_plan=wall_plan,
    )
    rate_dev = dyn_dev(0.0, state)
    diag_dev = dyn_dev.diagnostics(0.0, state)
    assert jnp.all(jnp.isfinite(rate_dev))
    assert diag_dev.wall_interaction is not None
    np.testing.assert_allclose(
        np.asarray(diag_dev.wall_interaction.ledger.action_reaction_defect),
        0.0,
        atol=1e-13,
    )
    assert float(dyn_dev.wall_torque(0.0, state, origin)) > 0.0
    step_dev = dyn_dev.stable_step(0.0, state)
    assert float(step_dev.viscous) > 0.0
    assert jnp.isfinite(step_dev.viscous)

    # Check ImplicitWeilerViscosityPlan inside WeaklyCompressibleSPHMethodPlan:
    # explicit RHS dyn_imp(t, state) reports the true finite explicit viscous stability limit,
    # while dyn_imp.implicit_viscosity_step(...) performs unconditionally stable backward-Euler.
    method_imp = WeaklyCompressibleSPHMethodPlan(
        kernel,
        h,
        density=ContinuityDensityPlan(),
        physical_viscosity=ImplicitWeilerViscosityPlan(dynamic_viscosity=5.0),
    )
    dyn_imp = PreparedWeaklyCompressibleSPHDynamics(
        particles, neighborhood, method_imp, material
    )
    dt_visc_imp = dyn_imp.stable_step(0.0, state).viscous
    assert bool(jnp.isfinite(dt_visc_imp))
    np.testing.assert_allclose(
        float(dt_visc_imp), 0.125 * 1000.0 * (h**2) / 5.0, rtol=1e-12
    )
    imp_res = dyn_imp.implicit_viscosity_step(
        0.0, state, jnp.asarray(0.01, dtype=jnp.float64)
    )
    assert bool(imp_res.successful)
    assert float(imp_res.dissipation_rate) > 0.0


# ---------------------------------------------------------------------------
# 2. Fourtakas (2019) arbitrary tilted-g hydrostatic-corrected delta-SPH
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("dimension", "gravity_vec", "material"),
    [
        (2, [3.7, -9.1], TaitBarotropicMaterial(1000.0, 40.0)),
        (2, [-4.2, -7.5], LinearBarotropicMaterial(1000.0, 40.0)),
        (3, [2.1, -7.8, 3.4], TaitBarotropicMaterial(1000.0, 50.0)),
    ],
    ids=["2d-tait-tilted", "2d-linear-tilted", "3d-tait-tilted"],
)
def test_fourtakas_hydrostatic_exact_under_tilted_gravity(
    dimension: int,
    gravity_vec: list[float],
    material: TaitBarotropicMaterial | LinearBarotropicMaterial,
) -> None:
    grid_n = 5 if dimension == 2 else 3
    (
        particles,
        position,
        _box,
        prepared_nb,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(
        dimension,
        grid_n,
        jitter=0.12,
        periodic=False,
        smoothing_factor=1.6,
    )
    gravity = jnp.asarray(gravity_vec, dtype=jnp.float64)
    x_ref = jnp.full((dimension,), 0.5, dtype=jnp.float64)
    p_ref = material.pressure(jnp.asarray(material.reference_density, dtype=jnp.float64))
    p_hydro = p_ref + material.reference_density * jnp.sum(
        gravity[None, :] * (position - x_ref[None, :]), axis=-1
    )
    rho_hydro = material.density_from_pressure(p_hydro)
    volumes = particles.safe_masses / rho_hydro

    fourtakas_res = fourtakas_hydrostatic_density_diffusion(
        particles,
        rho_hydro,
        material,
        gravity,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        delta=0.1,
        precision=precision,
    )
    raw_mc = sph_density_diffusion_rate(
        MolteniColagrossiDensityDiffusionPlan(0.1),
        particles,
        rho_hydro,
        material.sound_speed(rho_hydro),
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
    )

    # Exact hydrostatic profile under tilted gravity must produce zero Fourtakas drift!
    # Relative to rho ~ 1000 and c / h ~ 125, float64 EOS roundoff is O(1e-12).
    np.testing.assert_allclose(np.asarray(fourtakas_res.rate), 0.0, atol=1e-11)
    # Fault adequacy: uncorrected Molteni-Colagrossi has large spurious hydrostatic drift.
    assert float(jnp.max(jnp.abs(raw_mc.rate))) > 1e-2

    # Adding a dynamic density perturbation diffuses only the dynamic part and conserves volume-weighted sum.
    bump = 0.5 * jnp.exp(-jnp.sum((position - x_ref[None, :]) ** 2, axis=-1) / 0.08)
    rho_pert = rho_hydro + bump
    pert_res = FourtakasDensityDiffusionPlan(gravity, delta=0.1).evaluate(
        particles,
        rho_pert,
        material,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision=precision,
    )
    pert_vol = particles.safe_masses / rho_pert
    assert float(jnp.max(jnp.abs(pert_res.rate))) > 1e-2
    assert abs(float(jnp.sum(pert_vol * pert_res.rate))) < 1e-13

    # Verify FourtakasDensityDiffusionPlan plugs directly into PreparedWeaklyCompressibleSPHDynamics.
    method = WeaklyCompressibleSPHMethodPlan(
        kernel,
        h,
        density=ContinuityDensityPlan(),
        density_diffusion=FourtakasDensityDiffusionPlan(gravity, delta=0.1),
    )
    dyn = PreparedWeaklyCompressibleSPHDynamics(particles, prepared_nb, method, material)
    state = dyn.initialize_state(position, jnp.zeros_like(position), rho_hydro)
    rate = dyn(0.0, state)
    _, _, drho_dt = dyn.state_layout.unpack_rate(rate)
    assert drho_dt is not None
    np.testing.assert_allclose(np.asarray(drho_dt), 0.0, atol=1e-11)
    del volumes


# ---------------------------------------------------------------------------
# 3. Padé(1,1) strictly positive 2nd-order density update
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_pade11_density_step_positivity_order_reversibility_and_grad() -> None:
    rho = jnp.asarray([1000.0, 500.0, 1.2], dtype=jnp.float64)
    dt = jnp.asarray(1.0, dtype=jnp.float64)

    # Extreme expansion rates: drho_dt * dt = -5 * rho, -100 * rho, -1e5 * rho.
    for factor in (-5.0, -100.0, -1.0e5):
        updated = pade11_density_step(rho, factor * rho, dt)
        assert jnp.all(jnp.isfinite(updated))
        assert jnp.all(updated > 0.0)
        assert jnp.all(updated < rho)

    # Extreme compression rate remains positive and finite.
    compressed = pade11_density_step(rho, 5.0 * rho, dt)
    assert jnp.all(jnp.isfinite(compressed))
    assert jnp.all(compressed > rho)

    # 2nd-order Taylor convergence to rho * exp(dt * drho_dt / rho): error scales as O(dt^3).
    rho0 = jnp.asarray(1000.0, dtype=jnp.float64)
    rate_coeff = jnp.asarray(-0.4, dtype=jnp.float64)
    errors = []
    for step in (0.1, 0.05, 0.025):
        dt_s = jnp.asarray(step, dtype=jnp.float64)
        approx = pade11_density_step(rho0, rate_coeff * rho0, dt_s)
        exact = rho0 * jnp.exp(rate_coeff * dt_s)
        errors.append(float(jnp.abs(approx - exact)))
    # Halving dt reduces local truncation error by ~8x (exact 2nd-order match -> O(dt^3) local error).
    assert errors[0] / errors[1] > 7.5
    assert errors[1] / errors[2] > 7.8

    # Exact time-reversibility: forward (+lambda) followed by backward (-lambda) recovers rho0.
    fwd = pade11_density_step(rho, 1.7 * rho, jnp.asarray(0.5, dtype=jnp.float64))
    rev = pade11_density_step(fwd, -1.7 * fwd, jnp.asarray(0.5, dtype=jnp.float64))
    np.testing.assert_allclose(np.asarray(rev), np.asarray(rho), rtol=1e-13, atol=1e-13)

    # Smooth autodiff matches finite differences at extreme expansion z = -5.
    def scalar_step(r_val: Array, dr_val: Array, dt_val: Array) -> Array:
        return pade11_density_step(r_val, dr_val, dt_val)

    r_pt = jnp.asarray(1000.0, dtype=jnp.float64)
    dr_pt = jnp.asarray(-5000.0, dtype=jnp.float64)
    dt_pt = jnp.asarray(1.0, dtype=jnp.float64)
    g_r, g_dr, g_dt = jax.grad(scalar_step, argnums=(0, 1, 2))(r_pt, dr_pt, dt_pt)
    eps = 1e-6
    fd_dr = (
        float(scalar_step(r_pt, dr_pt + eps, dt_pt))
        - float(scalar_step(r_pt, dr_pt - eps, dt_pt))
    ) / (2.0 * eps)
    assert jnp.isfinite(g_r) and jnp.isfinite(g_dr) and jnp.isfinite(g_dt)
    np.testing.assert_allclose(float(g_dr), fd_dr, rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# 4. Marrone Umbrella-Scan Free-Surface Detector with Temporal Hysteresis
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_marrone_umbrella_free_surface_disk_and_temporal_hysteresis() -> None:
    radius = 0.5
    spacing = 0.08
    h = 1.5 * spacing
    disk = _disk_points(radius, spacing)
    # Append one isolated splash particle far outside the disk.
    splash = jnp.asarray([[2.0, 2.0]], dtype=jnp.float64)
    positions = jnp.concatenate((disk, splash), axis=0)
    count = positions.shape[0]
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        jnp.full((count,), 1000.0 * spacing**2, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    nb = (
        DenseParticleNeighborhoodPlan(count * (count - 1) // 2)
        .prepare(particles)
        .build(positions)
    )
    geometry = particle_pair_geometry(positions, nb.pair_relation)
    kernel = WendlandC2SPHKernel(2)
    physical = geometry.valid & (geometry.distance < kernel.support_radius(h))
    density = jnp.full((count,), 1000.0, dtype=jnp.float64)
    execution = ParticleExecutionPolicy()

    plan = MarroneUmbrellaFreeSurfacePlan(
        hysteresis_enter=0.65,
        hysteresis_exit=0.35,
    )
    state = detect_marrone_umbrella_free_surface(
        plan,
        particles,
        density,
        nb.pair_relation,
        geometry,
        physical,
        kernel,
        h,
        execution,
    )
    radii = jnp.sqrt(jnp.sum(disk * disk, axis=-1))
    deep_interior = radii < (radius - 2.0 * spacing)
    outer_rim = radii > (radius - 0.55 * spacing)
    disk_mask = state.hard_mask[:-1]
    assert bool(jnp.all(disk_mask[outer_rim]))
    assert bool(jnp.all(~disk_mask[deep_interior]))
    # Isolated splash particle is always classified as free surface.
    assert bool(state.hard_mask[-1])

    # Outward normal on outer rim aligns closely with radial outward unit vector.
    expected_normal = disk[outer_rim] / radii[outer_rim, None]
    alignment = jnp.sum(state.normal[:-1][outer_rim] * expected_normal, axis=-1)
    assert float(jnp.min(alignment)) > 0.90

    # Temporal hysteresis: place a borderline particle in the deadband and verify zero flickering.
    # Choose hysteresis bounds around an intermediate particle's raw_score.
    sub_surface_idx = int(jnp.argmin(jnp.abs(state.raw_score[:-1] - 0.5)))
    mid_score = float(state.raw_score[sub_surface_idx])
    if not (0.05 < mid_score < 0.95):
        # Construct an explicit deadband spanning a real particle's score.
        enter = min(0.99, mid_score + 0.02)
        exit_ = max(0.01, mid_score - 0.02)
    else:
        enter = min(0.95, mid_score + 0.15)
        exit_ = max(0.05, mid_score - 0.15)
    hyst_plan = MarroneUmbrellaFreeSurfacePlan(
        hysteresis_enter=enter,
        hysteresis_exit=exit_,
        temporal_smoothing=0.4,
    )
    prev_true = jnp.ones((count,), dtype=jnp.bool_)
    prev_false = jnp.zeros((count,), dtype=jnp.bool_)
    st_from_true = hyst_plan.detect(
        particles,
        density,
        nb.pair_relation,
        geometry,
        physical,
        kernel,
        h,
        execution,
        previous_mask=prev_true,
        previous_weight=jnp.ones((count,), dtype=jnp.float64),
    )
    st_from_false = hyst_plan.detect(
        particles,
        density,
        nb.pair_relation,
        geometry,
        physical,
        kernel,
        h,
        execution,
        previous_mask=prev_false,
        previous_weight=jnp.zeros((count,), dtype=jnp.float64),
    )
    # Particle inside deadband (exit < score < enter) preserves its previous state!
    assert bool(st_from_true.hard_mask[sub_surface_idx])
    assert not bool(st_from_false.hard_mask[sub_surface_idx])
    # Clear rim and deep interior override previous state decisively.
    assert bool(jnp.all(st_from_false.hard_mask[:-1][outer_rim]))
    assert bool(jnp.all(~st_from_true.hard_mask[:-1][deep_interior]))


# ---------------------------------------------------------------------------
# 5. Dual-Criteria Frozen-Neighbor Acoustic Substepping WCSPH
# ---------------------------------------------------------------------------


class _CountingNeighborhood(AbstractPreparedParticleNeighborhood):
    """Test wrapper counting neighborhood.build invocations."""

    inner: PreparedDenseParticleNeighborhood
    plan: AbstractParticleNeighborhoodPlan
    key: DiscretizationKey
    box: ParticleBox | None
    backend: Literal["dense_pairs", "cell_edge_list", "morton_tree"]
    pair_capacity: int
    particle_discretization_id: str
    numeric_version: str
    preparation: PreparationReport
    prepared_id: str
    artifact_kind: str
    build_calls: list[int]

    def __init__(
        self, inner: PreparedDenseParticleNeighborhood, counter: list[int], /
    ) -> None:
        self.inner = inner
        self.plan = inner.plan
        self.key = inner.key
        self.box = inner.box if isinstance(inner.box, ParticleBox) else None
        self.backend = inner.backend
        self.pair_capacity = inner.pair_capacity
        self.particle_discretization_id = inner.particle_discretization_id
        self.numeric_version = inner.numeric_version
        self.preparation = inner.preparation
        self.prepared_id = inner.prepared_id
        self.artifact_kind = inner.artifact_kind
        self.build_calls = counter

    def build(
        self, position: ArrayLike, /, *, active_mask: ArrayLike | None = None
    ) -> ParticleNeighborhoodState:
        self.build_calls.append(1)
        return self.inner.build(position, active_mask=active_mask)


def test_dual_criteria_wcsph_taylor_green_parity_conservation_and_single_rebuild() -> (
    None
):
    (
        particles,
        position,
        _box,
        prepared_nb,
        _pairs,
        _geometry,
        _physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(2, 6, length=1.0, smoothing_factor=1.5, periodic=True)
    material = TaitBarotropicMaterial(1000.0, 20.0)
    visc = MorrisViscosityPlan(0.02)

    # 2D Taylor-Green vortex initial velocity & density.
    u0 = 0.25
    two_pi = 2.0 * math.pi
    vel0 = jnp.stack(
        (
            -u0 * jnp.cos(two_pi * position[:, 0]) * jnp.sin(two_pi * position[:, 1]),
            u0 * jnp.sin(two_pi * position[:, 0]) * jnp.cos(two_pi * position[:, 1]),
        ),
        axis=-1,
    )
    rho0 = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)

    counter: list[int] = []
    counting_nb = _CountingNeighborhood(prepared_nb, counter)
    dual_plan = DualCriteriaWCSPHPlan(
        kernel,
        h,
        physical_viscosity=visc,
        acoustic_substeps=8,
        use_pade11_density=True,
    )
    dt_adv = jnp.asarray(2.0e-3, dtype=jnp.float64)
    dual_res = dual_plan.step(
        particles,
        counting_nb,
        material,
        position,
        vel0,
        rho0,
        advection_step_size=dt_adv,
        execution=execution,
        precision=precision,
    )

    # Exactly ONE neighborhood rebuild for all 8 acoustic substeps!
    assert len(counter) == 1
    assert int(dual_res.neighborhood_rebuilds) == 1
    assert int(dual_res.acoustic_substeps) == 8
    assert bool(dual_res.successful)
    # Exact linear momentum conservation (< 1e-12) and viscous dissipation > 0.
    np.testing.assert_allclose(np.asarray(dual_res.momentum_drift), 0.0, atol=1e-12)
    assert float(dual_res.viscous_dissipation_rate) > 0.0
    assert float(dual_res.final_kinetic_energy) < float(dual_res.initial_kinetic_energy)

    # Compare against standard WCSPH integrated with 8 small RK2 steps over the same dt_adv.
    ref_method = WeaklyCompressibleSPHMethodPlan(
        kernel,
        h,
        density=ContinuityDensityPlan(),
        physical_viscosity=visc,
    )
    ref_dyn = PreparedWeaklyCompressibleSPHDynamics(
        particles,
        prepared_nb,
        ref_method,
        material,
        execution=execution,
        precision=precision,
    )
    ref_state = ref_dyn.initialize_state(position, vel0, rho0)
    dt_sub = dt_adv / 8.0
    for _ in range(8):
        k1 = ref_dyn(0.0, ref_state)
        k2 = ref_dyn(0.0, ref_state + 0.5 * dt_sub * k1)
        ref_state = ref_state + dt_sub * k2
    ref_pos, ref_vel, ref_rho = ref_dyn.state_layout.unpack(ref_state)
    assert ref_rho is not None

    np.testing.assert_allclose(
        np.asarray(dual_res.position), np.asarray(ref_pos), atol=5e-5
    )
    np.testing.assert_allclose(
        np.asarray(dual_res.velocity), np.asarray(ref_vel), rtol=2e-2, atol=1e-3
    )
    np.testing.assert_allclose(
        np.asarray(dual_res.density), np.asarray(ref_rho), rtol=1e-3
    )

    # Also verify adaptive substep selection + Fourtakas diffusion works cleanly under jax.jit.
    stiff_material = TaitBarotropicMaterial(1000.0, 80.0)
    adaptive_plan = DualCriteriaWCSPHPlan(
        kernel,
        h,
        density_diffusion=FourtakasDensityDiffusionPlan(jnp.asarray([0.0, -9.81])),
        advection_cfl=0.25,
        acoustic_cfl=0.6,
        acoustic_substeps=None,
        maximum_acoustic_substeps=24,
        use_pade11_density=True,
    )
    jit_step = jax.jit(
        lambda x, v, r: adaptive_plan.step(
            particles,
            prepared_nb,
            stiff_material,
            x,
            v,
            r,
            gravity=jnp.asarray([0.0, -9.81], dtype=jnp.float64),
            maximum_advection_step=jnp.asarray(0.015, dtype=jnp.float64),
        )
    )
    adapt_res = jit_step(position, vel0, rho0)
    assert bool(adapt_res.successful)
    assert int(adapt_res.acoustic_substeps) >= 5
    assert jnp.all(adapt_res.density > 0.0)


# ---------------------------------------------------------------------------
# 6. Acoustic Riemann-SPH & One-Sided Riemann Wall
# ---------------------------------------------------------------------------


def test_acoustic_riemann_sph_rest_shear_shock_and_multiphase_impedance() -> None:
    (
        particles,
        position,
        _box,
        _nb,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(2, 5, length=1.0, smoothing_factor=1.5, periodic=True)
    plan = AcousticRiemannSPHPlan(dissipation_limiter=3.0)
    rho = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)
    sound = jnp.full((particles.capacity,), 50.0, dtype=jnp.float64)
    pressure = jnp.full((particles.capacity,), 100.0, dtype=jnp.float64)

    # 1. Zero spurious pressure dissipation at hydrostatic/uniform rest.
    rest = plan.evaluate(
        particles,
        pairs,
        geometry,
        jnp.zeros_like(position),
        rho,
        pressure,
        sound,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(np.asarray(rest.pair_beta), 0.0, atol=1e-15)
    np.testing.assert_allclose(
        np.asarray(rest.pair_dissipation_pressure), 0.0, atol=1e-15
    )
    np.testing.assert_allclose(float(rest.dissipation_rate), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(rest.net_force), 0.0, atol=1e-13)

    # 2. Rigid-body rotation (zero radial relative velocity on every non-periodic pair) -> zero dissipation.
    (
        p_np,
        pos_np,
        _b_np,
        _nb_np,
        pairs_np,
        geom_np,
        phys_np,
        k_np,
        h_np,
        exec_np,
        prec_np,
    ) = _regular_cloud(2, 4, length=1.0, smoothing_factor=1.5, periodic=False)
    omega = 2.0
    v_rot = omega * jnp.stack((-pos_np[:, 1], pos_np[:, 0]), axis=-1)
    rot_res = plan.evaluate(
        p_np,
        pairs_np,
        geom_np,
        v_rot,
        jnp.full((p_np.capacity,), 1000.0, dtype=jnp.float64),
        jnp.full((p_np.capacity,), 500.0, dtype=jnp.float64),
        jnp.full((p_np.capacity,), 50.0, dtype=jnp.float64),
        kernel=k_np,
        smoothing_length=h_np,
        physical_pairs=phys_np,
        execution=exec_np,
        precision=prec_np,
    )
    np.testing.assert_allclose(np.asarray(rot_res.pair_beta), 0.0, atol=1e-14)
    np.testing.assert_allclose(float(rot_res.dissipation_rate), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(rot_res.net_force), 0.0, atol=1e-13)

    # 3. Colliding shock wave activates Mach-limited dissipation (> 0); expanding wave stays undamped (== 0).
    v_compress = -2.0 * (pos_np - 0.5)
    v_expand = 2.0 * (pos_np - 0.5)
    shock_res = plan.evaluate(
        p_np,
        pairs_np,
        geom_np,
        v_compress,
        jnp.full((p_np.capacity,), 1000.0, dtype=jnp.float64),
        jnp.full((p_np.capacity,), 500.0, dtype=jnp.float64),
        jnp.full((p_np.capacity,), 50.0, dtype=jnp.float64),
        kernel=k_np,
        smoothing_length=h_np,
        physical_pairs=phys_np,
        execution=exec_np,
        precision=prec_np,
    )
    expand_res = plan.evaluate(
        p_np,
        pairs_np,
        geom_np,
        v_expand,
        jnp.full((p_np.capacity,), 1000.0, dtype=jnp.float64),
        jnp.full((p_np.capacity,), 500.0, dtype=jnp.float64),
        jnp.full((p_np.capacity,), 50.0, dtype=jnp.float64),
        kernel=k_np,
        smoothing_length=h_np,
        physical_pairs=phys_np,
        execution=exec_np,
        precision=prec_np,
    )
    assert float(shock_res.dissipation_rate) > 0.0
    assert float(jnp.max(shock_res.pair_beta)) > 0.0
    np.testing.assert_allclose(np.asarray(shock_res.net_force), 0.0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(expand_res.pair_beta), 0.0, atol=1e-15)
    np.testing.assert_allclose(float(expand_res.dissipation_rate), 0.0, atol=1e-15)

    # 4. Multiphase 10:1 impedance ratio pressure balance and exact momentum conservation.
    heavy_mask = pos_np[:, 0] < 0.5
    spacing_np = 1.0 / 4
    rho_multi = jnp.where(heavy_mask, 1000.0, 100.0)
    m_multi = rho_multi * (spacing_np**2)
    p_multi = ParticleSetPlan(
        jnp.arange(pos_np.shape[0], dtype=jnp.int64),
        m_multi,
        ambient_dimension=2,
    ).prepare()
    nb_multi = (
        DenseParticleNeighborhoodPlan(pos_np.shape[0] * (pos_np.shape[0] - 1) // 2)
        .prepare(p_multi)
        .build(pos_np)
    )
    geom_multi = particle_pair_geometry(pos_np, nb_multi.pair_relation)
    phys_multi = geom_multi.valid & (geom_multi.distance < k_np.support_radius(h_np))
    c_multi = jnp.full((p_multi.capacity,), 100.0, dtype=jnp.float64)
    p_equal = jnp.full((p_multi.capacity,), 25.0, dtype=jnp.float64)
    multi_bal = plan.evaluate(
        p_multi,
        nb_multi.pair_relation,
        geom_multi,
        jnp.zeros_like(pos_np),
        rho_multi,
        p_equal,
        c_multi,
        kernel=k_np,
        smoothing_length=h_np,
        physical_pairs=phys_multi,
        execution=exec_np,
        precision=prec_np,
    )
    valid_pstar = multi_bal.pair_p_star[phys_multi]
    np.testing.assert_allclose(np.asarray(valid_pstar), 25.0, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(multi_bal.net_force), 0.0, atol=1e-13)

    # Unequal phase pressures check exact Z_R p_L + Z_L p_R / (Z_L + Z_R) weighting (10:1 ratio).
    p_jump = jnp.where(heavy_mask, 20.0, 10.0)
    multi_jump = plan.evaluate(
        p_multi,
        nb_multi.pair_relation,
        geom_multi,
        jnp.zeros_like(pos_np),
        rho_multi,
        p_jump,
        c_multi,
        kernel=k_np,
        smoothing_length=h_np,
        physical_pairs=phys_multi,
        execution=exec_np,
        precision=prec_np,
    )
    cross = phys_multi & (
        heavy_mask[nb_multi.pair_relation.left_indices]
        != heavy_mask[nb_multi.pair_relation.right_indices]
    )
    assert bool(jnp.any(cross))
    # Z_heavy = 1e5, Z_light = 1e4 -> p* = (1e4 * 20 + 1e5 * 10) / 1.1e5 = 120/11.
    expected_cross_p = (1e4 * 20.0 + 1e5 * 10.0) / (1e5 + 1e4)
    np.testing.assert_allclose(
        np.asarray(multi_jump.pair_p_star[cross]), expected_cross_p, rtol=1e-12
    )
    np.testing.assert_allclose(np.asarray(multi_jump.net_force), 0.0, atol=1e-13)


@pytest.mark.strict_jax
def test_one_sided_riemann_wall_adaptive_h_action_reaction_hydrostatic_and_torque() -> (
    None
):
    kernel = WendlandC2SPHKernel(2)
    spacing = 0.1
    # Fluid particle above a multi-particle bottom wall with different fluid vs wall smoothing lengths.
    fluid_x = jnp.asarray([[0.0, 0.08], [0.1, 0.08]], dtype=jnp.float64)
    fluid_v_rest = jnp.zeros_like(fluid_x)
    fluid_v_impact = jnp.asarray([[0.0, -1.5], [0.0, 0.5]], dtype=jnp.float64)
    fluid_rho = jnp.full((2,), 1000.0, dtype=jnp.float64)
    fluid_p = jnp.full((2,), 500.0, dtype=jnp.float64)
    fluid_c = jnp.full((2,), 30.0, dtype=jnp.float64)
    fluid_m = jnp.full((2,), 1000.0 * spacing**2, dtype=jnp.float64)
    fluid_set = ParticleSetPlan(
        jnp.arange(2, dtype=jnp.int32), fluid_m, ambient_dimension=2
    ).prepare()

    wall_x = jnp.asarray(
        [[-0.1, 0.0], [0.0, 0.0], [0.1, 0.0], [0.2, 0.0]],
        dtype=jnp.float64,
    )
    wall_n = jnp.broadcast_to(jnp.asarray([[0.0, 1.0]], dtype=jnp.float64), wall_x.shape)
    wall_v_vol = jnp.full((4,), spacing**2, dtype=jnp.float64)
    wall = _make_wall_particles(wall_x, wall_n, wall_v_vol)
    rel = (
        DenseBipartiteParticleNeighborhoodPlan(8)
        .prepare(
            fluid_set,
            wall.particles,
            target_population_id="fluid",
            source_population_id="wall",
        )
        .build(fluid_x, wall.positions)
    )

    wall_plan = OneSidedRiemannWallPlan(dissipation_limiter=3.0, kinematic_viscosity=0.05)
    h_fluid = jnp.asarray([0.12, 0.16], dtype=jnp.float64)
    h_wall = jnp.asarray([0.14, 0.14, 0.18, 0.14], dtype=jnp.float64)
    gravity = jnp.asarray([0.0, -9.81], dtype=jnp.float64)

    res_rest = wall_plan.evaluate(
        wall,
        rel,
        fluid_x,
        fluid_v_rest,
        fluid_rho,
        fluid_p,
        fluid_c,
        fluid_m,
        kernel,
        h_fluid,
        wall_smoothing_length=h_wall,
        gravity=gravity,
    )
    res_impact = wall_plan.evaluate(
        wall,
        rel,
        fluid_x,
        fluid_v_impact,
        fluid_rho,
        fluid_p,
        fluid_c,
        fluid_m,
        kernel,
        h_fluid,
        wall_smoothing_length=h_wall,
        gravity=gravity,
    )

    assert bool(res_rest.successful)
    assert bool(res_impact.successful)
    # Adaptive h_ij = max(h_i, h_j) verified for every fluid-wall pair!
    expected_hij = jnp.maximum(
        h_fluid[rel.relation.target_indices], h_wall[rel.relation.source_indices]
    )
    np.testing.assert_allclose(
        np.asarray(res_rest.pair_smoothing_length), np.asarray(expected_hij), rtol=1e-14
    )
    # Exact fluid-wall action-reaction conservation (< 1e-13).
    np.testing.assert_allclose(
        np.asarray(res_rest.ledger.action_reaction_defect), 0.0, atol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(res_impact.ledger.action_reaction_defect), 0.0, atol=1e-13
    )
    # Hydrostatic head pushes fluid upward (+y) and pushes bottom wall downward (-y).
    assert float(jnp.sum(res_rest.fluid_force[:, 1])) > 0.0
    assert float(jnp.sum(res_rest.wall_reaction[:, 1])) < 0.0
    # Approaching particle 0 experiences higher upward force & positive density compression rate.
    assert float(res_impact.fluid_force[0, 1]) > float(res_rest.fluid_force[0, 1])
    assert float(res_impact.fluid_density_rate[0]) > 0.0
    # Wall torque observable is finite and matches r x F_w.
    torque = res_impact.torque(jnp.asarray([0.0, 0.0], dtype=jnp.float64))
    assert torque.shape == ()
    assert jnp.isfinite(torque)


# ---------------------------------------------------------------------------
# 7. EDAC-SPH + BQL Average Pressure Checkerboard Decay
# ---------------------------------------------------------------------------


def test_edac_sph_bql_pressure_smoothing_and_checkerboard_noise_decay() -> None:
    (
        particles,
        position,
        _box,
        prepared_nb,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(2, 6, length=1.0, jitter=0.15, smoothing_factor=1.5, periodic=True)

    # 1. BQL average pressure preserves constant pressure exactly on disordered cloud -> zero spurious force!
    p_const = jnp.full((particles.capacity,), 5000.0, dtype=jnp.float64)
    p_avg = compute_average_pressure(
        particles,
        p_const,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(np.asarray(p_avg), 5000.0, rtol=1e-13)
    edac_bql = EDACSPHPlan(1000.0, 20.0, alpha_edac=0.5, pressure_gradient_mode="bql")
    ev_const = edac_bql.evaluate(
        particles,
        pairs,
        geometry,
        jnp.zeros_like(position),
        p_const,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(np.asarray(ev_const.force), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(ev_const.pressure_rate), 0.0, atol=1e-12)

    # Symmetric EDAC mode satisfies exact linear momentum conservation (< 1e-13).
    edac_sym = EDACSPHPlan(
        1000.0, 20.0, alpha_edac=0.5, pressure_gradient_mode="symmetric"
    )
    ev_sym = edac_sym.evaluate(
        particles,
        pairs,
        geometry,
        jnp.zeros_like(position),
        p_const + 100.0 * position[:, 0],
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(np.asarray(ev_sym.net_force), 0.0, atol=1e-12)

    # 2. Acoustic checkerboard pressure noise decays under EDAC vs undamped standard WCSPH!
    (
        p_grid,
        pos_grid,
        _b_grid,
        nb_grid,
        pairs_grid,
        geom_grid,
        phys_grid,
        k_grid,
        h_grid,
        exec_grid,
        prec_grid,
    ) = _regular_cloud(2, 6, length=1.0, jitter=0.0, smoothing_factor=1.5, periodic=True)
    ix = jnp.repeat(jnp.arange(6), 6)
    iy = jnp.tile(jnp.arange(6), 6)
    checker = jnp.where((ix + iy) % 2 == 0, 1.0, -1.0).astype(jnp.float64)
    p0_checker = 200.0 * checker
    vel_zero = jnp.zeros_like(pos_grid)

    ev_chk = edac_bql.evaluate(
        p_grid,
        pairs_grid,
        geom_grid,
        vel_zero,
        p0_checker,
        kernel=k_grid,
        smoothing_length=h_grid,
        physical_pairs=phys_grid,
        execution=exec_grid,
        precision=prec_grid,
    )
    assert float(ev_chk.pressure_variance_rate) < 0.0

    # Advance 18 steps with EDAC vs undamped WCSPH and verify sharp pressure variance decay.
    dt = jnp.asarray(1.5e-3, dtype=jnp.float64)
    pos_e, vel_e, p_e = pos_grid, vel_zero, p0_checker
    var_init = float(jnp.var(p0_checker))
    for _ in range(18):
        step_res = edac_bql.step(
            p_grid,
            nb_grid,
            pos_e,
            vel_e,
            p_e,
            dt,
            kernel=k_grid,
            smoothing_length=h_grid,
            execution=exec_grid,
            precision=prec_grid,
        )
        assert bool(step_res.successful)
        pos_e, vel_e, p_e = step_res.position, step_res.velocity, step_res.pressure
    edac_var_final = float(jnp.var(p_e))

    # Undamped WCSPH reference starting from equivalent checkerboard pressure.
    mat = LinearBarotropicMaterial(1000.0, 20.0)
    wcsph_method = WeaklyCompressibleSPHMethodPlan(
        k_grid, h_grid, density=ContinuityDensityPlan()
    )
    wcsph_dyn = PreparedWeaklyCompressibleSPHDynamics(
        p_grid, nb_grid, wcsph_method, mat, execution=exec_grid, precision=prec_grid
    )
    w_state = wcsph_dyn.initialize_state(
        pos_grid, vel_zero, mat.density_from_pressure(p0_checker)
    )
    for _ in range(18):
        k1 = wcsph_dyn(0.0, w_state)
        k2 = wcsph_dyn(0.0, w_state + 0.5 * dt * k1)
        w_state = w_state + dt * k2
    _, _, w_rho = wcsph_dyn.state_layout.unpack(w_state)
    assert w_rho is not None
    wcsph_var_final = float(jnp.var(mat.pressure(w_rho)))

    assert edac_var_final < 0.25 * var_init
    assert edac_var_final < 0.4 * wcsph_var_final


# ---------------------------------------------------------------------------
# 8. GTVF Free-Surface-Safe Transport Velocity Formulation
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_gtvf_interior_regularization_free_surface_safety_and_conservation() -> None:
    radius = 0.5
    spacing = 0.1
    h = 1.5 * spacing
    positions = _disk_points(radius, spacing)
    # Perturb interior center particle to induce local clumping / tensile imbalance.
    center_idx = int(jnp.argmin(jnp.sum(positions**2, axis=-1)))
    positions = positions.at[center_idx].add(jnp.asarray([0.025, -0.015]))
    count = positions.shape[0]
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        jnp.full((count,), 1000.0 * spacing**2, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    nb = (
        DenseParticleNeighborhoodPlan(count * (count - 1) // 2)
        .prepare(particles)
        .build(positions)
    )
    geometry = particle_pair_geometry(positions, nb.pair_relation)
    kernel = WendlandC2SPHKernel(2)
    physical = geometry.valid & (geometry.distance < kernel.support_radius(h))
    density = jnp.full((count,), 1000.0, dtype=jnp.float64)
    velocity = jnp.stack((-positions[:, 1], positions[:, 0]), axis=-1)
    execution = ParticleExecutionPolicy()

    radii = jnp.sqrt(jnp.sum(positions**2, axis=-1))
    rim_mask = radii > (radius - 0.55 * spacing)
    fs_weight = jnp.where(rim_mask, 1.0, 0.0)

    gtvf = GTVFTransportPlan(background_pressure=5000.0)
    res = gtvf.evaluate(
        particles,
        nb.pair_relation,
        geometry,
        velocity,
        density,
        jnp.asarray(1e-3, dtype=jnp.float64),
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        free_surface_weight=fs_weight,
        execution=execution,
    )

    # Free-surface particles receive ZERO background blowup!
    np.testing.assert_allclose(
        np.asarray(res.background_acceleration[rim_mask]), 0.0, atol=1e-15
    )
    np.testing.assert_allclose(np.asarray(res.velocity_shift[rim_mask]), 0.0, atol=1e-15)
    np.testing.assert_allclose(
        np.asarray(res.transport_velocity[rim_mask]),
        np.asarray(velocity[rim_mask]),
        atol=1e-15,
    )
    # Perturbed interior particle receives a restoring shift opposing its perturbation!
    shift_center = res.velocity_shift[center_idx]
    assert float(jnp.linalg.norm(shift_center)) > 0.0
    assert float(jnp.dot(shift_center, jnp.asarray([0.025, -0.015]))) < 0.0
    # Conservative transport stress force sums to zero (< 1e-13) and ALE mass flux is volume-conservative.
    np.testing.assert_allclose(np.asarray(res.net_stress_force), 0.0, atol=1e-13)
    volumes = particles.safe_masses / density
    assert abs(float(jnp.sum(volumes * res.density_flux_rate))) < 1e-13


# ---------------------------------------------------------------------------
# 9. Differentiable Implicit Particle Shifting (IFT custom_root + FD gradient)
# ---------------------------------------------------------------------------


def test_implicit_particle_shifting_uniformization_free_surface_and_exact_ad() -> None:
    (
        particles,
        uniform_pos,
        box,
        _nb,
        pairs,
        _geometry,
        _physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(
        2, 5, length=1.0, jitter=0.0, smoothing_factor=1.5, periodic=True, kernel_order=4
    )
    rng = np.random.default_rng(42)
    spacing = 1.0 / 5
    perturbation = jnp.asarray(
        rng.uniform(-0.14 * spacing, 0.14 * spacing, size=uniform_pos.shape),
        dtype=jnp.float64,
    )
    perturbed = uniform_pos + perturbation
    density = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)

    plan = ImplicitParticleShiftingPlan(
        regularization=0.02,
        step_scale=0.5,
        maximum_shift_fraction=0.4,
    )

    # 1. Iterative damped-Jacobi shifting drives perturbed lattice back toward uniform distribution.
    cur = perturbed
    init_res = plan.evaluate(
        particles,
        pairs,
        cur,
        density,
        kernel=kernel,
        smoothing_length=h,
        box=box,
        execution=execution,
        precision=precision,
    )
    assert bool(init_res.successful)
    init_j_norm = float(jnp.linalg.norm(init_res.concentration_gradient))
    for _ in range(10):
        step_res = plan.evaluate(
            particles,
            pairs,
            cur,
            density,
            kernel=kernel,
            smoothing_length=h,
            box=box,
            execution=execution,
            precision=precision,
        )
        assert bool(step_res.successful)
        cur = step_res.shifted_position
    final_res = plan.evaluate(
        particles,
        pairs,
        cur,
        density,
        kernel=kernel,
        smoothing_length=h,
        box=box,
        execution=execution,
        precision=precision,
    )
    final_j_norm = float(jnp.linalg.norm(final_res.concentration_gradient))
    assert final_j_norm < 0.05 * init_j_norm

    # 2. Free-surface tangential projection zeroes outward normal shift on disk rim.
    disk_spacing = 0.1
    disk_h = 1.5 * disk_spacing
    disk_pos = _disk_points(0.4, disk_spacing)
    disk_n = disk_pos.shape[0]
    disk_particles = ParticleSetPlan(
        jnp.arange(disk_n, dtype=jnp.int32),
        jnp.full((disk_n,), 1000.0 * disk_spacing**2, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    disk_nb = (
        DenseParticleNeighborhoodPlan(disk_n * (disk_n - 1) // 2)
        .prepare(disk_particles)
        .build(disk_pos)
    )
    disk_geom = particle_pair_geometry(disk_pos, disk_nb.pair_relation)
    disk_phys = disk_geom.valid & (disk_geom.distance < kernel.support_radius(disk_h))
    fs_state = MarroneUmbrellaFreeSurfacePlan().detect(
        disk_particles,
        jnp.full((disk_n,), 1000.0, dtype=jnp.float64),
        disk_nb.pair_relation,
        disk_geom,
        disk_phys,
        kernel,
        disk_h,
        execution,
    )
    hard_plan = ImplicitParticleShiftingPlan(
        regularization=0.05, free_surface_projection="hard"
    )
    disk_shift = hard_plan.evaluate(
        disk_particles,
        disk_nb.pair_relation,
        disk_pos,
        jnp.full((disk_n,), 1000.0, dtype=jnp.float64),
        kernel=kernel,
        smoothing_length=disk_h,
        free_surface=fs_state,
        execution=execution,
        precision=precision,
    )
    assert bool(disk_shift.successful)
    rim = fs_state.hard_mask
    assert bool(jnp.any(rim))
    normal_shift = jnp.sum(disk_shift.shift[rim] * fs_state.normal[rim], axis=-1)
    np.testing.assert_allclose(np.asarray(normal_shift), 0.0, atol=1e-13)

    # 3. Exact IFT jax.grad wrt particle positions matches central finite differences to < 1e-6!
    (
        ad_particles,
        ad_pos,
        ad_box,
        _ad_nb,
        ad_pairs,
        _ad_geom,
        _ad_phys,
        ad_kernel,
        ad_h,
        ad_exec,
        ad_prec,
    ) = _regular_cloud(
        2,
        3,
        length=1.0,
        jitter=0.10,
        seed=99,
        smoothing_factor=1.5,
        periodic=True,
        kernel_order=4,
    )
    ad_rho = jnp.full((ad_particles.capacity,), 1000.0, dtype=jnp.float64)
    ad_plan = ImplicitParticleShiftingPlan(
        regularization=0.05,
        step_scale=0.8,
        maximum_shift_fraction=None,
    )
    weights = jnp.linspace(0.5, 1.5, ad_pos.size, dtype=jnp.float64).reshape(ad_pos.shape)

    def objective(pos_in: Array) -> Array:
        out = ad_plan.evaluate(
            ad_particles,
            ad_pairs,
            pos_in,
            ad_rho,
            kernel=ad_kernel,
            smoothing_length=ad_h,
            box=ad_box,
            execution=ad_exec,
            precision=ad_prec,
        )
        return jnp.sum(weights * out.shifted_position)

    grad_ad = jax.jit(jax.grad(objective))(ad_pos)
    assert jnp.all(jnp.isfinite(grad_ad))
    eps = 1e-6
    pos_np = np.asarray(ad_pos)
    grad_fd = np.zeros_like(pos_np)
    for row in range(pos_np.shape[0]):
        for col in range(pos_np.shape[1]):
            plus = pos_np.copy()
            minus = pos_np.copy()
            plus[row, col] += eps
            minus[row, col] -= eps
            grad_fd[row, col] = (
                float(objective(jnp.asarray(plus))) - float(objective(jnp.asarray(minus)))
            ) / (2.0 * eps)
    np.testing.assert_allclose(np.asarray(grad_ad), grad_fd, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 10. Conservative ALE Convective Shifting Fluxes
# ---------------------------------------------------------------------------


def test_ale_shifting_flux_exact_conservation_and_linear_advection() -> None:
    # 1. Exact linear momentum conservation & volume-weighted mass flux on disordered nonuniform cloud.
    (
        particles,
        position,
        _box,
        _nb,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(
        2, 5, length=1.0, jitter=0.18, smoothing_factor=1.5, periodic=False
    )
    rng = np.random.default_rng(7)
    velocity = jnp.asarray(rng.normal(size=position.shape), dtype=jnp.float64)
    shifting_v = jnp.asarray(
        rng.normal(scale=0.3, size=position.shape), dtype=jnp.float64
    )
    density = jnp.asarray(
        950.0 + 100.0 * rng.random(position.shape[0]), dtype=jnp.float64
    )

    ale_plan = ALEShiftingFluxPlan()
    res_disordered = ale_plan.evaluate(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        shifting_v,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(
        np.asarray(res_disordered.net_momentum_force), 0.0, atol=1e-13
    )
    assert abs(float(res_disordered.volume_weighted_mass_flux)) < 1e-13

    # Verify shift-to-velocity helper.
    dv_check = ALEShiftingFluxPlan.shifting_velocity_from_displacement(
        shifting_v * 0.01, 0.01
    )
    np.testing.assert_allclose(np.asarray(dv_check), np.asarray(shifting_v), rtol=1e-14)

    # 2. Exact advective transport of a linear scalar and linear velocity field on interior lattice.
    (
        p_lin,
        pos_lin,
        _b_lin,
        _nb_lin,
        pairs_lin,
        geom_lin,
        phys_lin,
        k_lin,
        h_lin,
        exec_lin,
        prec_lin,
    ) = _regular_cloud(
        2,
        11,
        length=1.0,
        jitter=0.0,
        smoothing_factor=2.0,
        periodic=False,
        kernel_order=4,
    )
    c_vec = jnp.asarray([0.3, -0.5], dtype=jnp.float64)
    const_shift = jnp.broadcast_to(c_vec[None, :], pos_lin.shape)
    grad_phi = jnp.asarray([2.4, -1.7], dtype=jnp.float64)
    phi_linear = 3.0 + pos_lin @ grad_phi
    grad_v = jnp.asarray([[1.2, -0.8], [0.5, 0.9]], dtype=jnp.float64)
    v_linear = pos_lin @ grad_v.T + jnp.asarray([0.4, -0.2], dtype=jnp.float64)
    rho_const = jnp.full((p_lin.capacity,), 1000.0, dtype=jnp.float64)

    res_lin = ale_plan.evaluate(
        p_lin,
        pairs_lin,
        geom_lin,
        v_linear,
        rho_const,
        const_shift,
        kernel=k_lin,
        smoothing_length=h_lin,
        physical_pairs=phys_lin,
        scalar_field=phi_linear,
        execution=exec_lin,
        precision=prec_lin,
    )
    assert res_lin.scalar_rate is not None
    # Deep interior particles (> 2h from walls) have complete kernel support -> exact advection!
    interior = jnp.all((pos_lin > 0.40) & (pos_lin < 0.60), axis=-1)
    assert bool(jnp.any(interior))
    expected_scalar_rate = float(jnp.dot(c_vec, grad_phi))
    expected_vel_rate = np.asarray(grad_v @ c_vec)
    np.testing.assert_allclose(
        np.asarray(res_lin.scalar_rate[interior]),
        expected_scalar_rate,
        rtol=2e-3,
        atol=2e-3,
    )
    np.testing.assert_allclose(
        np.asarray(res_lin.momentum_acceleration[interior]),
        np.broadcast_to(expected_vel_rate, (int(jnp.sum(interior)), 2)),
        rtol=2e-3,
        atol=2e-3,
    )
    np.testing.assert_allclose(np.asarray(res_lin.net_momentum_force), 0.0, atol=1e-13)


# ---------------------------------------------------------------------------
# 11. 3D Marrone Umbrella, 3D Riemann Wall Torque, Bipartite Riemann & Fail-Closed Validation
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_3d_marrone_sphere_bipartite_riemann_and_3d_wall_torque() -> None:
    # 1. 3D sphere Marrone umbrella free-surface detection.
    radius = 0.45
    spacing = 0.15
    h = 1.5 * spacing
    axis = np.arange(-radius, radius + 0.5 * spacing, spacing, dtype=np.float64)
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    pts = np.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), axis=-1)
    pts = pts[np.sum(pts * pts, axis=-1) <= (radius + 1e-12) ** 2]
    pos_3d = jnp.asarray(pts, dtype=jnp.float64)
    n_3d = pos_3d.shape[0]
    p_3d = ParticleSetPlan(
        jnp.arange(n_3d, dtype=jnp.int32),
        jnp.full((n_3d,), 1000.0 * spacing**3, dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    nb_3d = (
        DenseParticleNeighborhoodPlan(n_3d * (n_3d - 1) // 2).prepare(p_3d).build(pos_3d)
    )
    geom_3d = particle_pair_geometry(pos_3d, nb_3d.pair_relation)
    k_3d = WendlandC2SPHKernel(3)
    phys_3d = geom_3d.valid & (geom_3d.distance < k_3d.support_radius(h))
    state_3d = MarroneUmbrellaFreeSurfacePlan().detect(
        p_3d,
        jnp.full((n_3d,), 1000.0, dtype=jnp.float64),
        nb_3d.pair_relation,
        geom_3d,
        phys_3d,
        k_3d,
        h,
        ParticleExecutionPolicy(),
    )
    radii_3d = jnp.sqrt(jnp.sum(pos_3d * pos_3d, axis=-1))
    center_idx = int(jnp.argmin(radii_3d))
    shell = radii_3d > (radius - 0.5 * spacing)
    assert not bool(state_3d.hard_mask[center_idx])
    assert bool(jnp.all(state_3d.hard_mask[shell]))

    # 2. 3D OneSidedRiemannWallPlan viscous torque vector check.
    wall_3d = _make_wall_particles(
        jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([0.001], dtype=jnp.float64),
    )
    fluid_3d = ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    rel_3d = (
        DenseBipartiteParticleNeighborhoodPlan(1)
        .prepare(
            fluid_3d,
            wall_3d.particles,
            target_population_id="f",
            source_population_id="w",
        )
        .build(jnp.asarray([[1.08, 0.0, 0.0]], dtype=jnp.float64), wall_3d.positions)
    )
    res_3d = OneSidedRiemannWallPlan(kinematic_viscosity=0.2).evaluate(
        wall_3d,
        rel_3d,
        jnp.asarray([[1.08, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([1000.0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([20.0], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        k_3d,
        0.15,
    )
    torque_3d = res_3d.torque(jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64))
    assert torque_3d.shape == (3,)
    assert float(torque_3d[2]) > 0.0
    np.testing.assert_allclose(np.asarray(torque_3d[:2]), 0.0, atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(res_3d.ledger.action_reaction_defect), 0.0, atol=1e-13
    )

    # 3. Bipartite AcousticRiemannSPHPlan 10:1 impedance multiphase exchange.
    heavy = ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([10.0], dtype=jnp.float64),
        ambient_dimension=2,
        name="heavy",
    ).prepare()
    light = ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=2,
        name="light",
    ).prepare()
    rel_bi = (
        DenseBipartiteParticleNeighborhoodPlan(1)
        .prepare(
            heavy,
            light,
            target_population_id="heavy",
            source_population_id="light",
        )
        .build(
            jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.08, 0.0]], dtype=jnp.float64),
        )
    )
    bi_res = AcousticRiemannSPHPlan().evaluate_bipartite(
        heavy,
        light,
        rel_bi,
        jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.08, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 2), dtype=jnp.float64),
        jnp.zeros((1, 2), dtype=jnp.float64),
        jnp.asarray([1000.0], dtype=jnp.float64),
        jnp.asarray([100.0], dtype=jnp.float64),
        jnp.asarray([2000.0], dtype=jnp.float64),
        jnp.asarray([1000.0], dtype=jnp.float64),
        jnp.asarray([100.0], dtype=jnp.float64),
        jnp.asarray([100.0], dtype=jnp.float64),
        kernel=WendlandC2SPHKernel(2),
        target_smoothing_length=0.15,
        source_smoothing_length=0.18,
    )
    expected_p = (1e4 * 2000.0 + 1e5 * 1000.0) / 1.1e5
    np.testing.assert_allclose(float(bi_res.pair_p_star[0]), expected_p, rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(bi_res.ledger.action_reaction_defect), 0.0, atol=1e-13
    )


@pytest.mark.strict_jax
def test_wave1_sph_plans_fail_closed_on_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Hysteresis"):
        MarroneUmbrellaFreeSurfacePlan(hysteresis_enter=0.3, hysteresis_exit=0.6)
    with pytest.raises(ValueError, match="gravity"):
        FourtakasDensityDiffusionPlan(jnp.asarray([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="acoustic_substeps"):
        DualCriteriaWCSPHPlan(WendlandC2SPHKernel(2), 0.1, acoustic_substeps=0)
    with pytest.raises(ValueError, match="dissipation_limiter"):
        AcousticRiemannSPHPlan(dissipation_limiter=-1.0)
    with pytest.raises(ValueError, match="normal_orientation"):
        OneSidedRiemannWallPlan(
            normal_orientation="sideways",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="pressure_gradient_mode"):
        EDACSPHPlan(
            1000.0,
            20.0,
            pressure_gradient_mode="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="background_pressure"):
        GTVFTransportPlan(0.0)
    with pytest.raises(ValueError, match="free_surface_projection"):
        ImplicitParticleShiftingPlan(
            free_surface_projection="invalid",  # ty: ignore[invalid-argument-type]
        )


# ---------------------------------------------------------------------------
# 12. Wave 1C Audit Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_dual_criteria_cfl_cap_at_rest_no_int32_overflow_and_ad_at_zero_velocity() -> (
    None
):
    (
        particles,
        position,
        _box,
        prepared_nb,
        _pairs,
        _geometry,
        _physical,
        kernel,
        _h,
        execution,
        precision,
    ) = _regular_cloud(2, 4, length=0.04, smoothing_factor=1.5, periodic=False)
    h = 0.01
    material = TaitBarotropicMaterial(1000.0, 20.0)
    plan = DualCriteriaWCSPHPlan(
        kernel,
        h,
        advection_cfl=0.25,
        acoustic_cfl=0.6,
        acoustic_substeps=None,
        maximum_acoustic_substeps=32,
        use_pade11_density=True,
    )
    vel0 = jnp.zeros_like(position)
    rho0 = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)
    dt_ac_expected = float(
        plan.acoustic_step_limit(material.sound_speed(rho0), vel0, particles.active_mask)
    )

    # At rest (v = 0), dt_adv MUST be capped at max_sub * dt_ac so dt_sub <= dt_ac!
    res_rest = plan.step(
        particles,
        prepared_nb,
        material,
        position,
        vel0,
        rho0,
        execution=execution,
        precision=precision,
    )
    assert bool(res_rest.successful)
    assert int(res_rest.acoustic_substeps) == 32
    assert float(res_rest.acoustic_step_size) <= dt_ac_expected * (1.0 + 1e-12)
    assert float(res_rest.advection_step_size) <= 32.0 * dt_ac_expected * (1.0 + 1e-12)

    # Extreme explicit advection_step_size (> 2^31 * dt_ac) MUST NOT overflow int32 to substeps=1.
    res_huge = plan.step(
        particles,
        prepared_nb,
        material,
        position,
        vel0,
        rho0,
        advection_step_size=jnp.asarray(1.0e12, dtype=jnp.float64),
        execution=execution,
        precision=precision,
    )
    assert int(res_huge.acoustic_substeps) == 32

    # Reverse-mode AD through step() at v = 0 MUST be finite (no sqrt(0) NaN in speed norms).
    grad_vel = jax.grad(
        lambda v: jnp.sum(
            plan.step(
                particles,
                prepared_nb,
                material,
                position,
                v,
                rho0,
                execution=execution,
                precision=precision,
            ).velocity
            ** 2
        )
    )(vel0)
    assert bool(jnp.all(jnp.isfinite(grad_vel)))


@pytest.mark.strict_jax
def test_dual_criteria_implicit_weiler_operator_split_step() -> None:
    (
        particles,
        position,
        _box,
        prepared_nb,
        _pairs,
        _geometry,
        _physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(2, 6, length=1.0, smoothing_factor=1.5, periodic=False)
    material = TaitBarotropicMaterial(1000.0, 20.0)
    mu_stiff = 500.0
    weiler = ImplicitWeilerViscosityPlan(
        dynamic_viscosity=mu_stiff,
        use_block_jacobi=True,
        relative_tolerance=1e-13,
        absolute_tolerance=1e-14,
        maximum_iterations=300,
    )
    dual_plan = DualCriteriaWCSPHPlan(
        kernel,
        h,
        physical_viscosity=weiler,
        acoustic_substeps=4,
        use_pade11_density=True,
    )
    two_pi = 2.0 * math.pi
    vel0 = jnp.stack(
        (
            0.3 * jnp.sin(two_pi * position[:, 1]),
            0.2 * jnp.cos(two_pi * position[:, 0]),
        ),
        axis=-1,
    )
    rho0 = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)

    # Explicit viscous CFL limit is ~0.125 * 1000 * h^2 / 500 = 0.0156 s; run at 5x that limit!
    dt_visc_explicit = 0.125 * 1000.0 * (h**2) / mu_stiff
    dt_adv = jnp.asarray(5.0 * dt_visc_explicit, dtype=jnp.float64)
    # Operator-split implicit viscosity does NOT restrict Dual-Criteria advection_step_limit.
    assert (
        float(
            dual_plan.advection_step_limit(
                vel0, particles.active_mask, minimum_density=jnp.min(rho0)
            )
        )
        > dt_visc_explicit
    )

    res = dual_plan.step(
        particles,
        prepared_nb,
        material,
        position,
        vel0,
        rho0,
        advection_step_size=dt_adv,
        execution=execution,
        precision=precision,
    )
    assert bool(res.successful)
    assert bool(jnp.all(jnp.isfinite(res.velocity)))
    np.testing.assert_allclose(np.asarray(res.momentum_drift), 0.0, atol=1e-11)
    assert float(res.viscous_dissipation_rate) > 0.0
    assert float(res.final_kinetic_energy) < float(res.initial_kinetic_energy)


@pytest.mark.strict_jax
def test_3d_flat_free_surface_implicit_shifting_and_marrone_ad_zero_nans() -> None:
    # 3x3x3 flat slab: every face particle has an axisymmetric 3x3 moment matrix with
    # repeated eigenvalues (det(B)/2 == +-1), exercising the AD-safe Cardano eigenvalue rule.
    spacing = 0.1
    h = 1.5 * spacing
    axis = np.arange(3, dtype=np.float64) * spacing
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    pos_3d = jnp.asarray(
        np.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), axis=-1),
        dtype=jnp.float64,
    )
    count = pos_3d.shape[0]
    particles = ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        jnp.full((count,), 1000.0 * spacing**3, dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    pairs = (
        DenseParticleNeighborhoodPlan(count * (count - 1) // 2)
        .prepare(particles)
        .build(pos_3d)
        .pair_relation
    )
    kernel = WendlandC4SPHKernel(3)
    density = jnp.full((count,), 1000.0, dtype=jnp.float64)
    execution = ParticleExecutionPolicy()
    shift_plan = ImplicitParticleShiftingPlan(
        regularization=0.05,
        step_scale=0.5,
        maximum_shift_fraction=0.4,
    )
    marrone_plan = MarroneUmbrellaFreeSurfacePlan()

    def shift_loss(pos: Array) -> Array:
        res = shift_plan.evaluate(
            particles,
            pairs,
            pos,
            density,
            kernel=kernel,
            smoothing_length=h,
            execution=execution,
        )
        return jnp.sum(res.shifted_position**2)

    def marrone_loss(pos: Array) -> Array:
        geom = particle_pair_geometry(pos, pairs)
        phys = geom.valid & (geom.distance < kernel.support_radius(h))
        st = marrone_plan.detect(
            particles, density, pairs, geom, phys, kernel, h, execution
        )
        return jnp.sum(st.min_eigenvalue) + jnp.sum(st.normal**2)

    grad_shift = jax.jit(jax.grad(shift_loss))(pos_3d)
    grad_marrone = jax.jit(jax.grad(marrone_loss))(pos_3d)
    assert bool(jnp.all(jnp.isfinite(grad_shift)))
    assert bool(jnp.all(jnp.isfinite(grad_marrone)))


@pytest.mark.strict_jax
def test_fourtakas_hydrostatic_diffusion_safe_under_tensile_free_surface_pressure() -> (
    None
):
    (
        particles,
        position,
        _box,
        _prepared_nb,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _regular_cloud(2, 4, length=1.0, jitter=0.1, periodic=False, smoothing_factor=1.5)
    gravity = jnp.asarray([0.0, -50.0], dtype=jnp.float64)
    for material in (
        TaitBarotropicMaterial(1000.0, 5.0),
        LinearBarotropicMaterial(1000.0, 5.0),
    ):
        # Very low tensile densities near the EOS lower bound so raw p_mid - 0.5*dp_hydro
        # would fall outside the invertible domain without hydrostatic reference shifting!
        rho_tensile = jnp.full((particles.capacity,), 50.0, dtype=jnp.float64)
        res = fourtakas_hydrostatic_density_diffusion(
            particles,
            rho_tensile,
            material,
            gravity,
            pairs,
            geometry,
            physical,
            kernel,
            h,
            execution,
            delta=0.1,
            precision=precision,
        )
        assert bool(jnp.all(jnp.isfinite(res.rate)))
        volumes = particles.safe_masses / rho_tensile
        rate_scale = max(float(jnp.sum(jnp.abs(volumes * res.rate))), 1.0)
        assert abs(float(jnp.sum(volumes * res.rate))) / rate_scale < 1e-14


@pytest.mark.strict_jax
def test_wcsph_mu_i_law_wall_shear_double_count_guard_and_compile_wall_boundary() -> None:
    kernel = WendlandC2SPHKernel(2)
    h = 0.18
    material = TaitBarotropicMaterial(1000.0, 20.0)
    mu_i = MuILaw(regularization="none")
    mu_i_params = MuIParameters(0.38, 0.64, 0.279, 0.002, 2500.0)

    # Unparameterized MuILaw inside WeaklyCompressibleSPHMethodPlan fails closed.
    with pytest.raises(ValueError, match="mu_i_parameters"):
        WeaklyCompressibleSPHMethodPlan(
            kernel,
            h,
            density=ContinuityDensityPlan(),
            physical_viscosity=HarmonicApparentViscosityPlan(
                mu_i, maximum_viscosity_pa_s=1e4
            ),
        )
    with pytest.raises(ValueError, match="mu_i_parameters"):
        WeaklyCompressibleSPHMethodPlan(
            kernel,
            h,
            density=ContinuityDensityPlan(),
            physical_viscosity=DeviatoricStressDivergencePlan(
                mu_i, maximum_viscosity_pa_s=1e4
            ),
        )

    fluid_pos = jnp.asarray(
        [[1.08, -0.06], [1.08, 0.0], [1.08, 0.06], [1.16, 0.0]],
        dtype=jnp.float64,
    )
    fluid_vel = jnp.asarray(
        [[0.0, 1.2], [0.0, 1.5], [0.0, 1.2], [0.0, 2.0]],
        dtype=jnp.float64,
    )
    fluid_rho = jnp.full((4,), 1010.0, dtype=jnp.float64)
    particles = ParticleSetPlan(
        jnp.arange(4, dtype=jnp.int32),
        jnp.full((4,), 1000.0 * 0.08**2, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    nb_plan = DenseParticleNeighborhoodPlan(6)
    neighborhood = nb_plan.prepare(particles)

    wall_pos = jnp.asarray([[1.0, -0.08], [1.0, 0.0], [1.0, 0.08]], dtype=jnp.float64)
    wall_norm = jnp.broadcast_to(
        jnp.asarray([[1.0, 0.0]], dtype=jnp.float64), wall_pos.shape
    )
    wall_vol = jnp.full((3,), 0.08**2, dtype=jnp.float64)
    wall = _make_wall_particles(wall_pos, wall_norm, wall_vol)
    origin = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    wall_state = WallBoundaryState(
        wall,
        AdamiWallBoundaryPlan(material, slip="no-slip", kinematic_viscosity=0.0),
        torque_reference=origin,
        non_newtonian_wall_shear=True,
    )

    # Both HarmonicApparentViscosityPlan(MuILaw) and DeviatoricStressDivergencePlan(MuILaw)
    # evaluate cleanly including non-Newtonian wall shear when mu_i_parameters is supplied!
    for visc_plan in (
        HarmonicApparentViscosityPlan(mu_i, maximum_viscosity_pa_s=1e4),
        DeviatoricStressDivergencePlan(mu_i, maximum_viscosity_pa_s=1e4),
    ):
        method = WeaklyCompressibleSPHMethodPlan(
            kernel,
            h,
            density=ContinuityDensityPlan(),
            physical_viscosity=visc_plan,
            mu_i_parameters=mu_i_params,
        )
        compiled = compile_weakly_compressible_sph_problem(
            WeaklyCompressibleFluidProblemIR("granular-mu-i", material),
            particles,
            method,
            neighborhood=nb_plan,
            wall_boundary=wall_state,
        )
        assert compiled.dynamics.wall_boundary is wall_state
        state = compiled.initialize_state(fluid_pos, fluid_vel, fluid_rho)
        rate = compiled.dynamics(0.0, state)
        diag = compiled.dynamics.diagnostics(0.0, state)
        assert bool(jnp.all(jnp.isfinite(rate)))
        assert diag.wall_interaction is not None
        assert diag.wall_torque is not None
        assert float(diag.wall_torque) > 0.0

    # Double-counting guard: AdamiWallBoundaryPlan(kinematic_viscosity > 0) + non_newtonian_wall_shear=True
    # with a non-Newtonian physical_viscosity fails closed.
    bad_wall_state = WallBoundaryState(
        wall,
        AdamiWallBoundaryPlan(material, slip="no-slip", kinematic_viscosity=0.05),
        torque_reference=origin,
        non_newtonian_wall_shear=True,
    )
    method_nn = WeaklyCompressibleSPHMethodPlan(
        kernel,
        h,
        density=ContinuityDensityPlan(),
        physical_viscosity=HarmonicApparentViscosityPlan(
            GeneralizedNewtonianLaw("power-law", 1.0, consistency_pa_s_n=2.0)
        ),
    )
    with pytest.raises(ValueError, match="double-count"):
        PreparedWeaklyCompressibleSPHDynamics(
            particles,
            neighborhood,
            method_nn,
            material,
            wall_boundary=bad_wall_state,
        )


@pytest.mark.strict_jax
def test_rotating_wall_normal_in_one_sided_riemann_wall() -> None:
    kernel = WendlandC2SPHKernel(2)
    h = 0.15
    t1 = jnp.asarray(1.0, dtype=jnp.float64)
    # Reference wall at (0, 0) with +y normal rotated by +pi/2 around origin -> normal (-1, 0).
    wall_ref = _make_wall_particles(
        jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 1.0]], dtype=jnp.float64),
        jnp.asarray([0.01], dtype=jnp.float64),
    )
    motion = PrescribedWallMotion.rotating(
        jnp.asarray([0.0, 0.0], dtype=jnp.float64), 0.5 * math.pi
    )
    wall_static_rotated = _make_wall_particles(
        motion.position(t1, wall_ref.positions, None),
        motion.normal(t1, wall_ref.normals, None),
        wall_ref.volumes,
    )
    fluid_x = jnp.asarray([[-0.08, 0.0]], dtype=jnp.float64)
    # Fluid approaching the rotated wall (+x into normal (-1, 0))!
    fluid_v = jnp.asarray([[1.2, 0.3]], dtype=jnp.float64)
    fluid_set = ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([10.0], dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    rel = (
        DenseBipartiteParticleNeighborhoodPlan(1)
        .prepare(
            fluid_set,
            wall_ref.particles,
            target_population_id="f",
            source_population_id="w",
        )
        .build(fluid_x, wall_static_rotated.positions)
    )
    plan = OneSidedRiemannWallPlan(dissipation_limiter=3.0, kinematic_viscosity=0.05)
    # At center (0, 0), wall velocity & acceleration are zero; only the wall normal rotated!
    res_rot = plan.evaluate(
        wall_ref,
        rel,
        fluid_x,
        fluid_v,
        jnp.asarray([1000.0], dtype=jnp.float64),
        jnp.asarray([500.0], dtype=jnp.float64),
        jnp.asarray([30.0], dtype=jnp.float64),
        jnp.asarray([10.0], dtype=jnp.float64),
        kernel,
        h,
        motion=motion,
        time=t1,
    )
    res_expected = plan.evaluate(
        wall_static_rotated,
        rel,
        fluid_x,
        fluid_v,
        jnp.asarray([1000.0], dtype=jnp.float64),
        jnp.asarray([500.0], dtype=jnp.float64),
        jnp.asarray([30.0], dtype=jnp.float64),
        jnp.asarray([10.0], dtype=jnp.float64),
        kernel,
        h,
    )
    np.testing.assert_allclose(
        np.asarray(res_rot.fluid_force), np.asarray(res_expected.fluid_force), rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(res_rot.fluid_density_rate),
        np.asarray(res_expected.fluid_density_rate),
        rtol=1e-12,
    )
