#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Comprehensive verification of Wave 3 multiphysics particle–continuum couplings."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.discretization import LagrangianMarkerSetPlan
from phydrax.discretization.mpm import SpatialMPMDEMCouplingPlan
from phydrax.discretization.particle import (
    AdamiWallBoundaryPlan,
    DenseBipartiteParticleNeighborhoodPlan,
    DenseParticleNeighborhoodPlan,
    HolzapfelOgdenActiveCardiacLaw,
    HourglassMode,
    ImplicitElasticSolverKind,
    InverseCholeskyAnisotropicDiffusionPlan,
    IrvingKirkwoodCoarseGrainingPlan,
    Kee2023ImplicitElasticSPHPlan,
    OneSidedRiemannWallPlan,
    ParticleBox,
    ParticleSetPlan,
    PolydisperseWCSPHPlan,
    quaternion_rotation_matrix,
    ResolvedSPHDEMCouplingPlan,
    ResolvedWallCouplingKind,
    RigidBodyKinematics,
    RigidBodyWallMarkerSet,
    RigidMarkerMapPlan,
    RigidSphereClumpSetPlan,
    RigidSphereSetPlan,
    SemiResolvedSPHDEMCouplingPlan,
    SphereClumpTemplatePlan,
    stable_neohookean_psd_hessian,
    StableNeoHookeanLaw,
    StrangQSSReactionPlan,
    StVenantKirchhoffLaw,
    TotalLagrangianReferenceState,
    TotalLagrangianSPHPlan,
    WendlandC2SPHKernel,
)
from phydrax.equations import InterphaseDragLawPlan, TaitBarotropicMaterial
from phydrax.solver.coupling import (
    ArlequinCouplingMode,
    ArlequinDEMFEMCouplingPlan,
    ArlequinWeightProfile,
    GranularMaserPlan,
    WedgePeriodicBoundaryPlan,
)


pytestmark = pytest.mark.strict_jax


# ---------------------------------------------------------------------------
# 1. Resolved SPH–DEM Coupling (Adami & One-Sided Riemann)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "coupling_kind",
    ["adami", "one-sided-riemann"],
    ids=["adami", "one-sided-riemann"],
)
def test_resolved_sph_dem_submerged_sphere_buoyancy_and_momentum_ledger(
    coupling_kind: ResolvedWallCouplingKind,
) -> None:
    """Submerged rigid disk in hydrostatic SPH fluid conserves linear/angular momentum and matches Archimedes buoyancy."""
    dx = 0.05
    h = 1.3 * dx
    radius = 0.20
    rho0 = 1.0
    c0 = 20.0
    g_val = -9.81
    gravity = jnp.asarray([0.0, g_val], dtype=jnp.float64)
    material = TaitBarotropicMaterial(rho0, c0)
    kernel = WendlandC2SPHKernel(2)

    # Discretize a 2D hydrostatic tank [-0.6, 0.6] x [-0.6, 0.6] excluding the rigid disk at origin.
    axis = np.arange(-0.6, 0.6 + 0.5 * dx, dx, dtype=np.float64)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    pts = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    r_pts = np.sqrt(np.sum(pts * pts, axis=-1))
    fluid_pos = pts[r_pts > radius + 1.0e-12]
    n_fluid = fluid_pos.shape[0]

    # Exact hydrostatic pressure p(y) = p_top + rho0 * (-g) * (y_top - y), plus EOS density.
    y_top = 0.65
    p_fluid = 1.0 + rho0 * (-g_val) * (y_top - fluid_pos[:, 1])
    rho_fluid = np.asarray(material.density_from_pressure(jnp.asarray(p_fluid)))
    c_fluid = np.asarray(material.sound_speed(jnp.asarray(rho_fluid)))
    m_fluid = rho_fluid * (dx * dx)
    v_fluid = np.zeros_like(fluid_pos)

    fluid_particles = ParticleSetPlan(
        np.arange(n_fluid, dtype=np.int64),
        m_fluid,
        ambient_dimension=2,
        name="fluid",
    ).prepare()

    # Rigid sphere (2D disk) at origin with interior volume-filling markers.
    sphere_particles = ParticleSetPlan(
        np.asarray([0], dtype=np.int64),
        np.asarray([rho0 * np.pi * radius**2], dtype=np.float64),
        ambient_dimension=2,
        name="disk",
    ).prepare()
    spheres = RigidSphereSetPlan(
        np.asarray([radius], dtype=np.float64),
        np.asarray([0], dtype=np.int32),
    ).prepare(sphere_particles)
    markers = RigidBodyWallMarkerSet.from_rigid_spheres(spheres, dx, fill_interior=True)
    kinematics = RigidBodyKinematics(
        position=jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
        velocity=jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
        orientation=jnp.asarray([[0.0]], dtype=jnp.float64),
        angular_velocity=jnp.asarray([[0.0]], dtype=jnp.float64),
    )
    world_x, _, _, _ = markers.world_kinematics(kinematics)
    bipartite = DenseBipartiteParticleNeighborhoodPlan(
        n_fluid * markers.marker_count
    ).prepare(
        fluid_particles,
        markers.particles,
        target_population_id="fluid",
        source_population_id="disk-markers",
    )
    rel_state = bipartite.build(fluid_pos, world_x)

    if coupling_kind == "adami":
        plan = ResolvedSPHDEMCouplingPlan(
            coupling_kind="adami",
            adami_plan=AdamiWallBoundaryPlan(material, slip="free-slip"),
        )
    else:
        plan = ResolvedSPHDEMCouplingPlan(
            coupling_kind="one-sided-riemann",
            riemann_plan=OneSidedRiemannWallPlan(dissipation_limiter=3.0),
        )

    res = plan.evaluate(
        markers,
        kinematics,
        rel_state,
        fluid_pos,
        v_fluid,
        rho_fluid,
        p_fluid,
        m_fluid,
        kernel,
        h,
        fluid_sound_speed=c_fluid,
        gravity=gravity,
    )
    assert bool(res.successful)
    # Exact linear and angular action-reaction conservation (< 1e-13).
    assert float(res.ledger.net_force_defect) < 1.0e-13
    assert float(res.ledger.aggregation_torque_defect) < 1.0e-13
    assert float(res.ledger.net_torque_defect) < 1.0e-13

    # Archimedes buoyancy: F_y ≈ +rho0 * (pi * R^2) * |g|, F_x ≈ 0.
    expected_buoyancy = rho0 * np.pi * radius**2 * (-g_val)
    body_force = np.asarray(res.body_load.force[0])
    assert abs(body_force[0]) < 1.0e-2 * expected_buoyancy
    assert abs(body_force[1] - expected_buoyancy) / expected_buoyancy < 0.08


def test_resolved_sph_dem_clump_and_marker_map_angular_conservation() -> None:
    """Clump and RigidMarkerMapPlan marker sets preserve exact linear/angular momentum balance in 3D."""
    kernel = WendlandC2SPHKernel(3)
    h = 0.25
    # 2-sphere dumbbell clump in 3D.
    template = SphereClumpTemplatePlan(
        np.asarray([[-0.15, 0.0, 0.0], [0.15, 0.0, 0.0]], dtype=np.float64),
        np.asarray([0.1, 0.1], dtype=np.float64),
        np.asarray([1.0, 1.0], dtype=np.float64),
        np.asarray([0, 0], dtype=np.int32),
    )
    clump_particles = ParticleSetPlan(
        np.asarray([0], dtype=np.int64),
        np.asarray([2.0], dtype=np.float64),
        ambient_dimension=3,
    ).prepare()
    clumps = RigidSphereClumpSetPlan(
        (template,),
        np.asarray([0], dtype=np.int32),
        np.asarray([0], dtype=np.int32),
    ).prepare(clump_particles)
    clump_markers = RigidBodyWallMarkerSet.from_sphere_clumps(
        clumps, 0.08, fill_interior=False, layers=1
    )

    # Also build from native RigidMarkerMapPlan.
    ref_pts = np.asarray([[0.12, 0.05, -0.02], [-0.11, -0.04, 0.06]], dtype=np.float64)
    normals = ref_pts / np.linalg.norm(ref_pts, axis=-1, keepdims=True)
    marker_disc = LagrangianMarkerSetPlan(
        np.asarray([10, 11], dtype=np.int64),
        ref_pts,
        np.asarray([0.002, 0.002], dtype=np.float64),
    ).prepare()
    marker_map = RigidMarkerMapPlan(
        marker_disc, clumps.bodies, np.asarray([0, 0], dtype=np.int32)
    )
    mapped_markers = RigidBodyWallMarkerSet.from_marker_map(marker_map, normals)

    # Non-symmetric 3D fluid cloud with non-uniform pressures creating a net torque.
    fluid_pos = np.asarray(
        [
            [0.28, 0.12, 0.05],
            [-0.25, -0.14, 0.08],
            [0.05, 0.22, -0.10],
            [-0.10, 0.18, 0.15],
        ],
        dtype=np.float64,
    )
    fluid_vel = np.asarray(
        [
            [0.2, -0.1, 0.05],
            [-0.1, 0.3, -0.05],
            [0.0, -0.2, 0.1],
            [0.1, 0.1, -0.2],
        ],
        dtype=np.float64,
    )
    n_f = fluid_pos.shape[0]
    rho_f = np.full((n_f,), 1000.0, dtype=np.float64)
    p_f = np.asarray([1200.0, 400.0, 900.0, 650.0], dtype=np.float64)
    c_f = np.full((n_f,), 15.0, dtype=np.float64)
    m_f = np.full((n_f,), 0.01, dtype=np.float64)
    fluid_disc = ParticleSetPlan(
        np.arange(n_f, dtype=np.int64), m_f, ambient_dimension=3
    ).prepare()

    q_rot = np.asarray([[np.cos(0.3), 0.0, 0.0, np.sin(0.3)]], dtype=np.float64)
    kin = RigidBodyKinematics(
        position=jnp.asarray([[0.02, -0.01, 0.03]], dtype=jnp.float64),
        velocity=jnp.asarray([[0.05, 0.0, -0.02]], dtype=jnp.float64),
        orientation=jnp.asarray(q_rot, dtype=jnp.float64),
        angular_velocity=jnp.asarray([[0.1, -0.2, 0.4]], dtype=jnp.float64),
    )
    plan = ResolvedSPHDEMCouplingPlan(coupling_kind="one-sided-riemann")

    for marker_set in (clump_markers, mapped_markers):
        world_x, _, _, _ = marker_set.world_kinematics(kin)
        rel = (
            DenseBipartiteParticleNeighborhoodPlan(n_f * marker_set.marker_count)
            .prepare(
                fluid_disc,
                marker_set.particles,
                target_population_id="f",
                source_population_id="m",
            )
            .build(fluid_pos, world_x)
        )
        res = plan.evaluate(
            marker_set,
            kin,
            rel,
            fluid_pos,
            fluid_vel,
            rho_f,
            p_f,
            m_f,
            kernel,
            h,
            fluid_sound_speed=c_f,
        )
        assert bool(res.successful)
        assert float(res.ledger.net_force_defect) < 1.0e-13
        assert float(res.ledger.aggregation_torque_defect) < 1.0e-13
        assert float(res.ledger.net_torque_defect) < 1.0e-13

    with pytest.raises(ValueError):
        ResolvedSPHDEMCouplingPlan(coupling_kind="invalid")  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# 2. Semi-Resolved SPH–DEM Coupling (Crank–Nicolson Drag & Stokes Settling)
# ---------------------------------------------------------------------------


def test_semi_resolved_sph_dem_momentum_conservation_and_stiff_stokes_stability() -> None:
    """Semi-resolved SPH–DEM conserves linear momentum < 1e-13 and stays stable at St = 1e-6."""
    dx = 0.1
    h = 0.25
    kernel = WendlandC2SPHKernel(3)
    axis = np.linspace(-0.3, 0.3, 7, dtype=np.float64)
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    x_f = np.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), axis=-1)
    n_f = x_f.shape[0]
    rho_f = np.full((n_f,), 1000.0, dtype=np.float64)
    m_f = np.full((n_f,), 1000.0 * (dx**3), dtype=np.float64)
    v_f = np.tile(np.asarray([[0.4, -0.2, 0.1]], dtype=np.float64), (n_f, 1))
    g_vec = np.asarray([0.0, 0.0, -9.81], dtype=np.float64)
    p_f = 1000.0 + 1000.0 * (g_vec[2] * x_f[:, 2])

    x_p = np.asarray([[0.0, 0.0, 0.0], [0.05, -0.03, 0.02]], dtype=np.float64)
    v_p = np.asarray([[-0.3, 0.5, -0.4], [0.1, 0.2, 0.3]], dtype=np.float64)
    r_p = np.asarray([1.0e-5, 1.0e-5], dtype=np.float64)
    rho_p = 2500.0
    vol_p = (4.0 / 3.0) * np.pi * (r_p**3)
    m_p = rho_p * vol_p

    # Choose mu and dt so Re < 1 (admissible Stokes regime) and St = tau_p / dt = 1e-6 (ultra-stiff!).
    mu = 0.1
    tau_p = (2.0 * rho_p * (r_p[0] ** 2)) / (9.0 * mu)
    dt_stiff = tau_p * 1.0e6

    fluid_disc = ParticleSetPlan(
        np.arange(n_f, dtype=np.int64), m_f, ambient_dimension=3
    ).prepare()
    grain_disc = ParticleSetPlan(
        np.arange(2, dtype=np.int64), m_p, ambient_dimension=3
    ).prepare()
    rel = (
        DenseBipartiteParticleNeighborhoodPlan(n_f * 2)
        .prepare(
            fluid_disc,
            grain_disc,
            target_population_id="fluid",
            source_population_id="grains",
        )
        .build(x_f, x_p)
    )

    plan = SemiResolvedSPHDEMCouplingPlan(
        InterphaseDragLawPlan("stokes"), theta=1.0, include_pressure_gradient=True
    )
    res = plan.step(
        rel,
        x_f,
        v_f,
        rho_f,
        p_f,
        m_f,
        mu,
        x_p,
        v_p,
        r_p,
        m_p,
        kernel,
        h,
        dt_stiff,
        gravity=g_vec,
    )
    assert bool(res.successful)
    # Exact coupled linear momentum conservation (< 1e-13).
    assert float(res.net_momentum_defect) < 1.0e-13
    # Linear hydrostatic pressure gradient recovered to machine precision.
    assert np.allclose(
        np.asarray(res.interpolated_pressure_gradient),
        np.broadcast_to(1000.0 * g_vec, (2, 3)),
        atol=1.0e-10,
    )
    # Unconditional stability at St = 1e-6: velocities remain finite and relax to local fluid + terminal slip.
    assert np.all(np.isfinite(np.asarray(res.next_grain_velocity)))
    assert np.all(np.isfinite(np.asarray(res.next_fluid_velocity)))
    assert float(np.max(np.abs(np.asarray(res.next_grain_velocity)))) < 2.0


def test_semi_resolved_sph_dem_stokes_terminal_settling_velocity() -> None:
    """Single grain settling in quiescent viscous SPH fluid converges to exact Stokes terminal velocity."""
    h = 0.12
    kernel = WendlandC2SPHKernel(3)
    axis = np.linspace(-0.2, 0.2, 9, dtype=np.float64)
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    x_f = np.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), axis=-1)
    n_f = x_f.shape[0]
    rho_f = np.full((n_f,), 1000.0, dtype=np.float64)
    # Large quiescent fluid reservoir mass per particle so fluid stays essentially stationary.
    m_f = np.full((n_f,), 1.0e3, dtype=np.float64)
    v_f = np.zeros_like(x_f)
    g_val = -9.81
    g_vec = np.asarray([0.0, 0.0, g_val], dtype=np.float64)
    p_f = 5000.0 + 1000.0 * g_val * x_f[:, 2]

    radius = 5.0e-4
    rho_p = 2500.0
    mu = 0.1  # Low Re << 1 (Stokes regime)
    vol_p = (4.0 / 3.0) * np.pi * (radius**3)
    m_p = np.asarray([rho_p * vol_p], dtype=np.float64)
    x_p = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64)
    v_p = jnp.zeros((1, 3), dtype=jnp.float64)
    r_p = np.asarray([radius], dtype=np.float64)

    fluid_disc = ParticleSetPlan(
        np.arange(n_f, dtype=np.int64), m_f, ambient_dimension=3
    ).prepare()
    grain_disc = ParticleSetPlan(
        np.asarray([0], dtype=np.int64), m_p, ambient_dimension=3
    ).prepare()
    rel = (
        DenseBipartiteParticleNeighborhoodPlan(n_f)
        .prepare(
            fluid_disc,
            grain_disc,
            target_population_id="fluid",
            source_population_id="grain",
        )
        .build(x_f, x_p)
    )
    plan = SemiResolvedSPHDEMCouplingPlan(
        InterphaseDragLawPlan("stokes"), theta=0.5, include_pressure_gradient=True
    )
    tau_p = (2.0 * rho_p * radius**2) / (9.0 * mu)
    dt = 0.5 * tau_p
    for _ in range(40):
        res = plan.step(
            rel,
            x_f,
            v_f,
            rho_f,
            p_f,
            m_f,
            mu,
            x_p,
            v_p,
            r_p,
            m_p,
            kernel,
            h,
            dt,
            gravity=g_vec,
        )
        assert bool(res.successful)
        v_p = res.next_grain_velocity

    expected_v_term = (2.0 / 9.0) * (rho_p - 1000.0) * g_val * (radius**2) / mu
    settled_vz = float(v_p[0, 2])
    assert abs(settled_vz - expected_v_term) / abs(expected_v_term) < 1.0e-3


# ---------------------------------------------------------------------------
# 3. Polydisperse Variable-h WCSPH on Hierarchical Cell Lists
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ratio", [2.0, 4.0], ids=["ratio-2x", "ratio-4x"])
def test_polydisperse_wcsph_variable_h_momentum_conservation_and_hgrid(
    ratio: float,
) -> None:
    """Polydisperse WCSPH with 2:1 and 4:1 variable-h on HGrid conserves linear momentum < 1e-13."""
    rho0 = 1.0
    c0 = 10.0
    material = TaitBarotropicMaterial(rho0, c0)
    kernel = WendlandC2SPHKernel(2)
    plan = PolydisperseWCSPHPlan(
        material,
        kernel,
        kinematic_viscosity=1.0e-2,
        artificial_viscosity_alpha=0.1,
    )

    # Left half: fine particles (dx_f); right half: coarse particles (dx_c = ratio * dx_f) in [0, 2] x [0, 2].
    box_len = 2.0
    dx_f = 0.05
    dx_c = ratio * dx_f
    xf = np.arange(0.5 * dx_f, 1.0, dx_f, dtype=np.float64)
    yf = np.arange(0.5 * dx_f, box_len, dx_f, dtype=np.float64)
    gxf, gyf = np.meshgrid(xf, yf, indexing="ij")
    pos_f = np.stack((gxf.reshape(-1), gyf.reshape(-1)), axis=-1)
    h_f = np.full((pos_f.shape[0],), 1.3 * dx_f, dtype=np.float64)
    m_f = np.full((pos_f.shape[0],), rho0 * dx_f * dx_f, dtype=np.float64)

    xc = np.arange(1.0 + 0.5 * dx_c, box_len, dx_c, dtype=np.float64)
    yc = np.arange(0.5 * dx_c, box_len, dx_c, dtype=np.float64)
    gxc, gyc = np.meshgrid(xc, yc, indexing="ij")
    pos_c = np.stack((gxc.reshape(-1), gyc.reshape(-1)), axis=-1)
    h_c = np.full((pos_c.shape[0],), 1.3 * dx_c, dtype=np.float64)
    m_c = np.full((pos_c.shape[0],), rho0 * dx_c * dx_c, dtype=np.float64)

    pos = np.concatenate((pos_f, pos_c), axis=0)
    h_all = np.concatenate((h_f, h_c), axis=0)
    m_all = np.concatenate((m_f, m_c), axis=0)
    n_tot = pos.shape[0]

    # Non-uniform density & velocity perturbation across the resolution interface.
    rng = np.random.default_rng(42)
    rho = rho0 * (
        1.0 + 0.02 * np.sin(np.pi * pos[:, 0]) + 0.01 * np.cos(np.pi * pos[:, 1])
    )
    vel = rng.normal(0.0, 0.5, size=(n_tot, 2))

    box = ParticleBox(
        np.asarray([0.0, 0.0], dtype=np.float64),
        np.asarray([box_len, box_len], dtype=np.float64),
        periodic_axes=(True, True),
    )
    particles = ParticleSetPlan(
        np.arange(n_tot, dtype=np.int64), m_all, ambient_dimension=2
    ).prepare()
    nb_plan, hgrid_opt = plan.build_neighborhood_plan(
        h_all,
        box,
        maximum_particles_per_cell=256,
        maximum_pairs=n_tot * 180,
    )
    assert hgrid_opt.level_count >= 2
    # Upstream _hierarchical_cell_list.py:307 and _pairwise.py:102 use NumPy rank promotion
    # when subtracting/dividing 1D box vectors from (N, dim) coordinates; preserve strict dtype.
    with phx.config.context(
        phx.config.NumericsConfig(dtype_promotion="strict", rank_promotion="allow")
    ):
        nb_state = nb_plan.prepare(particles).build(pos)
        assert bool(nb_state.successful)
        res = plan.evaluate(particles, nb_state, pos, vel, rho, h_all)
    assert bool(res.successful)
    # Exact pairwise linear momentum conservation across variable smoothing lengths (< 1e-13)!
    force_scale = float(jnp.sum(jnp.linalg.norm(res.force, axis=-1)))
    assert float(res.net_force_defect) < 1.0e-13
    assert float(res.net_force_defect) / max(force_scale, 1.0) < 1.0e-14


def test_polydisperse_wcsph_hydrostatic_equilibrium() -> None:
    """2:1 polydisperse hydrostatic column balances grad(p) == rho * g across fine and coarse HGrid regions."""
    rho0 = 1000.0
    c0 = 200.0
    g_val = -9.81
    gravity = jnp.asarray([0.0, g_val], dtype=jnp.float64)
    material = TaitBarotropicMaterial(rho0, c0)
    kernel = WendlandC2SPHKernel(2)
    plan = PolydisperseWCSPHPlan(material, kernel, kinematic_viscosity=0.05)

    # Genuine 2:1 polydisperse layout: fine half x in [0, 1], coarse half x in [1, 2], y in [0, 2].
    dx_f = 0.05
    dx_c = 0.10
    xf = np.arange(0.5 * dx_f, 1.0, dx_f, dtype=np.float64)
    yf = np.arange(0.5 * dx_f, 2.0, dx_f, dtype=np.float64)
    gxf, gyf = np.meshgrid(xf, yf, indexing="ij")
    pos_f = np.stack((gxf.reshape(-1), gyf.reshape(-1)), axis=-1)
    h_f = np.full((pos_f.shape[0],), 1.5 * dx_f, dtype=np.float64)

    xc = np.arange(1.0 + 0.5 * dx_c, 2.0, dx_c, dtype=np.float64)
    yc = np.arange(0.5 * dx_c, 2.0, dx_c, dtype=np.float64)
    gxc, gyc = np.meshgrid(xc, yc, indexing="ij")
    pos_c = np.stack((gxc.reshape(-1), gyc.reshape(-1)), axis=-1)
    h_c = np.full((pos_c.shape[0],), 1.5 * dx_c, dtype=np.float64)

    pos = np.concatenate((pos_f, pos_c), axis=0)
    h = np.concatenate((h_f, h_c), axis=0)
    vol = np.concatenate(
        (
            np.full((pos_f.shape[0],), dx_f * dx_f, dtype=np.float64),
            np.full((pos_c.shape[0],), dx_c * dx_c, dtype=np.float64),
        )
    )
    p_exact = 500.0 + rho0 * (-g_val) * (2.0 - pos[:, 1])
    rho = np.asarray(
        material.density_from_pressure(jnp.asarray(p_exact, dtype=jnp.float64))
    )
    masses = rho * vol
    vel = np.zeros_like(pos)
    n = pos.shape[0]

    box = ParticleBox(
        np.asarray([0.0, 0.0], dtype=np.float64),
        np.asarray([2.0, 2.0], dtype=np.float64),
        periodic_axes=(True, False),
    )
    particles = ParticleSetPlan(
        np.arange(n, dtype=np.int64), masses, ambient_dimension=2
    ).prepare()
    nb_plan, hgrid_opt = plan.build_neighborhood_plan(
        h, box, maximum_particles_per_cell=256, maximum_pairs=n * 180
    )
    assert hgrid_opt.level_count >= 2
    assert float(np.max(h) / np.min(h)) == pytest.approx(2.0, rel=1.0e-12)
    # Upstream _hierarchical_cell_list.py:307 and _pairwise.py:102 use rank promotion on 1D box vectors.
    with phx.config.context(
        phx.config.NumericsConfig(dtype_promotion="strict", rank_promotion="allow")
    ):
        nb_state = nb_plan.prepare(particles).build(pos)
        assert bool(nb_state.successful)
        res = plan.evaluate(particles, nb_state, pos, vel, rho, h, gravity=gravity)
    assert bool(res.successful)

    acc = np.asarray(res.acceleration)
    pforce = np.asarray(res.pressure_force)
    fine_int = (
        (pos[:, 0] > 0.35) & (pos[:, 0] < 0.65) & (pos[:, 1] > 0.45) & (pos[:, 1] < 1.55)
    )
    coarse_int = (
        (pos[:, 0] > 1.35) & (pos[:, 0] < 1.65) & (pos[:, 1] > 0.45) & (pos[:, 1] < 1.55)
    )
    all_int = (pos[:, 1] > 0.45) & (pos[:, 1] < 1.55)
    # Non-trivial upward hydrostatic pressure gradient balances downward gravity in BOTH fine and coarse regions.
    assert float(np.max(np.abs(acc[fine_int]))) / abs(g_val) < 1.0e-2
    assert float(np.max(np.abs(acc[coarse_int]))) / abs(g_val) < 1.0e-2
    assert (
        abs(float(np.sum(pforce[all_int, 1] + masses[all_int] * g_val)))
        / float(np.sum(masses[all_int] * abs(g_val)))
        < 1.0e-2
    )
    force_scale = float(jnp.sum(jnp.linalg.norm(res.pressure_force, axis=-1)))
    assert force_scale > 1.0e3
    assert float(res.net_force_defect) / force_scale < 1.0e-14
    assert float(jnp.max(jnp.abs(res.density_rate))) < 1.0e-14


# ---------------------------------------------------------------------------
# 4. Spatial MPM–DEM Two-Way Frictional Coupling & Subcycling
# ---------------------------------------------------------------------------


def test_spatial_mpm_dem_conservation_friction_history_and_subcycling() -> None:
    """MPM block impacting moving DEM sphere preserves linear/angular momentum < 1e-13 and tangential spring history."""
    bounds = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    grid_plan = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformAxisSpec(10, periodic=False, endpoint=True),
            phx.discretization.UniformAxisSpec(10, periodic=False, endpoint=True),
        ),
        axis_names=("x", "y"),
    )
    grid = grid_plan.prepare(bounds)

    # 4 MPM material points forming a small block around (0.45, 0.50).
    mp_pos = jnp.asarray(
        [[0.44, 0.48], [0.46, 0.48], [0.44, 0.52], [0.46, 0.52]],
        dtype=jnp.float64,
    )
    mp_vel = jnp.asarray(
        [[1.0, 0.6], [1.0, 0.6], [1.0, 0.6], [1.0, 0.6]],
        dtype=jnp.float64,
    )
    mp_particles = ParticleSetPlan(
        jnp.arange(4, dtype=jnp.int64),
        jnp.full((4,), 0.25, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=phx.discretization.TensorBSplineSplatAssignment(2)
    ).prepare(mp_particles)

    # 1 DEM rigid sphere overlapping the right face of the MPM block.
    dem_particles = ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1.5], dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    spheres = RigidSphereSetPlan(
        jnp.asarray([0.08], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
    ).prepare(dem_particles)
    dem_kin = spheres.kinematics(
        jnp.asarray([[0.55, 0.50]], dtype=jnp.float64),
        jnp.asarray([[-0.5, -0.2]], dtype=jnp.float64),
        jnp.asarray([[0.3]], dtype=jnp.float64),
    )

    plan = SpatialMPMDEMCouplingPlan(
        splat,
        spheres,
        0.025,
        normal_stiffness=1.0e4,
        normal_damping=5.0,
        tangential_stiffness=5.0e3,
        tangential_damping=1.0,
        friction_coefficient=0.4,
        verlet_skin=0.05,
        maximum_contact_pairs=16,
        dem_substeps=5,
    )
    hist0 = plan.initialize_history()
    ev1 = plan.evaluate(mp_pos, mp_vel, dem_kin, hist0, 1.0e-4)
    assert bool(ev1.successful)
    assert int(jnp.sum(ev1.pair_active)) >= 2
    # Exact coupled linear, angular, and grid-scatter momentum balance!
    assert float(ev1.net_force_defect) < 1.0e-13
    assert float(ev1.net_torque_defect) < 1.0e-13
    assert float(jnp.linalg.norm(ev1.grid_scatter_residual)) < 1.0e-13

    # Step 2 with persisted tangential history: tangential spring grows monotonically while sticking.
    ev2 = plan.evaluate(mp_pos, mp_vel, dem_kin, ev1.next_history, 1.0e-4)
    xi1 = float(jnp.linalg.norm(ev1.next_history.tangential_displacement))
    xi2 = float(jnp.linalg.norm(ev2.next_history.tangential_displacement))
    assert xi1 > 0.0
    assert xi2 > xi1

    # Large tangential slip triggers Coulomb friction cone cap |F_t| <= mu * |F_n|.
    ev_slide = plan.evaluate(mp_pos, mp_vel, dem_kin, ev2.next_history, 0.05)
    assert bool(jnp.any(ev_slide.pair_sliding))
    fn_mag = jnp.linalg.norm(ev_slide.pair_normal_force, axis=-1)
    ft_mag = jnp.linalg.norm(ev_slide.pair_tangential_force, axis=-1)
    assert bool(jnp.all(ft_mag <= plan.friction_coefficient * fn_mag + 1.0e-11))

    # Subcycled step via lax.fori_loop preserves coupled linear & angular momentum < 1e-13!
    sub = plan.step_subcycled(mp_pos, mp_vel, dem_kin, hist0, 5.0e-4, dem_substeps=5)
    assert bool(sub.successful)
    assert float(sub.linear_momentum_defect) < 1.0e-13
    assert float(sub.angular_momentum_defect) < 1.0e-13
    assert float(sub.grid_scatter_defect) < 1.0e-13
    # DEM sphere recoiled in +x and gained angular velocity from eccentric tangential friction.
    assert float(sub.next_dem_kinematics.velocity[0, 0]) > float(dem_kin.velocity[0, 0])


# ---------------------------------------------------------------------------
# 5. Total-Lagrangian Solid SPH, Kee2023 Implicit Elastic, Cardiac, Anisotropic Diffusion & QSS
# ---------------------------------------------------------------------------


def _build_irregular_block_reference(
    dim: int,
    *,
    jitter: float = 0.08,
) -> tuple[
    TotalLagrangianSPHPlan,
    phx.discretization.ParticleDiscretization,
    Array,
    Array,
    TotalLagrangianReferenceState,
]:
    dx = 0.25
    h = 1.6 * dx
    n_side = 4 if dim == 2 else 3
    axes = [np.arange(n_side, dtype=np.float64) * dx for _ in range(dim)]
    grid = np.meshgrid(*axes, indexing="ij")
    x0 = np.stack([arr.reshape(-1) for arr in grid], axis=-1)
    rng = np.random.default_rng(7)
    x0 = x0 + jitter * dx * rng.uniform(-1.0, 1.0, size=x0.shape)
    n = x0.shape[0]
    vol0 = np.full((n,), dx**dim, dtype=np.float64)
    masses = np.full((n,), 1000.0 * (dx**dim), dtype=np.float64)
    particles = ParticleSetPlan(
        np.arange(n, dtype=np.int64), masses, ambient_dimension=dim
    ).prepare()
    nb = DenseParticleNeighborhoodPlan(n * (n - 1) // 2).prepare(particles).build(x0)
    kernel = WendlandC2SPHKernel(dim)
    law = StableNeoHookeanLaw(mu=1.0e3, lam=2.0e3)
    plan = TotalLagrangianSPHPlan(law, kernel, hourglass_mode="both")
    ref = plan.prepare_reference(particles, x0, vol0, nb.pair_relation, h)
    return plan, particles, jnp.asarray(x0), jnp.asarray(vol0), ref


@pytest.mark.parametrize(
    "hg_mode",
    ["none", "pullback", "ganzenmuller", "both"],
    ids=["none", "pullback", "ganzenmuller", "both"],
)
def test_total_lagrangian_sph_affine_patch_test_and_variational_consistency(
    hg_mode: HourglassMode,
) -> None:
    """Affine patch test recovers exact F on irregular particles with zero hourglass force and exact force balance."""
    base_plan, _, x0, _, ref = _build_irregular_block_reference(2, jitter=0.12)
    plan = TotalLagrangianSPHPlan(
        StVenantKirchhoffLaw(mu=500.0, lam=1200.0),
        base_plan.kernel,
        hourglass_mode=hg_mode,
        pullback_hourglass_coeff=0.1,
        ganzenmuller_hourglass_coeff=0.1,
    )
    # Arbitrary non-trivial affine deformation x = F_exact X + c.
    f_exact = jnp.asarray([[1.15, -0.08], [0.12, 0.92]], dtype=jnp.float64)
    shift = jnp.asarray([0.3, -0.2], dtype=jnp.float64)
    x_affine = x0 @ f_exact.T + shift[None, :]

    res = plan.evaluate(ref, x_affine)
    assert bool(res.successful)
    # Exact linear deformation gradient recovery on arbitrary irregular particle layout!
    assert (
        float(jnp.max(jnp.abs(res.deformation_gradient - f_exact[None, :, :]))) < 1.0e-12
    )
    # Hourglass force is strictly zero on ALL affine deformations!
    assert float(jnp.max(jnp.abs(res.hourglass_force))) < 1.0e-13
    # Pairwise internal force conservation sum F == 0 to machine precision!
    assert float(res.net_force_defect) < 1.0e-13

    # Variational consistency: elastic_force == -grad_x(strain_energy).
    def energy_fn(x: Array) -> Array:
        return plan.evaluate(ref, x).strain_energy

    grad_u = jax.grad(energy_fn)(x_affine)
    assert float(jnp.max(jnp.abs(res.elastic_force + grad_u))) < 1.0e-11

    # Non-affine perturbation triggers nonzero restoring hourglass force when enabled.
    if hg_mode != "none":
        x_pert = x_affine.at[5].add(jnp.asarray([0.02, -0.015], dtype=jnp.float64))
        res_pert = plan.evaluate(ref, x_pert)
        assert float(jnp.max(jnp.abs(res_pert.hourglass_force))) > 1.0e-4
        assert float(res_pert.net_force_defect) < 1.0e-13


@pytest.mark.parametrize("dim", [2, 3], ids=["2d", "3d"])
def test_stable_neohookean_analytic_psd_hessian_convex_and_inverted(dim: int) -> None:
    """Analytic Smith2018 Hessian matches jax.hessian exactly and clamps negative modes on inverted F."""
    mu = 120.0
    lam = 350.0
    law = StableNeoHookeanLaw(mu, lam)

    def psi_flat(f_flat: Array) -> Array:
        return law.energy_density(f_flat.reshape((dim, dim)))

    # 1. Convex/well-conditioned state: exact Hessian is already PSD so projected == exact == jax.hessian.
    if dim == 2:
        f_convex = jnp.asarray([[1.15, 0.08], [-0.04, 1.05]], dtype=jnp.float64)
        f_inverted = jnp.asarray([[1.2, 0.1], [0.05, -0.7]], dtype=jnp.float64)
    else:
        f_convex = jnp.asarray(
            [[1.12, 0.05, -0.03], [-0.02, 1.08, 0.06], [0.04, -0.05, 1.15]],
            dtype=jnp.float64,
        )
        f_inverted = jnp.asarray(
            [[1.25, 0.08, -0.04], [0.03, 0.85, 0.05], [-0.02, 0.04, -0.65]],
            dtype=jnp.float64,
        )

    n2 = dim * dim
    h_ad_conv = jax.hessian(psi_flat)(f_convex.reshape((n2,)))
    h_exact_conv = stable_neohookean_psd_hessian(
        f_convex, mu, lam, project_psd=False
    ).reshape((n2, n2))
    h_psd_conv = stable_neohookean_psd_hessian(
        f_convex, mu, lam, project_psd=True
    ).reshape((n2, n2))
    assert float(jnp.max(jnp.abs(h_exact_conv - h_ad_conv))) < 1.0e-10
    assert float(jnp.max(jnp.abs(h_psd_conv - h_ad_conv))) < 1.0e-10

    # 2. Severely inverted state (det F < 0): exact matches AD, PSD projection has min_eig >= 0!
    h_ad_inv = jax.hessian(psi_flat)(f_inverted.reshape((n2,)))
    h_exact_inv = stable_neohookean_psd_hessian(
        f_inverted, mu, lam, project_psd=False
    ).reshape((n2, n2))
    h_psd_inv = stable_neohookean_psd_hessian(
        f_inverted, mu, lam, project_psd=True
    ).reshape((n2, n2))
    assert float(jnp.max(jnp.abs(h_exact_inv - h_ad_inv))) < 1.0e-10
    eigs_raw = np.linalg.eigvalsh(np.asarray(h_exact_inv))
    eigs_psd = np.linalg.eigvalsh(np.asarray(h_psd_inv))
    assert float(np.min(eigs_raw)) < -1.0  # Truly indefinite before projection!
    assert float(np.min(eigs_psd)) >= -1.0e-12  # Strictly PSD after projection!


@pytest.mark.parametrize(
    "solver_kind",
    ["newton-pcg", "newton-cholesky"],
    ids=["newton-pcg", "newton-cholesky"],
)
def test_kee2023_implicit_elastic_sph_convergence_and_ift_grad(
    solver_kind: ImplicitElasticSolverKind,
) -> None:
    """Kee2023 Projected Newton-PCG & Cholesky converge to equilibrium and match FD via IFT custom_vjp."""
    _, _, x0, _, ref = _build_irregular_block_reference(2, jitter=0.02)
    fixed = x0[:, 0] < 0.05  # Clamp left edge of block.
    ext_force = jnp.zeros_like(x0)
    right_edge = x0[:, 0] > 0.70
    ext_force = jnp.where(
        right_edge[:, None],
        jnp.asarray([[12.0, -4.0]], dtype=jnp.float64),
        ext_force,
    )
    v0 = jnp.zeros_like(x0)
    mu = jnp.asarray(250.0, dtype=jnp.float64)
    lam = jnp.asarray(600.0, dtype=jnp.float64)
    dt = jnp.asarray(0.05, dtype=jnp.float64)

    solver = Kee2023ImplicitElasticSPHPlan(
        solver_kind=solver_kind,
        max_newton_iterations=25,
        newton_tolerance=1.0e-10,
        max_pcg_iterations=150,
        pcg_tolerance=1.0e-11,
    )
    res = solver.step(
        ref,
        x0,
        v0,
        mu,
        lam,
        dt,
        external_force=ext_force,
        fixed_mask=fixed,
    )
    assert bool(res.converged)
    assert bool(res.successful)
    assert float(res.residual_norm) < 1.0e-9

    # Verify exact IFT custom_vjp gradient wrt mu and lam against central finite differences!
    def loss_fn(mu_val: Array, lam_val: Array) -> Array:
        out = solver.step(
            ref,
            x0,
            v0,
            mu_val,
            lam_val,
            dt,
            external_force=ext_force,
            fixed_mask=fixed,
        )
        disp = out.positions - x0
        return 0.5 * jnp.sum(disp * disp)

    g_mu, g_lam = jax.grad(loss_fn, argnums=(0, 1))(mu, lam)
    eps = 1.0e-3
    fd_mu = (loss_fn(mu + eps, lam) - loss_fn(mu - eps, lam)) / (2.0 * eps)
    fd_lam = (loss_fn(mu, lam + eps) - loss_fn(mu, lam - eps)) / (2.0 * eps)
    assert abs(float(g_mu) - float(fd_mu)) / max(abs(float(fd_mu)), 1.0e-12) < 1.0e-5
    assert abs(float(g_lam) - float(fd_lam)) / max(abs(float(fd_lam)), 1.0e-12) < 1.0e-5


def test_holzapfel_ogden_active_cardiac_law_contraction() -> None:
    """Holzapfel–Ogden cardiac law has stress-free rest state, orthotropic stiffening, and active fiber tension."""
    law = HolzapfelOgdenActiveCardiacLaw(
        fiber_direction=np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
        sheet_direction=np.asarray([0.0, 1.0, 0.0], dtype=np.float64),
        active_tension=0.0,
    )
    eye = jnp.eye(3, dtype=jnp.float64)
    p_rest = law.first_piola(eye)
    assert float(jnp.max(jnp.abs(p_rest))) < 1.0e-14

    # Active tension T_a produces purely fiber-directed tensile stress P = T_a (f otimes f).
    ta = 25.0
    p_active = law.first_piola(eye, active_tension=ta)
    expected_active = jnp.diag(jnp.asarray([ta, 0.0, 0.0], dtype=jnp.float64))
    assert float(jnp.max(jnp.abs(p_active - expected_active))) < 1.0e-13

    # Orthotropic fiber vs sheet stiffening under equal isochoric 10% stretch (J == 1).
    s_lat = 1.0 / np.sqrt(1.1)
    f_stretch_fiber = jnp.diag(jnp.asarray([1.1, s_lat, s_lat], dtype=jnp.float64))
    f_stretch_sheet = jnp.diag(jnp.asarray([s_lat, 1.1, s_lat], dtype=jnp.float64))
    assert float(law.first_piola(f_stretch_fiber)[0, 0]) > 5.0 * float(
        law.first_piola(f_stretch_sheet)[1, 1]
    )

    # First Piola matches exact AD derivative dPsi/dF.
    f_gen = jnp.asarray(
        [[1.08, 0.03, 0.01], [0.02, 1.04, -0.02], [-0.01, 0.02, 0.96]],
        dtype=jnp.float64,
    )
    p_ad = jax.grad(lambda f_m: law.energy_density(f_m, active_tension=12.0))(f_gen)
    p_analytic = law.first_piola(f_gen, active_tension=12.0)
    assert float(jnp.max(jnp.abs(p_analytic - p_ad))) < 1.0e-11


def test_inverse_cholesky_anisotropic_diffusion_positivity_at_50x_anisotropy() -> None:
    """Inverse-Cholesky anisotropic diffusion preserves strict positivity and conservation at 50:1 anisotropy."""
    dx = 0.1
    h = 1.5 * dx
    axis = np.arange(-0.5, 0.5 + 0.5 * dx, dx, dtype=np.float64)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    pos = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    n = pos.shape[0]
    vol = np.full((n,), dx * dx, dtype=np.float64)
    particles = ParticleSetPlan(
        np.arange(n, dtype=np.int64), vol, ambient_dimension=2
    ).prepare()
    nb = DenseParticleNeighborhoodPlan(n * (n - 1) // 2).prepare(particles).build(pos)

    # Rotated 50:1 anisotropic cardiac fiber conductivity tensor D = R diag(50, 1) R^T.
    theta = np.pi / 6.0
    rot = np.asarray(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    d_tensor = rot @ np.diag([50.0, 1.0]) @ rot.T

    plan = InverseCholeskyAnisotropicDiffusionPlan(WendlandC2SPHKernel(2))
    # Sharp non-negative impulse at center particle (zero everywhere else!).
    center_idx = int(np.argmin(np.sum(pos * pos, axis=-1)))
    u = jnp.zeros((n,), dtype=jnp.float64).at[center_idx].set(1.0)
    u0_total = float(jnp.sum(jnp.asarray(vol) * u))

    ev0 = plan.evaluate(u, pos, vol, d_tensor, nb.pair_relation, h)
    assert bool(ev0.successful)
    assert float(ev0.total_conservation_defect) < 1.0e-13
    assert bool(jnp.all(ev0.pair_conductance >= 0.0))

    dt = 0.5 * float(ev0.maximum_stable_dt)
    for _ in range(15):
        u, step_res = plan.step_explicit(u, pos, vol, d_tensor, nb.pair_relation, h, dt)
        assert bool(step_res.successful)
        # Strict discrete maximum principle: ZERO negative undershoot!
        assert float(jnp.min(u)) >= 0.0
        assert float(jnp.max(u)) <= 1.0 + 1.0e-15

    assert abs(float(jnp.sum(jnp.asarray(vol) * u)) - u0_total) < 1.0e-13
    # Verify anisotropic spreading: variance along fiber axis >> variance transverse to fiber axis.
    fiber = rot[:, 0]
    trans = rot[:, 1]
    u_host = np.asarray(u)
    w_norm = u_host / np.sum(u_host)
    var_fiber = float(np.sum(w_norm * ((pos @ fiber) ** 2)))
    var_trans = float(np.sum(w_norm * ((pos @ trans) ** 2)))
    assert var_fiber > 3.0 * var_trans


def test_strang_qss_reaction_unconditional_positivity_at_100x_stiffness() -> None:
    """Strang-QSS reaction integrator remains strictly positive and exact at dt = 100 * tau."""
    plan = StrangQSSReactionPlan(order=2)
    tau = 1.0e-3
    destruction = 1.0 / tau
    u_inf = 0.25
    production = u_inf * destruction
    u0 = jnp.asarray([1.0, 0.0, 5.0, 1.0e-8], dtype=jnp.float64)
    dt = 100.0 * tau

    u_next = plan.step_reaction(u0, production, destruction, dt)
    expected = u_inf + (u0 - u_inf) * jnp.exp(-dt / tau)
    assert bool(jnp.all(u_next > 0.0))
    assert float(jnp.max(jnp.abs(u_next - expected))) < 1.0e-14

    # Nonlinear stiff state-dependent reaction + Strang splitting remains strictly positive.
    u_strang = plan.step_strang(
        u0,
        lambda state, _dt: 0.9 * state + 0.1 * jnp.mean(state),
        lambda state: 0.2 * destruction * (1.0 + 0.1 * state),
        lambda state: destruction * (1.0 + state),
        dt,
    )
    assert bool(jnp.all(jnp.isfinite(u_strang)))
    assert bool(jnp.all(u_strang > 0.0))


# ---------------------------------------------------------------------------
# 6. Arlequin DEM–FEM Coupling, Granular Maser & Wedge Periodic Boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "profile",
    ["linear", "cubic-hermite"],
    ids=["linear", "cubic-hermite"],
)
def test_arlequin_energy_partition_and_coarse_grained_projection(
    profile: ArlequinWeightProfile,
) -> None:
    """Arlequin partition-of-unity satisfies w_fem + w_dem == 1 and MLS coarse-graining reproduces linear fields."""
    plan = ArlequinDEMFEMCouplingPlan(0.3, 0.7, weight_profile=profile)
    x = jnp.linspace(0.0, 1.0, 41, dtype=jnp.float64)
    w_fem, w_dem = plan.evaluate_weights(x)
    assert float(jnp.max(jnp.abs(w_fem + w_dem - 1.0))) < 1.0e-15
    assert float(w_fem[0]) == 1.0 and float(w_dem[0]) == 0.0
    assert float(w_fem[-1]) == 0.0 and float(w_dem[-1]) == 1.0

    # Verify linear-reproducing Irving–Kirkwood coarse-graining projection Pi in 2D.
    cg = IrvingKirkwoodCoarseGrainingPlan(0.35, kernel="lucy", ambient_dimension=2)
    dem_x = np.stack(
        [
            arr.reshape(-1)
            for arr in np.meshgrid(
                np.linspace(0.0, 1.0, 7), np.linspace(0.0, 1.0, 7), indexing="ij"
            )
        ],
        axis=-1,
    )
    fem_nodes = np.asarray([[0.35, 0.42], [0.55, 0.61], [0.48, 0.33]], dtype=np.float64)
    pi_op = plan.build_coarse_grained_projection(
        fem_nodes, dem_x, coarse_graining=cg, linear_reproduction=True
    )
    assert float(jnp.max(jnp.abs(jnp.sum(pi_op, axis=1) - 1.0))) < 1.0e-13
    assert (
        float(jnp.max(jnp.abs(pi_op @ jnp.asarray(dem_x) - jnp.asarray(fem_nodes))))
        < 1.0e-13
    )


@pytest.mark.parametrize("mode", ["lagrange", "penalty"], ids=["lagrange", "penalty"])
def test_arlequin_dem_fem_constant_stress_patch_test(mode: ArlequinCouplingMode) -> None:
    """Arlequin FEM–overlap–DEM bar passes the constant-stress patch test with zero ghost-force distortion."""
    # 1D bar [0, 1]: FEM spans [0, 0.7] (7 elements of dx=0.1), DEM spans [0.3, 1.0] (14 bonds of dx=0.05).
    # Overlap region is [0.3, 0.7].
    ea = 100.0
    sigma0 = 5.0
    u_exact_fn = lambda x: (sigma0 / ea) * x

    plan = ArlequinDEMFEMCouplingPlan(
        0.3,
        0.7,
        coupling_mode=mode,
        weight_profile="cubic-hermite",
        penalty_stiffness=1.0e9,
    )

    x_fem = np.linspace(0.0, 0.7, 8, dtype=np.float64)
    n_fem = x_fem.size
    k_fem = np.zeros((n_fem, n_fem), dtype=np.float64)
    # Use constant element weight w_fem_e on each FEM element e = [x_e, x_{e+1}],
    # and EXACT complement w_dem_c = 1 - w_fem_e on the two DEM sub-bonds inside element e!
    elem_w_fem = np.asarray(plan.evaluate_weights(0.5 * (x_fem[:-1] + x_fem[1:]))[0])
    for e in range(n_fem - 1):
        le = x_fem[e + 1] - x_fem[e]
        ke = elem_w_fem[e] * (ea / le)
        k_fem[e, e] += ke
        k_fem[e + 1, e + 1] += ke
        k_fem[e, e + 1] -= ke
        k_fem[e + 1, e] -= ke

    x_dem = np.linspace(0.3, 1.0, 15, dtype=np.float64)
    n_dem = x_dem.size
    k_dem = np.zeros((n_dem, n_dem), dtype=np.float64)
    for b in range(n_dem - 1):
        lb = x_dem[b + 1] - x_dem[b]
        mid = 0.5 * (x_dem[b] + x_dem[b + 1])
        if mid < 0.7:
            elem_idx = int(np.floor(mid / 0.1))
            w_dem_b = 1.0 - elem_w_fem[elem_idx]
        else:
            w_dem_b = 1.0
        kb = w_dem_b * (ea / lb)
        k_dem[b, b] += kb
        k_dem[b + 1, b + 1] += kb
        k_dem[b, b + 1] -= kb
        k_dem[b + 1, b] -= kb

    # External axial traction +sigma0 applied at right end of DEM domain; left end of FEM clamped u(0)=0.
    f_fem = np.zeros((n_fem,), dtype=np.float64)
    f_dem = np.zeros((n_dem,), dtype=np.float64)
    f_dem[-1] = sigma0

    # Linear FEM shape interpolation matrix N evaluated at every overlap DEM particle x_dem in [0.3, 0.7].
    ov_dem_indices = np.flatnonzero(x_dem <= 0.7 + 1.0e-12)
    n_mat = np.zeros((ov_dem_indices.size, n_fem), dtype=np.float64)
    c_dem_direct = np.zeros((ov_dem_indices.size, n_dem), dtype=np.float64)
    for row, d_idx in enumerate(ov_dem_indices):
        xd = x_dem[d_idx]
        e = min(int(np.floor(xd / 0.1)), n_fem - 2)
        xi = (xd - x_fem[e]) / (x_fem[e + 1] - x_fem[e])
        n_mat[row, e] = 1.0 - xi
        n_mat[row, e + 1] = xi
        c_dem_direct[row, d_idx] = 1.0

    res = plan.solve_coupled_equilibrium(
        k_fem,
        k_dem,
        f_fem,
        f_dem,
        n_mat,
        c_dem_direct,
        dirichlet_fem_indices=np.asarray([0], dtype=np.int32),
        dirichlet_fem_values=np.asarray([0.0], dtype=np.float64),
    )
    assert bool(res.successful)
    u_fem_exact = u_exact_fn(x_fem)
    u_dem_exact = u_exact_fn(x_dem)
    tol = 1.0e-12 if mode == "lagrange" else 1.0e-6
    assert float(jnp.max(jnp.abs(res.u_fem - u_fem_exact))) < tol
    assert float(jnp.max(jnp.abs(res.u_dem - u_dem_exact))) < tol
    assert float(res.compatibility_defect) < tol
    # Total strain energy matches continuum exact 0.5 * sigma0^2 * L / EA!
    exact_energy = 0.5 * (sigma0**2) * 1.0 / ea
    energy_tol = 1.0e-11 if mode == "lagrange" else 1.0e-5
    assert abs(float(res.total_energy) - exact_energy) < energy_tol


def test_granular_maser_steady_injection_and_generator_isolation() -> None:
    """GranularMaserPlan clones crossings into fixed-capacity pool without disturbing the periodic generator."""
    plan = GranularMaserPlan(0.0, 1.0, pool_capacity=12, flow_axis=0, ambient_dimension=3)
    gen_x0 = jnp.asarray(
        [[0.2, 0.1, 0.0], [0.55, -0.1, 0.2], [0.85, 0.0, -0.1]], dtype=jnp.float64
    )
    gen_v0 = jnp.asarray(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64
    )
    gen_r = jnp.asarray([0.05, 0.04, 0.06], dtype=jnp.float64)
    gen_m = jnp.asarray([1.0, 0.8, 1.2], dtype=jnp.float64)
    state = plan.initialize(gen_x0, gen_v0, gen_r, gen_m)

    step_fn = jax.jit(plan.step)
    dt = 0.2
    # Run 6 steps: total distance 1.2 > L_gen = 1.0, so every generator particle crosses at least once!
    for _ in range(6):
        next_gen_x = state.generator_positions + dt * state.generator_velocities
        next_pool_x = state.pool_positions + jnp.where(
            state.pool_active[:, None], dt * state.pool_velocities, 0.0
        )
        state = step_fn(
            state,
            next_gen_x,
            state.generator_velocities,
            next_pool_positions=next_pool_x,
            next_pool_velocities=state.pool_velocities,
        )
    assert not bool(state.pool_overflow)
    assert int(state.dropped_count) == 0
    assert int(state.total_injected_count) == 4
    assert int(jnp.sum(state.pool_active)) == 4
    # Periodic generator matches exact analytically wrapped coordinates (zero feedback from downstream pool!).
    expected_gen_x = jnp.mod(gen_x0[:, 0] + 6.0 * dt * gen_v0[:, 0], 1.0)
    assert (
        float(jnp.max(jnp.abs(state.generator_positions[:, 0] - expected_gen_x)))
        < 1.0e-14
    )
    # All active downstream pool particles lie strictly downstream of x_maser = 1.0!
    active_pool_x = state.pool_positions[state.pool_active, 0]
    assert bool(jnp.all(active_pool_x >= 1.0))

    # Overflow check when pool capacity is exhausted fails closed via pool_overflow & dropped_count.
    tiny_plan = GranularMaserPlan(
        0.0, 1.0, pool_capacity=1, flow_axis=0, ambient_dimension=3
    )
    tiny_state = tiny_plan.initialize(gen_x0, gen_v0, gen_r, gen_m)
    tiny_state = tiny_plan.step(
        tiny_state, gen_x0 + jnp.asarray([[0.9, 0.0, 0.0]]), gen_v0
    )
    assert bool(tiny_state.pool_overflow)
    assert int(tiny_state.dropped_count) == 2


def test_wedge_periodic_boundary_exact_rotation_invariance() -> None:
    """WedgePeriodicBoundaryPlan preserves norms, R(-theta) R(+theta) == I, and quaternion frame covariance."""
    theta_sector = np.pi / 3.0  # 60-degree azimuthal wedge
    plan = WedgePeriodicBoundaryPlan(
        theta_sector, theta_min=0.0, ambient_dimension=3, symmetry_axis=2
    )

    # Exact orthogonality and inverse R(-theta) R(+theta) == I.
    r_plus = plan.rotation_matrix(theta_sector)
    r_minus = plan.rotation_matrix(-theta_sector)
    assert (
        float(jnp.max(jnp.abs(r_minus @ r_plus - jnp.eye(3, dtype=jnp.float64))))
        < 1.0e-14
    )
    assert (
        float(jnp.max(jnp.abs(r_plus.T @ r_plus - jnp.eye(3, dtype=jnp.float64))))
        < 1.0e-14
    )

    # Particles outside [0, pi/3): one above (+75 deg), one below (-20 deg), one inside (+30 deg).
    angles = np.asarray([np.deg2rad(75.0), np.deg2rad(-20.0), np.deg2rad(30.0)])
    radii = np.asarray([1.2, 0.8, 1.5])
    pos = jnp.asarray(
        np.stack(
            (
                radii * np.cos(angles),
                radii * np.sin(angles),
                np.asarray([0.1, -0.3, 0.5]),
            ),
            axis=-1,
        ),
        dtype=jnp.float64,
    )
    vel = jnp.asarray(
        [[0.4, -0.2, 0.7], [-0.3, 0.5, -0.1], [0.2, 0.1, 0.0]], dtype=jnp.float64
    )
    omega = jnp.asarray(
        [[0.1, 0.2, -0.3], [-0.4, 0.1, 0.5], [0.0, -0.2, 0.3]], dtype=jnp.float64
    )
    raw_q = jnp.asarray(
        [[1.0, 0.2, -0.1, 0.3], [0.8, -0.3, 0.4, 0.1], [0.9, 0.1, 0.2, -0.2]],
        dtype=jnp.float64,
    )
    orient = raw_q / jnp.linalg.norm(raw_q, axis=-1, keepdims=True)

    wrapped = plan.wrap(pos, vel, angular_velocities=omega, orientations=orient)
    # All wrapped positions land strictly inside [0, theta_sector).
    wrapped_theta = jnp.arctan2(wrapped.positions[:, 1], wrapped.positions[:, 0])
    assert bool(
        jnp.all((wrapped_theta >= -1.0e-14) & (wrapped_theta < theta_sector + 1.0e-14))
    )
    assert np.array_equal(np.asarray(wrapped.sector_shifts), np.asarray([1, -1, 0]))
    assert np.array_equal(
        np.asarray(wrapped.wrapped_mask), np.asarray([True, True, False])
    )

    # Exact Euclidean norm preservation: ||x'|| == ||x||, ||v'|| == ||v||, ||omega'|| == ||omega||.
    assert (
        float(
            jnp.max(
                jnp.abs(
                    jnp.linalg.norm(wrapped.positions, axis=-1)
                    - jnp.linalg.norm(pos, axis=-1)
                )
            )
        )
        < 1.0e-14
    )
    assert (
        float(
            jnp.max(
                jnp.abs(
                    jnp.linalg.norm(wrapped.velocities, axis=-1)
                    - jnp.linalg.norm(vel, axis=-1)
                )
            )
        )
        < 1.0e-14
    )
    assert wrapped.angular_velocities is not None
    assert wrapped.orientations is not None
    assert (
        float(
            jnp.max(
                jnp.abs(
                    jnp.linalg.norm(wrapped.angular_velocities, axis=-1)
                    - jnp.linalg.norm(omega, axis=-1)
                )
            )
        )
        < 1.0e-14
    )

    # Exact SO(3) covariance of rotated quaternions: R(q') == R_axis(phi) @ R(q).
    r_before = quaternion_rotation_matrix(orient)
    r_after = quaternion_rotation_matrix(wrapped.orientations)
    r_expected = plan.rotation_matrix(wrapped.rotation_angles) @ r_before
    assert float(jnp.max(jnp.abs(r_after - r_expected))) < 1.0e-14

    # Round-trip R(-phi) R(+phi) == I on full kinematic state.
    pos_rt, vel_rt, omega_rt, orient_rt = plan.rotate_state(
        wrapped.positions,
        wrapped.velocities,
        angle=-wrapped.rotation_angles,
        angular_velocities=wrapped.angular_velocities,
        orientations=wrapped.orientations,
    )
    assert float(jnp.max(jnp.abs(pos_rt - pos))) < 1.0e-14
    assert float(jnp.max(jnp.abs(vel_rt - vel))) < 1.0e-14
    assert omega_rt is not None and orient_rt is not None
    assert float(jnp.max(jnp.abs(omega_rt - omega))) < 1.0e-14
    assert (
        float(
            jnp.max(
                jnp.abs(
                    quaternion_rotation_matrix(orient_rt)
                    - quaternion_rotation_matrix(orient)
                )
            )
        )
        < 1.0e-14
    )

    # Ghost images near boundaries are generated cleanly.
    ghosts = plan.ghost_images(
        wrapped.positions,
        wrapped.velocities,
        ghost_margin=0.4,
        angular_velocities=wrapped.angular_velocities,
        orientations=wrapped.orientations,
    )
    assert ghosts.positions.shape == (6, 3)
    assert int(jnp.sum(ghosts.valid)) >= 1


# ---------------------------------------------------------------------------
# 7. Wave 3 Audit Regression Tests (Continuum PDE, Periodic, IFT, AD, JIT)
# ---------------------------------------------------------------------------


def test_inverse_cholesky_anisotropic_diffusion_continuum_pde_accuracy_100x() -> None:
    """Inverse-Cholesky anisotropic diffusion matches exact div(D grad u) at 100:1 anisotropy under JIT."""
    dx = 0.04
    h = 4.0 * dx
    # Uniform isotropic lattice on [-1, 1]^2; h = 4*dx ensures the narrow transverse axis of
    # the 100:1 ellipse (2*h / 100^(1/4) ≈ 2.53*dx) is well-resolved in SPH quadrature.
    axis = np.arange(-1.0, 1.0 + 0.5 * dx, dx, dtype=np.float64)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    full_pos = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)

    # 100:1 fiber conductivity rotated by 45 degrees: D = R diag(100, 1) R^T.
    theta = np.pi / 4.0
    rot = np.asarray(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    d_uniform = rot @ np.diag([100.0, 1.0]) @ rot.T
    det_scale = float(np.linalg.det(d_uniform) ** 0.5)
    l_tilde = np.linalg.cholesky(d_uniform / det_scale)
    pos_tilde = np.linalg.solve(l_tilde, full_pos.T).T
    keep = np.flatnonzero(np.linalg.norm(pos_tilde, axis=-1) <= 2.1 * h)
    pos = full_pos[keep]
    n = pos.shape[0]
    vol = np.full((n,), dx * dx, dtype=np.float64)
    particles = ParticleSetPlan(
        np.arange(n, dtype=np.int64), vol, ambient_dimension=2
    ).prepare()
    d_per_particle = np.broadcast_to(d_uniform[None, :, :], (n, 2, 2)).copy()

    nb = DenseParticleNeighborhoodPlan(n * (n - 1) // 2).prepare(particles).build(pos)
    plan = InverseCholeskyAnisotropicDiffusionPlan(WendlandC2SPHKernel(2))

    # Quadratic field u(x, y) = x^2 + 0.5 x y + 2 y^2 -> exact div(D grad u) = 2 D_00 + D_01 + 4 D_11.
    u = jnp.asarray(
        pos[:, 0] ** 2 + 0.5 * pos[:, 0] * pos[:, 1] + 2.0 * (pos[:, 1] ** 2),
        dtype=jnp.float64,
    )
    exact_div = float(2.0 * d_uniform[0, 0] + d_uniform[0, 1] + 4.0 * d_uniform[1, 1])

    eval_jit = eqx.filter_jit(
        lambda u_in, d_in: plan.evaluate(u_in, pos, vol, d_in, nb.pair_relation, h)
    )
    res_uni = eval_jit(u, jnp.asarray(d_uniform, dtype=jnp.float64))
    res_pp = eval_jit(u, jnp.asarray(d_per_particle, dtype=jnp.float64))
    assert bool(res_uni.successful) and bool(res_pp.successful)
    # Uniform tensor and constant per-particle tensor must agree to machine precision!
    np.testing.assert_allclose(res_uni.rate, res_pp.rate, rtol=1.0e-12, atol=1.0e-12)

    center_idx = int(np.argmin(np.sum(pos * pos, axis=-1)))
    center_rate = float(res_uni.rate[center_idx])
    rel_err = abs(center_rate - exact_div) / abs(exact_div)
    assert rel_err < 0.01


def test_total_lagrangian_periodic_hourglass_and_cardiac_orthogonality() -> None:
    """Periodic TL-SPH has exact zero hourglass force at zero displacement, and cardiac law enforces f0 . s0 == 0."""
    dx = 0.25
    h = 1.6 * dx
    axis = np.arange(0.125, 1.0, dx, dtype=np.float64)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    x0 = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    n = x0.shape[0]
    vol0 = np.full((n,), dx * dx, dtype=np.float64)
    masses = np.full((n,), 1000.0 * dx * dx, dtype=np.float64)
    box = ParticleBox(
        np.asarray([0.0, 0.0], dtype=np.float64),
        np.asarray([1.0, 1.0], dtype=np.float64),
        periodic_axes=(True, True),
    )
    particles = ParticleSetPlan(
        np.arange(n, dtype=np.int64), masses, ambient_dimension=2
    ).prepare()
    nb = (
        DenseParticleNeighborhoodPlan(n * (n - 1) // 2, box=box)
        .prepare(particles)
        .build(x0)
    )
    kernel = WendlandC2SPHKernel(2)
    law = StableNeoHookeanLaw(mu=1.0e3, lam=2.0e3)

    for mode in ("pullback", "ganzenmuller", "both"):
        plan = TotalLagrangianSPHPlan(
            law,
            kernel,
            hourglass_mode=mode,
            pullback_hourglass_coeff=0.1,
            ganzenmuller_hourglass_coeff=0.1,
        )
        # Upstream _pairwise.py:102 minimum_image uses rank promotion on 1D lengths; keep evaluate under strict rank_promotion.
        with phx.config.context(
            phx.config.NumericsConfig(dtype_promotion="strict", rank_promotion="allow")
        ):
            ref = plan.prepare_reference(
                particles, x0, vol0, nb.pair_relation, h, box=box
            )
        res = plan.evaluate(ref, x0)
        assert bool(res.successful)
        # Zero displacement across periodic wrap MUST produce exact zero hourglass force!
        np.testing.assert_allclose(res.hourglass_force, 0.0, atol=1.0e-13)
        # Rigid periodic translation x = x0 + c must also produce zero hourglass force!
        res_shift = plan.evaluate(ref, x0 + np.asarray([[0.15, -0.22]], dtype=np.float64))
        np.testing.assert_allclose(res_shift.hourglass_force, 0.0, atol=1.0e-13)

    # Non-orthogonal fiber/sheet vectors must be rejected at construction.
    with pytest.raises(ValueError, match="orthogonal"):
        HolzapfelOgdenActiveCardiacLaw(
            fiber_direction=np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
            sheet_direction=np.asarray([0.6, 0.8, 0.0], dtype=np.float64),
        )
    # Invalid hourglass selector is cleanly rejected.
    with pytest.raises(ValueError):
        TotalLagrangianSPHPlan(
            law,
            kernel,
            hourglass_mode="invalid-mode",  # ty: ignore[invalid-argument-type]
        )


@pytest.mark.parametrize(
    "solver_kind",
    ["newton-pcg", "newton-cholesky"],
    ids=["newton-pcg", "newton-cholesky"],
)
def test_kee2023_dirichlet_fixed_positions_ift_grad_and_failure_propagation(
    solver_kind: ImplicitElasticSolverKind,
) -> None:
    """Kee2023 backward pass computes exact IFT gradients wrt Dirichlet fixed_positions and flags failed solves."""
    _, _, x0, _, ref = _build_irregular_block_reference(2, jitter=0.02)
    fixed = x0[:, 0] < 0.05
    v0 = jnp.zeros_like(x0)
    mu = jnp.asarray(250.0, dtype=jnp.float64)
    lam = jnp.asarray(600.0, dtype=jnp.float64)
    dt = jnp.asarray(0.05, dtype=jnp.float64)

    solver = Kee2023ImplicitElasticSPHPlan(
        solver_kind=solver_kind,
        max_newton_iterations=25,
        newton_tolerance=1.0e-11,
        max_pcg_iterations=200,
        pcg_tolerance=1.0e-12,
    )

    # Pull clamped left edge by scalar shift s (quasi-static): test exact IFT grad wrt fixed_positions!
    def loss_from_dirichlet(shift: Array) -> Array:
        dirichlet_pos = x0.at[:, 0].add(jnp.where(fixed, shift, 0.0))
        out = solver.step(
            ref,
            x0,
            v0,
            mu,
            lam,
            None,
            fixed_mask=fixed,
            fixed_positions=dirichlet_pos,
        )
        free_disp = jnp.where(~fixed[:, None], out.positions - x0, 0.0)
        return 0.5 * jnp.sum(free_disp * free_disp)

    s0 = jnp.asarray(0.04, dtype=jnp.float64)
    g_ad = float(jax.grad(loss_from_dirichlet)(s0))
    eps = 1.0e-5
    g_fd = float(
        (loss_from_dirichlet(s0 + eps) - loss_from_dirichlet(s0 - eps)) / (2.0 * eps)
    )
    assert abs(g_fd) > 1.0e-2
    assert abs(g_ad - g_fd) / abs(g_fd) < 1.0e-5

    # Under-resolved 1-iteration solve with huge load must NOT claim successful convergence.
    under_solver = Kee2023ImplicitElasticSPHPlan(
        solver_kind=solver_kind,
        max_newton_iterations=1,
        newton_tolerance=1.0e-14,
        line_search_steps=1,
    )
    big_force = jnp.where(
        (x0[:, 0] > 0.70)[:, None],
        jnp.asarray([[1.0e4, -5.0e3]], dtype=jnp.float64),
        jnp.zeros_like(x0),
    )
    res_fail = under_solver.step(
        ref, x0, v0, mu, lam, dt, external_force=big_force, fixed_mask=fixed
    )
    assert not bool(res_fail.converged)
    assert not bool(res_fail.successful)


def test_arlequin_h1_lagrange_diff_maser_jit_and_wedge_branch_cut() -> None:
    """Arlequin honors H1 Lagrange constraints + AD; Maser JITs traced exit; Wedge crosses +-pi branch cut."""
    # 1. Arlequin Lagrange mode honors h1_c_fem / h1_c_dem AND differentiates cleanly against FD!
    k_f = jnp.asarray([[4.0, -2.0], [-2.0, 4.0]], dtype=jnp.float64)
    k_d = jnp.asarray([[5.0, -2.0], [-2.0, 5.0]], dtype=jnp.float64)
    c_f = jnp.asarray([[0.0, 1.0]], dtype=jnp.float64)
    c_d = jnp.asarray([[1.0, 0.0]], dtype=jnp.float64)
    h1_cf = jnp.asarray([[-1.0, 1.0]], dtype=jnp.float64)
    h1_cd = jnp.asarray([[-1.0, 1.0]], dtype=jnp.float64)
    f_f = jnp.asarray([0.0, 0.5], dtype=jnp.float64)
    f_d = jnp.asarray([0.2, 3.0], dtype=jnp.float64)
    dir_idx = jnp.asarray([0], dtype=jnp.int32)
    dir_val = jnp.asarray([0.0], dtype=jnp.float64)

    plan_l2 = ArlequinDEMFEMCouplingPlan(
        0.3, 0.7, coupling_mode="lagrange", h1_weight=0.0
    )
    plan_h1 = ArlequinDEMFEMCouplingPlan(
        0.3, 0.7, coupling_mode="lagrange", h1_weight=2.0
    )
    res_l2 = plan_l2.solve_coupled_equilibrium(
        k_f,
        k_d,
        f_f,
        f_d,
        c_f,
        c_d,
        dirichlet_fem_indices=dir_idx,
        dirichlet_fem_values=dir_val,
        h1_c_fem=h1_cf,
        h1_c_dem=h1_cd,
    )
    res_h1 = plan_h1.solve_coupled_equilibrium(
        k_f,
        k_d,
        f_f,
        f_d,
        c_f,
        c_d,
        dirichlet_fem_indices=dir_idx,
        dirichlet_fem_values=dir_val,
        h1_c_fem=h1_cf,
        h1_c_dem=h1_cd,
    )
    assert bool(res_l2.successful) and bool(res_h1.successful)
    # Ben Dhia H1 Lagrange coupling enforces (c_f + w * h1_cf) u_f == (c_d + w * h1_cd) u_d
    # and genuinely changes the equilibrium solution relative to L2-only (h1_weight=0)!
    assert float(res_h1.compatibility_defect) < 1.0e-12
    assert float(jnp.linalg.norm(res_h1.u_dem - res_l2.u_dem)) > 1.0e-2
    combined_defect = float(
        jnp.linalg.norm(
            (c_f + 2.0 * h1_cf) @ res_h1.u_fem - (c_d + 2.0 * h1_cd) @ res_h1.u_dem
        )
    )
    assert combined_defect < 1.0e-12
    h1_defect_l2 = float(jnp.linalg.norm(h1_cf @ res_l2.u_fem - h1_cd @ res_l2.u_dem))
    h1_defect_h1 = float(jnp.linalg.norm(h1_cf @ res_h1.u_fem - h1_cd @ res_h1.u_dem))
    assert h1_defect_h1 < h1_defect_l2

    # Reverse-mode AD matches FD in BOTH lagrange and penalty modes.
    for mode in ("lagrange", "penalty"):
        p_mode = ArlequinDEMFEMCouplingPlan(
            0.3, 0.7, coupling_mode=mode, penalty_stiffness=1.0e4, h1_weight=1.0
        )

        def arl_obj(load_val: Array) -> Array:
            fd_in = jnp.asarray([0.2, 0.0], dtype=jnp.float64).at[1].set(load_val)
            out = p_mode.solve_coupled_equilibrium(
                k_f,
                k_d,
                f_f,
                fd_in,
                c_f,
                c_d,
                dirichlet_fem_indices=dir_idx,
                dirichlet_fem_values=dir_val,
                h1_c_fem=h1_cf,
                h1_c_dem=h1_cd,
            )
            return out.total_energy

        load0 = jnp.asarray(3.0, dtype=jnp.float64)
        g_ad = float(jax.grad(arl_obj)(load0))
        eps = 1.0e-5
        g_fd = float((arl_obj(load0 + eps) - arl_obj(load0 - eps)) / (2.0 * eps))
        assert abs(g_ad - g_fd) / max(abs(g_fd), 1.0e-12) < 1.0e-6

    # 2. GranularMaserPlan.step compiles under jax.jit with traced pool_exit_coordinate!
    maser = GranularMaserPlan(0.0, 1.0, pool_capacity=8, flow_axis=0, ambient_dimension=3)
    gx0 = jnp.asarray([[0.9, 0.0, 0.0]], dtype=jnp.float64)
    gv0 = jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64)
    gr0 = jnp.asarray([0.05], dtype=jnp.float64)
    gm0 = jnp.asarray([1.0], dtype=jnp.float64)
    m_state = maser.initialize(gx0, gv0, gr0, gm0)
    maser_step_jit = jax.jit(
        lambda st, ngx, ngv, npx, npv, exit_x: maser.step(
            st,
            ngx,
            ngv,
            next_pool_positions=npx,
            next_pool_velocities=npv,
            pool_exit_coordinate=exit_x,
        )
    )
    m_state = maser_step_jit(
        m_state,
        gx0 + jnp.asarray([[0.3, 0.0, 0.0]], dtype=jnp.float64),
        gv0,
        m_state.pool_positions,
        m_state.pool_velocities,
        jnp.asarray(2.0, dtype=jnp.float64),
    )
    assert int(jnp.sum(m_state.pool_active)) == 1
    # Purge downstream particle using a tighter traced exit coordinate < 1.2!
    m_state = maser_step_jit(
        m_state,
        m_state.generator_positions + jnp.asarray([[0.1, 0.0, 0.0]], dtype=jnp.float64),
        gv0,
        m_state.pool_positions + jnp.asarray([[0.5, 0.0, 0.0]], dtype=jnp.float64),
        m_state.pool_velocities,
        jnp.asarray(1.4, dtype=jnp.float64),
    )
    assert int(jnp.sum(m_state.pool_active)) == 0

    # 3. WedgePeriodicBoundaryPlan across the +-pi branch cut + traced ghost_margin + AD at r=0!
    theta_min = 0.75 * np.pi
    theta_sec = 0.5 * np.pi  # Sector spans [135 deg, 225 deg], straddling +-180 deg!
    wedge = WedgePeriodicBoundaryPlan(
        theta_sec, theta_min=theta_min, ambient_dimension=3, symmetry_axis=2
    )
    # Test particles at +160 deg (inside), -160 deg (= +200 deg, inside!), +100 deg (below), -100 deg (= +260 deg, above).
    ang = np.deg2rad(np.asarray([160.0, -160.0, 100.0, -100.0], dtype=np.float64))
    w_pos = jnp.asarray(
        np.stack((np.cos(ang), np.sin(ang), np.zeros_like(ang)), axis=-1),
        dtype=jnp.float64,
    )
    w_vel = jnp.ones_like(w_pos)
    wrapped = wedge.wrap(w_pos, w_vel)
    rel_ang = jnp.mod(
        jnp.arctan2(wrapped.positions[:, 1], wrapped.positions[:, 0]) - theta_min,
        2.0 * np.pi,
    )
    assert bool(jnp.all((rel_ang >= -1.0e-13) & (rel_ang < theta_sec + 1.0e-13)))
    assert np.array_equal(
        np.asarray(wrapped.wrapped_mask), np.asarray([False, False, True, True])
    )
    # Traced ghost_margin under jax.jit AND finite AD at r_cyl == 0!
    ghost_jit = jax.jit(
        lambda p, v, margin: wedge.ghost_images(p, v, ghost_margin=margin)
    )
    g_out = ghost_jit(
        wrapped.positions, wrapped.velocities, jnp.asarray(0.5, dtype=jnp.float64)
    )
    assert int(jnp.sum(g_out.valid)) >= 1
    origin_pos = jnp.asarray([[0.0, 0.0, 0.2]], dtype=jnp.float64)
    origin_vel = jnp.asarray([[0.1, 0.2, 0.3]], dtype=jnp.float64)
    g_origin = jax.grad(
        lambda p: jnp.sum(
            wedge.ghost_images(
                p, origin_vel, ghost_margin=jnp.asarray(0.2, dtype=jnp.float64)
            ).positions
            ** 2
        )
    )(origin_pos)
    assert bool(jnp.all(jnp.isfinite(g_origin)))


def test_sph_dem_airborne_gravity_zero_slip_ad_and_adami_jit() -> None:
    """Airborne semi-resolved grains still integrate gravity; zero-slip AD is finite; Adami JITs traced h."""
    kernel = WendlandC2SPHKernel(3)
    h = 0.2
    x_f = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
        dtype=jnp.float64,
    )
    n_f = x_f.shape[0]
    v_f = jnp.zeros((n_f, 3), dtype=jnp.float64)
    rho_f = jnp.full((n_f,), 1000.0, dtype=jnp.float64)
    p_f = jnp.full((n_f,), 1000.0, dtype=jnp.float64)
    m_f = jnp.full((n_f,), 1.0, dtype=jnp.float64)
    g_vec = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64)

    # Grain 0 is immersed at origin with EXACT zero slip (v_p == v_f == 0);
    # Grain 1 is airborne at z = 5.0 (far outside all fluid kernel supports!).
    x_p = jnp.asarray([[0.02, 0.02, 0.02], [0.0, 0.0, 5.0]], dtype=jnp.float64)
    v_p = jnp.zeros((2, 3), dtype=jnp.float64)
    r_p = jnp.asarray([1.0e-3, 1.0e-3], dtype=jnp.float64)
    m_p = jnp.asarray([1.0e-5, 1.0e-5], dtype=jnp.float64)
    ext_f = jnp.asarray([[0.0, 0.0, 0.0], [2.0e-5, 0.0, 0.0]], dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)

    f_disc = ParticleSetPlan(
        np.arange(n_f, dtype=np.int64),
        np.ones((n_f,), dtype=np.float64),
        ambient_dimension=3,
    ).prepare()
    g_disc = ParticleSetPlan(
        np.arange(2, dtype=np.int64), np.asarray(m_p), ambient_dimension=3
    ).prepare()
    rel = (
        DenseBipartiteParticleNeighborhoodPlan(n_f * 2)
        .prepare(f_disc, g_disc, target_population_id="f", source_population_id="g")
        .build(x_f, x_p)
    )
    semi_plan = SemiResolvedSPHDEMCouplingPlan(
        InterphaseDragLawPlan("stokes"), theta=0.5, include_pressure_gradient=False
    )
    res = semi_plan.step(
        rel,
        x_f,
        v_f,
        rho_f,
        p_f,
        m_f,
        0.01,
        x_p,
        v_p,
        r_p,
        m_p,
        kernel,
        h,
        dt,
        gravity=g_vec,
        grain_external_force=ext_f,
    )
    assert bool(res.successful)
    assert float(res.net_momentum_defect) < 1.0e-13
    # Airborne grain 1 MUST accelerate freely under gravity + grain_external_force!
    expected_v1 = v_p[1] + dt * (g_vec + ext_f[1] / m_p[1])
    np.testing.assert_allclose(res.next_grain_velocity[1], expected_v1, atol=1.0e-13)

    # Zero-slip AD w.r.t. grain velocity must be completely finite (no sqrt(0) NaN!).
    g_vp = jax.grad(
        lambda vp_in: jnp.sum(
            semi_plan.step(
                rel,
                x_f,
                v_f,
                rho_f,
                p_f,
                m_f,
                0.01,
                x_p,
                vp_in,
                r_p,
                m_p,
                kernel,
                h,
                dt,
                gravity=g_vec,
            ).next_grain_velocity
            ** 2
        )
    )(v_p)
    assert bool(jnp.all(jnp.isfinite(g_vp)))

    # ResolvedSPHDEMCouplingPlan(coupling_kind="adami") compiles under jax.jit with traced h!
    material = TaitBarotropicMaterial(1000.0, 20.0)
    k2 = WendlandC2SPHKernel(2)
    f2_pos = jnp.asarray([[0.25, 0.0], [-0.25, 0.0], [0.0, 0.25]], dtype=jnp.float64)
    f2_vel = jnp.zeros_like(f2_pos)
    f2_rho = jnp.full((3,), 1000.0, dtype=jnp.float64)
    f2_p = jnp.full((3,), 100.0, dtype=jnp.float64)
    f2_m = jnp.full((3,), 0.01, dtype=jnp.float64)
    f2_disc = ParticleSetPlan(
        np.arange(3, dtype=np.int64), np.asarray(f2_m), ambient_dimension=2
    ).prepare()
    s2_disc = ParticleSetPlan(
        np.asarray([0], dtype=np.int64),
        np.asarray([1.0], dtype=np.float64),
        ambient_dimension=2,
    ).prepare()
    s2 = RigidSphereSetPlan(
        np.asarray([0.15], dtype=np.float64), np.asarray([0], dtype=np.int32)
    ).prepare(s2_disc)
    m2 = RigidBodyWallMarkerSet.from_rigid_spheres(s2, 0.08, fill_interior=False)
    kin2 = RigidBodyKinematics(
        position=jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
        velocity=jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
        orientation=jnp.asarray([[0.0]], dtype=jnp.float64),
        angular_velocity=jnp.asarray([[0.0]], dtype=jnp.float64),
    )
    wx2, _, _, _ = m2.world_kinematics(kin2)
    rel2 = (
        DenseBipartiteParticleNeighborhoodPlan(3 * m2.marker_count)
        .prepare(
            f2_disc, m2.particles, target_population_id="f2", source_population_id="m2"
        )
        .build(f2_pos, wx2)
    )
    adami_plan = ResolvedSPHDEMCouplingPlan(
        coupling_kind="adami",
        adami_plan=AdamiWallBoundaryPlan(material, slip="free-slip"),
    )
    adami_jit = eqx.filter_jit(
        lambda h_traced: adami_plan.evaluate(
            m2, kin2, rel2, f2_pos, f2_vel, f2_rho, f2_p, f2_m, k2, h_traced
        )
    )
    adami_res = adami_jit(jnp.asarray(0.15, dtype=jnp.float64))
    assert bool(adami_res.successful)
    assert float(adami_res.ledger.net_force_defect) < 1.0e-13


def test_spatial_mpm_dem_friction_no_reversal_verlet_skin_subcycle_and_ad() -> None:
    """Spatial MPM-DEM avoids tangential spring reversal, sets positive default Verlet skin, advances subcycle MPM, and has finite AD."""
    bounds = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformAxisSpec(10, periodic=False, endpoint=True),
            phx.discretization.UniformAxisSpec(10, periodic=False, endpoint=True),
        ),
        axis_names=("x", "y"),
    ).prepare(bounds)
    mp_particles = ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([0.5], dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=phx.discretization.TensorBSplineSplatAssignment(2)
    ).prepare(mp_particles)
    dem_particles = ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    spheres = RigidSphereSetPlan(
        jnp.asarray([0.08], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
    ).prepare(dem_particles)

    # 1. Default verlet_skin is strictly positive (0.25 * min_radius), and periodic needs_rebuild uses minimum_image!
    plan_default = SpatialMPMDEMCouplingPlan(
        splat,
        spheres,
        0.04,
        normal_stiffness=1.0e3,
        tangential_stiffness=1.0e3,
        tangential_damping=500.0,  # Large damping so ||c_t v_t|| >> mu * F_n!
        friction_coefficient=0.2,
    )
    assert plan_default.verlet_skin == pytest.approx(0.01, rel=1.0e-12)
    box_per = ParticleBox(
        np.asarray([0.0, 0.0], dtype=np.float64),
        np.asarray([1.0, 1.0], dtype=np.float64),
        periodic_axes=(True, True),
    )
    p_ref = jnp.asarray([[0.999, 0.5]], dtype=jnp.float64)
    p_wrapped = jnp.asarray(
        [[0.001, 0.5]], dtype=jnp.float64
    )  # Periodic distance = 0.002 < skin 0.01!
    d_ref = jnp.asarray([[0.5, 0.5]], dtype=jnp.float64)
    # Upstream _pairwise.py:102 minimum_image uses rank promotion on 1D lengths; preserve strict dtype.
    with phx.config.context(
        phx.config.NumericsConfig(dtype_promotion="strict", rank_promotion="allow")
    ):
        cand_ref = plan_default.build_candidates(p_ref, d_ref, box=box_per)
        assert not bool(cand_ref.needs_rebuild(p_wrapped, d_ref, box=box_per))

    # Explicit verlet_skin=0.0 must NOT trigger rebuild on zero motion!
    plan_zero_skin = SpatialMPMDEMCouplingPlan(
        splat, spheres, 0.04, normal_stiffness=1.0e3, verlet_skin=0.0
    )
    cand_zero = plan_zero_skin.build_candidates(p_ref, d_ref)
    assert not bool(cand_zero.needs_rebuild(p_ref, d_ref))

    # 2. Tangential damping saturation must NOT reverse the sign of stored tangential_displacement!
    mp_pos = jnp.asarray([[0.40, 0.50]], dtype=jnp.float64)
    mp_vel = jnp.asarray([[0.0, 2.0]], dtype=jnp.float64)  # Pure +y tangential velocity!
    dem_kin = spheres.kinematics(
        jnp.asarray(
            [[0.50, 0.50]], dtype=jnp.float64
        ),  # Overlap = 0.04 + 0.08 - 0.10 = 0.02
        jnp.asarray([[0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0]], dtype=jnp.float64),
    )
    hist0 = plan_default.initialize_history()
    ev = plan_default.evaluate(mp_pos, mp_vel, dem_kin, hist0, 1.0e-3)
    assert bool(ev.successful)
    assert bool(ev.pair_sliding[0])
    # Contact force on MP opposes +y velocity (ft_y < 0), while stored spring xi_y MUST stay > 0!
    assert float(ev.pair_tangential_force[0, 1]) < 0.0
    assert float(ev.next_history.tangential_displacement[0, 1]) > 0.0

    # 3. Subcycled step advances trial MPM position across substeps (moving MPM compresses deeper than stationary).
    mp_vel_approach = jnp.asarray([[4.0, 0.0]], dtype=jnp.float64)
    mp_vel_still = jnp.asarray([[0.0, 0.0]], dtype=jnp.float64)
    plan_sub = SpatialMPMDEMCouplingPlan(
        splat,
        spheres,
        0.04,
        normal_stiffness=5.0e3,
        normal_damping=0.0,
        tangential_stiffness=1.0e3,
        friction_coefficient=0.3,
        dem_substeps=5,
    )
    sub_move = plan_sub.step_subcycled(
        mp_pos, mp_vel_approach, dem_kin, hist0, 5.0e-3, dem_substeps=5
    )
    sub_still = plan_sub.step_subcycled(
        mp_pos, mp_vel_still, dem_kin, hist0, 5.0e-3, dem_substeps=5
    )
    assert bool(sub_move.successful) and bool(sub_still.successful)
    assert float(sub_move.linear_momentum_defect) < 1.0e-13
    assert float(sub_move.angular_momentum_defect) < 1.0e-13
    # Moving MPM advances into DEM sphere -> strictly larger +x recoil on DEM sphere!
    assert float(sub_move.next_dem_kinematics.velocity[0, 0]) > float(
        sub_still.next_dem_kinematics.velocity[0, 0]
    )

    # 4. Safe double-where norms keep AD finite at exact zero slip & coincident centers!
    coincident_pos = jnp.asarray([[0.50, 0.50]], dtype=jnp.float64)
    g_zero_slip = jax.grad(
        lambda v_in: jnp.sum(
            plan_sub.evaluate(mp_pos, v_in, dem_kin, hist0, 1.0e-3).mp_force ** 2
        )
    )(jnp.zeros((1, 2), dtype=jnp.float64))
    g_coinc = jax.grad(
        lambda x_in: jnp.sum(
            plan_sub.evaluate(x_in, mp_vel_still, dem_kin, hist0, 1.0e-3).mp_force ** 2
        )
    )(coincident_pos)
    assert bool(jnp.all(jnp.isfinite(g_zero_slip)))
    assert bool(jnp.all(jnp.isfinite(g_coinc)))
