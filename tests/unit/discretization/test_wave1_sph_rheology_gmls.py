#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for Wave 1 SPH rheology, implicit/micropolar viscosity, and GMLS stress."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.discretization.meshfree import (
    GMLSDeviatoricStressOperator,
    LocalStencilPolicy,
    MeshfreeNeighborhoodPlan,
    MomentumDefectLedger,
    PreparedMeshfreeNeighborhood,
)
from phydrax.discretization.particle import (
    AbstractSPHSmoothingKernel,
    AbstractSPHViscosityPlan,
    BlockJacobiViscosityPreconditioner,
    DenseParticleNeighborhoodPlan,
    DeviatoricStressDivergencePlan,
    HarmonicApparentViscosityPlan,
    ImplicitWeilerViscosityPlan,
    MicropolarSPHPlan,
    MorrisViscosityPlan,
    NonNewtonianWallShearState,
    particle_pair_geometry,
    ParticleBox,
    ParticleDiscretization,
    ParticleExecutionPolicy,
    ParticlePairGeometry,
    ParticlePairRelation,
    ParticlePrecisionPolicy,
    ParticleSetPlan,
    sph_deviatoric_stress_divergence,
    sph_first_order_correction,
    sph_morris_viscous_force,
    sph_summation_density,
    sph_velocity_gradient,
    SPHFirstOrderGradientCorrectionPlan,
    WeilerSDFBoundaryState,
    WendlandC2SPHKernel,
    WendlandC4SPHKernel,
)
from phydrax.rheology import (
    GeneralizedNewtonianLaw,
    MuILaw,
    MuIParameters,
    ViscoelasticLaw,
)


def _periodic_particle_cloud(
    dimension: int,
    grid_n: int,
    *,
    length: float = 1.0,
    jitter: float = 0.0,
    seed: int = 7,
    smoothing_factor: float = 1.5,
    reference_density: float = 1000.0,
    nonuniform_mass: bool = False,
    periodic: bool = True,
) -> tuple[
    ParticleDiscretization,
    Array,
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
    base_mass = reference_density * (spacing**dimension)
    if nonuniform_mass:
        factors = 0.8 + 0.4 * np.linspace(0.0, 1.0, count, dtype=np.float64)
        masses = base_mass * factors
    else:
        masses = np.full((count,), base_mass, dtype=np.float64)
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
    neighborhood = (
        DenseParticleNeighborhoodPlan(max(count * (count - 1) // 2, 1), box=box)
        .prepare(particles)
        .build(position)
    )
    geometry = particle_pair_geometry(position, neighborhood.pair_relation, box=box)
    kernel = WendlandC2SPHKernel(dimension)
    h = smoothing_factor * spacing
    physical = geometry.valid & (geometry.distance < kernel.support_radius(h))
    execution = ParticleExecutionPolicy(accumulation="deterministic")
    precision = ParticlePrecisionPolicy()
    return (
        particles,
        position,
        neighborhood.pair_relation,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    )


def _meshfree_cloud(
    dimension: int,
    grid_n: int,
    *,
    jitter: float = 0.08,
    seed: int = 11,
    neighbors: int = 15,
) -> tuple[np.ndarray, PreparedMeshfreeNeighborhood]:
    spacing = 1.0 / (grid_n - 1)
    axis = np.linspace(0.0, 1.0, grid_n, dtype=np.float64)
    grids = np.meshgrid(*([axis] * dimension), indexing="ij")
    pts = np.stack([g.reshape(-1) for g in grids], axis=-1)
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        interior = np.all((pts > 0.0) & (pts < 1.0), axis=-1)
        noise = rng.uniform(-jitter * spacing, jitter * spacing, size=pts.shape)
        pts = np.where(interior[:, None], pts + noise, pts)
    neighborhood = MeshfreeNeighborhoodPlan(pts, neighbors).prepare()
    return pts, neighborhood


# ---------------------------------------------------------------------------
# 1. Cubic-Ridge First-Order Gradient Correction & Smooth AD
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["2d", "3d"])
def test_cubic_ridge_gradient_correction_exact_linear_and_smooth_ad(
    dimension: int,
) -> None:
    tikhonov_default = SPHFirstOrderGradientCorrectionPlan()
    tikhonov_explicit = SPHFirstOrderGradientCorrectionPlan(
        regularization_mode="tikhonov"
    )
    cubic_plan = SPHFirstOrderGradientCorrectionPlan(
        regularization_mode="cubic-ridge", quality_target=0.05
    )
    assert tikhonov_default.plan_id == tikhonov_explicit.plan_id
    assert cubic_plan.plan_id != tikhonov_default.plan_id

    with pytest.raises(ValueError):
        SPHFirstOrderGradientCorrectionPlan(
            regularization_mode="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="quality_target"):
        SPHFirstOrderGradientCorrectionPlan(
            regularization_mode="cubic-ridge", quality_target=1.0
        )

    grid_n = 6 if dimension == 2 else 4
    (
        particles,
        position,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _periodic_particle_cloud(
        dimension,
        grid_n,
        jitter=0.18,
        smoothing_factor=1.6,
        periodic=False,
    )
    density = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)
    corr = jax.jit(
        lambda pos: sph_first_order_correction(
            cubic_plan,
            particles,
            density,
            pairs,
            particle_pair_geometry(pos, pairs),
            particle_pair_geometry(pos, pairs).distance < kernel.support_radius(h),
            kernel,
            h,
            execution,
        )
    )(position)
    assert jnp.all(corr.successful)
    assert jnp.all(jnp.isfinite(corr.correction_matrix))

    # Linear velocity field v(x) = G @ x + v0 must be recovered exactly at interior nodes.
    if dimension == 2:
        grad_true = jnp.asarray([[1.3, -0.7], [0.5, -0.4]], dtype=jnp.float64)
        offset = jnp.asarray([0.2, -0.3], dtype=jnp.float64)
    else:
        grad_true = jnp.asarray(
            [[1.1, -0.4, 0.3], [0.2, -0.8, 0.6], [-0.5, 0.7, -0.3]],
            dtype=jnp.float64,
        )
        offset = jnp.asarray([0.2, -0.3, 0.1], dtype=jnp.float64)
    velocity = position @ grad_true.T + offset[None, :]
    kinematics = sph_velocity_gradient(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        correction=corr,
        execution=execution,
        precision=precision,
    )
    # Interior particles have well-conditioned moment matrices so cubic-ridge shift == 0.
    interior = jnp.all((position > 0.25) & (position < 0.75), axis=-1)
    assert bool(jnp.any(interior))
    expected_grad = jnp.broadcast_to(grad_true, kinematics.velocity_gradient.shape)
    np.testing.assert_allclose(
        np.asarray(kinematics.velocity_gradient[interior]),
        np.asarray(expected_grad[interior]),
        rtol=1e-11,
        atol=1e-11,
    )

    # Smooth AD through cubic-ridge correction wrt particle positions (even on boundaries).
    def loss_fn(pos: Array) -> Array:
        geom = particle_pair_geometry(pos, pairs)
        phys = geom.valid & (geom.distance < kernel.support_radius(h))
        c = sph_first_order_correction(
            cubic_plan, particles, density, pairs, geom, phys, kernel, h, execution
        )
        return jnp.sum(c.correction_matrix**2)

    grad_pos = jax.jit(jax.grad(loss_fn))(position)
    assert jnp.all(jnp.isfinite(grad_pos))
    assert float(jnp.linalg.norm(grad_pos)) > 0.0

    # Check AD vs central FD on a sample coordinate.
    eps = 1e-6
    pos_np = np.asarray(position)
    plus = pos_np.copy()
    minus = pos_np.copy()
    plus[0, 0] += eps
    minus[0, 0] -= eps
    fd = (
        float(loss_fn(jnp.asarray(plus, dtype=jnp.float64)))
        - float(loss_fn(jnp.asarray(minus, dtype=jnp.float64)))
    ) / (2.0 * eps)
    np.testing.assert_allclose(float(grad_pos[0, 0]), fd, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. SPHVelocityGradientState on Linear & Rigid-Rotation Fields (2D & 3D)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["2d", "3d"])
def test_sph_velocity_gradient_rigid_rotation_and_linear_exactness(
    dimension: int,
) -> None:
    grid_n = 6 if dimension == 2 else 4
    (
        particles,
        position,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _periodic_particle_cloud(
        dimension,
        grid_n,
        jitter=0.12,
        smoothing_factor=1.6,
        periodic=False,
    )
    density = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)
    corr = sph_first_order_correction(
        SPHFirstOrderGradientCorrectionPlan(
            regularization_mode="cubic-ridge", quality_target=0.05
        ),
        particles,
        density,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
    )
    interior = jnp.all((position > 0.25) & (position < 0.75), axis=-1)

    if dimension == 2:
        omega_val = 2.75
        vel_rot = jnp.stack(
            (-omega_val * position[:, 1], omega_val * position[:, 0]), axis=-1
        )
        expected_vorticity = jnp.full((particles.capacity,), 2.0 * omega_val)
    else:
        omega_vec = jnp.asarray([1.2, -0.8, 2.1], dtype=jnp.float64)
        vel_rot = jnp.cross(jnp.broadcast_to(omega_vec, position.shape), position)
        expected_vorticity = jnp.broadcast_to(2.0 * omega_vec, position.shape)

    state_rot = sph_velocity_gradient(
        particles,
        pairs,
        geometry,
        vel_rot,
        density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        correction=corr,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(
        np.asarray(state_rot.strain_rate[interior]), 0.0, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(state_rot.deviatoric_strain_rate[interior]), 0.0, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(state_rot.shear_rate[interior]), 0.0, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(state_rot.divergence[interior]), 0.0, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(state_rot.vorticity[interior]),
        np.asarray(expected_vorticity[interior]),
        rtol=1e-11,
        atol=1e-11,
    )

    # Autodiff through shear_rate at exact zero strain (rigid rotation) must stay finite.
    grad_vel = jax.grad(
        lambda v: jnp.sum(
            sph_velocity_gradient(
                particles,
                pairs,
                geometry,
                v,
                density,
                kernel=kernel,
                smoothing_length=h,
                physical_pairs=physical,
                correction=corr,
                execution=execution,
                precision=precision,
            ).shear_rate
        )
    )(vel_rot)
    assert jnp.all(jnp.isfinite(grad_vel))


# ---------------------------------------------------------------------------
# 3. HarmonicApparentViscosity vs DeviatoricStressDivergence vs ImplicitWeiler
# ---------------------------------------------------------------------------


def test_viscosity_plans_conservation_dissipation_and_morris_parity() -> None:
    morris = MorrisViscosityPlan(0.02)
    assert isinstance(morris, AbstractSPHViscosityPlan)

    (
        particles,
        position,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _periodic_particle_cloud(
        2, 6, jitter=0.1, smoothing_factor=1.5, nonuniform_mass=True
    )
    density = sph_summation_density(
        particles.safe_masses,
        particles.active_mask,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        particle_count=particles.capacity,
        execution=execution,
        precision=precision,
    )
    # Periodic shear profile mimicking 2D Poiseuille/Kolmogorov channel mode.
    velocity = jnp.stack(
        (
            0.5 * jnp.sin(2.0 * np.pi * position[:, 1]),
            0.2 * jnp.cos(2.0 * np.pi * position[:, 0]),
        ),
        axis=-1,
    )

    # Constant-viscosity power-law (n=1) must match MorrisViscosityPlan identically when rho=const.
    const_density = jnp.full_like(density, 1000.0)
    mu_const = 20.0  # nu = 0.02 * 1000
    newtonian = GeneralizedNewtonianLaw(
        "power-law", 1.0, consistency_pa_s_n=mu_const, power_index=1.0
    )
    harmonic_const = HarmonicApparentViscosityPlan(newtonian, regularization=0.01)
    assert isinstance(harmonic_const, AbstractSPHViscosityPlan)
    res_harm_const = harmonic_const.evaluate(
        particles,
        pairs,
        geometry,
        velocity,
        const_density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        execution=execution,
        precision=precision,
    )
    res_morris = sph_morris_viscous_force(
        particles.safe_masses,
        const_density,
        velocity,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        0.02,
        0.01,
        particle_count=particles.capacity,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(
        np.asarray(res_harm_const.force),
        np.asarray(res_morris.force),
        rtol=1e-13,
        atol=1e-13,
    )

    # Bingham Papanastasiou rheology across all 3 viscosity plans.
    bingham = GeneralizedNewtonianLaw(
        "bingham",
        1.0,
        consistency_pa_s_n=2.0,
        yield_stress_pa=5.0,
        regularization_s=20.0,
        yield_regularization="papanastasiou",
    )
    harmonic = HarmonicApparentViscosityPlan(bingham)
    deviatoric_plan = DeviatoricStressDivergencePlan(bingham)
    weiler_plan = ImplicitWeilerViscosityPlan(law=bingham)

    # Verify exact explicit viscous CFL limit from law.maximum_apparent_viscosity().
    mu_max = bingham.maximum_apparent_viscosity()
    expected_dt_cfl = 0.125 * jnp.min(density) * (h**2) / mu_max
    np.testing.assert_allclose(
        float(harmonic.explicit_viscous_step_limit(h, jnp.min(density))),
        float(expected_dt_cfl),
        rtol=1e-14,
    )

    res_harm = harmonic.evaluate(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        execution=execution,
        precision=precision,
    )
    res_dev = deviatoric_plan.evaluate(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        execution=execution,
        precision=precision,
    )
    res_imp = weiler_plan.solve(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        jnp.asarray(1e-4, dtype=jnp.float64),
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        execution=execution,
        precision=precision,
    )

    # Exact linear momentum conservation (sum F == 0 to < 1e-13) and negative viscous power.
    for name, force, diss in (
        ("harmonic", res_harm.force, res_harm.dissipation_rate),
        ("deviatoric", res_dev.force, res_dev.dissipation_rate),
        ("implicit", res_imp.force, res_imp.dissipation_rate),
    ):
        np.testing.assert_allclose(
            np.asarray(jnp.sum(force, axis=0)), 0.0, atol=1e-13, err_msg=name
        )
        assert float(diss) > 0.0, name

    assert float(res_harm.positive_power_defect) == pytest.approx(0.0, abs=1e-15)
    assert float(res_dev.positive_power_defect) == pytest.approx(0.0, abs=1e-15)
    assert float(jnp.sum(velocity * res_harm.force)) < 0.0
    assert float(jnp.sum(velocity * res_dev.force)) < 0.0
    assert float(jnp.sum(res_imp.velocity * res_imp.force)) < 0.0
    assert bool(res_imp.converged) and bool(res_imp.successful)


def test_poiseuille_2d_and_bingham_couette_3d_with_sharp_viscosity_jump() -> None:
    # 2D periodic Kolmogorov/Poiseuille mode: verify directional agreement & parity across plans.
    (
        particles_2d,
        pos_2d,
        pairs_2d,
        geom_2d,
        phys_2d,
        kernel_2d,
        h_2d,
        exec_p,
        prec_p,
    ) = _periodic_particle_cloud(2, 12, jitter=0.0, smoothing_factor=1.5)
    rho_2d = jnp.full((particles_2d.capacity,), 1000.0, dtype=jnp.float64)
    vel_2d = jnp.stack(
        (jnp.sin(2.0 * np.pi * pos_2d[:, 1]), jnp.zeros_like(pos_2d[:, 0])),
        axis=-1,
    )
    mu_val = 5.0
    law_2d = GeneralizedNewtonianLaw(
        "power-law", 1.0, consistency_pa_s_n=mu_val, power_index=1.0
    )
    f_harm = (
        HarmonicApparentViscosityPlan(law_2d)
        .evaluate(
            particles_2d,
            pairs_2d,
            geom_2d,
            vel_2d,
            rho_2d,
            kernel=kernel_2d,
            smoothing_length=h_2d,
            physical_pairs=phys_2d,
            execution=exec_p,
            precision=prec_p,
        )
        .force
    )
    f_dev = (
        DeviatoricStressDivergencePlan(law_2d)
        .evaluate(
            particles_2d,
            pairs_2d,
            geom_2d,
            vel_2d,
            rho_2d,
            kernel=kernel_2d,
            smoothing_length=h_2d,
            physical_pairs=phys_2d,
            execution=exec_p,
            precision=prec_p,
        )
        .force
    )
    res_imp = ImplicitWeilerViscosityPlan(dynamic_viscosity=mu_val).solve(
        particles_2d,
        pairs_2d,
        geom_2d,
        vel_2d,
        rho_2d,
        jnp.asarray(1e-6, dtype=jnp.float64),
        kernel=kernel_2d,
        smoothing_length=h_2d,
        physical_pairs=phys_2d,
        execution=exec_p,
        precision=prec_p,
    )
    # Analytical continuum force: m_i * (mu / rho) * d^2(sin(2 pi y))/dy^2 = -m_i*(mu/rho)*(2pi)^2*v_x
    analytical_ax = -(mu_val / 1000.0) * (2.0 * np.pi) ** 2 * vel_2d[:, 0]
    for acc_x in (
        f_harm[:, 0] / particles_2d.safe_masses,
        f_dev[:, 0] / particles_2d.safe_masses,
        res_imp.force[:, 0] / particles_2d.safe_masses,
    ):
        # All three formulations must closely match analytical sinusoidal viscous decay.
        cosine_sim = float(jnp.sum(acc_x * analytical_ax)) / float(
            jnp.linalg.norm(acc_x) * jnp.linalg.norm(analytical_ax)
        )
        assert cosine_sim > 0.995
        rel_err = float(
            jnp.linalg.norm(acc_x - analytical_ax) / jnp.linalg.norm(analytical_ax)
        )
        assert rel_err < 0.2

    # 3D Bingham Couette flow with a sharp 1000x layered viscosity jump across z = 0.5.
    (
        particles_3d,
        pos_3d,
        pairs_3d,
        geom_3d,
        phys_3d,
        kernel_3d,
        h_3d,
        exec_3d,
        prec_3d,
    ) = _periodic_particle_cloud(3, 4, jitter=0.05, smoothing_factor=1.5)
    rho_3d = jnp.full((particles_3d.capacity,), 1000.0, dtype=jnp.float64)
    vel_3d = jnp.stack(
        (
            0.5 * jnp.sin(2.0 * np.pi * pos_3d[:, 2]),
            jnp.zeros_like(pos_3d[:, 0]),
            jnp.zeros_like(pos_3d[:, 0]),
        ),
        axis=-1,
    )
    mu_jump = jnp.where(pos_3d[:, 2] < 0.5, 0.05, 50.0)
    bingham_3d = GeneralizedNewtonianLaw(
        "bingham",
        1.0,
        consistency_pa_s_n=1.0,
        yield_stress_pa=2.0,
        regularization_s=15.0,
    )
    harm_3d = HarmonicApparentViscosityPlan(bingham_3d).evaluate(
        particles_3d,
        pairs_3d,
        geom_3d,
        vel_3d,
        rho_3d,
        kernel=kernel_3d,
        smoothing_length=h_3d,
        physical_pairs=phys_3d,
        apparent_viscosity=mu_jump,
        execution=exec_3d,
        precision=prec_3d,
    )
    imp_3d = ImplicitWeilerViscosityPlan(law=bingham_3d, use_block_jacobi=True).solve(
        particles_3d,
        pairs_3d,
        geom_3d,
        vel_3d,
        rho_3d,
        jnp.asarray(1e-3, dtype=jnp.float64),
        kernel=kernel_3d,
        smoothing_length=h_3d,
        physical_pairs=phys_3d,
        dynamic_viscosity=mu_jump,
        execution=exec_3d,
        precision=prec_3d,
    )
    np.testing.assert_allclose(
        np.asarray(jnp.sum(harm_3d.force, axis=0)), 0.0, atol=1e-13
    )
    np.testing.assert_allclose(np.asarray(jnp.sum(imp_3d.force, axis=0)), 0.0, atol=1e-13)
    assert float(harm_3d.dissipation_rate) > 0.0
    assert float(imp_3d.dissipation_rate) > 0.0
    assert bool(imp_3d.converged) and bool(imp_3d.successful)
    # In the high-viscosity upper half, implicit damping reduces velocity amplitude more strongly
    # than in the low-viscosity lower half while preserving harmonic stress continuity.
    low_ratio = float(
        jnp.linalg.norm(imp_3d.velocity[pos_3d[:, 2] < 0.5, 0])
        / jnp.linalg.norm(vel_3d[pos_3d[:, 2] < 0.5, 0])
    )
    high_ratio = float(
        jnp.linalg.norm(imp_3d.velocity[pos_3d[:, 2] >= 0.5, 0])
        / jnp.linalg.norm(vel_3d[pos_3d[:, 2] >= 0.5, 0])
    )
    assert high_ratio < low_ratio < 1.0


def test_deviatoric_stress_sps_les_mu_i_viscoelastic_and_wall_shear() -> None:
    (
        particles,
        position,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _periodic_particle_cloud(3, 4, jitter=0.05, smoothing_factor=1.5, periodic=False)
    density = jnp.full((particles.capacity,), 1200.0, dtype=jnp.float64)
    corr = sph_first_order_correction(
        SPHFirstOrderGradientCorrectionPlan(regularization_mode="cubic-ridge"),
        particles,
        density,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
    )
    # Pure simple shear v_x = gamma_dot * y so S'_xy = S'_yx = gamma_dot / 2, |S'| = gamma_dot.
    gamma_dot = 4.0
    velocity = jnp.stack(
        (
            gamma_dot * position[:, 1],
            jnp.zeros_like(position[:, 0]),
            jnp.zeros_like(position[:, 0]),
        ),
        axis=-1,
    )
    kin = sph_velocity_gradient(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        correction=corr,
        execution=execution,
        precision=precision,
    )

    # Corrected Smagorinsky / SPS-LES: full tau_sps = 2 * rho * (C_s * Delta)^2 * |S'| * S'
    # (Dalrymple & Rogers 2006 / Lo & Shao 2002; no 2/3-factor under-prediction).
    cs = 0.12
    delta = 0.25
    sps_plan = DeviatoricStressDivergencePlan(smagorinsky_constant=cs, filter_width=delta)
    tau_sps = sps_plan.stress_tensor(kin, density)
    interior = jnp.all((position > 0.2) & (position < 0.8), axis=-1)
    expected_nu_t = (cs * delta) ** 2 * gamma_dot
    # S'_xy = gamma_dot / 2 => tau_xy = 2 * rho * nu_t * (gamma_dot / 2) = rho * nu_t * gamma_dot.
    expected_tau_xy = 1200.0 * expected_nu_t * gamma_dot
    np.testing.assert_allclose(
        np.asarray(tau_sps[interior, 0, 1]),
        expected_tau_xy,
        rtol=1e-10,
        atol=1e-10,
    )
    # Explicitly confirm it is NOT the erroneous (2/3)-underpredicted value.
    assert not np.allclose(
        np.asarray(tau_sps[interior, 0, 1]),
        (2.0 / 3.0) * expected_tau_xy,
        rtol=0.1,
    )

    # Mu(I) granular rheology integration.
    mu_i_law = MuILaw(regularization="none")
    mu_i_params = MuIParameters(0.38, 0.64, 0.279, 0.002, 2500.0)
    pressure = jnp.full((particles.capacity,), 5000.0, dtype=jnp.float64)
    mu_i_plan = DeviatoricStressDivergencePlan(mu_i_law, maximum_viscosity_pa_s=1e4)
    mu_i_res = mu_i_plan.evaluate(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        pressure=pressure,
        mu_i_parameters=mu_i_params,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(
        np.asarray(jnp.sum(mu_i_res.force, axis=0)), 0.0, atol=1e-11
    )
    assert float(mu_i_res.dissipation_rate) > 0.0
    harm_mu_i = HarmonicApparentViscosityPlan(
        mu_i_law, maximum_viscosity_pa_s=1e4
    ).evaluate(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        pressure=pressure,
        mu_i_parameters=mu_i_params,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(
        np.asarray(jnp.sum(harm_mu_i.force, axis=0)), 0.0, atol=1e-11
    )
    assert float(harm_mu_i.dissipation_rate) > 0.0
    assert float(harm_mu_i.positive_power_defect) == pytest.approx(0.0, abs=1e-15)

    # Viscoelastic Oldroyd-B law (solvent + polymeric conformation tensor).
    ve_law = ViscoelasticLaw(
        "oldroyd-b", polymer_viscosity_pa_s=3.0, relaxation_time_s=0.5
    )
    ve_plan = DeviatoricStressDivergencePlan(ve_law, solvent_viscosity_pa_s=1.0)
    conformation = jnp.broadcast_to(
        jnp.asarray(
            [[1.4, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
        ),
        (particles.capacity, 3, 3),
    )
    tau_ve = ve_plan.stress_tensor(kin, density, conformation=conformation)
    tau_ve_direct = ve_plan.stress_tensor(
        kin, density, polymer_stress=ve_law.stress(conformation)
    )
    np.testing.assert_allclose(np.asarray(tau_ve), np.asarray(tau_ve_direct), rtol=1e-13)

    # Non-Newtonian wall shear contribution on sph_deviatoric_stress_divergence.
    wall_shear = NonNewtonianWallShearState(
        position[:, 1],
        jnp.broadcast_to(jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64), position.shape),
        jnp.zeros_like(position),
        velocity,
        jnp.full((particles.capacity,), 10.0, dtype=jnp.float64),
        support_radius=0.5,
    )
    force_free = sph_deviatoric_stress_divergence(
        particles,
        pairs,
        geometry,
        tau_sps,
        density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        execution=execution,
        precision=precision,
    )
    force_wall = sph_deviatoric_stress_divergence(
        particles,
        pairs,
        geometry,
        tau_sps,
        density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        wall_shear=wall_shear,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(np.asarray(jnp.sum(force_free, axis=0)), 0.0, atol=1e-12)
    wall_delta = force_wall - force_free
    # Wall drag opposes +x fluid velocity near y < 0.5 and vanishes for y >= 0.5.
    assert float(jnp.sum(wall_delta * velocity)) < 0.0
    np.testing.assert_allclose(
        np.asarray(wall_delta[position[:, 1] >= 0.5]), 0.0, atol=1e-15
    )


# ---------------------------------------------------------------------------
# 4. ImplicitWeilerViscosityPlan: 100x CFL, Block-Jacobi, 4-Point SDF Wall, AD
# ---------------------------------------------------------------------------


def test_implicit_weiler_100x_cfl_stability_block_jacobi_and_gmres_parity() -> None:
    (
        particles,
        position,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _periodic_particle_cloud(
        2, 7, jitter=0.1, smoothing_factor=1.5, nonuniform_mass=True
    )
    density = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)
    # High-contrast variable viscosity (1000x jump simulating Bingham plug vs yielded zone).
    mu_field = jnp.where(
        (position[:, 0] > 0.3) & (position[:, 0] < 0.7),
        500.0,
        0.5,
    )
    velocity = jnp.stack(
        (
            jnp.sin(2.0 * np.pi * position[:, 1])
            + 0.3 * jnp.cos(2.0 * np.pi * position[:, 0]),
            0.4 * jnp.sin(2.0 * np.pi * position[:, 0]),
        ),
        axis=-1,
    )
    # Explicit viscous CFL timestep: 0.125 * rho * h^2 / mu_max.
    dt_visc_explicit = 0.125 * 1000.0 * (h**2) / float(jnp.max(mu_field))
    dt_100x = jnp.asarray(100.0 * dt_visc_explicit, dtype=jnp.float64)

    plan_pcg = ImplicitWeilerViscosityPlan(
        solver="cg",
        use_block_jacobi=True,
        relative_tolerance=1e-11,
        absolute_tolerance=1e-13,
        maximum_iterations=400,
    )
    plan_cg = ImplicitWeilerViscosityPlan(
        solver="cg",
        use_block_jacobi=False,
        relative_tolerance=1e-11,
        absolute_tolerance=1e-13,
        maximum_iterations=400,
    )
    plan_gmres = ImplicitWeilerViscosityPlan(
        solver="gmres",
        use_block_jacobi=True,
        relative_tolerance=1e-11,
        absolute_tolerance=1e-13,
        maximum_iterations=400,
    )

    # Verify exact symmetry and SPDness of WeilerViscosityLinearOperator and BlockJacobi blocks.
    operator, _ = plan_pcg.build_operator(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        dt_100x,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        dynamic_viscosity=mu_field,
        execution=execution,
        precision=precision,
    )
    basis = jnp.eye(velocity.size, dtype=jnp.float64)
    dense = jax.vmap(lambda e: operator.mv(e.reshape(velocity.shape)).reshape((-1,)))(
        basis
    ).T
    np.testing.assert_allclose(np.asarray(dense), np.asarray(dense.T), atol=1e-12)
    eigs = np.linalg.eigvalsh(np.asarray(dense))
    assert float(np.min(eigs)) > 0.0
    # Verify BlockJacobi diagonal blocks match the exact 2x2 diagonal blocks of materialized A,
    # and PCG matches the exact dense solve at 100x explicit CFL.
    _, rhs = plan_pcg.build_operator(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        dt_100x,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        dynamic_viscosity=mu_field,
        execution=execution,
        precision=precision,
    )
    dense_v_exact = np.linalg.solve(
        np.asarray(dense), np.asarray(rhs).reshape((-1,))
    ).reshape(velocity.shape)
    precond = BlockJacobiViscosityPreconditioner.from_operator(operator)
    for i in range(particles.capacity):
        block = dense[2 * i : 2 * i + 2, 2 * i : 2 * i + 2]
        np.testing.assert_allclose(
            np.asarray(operator.diagonal_blocks[i]),
            np.asarray(block),
            rtol=1e-12,
            atol=1e-13,
        )
    probe = jnp.sin(jnp.arange(particles.capacity * 2, dtype=jnp.float64)).reshape(
        (-1, 2)
    )
    applied = precond.apply(probe)
    expected_applied = jnp.einsum("nij,nj->ni", operator.diagonal_blocks, applied)
    np.testing.assert_allclose(
        np.asarray(expected_applied), np.asarray(probe), rtol=1e-12, atol=1e-12
    )

    res_pcg = plan_pcg.solve(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        dt_100x,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        dynamic_viscosity=mu_field,
        execution=execution,
        precision=precision,
    )
    res_cg = plan_cg.solve(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        dt_100x,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        dynamic_viscosity=mu_field,
        execution=execution,
        precision=precision,
    )
    res_gmres = plan_gmres.solve(
        particles,
        pairs,
        geometry,
        velocity,
        density,
        dt_100x,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        dynamic_viscosity=mu_field,
        execution=execution,
        precision=precision,
    )

    assert bool(res_pcg.converged) and bool(res_pcg.successful)
    assert bool(res_cg.converged) and bool(res_cg.successful)
    assert bool(res_gmres.converged) and bool(res_gmres.successful)

    # Exact BlockJacobi preconditioning strictly reduces CG iteration count vs unpreconditioned.
    assert int(res_pcg.iterations) < int(res_cg.iterations)

    # All solvers converge to the exact dense backward-Euler velocity solution at 100x CFL.
    np.testing.assert_allclose(
        np.asarray(res_pcg.velocity), dense_v_exact, rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(res_pcg.velocity), np.asarray(res_cg.velocity), rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(res_pcg.velocity),
        np.asarray(res_gmres.velocity),
        rtol=1e-9,
        atol=1e-9,
    )

    # Unconditional stability at 100x explicit CFL: kinetic energy strictly decreases and
    # linear momentum is conserved to solver precision.
    ke_before = 0.5 * float(jnp.sum(particles.safe_masses[:, None] * velocity**2))
    ke_after = 0.5 * float(jnp.sum(particles.safe_masses[:, None] * res_pcg.velocity**2))
    assert 0.0 < ke_after < ke_before
    mom_before = jnp.sum(particles.safe_masses[:, None] * velocity, axis=0)
    mom_after = jnp.sum(particles.safe_masses[:, None] * res_pcg.velocity, axis=0)
    np.testing.assert_allclose(np.asarray(mom_after), np.asarray(mom_before), atol=1e-10)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["2d", "3d"])
def test_implicit_weiler_4point_sdf_tangential_wall_and_custom_vjp_grad(
    dimension: int,
) -> None:
    grid_n = 5 if dimension == 2 else 3
    (
        particles,
        position,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _periodic_particle_cloud(
        dimension, grid_n, jitter=0.04, smoothing_factor=1.5, periodic=False
    )
    density = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)
    # Flat horizontal wall at y = 0 with outward unit normal +y.
    wall_dist = position[:, 1]
    normal_vec = np.zeros((dimension,), dtype=np.float64)
    normal_vec[1] = 1.0
    wall_normal = jnp.broadcast_to(
        jnp.asarray(normal_vec, dtype=jnp.float64), position.shape
    )
    wall_vel_vec = np.zeros((dimension,), dtype=np.float64)
    wall_vel_vec[0] = 2.0  # Purely tangential wall velocity along +x.
    wall_velocity = jnp.broadcast_to(
        jnp.asarray(wall_vel_vec, dtype=jnp.float64), position.shape
    )
    boundary = WeilerSDFBoundaryState(wall_dist, wall_normal, wall_velocity)
    plan = ImplicitWeilerViscosityPlan(
        solver="cg",
        use_block_jacobi=True,
        relative_tolerance=1e-12,
        absolute_tolerance=1e-14,
        maximum_iterations=300,
    )
    dt = jnp.asarray(5e-3, dtype=jnp.float64)
    mu_val = jnp.asarray(25.0, dtype=jnp.float64)

    # 1. Fluid at rest next to tangentially moving wall accelerates along +x.
    rest_v = jnp.zeros_like(position)
    res_driven = plan.solve(
        particles,
        pairs,
        geometry,
        rest_v,
        density,
        dt,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        dynamic_viscosity=mu_val,
        boundary=boundary,
        execution=execution,
        precision=precision,
    )
    assert bool(res_driven.converged) and bool(res_driven.successful)
    near_wall = wall_dist < kernel.support_radius(h)
    assert bool(jnp.any(near_wall))
    assert bool(jnp.all(res_driven.velocity[near_wall, 0] > 0.0))
    assert float(jnp.max(res_driven.velocity[:, 0])) <= 2.0 + 1e-12

    # 2. Exact fixed point when fluid already matches wall velocity everywhere.
    res_fixed = plan.solve(
        particles,
        pairs,
        geometry,
        wall_velocity,
        density,
        dt,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        dynamic_viscosity=mu_val,
        boundary=boundary,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(
        np.asarray(res_fixed.velocity), np.asarray(wall_velocity), rtol=1e-11, atol=1e-11
    )

    # 3. Exact implicit-function custom_vjp gradients wrt scalar mu, per-particle mu,
    #    velocity_star, and wall_distance (verified against central finite differences).
    v_init = jnp.sin(3.0 * position)
    weights = jnp.linspace(0.5, 1.5, particles.capacity, dtype=jnp.float64)[:, None]

    def loss_scalar_mu(mu_scalar: Array) -> Array:
        res = plan.solve(
            particles,
            pairs,
            geometry,
            v_init,
            density,
            dt,
            kernel=kernel,
            smoothing_length=h,
            physical_pairs=physical,
            dynamic_viscosity=mu_scalar,
            boundary=boundary,
            execution=execution,
            precision=precision,
        )
        return jnp.sum(weights * res.velocity**2)

    grad_mu_ad = float(jax.jit(jax.grad(loss_scalar_mu))(mu_val))
    eps = 1e-5
    grad_mu_fd = (
        float(loss_scalar_mu(mu_val + eps)) - float(loss_scalar_mu(mu_val - eps))
    ) / (2.0 * eps)
    np.testing.assert_allclose(grad_mu_ad, grad_mu_fd, rtol=1e-6, atol=1e-8)

    mu_vec = jnp.linspace(10.0, 40.0, particles.capacity, dtype=jnp.float64)

    def loss_vec(mu_arr: Array, v_arr: Array, dist_arr: Array) -> Array:
        b = WeilerSDFBoundaryState(dist_arr, wall_normal, wall_velocity)
        res = plan.solve(
            particles,
            pairs,
            geometry,
            v_arr,
            density,
            dt,
            kernel=kernel,
            smoothing_length=h,
            physical_pairs=physical,
            dynamic_viscosity=mu_arr,
            boundary=b,
            execution=execution,
            precision=precision,
        )
        return jnp.sum(weights * res.velocity)

    g_mu_vec, g_v_star, g_dist = jax.jit(jax.grad(loss_vec, argnums=(0, 1, 2)))(
        mu_vec, v_init, wall_dist
    )
    assert jnp.all(jnp.isfinite(g_mu_vec))
    assert jnp.all(jnp.isfinite(g_v_star))
    assert jnp.all(jnp.isfinite(g_dist))

    # Central FD spot-checks across per-particle mu, v_star, and SDF wall distance.
    for idx in (0, particles.capacity // 2):
        e_mu = jnp.zeros_like(mu_vec).at[idx].set(1e-5)
        fd_mu = (
            float(loss_vec(mu_vec + e_mu, v_init, wall_dist))
            - float(loss_vec(mu_vec - e_mu, v_init, wall_dist))
        ) / 2e-5
        np.testing.assert_allclose(float(g_mu_vec[idx]), fd_mu, rtol=1e-6, atol=1e-7)

        e_v = jnp.zeros_like(v_init).at[idx, 0].set(1e-6)
        fd_v = (
            float(loss_vec(mu_vec, v_init + e_v, wall_dist))
            - float(loss_vec(mu_vec, v_init - e_v, wall_dist))
        ) / 2e-6
        np.testing.assert_allclose(float(g_v_star[idx, 0]), fd_v, rtol=1e-6, atol=1e-7)

    near_idx = int(jnp.argmax(near_wall))
    e_d = jnp.zeros_like(wall_dist).at[near_idx].set(1e-6)
    fd_d = (
        float(loss_vec(mu_vec, v_init, wall_dist + e_d))
        - float(loss_vec(mu_vec, v_init, wall_dist - e_d))
    ) / 2e-6
    np.testing.assert_allclose(float(g_dist[near_idx]), fd_d, rtol=1e-5, atol=1e-7)


# ---------------------------------------------------------------------------
# 5. MicropolarSPHPlan (Bender et al. 2017) Conservation & Dissipation
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["2d", "3d"])
def test_micropolar_sph_exact_momentum_angular_momentum_and_dissipation(
    dimension: int,
) -> None:
    grid_n = 5 if dimension == 2 else 3
    (
        particles,
        position,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _periodic_particle_cloud(
        dimension,
        grid_n,
        jitter=0.15,
        smoothing_factor=1.6,
        nonuniform_mass=True,
        periodic=False,
    )
    density = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)
    plan = MicropolarSPHPlan(
        vortex_viscosity=0.08,
        spin_viscosity=0.02,
        micro_inertia=0.15,
        kinematic_viscosity=0.04,
    )
    rng = np.random.default_rng(42 + dimension)
    velocity = jnp.asarray(
        rng.normal(0.0, 1.0, size=(particles.capacity, dimension)), dtype=jnp.float64
    )
    omega_shape = (particles.capacity,) if dimension == 2 else (particles.capacity, 3)
    omega = jnp.asarray(rng.normal(0.0, 2.0, size=omega_shape), dtype=jnp.float64)

    result = jax.jit(
        lambda v, w: plan.evaluate(
            particles,
            pairs,
            geometry,
            position,
            v,
            w,
            density,
            kernel=kernel,
            smoothing_length=h,
            physical_pairs=physical,
            execution=execution,
            precision=precision,
        )
    )(velocity, omega)

    # Exact linear momentum conservation (machine precision) and total angular momentum (< 1e-12).
    force_scale = float(jnp.sum(jnp.linalg.norm(result.force, axis=-1)))
    assert float(jnp.linalg.norm(result.net_force)) / force_scale < 1e-14
    np.testing.assert_allclose(np.asarray(result.net_force), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(result.net_total_torque), 0.0, atol=1e-12)
    assert float(result.dissipation_rate) > 0.0
    assert float(result.positive_power_defect) == pytest.approx(0.0, abs=1e-15)

    # Verify symplectic Euler integration preserves linear + total angular momentum across steps
    # and strictly decreases total kinetic (translational + spin) energy.
    dt = 1e-3
    l_initial = plan.total_angular_momentum(particles, position, velocity, omega)
    p_initial = jnp.sum(particles.safe_masses[:, None] * velocity, axis=0)
    e_prev = float(plan.kinetic_energy(particles, velocity, omega))

    pos_cur, vel_cur, omega_cur = position, velocity, omega
    for _ in range(5):
        geom_cur = particle_pair_geometry(pos_cur, pairs)
        phys_cur = geom_cur.valid & (geom_cur.distance < kernel.support_radius(h))
        res_cur = plan.evaluate(
            particles,
            pairs,
            geom_cur,
            pos_cur,
            vel_cur,
            omega_cur,
            density,
            kernel=kernel,
            smoothing_length=h,
            physical_pairs=phys_cur,
            execution=execution,
            precision=precision,
        )
        vel_cur = vel_cur + dt * res_cur.linear_acceleration
        omega_cur = omega_cur + dt * res_cur.angular_acceleration
        pos_cur = pos_cur + dt * vel_cur
        e_now = float(plan.kinetic_energy(particles, vel_cur, omega_cur))
        assert e_now < e_prev
        e_prev = e_now

    l_final = plan.total_angular_momentum(particles, pos_cur, vel_cur, omega_cur)
    p_final = jnp.sum(particles.safe_masses[:, None] * vel_cur, axis=0)
    np.testing.assert_allclose(np.asarray(p_final), np.asarray(p_initial), atol=1e-12)
    np.testing.assert_allclose(np.asarray(l_final), np.asarray(l_initial), atol=1e-12)

    # Exact rigid-body rotation equilibrium: zero force, zero torque, zero dissipation.
    if dimension == 2:
        w_rig = jnp.full((particles.capacity,), 1.5, dtype=jnp.float64)
        v_rig = jnp.stack((-1.5 * position[:, 1], 1.5 * position[:, 0]), axis=-1)
    else:
        w_vec = jnp.asarray([0.7, -1.1, 0.4], dtype=jnp.float64)
        w_rig = jnp.broadcast_to(w_vec, (particles.capacity, 3))
        v_rig = jnp.cross(w_rig, position)
    res_rig = plan.evaluate(
        particles,
        pairs,
        geometry,
        position,
        v_rig,
        w_rig,
        density,
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        execution=execution,
        precision=precision,
    )
    np.testing.assert_allclose(np.asarray(res_rig.force), 0.0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(res_rig.torque), 0.0, atol=1e-13)
    assert float(res_rig.dissipation_rate) == pytest.approx(0.0, abs=1e-14)


# ---------------------------------------------------------------------------
# 6. GMLSDeviatoricStressOperator: Exact Polynomial Recovery & Defect Ledger
# ---------------------------------------------------------------------------


def _analytic_polynomial_stress_div_2d(
    pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quadratic compressible velocity & quadratic viscosity with exact div(2 mu D')."""
    x, y = pts[:, 0], pts[:, 1]
    # v_x = 0.7 x^2 - 0.5 x y + 1.2 y^2 + 0.3 x - 0.4 y + 0.1
    # v_y = -0.4 x^2 + 0.9 x y + 0.6 y^2 - 0.2 x + 0.8 y - 0.5
    vx = 0.7 * x**2 - 0.5 * x * y + 1.2 * y**2 + 0.3 * x - 0.4 * y + 0.1
    vy = -0.4 * x**2 + 0.9 * x * y + 0.6 * y**2 - 0.2 * x + 0.8 * y - 0.5
    v = np.stack((vx, vy), axis=-1)

    dvx_dx = 1.4 * x - 0.5 * y + 0.3
    dvx_dy = -0.5 * x + 2.4 * y - 0.4
    dvy_dx = -0.8 * x + 0.9 * y - 0.2
    dvy_dy = 0.9 * x + 1.2 * y + 0.8
    div_v = dvx_dx + dvy_dy
    d_xx = dvx_dx - 0.5 * div_v
    d_yy = dvy_dy - 0.5 * div_v
    d_xy = 0.5 * (dvx_dy + dvy_dx)

    lap_vx = np.full_like(x, 1.4 + 2.4)
    lap_vy = np.full_like(x, -0.8 + 1.2)

    # Spatially varying quadratic viscosity mu(x, y) > 0 everywhere on [0, 1]^2.
    mu = 2.0 + 1.3 * x - 0.7 * y + 0.5 * x**2 + 0.4 * x * y + 0.6 * y**2
    dmu_dx = 1.3 + 1.0 * x + 0.4 * y
    dmu_dy = -0.7 + 0.4 * x + 1.2 * y

    # In 2D: 1 - 2/d == 0, so div(2 mu D') = mu * lap(v) + 2 D' @ grad(mu).
    s_x = mu * lap_vx + 2.0 * (d_xx * dmu_dx + d_xy * dmu_dy)
    s_y = mu * lap_vy + 2.0 * (d_xy * dmu_dx + d_yy * dmu_dy)
    return v, mu, np.stack((s_x, s_y), axis=-1)


def _analytic_polynomial_stress_div_3d(
    pts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quadratic compressible 3D velocity & linear viscosity with exact div(2 mu D')."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    vx = 0.6 * x**2 - 0.4 * x * y + 0.5 * y**2 + 0.3 * z**2 + 0.2 * x * z + 0.1 * y
    vy = -0.3 * x**2 + 0.8 * y**2 + 0.7 * x * y - 0.5 * y * z + 0.4 * z**2 - 0.2 * z
    vz = 0.4 * x**2 - 0.6 * y**2 + 0.9 * z**2 + 0.5 * x * z + 0.3 * y * z + 0.2 * x
    v = np.stack((vx, vy, vz), axis=-1)

    g = np.zeros((pts.shape[0], 3, 3), dtype=np.float64)
    g[:, 0, 0] = 1.2 * x - 0.4 * y + 0.2 * z
    g[:, 0, 1] = -0.4 * x + 1.0 * y + 0.1
    g[:, 0, 2] = 0.2 * x + 0.6 * z
    g[:, 1, 0] = -0.6 * x + 0.7 * y
    g[:, 1, 1] = 0.7 * x + 1.6 * y - 0.5 * z
    g[:, 1, 2] = -0.5 * y + 0.8 * z - 0.2
    g[:, 2, 0] = 0.8 * x + 0.5 * z + 0.2
    g[:, 2, 1] = -1.2 * y + 0.3 * z
    g[:, 2, 2] = 0.5 * x + 0.3 * y + 1.8 * z

    div_v = g[:, 0, 0] + g[:, 1, 1] + g[:, 2, 2]
    d_sym = 0.5 * (g + np.swapaxes(g, -1, -2))
    d_dev = d_sym - (div_v / 3.0)[:, None, None] * np.eye(3, dtype=np.float64)[None, :, :]

    lap_v = np.broadcast_to(
        np.asarray(
            [1.2 + 1.0 + 0.6, -0.6 + 1.6 + 0.8, 0.8 - 1.2 + 1.8], dtype=np.float64
        ),
        v.shape,
    )
    # div(v) = (1.2+0.7+0.5) x + (-0.4+1.6+0.3) y + (0.2-0.5+1.8) z = 2.4 x + 1.5 y + 1.5 z
    grad_div = np.broadcast_to(
        np.asarray([2.4, 1.5, 1.5], dtype=np.float64),
        v.shape,
    )

    # Linear viscosity mu(x, y, z) = 3.0 + 1.1 x - 0.8 y + 0.6 z (strictly > 0 on [0, 1]^3).
    mu = 3.0 + 1.1 * x - 0.8 * y + 0.6 * z
    grad_mu = np.broadcast_to(np.asarray([1.1, -0.8, 0.6], dtype=np.float64), v.shape)

    # In 3D: 1 - 2/3 = 1/3, testing compressible grad(div v) term directly!
    s = mu[:, None] * (lap_v + (1.0 / 3.0) * grad_div) + 2.0 * np.einsum(
        "nab,nb->na", d_dev, grad_mu
    )
    return v, mu, s


@pytest.mark.parametrize("dimension", [2, 3], ids=["2d", "3d"])
@pytest.mark.parametrize(
    "regularization", ["none", "cubic-ridge"], ids=["svd", "cubic-ridge"]
)
def test_gmls_deviatoric_stress_exact_polynomial_recovery_and_ledger(
    dimension: int,
    regularization: str,
) -> None:
    if dimension == 2:
        pts, neighborhood = _meshfree_cloud(2, 6, neighbors=14)
        v_np, mu_np, expected_s = _analytic_polynomial_stress_div_2d(pts)
        visc_degree = 2
    else:
        pts, neighborhood = _meshfree_cloud(3, 4, neighbors=24)
        v_np, mu_np, expected_s = _analytic_polynomial_stress_div_3d(pts)
        visc_degree = 1

    operator = GMLSDeviatoricStressOperator(
        neighborhood,
        pts,
        viscosity_polynomial_degree=visc_degree,
        regularization="cubic-ridge" if regularization == "cubic-ridge" else "none",
    )
    volumes = jnp.full((pts.shape[0],), 1.0 / pts.shape[0], dtype=jnp.float64)
    result = jax.jit(
        lambda vel, mu: operator.evaluate(vel, apparent_viscosity=mu, volumes=volumes)
    )(jnp.asarray(v_np, dtype=jnp.float64), jnp.asarray(mu_np, dtype=jnp.float64))

    assert bool(result.successful)
    assert isinstance(result.ledger, MomentumDefectLedger)
    assert bool(result.ledger.finite)
    assert int(result.ledger.refused_rows) == 0
    assert float(result.ledger.maximum_condition_estimate) > 0.0
    assert np.isfinite(float(result.ledger.relative_momentum_defect))
    assert float(result.ledger.relative_momentum_defect) >= 0.0
    np.testing.assert_allclose(
        np.asarray(result.ledger.net_force),
        np.sum(np.asarray(result.force), axis=0),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(result.stress_divergence),
        expected_s,
        rtol=1e-10,
        atol=1e-10,
    )


def test_gmls_deviatoric_stress_generalized_newtonian_law_and_refresh() -> None:
    pts, neighborhood = _meshfree_cloud(2, 6, neighbors=14)
    x, y = pts[:, 0], pts[:, 1]
    # Quadratic Poiseuille-like shear on y in [0, 1] with positive shear rate gamma_dot(y) = 2 y + 1 > 0.
    # For power-law n=2 (dilatant), mu(gamma_dot) = K * gamma_dot = K * (2 y + 1) is linear in y,
    # so GMLS recovers the full nonlinear div(2 mu(gamma_dot) D') EXACTLY to < 1e-10!
    k_consistency = 3.5
    law_n2 = GeneralizedNewtonianLaw(
        "power-law", 1.0, consistency_pa_s_n=k_consistency, power_index=2.0
    )
    vx = y**2 + y
    vy = np.zeros_like(x)
    velocity = jnp.asarray(np.stack((vx, vy), axis=-1), dtype=jnp.float64)

    # Exact: tau_xy = mu * (dv_x/dy) = K * (2y+1)^2 => d(tau_xy)/dy = 4 K (2y + 1).
    expected_sx = 4.0 * k_consistency * (2.0 * y + 1.0)
    expected = np.stack((expected_sx, np.zeros_like(x)), axis=-1)

    for reg in ("none", "cubic-ridge"):
        op = GMLSDeviatoricStressOperator(
            neighborhood,
            pts,
            law=law_n2,
            viscosity_polynomial_degree=1 if reg == "cubic-ridge" else 2,
            regularization=reg,
        )
        res = op.evaluate(velocity)
        assert bool(res.successful)
        np.testing.assert_allclose(
            np.asarray(res.stress_divergence), expected, rtol=1e-10, atol=1e-10
        )

    # Bingham Papanastasiou rheology + stencil refresh within trust margin.
    bingham = GeneralizedNewtonianLaw(
        "bingham",
        1.0,
        consistency_pa_s_n=2.0,
        yield_stress_pa=4.0,
        regularization_s=10.0,
        yield_regularization="papanastasiou",
    )
    op_bingham = GMLSDeviatoricStressOperator(
        neighborhood,
        pts,
        law=bingham,
        policy=LocalStencilPolicy(
            approximation="gmls", polynomial_degree=2, weight_kernel="wendland-c2"
        ),
        regularization="cubic-ridge",
    )
    margin = float(jnp.min(neighborhood.trust_margin))
    moved = jnp.asarray(pts, dtype=jnp.float64) + jnp.asarray(
        0.1 * margin, dtype=jnp.float64
    )
    refreshed, accepted = op_bingham.refresh(moved)
    assert bool(accepted)
    res_bingham = refreshed.evaluate(velocity)
    assert bool(res_bingham.successful)
    assert jnp.all(jnp.isfinite(res_bingham.stress_divergence))
    assert float(res_bingham.ledger.maximum_condition_estimate) > 0.0
    assert bool(res_bingham.ledger.finite)

    # Check WendlandC4 kernel compatibility with SPH velocity gradient.
    particles, pos, pairs, geom, phys, _, h, exec_p, prec_p = _periodic_particle_cloud(
        2, 5, smoothing_factor=1.5
    )
    c4_kernel = WendlandC4SPHKernel(2)
    c4_state = sph_velocity_gradient(
        particles,
        pairs,
        geom,
        jnp.ones_like(pos),
        jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64),
        kernel=c4_kernel,
        smoothing_length=h,
        physical_pairs=phys,
        execution=exec_p,
        precision=prec_p,
    )
    np.testing.assert_allclose(np.asarray(c4_state.velocity_gradient), 0.0, atol=1e-14)


# ---------------------------------------------------------------------------
# 7. Wave 1 Audit Regression Tests (Weiler Moving-Wall Dissipation, Safe Mu Cap, GMLS vel_ok)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_implicit_weiler_moving_wall_dissipation_nonnegative_and_safe_mu_cap_ad() -> None:
    (
        particles,
        position,
        pairs,
        geometry,
        physical,
        kernel,
        h,
        execution,
        precision,
    ) = _periodic_particle_cloud(2, 5, jitter=0.04, smoothing_factor=1.5, periodic=False)
    density = jnp.full((particles.capacity,), 1000.0, dtype=jnp.float64)
    wall_normal = jnp.broadcast_to(
        jnp.asarray([0.0, 1.0], dtype=jnp.float64), position.shape
    )
    wall_velocity = jnp.broadcast_to(
        jnp.asarray([2.0, 0.0], dtype=jnp.float64), position.shape
    )
    boundary = WeilerSDFBoundaryState(position[:, 1], wall_normal, wall_velocity)
    plan = ImplicitWeilerViscosityPlan(
        solver="cg",
        use_block_jacobi=True,
        relative_tolerance=1e-12,
        absolute_tolerance=1e-14,
        maximum_iterations=300,
    )
    # Quiescent fluid driven by a tangentially moving wall: wall power v . F > 0,
    # yet true internal viscous dissipation MUST remain strictly >= 0!
    res = plan.solve(
        particles,
        pairs,
        geometry,
        jnp.zeros_like(position),
        density,
        jnp.asarray(5e-3, dtype=jnp.float64),
        kernel=kernel,
        smoothing_length=h,
        physical_pairs=physical,
        dynamic_viscosity=jnp.asarray(25.0, dtype=jnp.float64),
        boundary=boundary,
        execution=execution,
        precision=precision,
    )
    assert bool(res.converged) and bool(res.successful)
    assert float(jnp.sum(res.velocity * res.force)) > 0.0
    assert float(res.dissipation_rate) > 0.0

    # Singular shear-thinning power-law (n = 0.5 -> mu = inf at gamma_dot = 0) with cap:
    # reverse-mode AD through HarmonicApparentViscosityPlan at v = 0 MUST stay finite!
    singular_law = GeneralizedNewtonianLaw(
        "power-law", 1.0, consistency_pa_s_n=2.0, power_index=0.5
    )
    capped_plan = HarmonicApparentViscosityPlan(
        singular_law, maximum_viscosity_pa_s=100.0
    )

    def viscous_energy(vel: Array) -> Array:
        out = capped_plan.evaluate(
            particles,
            pairs,
            geometry,
            vel,
            density,
            kernel=kernel,
            smoothing_length=h,
            physical_pairs=physical,
            execution=execution,
            precision=precision,
        )
        return jnp.sum(out.force**2)

    grad_zero = jax.grad(viscous_energy)(jnp.zeros_like(position))
    assert bool(jnp.all(jnp.isfinite(grad_zero)))


def test_gmls_cubic_ridge_quadratic_viscosity_propagates_refused_velocity_stencils() -> (
    None
):
    # Degenerate collinear 2D points: quadratic velocity stencils (degree 2) fail rank/conditioning,
    # while cubic-ridge linear viscosity gradient succeeds. Refused velocity rows MUST NOT be masked!
    xs = np.linspace(0.0, 1.0, 10, dtype=np.float64)
    pts = np.stack((xs, np.zeros_like(xs)), axis=-1)
    neighborhood = MeshfreeNeighborhoodPlan(pts, 7).prepare()
    op = GMLSDeviatoricStressOperator(
        neighborhood,
        pts,
        policy=LocalStencilPolicy(
            approximation="gmls", polynomial_degree=2, acceptance="mask"
        ),
        viscosity_polynomial_degree=2,
        regularization="cubic-ridge",
    )
    velocity = jnp.asarray(np.stack((xs**2, xs), axis=-1), dtype=jnp.float64)
    mu = jnp.full((pts.shape[0],), 2.0, dtype=jnp.float64)
    res = op.evaluate(velocity, apparent_viscosity=mu)
    assert not bool(res.successful)
    assert int(res.ledger.refused_rows) > 0
