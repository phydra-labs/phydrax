#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Wave-2 MPM & FLIP unification tests.

Covers:
1. Total Lagrangian MPM (TLMPM): 90°/180° rigid rotation objectivity, exact
   singular-value CFL via phydrax.linalg, patch/wave conservation ledger, and
   implicit backward-Euler Newton-Krylov convergence.
2. AFLIP & ASFLIP MPM transfers and staggered MAC-APIC / MAC-ASFlip transfers.
3. Open-domain BoundaryModifiedBSplineBasis (quadratic & cubic) and
   QuadraticBernsteinBasis with zero ghost cells.
4. FusedG2P2GMPMSchedule delayed 32-bit block-bucket gather and
   phydrax_mpm_block_arena_scatter primitive parity, AD, batching, and identity.
5. MPMDistributedPlan sparse halo-first boundary exchange parity and payload
   reduction.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax._src.state import discharge

import phydrax as phx
from phydrax._identity import execution_metadata_payload
from phydrax.discretization.finite_volume import MACExactSDFMeasurePlan
from phydrax.discretization.flip import (
    FLIPParticleTransferPlan,
    MACAffineGridToParticleResult,
)
from phydrax.discretization.mpm import (
    AFLIPTransferPlan,
    APICTransferPlan,
    apply_velocity_transfer,
    ASFLIPTransferPlan,
    block_arena_scatter,
    BlockSparseMPMNodalStoragePlan,
    boundary_halo_mask,
    build_apic_route_payload,
    compute_block_bucket_keys,
    exchange_block_halo,
    exchange_halo_first,
    ExplicitMPMMethodPlan,
    FLIPTransferPlan,
    FusedG2P2GMPMSchedule,
    gather_apic,
    MPMDistributedPlan,
    MPMGeometryPlan,
    MPMNodalFieldPlan,
    PICAdvectionPlan,
    PICTransferPlan,
    PreparedMPMDynamics,
    PreparedTotalLagrangianMPM,
    PrescribedGridVelocityPlan,
    singular_value_cfl,
    TotalLagrangianMPMPlan,
    TransferredVelocityAdvectionPlan,
    USFMPMSchedule,
    USLMPMSchedule,
)
from phydrax.discretization.mpm._moments_native import (
    _arena_mosaic_kernel,
    _block_arena_p,
)
from phydrax.discretization.splatting import (
    BoundaryModifiedBSplineBasis,
    QuadraticBernsteinBasis,
    TensorBSplineSplatAssignment,
    UniformGIMPSplatAssignment,
)
from phydrax.equations import compile_flip_problem, FLIPProblemIR
from phydrax.geometry import (
    exact_signed_distance_certificate,
    ExactSDFEnclosureCertificate,
)
from phydrax.solver import ImplicitMPMMethodPlan


pytestmark = pytest.mark.strict_jax


def _independent_apic_angular_momentum_2d(
    position: Array,
    velocity: Array,
    affine: Array,
    mass: Array,
    routes: phx.discretization.ParticleGridSplatState,
    active: Array,
) -> Array:
    """Independent 2D orbital + APIC spin angular momentum oracle."""
    orbital = jnp.sum(
        jnp.where(
            active,
            mass * (position[:, 0] * velocity[:, 1] - position[:, 1] * velocity[:, 0]),
            jnp.zeros((), dtype=position.dtype),
        )
    )
    offsets = routes.route_offsets
    route_vel = jnp.einsum("pij,prj->pri", affine, offsets)
    weights = jnp.where(
        active[:, None] & routes.stencil.valid,
        routes.stencil.weights,
        jnp.zeros((), dtype=position.dtype),
    )
    route_mom = (mass[:, None] * weights)[..., None] * route_vel
    spin = jnp.sum(
        offsets[..., 0] * route_mom[..., 1] - offsets[..., 1] * route_mom[..., 0]
    )
    return orbital + spin


def _bounded_grid(
    points: int, dimension: int, upper: float = 1.0
) -> phx.discretization.PreparedTensorGrid:
    axes = tuple(
        phx.discretization.UniformAxisSpec(points, periodic=False, endpoint=True)
        for _ in range(dimension)
    )
    return phx.discretization.TensorGridPlan(
        axes, axis_names=tuple("xyz"[:dimension])
    ).prepare(
        jnp.stack(
            (
                jnp.zeros((dimension,), dtype=jnp.float64),
                jnp.full((dimension,), upper, dtype=jnp.float64),
            )
        )
    )


def _periodic_grid(points: int, dimension: int) -> phx.discretization.PreparedTensorGrid:
    axes = tuple(
        phx.discretization.UniformAxisSpec(points, periodic=True, endpoint=False)
        for _ in range(dimension)
    )
    return phx.discretization.TensorGridPlan(
        axes, axis_names=tuple("xyz"[:dimension])
    ).prepare(
        jnp.stack(
            (
                jnp.zeros((dimension,), dtype=jnp.float64),
                jnp.ones((dimension,), dtype=jnp.float64),
            )
        )
    )


def _particles(
    count: int, dimension: int, mass: float = 1.0
) -> phx.discretization.ParticleDiscretization:
    return phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        jnp.full((count,), mass, dtype=jnp.float64),
        ambient_dimension=dimension,
    ).prepare()


def _tlmpm_2d_setup(
    plan: TotalLagrangianMPMPlan | None = None,
    *,
    boundary: phx.discretization.PrescribedGridVelocityPlan | None = None,
) -> tuple[
    PreparedTotalLagrangianMPM,
    phx.applications.solid_mechanics.NeoHookeanParameters,
    Array,
]:
    grid = _bounded_grid(9, 2)
    coords = np.linspace(0.25, 0.75, 4, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    ref_pos = jnp.asarray(np.stack((xx.ravel(), yy.ravel()), axis=-1))
    count = ref_pos.shape[0]
    volume = jnp.full((count,), (0.5 / 4.0) ** 2, dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        volume * 1000.0,
        ambient_dimension=2,
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        grid,
        assignment=BoundaryModifiedBSplineBasis(2),
        boundary="reject",
    ).prepare(particles)
    material = phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(2)
    params = phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(
        4.0e3, 1.0e4
    )
    tlmpm_plan = TotalLagrangianMPMPlan() if plan is None else plan
    prepared = tlmpm_plan.prepare(splat, material, ref_pos, volume, boundary=boundary)
    return prepared, params, ref_pos


# ---------------------------------------------------------------------------
# 1. Total Lagrangian MPM (TLMPM)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle_deg", [90.0, 180.0], ids=["rot-90", "rot-180"])
def test_tlmpm_rigid_rotation_objectivity_and_exact_singular_value_cfl(
    angle_deg: float,
) -> None:
    prepared, params, ref_pos = _tlmpm_2d_setup()
    theta = np.deg2rad(angle_deg)
    rotation = jnp.asarray(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=jnp.float64,
    )
    center = jnp.asarray([0.5, 0.5], dtype=jnp.float64)
    rotated_pos = center[None, :] + (ref_pos - center[None, :]) @ rotation.T
    F_rot = jnp.broadcast_to(rotation, (ref_pos.shape[0], 2, 2))

    # Sanity check: 90° rotation has Re(lambda(F)) = 0 and 180° has -1.
    eigs = np.linalg.eigvals(np.asarray(rotation))
    assert float(np.min(eigs.real)) <= 1.0e-12

    state = prepared.initialize_state(
        params, position=rotated_pos, deformation_gradient=F_rot
    )
    np.testing.assert_allclose(state.first_piola, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(state.reference_energy_density, 0.0, atol=1.0e-12)

    dt_cfl, min_sigma = prepared.singular_value_cfl(
        state.deformation_gradient, state.maximum_wave_speed
    )
    assert bool(jnp.isfinite(dt_cfl)) and float(dt_cfl) > 0.0
    np.testing.assert_allclose(min_sigma, 1.0, rtol=1.0e-12, atol=1.0e-12)
    expected_dt = (
        prepared.plan.acoustic_cfl
        * prepared.minimum_spacing
        / float(jnp.max(state.maximum_wave_speed))
    )
    np.testing.assert_allclose(dt_cfl, expected_dt, rtol=1.0e-12, atol=1.0e-12)

    # Stepping a rigidly rotated body produces zero stress, zero force, exact F = R.
    dt = 0.25 * float(dt_cfl)
    for _ in range(4):
        result = prepared.step(state, dt, params)
        assert bool(result.successful)
        np.testing.assert_allclose(result.internal_force, 0.0, atol=1.0e-12)
        np.testing.assert_allclose(
            result.accepted_state.deformation_gradient, F_rot, atol=1.0e-12
        )
        np.testing.assert_allclose(result.accepted_state.first_piola, 0.0, atol=1.0e-12)
        np.testing.assert_allclose(result.minimum_singular_value, 1.0, atol=1.0e-12)
        assert float(result.ledger.linear_momentum_defect) < 1.0e-12
        assert float(result.ledger.angular_momentum_defect) < 1.0e-12
        state = result.accepted_state


def test_tlmpm_3d_singular_value_cfl_compression_and_rotation() -> None:
    F_rot_3d = jnp.asarray(
        [[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]], dtype=jnp.float64
    )
    F_compressed = jnp.asarray(
        [[[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], dtype=jnp.float64
    )
    wave_speed = jnp.asarray([10.0], dtype=jnp.float64)
    active = jnp.asarray([True], dtype=jnp.bool_)

    dt_rot, sigma_rot = singular_value_cfl(F_rot_3d, wave_speed, 0.1, 0.4, active)
    dt_comp, sigma_comp = singular_value_cfl(F_compressed, wave_speed, 0.1, 0.4, active)

    np.testing.assert_allclose(sigma_rot, 1.0, atol=1.0e-13)
    np.testing.assert_allclose(dt_rot, 0.4 * 0.1 / 10.0, rtol=1.0e-13)
    np.testing.assert_allclose(sigma_comp, 0.5, atol=1.0e-13)
    np.testing.assert_allclose(dt_comp, 0.4 * 0.1 * 0.5 / 10.0, rtol=1.0e-13)


@pytest.mark.parametrize(
    "transfer,schedule",
    [
        (APICTransferPlan(), phx.discretization.USLMPMSchedule()),
        (APICTransferPlan(), phx.discretization.USFMPMSchedule()),
        (APICTransferPlan(), phx.discretization.MUSLMPMSchedule()),
        (AFLIPTransferPlan(0.9), phx.discretization.USLMPMSchedule()),
        (
            ASFLIPTransferPlan(0.9, separable_ratio=0.9),
            phx.discretization.USLMPMSchedule(),
        ),
        (PICTransferPlan(), phx.discretization.USLMPMSchedule()),
        (FLIPTransferPlan(), phx.discretization.USLMPMSchedule()),
    ],
    ids=[
        "apic-usl",
        "apic-usf",
        "apic-musl",
        "aflip-usl",
        "asflip-usl",
        "pic-usl",
        "flip-usl",
    ],
)
def test_tlmpm_elastic_wave_conservation_and_zero_grid_crossing(
    transfer: phx.discretization.AbstractMPMVelocityTransferPlan,
    schedule: phx.discretization.AbstractExplicitMPMSchedule,
) -> None:
    prepared, params, ref_pos = _tlmpm_2d_setup(
        TotalLagrangianMPMPlan(transfer, schedule=schedule)
    )
    center = jnp.asarray([0.5, 0.5], dtype=jnp.float64)
    # Symmetric breathing velocity perturbation -> zero net momentum & angular momentum.
    v0 = 0.05 * (ref_pos - center[None, :])
    state = prepared.initialize_state(params, velocity=v0)
    dt_cfl, _ = prepared.singular_value_cfl(
        state.deformation_gradient, state.maximum_wave_speed
    )
    dt = 0.2 * float(dt_cfl)
    initial_total_energy = float(
        prepared.step(state, dt, params).ledger.total_energy_before
    )

    current = state
    for _ in range(8):
        res = prepared.step(current, dt, params)
        assert bool(res.successful)
        if not isinstance(transfer, ASFLIPTransferPlan):
            assert float(res.ledger.linear_momentum_defect) < 1.0e-12
        assert float(jnp.linalg.norm(res.ledger.linear_momentum_after)) < 1.0e-12
        current = res.accepted_state

    # Elastic deformation occurred (strain energy rose from 0) and total energy stays bounded.
    assert float(jnp.sum(current.reference_energy_density)) > 0.0
    final_energy = float(prepared.step(current, dt, params).ledger.total_energy_before)
    if isinstance(transfer, PICTransferPlan):
        # Pure PIC is strictly energy-dissipative (no energy blowup).
        assert 0.0 < final_energy <= initial_total_energy * (1.0 + 1.0e-6)
    else:
        assert (
            abs(final_energy - initial_total_energy) / max(initial_total_energy, 1.0e-12)
            < 0.15
        )


def test_tlmpm_zero_grid_crossing_instability_under_large_translation() -> None:
    """Translating a uniformly prestressed body across cells produces zero noise."""
    prepared, params, ref_pos = _tlmpm_2d_setup()
    count = ref_pos.shape[0]
    F_stretch = jnp.broadcast_to(
        jnp.asarray([[1.08, 0.0], [0.0, 0.96]], dtype=jnp.float64), (count, 2, 2)
    )
    # Uniform translation crossing several grid cells (h = 0.125).
    v_trans = jnp.broadcast_to(jnp.asarray([2.0, -1.5], dtype=jnp.float64), (count, 2))
    state = prepared.initialize_state(
        params,
        position=ref_pos @ F_stretch[0].T,
        velocity=v_trans,
        deformation_gradient=F_stretch,
    )
    dt = 1.0e-4
    # Frozen reference routes mean internal force depends ONLY on F (constant under translation).
    res = prepared.step(state, dt, params)
    assert bool(res.successful)
    assert float(res.ledger.linear_momentum_defect) < 1.0e-12
    # Translating the spatial position by +10 cells changes NOTHING in reference routes or internal force!
    shifted = prepared.initialize_state(
        params,
        position=ref_pos @ F_stretch[0].T
        + jnp.asarray([[1.25, -0.75]], dtype=jnp.float64),
        velocity=v_trans,
        deformation_gradient=F_stretch,
    )
    res_shifted = prepared.step(shifted, dt, params)
    np.testing.assert_allclose(
        res_shifted.internal_force, res.internal_force, rtol=0.0, atol=1.0e-14
    )
    np.testing.assert_allclose(
        res_shifted.accepted_state.first_piola,
        res.accepted_state.first_piola,
        rtol=0.0,
        atol=1.0e-14,
    )


def test_tlmpm_implicit_residual_jvp_and_newton_krylov_convergence() -> None:
    prepared, params, ref_pos = _tlmpm_2d_setup()
    center = jnp.asarray([0.5, 0.5], dtype=jnp.float64)
    v0 = 0.12 * (ref_pos - center[None, :])
    state = prepared.initialize_state(params, velocity=v0)
    dt_cfl, _ = prepared.singular_value_cfl(
        state.deformation_gradient, state.maximum_wave_speed
    )
    # Step 4x larger than explicit acoustic CFL!
    dt_large = 4.0 * float(dt_cfl)

    # Verify matrix-free JVP matches finite differences.
    residual = prepared.prepare_residual(state, dt_large, params)
    rng = np.random.default_rng(17)
    direction = jnp.asarray(
        rng.normal(size=residual.initial_velocity.shape), dtype=jnp.float64
    )
    jvp_exact = residual.residual_jvp(residual.initial_velocity, direction)
    eps = 1.0e-7
    jvp_fd = (
        residual.evaluate(residual.initial_velocity + eps * direction)[0]
        - residual.evaluate(residual.initial_velocity - eps * direction)[0]
    ) / (2.0 * eps)
    np.testing.assert_allclose(jvp_exact, jvp_fd, rtol=1.0e-6, atol=1.0e-7)

    # Solve with default ImplicitMPMMethodPlan convention and verify convergence + momentum conservation.
    implicit_method = ImplicitMPMMethodPlan()
    step_fn = jax.jit(
        lambda s: prepared.implicit_step(s, dt_large, params, method=implicit_method)
    )
    result = step_fn(state)
    assert bool(result.successful)
    assert result.nonlinear_result is not None
    assert bool(result.nonlinear_result.successful)
    residual_norm = float(jnp.linalg.norm(result.nonlinear_result.residual))
    assert residual_norm < 1.0e-8
    assert float(result.ledger.linear_momentum_defect) < 1.0e-8
    assert float(result.minimum_singular_value) > 0.0
    assert float(result.minimum_jacobian) > 0.0

    # With matched tight Krylov + Newton tolerances, residual and momentum defect drive below 1e-12.
    tight_method = ImplicitMPMMethodPlan(
        phx.nonlinear.NewtonKrylov(
            linear_policy=phx.linalg.LinearSolvePolicy(
                phx.linalg.GMRES(restart=64),
                tolerance=phx.linalg.TolerancePolicy(
                    relative=1.0e-13,
                    absolute=1.0e-14,
                    max_steps=512,
                ),
            )
        ),
        phx.nonlinear.NonlinearTermination(
            maximum_steps=25,
            maximum_linear_iterations=512,
            absolute_residual=1.0e-12,
            relative_residual=1.0e-12,
        ),
    )
    tight_result = prepared.implicit_step(state, dt_large, params, method=tight_method)
    assert bool(tight_result.successful)
    assert tight_result.nonlinear_result is not None
    assert float(jnp.linalg.norm(tight_result.nonlinear_result.residual)) < 1.0e-12
    assert float(tight_result.ledger.linear_momentum_defect) < 1.0e-11


# ---------------------------------------------------------------------------
# 2. AFLIP & ASFLIP (MPM) and MAC-APIC / MAC-ASFlip (FLIP)
# ---------------------------------------------------------------------------


def test_aflip_and_asflip_rigid_rotation_angular_momentum_conservation() -> None:
    grid = _periodic_grid(12, 2)
    coords = np.linspace(0.3, 0.7, 3, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    position = jnp.asarray(np.stack((xx.ravel(), yy.ravel()), axis=-1))
    count = position.shape[0]
    mass = jnp.full((count,), 0.02, dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32), mass, ambient_dimension=2
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    routes = splat.build(position)
    active = particles.active_mask

    # Rigid rotation v(x) = omega * (-(y - 0.5), (x - 0.5)) with exact C_p = Omega.
    omega = 1.7
    center = jnp.asarray([0.5, 0.5], dtype=jnp.float64)
    rel = position - center[None, :]
    velocity = omega * jnp.stack((-rel[:, 1], rel[:, 0]), axis=-1)
    omega_mat = jnp.asarray([[0.0, -omega], [omega, 0.0]], dtype=jnp.float64)
    affine = jnp.broadcast_to(omega_mat, (count, 2, 2))
    L_before = _independent_apic_angular_momentum_2d(
        position, velocity, affine, mass, routes, active
    )

    # P2G -> zero-force grid -> G2P round trip for AFLIP and ASFLIP.
    zeros_mat = jnp.zeros((count, 2, 2), dtype=jnp.float64)
    zeros_vec = jnp.zeros((count, 2), dtype=jnp.float64)
    payload = build_apic_route_payload(
        routes,
        mass,
        velocity,
        affine,
        mass,
        zeros_mat,
        jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (count, 2, 2)),
        zeros_vec,
        active,
    )
    grid_mass = splat.deposit_content(routes, mass).content
    grid_mom = splat.scatter_route_payload(routes, payload).values[..., :2]
    g_active = grid_mass > 1.0e-12
    grid_vel = jnp.where(
        g_active[..., None],
        grid_mom / jnp.where(g_active, grid_mass, 1.0)[..., None],
        0.0,
    )

    for plan in (
        AFLIPTransferPlan(0.95),
        ASFLIPTransferPlan(0.95, separable_ratio=0.95),
    ):
        res = apply_velocity_transfer(
            plan,
            TransferredVelocityAdvectionPlan(),
            routes,
            grid_vel,
            grid_vel,
            velocity,
            active,
        )
        assert bool(res.successful)
        np.testing.assert_allclose(res.velocity, velocity, atol=1.0e-12)
        np.testing.assert_allclose(res.affine_velocity, affine, atol=1.0e-11)
        L_after = _independent_apic_angular_momentum_2d(
            position, res.velocity, res.affine_velocity, mass, routes, active
        )
        np.testing.assert_allclose(L_after, L_before, rtol=1.0e-12, atol=1.0e-12)


def test_asflip_stencil_box_clamping_and_decoupled_pic_advection() -> None:
    grid = _periodic_grid(10, 2)
    position = jnp.asarray([[0.34, 0.41], [0.56, 0.62]], dtype=jnp.float64)
    particles = _particles(2, 2)
    splat = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    routes = splat.build(position)
    active = particles.active_mask

    # Grid velocity lies strictly in [0.0, 1.0] in x and [-0.5, 0.5] in y.
    coords = grid.vertices().coordinates_by_axis
    gx, gy = jnp.meshgrid(coords[0], coords[1], indexing="ij")
    grid_before = jnp.stack((0.5 * gx, 0.25 * (gy - 0.5)), axis=-1)
    grid_after = jnp.stack((gx, gy - 0.5), axis=-1)

    # Particle 0 has a huge spurious velocity spike far outside the grid stencil box.
    noisy_vel = jnp.asarray([[8.0, -6.0], [0.55, 0.1]], dtype=jnp.float64)

    aflip = apply_velocity_transfer(
        AFLIPTransferPlan(1.0),
        TransferredVelocityAdvectionPlan(),
        routes,
        grid_before,
        grid_after,
        noisy_vel,
        active,
    )
    asflip_full = apply_velocity_transfer(
        ASFLIPTransferPlan(1.0, separable_ratio=1.0),
        TransferredVelocityAdvectionPlan(),
        routes,
        grid_before,
        grid_after,
        noisy_vel,
        active,
    )
    asflip_half = apply_velocity_transfer(
        ASFLIPTransferPlan(1.0, separable_ratio=0.5),
        TransferredVelocityAdvectionPlan(),
        routes,
        grid_before,
        grid_after,
        noisy_vel,
        active,
    )

    assert bool(asflip_full.successful)
    # AFLIP overshoots dramatically (> 8.0), while ASFLIP strictly clamps into [0, 1] x [-0.5, 0.5].
    assert float(aflip.velocity[0, 0]) > 5.0
    assert 0.0 <= float(asflip_full.velocity[0, 0]) <= 1.0
    assert -0.5 <= float(asflip_full.velocity[0, 1]) <= 0.5
    # Blended separable_ratio=0.5 is exact midpoint between unclamped AFLIP and full clamp.
    np.testing.assert_allclose(
        asflip_half.velocity,
        0.5 * (aflip.velocity + asflip_full.velocity),
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    # Decoupled smooth PIC advection: advection_velocity == pic_velocity != velocity.
    np.testing.assert_allclose(
        asflip_full.advection_velocity, asflip_full.pic_velocity, atol=1.0e-14
    )
    assert (
        float(jnp.linalg.norm(asflip_full.velocity - asflip_full.pic_velocity)) > 1.0e-3
    )


@pytest.mark.parametrize("degree", [2, 3], ids=["quadratic-bspline", "cubic-bspline"])
def test_mac_apic_and_mac_asflip_exact_linear_velocity_and_vorticity(
    degree: int,
) -> None:
    grid = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformCellAxisSpec(12, periodic=True) for _ in range(2)
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64))
    fv = phx.discretization.FiniteVolumePlan(grid).prepare()
    operators = phx.discretization.MACOperatorPlan(fv).prepare()

    coords = np.linspace(0.25, 0.75, 4, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    position = jnp.asarray(np.stack((xx.ravel(), yy.ravel()), axis=-1))
    count = position.shape[0]
    particles = _particles(count, 2, mass=0.1)
    transfer = FLIPParticleTransferPlan(
        operators, assignment=TensorBSplineSplatAssignment(degree)
    ).prepare(particles)
    routes = transfer.build(position)

    # Exact linear rigid-rotation + shear field: u(x,y) = (0.2 + 0.3x - 0.6y, -0.1 + 0.6x - 0.3y).
    grad_u = jnp.asarray([[0.3, -0.6], [0.6, -0.3]], dtype=jnp.float64)
    u0 = jnp.asarray([0.2, -0.1], dtype=jnp.float64)
    face_vel = []
    for axis, layout in enumerate(fv.face_layouts):
        fx, fy = jnp.meshgrid(
            layout.coordinates_by_axis[0],
            layout.coordinates_by_axis[1],
            indexing="ij",
        )
        face_vel.append(u0[axis] + grad_u[axis, 0] * fx + grad_u[axis, 1] * fy)
    face_velocity = tuple(face_vel)
    exact_particle_vel = u0[None, :] + position @ grad_u.T

    # 1) G2P MAC-APIC recovers exact affine velocity vectors via D^{-1} = 4/dx^2 or 3/dx^2!
    g2p_apic: MACAffineGridToParticleResult = transfer.grid_to_particle_affine(
        routes, face_velocity, face_velocity, exact_particle_vel, mode="apic"
    )
    assert bool(g2p_apic.successful)
    np.testing.assert_allclose(g2p_apic.pic_velocity, exact_particle_vel, atol=1.0e-12)
    expected_affine = jnp.broadcast_to(grad_u, (count, 2, 2))
    np.testing.assert_allclose(g2p_apic.affine_velocity, expected_affine, atol=1.0e-11)

    # 2) P2G with MAC-APIC affine vectors reproduces face velocities & vorticity exactly!
    p2g_apic = transfer.particle_to_grid(
        routes,
        exact_particle_vel,
        1.0,
        affine_velocity=g2p_apic.affine_velocity,
    )
    assert bool(p2g_apic.successful)
    for axis in range(2):
        supp = p2g_apic.face_support[axis]
        np.testing.assert_allclose(
            p2g_apic.velocity[axis][supp],
            face_velocity[axis][supp],
            atol=1.0e-11,
        )
    # 3) MAC-ASFlip clamps an overshooting particle velocity into the local MAC face box.
    spiked_vel = exact_particle_vel.at[0, 0].set(25.0)
    g2p_asflip = transfer.grid_to_particle_affine(
        routes,
        face_velocity,
        face_velocity,
        spiked_vel,
        mode="asflip",
        flip_ratio=1.0,
        separable_ratio=1.0,
    )
    assert bool(g2p_asflip.successful)
    assert (
        float(g2p_asflip.stencil_min_velocity[0, 0])
        <= float(g2p_asflip.updated_velocity[0, 0])
        <= float(g2p_asflip.stencil_max_velocity[0, 0])
    )
    np.testing.assert_allclose(
        g2p_asflip.advection_velocity, g2p_asflip.pic_velocity, atol=1.0e-14
    )


def test_compiled_flip_problem_affine_stepping_apic_and_asflip() -> None:
    grid = phx.discretization.TensorGridPlan(
        tuple(phx.discretization.UniformCellAxisSpec(8, periodic=True) for _ in range(2)),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64))
    fv = phx.discretization.FiniteVolumePlan(grid).prepare()
    operators = phx.discretization.MACOperatorPlan(fv).prepare()
    boundaries = phx.discretization.MACBoundaryPlan(operators).prepare()
    projection = phx.solver.MACFreeSurfaceProjectionPlan(
        operators, boundaries=boundaries, tolerance=1.0e-8
    )
    coords = np.linspace(0.25, 0.75, 4, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    position = jnp.asarray(np.stack((xx.ravel(), yy.ravel()), axis=-1))
    count = position.shape[0]
    particles = _particles(count, 2, mass=0.05)
    transfer = FLIPParticleTransferPlan(
        operators, assignment=TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    problem = FLIPProblemIR("mac-apic-flip", 1.0, jnp.zeros((2,), dtype=jnp.float64))
    method = phx.discretization.FLIPMethodPlan(
        0.05, liquid_fraction_threshold=0.01, cfl_fraction=0.5
    )
    compiled = compile_flip_problem(problem, transfer, projection, method)

    # Constant translation + rigid shear: verify MAC-APIC and MAC-ASFlip steps succeed under jit.
    velocity = jnp.broadcast_to(
        jnp.asarray([0.1, -0.05], dtype=jnp.float64), position.shape
    )
    state = compiled.initialize_affine_state(position, velocity)
    step_apic = jax.jit(
        lambda s: compiled.step_affine_detailed(s, 0.01, transfer_mode="apic")
    )
    step_asflip = jax.jit(
        lambda s: compiled.step_affine_detailed(
            s, 0.01, transfer_mode="asflip", separable_ratio=0.95
        )
    )
    res_apic = step_apic(state)
    res_asflip = step_asflip(state)

    assert bool(res_apic.successful)
    assert bool(res_asflip.successful)
    assert int(res_apic.accepted_state.runtime.accepted_step) == 1
    assert int(res_asflip.accepted_state.runtime.accepted_step) == 1
    np.testing.assert_allclose(
        res_apic.accepted_state.runtime.particles.velocity, velocity, atol=1.0e-7
    )
    np.testing.assert_allclose(
        res_asflip.accepted_state.runtime.particles.velocity, velocity, atol=1.0e-7
    )
    np.testing.assert_allclose(
        res_apic.accepted_state.runtime.particles.position,
        position + 0.01 * velocity,
        atol=1.0e-7,
    )


# ---------------------------------------------------------------------------
# 3. BoundaryModifiedBSplineBasis & QuadraticBernsteinBasis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "assignment,points",
    [
        (BoundaryModifiedBSplineBasis(2), 9),
        (BoundaryModifiedBSplineBasis(3), 9),
        (QuadraticBernsteinBasis(), 9),
    ],
    ids=["bm-bspline-quadratic", "bm-bspline-cubic", "quadratic-bernstein"],
)
@pytest.mark.parametrize("dimension", [1, 2, 3], ids=["1d", "2d", "3d"])
def test_boundary_modified_and_bernstein_exact_reproduction_to_domain_walls(
    assignment: phx.discretization.AbstractStructuredSplatAssignment,
    points: int,
    dimension: int,
) -> None:
    upper = 2.0
    grid = _bounded_grid(points, dimension, upper=upper)
    # Include exact domain walls x=0 and x=upper, boundary cells, and interior!
    pts_1d = np.asarray(
        [0.0, 1.0e-6, 0.06, 0.13, 0.25, 0.51, 1.03, 1.74, 1.94, upper - 1.0e-6, upper],
        dtype=np.float64,
    )
    rng = np.random.default_rng(100 + dimension)
    count = pts_1d.size
    pos = np.empty((count, dimension), dtype=np.float64)
    pos[:, 0] = pts_1d
    for axis in range(1, dimension):
        pos[:, axis] = rng.uniform(0.0, upper, size=(count,))
    # Put particle 0 at the exact lower corner (0, ..., 0) and last particle at upper corner!
    pos[0, :] = 0.0
    pos[-1, :] = upper
    position = jnp.asarray(pos)

    particles = _particles(count, dimension)
    prepared = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=assignment, boundary="reject"
    ).prepare(particles)
    state = prepared.build(position)

    # Zero ghost cells: boundary="reject" succeeds all the way to x=0 and x=upper!
    assert bool(state.successful)
    assert not bool(jnp.any(state.truncated_support_mask))
    assert not bool(jnp.any(state.out_of_domain_mask))
    # Non-negative weights everywhere.
    assert float(jnp.min(state.stencil.weights)) >= -1.0e-15
    # Exact partition of unity sum_I N_I(x) = 1.
    np.testing.assert_allclose(state.partition_sums, 1.0, rtol=0.0, atol=1.0e-13)
    # Exact gradient partition of zero sum_I grad N_I(x) = 0.
    np.testing.assert_allclose(state.gradient_sums, 0.0, rtol=0.0, atol=1.0e-13)
    # Exact linear completeness: first moment sum_I N_I(x)(x_I - x) = 0 <=> sum_I N_I(x) x_I = x!
    np.testing.assert_allclose(state.first_moments, 0.0, rtol=0.0, atol=1.0e-13)

    # Verify linear field gather reproduces f(x) = a + B @ x to < 1e-13 on all nodes including walls!
    nodal_coords = jnp.stack(
        jnp.meshgrid(*grid.vertices().coordinates_by_axis, indexing="ij"), axis=-1
    )
    gathered_coords = prepared.gather(state, nodal_coords)
    assert bool(jnp.all(gathered_coords.support))
    np.testing.assert_allclose(gathered_coords.values, position, rtol=0.0, atol=1.0e-13)

    # Exact linear gradient reproduction: sum_I grad N_I(x) otimes x_I = I!
    flat_coords = nodal_coords.reshape((-1, dimension))
    route_coords = flat_coords[state.stencil.indices]
    grad_x = jnp.einsum("pri,prj->pij", route_coords, state.weight_gradients)
    eye = jnp.broadcast_to(jnp.eye(dimension, dtype=jnp.float64), grad_x.shape)
    np.testing.assert_allclose(grad_x, eye, rtol=0.0, atol=1.0e-12)


@pytest.mark.parametrize(
    "assignment",
    [
        BoundaryModifiedBSplineBasis(2),
        BoundaryModifiedBSplineBasis(3),
        QuadraticBernsteinBasis(),
    ],
    ids=["bm-quadratic", "bm-cubic", "bernstein"],
)
def test_boundary_modified_and_bernstein_gradients_match_ad(
    assignment: phx.discretization.AbstractStructuredSplatAssignment,
) -> None:
    grid = _bounded_grid(9, 1)
    # Sample inside left boundary cell, interior, and right boundary cell (away from C^0/C^1 knots).
    position = jnp.asarray([[0.03], [0.17], [0.44], [0.83], [0.97]], dtype=jnp.float64)
    prepared = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=assignment, boundary="reject"
    ).prepare(_particles(5, 1))
    state = prepared.build(position)
    jacobian = jax.jacfwd(lambda x: prepared.build(x).stencil.weights)(position)
    diag = jnp.stack([jacobian[i, :, i, :] for i in range(5)])
    np.testing.assert_allclose(state.weight_gradients, diag, rtol=0.0, atol=1.0e-12)


def test_boundary_modified_and_bernstein_validation_errors() -> None:
    with pytest.raises(ValueError, match="quadratic \\(2\\) and cubic \\(3\\)"):
        BoundaryModifiedBSplineBasis(1)
    with pytest.raises(TypeError, match="integer"):
        BoundaryModifiedBSplineBasis(True)
    # Non-periodic QuadraticBernsteinBasis requires an odd number of nodes >= 3.
    with pytest.raises(ValueError, match="odd number"):
        phx.discretization.ParticleGridSplatPlan(
            _bounded_grid(8, 1), assignment=QuadraticBernsteinBasis()
        ).prepare(_particles(1, 1))


# ---------------------------------------------------------------------------
# 4. FusedG2P2GMPMSchedule & Block-Arena Primitive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dimension", [2, 3], ids=["2d", "3d"])
@pytest.mark.parametrize(
    "transfer",
    [APICTransferPlan(), ASFLIPTransferPlan(0.9, separable_ratio=0.9)],
    ids=["apic", "asflip"],
)
def test_fused_g2p2g_schedule_exact_parity_with_unfused_pipeline(
    dimension: int,
    transfer: phx.discretization.AbstractMPMVelocityTransferPlan,
) -> None:
    grid = _periodic_grid(12, dimension)
    rng = np.random.default_rng(404 + dimension)
    capacity = 14
    position = jnp.asarray(rng.uniform(0.15, 0.85, size=(capacity, dimension)))
    active = jnp.asarray([i not in (3, 9) for i in range(capacity)], dtype=jnp.bool_)
    mass = jnp.where(active, jnp.asarray(rng.uniform(0.5, 2.0, size=(capacity,))), 0.0)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(capacity, dtype=jnp.int32),
        jnp.where(active, mass, 1.0),
        active_mask=active,
        ambient_dimension=dimension,
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    material = phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(dimension)
    params = phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(
        3.0, 9.0
    )
    vel_before = jnp.asarray(
        rng.normal(scale=0.1, size=splat.target_shape + (dimension,))
    )
    vel_after = vel_before + jnp.asarray(
        rng.normal(scale=0.05, size=splat.target_shape + (dimension,))
    )
    p_vel = jnp.where(
        active[:, None],
        jnp.asarray(rng.normal(scale=0.1, size=(capacity, dimension))),
        0.0,
    )
    eye = jnp.broadcast_to(
        jnp.eye(dimension, dtype=jnp.float64), (capacity, dimension, dimension)
    )
    ref_vol = jnp.where(active, 0.05, 0.0)
    init_resp = material.evaluate(
        eye,
        material.initialize_state((capacity,), jnp.float64),
        mass / jnp.where(active, ref_vol, 1.0),
        params,
        0.0,
        0.0,
    )
    p_state = phx.discretization.MPMParticleState(
        position=jnp.where(active[:, None], position, 0.0),
        velocity=p_vel,
        deformation_gradient=eye,
        affine_velocity=jnp.zeros_like(eye),
        reference_volume=ref_vol,
        first_piola=init_resp.first_piola,
        reference_energy_density=init_resp.reference_energy_density,
        maximum_wave_speed=init_resp.maximum_wave_speed,
        material_state=init_resp.trial_state,
    )
    dt = 0.002
    advection = TransferredVelocityAdvectionPlan()
    ext_accel = jnp.broadcast_to(
        jnp.asarray([0.0, -1.5, 0.2][:dimension], dtype=jnp.float64),
        (capacity, dimension),
    )

    # Fused G2P2G schedule execution (under jit!).
    schedule = FusedG2P2GMPMSchedule(4, halo_width=2)
    fused_fn = jax.jit(
        lambda s, vb, va: schedule.fused_step(
            splat,
            material,
            transfer,
            advection,
            s,
            vb,
            va,
            mass,
            dt,
            params,
            external_acceleration=ext_accel,
        )
    )
    fused = fused_fn(p_state, vel_before, vel_after)
    assert bool(fused.successful)

    # Verify delayed 32-bit block keys are sorted non-decreasing in bucket order.
    sorted_gather_keys = np.asarray(fused.gather_block_keys[fused.gather_bucket_order])
    sorted_scatter_keys = np.asarray(fused.scatter_block_keys[fused.scatter_bucket_order])
    assert np.all(np.diff(sorted_gather_keys) >= 0)
    assert np.all(np.diff(sorted_scatter_keys) >= 0)

    # Unfused reference pipeline.
    routes_n = splat.build(p_state.position, active_mask=active)
    g2p = apply_velocity_transfer(
        transfer, advection, routes_n, vel_before, vel_after, p_state.velocity, active
    )
    next_pos = jnp.where(
        active[:, None], p_state.position + dt * g2p.advection_velocity, 0.0
    )
    next_F = jnp.where(
        active[:, None, None],
        (eye + jnp.asarray(dt, dtype=jnp.float64) * g2p.velocity_gradient)
        @ p_state.deformation_gradient,
        eye,
    )
    resp = material.evaluate(
        next_F,
        p_state.material_state,
        mass / jnp.where(active, ref_vol, 1.0),
        params,
        dt,
        dt,
    )
    routes_next = splat.build(next_pos, active_mask=active)
    ref_mass = splat.deposit_content(routes_next, mass).content
    ref_payload = build_apic_route_payload(
        routes_next,
        mass,
        g2p.velocity,
        g2p.affine_velocity if transfer.requires_affine_state else jnp.zeros_like(eye),
        ref_vol,
        resp.first_piola,
        next_F,
        ext_accel,
        active,
    )
    ref_scatter = splat.scatter_route_payload(routes_next, ref_payload).values

    np.testing.assert_allclose(
        fused.particles.position, next_pos, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        fused.particles.velocity, g2p.velocity, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        fused.particles.deformation_gradient, next_F, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        fused.particles.first_piola, resp.first_piola, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(fused.grid_mass, ref_mass, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(
        fused.grid_momentum, ref_scatter[..., :dimension], rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        fused.grid_internal_force,
        ref_scatter[..., dimension : 2 * dimension],
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        fused.grid_external_force,
        ref_scatter[..., 2 * dimension :],
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_block_arena_primitive_jvp_vjp_vmap_and_compiler_identity() -> None:
    rng = np.random.default_rng(77)
    grid_shape = (8, 8, 8)
    block_shape = (4, 4, 4)
    target_size = int(np.prod(grid_shape))
    particles, routes, channels = 16, 8, 4
    valid = jnp.asarray(rng.random((particles, routes)) > 0.2, dtype=jnp.bool_)
    indices = jnp.asarray(
        np.where(
            np.asarray(valid),
            rng.integers(0, target_size, size=(particles, routes)),
            -99,
        ),
        dtype=jnp.int32,
    )
    payload = jnp.asarray(
        rng.normal(size=(particles, routes, channels)), dtype=jnp.float64
    )
    order, keys = compute_block_bucket_keys(indices, valid, grid_shape, block_shape)
    indices_b = indices[order]
    valid_b = valid[order]
    payload_b = payload[order]
    keys_b = keys[order]

    def fn(value: Array) -> Array:
        return block_arena_scatter(
            indices_b,
            valid_b,
            value,
            keys_b,
            target_size=target_size,
            grid_shape=grid_shape,
            block_shape=block_shape,
            halo=2,
        )

    # JVP and VJP/grad verification against dense reference.
    direction = jnp.asarray(rng.normal(size=payload_b.shape), dtype=jnp.float64)
    probe = jnp.asarray(rng.normal(size=(target_size, channels)), dtype=jnp.float64)
    primal, tangent = jax.jit(lambda x, dx: jax.jvp(fn, (x,), (dx,)))(
        payload_b, direction
    )
    grad = jax.jit(jax.grad(lambda x: jnp.sum(probe * fn(x))))(payload_b)

    # Adjoint identity <J(dx), probe> == <dx, grad>.
    np.testing.assert_allclose(
        jnp.sum(tangent * probe), jnp.sum(direction * grad), rtol=1.0e-12, atol=1.0e-12
    )
    # Primal linearity: J(payload) == primal.
    _, self_tangent = jax.jvp(fn, (payload_b,), (payload_b,))
    np.testing.assert_allclose(self_tangent, primal, rtol=1.0e-12, atol=1.0e-12)

    # Batching (vmap) verification.
    batched_payload = jnp.stack((payload_b, 2.0 * payload_b, -0.5 * payload_b))
    batched = jax.jit(jax.vmap(fn))(batched_payload)
    np.testing.assert_allclose(batched[0], primal, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(batched[1], 2.0 * primal, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(batched[2], -0.5 * primal, rtol=1.0e-13, atol=1.0e-13)

    # Compiler identity registration in phydrax._identity!
    jaxpr = jax.make_jaxpr(fn)(payload_b)
    assert any(eqn.primitive is _block_arena_p for eqn in jaxpr.eqns)
    id1 = execution_metadata_payload(jaxpr)
    id2 = execution_metadata_payload(jax.make_jaxpr(fn)(payload_b * 3.0))
    assert id1 == id2


# ---------------------------------------------------------------------------
# 5. MPMDistributedPlan Sparse Halo-First Boundary Exchange
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "periodic", [(False, False), (True, False)], ids=["nonperiodic", "mixed-periodic"]
)
@pytest.mark.parametrize("halo_blocks", [1, 2], ids=["halo-1", "halo-2"])
def test_distributed_sparse_halo_first_exchange_parity_and_payload_savings(
    periodic: tuple[bool, bool],
    halo_blocks: int,
) -> None:
    # 12x12 block grid split across 4 devices in 2x2 quadrants (144 blocks total)
    # so even periodic halo_blocks=2 leaves genuine interior blocks per shard.
    owner = np.zeros((12, 12), dtype=np.int32)
    owner[6:, :6] = 1
    owner[:6, 6:] = 2
    owner[6:, 6:] = 3
    plan = MPMDistributedPlan(
        (48, 48),
        (4, 4),
        owner,
        device_count=4,
        particle_capacity_per_device=128,
        halo_blocks=halo_blocks,
        periodic_axes=periodic,
    )
    rng = np.random.default_rng(900 + halo_blocks)
    values = jnp.asarray(rng.normal(size=(12, 12, 4, 4, 3)), dtype=jnp.float64)

    # Full dense reference exchange.
    dense_exchanged, dense_checksum = exchange_block_halo(plan, values)

    # Sparse halo-first exchange with independent interior update callback.
    halo_first = plan.exchange_halo_first(
        values,
        interior_update=lambda local, mask: jnp.where(
            mask[..., None, None, None], 2.0 * local, 0.0
        ),
    )

    # Exact parity against dense exchange!
    np.testing.assert_allclose(
        halo_first.exchanged_values, dense_exchanged, rtol=1.0e-13, atol=1.0e-13
    )
    assert int(halo_first.halo_checksum) == int(dense_checksum)
    # Sparse halo payload is strictly smaller than the full 144-block grid!
    assert halo_first.total_block_count == 144
    assert halo_first.sparse_halo_payload.shape[0] < halo_first.total_block_count
    assert halo_first.sparse_halo_payload.shape[0] == int(halo_first.halo_block_count)
    # Interior callback received final interior values independently before halo merge!
    assert halo_first.interior_updated is not None
    interior = halo_first.interior_mask[..., None, None, None]
    np.testing.assert_allclose(
        jnp.where(interior, halo_first.interior_updated, 0.0),
        jnp.where(interior, 2.0 * dense_exchanged, 0.0),
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    # Disjointness of boundary_halo_mask and interior_mask.
    assert not bool(jnp.any(halo_first.boundary_halo_mask & halo_first.interior_mask))

    # Active-block sparsity shrinks the communicated halo payload even further!
    active_blocks = jnp.zeros((12, 12), dtype=jnp.bool_).at[4:8, 4:8].set(True)
    sparse_active = exchange_halo_first(plan, values, active_blocks=active_blocks)
    masked_values = jnp.where(active_blocks[..., None, None, None], values, 0.0)
    dense_masked, _ = exchange_block_halo(plan, masked_values)
    np.testing.assert_allclose(
        sparse_active.exchanged_values, dense_masked, rtol=1.0e-13, atol=1.0e-13
    )
    assert (
        sparse_active.sparse_halo_payload.shape[0]
        < halo_first.sparse_halo_payload.shape[0]
    )

    # JIT execution with explicit halo_capacity.
    expected_mask = boundary_halo_mask(plan, active_blocks=active_blocks)
    jit_res = jax.jit(
        lambda v, a: exchange_halo_first(plan, v, active_blocks=a, halo_capacity=32)
    )(values, active_blocks)
    assert bool(jit_res.successful)
    assert not bool(jit_res.overflow)
    np.testing.assert_allclose(
        jit_res.exchanged_values, dense_masked, rtol=1.0e-13, atol=1.0e-13
    )
    np.testing.assert_array_equal(jit_res.boundary_halo_mask, expected_mask)


# ---------------------------------------------------------------------------
# 6. Regression tests for C1, H1, H4, H13, H14, M1, M8, M9
# ---------------------------------------------------------------------------


def test_arena_mosaic_kernel_discharges_zero_initialized_input_output_alias() -> None:
    """C1: _arena_mosaic_kernel aliases a zero-initialized target buffer before atomics."""
    indices = jnp.zeros((8, 4), dtype=jnp.int32)
    valid = jnp.ones((8, 4), dtype=jnp.bool_)
    payload = jnp.ones((8, 4, 3), dtype=jnp.float32)
    keys = jnp.zeros((8,), dtype=jnp.int32)

    closed = jax.make_jaxpr(
        lambda i, v, p, k: _arena_mosaic_kernel(
            i,
            v,
            p,
            k,
            target_size=16,
            grid_shape=(4, 4),
            block_shape=(2, 2),
            halo=1,
        )
    )(indices, valid, payload, keys)
    run_state_eqns = [eqn for eqn in closed.eqns if eqn.primitive.name == "run_state"]
    assert len(run_state_eqns) == 1
    discharged = discharge.discharge_state(run_state_eqns[0].params["jaxpr"])
    mpmd_eqns = [
        inner
        for outer in discharged.eqns
        if "call" in outer.params
        for inner in outer.params["call"].eqns
        if inner.primitive.name == "mpmd_map"
    ]
    assert len(mpmd_eqns) == 1
    aliases = dict(mpmd_eqns[0].params["input_output_aliases"])
    # Input 3 (zeroed initial target buffer) aliases output 0 (scattered target).
    assert aliases == {3: 0}
    assert not mpmd_eqns[0].params.get("scratch_types")


def test_fused_g2p2g_wired_in_prepared_mpm_dynamics_and_fail_closed_rejections() -> None:
    """H1: FusedG2P2GMPMSchedule executes block-arena path in PreparedMPMDynamics."""
    bounds = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    grid_plan = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformAxisSpec(12, periodic=True, endpoint=False)
            for _ in range(2)
        ),
        axis_names=("x", "y"),
    )
    grid = grid_plan.prepare(bounds)
    position = jnp.asarray(
        [[0.18, 0.24], [0.42, 0.61], [0.76, 0.31], [0.85, 0.82]], dtype=jnp.float64
    )
    velocity = jnp.asarray(
        [[0.08, -0.04], [-0.05, 0.09], [0.04, 0.06], [-0.07, -0.03]], dtype=jnp.float64
    )
    volume = jnp.full((4,), 0.006, dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(4, dtype=jnp.int32), volume, ambient_dimension=2
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    material = phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(2)
    domain = phx.discretization.MPMParticleDomainPlan(
        bounds, periodic=(True, True), support_margin=0.0
    )
    arguments = phx.equations.MaterialPointArguments(
        phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(2.0, 8.0)
    )

    fused_sched = FusedG2P2GMPMSchedule(4, halo_width=2)
    dyn_usl = PreparedMPMDynamics(
        particles,
        splat,
        ExplicitMPMMethodPlan(schedule=USLMPMSchedule()),
        material,
        domain,
    )
    dyn_fused = PreparedMPMDynamics(
        particles,
        splat,
        ExplicitMPMMethodPlan(schedule=fused_sched),
        material,
        domain,
    )
    state_usl = dyn_usl.initialize_state(position, velocity, volume, arguments)
    state_fused = dyn_fused.initialize_state(position, velocity, volume, arguments)

    # Confirm the traced step genuinely binds the block-arena scatter primitive.
    step_jaxpr = jax.make_jaxpr(lambda s: dyn_fused.step_detailed(s, 0.002, arguments))(
        state_fused
    )
    jaxpr_text = str(step_jaxpr)
    assert _block_arena_p.name in jaxpr_text

    for _ in range(3):
        r_usl = dyn_usl.step_detailed(state_usl, 0.002, arguments)
        r_fused = dyn_fused.step_detailed(state_fused, 0.002, arguments)
        assert bool(r_usl.successful)
        assert bool(r_fused.successful)
        assert int(r_fused.diagnostics.schedule.schedule_code) == 5
        state_usl = r_usl.accepted_state
        state_fused = r_fused.accepted_state

    np.testing.assert_allclose(
        state_fused.particles.position,
        state_usl.particles.position,
        rtol=1e-12,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        state_fused.particles.velocity,
        state_usl.particles.velocity,
        rtol=1e-12,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        state_fused.particles.deformation_gradient,
        state_usl.particles.deformation_gradient,
        rtol=1e-12,
        atol=1e-13,
    )

    # Fail-closed rejections for unsupported FusedG2P2GMPMSchedule combinations.
    fields = MPMNodalFieldPlan(("a", "b"), jnp.asarray([0, 0, 1, 1], dtype=jnp.int32))
    with pytest.raises(ValueError, match="single nodal field"):
        PreparedMPMDynamics(
            particles,
            splat,
            ExplicitMPMMethodPlan(schedule=fused_sched),
            material,
            domain,
            nodal_fields=fields,
        )

    index_space = grid_plan.prepare_index_space(bounds)
    splat_sparse = phx.discretization.ParticleGridSplatPlan(
        index_space, assignment=TensorBSplineSplatAssignment(2)
    ).prepare(particles)
    storage_sparse = BlockSparseMPMNodalStoragePlan(
        phx.discretization.SparseBlockTopologyPlan(
            index_space, (4, 4), 9, layout=index_space.vertices()
        )
    )
    with pytest.raises(ValueError, match="dense nodal storage"):
        PreparedMPMDynamics(
            particles,
            splat_sparse,
            ExplicitMPMMethodPlan(schedule=fused_sched),
            material,
            domain,
            nodal_storage=storage_sparse,
        )

    with pytest.raises(ValueError, match="Cartesian geometry"):
        axi_grid = _bounded_grid(9, 2)
        axi_splat = phx.discretization.ParticleGridSplatPlan(
            axi_grid, assignment=TensorBSplineSplatAssignment(2)
        ).prepare(particles)
        axi_domain = phx.discretization.MPMParticleDomainPlan(
            jnp.asarray([[0.0, 0.25], [0.75, 0.75]], dtype=jnp.float64),
            periodic=(False, False),
            support_margin=0.25,
        )
        PreparedMPMDynamics(
            particles,
            axi_splat,
            ExplicitMPMMethodPlan(
                schedule=fused_sched,
                geometry=MPMGeometryPlan("axisymmetric", spatial_dimension=2),
            ),
            phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(3),
            axi_domain,
        )

    with pytest.raises(ValueError, match="fused G2P2G"):
        TotalLagrangianMPMPlan(schedule=fused_sched)

    with pytest.raises(ValueError, match="match the grid dimension"):
        PreparedMPMDynamics(
            particles,
            splat,
            ExplicitMPMMethodPlan(schedule=FusedG2P2GMPMSchedule((4, 4, 4))),
            material,
            domain,
        )


def test_fused_g2p2g_heterogeneous_parameters_physical_F_and_gimp_input() -> None:
    """H1: fused_step preserves per-particle parameters, physical F, and GIMP input."""

    class _HeterogeneousScaledMaterial:
        def __init__(self, base: phx.equations.AbstractMPMConstitutivePlan) -> None:
            self.base = base

        def initialize_state(self, batch_shape: tuple[int, ...], dtype: object) -> Array:
            return self.base.initialize_state(batch_shape, dtype)

        def evaluate(
            self,
            deformation_gradient: Array,
            committed_state: Array,
            reference_density: Array,
            parameters: tuple[
                phx.applications.solid_mechanics.NeoHookeanParameters, Array
            ],
            time: Array | float,
            step_size: Array | float,
        ) -> phx.equations.MPMConstitutiveResponse:
            base_params, stiffness_scale = parameters
            resp = self.base.evaluate(
                deformation_gradient,
                committed_state,
                reference_density,
                base_params,
                time,
                step_size,
            )
            return phx.equations.MPMConstitutiveResponse(
                resp.first_piola * stiffness_scale[:, None, None],
                resp.trial_state,
                resp.reference_energy_density * stiffness_scale,
                resp.maximum_wave_speed * jnp.sqrt(stiffness_scale),
                dissipation_increment=resp.dissipation_increment,
                branch_code=resp.branch_code,
                suggested_step=resp.suggested_step,
                successful=resp.successful,
                admissible=resp.admissible,
            )

    grid = _periodic_grid(12, 2)
    # Order particles in reverse block order so gather_order is a non-trivial permutation!
    position = jnp.asarray(
        [[0.85, 0.85], [0.72, 0.22], [0.22, 0.72], [0.18, 0.18]], dtype=jnp.float64
    )
    count = position.shape[0]
    mass = jnp.asarray([1.1, 0.9, 1.4, 0.8], dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32), mass, ambient_dimension=2
    ).prepare()
    half_extents = jnp.full((count, 2), 0.02, dtype=jnp.float64)
    gimp_assignment = UniformGIMPSplatAssignment(half_extents)
    splat = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=gimp_assignment
    ).prepare(particles)
    material = _HeterogeneousScaledMaterial(
        phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(2)
    )
    # Heterogeneous per-particle stiffness scaling array leaf in parameters!
    base_params = phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(
        2.0, 6.0
    )
    het_params = (
        base_params,
        jnp.asarray([1.0, 3.5, 7.25, 2.0], dtype=jnp.float64),
    )
    rng = np.random.default_rng(1234)
    vel_before = jnp.asarray(rng.normal(scale=0.1, size=(12, 12, 2)), dtype=jnp.float64)
    vel_after = vel_before + jnp.asarray(
        rng.normal(scale=0.05, size=(12, 12, 2)), dtype=jnp.float64
    )
    p_vel = jnp.asarray(rng.normal(scale=0.1, size=(count, 2)), dtype=jnp.float64)
    eye = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (count, 2, 2))
    # Distinct physical_deformation_gradient (F-bar scenario) != deformation_gradient!
    phys_F0 = (
        eye * jnp.asarray([1.05, 0.97, 1.03, 0.99], dtype=jnp.float64)[:, None, None]
    )
    ref_vol = jnp.full((count,), 0.04, dtype=jnp.float64)
    init_resp = material.evaluate(
        eye,
        material.initialize_state((count,), jnp.float64),
        mass / ref_vol,
        het_params,
        0.0,
        0.0,
    )
    p_state = phx.discretization.MPMParticleState(
        position=position,
        velocity=p_vel,
        deformation_gradient=eye,
        affine_velocity=jnp.zeros_like(eye),
        reference_volume=ref_vol,
        first_piola=init_resp.first_piola,
        reference_energy_density=init_resp.reference_energy_density,
        maximum_wave_speed=init_resp.maximum_wave_speed,
        material_state=init_resp.trial_state,
        physical_deformation_gradient=phys_F0,
    )
    assign_input = gimp_assignment.update_input(position, phys_F0, None)
    dt = 0.003
    schedule = FusedG2P2GMPMSchedule(4, halo_width=2)
    fused = jax.jit(
        lambda s, vb, va: schedule.fused_step(
            splat,
            material,
            APICTransferPlan(),
            TransferredVelocityAdvectionPlan(),
            s,
            vb,
            va,
            mass,
            dt,
            het_params,
            assignment_input=assign_input,
        )
    )(p_state, vel_before, vel_after)
    assert bool(fused.successful)
    # Verify non-trivial block bucket permutation actually occurred.
    assert not np.array_equal(np.asarray(fused.gather_bucket_order), np.arange(count))

    # Independent unfused reference in canonical particle order.
    routes_n = splat.build(position, assignment_input=assign_input)
    g2p = apply_velocity_transfer(
        APICTransferPlan(),
        TransferredVelocityAdvectionPlan(),
        routes_n,
        vel_before,
        vel_after,
        p_vel,
        particles.active_mask,
    )
    next_pos = position + dt * g2p.advection_velocity
    step_inc = eye + dt * g2p.velocity_gradient
    next_F = step_inc @ eye
    next_phys_F = step_inc @ phys_F0
    resp = material.evaluate(
        next_F, p_state.material_state, mass / ref_vol, het_params, dt, dt
    )
    next_input = gimp_assignment.update_input(next_pos, next_phys_F, assign_input)
    routes_next = splat.build(next_pos, assignment_input=next_input)
    ref_payload = build_apic_route_payload(
        routes_next,
        mass,
        g2p.velocity,
        g2p.affine_velocity,
        ref_vol,
        resp.first_piola,
        next_F,
        jnp.zeros_like(position),
        particles.active_mask,
        physical_deformation_gradient=next_phys_F,
    )
    ref_scatter = splat.scatter_route_payload(routes_next, ref_payload).values

    np.testing.assert_allclose(
        fused.particles.first_piola, resp.first_piola, rtol=1e-12, atol=1e-12
    )
    assert fused.particles.physical_deformation_gradient is not None
    np.testing.assert_allclose(
        fused.particles.physical_deformation_gradient, next_phys_F, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        fused.grid_internal_force, ref_scatter[..., 2:4], rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("degree", [2, 3], ids=["bm-quadratic", "bm-cubic"])
@pytest.mark.parametrize("dimension", [1, 2, 3], ids=["1d", "2d", "3d"])
def test_boundary_modified_apic_at_domain_walls_and_bernstein_capability(
    degree: int, dimension: int
) -> None:
    """H4 & M9: BoundaryModifiedBSplineBasis APIC works on walls/corners; Bernstein is honest."""
    assert not QuadraticBernsteinBasis().capabilities.apic_compatible
    basis = BoundaryModifiedBSplineBasis(degree)
    assert basis.capabilities.apic_compatible

    grid = _bounded_grid(9, dimension, upper=1.0)
    # Particle 0 on lower corner (0,...,0), particle 1 on x=0 wall interior, particle 2 on x=1 wall,
    # particle 3 strictly interior.
    pos = np.full((4, dimension), 0.43, dtype=np.float64)
    pos[0, :] = 0.0
    pos[1, 0] = 0.0
    pos[2, 0] = 1.0
    position = jnp.asarray(pos)
    particles = _particles(4, dimension)
    splat = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=basis, boundary="reject"
    ).prepare(particles)
    routes = splat.build(position)
    assert bool(routes.successful)

    # Linear velocity field v(x) = v0 + A x.
    coords = jnp.stack(
        jnp.meshgrid(*grid.vertices().coordinates_by_axis, indexing="ij"), axis=-1
    ).reshape((-1, dimension))
    v0 = jnp.asarray([0.3, -0.2, 0.5][:dimension], dtype=jnp.float64)
    a_mat = jnp.asarray(
        [[0.4, -0.2, 0.1], [0.3, 0.5, -0.25], [-0.15, 0.2, 0.35]], dtype=jnp.float64
    )[:dimension, :dimension]
    grid_vel = v0[None, :] + coords @ a_mat.T

    gathered = gather_apic(routes, grid_vel, particles.active_mask, 1.0e8)
    assert bool(gathered.successful)
    assert bool(jnp.all(jnp.isfinite(gathered.condition_estimate)))
    np.testing.assert_allclose(
        gathered.velocity, v0[None, :] + position @ a_mat.T, rtol=1e-12, atol=1e-12
    )
    # Corner particle 0 has all degenerate axes -> exact minimum-norm C_p = 0.
    np.testing.assert_allclose(gathered.affine_velocity[0], 0.0, atol=1e-14)
    # Wall particles 1 & 2 have zero normal column (axis 0) and exact tangential columns (axis >= 1)!
    np.testing.assert_allclose(gathered.affine_velocity[1, :, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(gathered.affine_velocity[2, :, 0], 0.0, atol=1e-14)
    if dimension > 1:
        np.testing.assert_allclose(
            gathered.affine_velocity[1, :, 1:], a_mat[:, 1:], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            gathered.affine_velocity[2, :, 1:], a_mat[:, 1:], rtol=1e-11, atol=1e-11
        )
    # Interior particle 3 recovers full exact gradient matrix A!
    np.testing.assert_allclose(gathered.affine_velocity[3], a_mat, rtol=1e-11, atol=1e-11)

    # AD wrt grid_vel is finite everywhere including on wall & corner particles.
    grad_vel = jax.grad(
        lambda gv: jnp.sum(
            gather_apic(routes, gv, particles.active_mask, 1.0e8).affine_velocity ** 2
        )
    )(grid_vel)
    assert bool(jnp.all(jnp.isfinite(grad_vel)))

    # M9: Periodic cell-centered layouts must be rejected by validate().
    if dimension == 2 and degree == 2:
        cell_grid = phx.discretization.TensorGridPlan(
            tuple(
                phx.discretization.UniformCellAxisSpec(8, periodic=True) for _ in range(2)
            ),
            axis_names=("x", "y"),
        ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64))
        cell_layout = cell_grid.cells()
        for nodal_basis in (BoundaryModifiedBSplineBasis(2), QuadraticBernsteinBasis()):
            with pytest.raises(ValueError, match="nodal"):
                nodal_basis.validate(cell_layout, cell_grid.structured_axes)
            with pytest.raises(ValueError, match="nodal"):
                phx.discretization.ParticleGridSplatPlan(
                    cell_grid,
                    location=cell_grid.location(cell_layout.offsets),
                    assignment=nodal_basis,
                ).prepare(_particles(1, 2))


def test_distributed_checksum_eager_jit_parity_and_jit_halo_overflow() -> None:
    """H13: Deterministic eager==JIT checksum and fail-closed JIT halo overflow."""
    owner = np.zeros((8, 8), dtype=np.int32)
    owner[4:, :4] = 1
    owner[:4, 4:] = 2
    owner[4:, 4:] = 3
    plan = MPMDistributedPlan(
        (32, 32),
        (4, 4),
        owner,
        device_count=4,
        particle_capacity_per_device=64,
        halo_blocks=1,
    )
    rng = np.random.default_rng(777)
    values = jnp.asarray(rng.normal(size=(8, 8, 2)), dtype=jnp.float64)

    # Eager vs eqx.filter_jit (where plan.block_owner is traced!) checksum parity.
    eager_dense, eager_cs = exchange_block_halo(plan, values)
    jit_dense, jit_cs = eqx.filter_jit(exchange_block_halo)(plan, values)
    np.testing.assert_allclose(jit_dense, eager_dense, rtol=1e-14, atol=1e-14)
    assert int(eager_cs) == int(jit_cs)

    eager_hf = exchange_halo_first(plan, values, halo_capacity=64)
    jit_hf = eqx.filter_jit(lambda p, v: exchange_halo_first(p, v, halo_capacity=64))(
        plan, values
    )
    assert bool(eager_hf.successful) and not bool(eager_hf.overflow)
    assert bool(jit_hf.successful) and not bool(jit_hf.overflow)
    assert int(eager_hf.halo_checksum) == int(jit_hf.halo_checksum) == int(eager_cs)

    # Under JIT, insufficient halo_capacity must fail closed (overflow=True, successful=False).
    jit_overflow = eqx.filter_jit(
        lambda p, v: exchange_halo_first(p, v, halo_capacity=2)
    )(plan, values)
    assert bool(jit_overflow.overflow)
    assert not bool(jit_overflow.successful)
    assert int(jit_overflow.halo_block_count) > 2
    np.testing.assert_array_equal(jit_overflow.exchanged_values, jnp.zeros_like(values))


def test_mac_apic_solid_cut_momentum_conservation_and_rank_deficient_faces() -> None:
    """H14: MAC-APIC solid-cut momentum conservation and rank-deficient open-face G2P."""
    grid = phx.discretization.TensorGridPlan(
        tuple(
            phx.discretization.UniformCellAxisSpec(8, periodic=False) for _ in range(2)
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64))
    fv = phx.discretization.FiniteVolumePlan(grid).prepare()
    operators = phx.discretization.MACOperatorPlan(fv).prepare()

    # Solid wall at x <= 0.35 cuts cells and faces cleanly along x.
    def wall_sdf(points: Array, time: Array, args: object) -> Array:
        del time, args
        return points[..., 0] - jnp.asarray(0.35, dtype=points.dtype)

    certificate = ExactSDFEnclosureCertificate(
        exact_signed_distance_certificate(smooth=True)
    )
    # MACExactSDFMeasurePlan._enclose is outside this slice and uses standard promotion;
    # keep all FLIP particle_to_grid and grid_to_particle_affine assertions under strict_jax.
    with phx.config.context(
        phx.config.NumericsConfig(dtype_promotion="standard", rank_promotion="allow")
    ):
        geometry = MACExactSDFMeasurePlan(
            operators,
            wall_sdf,
            certificate,  # ty: ignore[invalid-argument-type]
            source_id="x-wall",
            subdivisions=8,
        ).prepare(0.0)
    assert bool(geometry.accepted)

    # Particle 0 at [0.38, 0.50]: rank-1 collinear open x-faces and rank-0 single open y-face.
    # Particle 1 at [0.38, 0.48]: off-gridline y so both x-faces and y-faces span y (recovering dy).
    # Particle 2 at [0.68, 0.48]: full-rank interior particle.
    position = jnp.asarray([[0.38, 0.50], [0.38, 0.48], [0.68, 0.48]], dtype=jnp.float64)
    velocity = jnp.asarray(
        [[0.25, -0.40], [0.10, 0.20], [-0.15, 0.30]], dtype=jnp.float64
    )
    affine = jnp.asarray(
        [
            [[1.2, -0.8], [0.9, 1.5]],
            [[0.6, -0.5], [-0.3, 1.1]],
            [[-0.4, 0.7], [0.5, -0.6]],
        ],
        dtype=jnp.float64,
    )
    particles = _particles(3, 2, mass=0.2)
    transfer = FLIPParticleTransferPlan(
        operators, assignment=TensorBSplineSplatAssignment(1)
    ).prepare(particles)
    routes = transfer.build(position)

    # 1. P2G with nonzero affine_velocity at solid-cut boundary must conserve linear momentum!
    p2g = transfer.particle_to_grid(
        routes, velocity, 1.0, geometry=geometry, affine_velocity=affine
    )
    assert bool(p2g.successful)
    assert float(p2g.momentum_balance_defect) < 1.0e-12

    # 2. G2P on rank-0, rank-1, and full-rank solid-cut faces must succeed cleanly!
    # Impose linear tangential variation u_x = 0.5 + 0.8 * y, u_y = -0.3 + 0.6 * y.
    fx_x, fx_y = jnp.meshgrid(
        fv.face_layouts[0].coordinates_by_axis[0],
        fv.face_layouts[0].coordinates_by_axis[1],
        indexing="ij",
    )
    fy_x, fy_y = jnp.meshgrid(
        fv.face_layouts[1].coordinates_by_axis[0],
        fv.face_layouts[1].coordinates_by_axis[1],
        indexing="ij",
    )
    del fx_x, fy_x
    u_face = 0.5 + 0.8 * fx_y
    v_face = -0.3 + 0.6 * fy_y
    face_vel = (u_face, v_face)

    g2p = transfer.grid_to_particle_affine(
        routes, face_vel, face_vel, velocity, mode="apic", geometry=geometry
    )
    assert bool(g2p.successful)
    assert bool(jnp.all(jnp.isfinite(g2p.affine_velocity)))
    # Particle 0: rank-1 x-faces recover du_x/dy=0.8 with 0 normal component; rank-0 y-face gives 0.
    np.testing.assert_allclose(g2p.affine_velocity[0, 0, 1], 0.8, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(g2p.affine_velocity[0, 0, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(g2p.affine_velocity[0, 1, :], 0.0, atol=1e-12)
    # Particle 1: tangential y-derivatives recovered on both components near the cut wall!
    np.testing.assert_allclose(g2p.affine_velocity[1, 0, 1], 0.8, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(g2p.affine_velocity[1, 1, 1], 0.6, rtol=1e-10, atol=1e-10)
    # Particle 2: full-rank interior recovers exact gradient on both axes!
    np.testing.assert_allclose(
        g2p.affine_velocity[2],
        jnp.asarray([[0.0, 0.8], [0.0, 0.6]], dtype=jnp.float64),
        rtol=1e-10,
        atol=1e-10,
    )


def test_flip_affine_dynamic_active_mask_and_pic_flip_mode() -> None:
    """M8: grid_to_particle_affine uses route active mask; pic-flip ignores affine state."""
    grid = phx.discretization.TensorGridPlan(
        tuple(phx.discretization.UniformCellAxisSpec(8, periodic=True) for _ in range(2)),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64))
    fv = phx.discretization.FiniteVolumePlan(grid).prepare()
    operators = phx.discretization.MACOperatorPlan(fv).prepare()
    boundaries = phx.discretization.MACBoundaryPlan(operators).prepare()
    projection = phx.solver.MACFreeSurfaceProjectionPlan(
        operators, boundaries=boundaries, tolerance=1.0e-8
    )
    coords = np.linspace(0.25, 0.75, 4, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    position = jnp.asarray(np.stack((xx.ravel(), yy.ravel()), axis=-1))
    count = position.shape[0]
    particles = _particles(count, 2, mass=0.05)
    transfer = FLIPParticleTransferPlan(
        operators, assignment=TensorBSplineSplatAssignment(2)
    ).prepare(particles)

    # 1. Dynamic active_mask subset disables particles 0 and 5 even though particle set is all active.
    dynamic_active = jnp.asarray([i not in (0, 5) for i in range(count)], dtype=jnp.bool_)
    routes = transfer.build(position, active_mask=dynamic_active)
    face_vel = tuple(
        jnp.ones(layout.shape, dtype=jnp.float64) for layout in fv.face_layouts
    )
    g2p = transfer.grid_to_particle_affine(
        routes, face_vel, face_vel, jnp.ones((count, 2), dtype=jnp.float64), mode="apic"
    )
    assert bool(g2p.successful)
    np.testing.assert_array_equal(g2p.updated_velocity[0], 0.0)
    np.testing.assert_array_equal(g2p.updated_velocity[5], 0.0)
    np.testing.assert_allclose(g2p.updated_velocity[1], 1.0, atol=1e-12)

    # 2. transfer_mode="pic-flip" must NOT pass state.affine_velocity into P2G!
    problem = FLIPProblemIR("pic-flip-check", 1.0, jnp.zeros((2,), dtype=jnp.float64))
    method = phx.discretization.FLIPMethodPlan(
        0.05, liquid_fraction_threshold=0.01, cfl_fraction=0.5
    )
    compiled = compile_flip_problem(problem, transfer, projection, method)
    vel = jnp.broadcast_to(jnp.asarray([0.1, -0.05], dtype=jnp.float64), position.shape)
    nonzero_affine = jnp.broadcast_to(
        jnp.asarray([[2.5, -1.7], [1.9, -2.1]], dtype=jnp.float64), (count, 2, 2)
    )
    state_zero = compiled.initialize_affine_state(position, vel)
    state_nonzero = compiled.initialize_affine_state(
        position, vel, affine_velocity=nonzero_affine
    )
    res_zero = compiled.step_affine_detailed(state_zero, 0.01, transfer_mode="pic-flip")
    res_nonzero = compiled.step_affine_detailed(
        state_nonzero, 0.01, transfer_mode="pic-flip"
    )
    assert bool(res_zero.successful) and bool(res_nonzero.successful)
    np.testing.assert_allclose(
        res_nonzero.accepted_state.runtime.particles.velocity,
        res_zero.accepted_state.runtime.particles.velocity,
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        res_nonzero.accepted_state.affine_velocity, 0.0, atol=1e-14
    )


def test_tlmpm_usf_boundary_cfl_bounds_torque_ledger_and_residual_validity() -> None:
    """M1: TLMPM USF pre-boundary gather, advective/force CFL, torque L_defect, AD, residual ok."""
    # 1. USF applies prescribed boundary BEFORE pre_gather!
    mask = np.zeros((9, 9, 2), dtype=np.bool_)
    values = np.zeros((9, 9, 2), dtype=np.float64)
    # Prescribe x=0.25..0.50 platen moving at vx=+0.5 on lower x nodes.
    mask[:4, :, 0] = True
    values[:4, :, 0] = 0.5
    bc = PrescribedGridVelocityPlan(mask, values)
    prepared_usf, params, ref_pos = _tlmpm_2d_setup(
        TotalLagrangianMPMPlan(schedule=USFMPMSchedule()), boundary=bc
    )
    state0 = prepared_usf.initialize_state(params)
    res_usf = prepared_usf.step(state0, 1.0e-3, params)
    assert bool(res_usf.successful)
    # Without pre-boundary gather, vel_before was 0 so F would stay I!
    # With pre-boundary gather, prescribed boundary creates nonzero velocity gradient on step 1.
    eye = jnp.broadcast_to(
        jnp.eye(2, dtype=jnp.float64), state0.deformation_gradient.shape
    )
    assert (
        float(jnp.max(jnp.abs(res_usf.accepted_state.deformation_gradient - eye))) > 1e-4
    )

    # 2. advective_cfl and force_cfl restrict cfl_step_limit!
    fast_plan = TotalLagrangianMPMPlan(
        acoustic_cfl=10.0, advective_cfl=0.05, force_cfl=10.0, enforce_cfl=False
    )
    prep_fast, params_fast, ref_fast = _tlmpm_2d_setup(fast_plan)
    fast_vel = jnp.broadcast_to(
        jnp.asarray([5.0, 0.0], dtype=jnp.float64), ref_fast.shape
    )
    s_fast = prep_fast.initialize_state(params_fast, velocity=fast_vel)
    r_fast = prep_fast.step(s_fast, 1.0e-5, params_fast)
    expected_adv_cfl = 0.05 * prep_fast.minimum_spacing / 5.0
    np.testing.assert_allclose(r_fast.cfl_step_limit, expected_adv_cfl, rtol=1e-12)

    force_plan = TotalLagrangianMPMPlan(
        acoustic_cfl=10.0, advective_cfl=10.0, force_cfl=0.01, enforce_cfl=False
    )
    grid_f = _bounded_grid(9, 2)
    coords = np.linspace(0.25, 0.75, 4, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    ref_p = jnp.asarray(np.stack((xx.ravel(), yy.ravel()), axis=-1))
    vol = jnp.full((ref_p.shape[0],), (0.5 / 4.0) ** 2, dtype=jnp.float64)
    parts = phx.discretization.ParticleSetPlan(
        jnp.arange(ref_p.shape[0], dtype=jnp.int32), vol * 1000.0, ambient_dimension=2
    ).prepare()
    splat_f = phx.discretization.ParticleGridSplatPlan(
        grid_f, assignment=BoundaryModifiedBSplineBasis(2), boundary="reject"
    ).prepare(parts)
    mat_f = phx.applications.solid_mechanics.NeoHookeanMPMConstitutivePlan(2)

    def gravity_fn(t: Array, pos: Array, vel: Array, args: object) -> Array:
        del t, vel, args
        return jnp.broadcast_to(jnp.asarray([0.0, -20.0], dtype=pos.dtype), pos.shape)

    prep_grav = force_plan.prepare(
        splat_f,
        mat_f,
        ref_p,
        vol,
        external_acceleration=gravity_fn,
        external_acceleration_id="const-gravity-20",
    )
    s_grav = prep_grav.initialize_state(params_fast)
    r_grav = prep_grav.step(s_grav, 1.0e-5, params_fast)
    expected_force_cfl = 0.01 * np.sqrt(prep_grav.minimum_spacing / 20.0)
    np.testing.assert_allclose(r_grav.cfl_step_limit, expected_force_cfl, rtol=1e-11)

    # 3. External torque is balanced in L_defect AND AD wrt velocity at 0 defect has zero NaN!
    assert float(r_grav.ledger.angular_momentum_defect) < 1.0e-12
    assert float(r_grav.ledger.linear_momentum_defect) < 1.0e-12

    def defect_loss(v0: Array) -> Array:
        st = prep_grav.initialize_state(params_fast, velocity=v0)
        out = prep_grav.step(st, 1.0e-5, params_fast)
        return out.ledger.linear_momentum_defect + out.ledger.angular_momentum_defect

    grad_v0 = jax.grad(defect_loss)(jnp.zeros_like(ref_p))
    assert bool(jnp.all(jnp.isfinite(grad_v0)))

    # 4. PreparedTotalLagrangianResidual carries external_acceleration failure into valid!
    def bad_ext(t: Array, pos: Array, vel: Array, args: object) -> Array:
        del t, vel, args
        return jnp.full_like(pos, jnp.nan)

    prep_bad = TotalLagrangianMPMPlan().prepare(
        splat_f,
        mat_f,
        ref_p,
        vol,
        external_acceleration=bad_ext,
        external_acceleration_id="nan-ext",
    )
    s_bad = prep_bad.initialize_state(params_fast)
    bad_res = prep_bad.prepare_residual(s_bad, 1.0e-4, params_fast)
    _, valid_flag = bad_res.evaluate(bad_res.initial_velocity)
    assert not bool(valid_flag)


def test_asflip_zero_weight_stencil_bounds_and_method_plan_advection_contract() -> None:
    """M9: ASFLIP ignores zero-weight stencil nodes; method plans align decoupled PIC advection."""
    # Particle at x=0 wall of BoundaryModifiedBSplineBasis(2): weight[0]=1, weights[1:]=0.
    grid = _bounded_grid(5, 1)
    position = jnp.asarray([[0.0]], dtype=jnp.float64)
    particles = _particles(1, 1)
    splat = phx.discretization.ParticleGridSplatPlan(
        grid, assignment=BoundaryModifiedBSplineBasis(2), boundary="reject"
    ).prepare(particles)
    routes = splat.build(position)
    # Node 0 has velocity 1.0; zero-weight nodes 1..4 have velocity 100.0!
    grid_vel = jnp.asarray([[1.0], [100.0], [100.0], [100.0], [100.0]], dtype=jnp.float64)
    res = apply_velocity_transfer(
        ASFLIPTransferPlan(1.0, separable_ratio=1.0),
        PICAdvectionPlan(),
        routes,
        grid_vel,
        grid_vel,
        jnp.asarray([[50.0]], dtype=jnp.float64),
        particles.active_mask,
    )
    assert bool(res.successful)
    # With zero-weight nodes masked, clamp box is [1.0, 1.0] -> velocity clamped to 1.0 (not 50.0)!
    np.testing.assert_allclose(res.velocity, [[1.0]], atol=1e-13)

    # ExplicitMPMMethodPlan and TotalLagrangianMPMPlan default ASFLIP(decoupled=True) to PICAdvectionPlan
    # and reject conflicting advection plans fail-closed.
    asflip_decoupled = ASFLIPTransferPlan(0.95, decoupled_pic_advection=True)
    asflip_coupled = ASFLIPTransferPlan(0.95, decoupled_pic_advection=False)
    assert isinstance(ExplicitMPMMethodPlan(asflip_decoupled).advection, PICAdvectionPlan)
    assert isinstance(
        ExplicitMPMMethodPlan(asflip_coupled).advection, TransferredVelocityAdvectionPlan
    )
    assert isinstance(
        TotalLagrangianMPMPlan(asflip_decoupled).advection, PICAdvectionPlan
    )
    with pytest.raises(ValueError, match="decoupled_pic_advection=True"):
        ExplicitMPMMethodPlan(
            asflip_decoupled, advection=TransferredVelocityAdvectionPlan()
        )
    with pytest.raises(ValueError, match="decoupled_pic_advection=True"):
        TotalLagrangianMPMPlan(
            asflip_decoupled, advection=TransferredVelocityAdvectionPlan()
        )
