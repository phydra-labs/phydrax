#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Iterator

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax import NonTrainableState, StrictModule
from phydrax.applications.solid_mechanics import (
    certify_hill_mandel_power,
    DEMRVEMicroSolver,
    denoise_stress_tail_window,
    HierarchicalMPMDEMConstitutivePlan,
    HierarchicalMPMDEMParameters,
    HillMandelCertificate,
    rve_cfl_step_limit,
)
from phydrax.discretization.particle import (
    DEMBatchExecutionMode,
    DEMBatchExecutionPlan,
    DEMRuntimeState,
    PreparedCompliantDEMDynamics,
)
from phydrax.equations import MaterialPointArguments
from phydrax.materials import FE2Plan, FE2Result, LinearFE2Plan


pytestmark = pytest.mark.strict_jax


@pytest.fixture
def _strict_dtype_periodic_cell() -> Iterator[None]:
    """Preserve strict dtype promotion while allowing upstream PeriodicCell rank promotion.

    Upstream ``phydrax/discretization/_periodic_cell.py:632`` subtracts ``(3,)`` origin
    from ``(N, 3)`` particle coordinates inside DEM periodic-cell wrapping.
    """
    with phx.config.context(
        phx.config.NumericsConfig(dtype_promotion="strict", rank_promotion="allow")
    ):
        yield


def _bcc_16_positions(*, perturbation: float = 0.0) -> Array:
    """Return 16 sphere centers in a 2x2x2 BCC periodic lattice in ``[0, 1]^3``."""
    pts: list[list[float]] = []
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                pts.append([0.125 + 0.5 * ix, 0.125 + 0.5 * iy, 0.125 + 0.5 * iz])
                pts.append([0.375 + 0.5 * ix, 0.375 + 0.5 * iy, 0.375 + 0.5 * iz])
    arr = np.asarray(pts, dtype=np.float64)
    if perturbation > 0.0:
        rng = np.random.default_rng(42)
        offsets = rng.uniform(-perturbation, perturbation, size=arr.shape)
        offsets = offsets - np.mean(offsets, axis=0, keepdims=True)
        arr = (arr + offsets) % 1.0
    return jnp.asarray(arr, dtype=jnp.float64)


def _build_periodic_rve(
    *,
    radius: float = 0.220,
    normal_stiffness: float = 1.0e4,
    tangential_stiffness: float | None = 4.0e3,
    restitution: float = 0.7,
    friction: float = 0.5,
    perturbation: float = 0.0,
) -> tuple[PreparedCompliantDEMDynamics, DEMRuntimeState]:
    """Compile a 16-sphere 3-D periodic BCC DEM RVE with full dense-pair authority."""
    count = 16
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int32),
        jnp.ones((count,), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    spheres = phx.discretization.RigidSphereSetPlan(
        jnp.full((count,), radius, dtype=jnp.float64),
        jnp.zeros((count,), dtype=jnp.int32),
    )
    materials = phx.equations.DEMMaterialTable(
        jnp.asarray([2.0e6], dtype=jnp.float64),
        jnp.asarray([0.25], dtype=jnp.float64),
        jnp.asarray([[restitution]], dtype=jnp.float64),
        jnp.asarray([[friction]], dtype=jnp.float64),
    )
    tangential = (
        None
        if tangential_stiffness is None
        else phx.discretization.CundallStrackTangentialPlan(tangential_stiffness)
    )
    control = phx.discretization.DEMPeriodicCellControlPlan(
        jnp.zeros((3, 3), dtype=jnp.float64),
        strain_rate_mask=jnp.ones((3, 3), dtype=jnp.bool_),
        maximum_strain_increment=0.1,
        maximum_condition_number=2.0,
    )
    method = phx.discretization.CompliantDEMMethodPlan(
        phx.discretization.DEMContactModelPlan(
            phx.discretization.LinearSpringDashpotNormalPlan(normal_stiffness),
            tangential=tangential,
        ),
        periodic_cell_control=control,
        maximum_overlap_fraction=0.35,
    )
    problem = phx.equations.DiscreteElementProblemIR(
        "hierarchical-rve-bcc16",
        materials,
        gravity=jnp.zeros((3,), dtype=jnp.float64),
    )
    cell = phx.discretization.PeriodicCell(
        jnp.eye(3, dtype=jnp.float64),
        periodic_axes=(True, True, True),
        maximum_condition_number=2.0,
    )
    neighborhood = phx.discretization.DenseParticleNeighborhoodPlan(
        count * (count - 1) // 2, box=cell
    )
    compiled = phx.equations.compile_discrete_element_problem(
        problem, particles, spheres, method, neighborhood=neighborhood
    )
    positions = _bcc_16_positions(perturbation=perturbation)
    state = compiled.initialize_state(
        0.0,
        positions,
        jnp.zeros((count, 3), dtype=jnp.float64),
    )
    return compiled.dynamics, state


# ---------------------------------------------------------------------------
# 1. FE2Plan / LinearFE2Plan / FE2Result StrictModule & PyTree Contracts
# ---------------------------------------------------------------------------


def test_fe2_strict_module_pytree_and_fingerprint_determinism() -> None:
    loc = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (2, 2, 2))
    stiff = jnp.asarray(
        (jnp.eye(2, dtype=jnp.float64) * 2.0, jnp.eye(2, dtype=jnp.float64) * 4.0)
    )
    weights = jnp.asarray((1.0, 3.0), dtype=jnp.float64)

    linear_a = LinearFE2Plan.create(loc, stiff, weights)
    linear_b = LinearFE2Plan.create(loc, stiff, weights)
    linear_c = LinearFE2Plan.create(loc, stiff * 1.5, weights)

    assert isinstance(linear_a, StrictModule)
    assert isinstance(linear_a, NonTrainableState)
    assert linear_a.plan_id == linear_b.plan_id
    assert linear_a.plan_id != linear_c.plan_id
    leaves = jax.tree.leaves(linear_a)
    assert len(leaves) == 3
    assert all(isinstance(leaf, Array) for leaf in leaves)

    res = jax.jit(lambda plan, eps: plan.evaluate(eps))(
        linear_a, jnp.asarray((0.1, 0.2), dtype=jnp.float64)
    )
    assert isinstance(res, FE2Result)
    assert isinstance(res, StrictModule)
    assert len(jax.tree.leaves(res)) == 3
    assert jnp.allclose(res.average_stress, jnp.asarray((0.35, 0.7), dtype=jnp.float64))
    assert jnp.allclose(res.consistent_tangent, jnp.eye(2, dtype=jnp.float64) * 3.5)
    assert jnp.isclose(res.micro_residual_norm, 0.0)

    # FE2Plan wraps both plain functions and callable StrictModule PyTrees.
    class _CallableMicro(StrictModule, NonTrainableState):
        modulus: Array

        def __call__(self, strain: Array) -> FE2Result:
            stress = self.modulus * strain
            tangent = self.modulus * jnp.eye(strain.shape[0], dtype=strain.dtype)
            return FE2Result(stress, tangent, jnp.zeros((), dtype=strain.dtype))

    micro = _CallableMicro(jnp.asarray(5.0, dtype=jnp.float64))
    fe2_a = FE2Plan(micro)
    fe2_b = FE2Plan(micro)
    assert isinstance(fe2_a, StrictModule)
    assert isinstance(fe2_a, NonTrainableState)
    assert fe2_a.plan_id == fe2_b.plan_id
    # Callable PyTree array leaves stay visible as dynamic leaves.
    assert len(jax.tree.leaves(fe2_a)) == 1
    out = eqx.filter_jit(lambda p, s: p.evaluate(s))(
        fe2_a, jnp.asarray((0.2, -0.1), dtype=jnp.float64)
    )
    assert jnp.allclose(out.average_stress, jnp.asarray((1.0, -0.5), dtype=jnp.float64))

    with pytest.raises(TypeError, match="callable"):
        FE2Plan(123)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="positive"):
        LinearFE2Plan.create(loc, stiff, jnp.asarray((-1.0, 2.0), dtype=jnp.float64))
    with pytest.raises(ValueError, match="nonempty"):
        FE2Plan(micro, plan_id="")


# ---------------------------------------------------------------------------
# 2. Pure-Functional CFL Limiter, Tail-Window Denoising, & Hill-Mandel Kernel
# ---------------------------------------------------------------------------


def test_rve_cfl_step_limit_inverse_velocity_gradient_scaling() -> None:
    h_mat = jnp.eye(3, dtype=jnp.float64)
    l_base = jnp.asarray(
        [[0.5, 0.2, 0.0], [0.0, -0.3, 0.1], [0.0, 0.0, 0.0]], dtype=jnp.float64
    )
    r_min = jnp.asarray(0.22, dtype=jnp.float64)

    dt_1 = rve_cfl_step_limit(l_base, h_mat, r_min, displacement_limit_fraction=0.05)
    dt_2 = rve_cfl_step_limit(
        2.0 * l_base, h_mat, r_min, displacement_limit_fraction=0.05
    )
    dt_5 = rve_cfl_step_limit(
        5.0 * l_base, h_mat, r_min, displacement_limit_fraction=0.05
    )

    assert jnp.isclose(dt_1 / dt_2, 2.0, rtol=1.0e-13, atol=1.0e-13)
    assert jnp.isclose(dt_1 / dt_5, 5.0, rtol=1.0e-13, atol=1.0e-13)

    # Batched JIT execution with distinct velocity gradients across 4 lanes.
    scales = jnp.asarray([1.0, 2.0, 4.0, 8.0], dtype=jnp.float64)
    l_batch = scales[:, None, None] * l_base[None, :, :]
    h_batch = jnp.broadcast_to(h_mat, (4, 3, 3))
    dt_batch = jax.jit(rve_cfl_step_limit)(l_batch, h_batch, r_min)
    assert dt_batch.shape == (4,)
    assert jnp.allclose(dt_batch * scales, dt_1, rtol=1.0e-13, atol=1.0e-13)

    # Zero velocity gradient hits the finite positive floor cleanly.
    dt_zero = rve_cfl_step_limit(
        jnp.zeros((3, 3), dtype=jnp.float64), h_mat, r_min, eps=1.0e-12
    )
    assert jnp.isfinite(dt_zero)
    assert jnp.isclose(dt_zero, 0.05 * 0.22 / 1.0e-12, rtol=1.0e-13)


def test_tail_window_denoising_exact_linear_ramp_and_variance_reduction() -> None:
    window = 16
    times = jnp.linspace(0.0, 1.0e-2, window, dtype=jnp.float64)
    intercept = jnp.asarray(
        [[-100.0, 12.0, 0.0], [12.0, -80.0, -5.0], [0.0, -5.0, -60.0]],
        dtype=jnp.float64,
    )
    slope = jnp.asarray(
        [[-2.0e4, 4.0e3, 0.0], [4.0e3, -1.5e4, 1.0e3], [0.0, 1.0e3, -1.2e4]],
        dtype=jnp.float64,
    )
    ramp = intercept[None, :, :] + times[:, None, None] * slope[None, :, :]
    exact_end = ramp[-1]

    ols_ramp = jax.jit(
        lambda s, t: denoise_stress_tail_window(s, t, denoise_kind="weighted-ols")
    )(ramp, times)
    mean_ramp = denoise_stress_tail_window(ramp, times, denoise_kind="mean")
    raw_ramp = denoise_stress_tail_window(ramp, times, denoise_kind="none")

    assert jnp.allclose(raw_ramp, exact_end, atol=1.0e-14)
    assert jnp.allclose(ols_ramp, exact_end, rtol=1.0e-12, atol=1.0e-12)
    # Mean has nonzero midpoint lag on a linear ramp whereas weighted-ols is unbiased.
    assert float(jnp.linalg.norm(mean_ramp - exact_end)) > 10.0

    # Ensemble noise variance check: both mean and weighted-ols reduce variance.
    rng = np.random.default_rng(7)
    n_trials = 64
    noise = jnp.asarray(
        rng.normal(0.0, 25.0, size=(n_trials, window, 3, 3)), dtype=jnp.float64
    )
    noise = 0.5 * (noise + jnp.swapaxes(noise, -1, -2))
    noisy_constant = intercept[None, None, :, :] + noise
    noisy_ramp = ramp[None, :, :, :] + noise

    raw_c = jax.vmap(lambda s: denoise_stress_tail_window(s, times, denoise_kind="none"))(
        noisy_constant
    )
    mean_c = jax.vmap(
        lambda s: denoise_stress_tail_window(s, times, denoise_kind="mean")
    )(noisy_constant)
    ols_c = jax.vmap(
        lambda s: denoise_stress_tail_window(s, times, denoise_kind="weighted-ols")
    )(noisy_constant)

    var_raw = float(jnp.mean((raw_c - intercept[None, :, :]) ** 2))
    var_mean = float(jnp.mean((mean_c - intercept[None, :, :]) ** 2))
    var_ols = float(jnp.mean((ols_c - intercept[None, :, :]) ** 2))
    assert var_mean < 0.15 * var_raw
    assert var_ols < 0.45 * var_raw

    # On a noisy linear ramp, weighted-ols beats both raw (high variance) and mean (lag bias).
    raw_r = jax.vmap(lambda s: denoise_stress_tail_window(s, times, denoise_kind="none"))(
        noisy_ramp
    )
    mean_r = jax.vmap(
        lambda s: denoise_stress_tail_window(s, times, denoise_kind="mean")
    )(noisy_ramp)
    ols_r = jax.vmap(
        lambda s: denoise_stress_tail_window(s, times, denoise_kind="weighted-ols")
    )(noisy_ramp)
    mse_raw_r = float(jnp.mean((raw_r - exact_end[None, :, :]) ** 2))
    mse_mean_r = float(jnp.mean((mean_r - exact_end[None, :, :]) ** 2))
    mse_ols_r = float(jnp.mean((ols_r - exact_end[None, :, :]) ** 2))
    assert mse_ols_r < 0.5 * mse_raw_r
    assert mse_ols_r < mse_mean_r

    # Partial valid mask (e.g., only 1 valid sample) falls back cleanly without NaN.
    mask_one = jnp.zeros((window,), dtype=jnp.bool_).at[-1].set(True)
    ols_one = denoise_stress_tail_window(
        ramp, times, denoise_kind="weighted-ols", valid_mask=mask_one
    )
    assert jnp.allclose(ols_one, exact_end, atol=1.0e-13)

    with pytest.raises(ValueError, match="denoise_kind"):
        denoise_stress_tail_window(
            ramp,
            times,
            denoise_kind="bad-mode",  # ty: ignore[invalid-argument-type]
        )


def test_certify_hill_mandel_power_exact_and_fail_closed() -> None:
    branch = jnp.asarray(
        [[0.2, 0.1, 0.1], [-0.2, 0.1, 0.1], [0.1, -0.2, 0.15]], dtype=jnp.float64
    )
    # Normal contact forces aligned with branch vectors -> symmetric Love-Weber stress.
    forces = 1.0e3 * branch
    volume = jnp.asarray(1.25, dtype=jnp.float64)
    sigma = -jnp.einsum("ci,cj->ij", forces, branch) / volume
    vel_grad = jnp.asarray(
        [[-0.2, 0.05, 0.0], [0.05, -0.1, 0.02], [0.0, 0.02, -0.05]],
        dtype=jnp.float64,
    )
    v_rel_closing = -jnp.einsum("ij,cj->ci", vel_grad, branch)

    cert = certify_hill_mandel_power(
        sigma, vel_grad, forces, v_rel_closing, volume, tolerance=1.0e-8
    )
    assert isinstance(cert, HillMandelCertificate)
    assert bool(cert.certified)
    assert float(cert.power_residual) < 1.0e-13
    assert jnp.isclose(cert.macro_power, cert.micro_power, rtol=1.0e-13)

    # Perturbed contact velocity breaks micro-macro power balance -> fail closed.
    bad_cert = certify_hill_mandel_power(
        sigma, vel_grad, forces, 1.5 * v_rel_closing, volume, tolerance=1.0e-2
    )
    assert not bool(bad_cert.certified)
    assert float(bad_cert.power_residual) > 0.1

    # Non-positive volume fails closed.
    neg_vol = certify_hill_mandel_power(
        sigma, vel_grad, forces, v_rel_closing, jnp.asarray(-1.0, dtype=jnp.float64)
    )
    assert not bool(neg_vol.certified)


# ---------------------------------------------------------------------------
# 3. Batched Hierarchical MPM x DEM Constitutive Law (batch = 4, jax.jit)
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("_strict_dtype_periodic_cell")
def test_hierarchical_batched_exact_substepping_cfl_and_6comp_plane_strain() -> None:
    dynamics, template_state = _build_periodic_rve()
    plan = HierarchicalMPMDEMConstitutivePlan(
        2,
        dynamics,
        template_state,
        denoise_kind="weighted-ols",
        tail_window=4,
        hill_mandel_tolerance=1.0e-6,
        enforce_hill_mandel=True,
    )
    assert plan.dimension == 2
    assert plan.kinematics == "plane_strain"
    assert plan.capabilities.supports_implicit
    assert plan.capabilities.has_algorithmic_tangent

    batch = 4
    state0 = plan.initialize_state((batch,), jnp.float64)
    rho = jnp.full((batch,), 1800.0, dtype=jnp.float64)
    # Non-integer ratio: dt_macro / dt_dem_target = 1.0e-3 / 3.0e-4 = 3.333 -> N_sub = 4.
    params = HierarchicalMPMDEMParameters(
        3.0e-4, local_damping=0.25, displacement_limit_fraction=0.05
    )
    dt_macro = jnp.asarray(1.0e-3, dtype=jnp.float64)

    # 4 distinct 2-D plane-strain macro deformation gradients across the 4 MPM lanes.
    f_batch = jnp.asarray(
        [
            [[0.990, 0.000], [0.000, 1.000]],  # uniaxial x compression
            [[0.980, 0.000], [0.000, 1.000]],  # 2x uniaxial x compression rate
            [[0.992, 0.008], [0.000, 0.996]],  # combined compression + simple shear
            [[0.995, 0.005], [0.005, 0.995]],  # biaxial + pure shear
        ],
        dtype=jnp.float64,
    )

    eval_jit = eqx.filter_jit(
        lambda f_in, s_in, r_in, p_in, t_in, dt_in: plan.evaluate(
            f_in, s_in, r_in, p_in, t_in, dt_in
        )
    )
    resp = eval_jit(
        f_batch, state0, rho, params, jnp.asarray(0.0, dtype=jnp.float64), dt_macro
    )

    assert bool(jnp.all(resp.successful))
    assert bool(jnp.all(resp.admissible))
    assert resp.first_piola.shape == (batch, 2, 2)
    assert resp.trial_state.shape == (batch,) + plan.state_shape
    assert jnp.all(resp.diagnostics["substep_count"] == 4)

    # Exact final cell matrix H_final == F_macro_3d @ H_0 to < 1e-12 (zero overshoot!).
    h0 = plan.reference_cell_matrix
    f_3d = (
        jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (batch, 3, 3))
        .at[:, :2, :2]
        .set(f_batch)
    )
    expected_h = jnp.einsum("bij,jk->bik", f_3d, h0)
    assert jnp.allclose(resp.diagnostics["cell_matrix"], expected_h, atol=1.0e-12)

    # Unpacked RVE states match the exact cell matrix and preserve 6-component stress.
    unpacked = plan.unpack_state(resp.trial_state)
    assert jnp.allclose(unpacked.cell_matrix, expected_h, atol=1.0e-12)
    assert jnp.allclose(unpacked.deformation_gradient, f_3d, atol=1.0e-12)
    assert jnp.allclose(
        unpacked.cauchy_stress_voigt,
        resp.diagnostics["cauchy_stress_voigt"],
        atol=1.0e-12,
    )

    # Multi-step exactness: second macro step achieves H_final_2 == F_2 @ H_0 to < 1e-12.
    f_batch_2 = jnp.einsum("bij,bjk->bik", f_batch, f_batch)
    resp_2 = eval_jit(
        f_batch_2,
        resp.trial_state,
        rho,
        params,
        dt_macro,
        dt_macro,
    )
    assert bool(jnp.all(resp_2.successful))
    f_3d_2 = (
        jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (batch, 3, 3))
        .at[:, :2, :2]
        .set(f_batch_2)
    )
    expected_h_2 = jnp.einsum("bij,jk->bik", f_3d_2, h0)
    assert jnp.allclose(resp_2.diagnostics["cell_matrix"], expected_h_2, atol=1.0e-12)

    # Explicit dt_rve CFL limit scales inversely with macro velocity gradient norm!
    # Lane 0 has dF_xx = -0.01, lane 1 has dF_xx = -0.02 -> L_1 = 2 * L_0 (up to 1/0.98 vs 1/0.99).
    dt_lane0 = float(resp.suggested_step[0])
    dt_lane1 = float(resp.suggested_step[1])
    assert dt_lane0 > 0.0 and dt_lane1 > 0.0
    assert np.isclose(dt_lane0 / dt_lane1, 2.0, rtol=2.0e-2)

    # Full 6-component symmetric stress preservation under 2-D plane strain:
    # Out-of-plane sigma_zz is strictly nonzero (compressive < 0) and increases in
    # magnitude with larger in-plane compression (lane 1 vs lane 0)!
    sigma_3d = resp.diagnostics["cauchy_stress_3d"]
    sigma_zz = resp.diagnostics["out_of_plane_stress"]
    assert sigma_3d.shape == (batch, 3, 3)
    assert jnp.allclose(sigma_3d, jnp.swapaxes(sigma_3d, -1, -2), atol=1.0e-12)
    assert bool(jnp.all(sigma_zz < -1.0))
    assert float(sigma_zz[1]) < float(
        sigma_zz[0]
    )  # stronger compression -> more negative sigma_zz
    assert float(sigma_zz[0]) < float(plan.initial_cauchy_voigt[2])

    # First Piola-Kirchhoff identity P_3d == J * sigma_3d @ F_3d^{-T} to < 1e-12.
    p_3d = resp.diagnostics["first_piola_3d"]
    tau_3d = resp.diagnostics["kirchhoff_stress_3d"]
    j_det = resp.diagnostics["determinant"]
    assert jnp.allclose(tau_3d, j_det[:, None, None] * sigma_3d, atol=1.0e-11)
    assert jnp.allclose(
        jnp.einsum("bij,bkj->bik", p_3d, f_3d), tau_3d, rtol=1.0e-12, atol=1.0e-11
    )
    assert jnp.allclose(resp.first_piola, p_3d[:, :2, :2], atol=1.0e-13)

    # Hill-Mandel virtual power balance certified to machine precision on BCC RVE!
    assert bool(jnp.all(resp.diagnostics["hill_mandel_certified"]))
    assert float(jnp.max(resp.diagnostics["hill_mandel_residual"])) < 1.0e-11
    assert bool(jnp.all(resp.diagnostics["hill_mandel_macro_power"] > 0.0))


@pytest.mark.usefixtures("_strict_dtype_periodic_cell")
def test_kruyt_6x6_tangent_symmetry_spd_and_fd_alignment() -> None:
    # Nearly elastic restitution (e=0.9999) + quasi-static step so FD measures elastic tangent.
    dynamics, template_state = _build_periodic_rve(
        restitution=0.9999, normal_stiffness=1.0e4, tangential_stiffness=4.0e3
    )
    plan = HierarchicalMPMDEMConstitutivePlan(
        3,
        dynamics,
        template_state,
        denoise_kind="none",
        tail_window=4,
        hill_mandel_tolerance=1.0e-4,
        enforce_hill_mandel=True,
        include_kinetic_stress=False,
        include_geometric_tangent=False,
    )
    state0 = plan.initialize_state((), jnp.float64)
    rho = jnp.asarray(1800.0, dtype=jnp.float64)
    params = HierarchicalMPMDEMParameters(
        2.5e-3, local_damping=0.0, displacement_limit_fraction=0.1
    )
    dt_macro = jnp.asarray(1.0e-2, dtype=jnp.float64)
    eye3 = jnp.eye(3, dtype=jnp.float64)

    lin0 = eqx.filter_jit(
        lambda f_in: plan.evaluate_linearized(
            f_in,
            state0,
            rho,
            params,
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
        )
    )(eye3)
    assert bool(lin0.response.successful)
    assert bool(lin0.tangent_successful)
    assert lin0.algorithmic_tangent.shape == (3, 3, 3, 3)

    c_voigt = lin0.response.diagnostics["kruyt_voigt_tangent"]
    assert c_voigt.shape == (6, 6)
    assert jnp.allclose(c_voigt, c_voigt.T, atol=1.0e-12)
    eigvals = np.linalg.eigvalsh(np.asarray(c_voigt))
    assert np.all(eigvals > 0.0)

    # Central finite-difference 6x6 macro stress-strain tangent via FE2Plan!
    fe2 = plan.as_fe2_plan(state0, params, reference_density=rho, step_size=dt_macro)
    assert isinstance(fe2, FE2Plan)
    assert isinstance(fe2.micro_solver, DEMRVEMicroSolver)
    eps_fd = 1.0e-5
    c_fd_cols: list[np.ndarray] = []
    for col in range(6):
        e_vec = jnp.zeros((6,), dtype=jnp.float64).at[col].set(eps_fd)
        res_plus = fe2.evaluate(e_vec)
        res_minus = fe2.evaluate(-e_vec)
        assert isinstance(res_plus, FE2Result)
        c_fd_cols.append(
            np.asarray(
                (res_plus.average_stress - res_minus.average_stress) / (2.0 * eps_fd)
            )
        )
    c_fd = np.stack(c_fd_cols, axis=1)
    c_kruyt = np.asarray(c_voigt)

    cos_sim = float(
        np.sum(c_kruyt * c_fd) / (np.linalg.norm(c_kruyt) * np.linalg.norm(c_fd))
    )
    rel_diff = float(np.linalg.norm(c_kruyt - c_fd) / np.linalg.norm(c_kruyt))
    assert cos_sim > 0.995
    assert rel_diff < 0.05

    # Perturbed non-centrosymmetric packing: grains rearrange non-affinely, yet Kruyt
    # Voigt tangent still aligns closely (cos_sim > 0.9) and remains symmetric PSD.
    dyn_pert, state_pert = _build_periodic_rve(
        perturbation=0.008,
        restitution=0.999,
        normal_stiffness=1.0e4,
        tangential_stiffness=4.0e3,
    )
    plan_pert = HierarchicalMPMDEMConstitutivePlan(
        3,
        dyn_pert,
        state_pert,
        denoise_kind="weighted-ols",
        tail_window=4,
        hill_mandel_tolerance=0.25,
        enforce_hill_mandel=False,
        include_kinetic_stress=False,
    )
    s0_p = plan_pert.initialize_state((), jnp.float64)
    lin_p = plan_pert.evaluate_linearized(
        eye3,
        s0_p,
        rho,
        params,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    c_kruyt_p = np.asarray(lin_p.response.diagnostics["kruyt_voigt_tangent"])
    assert np.allclose(c_kruyt_p, c_kruyt_p.T, atol=1.0e-12)
    assert np.all(np.linalg.eigvalsh(c_kruyt_p) >= -1.0e-10)

    fe2_p = plan_pert.as_fe2_plan(s0_p, params, reference_density=rho, step_size=dt_macro)
    c_fd_p_cols: list[np.ndarray] = []
    for col in range(6):
        e_vec = jnp.zeros((6,), dtype=jnp.float64).at[col].set(eps_fd)
        rp = fe2_p.evaluate(e_vec)
        rm = fe2_p.evaluate(-e_vec)
        c_fd_p_cols.append(
            np.asarray((rp.average_stress - rm.average_stress) / (2.0 * eps_fd))
        )
    c_fd_p = np.stack(c_fd_p_cols, axis=1)
    cos_sim_p = float(
        np.sum(c_kruyt_p * c_fd_p) / (np.linalg.norm(c_kruyt_p) * np.linalg.norm(c_fd_p))
    )
    assert cos_sim_p > 0.90


@pytest.mark.usefixtures("_strict_dtype_periodic_cell")
def test_hierarchical_rve_denoising_hill_mandel_failure_and_batch_modes() -> None:
    # Perturbed non-centrosymmetric packing with low damping generates grain vibrations.
    dynamics, template_state = _build_periodic_rve(
        perturbation=0.012,
        restitution=0.9,
        normal_stiffness=1.0e4,
        tangential_stiffness=4.0e3,
    )
    params = HierarchicalMPMDEMParameters(
        2.5e-4, local_damping=0.05, displacement_limit_fraction=0.05
    )
    rho = jnp.asarray(1800.0, dtype=jnp.float64)
    f_step = jnp.asarray([[0.992, 0.004], [0.0, 0.998]], dtype=jnp.float64)
    dt_macro = jnp.asarray(4.0e-3, dtype=jnp.float64)

    # Impossibly tight Hill-Mandel tolerance on a vibrating non-centrosymmetric RVE fails closed.
    strict_plan = HierarchicalMPMDEMConstitutivePlan(
        2,
        dynamics,
        template_state,
        denoise_kind="weighted-ols",
        tail_window=8,
        hill_mandel_tolerance=1.0e-14,
        enforce_hill_mandel=True,
    )
    s0 = strict_plan.initialize_state((), jnp.float64)
    strict_resp = strict_plan.evaluate(f_step, s0, rho, params, 0.0, dt_macro)
    assert not bool(strict_resp.diagnostics["hill_mandel_certified"])
    assert not bool(strict_resp.successful)
    assert not bool(strict_resp.admissible)
    assert jnp.array_equal(strict_resp.trial_state, s0)

    # All DEMBatchExecutionMode policies yield consistent batched evaluations & round-trip pack/unpack.
    dyn_bcc, state_bcc = _build_periodic_rve()
    f_batch = jnp.broadcast_to(f_step, (4, 2, 2))
    rho_batch = jnp.full((4,), 1800.0, dtype=jnp.float64)
    outputs: list[Array] = []
    for mode in DEMBatchExecutionMode:
        plan_mode = HierarchicalMPMDEMConstitutivePlan(
            2,
            dyn_bcc,
            state_bcc,
            batch_plan=DEMBatchExecutionPlan(mode),
            denoise_kind="weighted-ols",
            tail_window=4,
            hill_mandel_tolerance=1.0e-5,
            enforce_hill_mandel=True,
        )
        sb = plan_mode.initialize_state((4,), jnp.float64)
        unpacked = plan_mode.unpack_state(sb)
        repacked = plan_mode.pack_state(
            unpacked.rve_state,
            unpacked.deformation_gradient,
            unpacked.cauchy_stress_voigt,
        )
        assert jnp.allclose(repacked, sb, atol=1.0e-14)
        resp_m = plan_mode.evaluate(
            f_batch, sb, rho_batch, params, 0.0, jnp.asarray(1.0e-3, dtype=jnp.float64)
        )
        assert bool(jnp.all(resp_m.successful))
        outputs.append(resp_m.first_piola)
    assert jnp.allclose(outputs[0], outputs[1], atol=1.0e-14)
    assert jnp.allclose(outputs[0], outputs[2], atol=1.0e-14)


# ---------------------------------------------------------------------------
# 4. End-to-End Integration with PreparedMPMDynamics
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("_strict_dtype_periodic_cell")
def test_prepared_mpm_dynamics_end_to_end_with_hierarchical_dem_constitutive() -> None:
    rve_dynamics, template_state = _build_periodic_rve(
        radius=0.220, normal_stiffness=1.0e4, tangential_stiffness=4.0e3, restitution=0.7
    )
    material = HierarchicalMPMDEMConstitutivePlan(
        2,
        rve_dynamics,
        template_state,
        denoise_kind="weighted-ols",
        tail_window=4,
        hill_mandel_tolerance=1.0e-4,
        enforce_hill_mandel=True,
    )

    bounds = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64)
    nodal = phx.discretization.TensorGridPlan(
        (phx.discretization.UniformAxisSpec(4, periodic=True, endpoint=False),) * 2,
        axis_names=("x", "y"),
    ).prepare(bounds)
    positions = jnp.asarray(
        [[0.125, 0.125], [0.625, 0.125], [0.125, 0.625], [0.625, 0.625]],
        dtype=jnp.float64,
    )
    volumes = jnp.full((4,), 0.25, dtype=jnp.float64)
    masses = jnp.full((4,), 450.0, dtype=jnp.float64)  # rho = 1800 kg/m^3
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(4, dtype=jnp.int32), masses, ambient_dimension=2
    ).prepare()
    splat = phx.discretization.ParticleGridSplatPlan(
        nodal, assignment=phx.discretization.TensorBSplineSplatAssignment(2)
    ).prepare(particles)

    compiled = phx.equations.compile_material_point_problem(
        phx.equations.MaterialPointProblemIR("mpm-dem-hierarchical-e2e", material),
        particles,
        splat,
        phx.discretization.ExplicitMPMMethodPlan(),
        phx.discretization.MPMParticleDomainPlan(
            bounds, periodic=(True, True), support_margin=0.0
        ),
    )

    params = HierarchicalMPMDEMParameters(
        5.0e-4, local_damping=0.3, displacement_limit_fraction=0.05
    )
    arguments = MaterialPointArguments(params)

    # Smooth non-uniform velocity field induces compressive & shear gradients across MPM points.
    velocities = jnp.stack(
        (
            0.2 * jnp.sin(2.0 * jnp.pi * positions[:, 0]),
            -0.15 * jnp.cos(2.0 * jnp.pi * positions[:, 1]),
        ),
        axis=-1,
    )
    state = compiled.initialize_state(positions, velocities, volumes, arguments)
    assert state.particles.material_state.shape == (4,) + material.state_shape

    step_fn = eqx.filter_jit(
        lambda st, dt: compiled.dynamics.step_detailed(st, dt, arguments)
    )
    dt_step = jnp.asarray(1.0e-3, dtype=jnp.float64)
    step1 = step_fn(state, dt_step)
    assert bool(step1.successful)
    assert bool(jnp.all(jnp.isfinite(step1.accepted_state.particles.position)))
    assert bool(jnp.all(jnp.isfinite(step1.accepted_state.particles.first_piola)))

    step2 = step_fn(step1.accepted_state, dt_step)
    assert bool(step2.successful)
    assert bool(jnp.all(jnp.isfinite(step2.accepted_state.particles.position)))
    assert bool(jnp.all(jnp.isfinite(step2.accepted_state.particles.first_piola)))
    assert float(step2.restriction.material) > 0.0

    # Verify each MPM particle's unpacked DEM RVE cell tracks its exact macro F_p @ H_0
    # and preserves non-zero out-of-plane sigma_zz under 2-D plane strain!
    unpacked2 = material.unpack_state(step2.accepted_state.particles.material_state)
    f2_2d = step2.accepted_state.particles.deformation_gradient
    assert not bool(
        jnp.allclose(f2_2d, jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (4, 2, 2)))
    )
    f2_3d = (
        jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (4, 3, 3))
        .at[:, :2, :2]
        .set(f2_2d)
    )
    expected_h2 = jnp.einsum("bij,jk->bik", f2_3d, material.reference_cell_matrix)
    assert jnp.allclose(unpacked2.cell_matrix, expected_h2, atol=1.0e-12)
    assert bool(jnp.all(unpacked2.cauchy_stress_voigt[:, 2] < -1.0))


def test_rve_helpers_ad_jvp_grad_strict_jax() -> None:
    """Verify AD (grad/jvp) through rve_cfl_step_limit and denoise_stress_tail_window under full strict_jax."""
    h_mat = jnp.eye(3, dtype=jnp.float64)
    g_zero = jax.grad(lambda l_m: rve_cfl_step_limit(l_m, h_mat, 0.2))(
        jnp.zeros((3, 3), dtype=jnp.float64)
    )
    assert bool(jnp.all(jnp.isfinite(g_zero)))

    l_nz = jnp.asarray(
        [[0.2, 0.1, 0.0], [0.0, -0.1, 0.0], [0.0, 0.0, 0.05]], dtype=jnp.float64
    )
    g_nz = jax.grad(lambda l_m: rve_cfl_step_limit(l_m, h_mat, 0.2))(l_nz)
    eps = 1.0e-6
    d_l = jnp.zeros((3, 3), dtype=jnp.float64).at[0, 0].set(eps)
    fd_00 = float(
        (
            rve_cfl_step_limit(l_nz + d_l, h_mat, 0.2)
            - rve_cfl_step_limit(l_nz - d_l, h_mat, 0.2)
        )
        / (2.0 * eps)
    )
    assert abs(float(g_nz[0, 0]) - fd_00) / max(abs(fd_00), 1.0e-12) < 1.0e-6

    times = jnp.asarray([0.0, 1.0, 2.0, 3.0], dtype=jnp.float64)
    stresses = jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64)
    _, jvp_ols = jax.jvp(
        lambda s: denoise_stress_tail_window(s, times, denoise_kind="weighted-ols"),
        (stresses,),
        (jnp.ones_like(stresses),),
    )
    np.testing.assert_allclose(jvp_ols, 1.0, atol=1.0e-13)


@pytest.mark.usefixtures("_strict_dtype_periodic_cell")
def test_hierarchical_mpm_dem_ad_jvp_grad_and_strict_contracts() -> None:
    """Verify AD (grad/jvp) through HierarchicalMPMDEMConstitutivePlan, fail-closed
    non-dense neighborhood rejection, consistent Hill-Mandel stress/power pairing, and
    2D DEMRVEMicroSolver rejection of nonzero out-of-plane strain."""
    eps = 1.0e-6
    rve_dyn, template_state = _build_periodic_rve(
        radius=0.220, normal_stiffness=1.0e4, tangential_stiffness=None, restitution=1.0
    )
    plan2d = HierarchicalMPMDEMConstitutivePlan(
        2,
        rve_dyn,
        template_state,
        denoise_kind="none",
        tail_window=2,
        hill_mandel_tolerance=1.0e-3,
        enforce_hill_mandel=False,
        include_kinetic_stress=True,
    )
    s0 = plan2d.initialize_state((), jnp.float64)
    rho = jnp.asarray(1800.0, dtype=jnp.float64)
    params = HierarchicalMPMDEMParameters(5.0e-4, local_damping=0.2)
    dt_macro = jnp.asarray(1.0e-3, dtype=jnp.float64)
    f0 = jnp.asarray([[0.99, 0.005], [0.0, 0.995]], dtype=jnp.float64)

    def stress_scalar(f_in: Array) -> Array:
        resp = plan2d.evaluate(f_in, s0, rho, params, 0.0, dt_macro)
        return jnp.sum(resp.first_piola * f_in)

    tangent_f = jnp.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.float64)
    _, jvp_val = jax.jvp(stress_scalar, (f0,), (tangent_f,))
    grad_f = jax.grad(stress_scalar)(f0)
    fd_f = float(
        (stress_scalar(f0 + eps * tangent_f) - stress_scalar(f0 - eps * tangent_f))
        / (2.0 * eps)
    )
    assert bool(jnp.all(jnp.isfinite(grad_f)))
    assert abs(float(jvp_val) - fd_f) / max(abs(fd_f), 1.0e-12) < 1.0e-4
    assert (
        abs(float(grad_f[0, 0]) - float(jvp_val)) / max(abs(float(jvp_val)), 1.0e-12)
        < 1.0e-6
    )

    # 2. Consistent Hill-Mandel stress/power pairing even with include_kinetic_stress=True
    # and nonzero grain peculiar velocities (centrosymmetric BCC lattice has exact contact HM == 0!).
    rng = np.random.default_rng(19)
    peculiar_v = rng.normal(0.0, 0.25, size=(16, 3))
    peculiar_v = peculiar_v - np.mean(peculiar_v, axis=0, keepdims=True)
    # Use centrosymmetric opposite pairs so net contact force on every grain remains zero!
    vel_sym = jnp.zeros((16, 3), dtype=jnp.float64)
    vel_sym = vel_sym.at[0].set(jnp.asarray([0.3, -0.2, 0.1], dtype=jnp.float64))
    vel_sym = vel_sym.at[1].set(jnp.asarray([-0.3, 0.2, -0.1], dtype=jnp.float64))
    # Snapshot-only check (dt_macro == 0 has zero strain rate; use tiny single substep on
    # equilibrium positions with initial kinetic velocity via state packing).
    unpacked0 = plan2d.unpack_state(s0)
    rve_with_v = eqx.tree_at(
        lambda st: st.kinematics.velocity, unpacked0.rve_state, vel_sym
    )
    s_kin = plan2d.pack_state(
        rve_with_v, unpacked0.deformation_gradient, unpacked0.cauchy_stress_voigt
    )
    # Evaluate with include_kinetic_stress=True vs False: Hill-Mandel residual MUST match
    # identically (both certify contact_stress_sym against contact power!).
    plan_no_kin = HierarchicalMPMDEMConstitutivePlan(
        2,
        rve_dyn,
        template_state,
        denoise_kind="none",
        tail_window=2,
        hill_mandel_tolerance=1.0e-2,
        enforce_hill_mandel=False,
        include_kinetic_stress=False,
    )
    resp_kin = plan2d.evaluate(f0, s_kin, rho, params, 0.0, dt_macro)
    resp_nokin = plan_no_kin.evaluate(f0, s_kin, rho, params, 0.0, dt_macro)
    np.testing.assert_allclose(
        resp_kin.diagnostics["hill_mandel_residual"],
        resp_nokin.diagnostics["hill_mandel_residual"],
        rtol=1.0e-13,
        atol=1.0e-14,
    )

    # 3. 2D DEMRVEMicroSolver rejects nonzero out-of-plane strain both eagerly and under JIT!
    micro = DEMRVEMicroSolver(plan2d, s0, params, rho, dt_macro)
    bad_voigt = jnp.asarray([0.0, 0.0, 0.01, 0.0, 0.0, 0.0], dtype=jnp.float64)
    with pytest.raises(ValueError, match="out-of-plane"):
        micro(bad_voigt)
    bad_f = jnp.eye(3, dtype=jnp.float64).at[2, 2].set(1.02)
    with pytest.raises(ValueError, match="out-of-plane"):
        micro(bad_f)
    with pytest.raises(Exception, match="out-of-plane"):
        eqx.filter_jit(micro)(bad_voigt)

    # 4. Non-dense neighborhood (PreparedMetricCellListParticleNeighborhood) is rejected fail-closed!
    cell = phx.discretization.PeriodicCell(
        jnp.eye(3, dtype=jnp.float64),
        periodic_axes=(True, True, True),
        maximum_condition_number=2.0,
    )
    prepared_cell_nb = phx.discretization.MetricCellListParticleNeighborhoodPlan(
        0.45,
        16,
        16 * 15 // 2,
        cell,
    ).prepare(rve_dyn.bodies.particles)
    dyn_with_cell_nb = eqx.tree_at(
        lambda dyn: dyn.neighborhood, rve_dyn, prepared_cell_nb
    )
    with pytest.raises(ValueError, match="PreparedDenseParticleNeighborhood"):
        HierarchicalMPMDEMConstitutivePlan(2, dyn_with_cell_nb, template_state)
