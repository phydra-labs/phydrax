#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for Hard-Magnetic Soft Elastomer (HMSE, Zhao et al. 2019) mechanics."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.applications.solid_mechanics import (
    FiniteStrainConstitutiveModel,
    hmse_form,
    hmse_functional,
    hmse_magnetic_body_torque,
    hmse_magnetic_cauchy,
    hmse_magnetic_first_piola,
    hmse_magnetic_reference_energy,
    hmse_mpm_gradient_acceleration,
    HMSEHyperelasticLaw,
    HMSEMPMConstitutivePlan,
    HMSEMPMParameters,
    HMSEParameters,
    NeoHookeanLaw,
    NeoHookeanMPMConstitutivePlan,
    NeoHookeanParameters,
)
from phydrax.electromagnetics import (
    AffineCoilFieldProvider,
    MovingMagnetState,
    PointDipoleMagneticFieldProvider,
    UniformWaveformMagneticFieldProvider,
    UniformWaveformState,
)
from phydrax.linalg import (
    DenseLinearOperator,
    DenseLU,
    LinearSolvePolicy,
    LinearSystem,
    solve,
)


def _skew(v: Array) -> Array:
    """Return 3x3 skew-symmetric cross-product matrix ``[v]_x``."""
    zero = jnp.asarray(0.0, dtype=v.dtype)
    return jnp.asarray(
        (
            (zero, -v[2], v[1]),
            (v[2], zero, -v[0]),
            (-v[1], v[0], zero),
        ),
        dtype=v.dtype,
    )


def _cantilever_mesh_2d(
    nx: int,
    ny: int,
    length: float,
    thickness: float,
) -> tuple[phx.discretization.CellMesh, Array]:
    xs = np.linspace(0.0, length, nx + 1, dtype=np.float64)
    ys = np.linspace(-0.5 * thickness, 0.5 * thickness, ny + 1, dtype=np.float64)
    verts = np.asarray([(x, y) for y in ys for x in xs], dtype=np.float64)
    tris: list[tuple[int, int, int]] = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            n00 = j * stride + i
            n10 = n00 + 1
            n01 = n00 + stride
            n11 = n01 + 1
            # Mirror-symmetric triangulation across the beam midplane y = 0.
            if j < ny // 2:
                tris.append((n00, n10, n11))
                tris.append((n00, n11, n01))
            else:
                tris.append((n00, n10, n01))
                tris.append((n10, n11, n01))
    mesh = phx.discretization.CellMesh.from_triangles(
        jnp.asarray(verts, dtype=jnp.float64),
        jnp.asarray(tris, dtype=jnp.int32),
    )
    return mesh, jnp.asarray(verts, dtype=jnp.float64)


def _solve_clamped_fem_equilibrium(
    compiled: phx.equations.CompiledFiniteElementProblem,
    clamped_nodes: Array,
    *,
    max_steps: int = 12,
    tol: float = 1.0e-11,
) -> tuple[Array, Array]:
    """Solve static FEM equilibrium ``R_free(u) = 0`` with ``u[clamped_nodes] = 0``."""
    u = compiled.state_space.zeros()
    n_nodes, dim = u.shape
    n_dofs = n_nodes * dim
    clamped_mask = jnp.zeros((n_nodes,), dtype=jnp.bool_).at[clamped_nodes].set(True)
    free_mask_flat = jnp.broadcast_to(~clamped_mask[:, None], (n_nodes, dim)).reshape(
        (n_dofs,)
    )
    free_indices = jnp.nonzero(free_mask_flat)[0]
    policy = LinearSolvePolicy(DenseLU())

    @jax.jit
    def residual_flat(state_flat: Array) -> Array:
        state = state_flat.reshape((n_nodes, dim))
        res = compiled.full_residual(state)
        return res.reshape((n_dofs,))

    jac_flat = jax.jit(jax.jacfwd(residual_flat))
    u_flat = u.reshape((n_dofs,))
    for _ in range(max_steps):
        r_full = residual_flat(u_flat)
        r_free = r_full[free_indices]
        if float(jnp.linalg.norm(r_free)) < tol:
            break
        jac_full = jac_flat(u_flat)
        jac_free = jac_full[jnp.ix_(free_indices, free_indices)]
        step_free = solve(
            LinearSystem(DenseLinearOperator(jac_free)),
            -r_free,
            policy=policy,
        ).value
        u_flat = u_flat.at[free_indices].add(step_free)
    final_res = residual_flat(u_flat)[free_indices]
    return u_flat.reshape((n_nodes, dim)), final_res


@pytest.mark.strict_jax
def test_hmse_first_piola_matches_exact_jacrev_and_detects_wrong_piola() -> None:
    # Arbitrary finite deformation with rotation, stretch, and shear (J != 1)
    f_mat = jnp.asarray(
        (
            (1.18, 0.27, -0.09),
            (-0.19, 0.94, 0.22),
            (0.11, -0.14, 1.07),
        ),
        dtype=jnp.float64,
    )
    m0 = jnp.asarray((8.0e4, -3.5e4, 2.0e4), dtype=jnp.float64)
    b_vec = jnp.asarray((-0.03, 0.12, 0.05), dtype=jnp.float64)

    p_exact = hmse_magnetic_first_piola(f_mat, m0, b_vec)
    p_jacrev = jax.jacrev(
        lambda def_grad: hmse_magnetic_reference_energy(def_grad, m0, b_vec)
    )(f_mat)
    p_outer = -jnp.outer(b_vec, m0)

    np.testing.assert_allclose(p_exact, p_jacrev, rtol=1.0e-13, atol=1.0e-12)
    np.testing.assert_allclose(p_exact, p_outer, rtol=1.0e-14, atol=1.0e-14)
    # First Piola stress is genuinely asymmetric
    assert float(jnp.max(jnp.abs(p_exact - p_exact.T))) > 1.0e3
    # Uniform-field magnetic tangent dP_mag / dF is identically zero
    dp_df = jax.jacrev(lambda def_grad: hmse_magnetic_first_piola(def_grad, m0, b_vec))(
        f_mat
    )
    np.testing.assert_allclose(dp_df, 0.0, atol=1.0e-14)

    # Fault-adequacy check: classic incorrect formula P_wrong = -B (x) (F M_0) fails oracle
    p_wrong = -jnp.outer(b_vec, f_mat @ m0)
    err_wrong = float(jnp.linalg.norm(p_wrong - p_jacrev))
    err_exact = float(jnp.linalg.norm(p_exact - p_jacrev))
    assert err_wrong > 1.0e3
    assert err_exact < 1.0e-11


@pytest.mark.strict_jax
def test_hmse_cauchy_asymmetry_balances_magnetic_body_torque() -> None:
    f_mat = jnp.asarray(
        (
            (1.12, -0.31, 0.08),
            (0.28, 1.05, -0.17),
            (-0.06, 0.19, 0.91),
        ),
        dtype=jnp.float64,
    )
    m0 = jnp.asarray((1.0e5, 2.0e4, -4.0e4), dtype=jnp.float64)
    b_vec = jnp.asarray((0.02, 0.15, -0.04), dtype=jnp.float64)
    j_det = jnp.linalg.det(f_mat)

    sigma_mag = hmse_magnetic_cauchy(f_mat, m0, b_vec)
    tau_mag = hmse_magnetic_body_torque(f_mat, m0, b_vec)
    expected_sigma = -jnp.outer(b_vec, f_mat @ m0) / j_det
    expected_tau = jnp.cross(f_mat @ m0, b_vec) / j_det

    np.testing.assert_allclose(sigma_mag, expected_sigma, rtol=1.0e-13, atol=1.0e-12)
    np.testing.assert_allclose(tau_mag, expected_tau, rtol=1.0e-13, atol=1.0e-12)
    # Exact local angular-momentum balance: sigma - sigma^T == -[tau_mag]_x
    np.testing.assert_allclose(
        sigma_mag - sigma_mag.T, -_skew(tau_mag), rtol=1.0e-13, atol=1.0e-12
    )

    # HMSEHyperelasticLaw works with both NeoHookeanParameters and HyperelasticLaw
    nh_params = NeoHookeanParameters.from_shear_bulk(3.0e5, 1.5e6)
    law_from_params = HMSEHyperelasticLaw(HMSEParameters(nh_params, m0, b_vec))
    law_from_law = HMSEHyperelasticLaw(
        HMSEParameters(NeoHookeanLaw(nh_params), m0, b_vec)
    )
    resp_a = law_from_params.evaluate(f_mat)
    resp_b = law_from_law.evaluate(f_mat)

    assert bool(resp_a.admissible)
    np.testing.assert_allclose(
        resp_a.reference_energy_density, resp_b.reference_energy_density, rtol=1.0e-14
    )
    np.testing.assert_allclose(resp_a.first_piola, resp_b.first_piola, rtol=1.0e-14)
    np.testing.assert_allclose(resp_a.cauchy_stress, resp_b.cauchy_stress, rtol=1.0e-14)
    np.testing.assert_allclose(resp_a.tangent, resp_b.tangent, rtol=1.0e-14)
    # Total Cauchy stress skew part equals magnetic skew part (elastic Cauchy is symmetric)
    np.testing.assert_allclose(
        resp_a.cauchy_stress - resp_a.cauchy_stress.T,
        -_skew(tau_mag),
        rtol=1.0e-12,
        atol=1.0e-9,
    )
    # Exact first Piola and tangent vs AD
    p_ad = jax.jacrev(lambda fg: law_from_params.evaluate(fg).reference_energy_density)(
        f_mat
    )
    c_ad = jax.jacrev(lambda fg: law_from_params.evaluate(fg).first_piola)(f_mat)
    np.testing.assert_allclose(resp_a.first_piola, p_ad, rtol=1.0e-12, atol=1.0e-9)
    np.testing.assert_allclose(resp_a.tangent, c_ad, rtol=1.0e-12, atol=1.0e-7)


@pytest.mark.strict_jax
def test_hmse_mpm_constitutive_plan_and_fem_constitutive_model_tangent() -> None:
    nh_params = NeoHookeanParameters.from_shear_bulk(2.5e5, 1.2e6)
    m0 = jnp.asarray((9.0e4, -1.5e4, 3.0e4), dtype=jnp.float64)
    b_vec = jnp.asarray((0.04, 0.09, -0.02), dtype=jnp.float64)
    mpm_params = HMSEMPMParameters(nh_params, m0, b_vec)

    hmse_mpm = HMSEMPMConstitutivePlan(NeoHookeanMPMConstitutivePlan(3))
    fem_model = FiniteStrainConstitutiveModel(
        hmse_mpm, jnp.asarray(1200.0, dtype=jnp.float64)
    )

    f_batch = jnp.asarray(
        (
            ((1.10, 0.15, -0.05), (-0.08, 0.96, 0.12), (0.04, -0.07, 1.05)),
            ((0.95, -0.11, 0.09), (0.14, 1.08, -0.03), (-0.06, 0.05, 1.02)),
        ),
        dtype=jnp.float64,
    )
    history = hmse_mpm.initialize_state((2,), jnp.float64)
    t0 = jnp.asarray(0.0, dtype=jnp.float64)
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)

    fem_resp = fem_model.local_response(f_batch, history, mpm_params, t0, dt)
    law_resp = HMSEHyperelasticLaw(HMSEParameters(nh_params, m0, b_vec)).evaluate(f_batch)

    assert bool(jnp.all(fem_resp.valid))
    assert fem_resp.consistent_tangent is not None
    assert fem_resp.energy is not None
    np.testing.assert_allclose(
        fem_resp.response, law_resp.first_piola, rtol=1.0e-12, atol=1.0e-9
    )
    np.testing.assert_allclose(
        fem_resp.energy, law_resp.reference_energy_density, rtol=1.0e-12, atol=1.0e-9
    )
    np.testing.assert_allclose(
        fem_resp.consistent_tangent, law_resp.tangent, rtol=1.0e-12, atol=1.0e-8
    )

    # Central finite-difference tangent verification on FiniteStrainConstitutiveModel
    eps = 1.0e-6
    f_one = f_batch[0:1]
    hist_one = history[0:1]
    base_resp = fem_model.local_response(f_one, hist_one, mpm_params, t0, dt)
    assert base_resp.consistent_tangent is not None
    fd_tangent = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for k in range(3):
        for l_idx in range(3):
            delta = jnp.zeros((1, 3, 3), dtype=jnp.float64).at[0, k, l_idx].set(eps)
            p_plus = fem_model.local_response(
                f_one + delta, hist_one, mpm_params, t0, dt
            ).response[0]
            p_minus = fem_model.local_response(
                f_one - delta, hist_one, mpm_params, t0, dt
            ).response[0]
            fd_tangent[:, :, k, l_idx] = np.asarray((p_plus - p_minus) / (2.0 * eps))
    np.testing.assert_allclose(
        base_resp.consistent_tangent[0], fd_tangent, rtol=1.0e-7, atol=1.0e-5
    )

    # 2-D plane strain with per-particle patterned M_0 (P, 3)
    hmse_2d = HMSEMPMConstitutivePlan(NeoHookeanMPMConstitutivePlan(2))
    m0_pattern = jnp.asarray(((6.0e4, 0.0, 0.0), (-6.0e4, 0.0, 0.0)), dtype=jnp.float64)
    params_2d = HMSEMPMParameters(nh_params, m0_pattern, b_vec)
    f_2d = jnp.asarray(
        (((1.05, 0.04), (-0.02, 0.98)), ((1.05, 0.04), (-0.02, 0.98))), dtype=jnp.float64
    )
    resp_2d = hmse_2d.evaluate(
        f_2d,
        hmse_2d.initialize_state((2,), jnp.float64),
        jnp.asarray((1200.0, 1200.0), dtype=jnp.float64),
        params_2d,
        t0,
        dt,
    )
    assert bool(jnp.all(resp_2d.successful))
    # Opposite M_0 signs produce opposite magnetic first Piola shifts
    p_diff = resp_2d.first_piola[0] - resp_2d.first_piola[1]
    expected_diff = -2.0 * jnp.outer(b_vec[:2], m0_pattern[0, :2])
    np.testing.assert_allclose(p_diff, expected_diff, rtol=1.0e-12, atol=1.0e-9)


@pytest.mark.strict_jax
def test_hmse_mpm_gradient_acceleration_kelvin_body_force() -> None:
    provider = PointDipoleMagneticFieldProvider(
        jnp.asarray((0.0, 0.0, 3.0), dtype=jnp.float64),
        minimum_radius_m=0.01,
    )
    source_state = MovingMagnetState(
        jnp.asarray((0.0, 0.0, 0.15), dtype=jnp.float64),
        jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64),
    )
    m0 = jnp.asarray((5.0e4, -2.0e4, 7.0e4), dtype=jnp.float64)
    rho0 = jnp.asarray(1500.0, dtype=jnp.float64)
    accel_fn = hmse_mpm_gradient_acceleration(provider, m0, rho0, source_state)

    positions = jnp.asarray(((0.02, -0.01, 0.03), (-0.03, 0.04, 0.01)), dtype=jnp.float64)
    velocities = jnp.zeros_like(positions)
    f_batch = jnp.asarray(
        (
            ((1.1, 0.2, 0.0), (-0.1, 0.95, 0.15), (0.05, -0.08, 1.02)),
            ((0.92, -0.12, 0.06), (0.08, 1.06, -0.04), (-0.03, 0.11, 0.99)),
        ),
        dtype=jnp.float64,
    )
    time_s = jnp.asarray(0.0, dtype=jnp.float64)
    accel = accel_fn(time_s, positions, velocities, f_batch)

    # Exact oracle: a_Kelvin = -(1/rho_0) * grad_x (-(F M_0) . B(x))
    def energy_at_positions(pts: Array) -> Array:
        b_vals = provider.evaluate(pts, source_state, time_s).field_t
        fm0 = jax.vmap(lambda fg: fg @ m0)(f_batch)
        return -jnp.sum(fm0 * b_vals)

    expected_accel = -jax.grad(energy_at_positions)(positions) / rho0
    np.testing.assert_allclose(accel, expected_accel, rtol=1.0e-12, atol=1.0e-12)

    # Mapping override with actuation_state + deformation_gradient
    accel_dict = accel_fn(
        time_s,
        positions,
        velocities,
        {"deformation_gradient": f_batch, "actuation_state": source_state},
    )
    np.testing.assert_allclose(accel_dict, accel, rtol=1.0e-14, atol=1.0e-14)

    # Default external_arguments=None uses F = I
    accel_id = accel_fn(time_s, positions, velocities, None)
    accel_eye = accel_fn(time_s, positions, velocities, jnp.eye(3, dtype=jnp.float64))
    np.testing.assert_allclose(accel_id, accel_eye, rtol=1.0e-14, atol=1.0e-14)


@pytest.mark.strict_jax
def test_hmse_variational_density_derivatives_strict_jax() -> None:
    grad_tensor = jnp.asarray(
        (((1.5, 0.0, 0.0), (0.0, -1.5, 0.0), (0.0, 0.0, 0.0)),), dtype=jnp.float64
    )
    provider = AffineCoilFieldProvider(
        jnp.zeros((1, 3), dtype=jnp.float64),
        grad_tensor,
        jnp.zeros((3,), dtype=jnp.float64),
        position_bounds=(
            jnp.full((3,), -1.0, dtype=jnp.float64),
            jnp.full((3,), 1.0, dtype=jnp.float64),
        ),
        calibration_id="hmse-density-strict-jax",
    )
    elastic = NeoHookeanParameters.from_shear_bulk(1.0e5, 5.0e5)
    m0 = jnp.asarray((8.0e4, 0.0, 0.0), dtype=jnp.float64)
    currents = jnp.asarray((1.0,), dtype=jnp.float64)
    form = hmse_form("u", elastic, provider, m0, currents)
    action = form.actions[0]
    assert isinstance(action, phx.equations.LocalFunctionalAction)

    u_pt = jnp.asarray((0.002, -0.001), dtype=jnp.float64)
    g_pt = jnp.asarray(((0.04, 0.01), (-0.02, -0.01)), dtype=jnp.float64)
    x_pt = jnp.asarray((0.02, 0.003), dtype=jnp.float64)

    def local_psi(disp: Array, grad: Array) -> Array:
        return jnp.sum(
            action.term.density(
                {
                    "u": phx.variational.LocalFieldJet(
                        value=disp[None, None], gradient=grad[None, None]
                    )
                },
                phx.variational.LocalGeometry(x_pt[None, None]),
                phx.variational.FunctionalContext(),
            )
        )

    dpsi_du, dpsi_dgrad = jax.grad(local_psi, argnums=(0, 1))(u_pt, g_pt)
    f_3d = (
        jnp.eye(3, dtype=jnp.float64).at[:2, :2].set(jnp.eye(2, dtype=jnp.float64) + g_pt)
    )
    x_curr_3d = jnp.asarray(
        (x_pt[0] + u_pt[0], x_pt[1] + u_pt[1], 0.0), dtype=jnp.float64
    )
    sample = provider.evaluate(x_curr_3d, currents)
    expected_kelvin = (sample.gradient_t_per_m[0].T @ (f_3d @ m0))[:2]
    expected_p = phx.applications.solid_mechanics.neo_hookean_first_piola(f_3d, elastic)[
        :2, :2
    ] - jnp.outer(sample.field_t[0, :2], m0[:2])
    np.testing.assert_allclose(dpsi_du, -expected_kelvin, rtol=1.0e-12, atol=1.0e-10)
    np.testing.assert_allclose(dpsi_dgrad, expected_p, rtol=1.0e-12, atol=1.0e-10)


def test_hmse_form_cantilever_bending_under_uniform_transverse_field() -> None:
    length = 0.04
    thickness = 0.008
    mesh, verts = _cantilever_mesh_2d(nx=8, ny=2, length=length, thickness=thickness)
    discretization = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u",
            phx.discretization.lagrange_element("triangle", 1),
            component_shape=(2,),
        ),
    ).prepare()
    clamped = jnp.nonzero(verts[:, 0] <= 1.0e-12)[0]
    tip_nodes = jnp.nonzero(verts[:, 0] >= length - 1.0e-12)[0]

    elastic = NeoHookeanParameters.from_shear_bulk(1.0e5, 5.0e5)
    m0 = jnp.asarray((8.0e4, 0.0, 0.0), dtype=jnp.float64)
    provider = UniformWaveformMagneticFieldProvider("constant", axis=(0.0, 1.0, 0.0))

    # Zero field -> u = 0 is an exact equilibrium
    form_zero = hmse_form(
        "u",
        elastic,
        provider,
        m0,
        UniformWaveformState(jnp.asarray(0.0, dtype=jnp.float64)),
    )
    compiled_zero = phx.equations.compile_finite_element_problem(
        form_zero, discretization
    )
    res_zero = compiled_zero.full_residual(compiled_zero.state_space.zeros())
    np.testing.assert_allclose(res_zero, 0.0, atol=1.0e-12)

    # Transverse +B_y field bends magnetized cantilever upward (+y)
    form_pos = hmse_form(
        "u",
        elastic,
        provider,
        m0,
        UniformWaveformState(jnp.asarray(0.04, dtype=jnp.float64)),
    )
    compiled_pos = phx.equations.compile_finite_element_problem(form_pos, discretization)
    u_pos, r_pos = _solve_clamped_fem_equilibrium(compiled_pos, clamped)
    assert float(jnp.linalg.norm(r_pos)) < 1.0e-11
    tip_uy_pos = float(jnp.mean(u_pos[tip_nodes, 1]))
    assert tip_uy_pos > 1.0e-4

    # Reversing B_y -> -B_y produces exact antisymmetric downward deflection
    form_neg = hmse_form(
        "u",
        elastic,
        provider,
        m0,
        UniformWaveformState(jnp.asarray(-0.04, dtype=jnp.float64)),
    )
    compiled_neg = phx.equations.compile_finite_element_problem(form_neg, discretization)
    u_neg, r_neg = _solve_clamped_fem_equilibrium(compiled_neg, clamped)
    assert float(jnp.linalg.norm(r_neg)) < 1.0e-11
    tip_uy_neg = float(jnp.mean(u_neg[tip_nodes, 1]))
    assert tip_uy_neg == pytest.approx(-tip_uy_pos, rel=1.0e-10, abs=1.0e-12)


def test_hmse_form_nonuniform_affine_gradient_kelvin_pull_and_consistent_tangent() -> (
    None
):
    length = 0.04
    thickness = 0.01
    mesh, verts = _cantilever_mesh_2d(nx=6, ny=2, length=length, thickness=thickness)
    discretization = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u",
            phx.discretization.lagrange_element("triangle", 1),
            component_shape=(2,),
        ),
    ).prepare()
    clamped = jnp.nonzero(verts[:, 0] <= 1.0e-12)[0]
    tip_nodes = jnp.nonzero(verts[:, 0] >= length - 1.0e-12)[0]

    # Source-free symmetric traceless gradient: B(x) = I * (g x, -g y, 0)
    grad_tensor = jnp.asarray(
        (((1.5, 0.0, 0.0), (0.0, -1.5, 0.0), (0.0, 0.0, 0.0)),), dtype=jnp.float64
    )
    provider = AffineCoilFieldProvider(
        jnp.zeros((1, 3), dtype=jnp.float64),
        grad_tensor,
        jnp.zeros((3,), dtype=jnp.float64),
        position_bounds=(
            jnp.full((3,), -1.0, dtype=jnp.float64),
            jnp.full((3,), 1.0, dtype=jnp.float64),
        ),
        calibration_id="hmse-gradient-test",
    )
    elastic = NeoHookeanParameters.from_shear_bulk(1.0e5, 5.0e5)
    m0 = jnp.asarray((8.0e4, 0.0, 0.0), dtype=jnp.float64)
    currents = jnp.asarray((1.0,), dtype=jnp.float64)

    functional = hmse_functional("u", elastic, provider, m0, currents)
    form = hmse_form("u", elastic, provider, m0, currents)
    compiled = phx.equations.compile_finite_element_problem(form, discretization)
    compiled_func = phx.equations.compile_finite_element_functional(
        functional, discretization, fields={"u": "u"}, regions={"body": None}
    )

    # Verify exact variational density derivatives (dPsi/du == -f_Kelvin, dPsi/dGrad == P_el + P_mag)
    action = form.actions[0]
    assert isinstance(action, phx.equations.LocalFunctionalAction)
    u_pt = jnp.asarray((0.002, -0.001), dtype=jnp.float64)
    g_pt = jnp.asarray(((0.04, 0.01), (-0.02, -0.01)), dtype=jnp.float64)
    x_pt = jnp.asarray((0.02, 0.003), dtype=jnp.float64)

    def local_psi(disp: Array, grad: Array) -> Array:
        return jnp.sum(
            action.term.density(
                {
                    "u": phx.variational.LocalFieldJet(
                        value=disp[None, None], gradient=grad[None, None]
                    )
                },
                phx.variational.LocalGeometry(x_pt[None, None]),
                phx.variational.FunctionalContext(),
            )
        )

    dpsi_du, dpsi_dgrad = jax.grad(local_psi, argnums=(0, 1))(u_pt, g_pt)
    f_3d = (
        jnp.eye(3, dtype=jnp.float64).at[:2, :2].set(jnp.eye(2, dtype=jnp.float64) + g_pt)
    )
    x_curr_3d = jnp.asarray(
        (x_pt[0] + u_pt[0], x_pt[1] + u_pt[1], 0.0), dtype=jnp.float64
    )
    sample = provider.evaluate(x_curr_3d, currents)
    expected_kelvin = (sample.gradient_t_per_m[0].T @ (f_3d @ m0))[:2]
    expected_p = phx.applications.solid_mechanics.neo_hookean_first_piola(f_3d, elastic)[
        :2, :2
    ] - jnp.outer(sample.field_t[0, :2], m0[:2])
    np.testing.assert_allclose(dpsi_du, -expected_kelvin, rtol=1.0e-12, atol=1.0e-10)
    np.testing.assert_allclose(dpsi_dgrad, expected_p, rtol=1.0e-12, atol=1.0e-10)

    # Verify compiled Jacobian consistency against finite differences of residual
    u_eq, res_free = _solve_clamped_fem_equilibrium(compiled, clamped)
    assert float(jnp.linalg.norm(res_free)) < 1.0e-11
    # Positive gradient along +x pulls +x-magnetized strip axially in +x!
    assert float(jnp.mean(u_eq[tip_nodes, 0])) > 1.0e-4

    direction = jnp.stack((verts[:, 0], verts[:, 1]), axis=-1)
    jvp_dir = compiled_func.linearization_operator(u_eq).mv(direction)
    eps = 1.0e-6
    _, r_plus = compiled_func.value_and_residual(u_eq + eps * direction)
    _, r_minus = compiled_func.value_and_residual(u_eq - eps * direction)
    fd_dir = (r_plus - r_minus) / (2.0 * eps)
    np.testing.assert_allclose(jvp_dir, fd_dir, rtol=1.0e-7, atol=1.0e-5)
    assert float(jnp.linalg.norm(jvp_dir - fd_dir) / jnp.linalg.norm(jvp_dir)) < 1.0e-9

    # Verify differentiability of variational energy with respect to coil current I
    def energy_for_current(cur: Array) -> Array:
        f_cur = hmse_functional("u", elastic, provider, m0, cur)
        c_cur = phx.equations.compile_finite_element_functional(
            f_cur, discretization, fields={"u": "u"}, regions={"body": None}
        )
        val, _ = c_cur.value_and_residual(u_eq)
        return val

    de_di = jax.grad(energy_for_current)(currents)
    assert bool(jnp.all(jnp.isfinite(de_di)))
    assert float(de_di[0]) < 0.0


@pytest.mark.strict_jax
def test_hmse_functional_density_id_and_field_name_validation() -> None:
    """H1 & H3 regressions: density_id hashes actuation_state/callables and rejects non-str field_name."""
    elastic = NeoHookeanParameters.from_shear_bulk(1.0e5, 5.0e5)
    m0 = jnp.asarray((8.0e4, 0.0, 0.0), dtype=jnp.float64)
    provider = UniformWaveformMagneticFieldProvider("constant", axis=(0.0, 1.0, 0.0))

    # H3: non-str field_name must raise TypeError rather than silently coercing.
    with pytest.raises(TypeError, match="field_name must be a str"):
        hmse_functional(
            123,  # ty: ignore[invalid-argument-type]
            elastic,
            provider,
            m0,
            UniformWaveformState(jnp.asarray(0.04, dtype=jnp.float64)),
        )

    # H1: distinct actuation_state values must yield distinct density_ids.
    f_pos = hmse_functional(
        "u",
        elastic,
        provider,
        m0,
        UniformWaveformState(jnp.asarray(0.04, dtype=jnp.float64)),
    )
    f_pos_same = hmse_functional(
        "u",
        elastic,
        provider,
        m0,
        UniformWaveformState(jnp.asarray(0.04, dtype=jnp.float64)),
    )
    f_neg = hmse_functional(
        "u",
        elastic,
        provider,
        m0,
        UniformWaveformState(jnp.asarray(-0.04, dtype=jnp.float64)),
    )
    assert f_pos.terms[0].density_id == f_pos_same.terms[0].density_id
    assert f_pos.terms[0].density_id != f_neg.terms[0].density_id

    # H1: distinct lambdas in the same scope AND distinct closure values must not collide.
    f_lam_a = hmse_functional(
        "u",
        elastic,
        provider,
        lambda pts: jnp.broadcast_to(
            jnp.asarray((5.0e4, 0.0, 0.0), dtype=pts.dtype), pts.shape[:-1] + (3,)
        ),
        UniformWaveformState(jnp.asarray(0.04, dtype=jnp.float64)),
    )
    f_lam_b = hmse_functional(
        "u",
        elastic,
        provider,
        lambda pts: jnp.broadcast_to(
            jnp.asarray((9.0e4, 0.0, 0.0), dtype=pts.dtype), pts.shape[:-1] + (3,)
        ),
        UniformWaveformState(jnp.asarray(0.04, dtype=jnp.float64)),
    )
    assert f_lam_a.terms[0].density_id != f_lam_b.terms[0].density_id

    def make_m0_fn(scale: float) -> Callable[[Array], Array]:
        return lambda pts: jnp.broadcast_to(
            jnp.asarray((scale, 0.0, 0.0), dtype=pts.dtype), pts.shape[:-1] + (3,)
        )

    f_clo_a = hmse_functional(
        "u",
        elastic,
        provider,
        make_m0_fn(4.0e4),
        UniformWaveformState(jnp.asarray(0.04, dtype=jnp.float64)),
    )
    f_clo_b = hmse_functional(
        "u",
        elastic,
        provider,
        make_m0_fn(7.0e4),
        UniformWaveformState(jnp.asarray(0.04, dtype=jnp.float64)),
    )
    assert f_clo_a.terms[0].density_id != f_clo_b.terms[0].density_id
