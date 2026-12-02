#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Contracts for shift-invariant L1, initial-residual, and Krylov stop controls."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax.linalg as la
from phydrax.linalg._norm import (
    CollectiveInner,
    convergence_threshold,
    coordinate_l1_norm,
    l1_mean_shifted_norm_factor,
)
from phydrax.linalg._policies import ResidualScalingKind
from phydrax.linalg.backends._native_krylov import (
    _pcg_batched_raw,
    _pcg_raw,
    _prepare_batched_convergence,
    _prepare_convergence,
)


pytestmark = pytest.mark.strict_jax


def _spd_poisson_1d(
    size: int, dtype: np.dtype[np.floating] = np.dtype(np.float64)
) -> np.ndarray:
    """Dirichlet 1-D Poisson operator (SPD, A * 1 != 0)."""
    diag = np.full(size, 2.0, dtype=dtype)
    off = np.full(size - 1, -1.0, dtype=dtype)
    return np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)


def _neumann_poisson_1d(
    size: int, dtype: np.dtype[np.floating] = np.dtype(np.float64)
) -> np.ndarray:
    """Pure-Neumann 1-D Poisson operator (symmetric PSD, A * 1 == 0)."""
    matrix = _spd_poisson_1d(size, dtype=dtype)
    matrix[0, 0] = 1.0
    matrix[-1, -1] = 1.0
    return matrix


def _nonsymmetric_tridiag(
    size: int, dtype: np.dtype[np.floating] = np.dtype(np.float64)
) -> np.ndarray:
    """Advection-diffusion 1-D operator (nonsymmetric, diagonally dominant)."""
    diag = np.full(size, 3.0, dtype=dtype)
    upper = np.full(size - 1, -0.7, dtype=dtype)
    lower = np.full(size - 1, -1.3, dtype=dtype)
    return np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)


def _spd_operator(matrix: np.ndarray) -> la.DenseLinearOperator:
    return la.DenseLinearOperator(
        jnp.asarray(matrix),
        properties=la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
                "positive_semidefinite": "construction",
            },
        ),
    )


def _self_adjoint_operator(matrix: np.ndarray) -> la.DenseLinearOperator:
    return la.DenseLinearOperator(
        jnp.asarray(matrix),
        properties=la.OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        ),
    )


def _numpy_l1_norm_factor(
    matrix: np.ndarray,
    rhs: np.ndarray,
    initial_guess: np.ndarray,
) -> float:
    """Independent host-NumPy reference for the shift-invariant L1 norm factor."""
    x_bar = np.full_like(initial_guess, np.mean(initial_guess))
    a_x0 = matrix @ initial_guess
    a_xbar = matrix @ x_bar
    floor = 1e-20 if rhs.real.dtype == np.float64 else 1e-12
    return float(np.sum(np.abs(a_x0 - a_xbar)) + np.sum(np.abs(rhs - a_xbar)) + floor)


def _numpy_l1_scaled_residual(
    matrix: np.ndarray,
    rhs: np.ndarray,
    initial_guess: np.ndarray,
    solution: np.ndarray,
) -> tuple[float, float, float]:
    """Return ``(final_scaled, initial_scaled, norm_factor)`` in NumPy."""
    norm_factor = _numpy_l1_norm_factor(matrix, rhs, initial_guess)
    init_res = rhs - matrix @ initial_guess
    final_res = rhs - matrix @ solution
    return (
        float(np.sum(np.abs(final_res))) / norm_factor,
        float(np.sum(np.abs(init_res))) / norm_factor,
        norm_factor,
    )


def test_tolerance_policy_and_control_validation() -> None:
    default = la.TolerancePolicy()
    assert default.residual_scaling == "rhs-norm"
    assert default.min_steps == 0
    assert default.check_frequency == 1

    with pytest.raises(ValueError, match="residual_scaling"):
        la.TolerancePolicy(residual_scaling="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="min_steps"):
        la.TolerancePolicy(min_steps=True)
    with pytest.raises(TypeError, match="min_steps"):
        la.TolerancePolicy(min_steps=1.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="min_steps"):
        la.TolerancePolicy(min_steps=-1)
    with pytest.raises(TypeError, match="check_frequency"):
        la.TolerancePolicy(check_frequency=False)
    with pytest.raises(ValueError, match="check_frequency"):
        la.TolerancePolicy(check_frequency=0)
    with pytest.raises(ValueError, match="min_steps cannot exceed max_steps"):
        la.TolerancePolicy(min_steps=5, max_steps=3)

    with pytest.raises(TypeError, match="minimum_steps"):
        la.LinearSolveControl(minimum_steps=True)
    with pytest.raises(TypeError, match="minimum_steps"):
        la.LinearSolveControl(minimum_steps=1.5)
    with pytest.raises(ValueError, match="minimum_steps"):
        la.LinearSolveControl(minimum_steps=-1)
    with pytest.raises(ValueError, match="minimum_steps"):
        la.LinearSolveControl(minimum_steps=jnp.asarray([1, 2], dtype=jnp.int32))
    with pytest.raises(ValueError, match="minimum_steps cannot exceed maximum_steps"):
        la.LinearSolveControl(minimum_steps=4, maximum_steps=2)


def test_rhs_norm_preserves_plan_id_and_solution_identity() -> None:
    matrix = _spd_poisson_1d(10)
    rhs = jnp.asarray(np.random.default_rng(11).standard_normal(10), dtype=jnp.float64)
    problem = la.LinearSystem(_spd_operator(matrix))

    implicit_default = la.LinearSolvePolicy(
        la.PCG(),
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=1e-12, max_steps=30),
    )
    explicit_default = la.LinearSolvePolicy(
        la.PCG(),
        tolerance=la.TolerancePolicy(
            relative=1e-10,
            absolute=1e-12,
            max_steps=30,
            residual_scaling="rhs-norm",
            min_steps=0,
            check_frequency=1,
        ),
    )
    plan_implicit = la.plan(problem, implicit_default)
    plan_explicit = la.plan(problem, explicit_default)
    assert plan_implicit.plan_id == plan_explicit.plan_id

    # Non-default controls must produce distinct plan IDs.
    plan_l1 = la.plan(
        problem,
        la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(
                relative=1e-10,
                absolute=1e-12,
                max_steps=30,
                residual_scaling="l1-mean-shifted",
            ),
        ),
    )
    plan_min = la.plan(
        problem,
        la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(
                relative=1e-10, absolute=1e-12, max_steps=30, min_steps=2
            ),
        ),
    )
    plan_freq = la.plan(
        problem,
        la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(
                relative=1e-10, absolute=1e-12, max_steps=30, check_frequency=2
            ),
        ),
    )
    assert (
        len({plan_implicit.plan_id, plan_l1.plan_id, plan_min.plan_id, plan_freq.plan_id})
        == 4
    )

    result_implicit = la.solve(problem, rhs, policy=implicit_default)
    result_explicit = la.solve(problem, rhs, policy=explicit_default)
    np.testing.assert_array_equal(
        np.asarray(result_implicit.value), np.asarray(result_explicit.value)
    )
    assert int(result_implicit.diagnostics.iterations) == int(
        result_explicit.diagnostics.iterations
    )


def test_l1_norm_and_factor_helpers_ad_safe_and_exact() -> None:
    # Real and complex zero gradients must remain finite.
    real_grad = jax.grad(lambda vec: coordinate_l1_norm(vec))(
        jnp.asarray([0.0, -2.5, 3.0], dtype=jnp.float64)
    )
    np.testing.assert_array_equal(np.asarray(real_grad), np.asarray([0.0, -1.0, 1.0]))

    complex_grad = jax.grad(lambda vec: coordinate_l1_norm(vec))(
        jnp.asarray([0.0 + 0.0j, 3.0 + 4.0j], dtype=jnp.complex128)
    )
    assert bool(jnp.all(jnp.isfinite(complex_grad)))
    np.testing.assert_allclose(np.asarray(complex_grad[0]), 0.0 + 0.0j)

    # Collective reduction hook must be honored.
    scaled_sum = coordinate_l1_norm(
        jnp.asarray([1.0, -2.0], dtype=jnp.float64),
        collective_sum=lambda local: local * jnp.asarray(2.0, dtype=local.dtype),
    )
    np.testing.assert_allclose(float(scaled_sum), 6.0)

    # Single-SpMV identity matches NumPy reference exactly, including empty vector.
    matrix = _spd_poisson_1d(8)
    rng = np.random.default_rng(42)
    rhs = rng.standard_normal(8)
    x0 = 101325.0 + rng.standard_normal(8)
    r0 = rhs - matrix @ x0
    calls = 0

    def counting_action(vec: jax.Array) -> jax.Array:
        nonlocal calls
        calls += 1
        return jnp.asarray(matrix) @ vec

    factor = l1_mean_shifted_norm_factor(
        counting_action, jnp.asarray(rhs), jnp.asarray(x0), jnp.asarray(r0)
    )
    assert calls == 1
    np.testing.assert_allclose(
        float(factor), _numpy_l1_norm_factor(matrix, rhs, x0), rtol=1e-12
    )

    empty = jnp.zeros((0,), dtype=jnp.float64)
    empty_factor = l1_mean_shifted_norm_factor(lambda v: v, empty, empty, empty)
    np.testing.assert_allclose(float(empty_factor), 1e-20)

    # Threshold OR semantics for l1-mean-shifted.
    l1_thr = convergence_threshold(
        "l1-mean-shifted",
        atol=jnp.asarray(1e-6, dtype=jnp.float64),
        rtol=jnp.asarray(1e-2, dtype=jnp.float64),
        rhs_norm=jnp.asarray(100.0, dtype=jnp.float64),
        init_measure=jnp.asarray(0.5, dtype=jnp.float64),
        norm_factor=jnp.asarray(10.0, dtype=jnp.float64),
    )
    np.testing.assert_allclose(float(l1_thr), 5e-3)


@pytest.mark.parametrize(
    ("method", "matrix_kind"),
    [
        (la.PCG(), "spd"),
        (la.MINRES(), "spd"),
        (la.BiCGStab(), "nonsym"),
        (la.GMRES(restart=10), "nonsym"),
        (la.FGMRES(restart=10), "nonsym"),
    ],
    ids=["pcg", "minres", "bicgstab", "gmres", "fgmres"],
)
def test_l1_mean_shifted_gauge_shift_invariance_matches_numpy(
    method: la.AbstractLinearMethod, matrix_kind: str
) -> None:
    """Shifting p -> 101325 + delta_p leaves L1-scaled convergence invariant."""
    size = 16
    rng = np.random.default_rng(101)
    matrix = (
        _spd_poisson_1d(size) if matrix_kind == "spd" else _nonsymmetric_tridiag(size)
    )
    delta_p_true = rng.standard_normal(size)
    delta_p_guess = delta_p_true + 0.5 * rng.standard_normal(size)
    rhs_base = matrix @ delta_p_true

    shift = 101325.0
    rhs_shifted = rhs_base + shift * (matrix @ np.ones(size, dtype=np.float64))
    guess_shifted = shift + delta_p_guess

    operator = (
        _spd_operator(matrix)
        if matrix_kind == "spd"
        else la.DenseLinearOperator(jnp.asarray(matrix))
    )
    problem = la.LinearSystem(operator)
    policy = la.LinearSolvePolicy(
        method,
        tolerance=la.TolerancePolicy(
            relative=1e-4,
            absolute=1e-12,
            max_steps=80,
            residual_scaling="l1-mean-shifted",
        ),
    )

    res_base = la.solve(
        problem,
        jnp.asarray(rhs_base),
        policy=policy,
        initial_guess=jnp.asarray(delta_p_guess),
    )
    res_shifted = la.solve(
        problem,
        jnp.asarray(rhs_shifted),
        policy=policy,
        initial_guess=jnp.asarray(guess_shifted),
    )

    assert int(res_base.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(res_shifted.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(res_base.diagnostics.iterations) == int(res_shifted.diagnostics.iterations)

    # Verify independent NumPy L1-mean-shifted stopping criterion holds for both.
    final_base, init_base, nf_base = _numpy_l1_scaled_residual(
        matrix, rhs_base, delta_p_guess, np.asarray(res_base.value)
    )
    final_shift, init_shift, nf_shift = _numpy_l1_scaled_residual(
        matrix, rhs_shifted, guess_shifted, np.asarray(res_shifted.value)
    )
    np.testing.assert_allclose(nf_shift, nf_base, rtol=1e-9)
    np.testing.assert_allclose(init_shift, init_base, rtol=1e-9)
    assert final_base <= max(1e-12, 1e-4 * init_base) * (1.0 + 1e-9)
    assert final_shift <= max(1e-12, 1e-4 * init_shift) * (1.0 + 1e-9)
    np.testing.assert_allclose(
        np.asarray(res_shifted.value) - shift,
        np.asarray(res_base.value),
        rtol=1e-6,
        atol=1e-6,
    )


def test_l1_mean_shifted_pure_neumann_projected_pcg_shift_invariance() -> None:
    """Pure-Neumann Poisson (A * 1 == 0) is shift-invariant under ProjectedPCG."""
    size = 16
    matrix = _neumann_poisson_1d(size)
    rng = np.random.default_rng(77)
    delta_p_true = rng.standard_normal(size)
    delta_p_true -= np.mean(delta_p_true)
    rhs = matrix @ delta_p_true
    guess_base = delta_p_true + 0.4 * rng.standard_normal(size)
    guess_base -= np.mean(guess_base)
    guess_shifted = 101325.0 + guess_base

    operator = _self_adjoint_operator(matrix)
    ones = jnp.ones((size, 1), dtype=jnp.float64) / jnp.sqrt(
        jnp.asarray(float(size), dtype=jnp.float64)
    )
    nullspace = la.LinearSubspace(operator.source, ones, subspace_id="const-mode")
    cert = la.KernelCertificate(
        operator,
        nullspace,
        left=nullspace,
        evidence="construction",
        scope="structural",
        complete=True,
    )
    problem = la.LinearSystem(
        operator,
        nullspace_policy=la.NullspacePolicy(
            right=nullspace,
            left=nullspace,
            certificate=cert,
            compatibility="project",
            gauge="project",
        ),
    )
    policy = la.LinearSolvePolicy(
        la.ProjectedPCG(),
        tolerance=la.TolerancePolicy(
            relative=1e-5,
            absolute=1e-12,
            max_steps=60,
            residual_scaling="l1-mean-shifted",
        ),
    )

    res_base = la.solve(
        problem, jnp.asarray(rhs), policy=policy, initial_guess=jnp.asarray(guess_base)
    )
    res_shifted = la.solve(
        problem,
        jnp.asarray(rhs),
        policy=policy,
        initial_guess=jnp.asarray(guess_shifted),
    )

    assert int(res_base.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(res_shifted.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(res_base.diagnostics.iterations) == int(res_shifted.diagnostics.iterations)
    np.testing.assert_allclose(
        np.asarray(res_shifted.value), np.asarray(res_base.value), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize(
    "dtype", [np.dtype(np.float32), np.dtype(np.float64)], ids=["f32", "f64"]
)
@pytest.mark.parametrize(
    "method",
    [la.PCG(), la.MINRES(), la.BiCGStab(), la.GMRES(restart=10), la.FGMRES(restart=10)],
    ids=["pcg", "minres", "bicgstab", "gmres", "fgmres"],
)
def test_l1_mean_shifted_float32_and_float64_and_zero_exact_cases(
    dtype: np.dtype[np.floating], method: la.AbstractLinearMethod
) -> None:
    size = 10
    matrix = _spd_poisson_1d(size, dtype=dtype)
    rng = np.random.default_rng(19)
    x_true = rng.standard_normal(size).astype(dtype)
    rhs = (matrix @ x_true).astype(dtype)
    problem = la.LinearSystem(_spd_operator(matrix))
    rtol = 1e-4 if dtype == np.float32 else 1e-8
    atol = 1e-5 if dtype == np.float32 else 1e-11
    policy = la.LinearSolvePolicy(
        method,
        tolerance=la.TolerancePolicy(
            relative=rtol,
            absolute=atol,
            max_steps=80,
            residual_scaling="l1-mean-shifted",
        ),
    )

    # Nonzero solve.
    res = la.solve(problem, jnp.asarray(rhs), policy=policy)
    assert int(res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert bool(res.diagnostics.finite)
    final_scaled, init_scaled, _ = _numpy_l1_scaled_residual(
        matrix, rhs, np.zeros(size, dtype=dtype), np.asarray(res.value)
    )
    assert final_scaled <= max(atol, rtol * init_scaled) * (1.0 + 1e-4)

    # Zero RHS (b = 0).
    zero_res = la.solve(
        problem, jnp.zeros((size,), dtype=jnp.dtype(dtype)), policy=policy
    )
    assert int(zero_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(zero_res.diagnostics.iterations) == 0
    assert bool(zero_res.diagnostics.finite)
    assert float(zero_res.diagnostics.residual_norm) == 0.0

    # Exact initial guess (r_0 = 0).
    exact_res = la.solve(
        problem,
        jnp.asarray(rhs),
        policy=policy,
        initial_guess=jnp.asarray(x_true),
    )
    assert int(exact_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(exact_res.diagnostics.iterations) == 0
    assert bool(exact_res.diagnostics.finite)
    assert np.all(np.isfinite(np.asarray(exact_res.value)))


@pytest.mark.parametrize(
    "method",
    [la.PCG(), la.BiCGStab(), la.GMRES(restart=10), la.FGMRES(restart=10), la.MINRES()],
    ids=["pcg-batched", "bicgstab", "gmres", "fgmres", "minres"],
)
def test_l1_mean_shifted_solve_many_multi_rhs(method: la.AbstractLinearMethod) -> None:
    size = 12
    rhs_count = 3
    matrix = _spd_poisson_1d(size)
    rng = np.random.default_rng(33)
    x_true = rng.standard_normal((size, rhs_count))
    rhs = matrix @ x_true
    shifts = np.asarray([0.0, 1000.0, 101325.0], dtype=np.float64)
    rhs_shifted = rhs + (matrix @ np.ones((size, 1), dtype=np.float64)) * shifts[None, :]
    guesses = x_true + 0.3 * rng.standard_normal((size, rhs_count)) + shifts[None, :]

    prepared = la.prepare(
        la.LinearSystem(_spd_operator(matrix)),
        la.LinearSolvePolicy(
            method,
            tolerance=la.TolerancePolicy(
                relative=1e-5,
                absolute=1e-12,
                max_steps=80,
                residual_scaling="l1-mean-shifted",
            ),
        ),
        rhs_layout=la.RHSLayout((rhs_count,)),
    )
    result = la.solve_many(
        prepared, jnp.asarray(rhs_shifted), initial_guess=jnp.asarray(guesses)
    )
    assert bool(jnp.all(result.status == int(la.LinearSolveStatus.SUCCESS)))
    assert bool(jnp.all(result.diagnostics.finite))
    solved = np.asarray(result.value)
    for col in range(rhs_count):
        final_scaled, init_scaled, _ = _numpy_l1_scaled_residual(
            matrix, rhs_shifted[:, col], guesses[:, col], solved[:, col]
        )
        assert final_scaled <= max(1e-12, 1e-5 * init_scaled) * (1.0 + 1e-8)


@pytest.mark.parametrize(
    "method",
    [la.PCG(), la.BiCGStab(), la.MINRES(), la.GMRES(restart=12), la.FGMRES(restart=12)],
    ids=["pcg", "bicgstab", "minres", "gmres", "fgmres"],
)
def test_initial_residual_scaling_reduces_warm_start_residual(
    method: la.AbstractLinearMethod,
) -> None:
    """Warm start with ||r_0|| << ||b|| must still reduce ||r|| by rtol * ||r_0||."""
    size = 16
    matrix = _spd_poisson_1d(size)
    rng = np.random.default_rng(55)
    x_true = 100.0 * rng.standard_normal(size)
    rhs = matrix @ x_true
    # Initial guess already achieves ||r_0|| / ||b|| ~ 1e-3, which would pass
    # rhs-norm with rtol=1e-2 in 0 iterations, whereas initial-residual must
    # reduce ||r|| below 1e-2 * ||r_0||!
    x0 = x_true + 1e-3 * rng.standard_normal(size)
    r0_norm = float(np.linalg.norm(rhs - matrix @ x0))
    b_norm = float(np.linalg.norm(rhs))
    assert r0_norm < 1e-2 * b_norm

    problem = la.LinearSystem(_spd_operator(matrix))
    rhs_norm_res = la.solve(
        problem,
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            method,
            tolerance=la.TolerancePolicy(
                relative=1e-2, absolute=0.0, max_steps=80, residual_scaling="rhs-norm"
            ),
        ),
        initial_guess=jnp.asarray(x0),
    )
    init_res = la.solve(
        problem,
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            method,
            tolerance=la.TolerancePolicy(
                relative=1e-2,
                absolute=0.0,
                max_steps=80,
                residual_scaling="initial-residual",
            ),
        ),
        initial_guess=jnp.asarray(x0),
    )
    assert int(rhs_norm_res.diagnostics.iterations) == 0
    assert int(init_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(init_res.diagnostics.iterations) > 0
    final_norm = float(np.linalg.norm(rhs - matrix @ np.asarray(init_res.value)))
    assert final_norm <= 1e-2 * r0_norm * (1.0 + 1e-9)


@pytest.mark.parametrize(
    "method",
    [la.PCG(), la.BiCGStab(), la.MINRES(), la.GMRES(restart=10), la.FGMRES(restart=10)],
    ids=["pcg", "bicgstab", "minres", "gmres", "fgmres"],
)
@pytest.mark.parametrize("exact_zero", [False, True], ids=["small-r0", "exact-r0"])
def test_min_steps_forces_minimum_iterations_static_and_dynamic(
    method: la.AbstractLinearMethod, exact_zero: bool
) -> None:
    size = 12
    matrix = _spd_poisson_1d(size)
    rng = np.random.default_rng(88)
    x_true = rng.standard_normal(size)
    rhs = matrix @ x_true
    x0 = x_true if exact_zero else x_true + 1e-9 * rng.standard_normal(size)
    problem = la.LinearSystem(_spd_operator(matrix))

    # Static TolerancePolicy(min_steps=3) forces >= 3 iterations even when r_0 <= tol.
    static_policy = la.LinearSolvePolicy(
        method,
        tolerance=la.TolerancePolicy(
            relative=1e-4, absolute=1e-4, max_steps=20, min_steps=3
        ),
    )
    static_res = la.solve(
        problem, jnp.asarray(rhs), policy=static_policy, initial_guess=jnp.asarray(x0)
    )
    assert int(static_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(static_res.diagnostics.iterations) >= 3
    assert bool(static_res.diagnostics.finite)

    # Dynamic LinearSolveControl(minimum_steps=4) overrides prepared default min_steps=0.
    prepared = la.prepare(
        problem,
        la.LinearSolvePolicy(
            method,
            tolerance=la.TolerancePolicy(relative=1e-4, absolute=1e-4, max_steps=20),
        ),
    )
    dynamic_res = la.solve(
        prepared,
        jnp.asarray(rhs),
        initial_guess=jnp.asarray(x0),
        control=la.LinearSolveControl(minimum_steps=jnp.asarray(4, dtype=jnp.int32)),
    )
    assert int(dynamic_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(dynamic_res.diagnostics.iterations) >= 4
    assert bool(dynamic_res.diagnostics.finite)


def test_min_steps_batched_pcg_and_runtime_bound_enforcement() -> None:
    size = 10
    matrix = _spd_poisson_1d(size)
    x_true = np.ones((size, 2), dtype=np.float64)
    rhs = matrix @ x_true
    prepared = la.prepare(
        la.LinearSystem(_spd_operator(matrix)),
        la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(relative=1e-4, absolute=1e-4, max_steps=6),
        ),
        rhs_layout=la.RHSLayout((2,)),
    )
    res = la.solve_many(
        prepared,
        jnp.asarray(rhs),
        initial_guess=jnp.asarray(x_true),
        control=la.LinearSolveControl(minimum_steps=jnp.asarray(3, dtype=jnp.int32)),
    )
    assert bool(jnp.all(res.status == int(la.LinearSolveStatus.SUCCESS)))
    assert bool(jnp.all(res.diagnostics.iterations >= 3))

    # Runtime minimum_steps > prepared max_steps fails closed via eqx.error_if.
    with pytest.raises(RuntimeError, match="minimum_steps cannot exceed maximum_steps"):
        la.solve_many(
            prepared,
            jnp.asarray(rhs),
            control=la.LinearSolveControl(minimum_steps=jnp.asarray(8, dtype=jnp.int32)),
        )


@pytest.mark.parametrize(
    "method",
    [la.PCG(), la.BiCGStab(), la.MINRES(), la.GMRES(restart=16), la.FGMRES(restart=16)],
    ids=["pcg", "bicgstab", "minres", "gmres", "fgmres"],
)
def test_check_frequency_gates_stopping_and_exits_cleanly_at_max_steps(
    method: la.AbstractLinearMethod,
) -> None:
    size = 16
    matrix = _spd_poisson_1d(size)
    rng = np.random.default_rng(64)
    rhs = rng.standard_normal(size)
    problem = la.LinearSystem(_spd_operator(matrix))

    base = la.solve(
        problem,
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            method,
            tolerance=la.TolerancePolicy(
                relative=1e-6, absolute=0.0, max_steps=40, check_frequency=1
            ),
        ),
    )
    base_iters = int(base.diagnostics.iterations)
    assert int(base.status) == int(la.LinearSolveStatus.SUCCESS)
    assert base_iters >= 2

    # Choose cadence larger than 1 so stopping occurs only on cadence multiples.
    cadence = 3
    cadenced = la.solve(
        problem,
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            method,
            tolerance=la.TolerancePolicy(
                relative=1e-6, absolute=0.0, max_steps=40, check_frequency=cadence
            ),
        ),
    )
    cadenced_iters = int(cadenced.diagnostics.iterations)
    assert int(cadenced.status) == int(la.LinearSolveStatus.SUCCESS)
    assert cadenced_iters % cadence == 0
    assert cadenced_iters >= base_iters
    np.testing.assert_allclose(
        np.asarray(cadenced.value), np.linalg.solve(matrix, rhs), rtol=1e-4
    )

    # Exiting on max_steps not divisible by cadence still checks and certifies!
    capped_steps = max(base_iters, 5)
    if capped_steps % cadence == 0:
        capped_steps += 1
    capped = la.solve(
        problem,
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            method,
            tolerance=la.TolerancePolicy(
                relative=1e-6,
                absolute=0.0,
                max_steps=capped_steps,
                check_frequency=cadence,
            ),
        ),
    )
    assert int(capped.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(capped.diagnostics.iterations) <= capped_steps


def test_runtime_certification_lockstep_and_checked_transformed_paths() -> None:
    size = 16
    matrix = _spd_poisson_1d(size)
    rng = np.random.default_rng(91)
    delta_p = rng.standard_normal(size)
    rhs = matrix @ delta_p
    problem = la.LinearSystem(_spd_operator(matrix))

    # Deliberately short max_steps must return MAXIMUM_STEPS_REACHED (not SUCCESS).
    short_l1 = la.solve(
        problem,
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(
                relative=1e-12,
                absolute=0.0,
                max_steps=1,
                residual_scaling="l1-mean-shifted",
            ),
        ),
    )
    assert int(short_l1.status) == int(la.LinearSolveStatus.MAXIMUM_STEPS_REACHED)

    # Initial-residual solve with huge initial residual (||r_0|| >> ||b||) converges
    # under initial-residual scaling while Hilbert norm > rtol * ||b||:
    # runtime certification MUST accept it as SUCCESS, NOT demote to RESIDUAL_TOO_LARGE!
    huge_guess = delta_p + 1e4 * rng.standard_normal(size)
    init_policy = la.LinearSolvePolicy(
        la.PCG(),
        tolerance=la.TolerancePolicy(
            relative=1e-2,
            absolute=0.0,
            max_steps=60,
            residual_scaling="initial-residual",
        ),
    )
    init_res = la.solve(
        problem,
        jnp.asarray(rhs),
        policy=init_policy,
        initial_guess=jnp.asarray(huge_guess),
    )
    assert int(init_res.status) == int(la.LinearSolveStatus.SUCCESS)
    # Confirm this would have failed rhs-norm certification if runtime were out of lockstep!
    assert float(init_res.diagnostics.residual_norm) > 1e-2 * float(np.linalg.norm(rhs))

    # solve_checked with matching check_policy certifies cleanly under both scalings.
    checked_res, checked_ev = la.solve_checked(
        problem,
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(
                relative=1e-5,
                absolute=1e-12,
                max_steps=60,
                residual_scaling="l1-mean-shifted",
            ),
        ),
        check_policy=la.LinearSolveCheckPolicy(
            relative_tolerance=1e-5, absolute_tolerance=1e-12
        ),
    )
    assert int(checked_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert bool(checked_ev.valid)

    # Transformed adjoint solve certifies cleanly under l1-mean-shifted.
    nonsym = _nonsymmetric_tridiag(size)
    adj_problem = la.LinearSystem(la.DenseLinearOperator(jnp.asarray(nonsym)))
    adj_res = la.solve_adjoint(
        adj_problem,
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            la.GMRES(restart=16),
            tolerance=la.TolerancePolicy(
                relative=1e-8,
                absolute=1e-12,
                max_steps=60,
                residual_scaling="l1-mean-shifted",
            ),
        ),
    )
    assert int(adj_res.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(adj_res.value), np.linalg.solve(nonsym.T, rhs), rtol=1e-6
    )


@pytest.mark.parametrize(
    ("method", "scaling"),
    [
        (la.PCG(), "l1-mean-shifted"),
        (la.PCG(), "initial-residual"),
        (la.FGMRES(restart=4), "l1-mean-shifted"),
        (la.FGMRES(restart=4), "initial-residual"),
    ],
    ids=["pcg-l1", "pcg-init", "fgmres-l1", "fgmres-init"],
)
def test_algorithmic_fixed_trip_reverse_mode_grad_and_zero_residual_branch(
    method: la.AbstractLinearMethod, scaling: ResidualScalingKind
) -> None:
    size = 8
    base_matrix = jnp.asarray(_spd_poisson_1d(size), dtype=jnp.float64)
    rng = np.random.default_rng(123)
    rhs = jnp.asarray(rng.standard_normal(size), dtype=jnp.float64)
    direction = jnp.linspace(0.5, 1.5, size, dtype=jnp.float64)

    def make_problem(scale: jax.Array) -> la.LinearSystem:
        matrix = base_matrix + scale * jnp.diag(direction)
        return la.LinearSystem(
            la.FunctionLinearOperator(
                lambda vec: matrix @ vec,
                source=la.ArraySpace((size,), dtype=jnp.float64),
                target=la.ArraySpace((size,), dtype=jnp.float64),
                transpose_action=lambda vec: matrix.T @ vec,
                properties=la.OperatorProperties(
                    self_adjoint=True,
                    positive_definite=True,
                    evidence={
                        "self_adjoint": "construction",
                        "positive_definite": "construction",
                        "positive_semidefinite": "construction",
                    },
                ),
            )
        )

    @jax.jit
    def loss(scale: jax.Array) -> jax.Array:
        result = la.solve(
            make_problem(scale),
            rhs * (jnp.asarray(1.0, dtype=jnp.float64) + scale),
            policy=la.LinearSolvePolicy(
                method,
                tolerance=la.TolerancePolicy(
                    relative=1e-5,
                    absolute=0.0,
                    max_steps=10,
                    residual_scaling=scaling,
                    min_steps=2,
                ),
                differentiation=la.DifferentiationPolicy("algorithmic"),
            ),
        )
        return jnp.sum(result.value**2)

    point = jnp.asarray(0.2, dtype=jnp.float64)
    grad_val = jax.jit(jax.grad(loss))(point)
    eps = jnp.asarray(1e-6, dtype=jnp.float64)
    fd_val = (loss(point + eps) - loss(point - eps)) / (
        jnp.asarray(2.0, dtype=jnp.float64) * eps
    )
    assert bool(jnp.isfinite(grad_val))
    np.testing.assert_allclose(float(grad_val), float(fd_val), rtol=1e-5)

    # Exact-solution branch (r_0 = 0): zero NaN gradients for both min_steps=0 and min_steps=2!
    for min_steps in (0, 2):

        @jax.jit
        def exact_loss(x_guess: jax.Array) -> jax.Array:
            target = base_matrix @ x_guess
            result = la.solve(
                make_problem(jnp.asarray(0.0, dtype=jnp.float64)),
                target,
                policy=la.LinearSolvePolicy(
                    method,
                    tolerance=la.TolerancePolicy(
                        relative=1e-8,
                        absolute=1e-12,
                        max_steps=6,
                        residual_scaling=scaling,
                        min_steps=min_steps,
                    ),
                    differentiation=la.DifferentiationPolicy("algorithmic"),
                ),
                initial_guess=x_guess,
            )
            return jnp.sum(result.value**2)

        x_probe = jnp.asarray(rng.standard_normal(size), dtype=jnp.float64)
        exact_grad = jax.jit(jax.grad(exact_loss))(x_probe)
        assert bool(jnp.all(jnp.isfinite(exact_grad)))
        np.testing.assert_allclose(
            np.asarray(exact_grad), 2.0 * np.asarray(x_probe), rtol=1e-10
        )


def test_fail_closed_refusal_for_unsupported_problems_and_backends() -> None:
    size = 6
    spd = _spd_operator(_spd_poisson_1d(size))
    square_problem = la.LinearSystem(spd)

    tall_matrix = jnp.asarray(
        np.random.default_rng(7).standard_normal((8, 4)), dtype=jnp.float64
    )
    ls_problem = la.LeastSquaresProblem(la.DenseLinearOperator(tall_matrix))
    wide_matrix = jnp.asarray(
        np.random.default_rng(8).standard_normal((4, 8)), dtype=jnp.float64
    )
    mn_problem = la.MinimumNormProblem(la.DenseLinearOperator(wide_matrix))

    non_default_tolerances = (
        la.TolerancePolicy(residual_scaling="l1-mean-shifted"),
        la.TolerancePolicy(residual_scaling="initial-residual"),
        la.TolerancePolicy(min_steps=2, max_steps=10),
        la.TolerancePolicy(check_frequency=2, max_steps=10),
    )

    # Direct backends (DenseLU, DenseCholesky, SparseLU) must refuse.
    for tol in non_default_tolerances:
        for method in (la.DenseLU(), la.DenseCholesky()):
            with pytest.raises(ValueError, match="native-krylov"):
                la.plan(square_problem, la.LinearSolvePolicy(method, tolerance=tol))
        # ConjugateGradient now executes on native-krylov (native PCG) and supports controls.
        cg_plan = la.plan(
            square_problem, la.LinearSolvePolicy(la.ConjugateGradient(), tolerance=tol)
        )
        assert cg_plan.backend == "native-krylov"
        # BlockCG (native-block-krylov) must refuse.
        with pytest.raises(ValueError, match="native-krylov"):
            la.plan(
                square_problem,
                la.LinearSolvePolicy(la.BlockCG(), tolerance=tol),
                rhs_layout=la.RHSLayout((2,)),
            )
        # LeastSquaresProblem (LSMR, GeneralizedLSMR) must refuse.
        for ls_method in (la.LSMR(), la.GeneralizedLSMR()):
            with pytest.raises(ValueError, match="LinearSystem"):
                la.plan(ls_problem, la.LinearSolvePolicy(ls_method, tolerance=tol))
        # MinimumNormProblem (LSMR, GeneralizedLSMR, Craig) must refuse.
        for mn_method in (la.LSMR(), la.GeneralizedLSMR(), la.Craig()):
            with pytest.raises(ValueError, match="LinearSystem"):
                la.plan(mn_problem, la.LinearSolvePolicy(mn_method, tolerance=tol))

    # SparseLU must also refuse non-default controls.
    from phydrax.sparse import EdgeRelation, SparseCoordinateOperator

    indices = np.arange(size, dtype=np.int32)
    relation = EdgeRelation(indices, indices, source_size=size, target_size=size)
    sparse_op = SparseCoordinateOperator(
        relation,
        jnp.ones((size,), dtype=jnp.float64),
        source=la.ArraySpace((size,), dtype=jnp.float64),
        target=la.ArraySpace((size,), dtype=jnp.float64),
    )
    with pytest.raises(ValueError, match="native-krylov"):
        la.plan(
            la.LinearSystem(sparse_op),
            la.LinearSolvePolicy(
                la.SparseLU(provider="jax-cpu"),
                tolerance=la.TolerancePolicy(residual_scaling="l1-mean-shifted"),
            ),
        )

    # Dynamic LinearSolveControl(minimum_steps=...) must refuse on direct & rectangular solves.
    dense_prepared = la.prepare(square_problem, la.LinearSolvePolicy(la.DenseLU()))
    with pytest.raises(ValueError, match="native-krylov"):
        la.solve(
            dense_prepared,
            jnp.ones((size,), dtype=jnp.float64),
            control=la.LinearSolveControl(minimum_steps=jnp.asarray(1, dtype=jnp.int32)),
        )
    ls_prepared = la.prepare(ls_problem, la.LinearSolvePolicy(la.LSMR()))
    with pytest.raises(ValueError, match="LinearSystem"):
        la.solve(
            ls_prepared,
            jnp.ones((8,), dtype=jnp.float64),
            control=la.LinearSolveControl(minimum_steps=jnp.asarray(1, dtype=jnp.int32)),
        )
    mn_prepared = la.prepare(mn_problem, la.LinearSolvePolicy(la.Craig()))
    with pytest.raises(ValueError, match="LinearSystem"):
        la.solve(
            mn_prepared,
            jnp.ones((4,), dtype=jnp.float64),
            control=la.LinearSolveControl(minimum_steps=jnp.asarray(1, dtype=jnp.int32)),
        )


@pytest.mark.parametrize("min_steps", [0, 2], ids=["min0", "min2"])
@pytest.mark.parametrize(
    "scaling",
    ["rhs-norm", "initial-residual"],
    ids=["rhs-norm", "initial-residual"],
)
def test_minres_eligible_invariant_subspace_closure_confirms_true_residual(
    min_steps: int, scaling: ResidualScalingKind
) -> None:
    """MINRES must confirm true residual on eligible invariant closure instead of breaking down."""
    matrix = np.diag(np.asarray([1.0, 2.0, 3.0], dtype=np.float64))
    rhs = np.asarray([1.0, 2.0, 3.0], dtype=np.float64)
    operator = _spd_operator(matrix)
    # DiagonalPreconditioner stores reciprocal(diagonal), so 1e-14 gives M = 1e14 * I.
    preconditioner = la.DiagonalPreconditioner(
        jnp.full((3,), 1e-14, dtype=jnp.float64),
        space=operator.source,
    )
    problem = la.LinearSystem(operator)
    policy = la.LinearSolvePolicy(
        la.MINRES(),
        preconditioning=la.PreconditioningPolicy(preconditioner),
        tolerance=la.TolerancePolicy(
            relative=0.0,
            absolute=1e-11,
            max_steps=10,
            min_steps=min_steps,
            residual_scaling=scaling,
        ),
    )
    result = la.solve(problem, jnp.asarray(rhs), policy=policy)
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    true_res = float(np.linalg.norm(matrix @ np.asarray(result.value) - rhs))
    assert true_res < 1e-11
    assert int(result.diagnostics.iterations) >= min_steps


def test_recycling_policy_refuses_runtime_minimum_steps() -> None:
    matrix = _nonsymmetric_tridiag(6)
    rhs = jnp.asarray(np.arange(1, 7, dtype=np.float64), dtype=jnp.float64)
    problem = la.LinearSystem(la.DenseLinearOperator(jnp.asarray(matrix)))
    policy = la.LinearSolvePolicy(
        la.GMRES(restart=6),
        recycling=la.RecyclingPolicy(capacity=2),
    )
    prepared = la.prepare(problem, policy)
    min_control = la.LinearSolveControl(minimum_steps=jnp.asarray(2, dtype=jnp.int32))

    with pytest.raises(ValueError, match="minimum_steps"):
        la.solve_recycled(problem, rhs, policy=policy, control=min_control)
    with pytest.raises(ValueError, match="minimum_steps"):
        la.solve_recycled(prepared, rhs, control=min_control)
    with pytest.raises(ValueError, match="minimum_steps"):
        la.solve(prepared, rhs, control=min_control)


def test_plan_refuses_min_steps_above_default_structural_step_limit() -> None:
    matrix = _spd_poisson_1d(5)
    rhs = jnp.asarray([1.0, 2.0, 3.0, 2.0, 1.0], dtype=jnp.float64)
    problem = la.LinearSystem(_spd_operator(matrix))

    # Default structural max_steps for 5x5 PCG is 5; min_steps=20 with max_steps=None must fail at plan().
    with pytest.raises(ValueError, match="max_steps"):
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.PCG(),
                tolerance=la.TolerancePolicy(min_steps=20),
            ),
        )

    # Explicit max_steps >= min_steps plans and solves cleanly.
    explicit_policy = la.LinearSolvePolicy(
        la.PCG(),
        tolerance=la.TolerancePolicy(min_steps=20, max_steps=20),
    )
    selected = la.plan(problem, explicit_policy)
    assert selected.method == "pcg"
    solved = la.solve(problem, rhs, policy=explicit_policy)
    assert int(solved.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(solved.diagnostics.iterations) == 20

    # BiCGStab default structural bound is 10 * n = 50.
    with pytest.raises(ValueError, match="max_steps"):
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.BiCGStab(),
                tolerance=la.TolerancePolicy(min_steps=51),
            ),
        )
    assert (
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.BiCGStab(),
                tolerance=la.TolerancePolicy(min_steps=50),
            ),
        ).method
        == "bicgstab"
    )

    # GMRES fixed-trip (algorithmic AD) defaults to n = 5; early-exit uses int32 max.
    with pytest.raises(ValueError, match="max_steps"):
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.GMRES(restart=5),
                tolerance=la.TolerancePolicy(min_steps=6),
                differentiation=la.DifferentiationPolicy("algorithmic"),
            ),
        )
    assert (
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.GMRES(restart=5),
                tolerance=la.TolerancePolicy(min_steps=20),
                differentiation=la.DifferentiationPolicy("mathematical"),
            ),
        ).method
        == "gmres"
    )


def test_l1_mean_shifted_refuses_collective_inner() -> None:
    matrix = jnp.asarray(_spd_poisson_1d(4), dtype=jnp.float64)
    rhs = jnp.asarray([1.0, 0.5, -0.5, 1.0], dtype=jnp.float64)
    initial = jnp.zeros_like(rhs)
    collective = CollectiveInner(
        lambda left, right: jnp.vdot(left, right),
        lambda scale: scale,
    )
    action = lambda vec: matrix @ vec
    tol = jnp.asarray(1e-6, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)

    with pytest.raises(ValueError, match="CollectiveInner"):
        _prepare_convergence(
            action,
            rhs,
            initial,
            rhs,
            collective,
            tol,
            zero,
            "l1-mean-shifted",
        )

    rhs_batch = jnp.stack((rhs, 2.0 * rhs), axis=1)
    init_batch = jnp.zeros_like(rhs_batch)
    batched_action = jax.vmap(action, in_axes=1, out_axes=1)
    batched_norm = jax.vmap(lambda col: jnp.linalg.norm(col), in_axes=1)
    with pytest.raises(ValueError, match="CollectiveInner"):
        _prepare_batched_convergence(
            batched_action,
            rhs_batch,
            init_batch,
            rhs_batch,
            batched_norm,
            tol,
            zero,
            "l1-mean-shifted",
            inner=collective,
        )

    with pytest.raises(ValueError, match="CollectiveInner"):
        _pcg_raw(
            action,
            rhs,
            initial,
            collective,
            lambda vec, _: vec,
            10,
            tol,
            zero,
            step_limit=jnp.asarray(10, dtype=jnp.int32),
            residual_scaling="l1-mean-shifted",
            driver="early-exit",
        )
    with pytest.raises(ValueError, match="CollectiveInner"):
        _pcg_batched_raw(
            action,
            rhs_batch,
            init_batch,
            collective,
            lambda vec, _: vec,
            10,
            tol,
            zero,
            step_limit=jnp.asarray(10, dtype=jnp.int32),
            residual_scaling="l1-mean-shifted",
            driver="early-exit",
        )

    # rhs-norm and initial-residual remain supported with CollectiveInner.
    for scaling in ("rhs-norm", "initial-residual"):
        ctx = _prepare_convergence(
            action,
            rhs,
            initial,
            rhs,
            collective,
            tol,
            zero,
            scaling,
        )
        assert bool(jnp.isfinite(ctx.threshold))
        batched_ctx = _prepare_batched_convergence(
            batched_action,
            rhs_batch,
            init_batch,
            rhs_batch,
            batched_norm,
            tol,
            zero,
            scaling,
            inner=collective,
        )
        assert bool(jnp.all(jnp.isfinite(batched_ctx.threshold)))
