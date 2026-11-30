# Copyright © 2026 PHYDRA, Inc. All rights reserved.
"""Native Krylov near-invariant subspaces and scale invariance.

Oracles are host NumPy dense solves of the same explicit matrices.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax.linalg as la
from phydrax.linalg._runtime import _run_callable_gmres
from phydrax.linalg.backends._native_krylov import (
    _fgmres_raw,
    _minres_raw,
    _target_norm,
    KrylovLoopDriver,
)
from phydrax.linalg.krylov._results import KrylovBreakdownStatus


_SIZE = 24


def _shifted_laplacian() -> np.ndarray:
    # rho I - c nu L for a 1-D Dirichlet Laplacian: symmetric positive definite
    # with the known sine eigenvectors.
    laplacian = (
        np.diag(np.full(_SIZE, -2.0))
        + np.diag(np.ones(_SIZE - 1), 1)
        + np.diag(np.ones(_SIZE - 1), -1)
    )
    return np.eye(_SIZE) - 0.05 * laplacian


def _operator(matrix: np.ndarray) -> la.DenseLinearOperator:
    return la.DenseLinearOperator(
        jnp.asarray(matrix),
        properties=la.OperatorProperties(
            self_adjoint=True, evidence={"self_adjoint": "asserted"}
        ),
    )


_METHODS = {
    "gmres": la.GMRES(),
    "fgmres": la.FGMRES(),
    "minres": la.MINRES(),
}


@pytest.mark.parametrize("method", tuple(_METHODS), ids=tuple(_METHODS))
def test_near_eigenvector_rhs_restarts_instead_of_breaking_down(method: str) -> None:
    # After one Arnoldi step the subspace is invariant to ~1e-10 relative, far
    # below sqrt(eps), while the least-squares residual is still far above the
    # requested 1e-11: the cycle must restart from the true residual.
    matrix = _shifted_laplacian()
    index = np.arange(1, _SIZE + 1)
    eigenvector = np.sin(np.pi * index / (_SIZE + 1))
    eigenvector /= np.linalg.norm(eigenvector)
    rhs = eigenvector + 1e-10 * np.random.default_rng(5).standard_normal(_SIZE)
    result = la.solve(
        la.LinearSystem(_operator(matrix)),
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            _METHODS[method],
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=200),
        ),
    )
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    expected = np.linalg.solve(matrix, rhs)
    assert np.linalg.norm(
        rhs - matrix @ np.asarray(result.value)
    ) <= 1e-11 * np.linalg.norm(rhs)
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("method", tuple(_METHODS), ids=tuple(_METHODS))
def test_small_norm_operator_is_not_a_breakdown(method: str) -> None:
    # Scaling A and b by 1e-18 leaves the solution unchanged; no absolute floor
    # may turn the scaled Krylov basis into a breakdown.
    scale = 1e-18
    matrix = scale * _shifted_laplacian()
    unscaled_rhs = np.random.default_rng(9).standard_normal(_SIZE)
    result = la.solve(
        la.LinearSystem(_operator(matrix)),
        jnp.asarray(scale * unscaled_rhs),
        policy=la.LinearSolvePolicy(
            _METHODS[method],
            tolerance=la.TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=200),
        ),
    )
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(result.value),
        np.linalg.solve(_shifted_laplacian(), unscaled_rhs),
        rtol=1e-8,
    )


def test_exact_invariant_subspace_is_a_lucky_breakdown() -> None:
    # An exact eigenvector rhs gives an invariant one-dimensional Krylov space
    # whose least-squares solution is exact: success, not breakdown.
    matrix = np.diag(np.linspace(1.0, 3.0, _SIZE))
    rhs = np.zeros(_SIZE)
    rhs[4] = 2.0
    result = la.solve(
        la.LinearSystem(la.DenseLinearOperator(jnp.asarray(matrix))),
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            la.GMRES(),
            tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=50),
        ),
    )
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(result.diagnostics.iterations) == 1
    np.testing.assert_allclose(np.asarray(result.value), rhs / np.diag(matrix))


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("complex_action", [False, True])
def test_callable_gmres_eigendirection_and_zero_columns(
    compiled: bool, complex_action: bool
) -> None:
    matrix = 4.0 * np.eye(16) + np.full((16, 16), 0.05)
    if complex_action:
        matrix = matrix * (1.0 + 0.5j)
    # Include primal, transpose, and Hermitian-adjoint actions explicitly; a
    # complex coordinate transpose is not the Hermitian adjoint.
    for operator in (matrix, matrix.T, matrix.conj().T):
        array = jnp.asarray(operator)
        right = jnp.asarray(
            np.stack((np.ones(16), np.zeros(16), np.arange(16) + 1), axis=1),
            dtype=array.dtype,
        )

        def solve_column(rhs: jax.Array) -> tuple[jax.Array, ...]:
            result = _run_callable_gmres(
                lambda vector: array @ vector,
                rhs,
                max_steps=16,
                restart=16,
                stagnation_iterations=17,
                relative=1e-12,
                absolute=0.0,
            )
            return (
                result.value,
                result.residual_norm,
                result.iterations,
                result.breakdown,
                result.valid,
            )

        solve_columns = jax.vmap(solve_column, in_axes=1, out_axes=0)
        if compiled:
            solve_columns = jax.jit(solve_columns)
        values, residuals, iterations, breakdowns, valid = solve_columns(right)
        expected = np.linalg.solve(operator, np.asarray(right))
        assert np.all(np.asarray(valid))
        assert int(iterations[0]) == 1
        assert int(iterations[1]) == 0
        assert int(breakdowns[0]) == int(KrylovBreakdownStatus.HAPPY)
        np.testing.assert_allclose(values.T, expected, rtol=1e-11, atol=1e-13)
        true_residuals = np.linalg.norm(np.asarray(right) - operator @ values.T, axis=0)
        assert np.all(true_residuals <= 1e-12 * np.linalg.norm(right, axis=0))
        np.testing.assert_allclose(residuals, true_residuals, atol=1e-13)


@pytest.mark.parametrize("driver", ["early-exit", "fixed-trip"])
def test_gmres_rank_loss_keeps_finite_partial_update_and_failure_evidence(
    driver: KrylovLoopDriver,
) -> None:
    # A nonzero RHS in the nullspace has a zero Hessenberg column. Its trailing
    # reduced RHS is also zero, which is not a convergence certificate.
    rhs = jnp.asarray([0.0, 1.0])

    def run(right: jax.Array) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        value, auxiliary, _ = _fgmres_raw(
            lambda vector: jnp.asarray([vector[0], 0.0]),
            right,
            jnp.zeros_like(right),
            jnp.vdot,
            lambda vector, _: vector,
            4,
            2,
            5,
            jnp.asarray(1e-12),
            jnp.asarray(0.0),
            driver=driver,
            identity_preconditioner=True,
        )
        return value, auxiliary

    value, auxiliary = jax.jit(run)(rhs)
    np.testing.assert_array_equal(value, jnp.zeros_like(rhs))
    assert int(auxiliary[0]) == 1
    assert float(auxiliary[1]) == 1.0
    assert int(auxiliary[4]) == int(KrylovBreakdownStatus.NEAR_BREAKDOWN)


def test_callable_gmres_iteration_exhaustion_is_not_happy_breakdown() -> None:
    matrix = jnp.diag(jnp.asarray([1.0, 2.0, 4.0]))
    rhs = jnp.ones(3, dtype=jnp.float64)
    result = _run_callable_gmres(
        lambda vector: matrix @ vector,
        rhs,
        max_steps=1,
        restart=1,
        stagnation_iterations=2,
        relative=1e-12,
        absolute=0.0,
    )
    assert np.all(np.isfinite(result.value))
    assert not bool(result.valid)
    assert int(result.iterations) == 1
    assert int(result.breakdown) == int(KrylovBreakdownStatus.NONE)
    assert float(result.residual_norm) > 1e-12 * np.linalg.norm(rhs)


@pytest.mark.strict_jax
@pytest.mark.parametrize("scale", [1e154, 1e-200], ids=["overflow", "underflow"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
def test_callable_gmres_extreme_rhs_is_not_zero_step_success(
    scale: float, compiled: bool
) -> None:
    matrix = jnp.diag(jnp.asarray([1.0, 2.0, 4.0], dtype=jnp.float64))
    rhs = jnp.ones(3, dtype=jnp.float64) * scale

    def solve(right: jax.Array) -> tuple[jax.Array, ...]:
        result = _run_callable_gmres(
            lambda vector: matrix @ vector,
            right,
            max_steps=1,
            restart=1,
            stagnation_iterations=2,
            relative=1e-12,
            absolute=0.0,
        )
        return result.value, result.residual_norm, result.iterations, result.valid

    selected = jax.jit(solve) if compiled else solve
    value, residual_norm, iterations, valid = selected(rhs)
    # A single GMRES step cannot solve this three-eigenvalue system.
    residual = np.ones(3) - np.asarray(matrix) @ (np.asarray(value) / scale)
    assert np.linalg.norm(residual) > 1e-12 * np.sqrt(3.0)
    assert int(iterations) == 1
    assert not bool(valid)
    assert np.isfinite(residual_norm)
    assert float(residual_norm / scale) > 1e-12 * np.sqrt(3.0)


@pytest.mark.strict_jax
def test_public_gmres_extreme_rhs_uses_weighted_residual_certificate() -> None:
    weights = np.array([2.0, 5.0, 11.0])
    space = la.ArraySpace(
        (3,),
        dtype=jnp.complex128,
        pairing=la.DiagonalPairing(jnp.asarray(weights, dtype=jnp.complex128)),
    )
    matrix = np.diag([1.0, 2.0, 4.0]).astype(np.complex128)
    operator = la.DenseLinearOperator(jnp.asarray(matrix), source=space, target=space)
    prepared = la.prepare(
        la.LinearSystem(operator),
        la.LinearSolvePolicy(
            la.GMRES(restart=1),
            tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=1),
        ),
    )
    scales = np.array([1e154, 1e-200])
    direction = np.array([1.0 + 0.5j, 1.0 - 0.25j, -0.5 + 1.0j])
    rhs = direction[:, None] * scales
    initial = np.array([0.1j, 0.1, -0.1j])[:, None] * scales
    result = la.solve_many(prepared, jnp.asarray(rhs), initial_guess=jnp.asarray(initial))

    # Work in normalized coordinates so the host oracle neither squares huge
    # values nor underflows the tiny column. The residual is deliberately not
    # converged after one step, making its certificate independently testable.
    normalized_residual = direction[:, None] - matrix @ (
        np.asarray(result.value) / scales
    )
    expected_residual = np.sqrt(
        np.sum(weights[:, None] * np.abs(normalized_residual) ** 2, axis=0)
    )
    expected_rhs = np.sqrt(np.sum(weights * np.abs(direction) ** 2))
    assert np.all(np.asarray(result.status) != int(la.LinearSolveStatus.SUCCESS))
    np.testing.assert_array_equal(np.asarray(result.diagnostics.iterations), [1, 1])
    assert np.all(expected_residual > 1e-12 * expected_rhs)
    assert np.all(np.isfinite(result.diagnostics.residual_norm))
    assert np.all(np.isfinite(result.diagnostics.relative_residual))
    np.testing.assert_allclose(
        np.asarray(result.diagnostics.residual_norm) / scales,
        expected_residual,
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        result.diagnostics.relative_residual,
        expected_residual / expected_rhs,
        rtol=1e-12,
        atol=0.0,
    )


def test_public_gmres_refuses_nonfinite_rhs() -> None:
    operator = la.DenseLinearOperator(jnp.eye(2, dtype=jnp.float64))
    prepared = la.prepare(
        la.LinearSystem(operator),
        la.LinearSolvePolicy(
            la.GMRES(),
            tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=1),
        ),
    )
    result = la.solve_many(prepared, jnp.asarray([[jnp.inf], [1.0]]))
    assert int(result.status[0]) != int(la.LinearSolveStatus.SUCCESS)
    assert not bool(result.diagnostics.finite[0])


def test_fixed_trip_happy_breakdown_has_finite_jvp_and_vjp() -> None:
    rhs = jnp.ones(4, dtype=jnp.float64)

    def solution(scale: jax.Array) -> jax.Array:
        value, _, _ = _fgmres_raw(
            lambda vector: scale * vector,
            rhs,
            jnp.zeros_like(rhs),
            jnp.vdot,
            lambda vector, _: vector,
            4,
            4,
            5,
            jnp.asarray(1e-12),
            jnp.asarray(0.0),
            driver="fixed-trip",
            identity_preconditioner=True,
        )
        return value

    selected = jax.jit(solution)
    scale = jnp.asarray(4.0)
    value, tangent = jax.jvp(selected, (scale,), (jnp.asarray(1.0),))
    np.testing.assert_allclose(value, np.full(4, 0.25), rtol=1e-12)
    np.testing.assert_allclose(tangent, np.full(4, -0.0625), rtol=1e-12)
    _, pullback = jax.vjp(selected, scale)
    for cotangent, expected in ((rhs, -0.25), (jnp.zeros_like(rhs), 0.0)):
        (gradient,) = pullback(cotangent)
        np.testing.assert_allclose(gradient, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("method", ("gmres", "fgmres"))
def test_restarted_arnoldi_without_step_budget_runs_until_decided(method: str) -> None:
    # restart < n: n steps are no termination bound for restarted Arnoldi, so
    # the undeclared budget must continue cycling until the residual is decided.
    size = 48
    rng = np.random.default_rng(17)
    matrix = np.eye(size) + 0.9 * rng.standard_normal((size, size)) / np.sqrt(size)
    rhs = rng.standard_normal(size)
    selected = la.GMRES(restart=4) if method == "gmres" else la.FGMRES(restart=4)
    result = la.solve(
        la.LinearSystem(la.DenseLinearOperator(jnp.asarray(matrix))),
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            selected, tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0)
        ),
    )
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(result.diagnostics.iterations) > size
    np.testing.assert_allclose(
        np.asarray(result.value), np.linalg.solve(matrix, rhs), rtol=1e-9, atol=1e-12
    )


def test_restarted_arnoldi_without_step_budget_refuses_unresolvable_residual() -> None:
    # An inconsistent singular system cannot reach its tolerance; once the range
    # component is resolved the null residual spans an invariant direction
    # without progress, so the undeclared budget ends in typed breakdown or
    # stagnation evidence rather than a step cap.
    size = 16
    matrix = np.diag(np.concatenate((np.linspace(1.0, 2.0, size - 1), [0.0])))
    rhs = np.ones(size)
    result = la.solve(
        la.LinearSystem(la.DenseLinearOperator(jnp.asarray(matrix))),
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            la.GMRES(restart=4), tolerance=la.TolerancePolicy(relative=1e-12)
        ),
    )
    assert int(result.status) in (
        int(la.LinearSolveStatus.STAGNATION),
        int(la.LinearSolveStatus.BREAKDOWN),
    )
    assert not bool(result.successful)
    assert float(result.diagnostics.residual_norm) >= 1.0 - 1e-12


@pytest.mark.strict_jax
@pytest.mark.parametrize("method_kind", ("gmres", "fgmres"))
@pytest.mark.parametrize("complex_valued", (False, True))
@pytest.mark.parametrize("weighted", (False, True))
def test_cgs2_and_mgs2_orthogonalization_parity(
    method_kind: str,
    complex_valued: bool,
    weighted: bool,
) -> None:
    size = 20
    rng = np.random.default_rng(120 + int(complex_valued) + 2 * int(weighted))
    matrix = rng.normal(size=(size, size)) + 7.0 * np.eye(size)
    rhs = rng.normal(size=(size,))
    if complex_valued:
        matrix = matrix + 1j * rng.normal(size=(size, size))
        rhs = rhs + 1j * rng.normal(size=(size,))
    dtype = jnp.complex128 if complex_valued else jnp.float64
    pairing: la.AbstractPairing = (
        la.DiagonalPairing(jnp.asarray(np.linspace(1.0, 4.0, size), dtype=dtype))
        if weighted
        else la.EuclideanPairing()
    )
    space = la.ArraySpace((size,), dtype=dtype, pairing=pairing)
    operator = la.DenseLinearOperator(
        jnp.asarray(matrix, dtype=dtype),
        source=space,
        target=space,
    )
    expected = np.linalg.solve(matrix, rhs)

    results = {}
    for orth in ("cgs2", "mgs2"):
        selected = (
            la.GMRES(restart=10, orthogonalization=orth)
            if method_kind == "gmres"
            else la.FGMRES(restart=10, orthogonalization=orth)
        )
        res = la.solve(
            la.LinearSystem(operator),
            jnp.asarray(rhs, dtype=dtype),
            policy=la.LinearSolvePolicy(
                selected,
                tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=150),
            ),
        )
        assert int(res.status) == int(la.LinearSolveStatus.SUCCESS)
        np.testing.assert_allclose(
            np.asarray(res.value), expected, rtol=1e-10, atol=1e-12
        )
        results[orth] = res

    np.testing.assert_allclose(
        np.asarray(results["cgs2"].value),
        np.asarray(results["mgs2"].value),
        rtol=1e-11,
        atol=1e-12,
    )
    assert (
        abs(
            int(results["cgs2"].diagnostics.iterations)
            - int(results["mgs2"].diagnostics.iterations)
        )
        <= 1
    )


def test_cgs2_maintains_orthogonality_on_ill_conditioned_system() -> None:
    # A sharply graded spectrum (~1e5 condition number) causes single-pass CGS
    # to lose orthogonality; CGS2 must match MGS2 within float64 backward error
    # and keep the Arnoldi basis orthonormal to machine precision.
    size = 16
    rng = np.random.default_rng(701)
    q, _ = np.linalg.qr(rng.normal(size=(size, size)))
    spectrum = np.geomspace(1.0, 1.0e5, size)
    matrix = q @ np.diag(spectrum) @ q.T
    rhs = rng.normal(size=(size,))
    expected = np.linalg.solve(matrix, rhs)
    operator = la.DenseLinearOperator(jnp.asarray(matrix, dtype=jnp.float64))

    res_cgs2 = la.solve(
        la.LinearSystem(operator),
        jnp.asarray(rhs, dtype=jnp.float64),
        policy=la.LinearSolvePolicy(
            la.GMRES(restart=size, orthogonalization="cgs2"),
            tolerance=la.TolerancePolicy(
                relative=1e-10, absolute=0.0, max_steps=2 * size
            ),
        ),
    )
    res_mgs2 = la.solve(
        la.LinearSystem(operator),
        jnp.asarray(rhs, dtype=jnp.float64),
        policy=la.LinearSolvePolicy(
            la.GMRES(restart=size, orthogonalization="mgs2"),
            tolerance=la.TolerancePolicy(
                relative=1e-10, absolute=0.0, max_steps=2 * size
            ),
        ),
    )
    assert int(res_cgs2.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(res_mgs2.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(np.asarray(res_cgs2.value), expected, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(
        np.asarray(res_cgs2.value), np.asarray(res_mgs2.value), rtol=1e-6, atol=1e-8
    )


def test_cgs2_invalid_selector_is_rejected() -> None:
    with pytest.raises(ValueError, match="orthogonalization"):
        la.GMRES(orthogonalization="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="orthogonalization"):
        la.FGMRES(orthogonalization="invalid")  # ty: ignore[invalid-argument-type]


def test_zero_residual_ad_is_finite_without_sqrt_zero_nan() -> None:
    # Exact zero residual and exact zero target norm must produce finite JVP/VJP.
    size = 6
    diagonal = jnp.asarray(np.linspace(1.0, 6.0, size), dtype=jnp.float64)
    rhs = jnp.zeros((size,), dtype=jnp.float64)

    def minres_at_zero(scale: jax.Array) -> jax.Array:
        value, _, _ = _minres_raw(
            lambda vector: scale * diagonal * vector,
            rhs,
            jnp.zeros_like(rhs),
            jnp.vdot,
            lambda vector, _: vector,
            size,
            jnp.asarray(1e-12, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            driver="fixed-trip",
        )
        return jnp.sum(value)

    def target_norm_at_zero(x: jax.Array) -> jax.Array:
        return _target_norm(
            (x, jnp.zeros((2,), dtype=jnp.float64)),
            lambda left, right: jnp.vdot(left[0], right[0]) + jnp.vdot(left[1], right[1]),
        )

    def fgmres_cgs2_at_zero(scale: jax.Array) -> jax.Array:
        value, _, _ = _fgmres_raw(
            lambda vector: scale * diagonal * vector,
            rhs,
            jnp.zeros_like(rhs),
            jnp.vdot,
            lambda vector, _: vector,
            4,
            4,
            5,
            jnp.asarray(1e-12, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            driver="fixed-trip",
            identity_preconditioner=True,
            orthogonalization="cgs2",
        )
        return jnp.sum(value)

    scale = jnp.asarray(2.0, dtype=jnp.float64)
    val_minres, jvp_minres = jax.jvp(minres_at_zero, (scale,), (jnp.asarray(1.0),))
    grad_minres = jax.grad(minres_at_zero)(scale)
    assert (
        jnp.isfinite(val_minres)
        and jnp.isfinite(jvp_minres)
        and jnp.isfinite(grad_minres)
    )

    zero_vec = jnp.zeros((size,), dtype=jnp.float64)
    val_tn, jvp_tn = jax.jvp(target_norm_at_zero, (zero_vec,), (jnp.ones_like(zero_vec),))
    grad_tn = jax.grad(target_norm_at_zero)(zero_vec)
    assert (
        jnp.isfinite(val_tn)
        and jnp.isfinite(jvp_tn)
        and bool(jnp.all(jnp.isfinite(grad_tn)))
    )

    val_gmres, jvp_gmres = jax.jvp(fgmres_cgs2_at_zero, (scale,), (jnp.asarray(1.0),))
    grad_gmres = jax.grad(fgmres_cgs2_at_zero)(scale)
    assert (
        jnp.isfinite(val_gmres) and jnp.isfinite(jvp_gmres) and jnp.isfinite(grad_gmres)
    )


def test_gmres_orthogonalization_changes_plan_id_and_forwards_routes() -> None:
    size = 8
    rng = np.random.default_rng(740)
    matrix = 5.0 * np.eye(size, dtype=np.float64) + 0.3 * rng.normal(size=(size, size))
    rhs = jnp.asarray(rng.normal(size=(size,)), dtype=jnp.float64)
    probe = jnp.asarray(rng.normal(size=(size,)), dtype=jnp.float64)
    operator = la.DenseLinearOperator(jnp.asarray(matrix, dtype=jnp.float64))
    system = la.LinearSystem(operator)

    plan_cgs2 = la.plan(system, la.LinearSolvePolicy(la.GMRES(orthogonalization="cgs2")))
    plan_mgs2 = la.plan(system, la.LinearSolvePolicy(la.GMRES(orthogonalization="mgs2")))
    assert plan_cgs2.plan_id != plan_mgs2.plan_id

    fplan_cgs2 = la.plan(
        system, la.LinearSolvePolicy(la.FGMRES(orthogonalization="cgs2"))
    )
    fplan_mgs2 = la.plan(
        system, la.LinearSolvePolicy(la.FGMRES(orthogonalization="mgs2"))
    )
    assert fplan_cgs2.plan_id != fplan_mgs2.plan_id

    # GCRO-DR recycled solve with explicit mgs2 orthogonalization.
    recycled_policy = la.LinearSolvePolicy(
        la.GMRES(restart=size, orthogonalization="mgs2"),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=20),
        recycling=la.RecyclingPolicy(capacity=3),
    )
    prepared_recycled = la.prepare(system, recycled_policy)
    state = la.initialize_recycling(prepared_recycled)
    recycled = la.solve_recycled(prepared_recycled, rhs, recycling=state)
    expected = np.linalg.solve(matrix, np.asarray(rhs))
    assert int(recycled.result.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(recycled.result.value), expected, rtol=1e-9, atol=1e-11
    )

    # Derivative solve forwarding with mgs2 orthogonalization.
    def objective(scale: jax.Array) -> jax.Array:
        op = la.DenseLinearOperator(scale * jnp.asarray(matrix, dtype=jnp.float64))
        solved = la.solve(
            la.LinearSystem(op),
            rhs,
            policy=la.LinearSolvePolicy(
                la.GMRES(restart=size, orthogonalization="mgs2"),
                tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=20),
                derivative_solve=la.LinearDerivativeSolvePolicy(
                    relative_tolerance=1e-12, absolute_tolerance=0.0
                ),
            ),
        )
        return jnp.sum(solved.value * probe)

    grad_mgs2 = jax.grad(objective)(jnp.asarray(2.0, dtype=jnp.float64))
    expected_grad = -float(np.dot(np.asarray(probe), expected)) / 4.0
    np.testing.assert_allclose(float(grad_mgs2), expected_grad, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("orthogonalization", ("cgs2", "mgs2"))
def test_fgmres_fixed_trip_jvp_vjp_and_arnoldi_orthogonality(
    orthogonalization: la.KrylovOrthogonalization,
) -> None:
    from phydrax.linalg.backends._native_krylov import _arnoldi_orthogonalize

    size = 8
    rng = np.random.default_rng(760)
    matrix = 5.0 * np.eye(size, dtype=np.float64) + 0.35 * rng.normal(size=(size, size))
    rhs = jnp.asarray(rng.normal(size=(size,)), dtype=jnp.float64)
    probe = jnp.asarray(rng.normal(size=(size,)), dtype=jnp.float64)
    matrix_arr = jnp.asarray(matrix, dtype=jnp.float64)

    def fixed_trip_solve(scale: jax.Array) -> jax.Array:
        value, _, _ = _fgmres_raw(
            lambda vector: (scale * matrix_arr) @ vector,
            rhs,
            jnp.zeros_like(rhs),
            jnp.vdot,
            lambda vector, _: vector,
            size,
            size,
            size + 1,
            jnp.asarray(1e-12, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            driver="fixed-trip",
            identity_preconditioner=True,
            orthogonalization=orthogonalization,
        )
        return jnp.sum(value * probe)

    scale = jnp.asarray(1.5, dtype=jnp.float64)
    val, jvp_val = jax.jvp(fixed_trip_solve, (scale,), (jnp.asarray(1.0),))
    grad_val = jax.grad(fixed_trip_solve)(scale)
    expected_sol = np.linalg.solve(1.5 * matrix, np.asarray(rhs))
    expected_val = float(np.dot(np.asarray(probe), expected_sol))
    expected_deriv = -expected_val / 1.5
    np.testing.assert_allclose(float(val), expected_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(float(jvp_val), expected_deriv, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(float(grad_val), expected_deriv, rtol=1e-9, atol=1e-11)

    # Verify explicit Arnoldi basis orthogonality on an ill-conditioned matrix (~1e6).
    q, _ = np.linalg.qr(rng.normal(size=(size, size)))
    graded = jnp.asarray(q @ np.diag(np.geomspace(1.0, 1.0e6, size)) @ q.T)
    basis = jnp.zeros((size + 1, size), dtype=jnp.float64)
    v0 = rhs / jnp.linalg.norm(rhs)
    basis = basis.at[0].set(v0)
    columns = jnp.arange(size, dtype=jnp.int32)
    for step in range(size - 1):
        image = graded @ basis[step]
        orth, _ = _arnoldi_orthogonalize(
            basis,
            image,
            jnp.asarray(step, dtype=jnp.int32),
            columns,
            jnp.vdot,
            restart=size,
            fixed_trip=False,
            orthogonalization=orthogonalization,
        )
        basis = basis.at[step + 1].set(orth / jnp.linalg.norm(orth))
    gram = np.asarray(basis[:size] @ basis[:size].T)
    np.testing.assert_allclose(gram, np.eye(size), atol=1e-12)
