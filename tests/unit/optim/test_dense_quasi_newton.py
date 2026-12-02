#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.typing import PyTree


def _termination(
    *,
    steps: int = 256,
    evaluations: int | None = None,
    tolerance: float = 1e-10,
) -> phx.optim.OptimizationTermination:
    return phx.optim.OptimizationTermination(
        absolute_optimality=tolerance,
        relative_optimality=0.0,
        absolute_step=1e-14,
        relative_step=1e-14,
        maximum_steps=steps,
        maximum_evaluations=evaluations,
    )


def _rosenbrock(parameters: Array, _args: Any = None) -> Array:
    return jnp.sum(
        jnp.asarray(100.0, dtype=parameters.dtype)
        * (parameters[1:] - parameters[:-1] ** 2) ** 2
        + (jnp.asarray(1.0, dtype=parameters.dtype) - parameters[:-1]) ** 2
    )


def _rotated_spd_matrix(eigenvalues: Array, seed: int) -> Array:
    dim = eigenvalues.size
    q, _ = jnp.linalg.qr(jr.normal(jr.key(seed), (dim, dim), dtype=eigenvalues.dtype))
    matrix = (q * eigenvalues[None, :]) @ q.T
    return jnp.asarray(0.5, dtype=eigenvalues.dtype) * (matrix + matrix.T)


@pytest.mark.parametrize(
    ("scaling", "broyden_phi"),
    [
        ("al-baali", "al-baali"),
        ("al-baali", "bfgs"),
        ("al-baali", "dfp"),
        ("oren-luenberger", "al-baali"),
        ("oren-luenberger", "bfgs"),
        ("oren-luenberger", "dfp"),
        ("none", "al-baali"),
        ("none", "bfgs"),
        ("none", "dfp"),
    ],
    ids=[
        "al-baali-al-baali",
        "al-baali-bfgs",
        "al-baali-dfp",
        "oren-luenberger-al-baali",
        "oren-luenberger-bfgs",
        "oren-luenberger-dfp",
        "none-al-baali",
        "none-bfgs",
        "none-dfp",
    ],
)
def test_ssbroyden_all_scaling_and_phi_combinations_converge_on_pytree_quadratic(
    scaling: phx.optim.SelfScalingPolicy,
    broyden_phi: phx.optim.BroydenPhiPolicy,
) -> None:
    eigenvalues = jnp.asarray([1.0, 2.5, 6.0, 15.0, 30.0], dtype=jnp.float64)
    hessian = _rotated_spd_matrix(eigenvalues, seed=11)
    solution = jnp.asarray([1.5, -0.75, 0.25, -2.0, 0.5], dtype=jnp.float64)

    def objective(parameters: PyTree[Any], _args: Any) -> Array:
        vector = jnp.concatenate([parameters["head"], parameters["tail"]])
        delta = vector - solution
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.vdot(delta, hessian @ delta).real

    initial = {
        "head": jnp.asarray([-2.0, 3.0], dtype=jnp.float64),
        "tail": jnp.asarray([1.0, -4.0, 2.5], dtype=jnp.float64),
    }
    method = phx.optim.SSBroyden(scaling=scaling, broyden_phi=broyden_phi)
    problem = phx.optim.MinimizationProblem(objective, problem_id="pytree-quadratic")
    result = method.solve(
        problem,
        initial,
        termination=_termination(steps=200, tolerance=1e-10),
        args=None,
    )

    assert bool(result.successful)
    assert int(result.status) == int(phx.optim.OptimizationStatus.SUCCESS)
    assert float(result.diagnostics.final_optimality_norm) < 1e-10
    assert jax.tree.structure(result.parameters) == jax.tree.structure(initial)
    recovered = jnp.concatenate([result.parameters["head"], result.parameters["tail"]])
    np.testing.assert_allclose(recovered, solution, atol=1e-9)
    assert result.provenance.method == f"ss-broyden/{scaling}/{broyden_phi}"
    assert result.provenance.globalization == "strong-wolfe"
    assert not result.provenance.matrix_free


@pytest.mark.parametrize(
    ("method", "dimension", "max_steps"),
    [
        (phx.optim.SSBroyden(), 2, 120),
        (
            phx.optim.SSBroyden(scaling="oren-luenberger", broyden_phi="al-baali"),
            2,
            120,
        ),
        (phx.optim.SSBroyden(scaling="none", broyden_phi="al-baali"), 2, 120),
        (
            phx.optim.SSBroyden(
                scaling="oren-luenberger",
                broyden_phi="dfp",
                line_search=phx.optim.StrongWolfeLineSearch(curvature=0.1),
            ),
            2,
            150,
        ),
        (phx.optim.BFGS(), 2, 120),
        (phx.optim.SSBroyden(), 10, 400),
        (
            phx.optim.SSBroyden(scaling="oren-luenberger", broyden_phi="al-baali"),
            10,
            400,
        ),
        (phx.optim.BFGS(), 10, 250),
    ],
    ids=[
        "ssbroyden-al-baali-2d",
        "ssbroyden-ol-2d",
        "ssbroyden-none-2d",
        "ssbroyden-ol-dfp-2d",
        "bfgs-2d",
        "ssbroyden-al-baali-10d",
        "ssbroyden-ol-10d",
        "bfgs-10d",
    ],
)
def test_ssbroyden_and_bfgs_solve_rosenbrock_2d_and_10d(
    method: phx.optim.AbstractScalarIterativeMethod,
    dimension: int,
    max_steps: int,
) -> None:
    initial = jnp.asarray([-1.2, 1.0] * (dimension // 2), dtype=jnp.float64)
    problem = phx.optim.MinimizationProblem(
        _rosenbrock,
        problem_id=f"rosenbrock-{dimension}d",
    )
    result = method.solve(
        problem,
        initial,
        termination=_termination(steps=max_steps, tolerance=1e-10),
        args=None,
    )

    assert bool(result.successful)
    assert float(result.diagnostics.final_optimality_norm) < 1e-10
    assert float(result.objective) < 1e-18
    np.testing.assert_allclose(
        result.parameters,
        np.ones((dimension,), dtype=np.float64),
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "method",
    [
        phx.optim.SSBroyden(
            scaling="al-baali",
            broyden_phi="al-baali",
            min_scaling=1e-7,
        ),
        phx.optim.SSBroyden(
            scaling="oren-luenberger",
            broyden_phi="bfgs",
            min_scaling=1e-7,
        ),
        phx.optim.SSBroyden(),
        phx.optim.BFGS(),
    ],
    ids=["ssbroyden-al-baali-wide", "ssbroyden-ol-bfgs", "ssbroyden-default", "bfgs"],
)
def test_ssbroyden_and_bfgs_solve_ill_conditioned_quadratic_kappa_1e6(
    method: phx.optim.AbstractScalarIterativeMethod,
) -> None:
    eigenvalues = jnp.logspace(0.0, 6.0, 12, dtype=jnp.float64)
    hessian = _rotated_spd_matrix(eigenvalues, seed=23)
    target = jnp.linspace(-1.5, 1.5, 12, dtype=jnp.float64)

    def objective(parameters: Array, _args: Any) -> Array:
        delta = parameters - target
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.vdot(delta, hessian @ delta).real

    problem = phx.optim.MinimizationProblem(objective, problem_id="ill-cond-1e6")
    result = method.solve(
        problem,
        jnp.zeros((12,), dtype=jnp.float64),
        termination=_termination(steps=250, tolerance=1e-10),
        args=None,
    )

    assert bool(result.successful)
    assert float(result.diagnostics.final_optimality_norm) < 1e-10
    np.testing.assert_allclose(result.parameters, target, atol=1e-8)


@pytest.mark.parametrize(
    "method",
    [phx.optim.SSBroyden(), phx.optim.BFGS()],
    ids=["ssbroyden", "bfgs"],
)
def test_ssbroyden_and_bfgs_coupled_nonlinear_least_squares_polish(
    method: phx.optim.AbstractScalarIterativeMethod,
) -> None:
    grid = jnp.linspace(0.0, 1.5, 8, dtype=jnp.float64)
    truth = jnp.asarray([1.4, 0.85, -0.6, 2.2], dtype=jnp.float64)

    def model(params: Array) -> Array:
        amp1, rate1, amp2, freq2 = params
        return amp1 * jnp.exp(-rate1 * grid) + amp2 * jnp.sin(freq2 * grid + rate1)

    observations = model(truth)

    def objective(params: Array, _args: Any) -> Array:
        residual = model(params) - observations
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.sum(residual**2)

    initial = truth + jnp.asarray([0.35, -0.25, 0.3, -0.4], dtype=jnp.float64)
    problem = phx.optim.MinimizationProblem(objective, problem_id="coupled-nls-polish")
    result = method.solve(
        problem,
        initial,
        termination=_termination(steps=150, tolerance=1e-10),
        args=None,
    )

    assert bool(result.successful)
    assert float(result.diagnostics.final_optimality_norm) < 1e-10
    assert float(result.objective) < 1e-20
    np.testing.assert_allclose(result.parameters, truth, atol=1e-9)


@pytest.mark.parametrize(
    "factory",
    [
        lambda h0: phx.optim.SSBroyden(initial_inverse_hessian=h0),
        lambda h0: phx.optim.BFGS(initial_inverse_hessian=h0),
    ],
    ids=["ssbroyden", "bfgs"],
)
def test_exact_initial_inverse_hessian_warm_start_converges_in_one_step(
    factory: Any,
) -> None:
    eigenvalues = jnp.asarray([0.5, 4.0, 12.0, 50.0, 200.0], dtype=jnp.float64)
    q, _ = jnp.linalg.qr(jr.normal(jr.key(7), (5, 5), dtype=jnp.float64))
    hessian = jnp.asarray(0.5, dtype=jnp.float64) * (
        (q * eigenvalues[None, :]) @ q.T + ((q * eigenvalues[None, :]) @ q.T).T
    )
    inv_hessian = jnp.asarray(0.5, dtype=jnp.float64) * (
        (q * (1.0 / eigenvalues)[None, :]) @ q.T
        + ((q * (1.0 / eigenvalues)[None, :]) @ q.T).T
    )
    target = jnp.asarray([2.0, -1.0, 0.5, -3.0, 1.25], dtype=jnp.float64)

    def objective(parameters: Array, _args: Any) -> Array:
        delta = parameters - target
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.vdot(delta, hessian @ delta).real

    method = factory(inv_hessian)
    problem = phx.optim.MinimizationProblem(objective, problem_id="warm-start-quadratic")
    result = method.solve(
        problem,
        jnp.zeros((5,), dtype=jnp.float64),
        termination=_termination(steps=10, tolerance=1e-10),
        args=None,
    )

    assert bool(result.successful)
    assert int(result.diagnostics.iterations) == 1
    assert int(result.diagnostics.accepted_steps) == 1
    assert float(result.diagnostics.final_optimality_norm) < 1e-10
    np.testing.assert_allclose(result.parameters, target, atol=1e-10)


def test_bfgs_first_step_scale_flag_controls_step_zero_scaling() -> None:
    scale = jnp.asarray(25.0, dtype=jnp.float64)

    def objective(parameters: Array) -> Array:
        return jnp.asarray(0.5, dtype=jnp.float64) * scale * jnp.sum(parameters**2)

    initial = jnp.asarray([1.0, -2.0], dtype=jnp.float64)
    scaled_method = phx.optim.BFGS(first_step_scale=True)
    unscaled_method = phx.optim.BFGS(first_step_scale=False)

    s0 = scaled_method.prepare_state(objective, initial)
    _, s1, _ = scaled_method.step(objective, initial, s0, termination=None)
    u0 = unscaled_method.prepare_state(objective, initial)
    _, u1, _ = unscaled_method.step(objective, initial, u0, termination=None)

    np.testing.assert_allclose(s1.scaling_tau, 1.0 / 25.0, rtol=1e-12)
    np.testing.assert_allclose(u1.scaling_tau, 1.0, rtol=1e-12)


def test_dense_quasi_newton_update_satisfies_secant_spd_and_bfgs_dfp_identities() -> None:
    h0 = _rotated_spd_matrix(
        jnp.asarray([0.4, 2.0, 9.0, 25.0], dtype=jnp.float64),
        seed=31,
    )
    g = jnp.asarray([1.2, -0.7, 2.3, -1.5], dtype=jnp.float64)
    true_hessian = _rotated_spd_matrix(
        jnp.asarray([1.5, 4.0, 11.0, 40.0], dtype=jnp.float64),
        seed=37,
    )

    def quadratic(x: Array) -> Array:
        return (
            jnp.asarray(0.5, dtype=jnp.float64) * jnp.vdot(x, true_hessian @ x).real
            + jnp.vdot(g, x).real
        )

    x0 = jnp.zeros((4,), dtype=jnp.float64)
    scaling_policies: tuple[phx.optim.SelfScalingPolicy, ...] = (
        "al-baali",
        "oren-luenberger",
        "none",
    )
    phi_policies: tuple[phx.optim.BroydenPhiPolicy, ...] = ("al-baali", "bfgs", "dfp")

    for scaling in scaling_policies:
        for phi_pol in phi_policies:
            method = phx.optim.SSBroyden(
                scaling=scaling,
                broyden_phi=phi_pol,
                initial_inverse_hessian=h0,
                first_step_scale=False,
            )
            state0 = method.prepare_state(quadratic, x0)
            x1, state1, _ = method.step(quadratic, x0, state0, termination=None)
            s = x1 - x0
            y = state1.gradient - state0.gradient
            h1 = state1.inverse_hessian
            assert bool(state1.metrics.accepted)
            assert int(state1.curvature_skips) == 0
            assert float(state1.scaling_tau) > 0.0
            assert 0.0 <= float(state1.broyden_phi) <= 1.0
            np.testing.assert_allclose(h1 @ y, s, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(h1, h1.T, atol=0.0)
            eigs = jnp.linalg.eigvalsh(h1)
            assert float(jnp.min(eigs)) > 0.0

    # Textbook two-sided BFGS identity: (I - rho s y^T) H (I - rho y s^T) + rho s s^T
    bfgs_method = phx.optim.SSBroyden(
        scaling="none",
        broyden_phi="bfgs",
        initial_inverse_hessian=h0,
        first_step_scale=False,
    )
    bfgs_s0 = bfgs_method.prepare_state(quadratic, x0)
    bfgs_x1, bfgs_s1, _ = bfgs_method.step(quadratic, x0, bfgs_s0, termination=None)
    s_bfgs = bfgs_x1 - x0
    y_bfgs = bfgs_s1.gradient - bfgs_s0.gradient
    rho = 1.0 / jnp.vdot(s_bfgs, y_bfgs).real
    eye = jnp.eye(4, dtype=jnp.float64)
    lhs = eye - rho * (s_bfgs[:, None] * y_bfgs[None, :])
    expected_bfgs = lhs @ h0 @ lhs.T + rho * (s_bfgs[:, None] * s_bfgs[None, :])
    np.testing.assert_allclose(bfgs_s1.broyden_phi, 1.0)
    np.testing.assert_allclose(
        bfgs_s1.inverse_hessian, expected_bfgs, atol=1e-13, rtol=1e-13
    )

    # Textbook DFP identity: H - (Hy)(Hy)^T / (y^T H y) + (s s^T) / (s^T y)
    dfp_method = phx.optim.SSBroyden(
        scaling="none",
        broyden_phi="dfp",
        initial_inverse_hessian=h0,
        first_step_scale=False,
    )
    dfp_s0 = dfp_method.prepare_state(quadratic, x0)
    dfp_x1, dfp_s1, _ = dfp_method.step(quadratic, x0, dfp_s0, termination=None)
    s_dfp = dfp_x1 - x0
    y_dfp = dfp_s1.gradient - dfp_s0.gradient
    hy = h0 @ y_dfp
    expected_dfp = (
        h0
        - (hy[:, None] * hy[None, :]) / jnp.vdot(y_dfp, hy).real
        + (s_dfp[:, None] * s_dfp[None, :]) / jnp.vdot(s_dfp, y_dfp).real
    )
    np.testing.assert_allclose(dfp_s1.broyden_phi, 0.0)
    np.testing.assert_allclose(
        dfp_s1.inverse_hessian, expected_dfp, atol=1e-13, rtol=1e-13
    )


@pytest.mark.parametrize(
    "cls",
    [phx.optim.SSBroyden, phx.optim.BFGS],
    ids=["ssbroyden", "bfgs"],
)
@pytest.mark.parametrize(
    "matrix",
    [
        pytest.param(jnp.ones((2, 3), dtype=jnp.float64), id="non-square"),
        pytest.param(jnp.ones((3,), dtype=jnp.float64), id="rank-1"),
        pytest.param(
            jnp.asarray([[2.0, 1.0], [0.0, 2.0]], dtype=jnp.float64), id="asymmetric"
        ),
        pytest.param(
            jnp.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.float64), id="singular"
        ),
        pytest.param(
            jnp.asarray([[1.0, 2.0], [2.0, 1.0]], dtype=jnp.float64), id="indefinite"
        ),
        pytest.param(-jnp.eye(2, dtype=jnp.float64), id="negative-definite"),
        pytest.param(
            jnp.asarray([[jnp.nan, 0.0], [0.0, 1.0]], dtype=jnp.float64), id="nan"
        ),
        pytest.param(
            jnp.asarray([[jnp.inf, 0.0], [0.0, 1.0]], dtype=jnp.float64), id="inf"
        ),
    ],
)
def test_invalid_initial_inverse_hessian_matrices_fail_closed(
    cls: Any,
    matrix: Array,
) -> None:
    with pytest.raises(ValueError, match="initial_inverse_hessian"):
        cls(initial_inverse_hessian=matrix)


@pytest.mark.parametrize(
    "cls",
    [phx.optim.SSBroyden, phx.optim.BFGS],
    ids=["ssbroyden", "bfgs"],
)
def test_invalid_initial_inverse_hessian_dtype_and_dimension_fail_closed(
    cls: Any,
) -> None:
    with pytest.raises(TypeError, match="real floating-point"):
        cls(initial_inverse_hessian=jnp.eye(2, dtype=jnp.int32))

    with pytest.raises(ValueError, match="max_dimension"):
        cls(initial_inverse_hessian=jnp.eye(4, dtype=jnp.float64), max_dimension=3)

    method = cls(initial_inverse_hessian=jnp.eye(3, dtype=jnp.float64))
    with pytest.raises(ValueError, match="shape"):
        method.init(jnp.zeros((2,), dtype=jnp.float64))
    with pytest.raises(ValueError, match="shape"):
        method.prepare_state(
            lambda x: jnp.sum(x**2),
            jnp.zeros((2,), dtype=jnp.float64),
        )


def test_resource_cap_and_invalid_configuration_refusal() -> None:
    with pytest.raises(ValueError, match="scaling"):
        phx.optim.SSBroyden(
            scaling="invalid-scaling",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="broyden_phi"):
        phx.optim.SSBroyden(
            broyden_phi="invalid-phi",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="curvature_tolerance"):
        phx.optim.SSBroyden(curvature_tolerance=-1e-6)
    with pytest.raises(ValueError, match="curvature_tolerance"):
        phx.optim.SSBroyden(curvature_tolerance=1.0)
    with pytest.raises(ValueError, match="descent_safeguard"):
        phx.optim.SSBroyden(descent_safeguard=0.0)
    with pytest.raises(ValueError, match="min_scaling"):
        phx.optim.SSBroyden(min_scaling=0.0)
    with pytest.raises(ValueError, match="min_scaling"):
        phx.optim.SSBroyden(min_scaling=10.0, max_scaling=1.0)
    with pytest.raises(ValueError, match="max_dimension"):
        phx.optim.SSBroyden(max_dimension=0)
    with pytest.raises(TypeError, match="max_dimension"):
        phx.optim.BFGS(max_dimension=True)
    with pytest.raises(TypeError):
        phx.optim.BFGS(
            line_search="not-a-line-search",  # ty: ignore[invalid-argument-type]
        )

    capped_ssb = phx.optim.SSBroyden(max_dimension=4)
    capped_bfgs = phx.optim.BFGS(max_dimension=4)
    too_large = jnp.zeros((5,), dtype=jnp.float64)
    for method in (capped_ssb, capped_bfgs):
        with pytest.raises(ValueError, match="exceeding max_dimension=4"):
            method.init(too_large)
        with pytest.raises(ValueError, match="exceeding max_dimension=4"):
            method.prepare_state(lambda x: jnp.sum(x**2), too_large)
        with pytest.raises(ValueError, match="exceeding max_dimension=4"):
            phx.optim.minimize(
                lambda x, _: jnp.sum(x**2),
                too_large,
                method=method,
                termination=_termination(steps=5),
            )

    bounded = phx.optim.MinimizationProblem(
        lambda x, _: jnp.sum(x**2),
        bounds=phx.optim.Bounds(0.0, 1.0),
    )
    with pytest.raises(ValueError, match="unconstrained"):
        phx.optim.minimize(bounded, jnp.asarray([0.5]), method=phx.optim.SSBroyden())


def test_curvature_skip_and_descent_fallback_resilience() -> None:
    # 1. Step-level curvature skip on anisotropic quadratic with strict tolerance
    diag = jnp.asarray([1.0, 100.0], dtype=jnp.float64)

    def quad(x: Array) -> Array:
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.sum(diag * x**2)

    x0 = jnp.asarray([100.0, 1.0], dtype=jnp.float64)
    for strict_curv in (
        phx.optim.SSBroyden(curvature_tolerance=0.9),
        phx.optim.BFGS(curvature_tolerance=0.9),
    ):
        state0 = strict_curv.prepare_state(quad, x0)
        _, state1, _ = strict_curv.step(quad, x0, state0, termination=None)
        assert bool(state1.metrics.accepted)
        assert int(state1.curvature_skips) == 1
        np.testing.assert_array_equal(state1.inverse_hessian, state0.inverse_hessian)

    # 2. Corrupted negative-definite and non-finite inverse Hessians trigger reset
    method = phx.optim.SSBroyden()
    base_state = method.prepare_state(quad, x0)
    for corrupted in (
        -jnp.eye(2, dtype=jnp.float64),
        jnp.asarray([[jnp.nan, 0.0], [0.0, 1.0]], dtype=jnp.float64),
    ):
        bad_state = eqx.tree_at(
            lambda st: st.inverse_hessian,
            base_state,
            corrupted,
        )
        next_x, recovered_state, next_val = method.step(
            quad,
            x0,
            bad_state,
            termination=None,
        )
        assert bool(recovered_state.metrics.accepted)
        assert bool(recovered_state.metrics.direction_fallback)
        assert int(recovered_state.hessian_resets) == 1
        assert int(recovered_state.direction_fallbacks) == 1
        assert float(next_val) < float(base_state.value)
        assert bool(jnp.all(jnp.isfinite(next_x)))
        assert bool(jnp.all(jnp.isfinite(recovered_state.inverse_hessian)))
        assert float(jnp.min(jnp.linalg.eigvalsh(recovered_state.inverse_hessian))) > 0.0


@pytest.mark.parametrize(
    "method",
    [phx.optim.SSBroyden(), phx.optim.BFGS()],
    ids=["ssbroyden", "bfgs"],
)
def test_nonfinite_input_nonfinite_objective_and_direct_init_step(
    method: phx.optim.AbstractScalarIterativeMethod,
) -> None:
    nan_input_result = phx.optim.minimize(
        lambda x, _: jnp.sum(x**2),
        jnp.asarray([jnp.nan, 1.0], dtype=jnp.float64),
        method=method,
        termination=_termination(steps=10),
    )
    assert int(nan_input_result.status) == int(
        phx.optim.OptimizationStatus.NONFINITE_INPUT
    )
    assert not bool(nan_input_result.successful)

    def nan_on_positive(parameters: Array, _args: Any) -> Array:
        value = parameters[0]
        return jnp.where(
            value <= jnp.asarray(0.0, dtype=parameters.dtype),
            (value - jnp.asarray(1.0, dtype=parameters.dtype)) ** 2,
            jnp.asarray(jnp.nan, dtype=parameters.dtype),
        )

    short_search = phx.optim.StrongWolfeLineSearch(maximum_steps=3)
    short_method = (
        phx.optim.SSBroyden(line_search=short_search)
        if isinstance(method, phx.optim.SSBroyden)
        else phx.optim.BFGS(line_search=short_search)
    )
    trial_nan_result = phx.optim.minimize(
        nan_on_positive,
        jnp.asarray([0.0], dtype=jnp.float64),
        method=short_method,
        termination=_termination(steps=4, tolerance=0.0),
    )
    assert int(trial_nan_result.status) == int(
        phx.optim.OptimizationStatus.NONFINITE_EVALUATION
    )
    np.testing.assert_array_equal(
        trial_nan_result.parameters,
        np.asarray([0.0], dtype=np.float64),
    )
    assert int(trial_nan_result.diagnostics.rejected_steps) == 1

    # Direct init() + step() without calling prepare_state() evaluates once lazily
    x0 = jnp.asarray([2.0, -3.0], dtype=jnp.float64)
    init_state = method.init(x0)
    assert int(init_state.objective_evaluations) == 0
    x1, next_state, val1 = method.step(
        lambda x: jnp.asarray(0.5, dtype=jnp.float64) * jnp.sum(x**2),
        x0,
        init_state,
        termination=None,
    )
    assert bool(next_state.metrics.accepted)
    assert int(next_state.objective_evaluations) >= 2
    assert float(val1) < float(0.5 * jnp.sum(x0**2))
    assert bool(jnp.all(jnp.isfinite(x1)))


@pytest.mark.parametrize(
    "method",
    [phx.optim.SSBroyden(), phx.optim.BFGS()],
    ids=["ssbroyden", "bfgs"],
)
def test_jit_compilation_and_iteration_evidence(
    method: phx.optim.AbstractScalarIterativeMethod,
) -> None:
    problem = phx.optim.MinimizationProblem(
        lambda x, target: (
            jnp.asarray(0.5, dtype=x.dtype)
            * jnp.sum(jnp.asarray([1.0, 5.0, 20.0], dtype=x.dtype) * (x - target) ** 2)
        ),
        problem_id="jit-quadratic",
    )
    termination = _termination(steps=60, tolerance=1e-10)
    iteration = phx.execution.IterationPlan(
        granularity="attempt",
        observers=(phx.execution.IterationTraceObserver(32),),
    )

    @eqx.filter_jit
    def compiled_solve(initial: Array, target: Array) -> phx.optim.MinimizationResult:
        return method.solve(
            problem,
            initial,
            termination=termination,
            args=target,
            iteration=iteration,
        )

    target_a = jnp.asarray([1.5, -2.0, 0.75], dtype=jnp.float64)
    target_b = jnp.asarray([-0.5, 3.0, -1.25], dtype=jnp.float64)
    initial = jnp.zeros((3,), dtype=jnp.float64)

    eager_a = method.solve(
        problem,
        initial,
        termination=termination,
        args=target_a,
        iteration=iteration,
    )
    jit_a = compiled_solve(initial, target_a)
    jit_b = compiled_solve(initial, target_b)

    assert bool(jit_a.successful)
    assert bool(jit_b.successful)
    np.testing.assert_allclose(jit_a.parameters, target_a, atol=1e-9)
    np.testing.assert_allclose(jit_b.parameters, target_b, atol=1e-9)
    np.testing.assert_allclose(jit_a.parameters, eager_a.parameters, atol=1e-13)
    assert int(jit_a.diagnostics.iterations) == int(eager_a.diagnostics.iterations)
    assert jit_a.iteration_evidence is not None
    assert int(jit_a.iteration_evidence.observer_outputs[0].stored_count) > 0


@pytest.mark.strict_jax
def test_strict_jax_compliance_end_to_end_and_update_kernel() -> None:
    target = jnp.asarray([1.25, -0.75, 0.5], dtype=jnp.float32)
    weights = jnp.asarray([1.0, 4.0, 12.0], dtype=jnp.float32)
    problem = phx.optim.MinimizationProblem(
        lambda x, tgt: (
            jnp.asarray(0.5, dtype=jnp.float32) * jnp.sum(weights * (x - tgt) ** 2)
        ),
        problem_id="strict-jax-f32",
    )
    termination = _termination(steps=60, tolerance=1e-5)

    for method in (phx.optim.SSBroyden(), phx.optim.BFGS()):
        solved = eqx.filter_jit(
            lambda x0, m=method: m.solve(
                problem,
                x0,
                termination=termination,
                args=target,
            )
        )(jnp.zeros((3,), dtype=jnp.float32))
        assert bool(solved.successful)
        assert solved.parameters.dtype == jnp.float32
        np.testing.assert_allclose(solved.parameters, target, atol=1e-4)

    # Verify step/update under strict_jax in both float32 and float64 (eager and JIT)
    scaling_policies: tuple[phx.optim.SelfScalingPolicy, ...] = (
        "al-baali",
        "oren-luenberger",
        "none",
    )
    phi_policies: tuple[phx.optim.BroydenPhiPolicy, ...] = ("al-baali", "bfgs", "dfp")
    for dtype in (jnp.float32, jnp.float64):
        curv = jnp.asarray([2.0, 5.0, 3.0], dtype=dtype)
        x0 = jnp.asarray([1.0, -2.0, 0.5], dtype=dtype)

        def step_quad(x: Array, c: Array = curv, dt: Any = dtype) -> Array:
            return jnp.asarray(0.5, dtype=dt) * jnp.sum(c * x**2)

        for scaling in scaling_policies:
            for phi_pol in phi_policies:
                m = phx.optim.SSBroyden(
                    scaling=scaling,
                    broyden_phi=phi_pol,
                    first_step_scale=True,
                )
                s0 = m.prepare_state(step_quad, x0)
                x1, s1, v1 = eqx.filter_jit(
                    lambda x, st, method=m: method.step(
                        step_quad, x, st, termination=None
                    )
                )(x0, s0)
                assert bool(s1.metrics.accepted)
                assert int(s1.curvature_skips) == 0
                assert x1.dtype == dtype
                assert v1.dtype == dtype
                assert s1.inverse_hessian.dtype == dtype
                assert s1.scaling_tau.dtype == dtype
                assert s1.broyden_phi.dtype == dtype
                assert s1.metrics.objective.dtype == dtype
                assert bool(jnp.all(jnp.isfinite(x1)))
                assert bool(jnp.isfinite(v1))
                assert bool(jnp.all(jnp.isfinite(s1.gradient)))
                assert bool(jnp.all(jnp.isfinite(s1.inverse_hessian)))
                assert bool(jnp.isfinite(s1.scaling_tau))
                assert bool(jnp.isfinite(s1.broyden_phi))


def _coupled_functional_solver() -> phx.solver.FunctionalSolver:
    domain = phx.domain.Interval1d(0.0, 1.0)
    field = domain.Parameter(jnp.asarray([1.5, -2.5], dtype=jnp.float64))
    component = domain.component()
    target = jnp.asarray([0.5, 1.0], dtype=jnp.float64)
    coupling = jnp.asarray([[2.0, 0.5], [0.5, 4.0]], dtype=jnp.float64)
    condition = phx.conditions.Residual(
        "u",
        component,
        lambda value: domain.Parameter(coupling @ (value.func() - target)),
    )
    batch = component.points({"x": jnp.asarray([[0.25], [0.75]], dtype=jnp.float64)})
    realization = phx.integration.from_samples(
        phx.integration.mean_over(component),
        batch,
    )
    term = phx.terms.ResidualPenalty(
        condition,
        phx.integration.fixed(realization),
        label="coupled-state",
    )
    return phx.solver.FunctionalSolver(functions={"u": field}, terms=(term,))


@pytest.mark.parametrize(
    ("method", "use_jit"),
    [
        (phx.optim.SSBroyden(), True),
        (phx.optim.SSBroyden(), False),
        (phx.optim.BFGS(), True),
    ],
    ids=["ssbroyden-jit", "ssbroyden-eager", "bfgs-jit"],
)
def test_functional_solver_integration_with_ssbroyden_and_bfgs(
    method: phx.optim.AbstractScalarIterativeMethod,
    use_jit: bool,
) -> None:
    solver = _coupled_functional_solver()
    trained = solver.solve(
        num_iter=20,
        optim=method,
        keep_best=True,
        log_every=0,
        jit=use_jit,
        training=phx.solver.FunctionalTrainingPlan(),
    )

    assert trained.training_state is not None
    np.testing.assert_allclose(
        trained["u"].func(),
        np.asarray([0.5, 1.0], dtype=np.float64),
        atol=1e-6,
    )
    assert float(trained.loss(key=jr.key(0))) < 1e-12


def test_ssbroyden_al_baali_formula_cauchy_schwarz_and_no_spurious_pole() -> None:
    # Construct SPD quadratic A = [[0.5, sqrt(3)/2], [sqrt(3)/2, 2.0]], g = [-1, 0],
    # H_0 = I, x_0 = [0, 0]. Strong Wolfe accepts alpha = 1.0 on trial 1, giving
    # s = [1, 0], y = A @ s = [0.5, sqrt(3)/2], sy = 0.5, q = ||s||^2 = 1.0,
    # yHy = ||y||^2 = 1.0 == q! Thus b_k = q/sy = 2.0, h_k = yHy/sy = 2.0,
    # a_k = b_k * h_k = 4.0 >= 1 (no pole at yHy == q!), and
    # theta = (1 - b_k) / (1 - a_k) = (1 - 2) / (1 - 4) = 1/3 strictly in (0, 1).
    h0 = jnp.eye(2, dtype=jnp.float64)
    g = jnp.asarray([-1.0, 0.0], dtype=jnp.float64)
    root3_half = 0.5 * np.sqrt(3.0)
    a_mat = jnp.asarray([[0.5, root3_half], [root3_half, 2.0]], dtype=jnp.float64)

    def quadratic(x: Array) -> Array:
        return (
            jnp.asarray(0.5, dtype=jnp.float64) * jnp.vdot(x, a_mat @ x).real
            + jnp.vdot(g, x).real
        )

    method = phx.optim.SSBroyden(
        scaling="al-baali",
        broyden_phi="al-baali",
        initial_inverse_hessian=h0,
        first_step_scale=False,
    )
    x0 = jnp.zeros((2,), dtype=jnp.float64)
    s0 = method.prepare_state(quadratic, x0)
    x1, s1, _ = method.step(quadratic, x0, s0, termination=None)

    s = x1 - x0
    y = s1.gradient - s0.gradient
    alpha = s1.metrics.accepted_step_size
    np.testing.assert_allclose(alpha, 1.0, rtol=0.0, atol=1e-15)
    sy = jnp.vdot(s, y).real
    yhy = jnp.vdot(y, h0 @ y).real
    q = -(alpha * alpha) * jnp.vdot(g, -(h0 @ g)).real
    np.testing.assert_allclose(yhy, q, rtol=0.0, atol=1e-15)
    b_k = q / sy
    h_k = yhy / sy
    a_k = b_k * h_k
    assert float(a_k) >= 1.0
    expected_phi = (1.0 - b_k) / (1.0 - a_k)
    np.testing.assert_allclose(expected_phi, 1.0 / 3.0, rtol=0.0, atol=1e-15)

    assert bool(s1.metrics.accepted)
    assert int(s1.curvature_skips) == 0
    np.testing.assert_allclose(s1.scaling_tau, 0.5, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(s1.broyden_phi, 1.0 / 3.0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(s1.inverse_hessian @ y, s, rtol=0.0, atol=1e-14)
    assert float(jnp.min(jnp.linalg.eigvalsh(s1.inverse_hessian))) > 0.0


def test_ssbroyden_objective_scale_invariance() -> None:
    h0 = _rotated_spd_matrix(
        jnp.asarray([0.5, 2.0, 8.0], dtype=jnp.float64),
        seed=71,
    )
    g = jnp.asarray([1.1, -0.8, 1.7], dtype=jnp.float64)
    true_hessian = _rotated_spd_matrix(
        jnp.asarray([2.0, 6.0, 18.0], dtype=jnp.float64),
        seed=73,
    )
    scale = jnp.asarray(100.0, dtype=jnp.float64)

    def step_quad_base(x: Array) -> Array:
        return (
            jnp.asarray(0.5, dtype=jnp.float64) * jnp.vdot(x, true_hessian @ x).real
            + jnp.vdot(g, x).real
        )

    def step_quad_scaled(x: Array) -> Array:
        return scale * step_quad_base(x)

    x_start = jnp.zeros((3,), dtype=jnp.float64)
    scaling_policies: tuple[phx.optim.SelfScalingPolicy, ...] = (
        "al-baali",
        "oren-luenberger",
        "none",
    )
    for scaling in scaling_policies:
        m_base = phx.optim.SSBroyden(
            scaling=scaling,
            broyden_phi="al-baali",
            initial_inverse_hessian=h0,
            first_step_scale=False,
        )
        m_scaled = phx.optim.SSBroyden(
            scaling=scaling,
            broyden_phi="al-baali",
            initial_inverse_hessian=h0 / scale,
            first_step_scale=False,
        )
        # Under f -> c * f, H -> H / c, g -> c * g, y -> c * y while p, alpha, s stay fixed.
        x1_base, st_base, _ = m_base.step(
            step_quad_base,
            x_start,
            m_base.prepare_state(step_quad_base, x_start),
            termination=None,
        )
        x1_scaled, st_scaled, _ = m_scaled.step(
            step_quad_scaled,
            x_start,
            m_scaled.prepare_state(step_quad_scaled, x_start),
            termination=None,
        )
        assert int(st_base.curvature_skips) == 0 and int(st_scaled.curvature_skips) == 0
        np.testing.assert_allclose(x1_scaled, x1_base, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            st_scaled.scaling_tau, st_base.scaling_tau, rtol=1e-12, atol=1e-14
        )
        np.testing.assert_allclose(
            st_scaled.broyden_phi, st_base.broyden_phi, rtol=1e-12, atol=1e-14
        )
        np.testing.assert_allclose(
            st_scaled.inverse_hessian,
            st_base.inverse_hessian / scale,
            rtol=1e-12,
            atol=1e-14,
        )

    # End-to-end scale robustness on f vs 100 * f
    eigenvalues = jnp.asarray([1.0, 4.0, 15.0, 40.0], dtype=jnp.float64)
    hessian = _rotated_spd_matrix(eigenvalues, seed=79)
    target = jnp.asarray([1.2, -0.5, 0.8, -1.5], dtype=jnp.float64)

    def quad_base(x: Array, _args: Any) -> Array:
        delta = x - target
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.vdot(delta, hessian @ delta).real

    def quad_scaled(x: Array, _args: Any) -> Array:
        return scale * quad_base(x, _args)

    method = phx.optim.SSBroyden()
    x0 = jnp.zeros((4,), dtype=jnp.float64)
    res_base = method.solve(
        phx.optim.MinimizationProblem(quad_base, problem_id="scale-1"),
        x0,
        termination=_termination(steps=100, tolerance=1e-10),
        args=None,
    )
    res_scaled = method.solve(
        phx.optim.MinimizationProblem(quad_scaled, problem_id="scale-100"),
        x0,
        termination=_termination(steps=100, tolerance=1e-8),
        args=None,
    )
    assert bool(res_base.successful) and bool(res_scaled.successful)
    np.testing.assert_allclose(res_base.parameters, target, atol=1e-8)
    np.testing.assert_allclose(res_scaled.parameters, target, atol=1e-8)


@pytest.mark.parametrize(
    "scaling",
    ["al-baali", "oren-luenberger", "none"],
    ids=["al-baali", "oren-luenberger", "none"],
)
def test_ssbroyden_first_step_scale_consistent_and_clipped_across_policies(
    scaling: phx.optim.SelfScalingPolicy,
) -> None:
    # Anisotropic diagonal quadratic with strong scaling so step-0 sy/yy = 0.01
    # differs from 1.0 and tests clipping against min_scaling=0.05.
    curv = jnp.asarray([100.0, 100.0], dtype=jnp.float64)

    def objective(parameters: Array) -> Array:
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.sum(curv * parameters**2)

    initial = jnp.asarray([1.0, -2.0], dtype=jnp.float64)
    scaled_wide = phx.optim.SSBroyden(
        scaling=scaling,
        first_step_scale=True,
        min_scaling=1e-4,
        max_scaling=1e4,
    )
    scaled_clipped = phx.optim.SSBroyden(
        scaling=scaling,
        first_step_scale=True,
        min_scaling=0.05,
        max_scaling=10.0,
    )
    unscaled = phx.optim.SSBroyden(
        scaling=scaling,
        first_step_scale=False,
        min_scaling=1e-4,
        max_scaling=1e4,
    )

    _, st_wide, _ = scaled_wide.step(
        objective,
        initial,
        scaled_wide.prepare_state(objective, initial),
        termination=None,
    )
    _, st_clip, _ = scaled_clipped.step(
        objective,
        initial,
        scaled_clipped.prepare_state(objective, initial),
        termination=None,
    )
    _, st_unscaled, _ = unscaled.step(
        objective, initial, unscaled.prepare_state(objective, initial), termination=None
    )

    np.testing.assert_allclose(st_wide.scaling_tau, 0.01, rtol=1e-12)
    np.testing.assert_allclose(st_clip.scaling_tau, 0.05, rtol=1e-12)
    expected_unscaled = 1.0 if scaling == "none" else 0.01
    np.testing.assert_allclose(st_unscaled.scaling_tau, expected_unscaled, rtol=1e-12)

    # When curvature is small (< 1), sy/yy = 10.0 > 1.0:
    # al-baali with first_step_scale=False clamps at 1.0, while first_step_scale=True
    # applies clipped sy/yy = 10.0 on step 0!
    if scaling == "al-baali":

        def flat_obj(parameters: Array) -> Array:
            return jnp.asarray(0.05, dtype=jnp.float64) * jnp.sum(parameters**2)

        _, st_fs_true, _ = scaled_wide.step(
            flat_obj,
            initial,
            scaled_wide.prepare_state(flat_obj, initial),
            termination=None,
        )
        _, st_fs_false, _ = unscaled.step(
            flat_obj,
            initial,
            unscaled.prepare_state(flat_obj, initial),
            termination=None,
        )
        np.testing.assert_allclose(st_fs_true.scaling_tau, 10.0, rtol=1e-12)
        np.testing.assert_allclose(st_fs_false.scaling_tau, 1.0, rtol=1e-12)


def test_initial_inverse_hessian_symmetry_tolerance_agrees_eager_and_jit() -> None:
    # Matrix scaled by 1e6 with off-diagonal asymmetry 1e-6 (relative asymmetry 1e-12 <= base_tol):
    # Both eager and JIT must accept identically and symmetrize cleanly.
    scale = jnp.asarray(1e6, dtype=jnp.float64)
    large_near_sym = scale * jnp.eye(2, dtype=jnp.float64) + jnp.asarray(
        [[0.0, 1e-6], [0.0, 0.0]], dtype=jnp.float64
    )
    eager_method = phx.optim.SSBroyden(initial_inverse_hessian=large_near_sym)
    jit_h = eqx.filter_jit(
        lambda h: phx.optim.SSBroyden(initial_inverse_hessian=h).initial_inverse_hessian
    )(large_near_sym)
    assert eager_method.initial_inverse_hessian is not None
    assert jit_h is not None
    np.testing.assert_allclose(jit_h, eager_method.initial_inverse_hessian, atol=0.0)
    np.testing.assert_allclose(jit_h, jit_h.T, atol=0.0)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        pytest.param(
            {"scaling_tau": jnp.ones((2,), dtype=jnp.float64)}, id="scaling_tau"
        ),
        pytest.param(
            {"broyden_phi": jnp.ones((2,), dtype=jnp.float64)}, id="broyden_phi"
        ),
        pytest.param(
            {"curvature_skips": jnp.zeros((2,), dtype=jnp.int32)}, id="curvature_skips"
        ),
        pytest.param(
            {"hessian_resets": jnp.zeros((2,), dtype=jnp.int32)}, id="hessian_resets"
        ),
        pytest.param(
            {"initial_optimality_norm": jnp.ones((2,), dtype=jnp.float64)},
            id="initial_optimality_norm",
        ),
    ],
)
def test_dense_quasi_newton_state_rejects_non_scalar_metadata(
    bad_kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="scalar array"):
        phx.optim.DenseQuasiNewtonState(
            value=jnp.asarray(0.0, dtype=jnp.float64),
            gradient=jnp.zeros((2,), dtype=jnp.float64),
            inverse_hessian=jnp.eye(2, dtype=jnp.float64),
            **bad_kwargs,
        )


@pytest.mark.parametrize(
    "cls",
    [phx.optim.SSBroyden, phx.optim.BFGS],
    ids=["ssbroyden", "bfgs"],
)
@pytest.mark.parametrize(
    ("asymmetric_small", "symmetric_small"),
    [
        pytest.param(
            jnp.asarray([[1e-12, 5e-13], [0.0, 1e-12]], dtype=jnp.float64),
            jnp.asarray([[1e-12, 0.0], [0.0, 1e-12]], dtype=jnp.float64),
            id="float64-1e-12",
        ),
        pytest.param(
            jnp.asarray([[1e-6, 5e-7], [0.0, 1e-6]], dtype=jnp.float32),
            jnp.asarray([[1e-6, 0.0], [0.0, 1e-6]], dtype=jnp.float32),
            id="float32-1e-6",
        ),
    ],
)
def test_small_asymmetric_initial_inverse_hessian_fails_closed_eager_and_jit(
    cls: Any,
    asymmetric_small: Array,
    symmetric_small: Array,
) -> None:
    # Blatantly asymmetric small matrices (max|A| < 1) must fail closed in both eager & JIT
    with pytest.raises(ValueError, match="symmetric"):
        cls(initial_inverse_hessian=asymmetric_small)

    jit_validate = eqx.filter_jit(
        lambda h: cls(initial_inverse_hessian=h).initial_inverse_hessian
    )
    with pytest.raises(RuntimeError, match="symmetric"):
        jit_validate(asymmetric_small)

    # Zero matrix fails closed as non-SPD (safe_scale falls back to 1.0 without div-by-zero)
    zero_mat = jnp.zeros((2, 2), dtype=asymmetric_small.dtype)
    with pytest.raises(ValueError, match="positive definite"):
        cls(initial_inverse_hessian=zero_mat)
    with pytest.raises(RuntimeError, match="positive definite"):
        jit_validate(zero_mat)

    # Small symmetric SPD matrices are accepted identically in eager and JIT
    eager_h = cls(initial_inverse_hessian=symmetric_small).initial_inverse_hessian
    jit_h = jit_validate(symmetric_small)
    assert eager_h is not None and jit_h is not None
    assert eager_h.dtype == symmetric_small.dtype
    assert jit_h.dtype == symmetric_small.dtype
    np.testing.assert_allclose(jit_h, eager_h, atol=0.0)


@pytest.mark.parametrize(
    "dtype",
    [jnp.float64, jnp.float32],
    ids=["float64", "float32"],
)
def test_dense_quasi_newton_state_default_metrics_dtype_and_while_loop_carry(
    dtype: Any,
) -> None:
    default_state = phx.optim.DenseQuasiNewtonState(
        value=0.0,
        gradient=jnp.zeros((2,), dtype=dtype),
        inverse_hessian=jnp.eye(2, dtype=dtype),
    )
    assert default_state.value.dtype == dtype
    assert default_state.initial_optimality_norm.dtype == dtype
    assert default_state.metrics.objective.dtype == dtype
    assert default_state.metrics.optimality_norm.dtype == dtype

    # Explicit initial_optimality_norm casts cleanly to inverse_hessian.dtype
    other_dtype = jnp.float32 if dtype == jnp.float64 else jnp.float64
    cast_state = phx.optim.DenseQuasiNewtonState(
        value=1.0,
        gradient=jnp.zeros((2,), dtype=dtype),
        inverse_hessian=jnp.eye(2, dtype=dtype),
        initial_optimality_norm=jnp.asarray(2.5, dtype=other_dtype),
    )
    assert cast_state.initial_optimality_norm.dtype == dtype
    assert cast_state.initial_optimality_norm.shape == ()
    np.testing.assert_allclose(cast_state.initial_optimality_norm, 2.5, rtol=1e-6)

    # Default-constructed state is directly compatible with jax.lax.while_loop carry
    method = phx.optim.SSBroyden()
    curv = jnp.asarray([1.0, 4.0], dtype=dtype)

    def quad(x: Array) -> Array:
        return jnp.asarray(0.5, dtype=dtype) * jnp.sum(curv * x**2)

    @eqx.filter_jit
    def run_three_steps(
        x_init: Array,
        st_init: phx.optim.DenseQuasiNewtonState,
    ) -> tuple[Array, phx.optim.DenseQuasiNewtonState]:
        def cond(
            carry: tuple[Array, phx.optim.DenseQuasiNewtonState],
        ) -> Array:
            _, st = carry
            return st.iteration < jnp.asarray(3, dtype=jnp.int32)

        def body(
            carry: tuple[Array, phx.optim.DenseQuasiNewtonState],
        ) -> tuple[Array, phx.optim.DenseQuasiNewtonState]:
            x_cur, st_cur = carry
            x_next, st_next, _ = method.step(quad, x_cur, st_cur, termination=None)
            return x_next, st_next

        return jax.lax.while_loop(cond, body, (x_init, st_init))

    x0 = jnp.asarray([2.0, -3.0], dtype=dtype)
    x_final, st_final = run_three_steps(x0, default_state)
    assert int(st_final.iteration) == 3
    assert st_final.metrics.objective.dtype == dtype
    assert float(quad(x_final)) < float(quad(x0))


def test_ssbroyden_al_baali_cauchy_schwarz_violation_falls_back_to_bfgs() -> None:
    # Construct a state whose inverse_hessian H = diag(1.0, -0.5) still satisfies the
    # descent safeguard along g_0 = [-1.0, 0.0] (p = [1.0, 0.0], g_0^T p = -1.0),
    # while on f(x0, x1) = 0.75 x0^2 - x0 + 2 x0 x1 + 2 x1^2 Strong Wolfe accepts
    # alpha = 1.0 on trial 1: s = [1, 0], y = [1.5, 2.0], sy = 1.5, q = 1.0,
    # b_k = 2/3 < 1, yHy = 0.25 > 0, h_k = 1/6, so a_k = b_k * h_k = 1/9 < 1 and
    # denom = 1 - a_k = +8/9 > +guard (Cauchy-Schwarz violation).
    # With denom_ok = (denom < -guard), phi must cleanly fall back to BFGS (1.0)
    # rather than flipping sign to (1 - b_k) / denom = 3/8.
    def obj(x: Array) -> Array:
        return (
            jnp.asarray(0.75, dtype=jnp.float64) * x[0] ** 2
            - x[0]
            + jnp.asarray(2.0, dtype=jnp.float64) * x[0] * x[1]
            + jnp.asarray(2.0, dtype=jnp.float64) * x[1] ** 2
        )

    x0 = jnp.zeros((2,), dtype=jnp.float64)
    method = phx.optim.SSBroyden(
        scaling="al-baali",
        broyden_phi="al-baali",
        first_step_scale=False,
    )
    base_state = method.prepare_state(obj, x0)
    indef_state = eqx.tree_at(
        lambda st: st.inverse_hessian,
        base_state,
        jnp.asarray([[1.0, 0.0], [0.0, -0.5]], dtype=jnp.float64),
    )
    _, next_state, _ = method.step(obj, x0, indef_state, termination=None)
    assert bool(next_state.metrics.accepted)
    assert int(next_state.hessian_resets) == 0
    assert int(next_state.curvature_skips) == 0
    np.testing.assert_allclose(next_state.metrics.accepted_step_size, 1.0, atol=1e-15)
    np.testing.assert_allclose(next_state.broyden_phi, 1.0, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize(
    "method",
    [phx.optim.SSBroyden(), phx.optim.BFGS()],
    ids=["ssbroyden", "bfgs"],
)
def test_implicit_minimize_with_ssbroyden_and_bfgs(
    method: phx.optim.AbstractScalarIterativeMethod,
) -> None:
    # Minimize 0.5 * (x - A @ theta)^T Q (x - A @ theta) => x*(theta) = A @ theta,
    # so dx*/dtheta = A exactly!
    q_mat = _rotated_spd_matrix(
        jnp.asarray([1.0, 5.0, 20.0], dtype=jnp.float64),
        seed=89,
    )
    a_mat = jnp.asarray(
        [[1.5, -0.4], [0.25, 2.0], [-0.75, 0.6]],
        dtype=jnp.float64,
    )
    termination = _termination(steps=80, tolerance=1e-11)

    def objective(x: Array, theta: Array) -> Array:
        delta = x - (a_mat @ theta)
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.vdot(delta, q_mat @ delta).real

    def solve_for(theta: Array) -> Array:
        return phx.optim.implicit_minimize(
            objective,
            jnp.zeros((3,), dtype=jnp.float64),
            method=method,
            termination=termination,
            args=theta,
        )

    theta_val = jnp.asarray([0.8, -1.3], dtype=jnp.float64)
    x_star = solve_for(theta_val)
    jac = jax.jacrev(solve_for)(theta_val)
    np.testing.assert_allclose(x_star, a_mat @ theta_val, atol=1e-9)
    np.testing.assert_allclose(jac, a_mat, rtol=1e-7, atol=1e-8)
