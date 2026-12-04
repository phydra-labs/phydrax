#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

from phydrax import config as pxconfig
from phydrax._strict import StrictModule
from phydrax.finance.core import (
    AssetReference,
    Currency,
    CurrencyAmount,
    FinanceEvidenceBinding,
    FinancialIdentifier,
    PhysicalLaw,
)
from phydrax.finance.econometrics._representation import (
    CrossSectionalRankTransform,
    DifferentiableTreeAdapter,
    fit_differentiable_tree,
    IrregularSSMForecastAdapter,
    StreamingSignatureEncoder,
)
from phydrax.finance.portfolio import (
    BlackLittermanObjective,
    CashBalance,
    compile_portfolio_problem,
    CVaRObjective,
    EVaRObjective,
    ForecastLaw,
    KLDivergenceRobustObjective,
    LedgerTrade,
    MeanVarianceObjective,
    PortfolioConstraints,
    PortfolioLedger,
    PortfolioProblem,
    PortfolioReplayMarket,
    PortfolioScaling,
    PowerImpactTerm,
    replay_self_financing,
    ReplayCostInputs,
    ScenarioTree,
    solve_portfolio_problem,
    SpectralRiskObjective,
    TrackingErrorObjective,
    WassersteinDROObjective,
)
from phydrax.finance.portfolio._combinatorial import (
    CapacitatedAllocationSpec,
    CardinalitySelectionSpec,
    CombinatorialDiffMode,
    differentiable_capacitated_allocation,
    differentiable_cardinality_selection,
    differentiable_rebalance_flow,
    PerturbedOnlyDiffMode,
    RebalanceFlowSpec,
    solve_capacitated_allocation,
    solve_cardinality_selection,
    solve_rebalance_flow,
)
from phydrax.finance.portfolio._differentiable import (
    differentiable_portfolio_weights,
    DifferentiablePortfolioLayer,
    prepare_differentiable_portfolio,
)
from phydrax.linalg import (
    FailurePolicy,
    JacobianLinearOperator,
    StabilityLowerBound,
)
from phydrax.linalg.svd import (
    DenseSVD as SVDDense,
    SVDResourcePolicy,
    SVDSolvePolicy,
)
from phydrax.ml.tree import TreeEnsemble
from phydrax.optim import (
    ClarabelInteriorPoint,
    ConicActiveSetEvidence,
    ConicSensitivityStatus,
    ConvexSolvePolicy,
    ConvexTermination,
    NativeHomogeneousConic,
)
from phydrax.sparse import EdgeRelation, RowRelation


pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))


_DYNAMIC_ERRORS = (
    ValueError,
    RuntimeError,
    eqx.EquinoxRuntimeError,
    jax.errors.JaxRuntimeError,
)


def _evidence() -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(("data",), ("model",), ("numerics",), ("use",))


def _law(law_id: str = "synthetic-quant-law") -> PhysicalLaw:
    return PhysicalLaw(law_id, "synthetic", "assets", "decision")


def _clarabel_policy(*, tolerance: float = 1e-10, steps: int = 400) -> ConvexSolvePolicy:
    return ConvexSolvePolicy(
        ClarabelInteriorPoint(presolve=False),
        termination=ConvexTermination(
            absolute=tolerance,
            relative=tolerance,
            maximum_steps=steps,
        ),
        failure=FailurePolicy("status"),
    )


def _native_conic_policy(
    *, tolerance: float = 1e-10, steps: int = 200
) -> ConvexSolvePolicy:
    return ConvexSolvePolicy(
        NativeHomogeneousConic(newton="factorized"),
        termination=ConvexTermination(
            absolute=tolerance,
            relative=tolerance,
            maximum_steps=steps,
        ),
        failure=FailurePolicy("status"),
    )


def _central_fd(
    fn: Callable[[Array], Array], x: Array, /, *, eps: float = 1e-6
) -> np.ndarray:
    x_np = np.asarray(x, dtype=np.float64)
    flat = x_np.reshape(-1)
    grad = np.zeros_like(flat)
    for idx in range(flat.size):
        plus = flat.copy()
        minus = flat.copy()
        plus[idx] += eps
        minus[idx] -= eps
        f_plus = float(np.asarray(fn(jnp.asarray(plus.reshape(x_np.shape)))))
        f_minus = float(np.asarray(fn(jnp.asarray(minus.reshape(x_np.shape)))))
        grad[idx] = (f_plus - f_minus) / (2.0 * eps)
    return grad.reshape(x_np.shape)


def _scenario_forecast() -> ForecastLaw:
    returns = np.asarray(
        (
            (0.08, 0.04, 0.01, -0.02),
            (0.03, 0.05, 0.02, 0.01),
            (-0.06, -0.02, 0.03, 0.04),
            (0.11, 0.07, -0.01, -0.03),
            (-0.04, 0.01, 0.02, 0.02),
            (0.05, -0.03, 0.04, 0.01),
        ),
        dtype=np.float64,
    )
    probs = np.asarray((0.2, 0.15, 0.15, 0.2, 0.15, 0.15), dtype=np.float64)
    mean = probs @ returns
    centered = returns - mean[None, :]
    cov = (centered * probs[:, None]).T @ centered + 1e-3 * np.eye(4, dtype=np.float64)
    return ForecastLaw(
        ("a0", "a1", "a2", "a3"),
        jnp.asarray(mean),
        jnp.asarray(cov),
        law=_law("scenario-law"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        scenario_returns=jnp.asarray(returns),
        scenario_probabilities=jnp.asarray(probs),
    )


# ---------------------------------------------------------------------------
# 1. Exact Implicit VJP & JVP vs. Central Finite Differences (QP + Conic)
# ---------------------------------------------------------------------------


def test_qp_implicit_vjp_jvp_and_finite_differences_with_active_bounds() -> None:
    expected = jnp.asarray([0.24, 0.13, 0.09, 0.06, -0.08], dtype=jnp.float64)
    cov = jnp.asarray(
        [
            [0.050, 0.010, 0.004, 0.002, 0.001],
            [0.010, 0.045, 0.008, 0.003, 0.002],
            [0.004, 0.008, 0.040, 0.006, 0.001],
            [0.002, 0.003, 0.006, 0.035, 0.004],
            [0.001, 0.002, 0.001, 0.004, 0.050],
        ],
        dtype=jnp.float64,
    )
    forecast = ForecastLaw(
        ("a0", "a1", "a2", "a3", "a4"),
        expected,
        cov,
        law=_law("qp-implicit"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    scaling = PortfolioScaling(
        jnp.asarray([0.8, 1.2, 1.0, 0.9, 1.1], dtype=jnp.float64),
        objective_scale=1.5,
        constraint_scale=2.0,
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(2.0, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(5, dtype=jnp.float64),
            upper_weights=jnp.full((5,), 0.45, dtype=jnp.float64),
            budget=1.0,
        ),
        problem_id="qp-active-bounds",
        decision_time_ns=2,
        scaling=scaling,
    )
    layer = prepare_differentiable_portfolio(problem, mode="qp_implicit")
    assert isinstance(layer, DifferentiablePortfolioLayer)
    assert layer.mode == "qp_implicit"
    assert layer.lowering == "dense"

    # Forward weights match solve_portfolio_problem and hit both upper and lower bounds.
    weights = differentiable_portfolio_weights(layer, expected)
    ref_solved = solve_portfolio_problem(
        compile_portfolio_problem(problem), policy=layer.solve_policy
    )
    np.testing.assert_allclose(weights, ref_solved.decision.weights, atol=1e-9)
    assert float(jnp.sum(weights)) == pytest.approx(1.0, abs=1e-7)
    assert float(weights[0]) == pytest.approx(0.45, abs=1e-6)
    assert float(weights[4]) == pytest.approx(0.0, abs=1e-6)
    assert bool(jnp.all((weights[1:4] > 0.02) & (weights[1:4] < 0.43)))

    target_weights = jnp.asarray([0.30, 0.25, 0.20, 0.15, 0.10], dtype=jnp.float64)
    realized_returns = jnp.asarray([0.05, 0.12, 0.07, -0.02, 0.04], dtype=jnp.float64)

    def decision_loss(mu: Array) -> Array:
        w = layer(mu)
        return 0.5 * jnp.sum((w - target_weights) ** 2) - jnp.dot(realized_returns, w)

    grad_eager = jax.grad(decision_loss)(expected)
    grad_jitted = jax.jit(jax.grad(decision_loss))(expected)
    fd_grad = _central_fd(decision_loss, expected, eps=1e-6)
    np.testing.assert_allclose(grad_jitted, grad_eager, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad_eager, fd_grad, rtol=1e-6, atol=1e-6)
    # Active box-bound assets have zero local weight sensitivity.
    assert abs(float(grad_eager[0])) < 1e-7
    assert abs(float(grad_eager[4])) < 1e-7
    assert float(jnp.linalg.norm(grad_eager[1:4])) > 1e-2

    # Native jax.jvp vs jax.vjp adjoint identity <v, J u> == <J^T v, u>.
    u = jnp.asarray([0.3, -0.7, 0.5, -0.4, 0.2], dtype=jnp.float64)
    v = jnp.asarray([-0.6, 0.8, -0.3, 0.9, 0.1], dtype=jnp.float64)
    primal_jvp, jvp_out = jax.jvp(layer, (expected,), (u,))
    primal_vjp, vjp_fn = jax.vjp(layer, expected)
    (vjp_out,) = vjp_fn(v)
    np.testing.assert_allclose(primal_jvp, weights, atol=1e-10)
    np.testing.assert_allclose(primal_vjp, weights, atol=1e-10)
    lhs = float(jnp.vdot(v, jvp_out))
    rhs = float(jnp.vdot(vjp_out, u))
    assert abs(lhs - rhs) < 1e-10

    # evaluate_with_sensitivity agrees with native jax.jvp / jax.vjp.
    eval_res = layer.evaluate_with_sensitivity(expected, cotangent=v, tangent=u)
    assert eval_res.active_set is None
    assert bool(eval_res.valid)
    assert bool(eval_res.sensitivity_available)
    assert float(eval_res.kkt_residual) < 1e-7
    assert eval_res.primal_vjp_expected_returns is not None
    assert eval_res.primal_jvp_weights is not None
    np.testing.assert_allclose(eval_res.primal_vjp_expected_returns, vjp_out, atol=1e-9)
    np.testing.assert_allclose(eval_res.primal_jvp_weights, jvp_out, atol=1e-9)

    # Dynamic covariance gradient matches central finite differences.
    def cov_loss(sigma: Array) -> Array:
        w = layer(expected, covariance=sigma)
        return jnp.dot(v, w)

    grad_cov = jax.jit(jax.grad(cov_loss))(cov)
    fd_cov = _central_fd(cov_loss, cov, eps=1e-6)
    np.testing.assert_allclose(grad_cov, fd_cov, rtol=1e-5, atol=1e-6)

    # Dynamic current_weights gradient with an active turnover limit and strict trades.
    curr0 = jnp.asarray([0.10, 0.10, 0.80], dtype=jnp.float64)
    turnover_forecast = ForecastLaw(
        ("t0", "t1", "t2"),
        jnp.asarray([0.24, 0.18, -0.05], dtype=jnp.float64),
        jnp.diag(jnp.asarray([0.05, 0.04, 0.06], dtype=jnp.float64)),
        law=_law("qp-turnover-law"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    turnover_problem = PortfolioProblem(
        turnover_forecast,
        MeanVarianceObjective(2.0, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(3, dtype=jnp.float64),
            upper_weights=jnp.full((3,), 0.85, dtype=jnp.float64),
            turnover_limit=0.70,
        ),
        problem_id="qp-turnover",
        decision_time_ns=2,
        current_weights=curr0,
    )
    turnover_layer = prepare_differentiable_portfolio(
        turnover_problem, mode="qp_implicit"
    )
    v_turn = jnp.asarray([0.7, -0.4, 0.3], dtype=jnp.float64)

    def turnover_loss(ref_w: Array) -> Array:
        return jnp.dot(
            v_turn,
            turnover_layer(turnover_forecast.expected_returns, current_weights=ref_w),
        )

    grad_curr = jax.jit(jax.grad(turnover_loss))(curr0)
    fd_curr = _central_fd(turnover_loss, curr0, eps=1e-6)
    np.testing.assert_allclose(grad_curr, fd_curr, rtol=1e-5, atol=1e-6)
    assert float(jnp.linalg.norm(grad_curr)) > 1e-2


def test_conic_wasserstein_dro_dense_and_sparse_matrix_free_sensitivities() -> None:
    pytest.importorskip("clarabel")
    forecast = _scenario_forecast()
    problem = PortfolioProblem(
        forecast,
        WassersteinDROObjective(0.08, metric="l2", risk_weight=1.0, return_weight=0.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(4, dtype=jnp.float64),
            upper_weights=jnp.full((4,), 0.60, dtype=jnp.float64),
        ),
        problem_id="dro-soc-diff",
        decision_time_ns=2,
    )
    policy = _clarabel_policy(tolerance=1e-10, steps=400)
    layer_dense = prepare_differentiable_portfolio(
        problem, mode="conic_dense", solve_policy=policy, lowering="dense"
    )
    layer_mf = prepare_differentiable_portfolio(
        problem, mode="conic_matrix_free", solve_policy=policy, lowering="sparse"
    )
    assert layer_dense.mode == "conic_dense"
    assert layer_mf.mode == "conic_matrix_free"
    assert layer_mf.lowering == "sparse"

    mu0 = layer_dense.base_expected_returns
    target = jnp.asarray([0.25, 0.35, 0.25, 0.15], dtype=jnp.float64)
    u = jnp.asarray([0.4, -0.3, 0.2, -0.5], dtype=jnp.float64)
    v = jnp.asarray([0.7, -0.4, 0.3, -0.2], dtype=jnp.float64)

    res_dense = layer_dense.evaluate_with_sensitivity(mu0, cotangent=v, tangent=u)
    res_mf = layer_mf.evaluate_with_sensitivity(mu0, cotangent=v, tangent=u)

    for label, res in (("dense", res_dense), ("matrix-free", res_mf)):
        assert bool(res.valid), f"{label} forward failed"
        assert bool(res.sensitivity_available), f"{label} sensitivity unavailable"
        assert res.sensitivity_status is not None
        assert int(res.sensitivity_status) == int(
            ConicSensitivityStatus.REGULAR_FIXED_ACTIVE
        )
        assert isinstance(res.active_set, ConicActiveSetEvidence)
        assert float(res.active_set.strict_complementarity_margin) > 1e-4
        assert res.primal_jvp_weights is not None
        assert res.primal_vjp_expected_returns is not None
        lhs = float(jnp.vdot(v, res.primal_jvp_weights))
        rhs = float(jnp.vdot(res.primal_vjp_expected_returns, u))
        assert abs(lhs - rhs) < 1e-8

    np.testing.assert_allclose(res_dense.weights, res_mf.weights, atol=1e-8)
    assert res_dense.primal_vjp_expected_returns is not None
    assert res_mf.primal_vjp_expected_returns is not None
    np.testing.assert_allclose(
        res_dense.primal_vjp_expected_returns,
        res_mf.primal_vjp_expected_returns,
        atol=1e-8,
    )

    def loss_dense(mu: Array) -> Array:
        w = layer_dense(mu)
        return 0.5 * jnp.sum((w - target) ** 2)

    def loss_mf(mu: Array) -> Array:
        w = layer_mf(mu)
        return 0.5 * jnp.sum((w - target) ** 2)

    grad_dense = jax.grad(loss_dense)(mu0)
    grad_mf = jax.grad(loss_mf)(mu0)
    fd_grad = _central_fd(loss_dense, mu0, eps=1e-4)

    np.testing.assert_allclose(grad_dense, grad_mf, atol=1e-8)
    np.testing.assert_allclose(grad_dense, fd_grad, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(grad_mf, fd_grad, rtol=1e-4, atol=1e-5)


def test_conic_power_impact_dense_sensitivity_matches_fd_and_analytic() -> None:
    pytest.importorskip("clarabel")
    expected = jnp.asarray([0.14, 0.02], dtype=jnp.float64)
    cov = jnp.asarray([[0.05, 0.01], [0.01, 0.04]], dtype=jnp.float64)
    current = jnp.asarray([0.35, 0.65], dtype=jnp.float64)
    coeffs = jnp.asarray([0.25, 0.30], dtype=jnp.float64)
    exponent = 1.5
    risk_aversion = 2.0

    forecast = ForecastLaw(
        ("a0", "a1"),
        expected,
        cov,
        law=_law("power-impact-law"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(risk_aversion, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(2, dtype=jnp.float64),
            upper_weights=jnp.ones(2, dtype=jnp.float64),
        ),
        problem_id="power-impact-diff",
        decision_time_ns=2,
        current_weights=current,
        impact_term=PowerImpactTerm(coeffs, exponent=exponent),
    )
    policy = _clarabel_policy(tolerance=1e-10, steps=400)
    layer = prepare_differentiable_portfolio(
        problem, mode="conic_dense", solve_policy=policy, lowering="dense"
    )

    u = jnp.asarray([1.0, -0.5], dtype=jnp.float64)
    v = jnp.asarray([0.8, -0.2], dtype=jnp.float64)
    res = layer.evaluate_with_sensitivity(expected, cotangent=v, tangent=u)
    assert bool(res.valid)
    assert bool(res.sensitivity_available)
    assert isinstance(res.active_set, ConicActiveSetEvidence)
    assert res.sensitivity_status is not None
    assert int(res.sensitivity_status) == int(ConicSensitivityStatus.REGULAR_FIXED_ACTIVE)
    assert res.primal_jvp_weights is not None
    assert res.primal_vjp_expected_returns is not None

    # Independent closed-form KKT second-derivative check:
    # f(d) = gamma * (w^T cov w) - mu^T w + (c0 + c1) * d^p with w = [w0 + d, w1 - d].
    d_star = float(res.weights[0] - current[0])
    assert d_star > 1e-3
    q_eff = float(cov[0, 0] - 2.0 * cov[0, 1] + cov[1, 1])
    f_dd = 2.0 * risk_aversion * q_eff + float(jnp.sum(coeffs)) * exponent * (
        exponent - 1.0
    ) * (d_star ** (exponent - 2.0))
    expected_dw0 = float(u[0] - u[1]) / f_dd
    assert float(res.primal_jvp_weights[0]) == pytest.approx(expected_dw0, rel=1e-4)
    assert float(res.primal_jvp_weights[1]) == pytest.approx(-expected_dw0, rel=1e-4)

    # Adjoint identity <v, J u> == <J^T v, u>.
    lhs = float(jnp.vdot(v, res.primal_jvp_weights))
    rhs = float(jnp.vdot(res.primal_vjp_expected_returns, u))
    assert abs(lhs - rhs) < 1e-10

    # Custom VJP gradient w.r.t. expected_returns AND current_weights vs central FD.
    def loss_mu(mu: Array) -> Array:
        return jnp.dot(v, layer(mu))

    grad_mu = jax.grad(loss_mu)(expected)
    fd_mu = _central_fd(loss_mu, expected, eps=5e-4)
    np.testing.assert_allclose(grad_mu, res.primal_vjp_expected_returns, atol=1e-10)
    np.testing.assert_allclose(grad_mu, fd_mu, rtol=5e-4, atol=5e-5)

    def loss_curr(curr_w: Array) -> Array:
        return jnp.dot(v, layer(expected, current_weights=curr_w))

    grad_curr = jax.grad(loss_curr)(current)
    fd_curr = _central_fd(loss_curr, current, eps=5e-4)
    np.testing.assert_allclose(grad_curr, fd_curr, rtol=5e-4, atol=5e-5)

    # PowerImpactTerm also differentiates natively in mode='conic_matrix_free'.
    layer_mf = prepare_differentiable_portfolio(
        problem, mode="conic_matrix_free", solve_policy=policy, lowering="sparse"
    )
    assert layer_mf.svd_policy is None
    res_mf = layer_mf.evaluate_with_sensitivity(expected, cotangent=v, tangent=u)
    assert bool(res_mf.valid)
    assert bool(res_mf.sensitivity_available)
    assert res_mf.primal_jvp_weights is not None
    assert res_mf.primal_vjp_expected_returns is not None
    np.testing.assert_allclose(
        res_mf.primal_jvp_weights, res.primal_jvp_weights, atol=1e-7
    )
    np.testing.assert_allclose(
        res_mf.primal_vjp_expected_returns, res.primal_vjp_expected_returns, atol=1e-7
    )


def test_conic_matrix_free_sparse_factor_portfolio_native_solver() -> None:
    rng = np.random.default_rng(42)
    n_assets, n_factors = 6, 2
    loadings = rng.normal(0.0, 0.3, size=(n_assets, n_factors))
    factor_cov = np.asarray([[0.05, 0.01], [0.01, 0.04]], dtype=np.float64)
    idio = np.asarray([0.02, 0.025, 0.018, 0.022, 0.03, 0.024], dtype=np.float64)
    expected = np.asarray([0.15, 0.11, 0.08, 0.06, 0.04, -0.04], dtype=np.float64)
    sector = np.asarray(
        [[1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    forecast = ForecastLaw(
        tuple(f"asset:{i}" for i in range(n_assets)),
        jnp.asarray(expected),
        law=_law("sparse-factor-mf"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        factor_loadings=jnp.asarray(loadings),
        factor_covariance=jnp.asarray(factor_cov),
        idiosyncratic_variance=jnp.asarray(idio),
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(2.0, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(n_assets, dtype=jnp.float64),
            upper_weights=jnp.full((n_assets,), 0.45, dtype=jnp.float64),
            linear_matrix=jnp.asarray(sector),
            linear_lower=jnp.asarray([0.30, 0.15], dtype=jnp.float64),
            linear_upper=jnp.asarray([0.75, 0.70], dtype=jnp.float64),
        ),
        problem_id="sparse-factor-mf",
        decision_time_ns=2,
    )
    layer = prepare_differentiable_portfolio(
        problem,
        mode="conic_matrix_free",
        lowering="sparse",
        solve_policy=_native_conic_policy(tolerance=1e-10, steps=200),
    )
    mu0 = jnp.asarray(expected)
    u = jnp.asarray([0.2, -0.3, 0.4, -0.1, 0.5, -0.2], dtype=jnp.float64)
    v = jnp.asarray([0.5, 0.2, -0.4, 0.3, -0.6, 0.1], dtype=jnp.float64)
    res = layer.evaluate_with_sensitivity(mu0, cotangent=v, tangent=u)
    assert bool(res.valid)
    assert bool(res.sensitivity_available)
    assert isinstance(res.active_set, ConicActiveSetEvidence)
    assert res.primal_jvp_weights is not None
    assert res.primal_vjp_expected_returns is not None
    assert (
        abs(
            float(jnp.vdot(v, res.primal_jvp_weights))
            - float(jnp.vdot(res.primal_vjp_expected_returns, u))
        )
        < 1e-8
    )

    def loss(mu: Array) -> Array:
        return jnp.dot(v, layer(mu))

    grad_ad = jax.grad(loss)(mu0)
    fd_grad = _central_fd(loss, mu0, eps=1e-4)
    np.testing.assert_allclose(grad_ad, fd_grad, rtol=1e-4, atol=1e-5)


def test_fail_closed_active_set_degeneracy_crossing_and_refusals() -> None:
    # 2-asset quadratic portfolio: min 1/2 (w0^2 + w1^2) - mu^T w, w0 + w1 = 1, w >= 0.
    # At mu = (1.0, 0.0): unconstrained w = (1.0, 0.0) hits w1 = 0 with zero multiplier
    # (weak complementarity -> AMBIGUOUS_ACTIVE_SET)!
    forecast = ForecastLaw(
        ("a0", "a1"),
        jnp.asarray([0.5, 0.2], dtype=jnp.float64),
        jnp.eye(2, dtype=jnp.float64),
        law=_law("fail-closed-law"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(0.5, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(2, dtype=jnp.float64),
            upper_weights=jnp.ones(2, dtype=jnp.float64),
        ),
        problem_id="fail-closed-conic",
        decision_time_ns=2,
    )
    policy = _native_conic_policy(tolerance=1e-10, steps=200)
    layer_status = prepare_differentiable_portfolio(
        problem, mode="conic_dense", solve_policy=policy, failure_mode="status"
    )
    layer_error = prepare_differentiable_portfolio(
        problem, mode="conic_dense", solve_policy=policy, failure_mode="error"
    )
    # 1. Ambiguous boundary (w0=1, w1=0 with slack=0, dual=0 at mu=(1.0, 0.0)).
    mu_ambig = jnp.asarray([1.0, 0.0], dtype=jnp.float64)
    cot = jnp.asarray([1.0, -0.5], dtype=jnp.float64)
    ambig_res = layer_status.evaluate_with_sensitivity(mu_ambig, cotangent=cot)
    assert bool(ambig_res.valid)
    assert not bool(ambig_res.sensitivity_available)
    assert ambig_res.sensitivity_status is not None
    assert int(ambig_res.sensitivity_status) == int(
        ConicSensitivityStatus.AMBIGUOUS_ACTIVE_SET
    )
    assert ambig_res.primal_vjp_expected_returns is not None
    assert bool(jnp.all(jnp.isnan(ambig_res.primal_vjp_expected_returns)))

    with pytest.raises(_DYNAMIC_ERRORS):
        jax.block_until_ready(layer_error.vjp(mu_ambig, cot)[1])

    # 2. Active-set crossing detected via fixed_active_set.
    mu_interior = jnp.asarray([0.4, 0.2], dtype=jnp.float64)
    mu_corner = jnp.asarray([2.0, 0.0], dtype=jnp.float64)
    ref_evidence = layer_status.sensitivity_evidence(mu_interior)
    assert isinstance(ref_evidence, ConicActiveSetEvidence)
    crossed_res = layer_status.evaluate_with_sensitivity(
        mu_corner, cotangent=cot, fixed_active_set=ref_evidence
    )
    assert not bool(crossed_res.sensitivity_available)
    assert crossed_res.sensitivity_status is not None
    assert int(crossed_res.sensitivity_status) == int(
        ConicSensitivityStatus.ACTIVE_SET_CHANGED
    )
    assert crossed_res.primal_vjp_expected_returns is not None
    assert bool(jnp.all(jnp.isnan(crossed_res.primal_vjp_expected_returns)))

    # 2b. Linearly dependent active constraints (LICQ violation) -> SINGULAR_KKT.
    sector_licq = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    licq_problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(0.5, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(2, dtype=jnp.float64),
            upper_weights=jnp.ones(2, dtype=jnp.float64),
            linear_matrix=sector_licq,
            linear_lower=jnp.asarray([0.0, 0.3], dtype=jnp.float64),
            linear_upper=jnp.asarray([0.7, 1.0], dtype=jnp.float64),
        ),
        problem_id="licq-violation-conic",
        decision_time_ns=2,
    )
    licq_layer = prepare_differentiable_portfolio(
        licq_problem,
        mode="conic_matrix_free",
        lowering="sparse",
        solve_policy=policy,
        failure_mode="status",
    )
    licq_res = licq_layer.evaluate_with_sensitivity(
        jnp.asarray([2.0, 0.0], dtype=jnp.float64), cotangent=cot
    )
    assert bool(licq_res.valid)
    assert not bool(licq_res.sensitivity_available)
    assert licq_res.sensitivity_status is not None
    assert int(licq_res.sensitivity_status) == int(ConicSensitivityStatus.SINGULAR_KKT)
    assert licq_res.primal_vjp_expected_returns is not None
    assert bool(jnp.all(jnp.isnan(licq_res.primal_vjp_expected_returns)))

    # 3. Structural and runtime refusals.
    with pytest.raises(ValueError, match="mode"):
        prepare_differentiable_portfolio(
            problem,
            mode="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="lowering"):
        prepare_differentiable_portfolio(
            problem,
            mode="qp_implicit",
            lowering="sparse",
        )
    with pytest.raises(ValueError, match="lowering"):
        prepare_differentiable_portfolio(
            problem,
            mode="conic_dense",
            lowering="sparse",
        )
    with pytest.raises(ValueError, match="shape"):
        layer_status(jnp.asarray([0.1, 0.2, 0.3], dtype=jnp.float64))
    with pytest.raises(ValueError, match="jax.jit"):
        jax.jit(lambda m: layer_status(m))(mu_interior)

    mip_problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(0.5, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(2, dtype=jnp.float64),
            upper_weights=jnp.ones(2, dtype=jnp.float64),
            maximum_cardinality=1,
        ),
        problem_id="mip-refusal",
        decision_time_ns=2,
    )
    with pytest.raises(ValueError, match="MIP"):
        prepare_differentiable_portfolio(mip_problem)

    bl_problem = PortfolioProblem(
        forecast,
        BlackLittermanObjective(
            jnp.asarray([0.05, 0.03], dtype=jnp.float64),
            jnp.asarray([[1.0, -1.0]], dtype=jnp.float64),
            jnp.asarray([0.02], dtype=jnp.float64),
            jnp.asarray([[0.01]], dtype=jnp.float64),
        ),
        PortfolioConstraints(),
        problem_id="bl-refusal",
        decision_time_ns=2,
    )
    with pytest.raises(ValueError, match="BlackLittermanObjective"):
        prepare_differentiable_portfolio(bl_problem)

    tree = ScenarioTree(jnp.asarray([[0, 1], [0, 2]], dtype=jnp.int32))
    tree_forecast = ForecastLaw(
        ("a0", "a1"),
        jnp.zeros(2, dtype=jnp.float64),
        jnp.eye(2, dtype=jnp.float64),
        law=_law("tree-refusal"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        scenario_returns=jnp.asarray(
            [[[0.05, 0.01], [0.02, -0.01]], [[-0.02, 0.03], [0.01, 0.04]]],
            dtype=jnp.float64,
        ),
        scenario_probabilities=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
    )
    tree_problem = PortfolioProblem(
        tree_forecast,
        MeanVarianceObjective(1.0, return_weight=1.0),
        PortfolioConstraints(scenario_tree=tree),
        problem_id="tree-refusal",
        decision_time_ns=2,
    )
    with pytest.raises(ValueError, match="scenario tree"):
        prepare_differentiable_portfolio(tree_problem)


# ---------------------------------------------------------------------------
# 2. End-to-End Decision-Focused Training Loop (Representation -> Layer -> Replay)
# ---------------------------------------------------------------------------


def _build_8_asset_replay_market(
    n_assets: int,
    n_periods: int,
    realized_period_returns: np.ndarray,
) -> tuple[
    PortfolioLedger,
    PortfolioReplayMarket,
    PortfolioProblem,
    ReplayCostInputs,
    float,
]:
    usd = Currency("USD", 2)
    assets = tuple(
        AssetReference(FinancialIdentifier("asset", f"s{i}"), "equity", usd, "SYN")
        for i in range(n_assets)
    )
    zero_usd = CurrencyAmount(usd, 0)
    initial_nav = 100_000.0
    prices = np.empty((n_periods + 1, n_assets), dtype=np.float64)
    prices[0] = 100.0
    for step in range(n_periods):
        prices[step + 1] = prices[step] * (1.0 + realized_period_returns[step])

    # Template trades at t=0; quantities are rebound differentiably via eqx.tree_at.
    init_qty = (initial_nav / n_assets) / 100.0
    trades = tuple(
        LedgerTrade(
            f"t0-alloc-{i:02d}",
            "main",
            assets[i],
            init_qty,
            CurrencyAmount(usd, -int(round(init_qty * 100.0 * 100))),
            zero_usd,
            zero_usd,
            execution_index=0,
            settlement_index=0,
        )
        for i in range(n_assets)
    )
    ledger = PortfolioLedger(
        "decision-focused-ledger",
        usd,
        initial_cash=(CashBalance("main", CurrencyAmount(usd, int(initial_nav * 100))),),
        trades=trades,
    )
    rng = np.random.default_rng(7)
    factor = rng.normal(0.0, 0.12, size=(n_assets, 2))
    cov = factor @ factor.T + np.diag(np.full((n_assets,), 0.04, dtype=np.float64))
    forecast = ForecastLaw(
        tuple(asset.asset_id for asset in assets),
        jnp.zeros((n_assets,), dtype=jnp.float64),
        jnp.asarray(cov),
        law=_law("decision-focused-8"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(2.0, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros((n_assets,), dtype=jnp.float64),
            upper_weights=jnp.full((n_assets,), 0.35, dtype=jnp.float64),
            budget=1.0,
        ),
        problem_id="decision-focused-8-asset",
        decision_time_ns=2,
    )
    market = PortfolioReplayMarket(
        assets,
        (usd,),
        jnp.asarray(prices),
        jnp.ones((n_periods + 1, 1), dtype=jnp.float64),
        jnp.full((n_periods, 1), 0.0005, dtype=jnp.float64),
        jnp.full((n_periods, 1), 0.0010, dtype=jnp.float64),
        jnp.full((n_periods, n_assets), 0.0020, dtype=jnp.float64),
        jnp.full((n_periods + 1, n_assets), 0.0008, dtype=jnp.float64),
        base_currency=usd,
    )
    costs = ReplayCostInputs(
        jnp.zeros((n_assets,), dtype=jnp.float64),
        jnp.zeros((n_assets,), dtype=jnp.float64),
    )
    return ledger, market, problem, costs, initial_nav


def test_end_to_end_decision_focused_quant_loop_with_replay_self_financing() -> None:
    n_assets = 8
    n_obs = 10
    n_periods = 4
    rng = np.random.default_rng(101)

    # Synthetic irregular per-asset observation streams where assets 0..3 have positive
    # drift signals and assets 4..7 have negative drift signals.
    true_alpha = np.asarray(
        [0.045, 0.038, 0.030, 0.022, -0.015, -0.025, -0.032, -0.040],
        dtype=np.float64,
    )
    times = np.cumsum(rng.uniform(0.3, 1.4, size=(n_assets, n_obs)), axis=1)
    increments = true_alpha[:, None, None] * 0.4 + rng.normal(
        0.0, 0.02, size=(n_assets, n_obs, 2)
    )
    obs = jnp.asarray(np.cumsum(increments, axis=1), dtype=jnp.float64)
    time_arr = jnp.asarray(times, dtype=jnp.float64)

    # Realized multi-period asset returns aligned with the synthetic latent alpha.
    realized_period_returns = true_alpha[None, :] * 0.6 + rng.normal(
        0.0, 0.006, size=(n_periods, n_assets)
    )
    ledger, market, problem, costs, initial_nav = _build_8_asset_replay_market(
        n_assets, n_periods, realized_period_returns
    )
    portfolio_layer = prepare_differentiable_portfolio(problem, mode="qp_implicit")

    # 1. Fixed causal path-signature + differentiable cross-sectional Sinkhorn rank +
    #    trainable IrregularSSMForecastAdapter + trainable linear head -> w* -> replay.
    sig_encoder = StreamingSignatureEncoder(input_dimension=2, depth=2, include_time=True)
    sig_features = sig_encoder(obs, times=time_arr)[:, -1, :]  # (8, sig_dim)
    rank_transform = CrossSectionalRankTransform(
        mode="sinkhorn", temperature=0.35, axis=0
    )
    ranked_sig = rank_transform(sig_features)  # (8, sig_dim)

    ssm = IrregularSSMForecastAdapter(
        in_channels=2,
        out_channels=4,
        state_size=6,
        hidden_channels=6,
        execution="associative",
        key=jr.key(11),
    )
    head_dim = ranked_sig.shape[-1] + 4
    init_weight = jnp.zeros((head_dim,), dtype=jnp.float64)
    init_bias = jnp.zeros((1,), dtype=jnp.float64)
    params: tuple[IrregularSSMForecastAdapter, Array, Array] = (
        ssm,
        init_weight,
        init_bias,
    )

    prices_t0 = market.prices[0]

    def decision_replay_loss(
        current_params: tuple[IrregularSSMForecastAdapter, Array, Array],
    ) -> Array:
        ssm_model, head_w, head_b = current_params
        ssm_seq = jax.vmap(ssm_model)(obs, time_arr)  # (8, n_obs, 4)
        ssm_last = rank_transform(ssm_seq[:, -1, :])  # (8, 4)
        features = jnp.concatenate((ranked_sig, ssm_last), axis=-1)  # (8, head_dim)
        predicted_mu = features @ head_w + head_b[0]
        weights = portfolio_layer(predicted_mu)
        trade_quantities = (
            jnp.asarray(initial_nav, dtype=jnp.float64) * weights
        ) / prices_t0
        updated_ledger = eqx.tree_at(
            lambda ldg: tuple(trade.quantity for trade in ldg.trades),
            ledger,
            tuple(trade_quantities[i] for i in range(n_assets)),
        )
        realized = replay_self_financing(updated_ledger, market, problem, costs)
        # Decision-focused loss: realized mean-variance objective minus terminal return.
        terminal_return = realized.net_asset_value[-1] / realized.net_asset_value[0] - 1.0
        return realized.realized_objective - terminal_return

    loss_and_grad = eqx.filter_jit(eqx.filter_value_and_grad(decision_replay_loss))
    initial_loss, initial_grads = loss_and_grad(params)
    grad_leaves = jax.tree.leaves(eqx.filter(initial_grads, eqx.is_array))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in grad_leaves)
    grad_norm = sum(float(jnp.linalg.norm(leaf)) for leaf in grad_leaves)
    assert grad_norm > 1e-4

    # Verify self-financing accounting invariants at baseline and after training.
    def _eval_replay(
        current_params: tuple[IrregularSSMForecastAdapter, Array, Array],
    ) -> tuple[Array, Array, Array]:
        ssm_model, head_w, head_b = current_params
        ssm_seq = jax.vmap(ssm_model)(obs, time_arr)
        ssm_last = rank_transform(ssm_seq[:, -1, :])
        features = jnp.concatenate((ranked_sig, ssm_last), axis=-1)
        weights = portfolio_layer(features @ head_w + head_b[0])
        trade_quantities = (
            jnp.asarray(initial_nav, dtype=jnp.float64) * weights
        ) / prices_t0
        updated_ledger = eqx.tree_at(
            lambda ldg: tuple(trade.quantity for trade in ldg.trades),
            ledger,
            tuple(trade_quantities[i] for i in range(n_assets)),
        )
        realized = replay_self_financing(updated_ledger, market, problem, costs)
        return realized.net_asset_value, realized.self_financing_residual, realized.valid

    base_nav, base_res, base_valid = _eval_replay(params)
    assert bool(base_valid)
    np.testing.assert_allclose(base_res, 0.0, atol=1e-9)

    lr = 0.25
    losses: list[float] = [float(initial_loss)]
    for _ in range(12):
        val, grads = loss_and_grad(params)
        losses.append(float(val))
        params = eqx.apply_updates(
            params,
            jax.tree.map(
                lambda g: -lr * g if eqx.is_inexact_array(g) else None,
                grads,
            ),
        )
    final_loss = float(decision_replay_loss(params))
    trained_nav, trained_res, trained_valid = _eval_replay(params)
    assert bool(trained_valid)
    np.testing.assert_allclose(trained_res, 0.0, atol=1e-9)
    assert final_loss < float(initial_loss) - 0.015
    assert float(trained_nav[-1]) > float(base_nav[-1]) + 1_500.0


def test_end_to_end_differentiable_tree_into_portfolio_layer() -> None:
    rng = np.random.default_rng(2026)
    n_samples, n_features = 64, 4
    x_train = rng.normal(0.0, 1.0, size=(n_samples, n_features))
    y_train = (
        1.2 * np.tanh(2.0 * x_train[:, 0])
        - 0.9 * np.tanh(2.0 * x_train[:, 1])
        + rng.normal(0.0, 0.05, size=(n_samples,))
    )
    fit_res = fit_differentiable_tree(
        jnp.asarray(x_train),
        jnp.asarray(y_train),
        key=jr.key(31),
        n_estimators=6,
        depth=2,
        iterations=250,
        learning_rate=0.8,
        tree_learning_rate=0.5,
        initial_temperature=0.8,
        final_temperature=0.15,
    )
    assert bool(fit_res.valid)
    adapter = fit_res.adapter
    assert isinstance(adapter, DifferentiableTreeAdapter)
    preds = adapter(jnp.asarray(x_train))
    mse = float(jnp.mean((preds - jnp.asarray(y_train)) ** 2))
    const_mse = float(np.var(y_train))
    assert mse < 0.1 * const_mse

    gate_probs = adapter.feature_gate_probabilities()
    assert gate_probs.shape == (n_features,)
    assert float(jnp.sum(gate_probs)) == pytest.approx(1.0, abs=1e-6)
    hard_tree = adapter.harden()
    assert isinstance(hard_tree, TreeEnsemble)
    hard_preds = hard_tree(jnp.asarray(x_train))
    assert bool(jnp.all(jnp.isfinite(hard_preds)))

    # Wire fitted DifferentiableTreeAdapter directly into DifferentiablePortfolioLayer.
    n_assets = 6
    x_assets = jnp.asarray(rng.normal(0.0, 1.0, size=(n_assets, n_features)))
    realized = jnp.asarray([0.06, 0.04, 0.02, -0.01, -0.03, -0.05], dtype=jnp.float64)
    cov = jnp.eye(n_assets, dtype=jnp.float64) * 0.05
    forecast = ForecastLaw(
        tuple(f"a{i}" for i in range(n_assets)),
        jnp.zeros((n_assets,), dtype=jnp.float64),
        cov,
        law=_law("tree-portfolio"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(2.0, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros((n_assets,), dtype=jnp.float64),
            upper_weights=jnp.full((n_assets,), 0.40, dtype=jnp.float64),
        ),
        problem_id="tree-dfl",
        decision_time_ns=2,
    )
    portfolio_layer = prepare_differentiable_portfolio(problem, mode="qp_implicit")

    def tree_decision_loss(model: DifferentiableTreeAdapter) -> Array:
        mu_hat = 0.05 * model(x_assets)
        w = portfolio_layer(mu_hat)
        return 0.5 * (w @ cov @ w) - jnp.dot(realized, w)

    loss_and_grad = eqx.filter_jit(eqx.filter_value_and_grad(tree_decision_loss))
    start_loss, grads = loss_and_grad(adapter)
    grad_arrays = jax.tree.leaves(eqx.filter(grads, eqx.is_inexact_array))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in grad_arrays)
    assert sum(float(jnp.linalg.norm(leaf)) for leaf in grad_arrays) > 1e-4

    current_adapter = adapter
    for _ in range(12):
        _, g = loss_and_grad(current_adapter)
        current_adapter = eqx.apply_updates(
            current_adapter,
            jax.tree.map(
                lambda leaf: -2.0 * leaf if eqx.is_inexact_array(leaf) else None,
                g,
            ),
        )
    end_loss = float(tree_decision_loss(current_adapter))
    assert end_loss < float(start_loss) - 1e-3


# ---------------------------------------------------------------------------
# 3. Combinatorial Selection, Allocation, Rebalancing & Representation Tests
# ---------------------------------------------------------------------------


def test_combinatorial_selection_allocation_flow_and_differentiable_layers() -> None:
    # 1. Exact cardinality selection with eligibility mask.
    scores = jnp.asarray([0.2, 0.9, 0.7, 0.4, 0.95, 0.1], dtype=jnp.float64)
    eligible = jnp.asarray([True, True, True, True, False, True], dtype=jnp.bool_)
    card_spec = CardinalitySelectionSpec(6, 2, valid=eligible)
    card_res = solve_cardinality_selection(card_spec, scores)
    assert bool(card_res.success)
    assert bool(card_res.optimality_proven)
    # Asset 4 has highest score (0.95) but is ineligible -> select assets 1 and 2.
    np.testing.assert_allclose(
        card_res.features, jnp.asarray([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]), atol=1e-12
    )
    assert float(card_res.objective) == pytest.approx(1.6, abs=1e-12)

    # Differentiable cardinality selection across blackbox, perturbed, and imle.
    target_sel = jnp.asarray([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=jnp.float64)
    diff_modes: tuple[CombinatorialDiffMode, ...] = ("blackbox", "perturbed", "imle")
    for idx, mode in enumerate(diff_modes):
        sel_key = None if mode == "blackbox" else jr.key(100 + idx)

        def sel_loss(
            s: Array,
            *,
            selected_mode: CombinatorialDiffMode = mode,
            run_key: Array | None = sel_key,
        ) -> Array:
            feat = differentiable_cardinality_selection(
                card_spec,
                s,
                diff_mode=selected_mode,
                lambda_=0.5,
                sigma=0.35,
                num_samples=16,
                imle_lambda=0.5,
                key=run_key,
            )
            return jnp.sum((feat - target_sel) ** 2)

        val, grad = jax.value_and_grad(sel_loss)(scores)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(grad)))
        assert float(jnp.linalg.norm(grad)) > 1e-3
        # Ineligible asset 4 has zero score sensitivity.
        assert abs(float(grad[4])) < 1e-12
        # Gradient points scores toward target_sel: desired (0, 3) get negative grad,
        # undesired selected (1, 2) get positive grad.
        assert float(grad[0]) < 0.0 or float(grad[3]) < 0.0
        assert float(grad[1]) > 0.0 or float(grad[2]) > 0.0

    # 2. Exact capacitated site-to-bucket allocation + perturbed/imle differentiation.
    # 4 sites, 2 buckets, each bucket must receive exactly 2 sites.
    candidates = RowRelation(
        jnp.asarray([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=jnp.int32),
        source_size=2,
    )
    cap_spec = CapacitatedAllocationSpec(
        candidates,
        lower_counts=jnp.asarray([2, 2], dtype=jnp.int32),
        upper_counts=jnp.asarray([2, 2], dtype=jnp.int32),
    )
    utilities = jnp.asarray(
        [[1.4, 0.9], [1.3, 0.8], [0.7, 1.3], [0.8, 1.2]],
        dtype=jnp.float64,
    )
    cap_res = solve_capacitated_allocation(cap_spec, utilities)
    assert bool(cap_res.success)
    expected_assign = jnp.asarray(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=jnp.float64
    )
    np.testing.assert_allclose(cap_res.features, expected_assign, atol=1e-12)
    assert float(cap_res.objective) == pytest.approx(5.2, abs=1e-10)
    target_assign = jnp.asarray(
        [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=jnp.float64
    )
    perturbed_modes: tuple[PerturbedOnlyDiffMode, ...] = ("perturbed", "imle")
    for idx, pmode in enumerate(perturbed_modes):
        cap_key = jr.key(200 + idx)

        def cap_loss(
            u: Array,
            *,
            selected_pmode: PerturbedOnlyDiffMode = pmode,
            run_key: Array = cap_key,
        ) -> Array:
            feat = differentiable_capacitated_allocation(
                cap_spec,
                u,
                key=run_key,
                diff_mode=selected_pmode,
                sigma=0.8,
                num_samples=16,
                imle_lambda=1.0,
            )
            return jnp.sum((feat - target_assign) ** 2)

        grad_u = jax.grad(cap_loss)(utilities)
        assert bool(jnp.all(jnp.isfinite(grad_u)))
        assert float(jnp.linalg.norm(grad_u)) > 1e-3
        # Gradient direction increases utility on target entries (0, 1) and (2, 0).
        assert float(grad_u[0, 1]) < 0.0 or float(grad_u[2, 0]) < 0.0
        assert float(grad_u[0, 0]) > 0.0 or float(grad_u[2, 1]) > 0.0

    # 3. Exact integral rebalance flow + differentiable flow across all modes.
    # Diamond network: 0->1->3 (cost 2.0, cap 2) vs 0->2->3 (cost 2.3, cap 2)
    # with supply 2 at node 0 and demand -2 at node 3.
    relation = EdgeRelation(
        jnp.asarray([0, 1, 0, 2], dtype=jnp.int32),
        jnp.asarray([1, 3, 2, 3], dtype=jnp.int32),
        source_size=4,
        target_size=4,
    )
    flow_spec = RebalanceFlowSpec(
        relation,
        balances=jnp.asarray([2, 0, 0, -2], dtype=jnp.int32),
        capacities=jnp.asarray([2, 2, 2, 2], dtype=jnp.int32),
    )
    edge_costs = jnp.asarray([1.0, 1.0, 1.3, 1.0], dtype=jnp.float64)
    flow_res = solve_rebalance_flow(flow_spec, edge_costs)
    assert bool(flow_res.success)
    assert bool(flow_res.optimality_proven)
    np.testing.assert_allclose(
        flow_res.features, jnp.asarray([2.0, 2.0, 0.0, 0.0]), atol=1e-12
    )
    assert float(flow_res.objective) == pytest.approx(4.0, abs=1e-10)

    target_flow = jnp.asarray([0.0, 0.0, 2.0, 2.0], dtype=jnp.float64)
    for idx, mode in enumerate(diff_modes):
        flow_key = None if mode == "blackbox" else jr.key(300 + idx)

        def flow_loss(
            c: Array,
            *,
            selected_mode: CombinatorialDiffMode = mode,
            run_key: Array | None = flow_key,
        ) -> Array:
            feat = differentiable_rebalance_flow(
                flow_spec,
                c,
                diff_mode=selected_mode,
                lambda_=0.8,
                sigma=0.6,
                num_samples=16,
                imle_lambda=0.8,
                key=run_key,
            )
            return jnp.sum((feat - target_flow) ** 2)

        grad_c = jax.grad(flow_loss)(edge_costs)
        assert bool(jnp.all(jnp.isfinite(grad_c)))
        assert float(jnp.linalg.norm(grad_c)) > 1e-3
        # Lowering cost on edges 2, 3 (positive grad -> -grad decreases cost) and raising
        # cost on edges 0, 1 (negative grad -> -grad increases cost) moves flow to target.
        assert float(grad_c[0]) < 0.0 or float(grad_c[1]) < 0.0
        assert float(grad_c[2]) > 0.0 or float(grad_c[3]) > 0.0


def test_streaming_signature_causal_invariance_and_irregular_ssm_equivalence() -> None:
    rng = np.random.default_rng(77)
    batch, seq_len, dim = 3, 12, 2
    obs = jnp.asarray(rng.normal(0.0, 0.4, size=(batch, seq_len, dim)), dtype=jnp.float64)
    times = jnp.asarray(
        np.cumsum(rng.uniform(0.1, 0.9, size=(batch, seq_len)), axis=1),
        dtype=jnp.float64,
    )

    # 1. StreamingSignatureEncoder: chunked carry & step-by-step == full sequence.
    encoder = StreamingSignatureEncoder(input_dimension=dim, depth=2, include_time=True)
    full = encoder.encode_stream(obs, times=times)
    split = 5
    chunk1 = encoder.encode_stream(obs[:, :split, :], times=times[:, :split])
    chunk2 = encoder.encode_stream(
        obs[:, split:, :],
        times=times[:, split:],
        initial_state=chunk1.final_state,
    )
    chunked_outputs = jnp.concatenate((chunk1.outputs, chunk2.outputs), axis=1)
    np.testing.assert_allclose(chunked_outputs, full.outputs, rtol=1e-12, atol=1e-12)

    # Step-by-step streaming matches full encode_stream.
    state = encoder.initial_state((batch,), dtype=jnp.float64)
    step_outputs: list[Array] = []
    for t_idx in range(seq_len):
        state, out_t = encoder.step(state, obs[:, t_idx, :], time=times[:, t_idx])
        step_outputs.append(out_t)
    np.testing.assert_allclose(
        jnp.stack(step_outputs, axis=1), full.outputs, rtol=1e-12, atol=1e-12
    )

    # Strict causality: perturbing future steps cannot alter prefix outputs.
    perturbed = obs.at[:, split:, :].add(5.0)
    perturbed_full = encoder(perturbed, times=times)
    np.testing.assert_allclose(
        perturbed_full[:, :split, :], full.outputs[:, :split, :], rtol=1e-14, atol=1e-14
    )
    sig_grad = jax.jit(jax.grad(lambda x: jnp.sum(encoder(x, times=times) ** 2)))(obs)
    assert bool(jnp.all(jnp.isfinite(sig_grad)))
    assert float(jnp.linalg.norm(sig_grad)) > 1e-3

    # 2. IrregularSSMForecastAdapter: serial (recurrent) == parallel (associative).
    ssm = IrregularSSMForecastAdapter(
        in_channels=dim,
        out_channels=3,
        state_size=8,
        hidden_channels=5,
        input_integration="zoh",
        execution="recurrent",
        training_delta_range=(0.15, 0.75),
        key=jr.key(88),
    )
    mask = jnp.ones((seq_len,), dtype=jnp.bool_).at[9:].set(False)
    reset = jnp.zeros((seq_len,), dtype=jnp.bool_).at[5].set(True)

    serial_out, serial_diag = ssm.evaluate_with_diagnostics(
        obs[0], times[0], mask=mask, reset=reset, execution="recurrent"
    )
    assoc_out, assoc_diag = ssm.evaluate_with_diagnostics(
        obs[0], times[0], mask=mask, reset=reset, execution="associative"
    )
    np.testing.assert_allclose(assoc_out, serial_out, rtol=1e-11, atol=1e-11)
    # Masked tail entries are zeroed identically.
    np.testing.assert_allclose(assoc_out[9:], 0.0, atol=1e-14)
    np.testing.assert_allclose(
        assoc_diag.extrapolated_fraction, serial_diag.extrapolated_fraction, atol=1e-12
    )

    # Gradients flow identically through both serial and associative routes.
    grad_serial = jax.jit(
        jax.grad(
            lambda x: jnp.sum(
                ssm(x, times[0], mask=mask, reset=reset, execution="recurrent") ** 2
            )
        )
    )(obs[0])
    grad_assoc = jax.jit(
        jax.grad(
            lambda x: jnp.sum(
                ssm(x, times[0], mask=mask, reset=reset, execution="associative") ** 2
            )
        )
    )(obs[0])
    assert bool(jnp.all(jnp.isfinite(grad_assoc)))
    np.testing.assert_allclose(grad_assoc, grad_serial, rtol=1e-10, atol=1e-10)


def test_differentiable_portfolio_covers_evar_kl_dro_cvar_spectral_and_tracking_error() -> (
    None
):
    pytest.importorskip("clarabel")
    forecast = _scenario_forecast()
    constraints = PortfolioConstraints(
        lower_weights=jnp.zeros(4, dtype=jnp.float64),
        upper_weights=jnp.full((4,), 0.60, dtype=jnp.float64),
    )
    policy = _clarabel_policy(tolerance=1e-10, steps=400)
    u = jnp.asarray([0.3, -0.2, 0.4, -0.1], dtype=jnp.float64)
    v = jnp.asarray([0.6, -0.3, 0.2, 0.5], dtype=jnp.float64)

    # 1. Exponential-cone objectives (EVaR & KL-DRO) in BOTH dense and matrix-free conic modes.
    for name, objective in (
        ("evar", EVaRObjective(0.30, risk_weight=1.0, return_weight=0.5)),
        ("kl-dro", KLDivergenceRobustObjective(0.35, risk_weight=1.0, return_weight=0.5)),
    ):
        problem = PortfolioProblem(
            forecast,
            objective,
            constraints,
            problem_id=f"diff-{name}",
            decision_time_ns=2,
        )
        layer_dense = prepare_differentiable_portfolio(
            problem, mode="conic_dense", lowering="dense", solve_policy=policy
        )
        layer_mf = prepare_differentiable_portfolio(
            problem, mode="conic_matrix_free", lowering="sparse", solve_policy=policy
        )
        mu0 = layer_dense.base_expected_returns
        res_dense = layer_dense.evaluate_with_sensitivity(mu0, cotangent=v, tangent=u)
        res_mf = layer_mf.evaluate_with_sensitivity(mu0, cotangent=v, tangent=u)
        for res in (res_dense, res_mf):
            assert bool(res.valid)
            assert bool(res.sensitivity_available)
            assert res.sensitivity_status is not None
            assert int(res.sensitivity_status) == int(
                ConicSensitivityStatus.REGULAR_FIXED_ACTIVE
            )
            assert res.primal_jvp_weights is not None
            assert res.primal_vjp_expected_returns is not None
            assert bool(jnp.all(jnp.isfinite(res.primal_jvp_weights)))
            assert bool(jnp.all(jnp.isfinite(res.primal_vjp_expected_returns)))
            assert (
                abs(
                    float(jnp.vdot(v, res.primal_jvp_weights))
                    - float(jnp.vdot(res.primal_vjp_expected_returns, u))
                )
                < 1e-8
            )
        assert res_dense.primal_vjp_expected_returns is not None
        assert res_mf.primal_vjp_expected_returns is not None
        np.testing.assert_allclose(
            res_dense.primal_vjp_expected_returns,
            res_mf.primal_vjp_expected_returns,
            atol=1e-7,
        )
        grad_ad = jax.grad(lambda m, lyr=layer_dense: jnp.dot(v, lyr(m)))(mu0)
        fd_grad = _central_fd(
            lambda m, lyr=layer_dense: jnp.dot(v, lyr(m)), mu0, eps=2e-4
        )
        np.testing.assert_allclose(grad_ad, fd_grad, rtol=2e-3, atol=2e-3)

    # 2. CVaR, SpectralRisk (with smooth quadratic impact and non-kink quantiles), and TrackingError.
    smooth_impact = PowerImpactTerm(jnp.full((4,), 0.1, dtype=jnp.float64), exponent=2.0)
    anchor_weights = jnp.full((4,), 0.25, dtype=jnp.float64)
    for name, objective, mode, solve_pol, curr_w, impact_term in (
        (
            "cvar",
            CVaRObjective(0.60, risk_weight=1.0, return_weight=0.5),
            "conic_dense",
            policy,
            anchor_weights,
            smooth_impact,
        ),
        (
            "spectral",
            SpectralRiskObjective(
                jnp.asarray([0.40, 0.75], dtype=jnp.float64),
                jnp.asarray([0.5, 0.5], dtype=jnp.float64),
                risk_weight=1.0,
                return_weight=0.5,
            ),
            "conic_dense",
            policy,
            anchor_weights,
            smooth_impact,
        ),
        (
            "tracking",
            TrackingErrorObjective(
                jnp.full((4,), 0.25, dtype=jnp.float64),
                tracking_aversion=2.0,
                return_weight=1.0,
            ),
            "qp_implicit",
            None,
            None,
            None,
        ),
    ):
        problem = PortfolioProblem(
            forecast,
            objective,
            constraints,
            problem_id=f"diff-{name}",
            decision_time_ns=2,
            current_weights=curr_w,
            impact_term=impact_term,
        )
        layer = prepare_differentiable_portfolio(
            problem, mode=mode, lowering="dense", solve_policy=solve_pol
        )
        mu0 = layer.base_expected_returns
        w_jvp, dw = layer.jvp(mu0, u)
        w_vjp, g_mu = layer.vjp(mu0, v)
        np.testing.assert_allclose(w_jvp, w_vjp, atol=1e-9)
        assert float(jnp.linalg.norm(g_mu)) > 1e-1
        assert abs(float(jnp.vdot(v, dw)) - float(jnp.vdot(g_mu, u))) < 1e-8
        grad_ad = jax.grad(lambda m, lyr=layer: jnp.dot(v, lyr(m)))(mu0)
        fd_grad = _central_fd(lambda m, lyr=layer: jnp.dot(v, lyr(m)), mu0, eps=1e-4)
        np.testing.assert_allclose(grad_ad, g_mu, atol=1e-8)
        np.testing.assert_allclose(grad_ad, fd_grad, rtol=2e-3, atol=3e-3)


def test_differentiable_portfolio_infeasible_qp_status_svd_unavailable_and_custom_stability() -> (
    None
):
    forecast = ForecastLaw(
        ("a0", "a1"),
        jnp.asarray([0.5, 0.2], dtype=jnp.float64),
        jnp.eye(2, dtype=jnp.float64),
        law=_law("status-audit-law"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    # 1. Infeasible conic portfolio (budget=1.0, upper_weights=[0.3, 0.3]):
    #    never silently returns bogus finite weights; returns NaN under "status" and raises under "error".
    infeasible_problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(0.5, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(2, dtype=jnp.float64),
            upper_weights=jnp.asarray([0.3, 0.3], dtype=jnp.float64),
            budget=1.0,
        ),
        problem_id="infeasible-conic",
        decision_time_ns=2,
    )
    conic_policy = _native_conic_policy(tolerance=1e-9, steps=100)
    inf_status_layer = prepare_differentiable_portfolio(
        infeasible_problem,
        mode="conic_dense",
        solve_policy=conic_policy,
        failure_mode="status",
    )
    inf_error_layer = prepare_differentiable_portfolio(
        infeasible_problem,
        mode="conic_dense",
        solve_policy=conic_policy,
        failure_mode="error",
    )
    mu = jnp.asarray([0.5, 0.2], dtype=jnp.float64)
    w_inf = inf_status_layer(mu)
    assert bool(jnp.all(jnp.isnan(w_inf)))
    grad_inf = jax.grad(lambda m: jnp.sum(inf_status_layer(m)))(mu)
    assert bool(jnp.all(jnp.isnan(grad_inf)))
    with pytest.raises(_DYNAMIC_ERRORS):
        jax.block_until_ready(inf_error_layer(mu))

    # 2. QP weak complementarity & infeasible QP return honest ConicSensitivityStatus (never 0 when unavailable).
    qp_problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(0.5, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(2, dtype=jnp.float64),
            upper_weights=jnp.ones(2, dtype=jnp.float64),
        ),
        problem_id="qp-status-honesty",
        decision_time_ns=2,
    )
    qp_layer = prepare_differentiable_portfolio(
        qp_problem, mode="qp_implicit", failure_mode="status"
    )
    weak_res = qp_layer.evaluate_with_sensitivity(
        jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        cotangent=jnp.asarray([1.0, -0.5], dtype=jnp.float64),
    )
    assert bool(weak_res.valid)
    assert not bool(weak_res.sensitivity_available)
    assert weak_res.sensitivity_status is not None
    assert int(weak_res.sensitivity_status) != int(
        ConicSensitivityStatus.REGULAR_FIXED_ACTIVE
    )
    assert weak_res.primal_vjp_expected_returns is not None
    assert bool(jnp.all(jnp.isnan(weak_res.primal_vjp_expected_returns)))

    qp_inf_layer = prepare_differentiable_portfolio(
        infeasible_problem, mode="qp_implicit", failure_mode="status"
    )
    qp_inf_res = qp_inf_layer.evaluate_with_sensitivity(
        mu, cotangent=jnp.asarray([1.0, -0.5], dtype=jnp.float64)
    )
    assert not bool(qp_inf_res.valid)
    assert not bool(qp_inf_res.sensitivity_available)
    assert qp_inf_res.sensitivity_status is not None
    assert int(qp_inf_res.sensitivity_status) == int(
        ConicSensitivityStatus.FORWARD_FAILED
    )
    assert bool(jnp.all(jnp.isnan(qp_inf_res.weights)))

    # 3. _PortfolioKKTStability refuses route="unavailable" honestly instead of masking as verified.
    tiny_svd_policy = SVDSolvePolicy(
        SVDDense(algorithm="qr"),
        resources=SVDResourcePolicy(preparation_bytes=1, workspace_bytes=1),
    )
    svd_refusal_layer = prepare_differentiable_portfolio(
        qp_problem,
        mode="conic_matrix_free",
        lowering="sparse",
        solve_policy=conic_policy,
        svd_policy=tiny_svd_policy,
    )
    with pytest.raises(ValueError, match="unavailable"):
        svd_refusal_layer.evaluate_with_sensitivity(
            jnp.asarray([0.4, 0.2], dtype=jnp.float64),
            cotangent=jnp.asarray([1.0, -0.5], dtype=jnp.float64),
        )

    # 4. Array-bearing custom StrictModule stability PyTree works (stability is NOT static=True).
    class _ArrayStability(StrictModule):
        floor: Array

        def __call__(self, operator: JacobianLinearOperator, /) -> StabilityLowerBound:
            return StabilityLowerBound(operator, self.floor, evidence="verified")

    custom_stability_layer = prepare_differentiable_portfolio(
        qp_problem,
        mode="conic_matrix_free",
        lowering="sparse",
        solve_policy=conic_policy,
        stability=_ArrayStability(jnp.asarray(0.1, dtype=jnp.float64)),
    )
    custom_res = custom_stability_layer.evaluate_with_sensitivity(
        jnp.asarray([0.4, 0.2], dtype=jnp.float64),
        cotangent=jnp.asarray([1.0, -0.5], dtype=jnp.float64),
    )
    assert bool(custom_res.valid)
    assert bool(custom_res.sensitivity_available)
    assert custom_res.primal_vjp_expected_returns is not None
    assert bool(jnp.all(jnp.isfinite(custom_res.primal_vjp_expected_returns)))
