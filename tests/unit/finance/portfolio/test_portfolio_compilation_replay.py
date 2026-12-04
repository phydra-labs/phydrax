from typing import Any

from phydrax import config as pxconfig


pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from phydrax.finance.core import (
    AssetReference,
    Currency,
    CurrencyAmount,
    FinanceEvidenceBinding,
    FinancialIdentifier,
    PhysicalLaw,
)
from phydrax.finance.portfolio._compile import (
    compile_portfolio_problem,
    decode_portfolio_decision,
    portfolio_result_from_native,
    refresh_portfolio_compilation,
    solve_portfolio_problem,
)
from phydrax.finance.portfolio._constraints import PortfolioConstraints, ScenarioTree
from phydrax.finance.portfolio._ledger import (
    CashBalance,
    Holding,
    LedgerTrade,
    PortfolioLedger,
)
from phydrax.finance.portfolio._objectives import (
    BlackLittermanObjective,
    FiniteScenarioKellyObjective,
    MeanVarianceObjective,
    TrackingErrorObjective,
    WassersteinDROObjective,
)
from phydrax.finance.portfolio._problem import (
    ForecastLaw,
    PortfolioProblem,
    PortfolioScaling,
)
from phydrax.finance.portfolio._replay import (
    PortfolioReplayMarket,
    replay_self_financing,
    ReplayCostInputs,
)
from phydrax.linalg import FailurePolicy
from phydrax.optim import (
    ClarabelInteriorPoint,
    ConicProgram,
    ConvexSolvePolicy,
    ConvexTermination,
    MixedIntegerProgram,
    MixedIntegerSolvePolicy,
    NativeMixedIntegerBranchAndBound,
    QuadraticProgram,
    solve_quadratic_program,
)


def _evidence() -> Any:
    return FinanceEvidenceBinding(("data",), ("model",), ("numerics",), ("use",))


def _forecast(
    *, expected: Any = (0.0, 0.0), covariance: Any = ((1.0, 0.0), (0.0, 4.0))
) -> Any:
    return ForecastLaw(
        ("asset:a", "asset:b"),
        jnp.asarray(expected),
        jnp.asarray(covariance),
        law=PhysicalLaw("forecast", "estimated", "assets", "decision"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )


def test_two_asset_minimum_variance_has_analytic_allocation() -> None:
    problem = PortfolioProblem(
        _forecast(),
        MeanVarianceObjective(1.0, return_weight=0.0),
        PortfolioConstraints(lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)),
        problem_id="two-asset",
        decision_time_ns=2,
    )
    compiled = compile_portfolio_problem(problem)
    assert isinstance(compiled.program, QuadraticProgram)

    native = solve_quadratic_program(compiled.program)
    result = portfolio_result_from_native(compiled, native, feasibility_tolerance=2e-5)

    np.testing.assert_allclose(
        result.decision.weights, jnp.asarray((0.8, 0.2)), atol=2e-4
    )
    assert bool(result.certificate.certified)
    assert result.forecast_law_id == "forecast"


def test_singular_covariance_is_accepted_without_artificial_inverse() -> None:
    problem = PortfolioProblem(
        _forecast(covariance=((1.0, 1.0), (1.0, 1.0))),
        MeanVarianceObjective(1.0),
        PortfolioConstraints(lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)),
        problem_id="singular",
        decision_time_ns=2,
    )
    compiled = compile_portfolio_problem(problem)
    assert isinstance(compiled.program, QuadraticProgram)


def test_mip_decode_returns_lots_and_activity_and_rejects_corruption() -> None:
    problem = PortfolioProblem(
        _forecast(expected=(0.1, 0.0), covariance=((0.0, 0.0), (0.0, 0.0))),
        MeanVarianceObjective(0.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(2),
            upper_weights=jnp.ones(2),
            lot_sizes=jnp.asarray((0.5, 0.5)),
            maximum_cardinality=1,
            fixed_fees=jnp.asarray((0.01, 0.01)),
        ),
        problem_id="mixed",
        decision_time_ns=2,
        current_weights=jnp.asarray((0.0, 1.0)),
    )
    compiled = compile_portfolio_problem(problem)
    assert isinstance(compiled.program, MixedIntegerProgram)
    feasible = jnp.asarray((1.0, 0.0, 1.0, 1.0, 2.0, 0.0, 1.0, 0.0, 1.0, 1.0))
    decision = decode_portfolio_decision(
        compiled, feasible, structure_id=compiled.plan.structure_id
    )
    np.testing.assert_array_equal(decision.lot_counts, jnp.asarray((2, 0)))
    np.testing.assert_array_equal(decision.active, jnp.asarray((1, 0)))
    np.testing.assert_array_equal(decision.fees_activated, jnp.asarray((1, 1)))

    corrupted = feasible.at[6].set(0.0)
    with pytest.raises(ValueError, match="violates"):
        decode_portfolio_decision(
            compiled, corrupted, structure_id=compiled.plan.structure_id
        )
    with pytest.raises(ValueError, match="structure"):
        decode_portfolio_decision(compiled, feasible, structure_id="wrong")


def test_scenario_tree_enforces_information_causality() -> None:
    tree = ScenarioTree(jnp.asarray(((0, 1), (0, 2)), dtype=jnp.int32))
    forecast = ForecastLaw(
        ("asset:a", "asset:b"),
        jnp.zeros(2),
        jnp.eye(2),
        law=PhysicalLaw("tree-law", "estimated", "assets", "decision"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        scenario_returns=jnp.asarray(
            (((0.1, 0.0), (0.2, 0.0)), ((0.0, 0.1), (0.0, 0.2)))
        ),
        scenario_probabilities=jnp.asarray((0.5, 0.5)),
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(0.0),
        PortfolioConstraints(scenario_tree=tree),
        problem_id="tree",
        decision_time_ns=2,
    )
    compiled = compile_portfolio_problem(problem)
    causal = jnp.asarray((0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0))
    decoded = decode_portfolio_decision(
        compiled, causal, structure_id=compiled.plan.structure_id
    )
    assert decoded.weights.shape == (2, 2, 2)

    leaking = causal.at[4:6].set(jnp.asarray((0.25, 0.75)))
    with pytest.raises(ValueError, match="violates"):
        decode_portfolio_decision(
            compiled, leaking, structure_id=compiled.plan.structure_id
        )


def test_numeric_refresh_refuses_structural_change() -> None:
    constraints = PortfolioConstraints(
        lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)
    )
    problem = PortfolioProblem(
        _forecast(),
        MeanVarianceObjective(1.0),
        constraints,
        problem_id="refresh",
        decision_time_ns=2,
    )
    compiled = compile_portfolio_problem(problem)
    numeric = PortfolioProblem(
        _forecast(expected=(0.2, 0.1), covariance=((2.0, 0.0), (0.0, 3.0))),
        MeanVarianceObjective(2.0),
        constraints,
        problem_id="refresh",
        decision_time_ns=2,
    )
    refreshed = refresh_portfolio_compilation(compiled, numeric)
    assert int(refreshed.numeric_version) == 1
    assert refreshed.plan.structure_id == compiled.plan.structure_id

    structural = PortfolioProblem(
        _forecast(),
        MeanVarianceObjective(1.0),
        PortfolioConstraints(upper_weights=jnp.ones(2)),
        problem_id="refresh",
        decision_time_ns=2,
    )
    with pytest.raises(ValueError, match="structure"):
        refresh_portfolio_compilation(compiled, structural)


def test_multicurrency_settlement_replay_is_self_financing() -> None:
    usd, eur = Currency("USD", 2), Currency("EUR", 2)
    us = AssetReference(FinancialIdentifier("asset", "us"), "equity", usd, "US")
    eu = AssetReference(FinancialIdentifier("asset", "eu"), "equity", eur, "EU")
    zero_usd, zero_eur = CurrencyAmount(usd, 0), CurrencyAmount(eur, 0)
    trades = (
        LedgerTrade(
            "a-buy-us",
            "main",
            us,
            1.0,
            CurrencyAmount(usd, -10_000),
            zero_usd,
            zero_usd,
            execution_index=0,
            settlement_index=1,
        ),
        LedgerTrade(
            "b-buy-eu",
            "main",
            eu,
            2.0,
            CurrencyAmount(eur, -20_000),
            zero_eur,
            zero_eur,
            execution_index=0,
            settlement_index=2,
        ),
    )
    ledger = PortfolioLedger(
        "ledger",
        usd,
        initial_cash=(
            CashBalance("main", CurrencyAmount(usd, 1_000_000)),
            CashBalance("main", CurrencyAmount(eur, 1_000_000)),
        ),
        trades=trades,
    )
    forecast = ForecastLaw(
        (us.asset_id, eu.asset_id),
        jnp.zeros(2),
        jnp.eye(2),
        law=PhysicalLaw("replay-law", "estimated", "assets", "decision"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(1.0),
        PortfolioConstraints(),
        problem_id="replay",
        decision_time_ns=2,
    )
    market = PortfolioReplayMarket(
        (us, eu),
        (usd, eur),
        jnp.asarray(((100.0, 100.0), (101.0, 100.0), (102.0, 101.0))),
        jnp.asarray(((1.0, 1.2), (1.0, 1.25), (1.0, 1.3))),
        jnp.zeros((2, 2)),
        jnp.zeros((2, 2)),
        jnp.zeros((2, 2)),
        jnp.zeros((3, 2)),
        base_currency=usd,
    )
    realized = replay_self_financing(
        ledger,
        market,
        problem,
        ReplayCostInputs(jnp.zeros(2), jnp.zeros(2)),
    )
    assert float(realized.unsettled_payables[0, 0]) == pytest.approx(100.0)
    assert float(realized.unsettled_payables[0, 1]) == pytest.approx(200.0)
    assert float(realized.unsettled_payables[1, 0]) == pytest.approx(0.0)
    assert float(realized.unsettled_payables[1, 1]) == pytest.approx(200.0)
    assert float(realized.unsettled_payables[2, 1]) == pytest.approx(0.0)
    np.testing.assert_allclose(realized.self_financing_residual, 0.0, atol=1e-10)
    assert bool(realized.valid)


def test_black_litterman_posterior_validation_and_dense_sparse_factor_parity() -> None:
    pytest.importorskip("clarabel")
    rng = np.random.default_rng(17)
    n_assets, n_factors = 6, 2
    loadings = rng.normal(0.0, 0.25, size=(n_assets, n_factors))
    factor_cov = np.asarray([[0.04, 0.01], [0.01, 0.03]], dtype=np.float64)
    idio = rng.uniform(0.01, 0.03, size=(n_assets,))
    sigma = loadings @ factor_cov @ loadings.T + np.diag(idio)
    pi = np.asarray([0.06, 0.05, 0.04, 0.03, 0.02, 0.01], dtype=np.float64)
    pick = np.asarray(
        [[1.0, -1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5, -1.0, 0.0]],
        dtype=np.float64,
    )
    views = np.asarray([0.03, 0.02], dtype=np.float64)
    omega = np.asarray([[0.004, 0.0005], [0.0005, 0.003]], dtype=np.float64)
    tau = 0.05

    bl = BlackLittermanObjective(pi, pick, views, omega, tau=tau, risk_aversion=2.0)
    post_mean, post_cov = bl.posterior(sigma)

    # Independent closed-form Black-Litterman posterior.
    m = tau * pick @ sigma @ pick.T + omega
    expected_mean = pi + tau * sigma @ pick.T @ np.linalg.solve(m, views - pick @ pi)
    expected_cov = (
        sigma
        + tau * sigma
        - tau * sigma @ pick.T @ np.linalg.solve(m, tau * pick @ sigma)
    )
    np.testing.assert_allclose(post_mean, expected_mean, atol=1e-12)
    np.testing.assert_allclose(post_cov, expected_cov, atol=1e-12)

    # Exact zero-uncertainty views (Omega == 0) also work cleanly.
    bl_exact = BlackLittermanObjective(
        pi, pick, views, np.zeros((2, 2), dtype=np.float64), tau=tau, risk_aversion=2.0
    )
    exact_mean, exact_cov = bl_exact.posterior(sigma)
    np.testing.assert_allclose(pick @ np.asarray(exact_mean), views, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(np.asarray(exact_cov)))) >= -1e-12

    # Asymmetric view_covariance / covariance and inconsistent singular views are refused.
    with pytest.raises(ValueError, match="symmetric"):
        BlackLittermanObjective(pi, pick, views, np.asarray([[0.01, 0.02], [0.0, 0.01]]))
    with pytest.raises(ValueError, match="symmetric"):
        bl.posterior(sigma + np.triu(np.ones((n_assets, n_assets)), k=1) * 0.1)
    inconsistent = BlackLittermanObjective(
        np.zeros(2),
        np.asarray([[1.0, 0.0], [1.0, 0.0]]),
        np.asarray([0.01, 0.05]),
        np.zeros((2, 2)),
    )
    with pytest.raises(ValueError, match="singular"):
        inconsistent.posterior(np.eye(2))

    # Dense vs sparse factor Black-Litterman solve parity (without O(N^2) dense materialization).
    asset_ids = tuple(f"bl:{i}" for i in range(n_assets))
    factor_forecast = ForecastLaw(
        asset_ids,
        jnp.asarray(pi),
        law=PhysicalLaw("bl-factor", "synthetic", "assets", "decision"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        factor_loadings=jnp.asarray(loadings),
        factor_covariance=jnp.asarray(factor_cov),
        idiosyncratic_variance=jnp.asarray(idio),
    )
    constraints = PortfolioConstraints(
        lower_weights=jnp.zeros(n_assets), upper_weights=jnp.full((n_assets,), 0.5)
    )
    problem = PortfolioProblem(
        factor_forecast, bl, constraints, problem_id="bl-parity", decision_time_ns=2
    )
    dense_compiled = compile_portfolio_problem(problem, lowering="dense")
    sparse_compiled = compile_portfolio_problem(problem, lowering="sparse")
    policy = ConvexSolvePolicy(
        ClarabelInteriorPoint(presolve=False),
        termination=ConvexTermination(absolute=1e-9, relative=1e-9, maximum_steps=300),
        failure=FailurePolicy("status"),
    )
    dense_res = solve_portfolio_problem(
        dense_compiled, policy=policy, feasibility_tolerance=1e-6
    )
    sparse_res = solve_portfolio_problem(
        sparse_compiled, policy=policy, feasibility_tolerance=1e-6
    )
    assert bool(dense_res.certificate.certified)
    assert bool(sparse_res.certificate.certified)
    np.testing.assert_allclose(
        sparse_res.decision.weights, dense_res.decision.weights, atol=1e-5
    )
    assert float(sparse_res.decision.objective) == pytest.approx(
        float(dense_res.decision.objective), abs=1e-6
    )
    assert isinstance(sparse_compiled.program, ConicProgram)
    assert sparse_compiled.program.quadratic_is_sparse

    # BlackLittermanObjective + ScenarioTree is explicitly refused.
    tree = ScenarioTree(jnp.asarray([[0, 1], [0, 2]], dtype=jnp.int32))
    tree_forecast = ForecastLaw(
        ("a", "b"),
        jnp.zeros(2),
        jnp.eye(2),
        law=PhysicalLaw("bl-tree", "synthetic", "assets", "decision"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        scenario_returns=jnp.ones((2, 2, 2)) * 0.05,
        scenario_probabilities=jnp.asarray((0.5, 0.5)),
    )
    with pytest.raises(ValueError, match="ScenarioTree"):
        PortfolioProblem(
            tree_forecast,
            BlackLittermanObjective(
                jnp.zeros(2),
                jnp.asarray([[1.0, -1.0]]),
                jnp.asarray([0.01]),
                jnp.asarray([[0.01]]),
            ),
            PortfolioConstraints(scenario_tree=tree),
            problem_id="bl-tree-refusal",
            decision_time_ns=2,
        )


def test_lot_size_mip_accepts_floating_point_exact_multiples() -> None:
    # 0.3 / 0.1 == 2.9999999999999996 in IEEE-754 float64.
    forecast = ForecastLaw(
        ("a0", "a1", "a2", "a3"),
        jnp.asarray((0.15, 0.12, 0.08, 0.02), dtype=jnp.float64),
        jnp.zeros((4, 4), dtype=jnp.float64),
        law=PhysicalLaw("lot-snap", "synthetic", "assets", "decision"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    exact_fixed = PortfolioProblem(
        forecast,
        MeanVarianceObjective(0.0, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.asarray((0.3, 0.3, 0.2, 0.2), dtype=jnp.float64),
            upper_weights=jnp.asarray((0.3, 0.3, 0.2, 0.2), dtype=jnp.float64),
            lot_sizes=jnp.full((4,), 0.1, dtype=jnp.float64),
        ),
        problem_id="lot-fixed-03",
        decision_time_ns=2,
    )
    fixed_compiled = compile_portfolio_problem(exact_fixed)
    assert isinstance(fixed_compiled.program, MixedIntegerProgram)
    fixed_res = solve_portfolio_problem(
        fixed_compiled,
        policy=MixedIntegerSolvePolicy(NativeMixedIntegerBranchAndBound()),
        feasibility_tolerance=1e-5,
    )
    assert bool(fixed_res.certificate.certified)
    np.testing.assert_allclose(
        fixed_res.decision.weights, (0.3, 0.3, 0.2, 0.2), atol=1e-6
    )
    np.testing.assert_array_equal(fixed_res.decision.lot_counts, (3, 3, 2, 2))

    bounded_03 = PortfolioProblem(
        forecast,
        MeanVarianceObjective(0.0, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(4, dtype=jnp.float64),
            upper_weights=jnp.full((4,), 0.3, dtype=jnp.float64),
            lot_sizes=jnp.full((4,), 0.1, dtype=jnp.float64),
        ),
        problem_id="lot-upper-03",
        decision_time_ns=2,
    )
    bounded_compiled = compile_portfolio_problem(bounded_03)
    bounded_res = solve_portfolio_problem(
        bounded_compiled,
        policy=MixedIntegerSolvePolicy(NativeMixedIntegerBranchAndBound()),
        feasibility_tolerance=1e-5,
    )
    assert bool(bounded_res.certificate.certified)
    np.testing.assert_allclose(
        bounded_res.decision.weights, (0.3, 0.3, 0.3, 0.1), atol=1e-6
    )
    np.testing.assert_array_equal(bounded_res.decision.lot_counts, (3, 3, 3, 1))


def test_structure_fingerprint_refuses_fixed_bounds_quadratic_and_linear_role_changes() -> (
    None
):
    base_problem = PortfolioProblem(
        _forecast(expected=(0.1, 0.05)),
        MeanVarianceObjective(1.0),
        PortfolioConstraints(
            lower_weights=jnp.asarray((0.0, 0.0)),
            upper_weights=jnp.asarray((1.0, 1.0)),
            linear_matrix=jnp.asarray([[1.0, 0.0]]),
            linear_lower=jnp.asarray([0.2]),
            linear_upper=jnp.asarray([0.8]),
        ),
        problem_id="struct-fp",
        decision_time_ns=2,
    )
    compiled = compile_portfolio_problem(base_problem)

    fixed_bound = PortfolioProblem(
        _forecast(expected=(0.1, 0.05)),
        MeanVarianceObjective(1.0),
        PortfolioConstraints(
            lower_weights=jnp.asarray((0.5, 0.0)),
            upper_weights=jnp.asarray((0.5, 1.0)),
            linear_matrix=jnp.asarray([[1.0, 0.0]]),
            linear_lower=jnp.asarray([0.2]),
            linear_upper=jnp.asarray([0.8]),
        ),
        problem_id="struct-fp",
        decision_time_ns=2,
    )
    with pytest.raises(ValueError, match="structure"):
        refresh_portfolio_compilation(compiled, fixed_bound)

    equality_linear = PortfolioProblem(
        _forecast(expected=(0.1, 0.05)),
        MeanVarianceObjective(1.0),
        PortfolioConstraints(
            lower_weights=jnp.asarray((0.0, 0.0)),
            upper_weights=jnp.asarray((1.0, 1.0)),
            linear_matrix=jnp.asarray([[1.0, 0.0]]),
            linear_lower=jnp.asarray([0.5]),
            linear_upper=jnp.asarray([0.5]),
        ),
        problem_id="struct-fp",
        decision_time_ns=2,
    )
    with pytest.raises(ValueError, match="structure"):
        refresh_portfolio_compilation(compiled, equality_linear)

    sparse_no_quad = compile_portfolio_problem(
        PortfolioProblem(
            _forecast(expected=(0.1, 0.05)),
            MeanVarianceObjective(0.0),
            PortfolioConstraints(lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)),
            problem_id="struct-quad",
            decision_time_ns=2,
        ),
        lowering="sparse",
    )
    sparse_with_quad = PortfolioProblem(
        _forecast(expected=(0.1, 0.05)),
        MeanVarianceObjective(1.0),
        PortfolioConstraints(lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)),
        problem_id="struct-quad",
        decision_time_ns=2,
    )
    with pytest.raises(ValueError, match="structure"):
        refresh_portfolio_compilation(sparse_no_quad, sparse_with_quad)


def test_scaling_objective_unscaling_tracking_offset_and_primal_feasibility_unscaling() -> (
    None
):
    benchmark = jnp.asarray((0.6, 0.4), dtype=jnp.float64)
    forecast = _forecast(expected=(0.08, 0.03), covariance=((0.04, 0.01), (0.01, 0.09)))
    objective = TrackingErrorObjective(
        benchmark, tracking_aversion=2.5, return_weight=0.0
    )
    constraints = PortfolioConstraints(
        lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)
    )
    unscaled = compile_portfolio_problem(
        PortfolioProblem(
            forecast, objective, constraints, problem_id="te-scale", decision_time_ns=2
        )
    )
    scaled = compile_portfolio_problem(
        PortfolioProblem(
            forecast,
            objective,
            constraints,
            problem_id="te-scale",
            decision_time_ns=2,
            scaling=PortfolioScaling(
                jnp.asarray((0.5, 2.0)),
                objective_scale=5.0,
                constraint_scale=1e-4,
            ),
        )
    )
    # At w == benchmark, tracking error objective is identically 0 (includes b^T Sigma b).
    at_bench = decode_portfolio_decision(
        unscaled, benchmark, structure_id=unscaled.plan.structure_id
    )
    assert float(at_bench.objective) == pytest.approx(0.0, abs=1e-14)
    at_bench_scaled = decode_portfolio_decision(
        scaled,
        benchmark / jnp.asarray((0.5, 2.0)),
        structure_id=scaled.plan.structure_id,
    )
    assert float(at_bench_scaled.objective) == pytest.approx(0.0, abs=1e-14)

    # At non-benchmark w = (0.3, 0.7), unscaled and scaled objectives match exact 2.5 (w-b)^T Sigma (w-b).
    w = np.asarray((0.3, 0.7), dtype=np.float64)
    diff = w - np.asarray(benchmark)
    cov = np.asarray(((0.04, 0.01), (0.01, 0.09)), dtype=np.float64)
    expected_obj = float(2.5 * (diff @ cov @ diff))
    dec_unscaled = decode_portfolio_decision(
        unscaled, jnp.asarray(w), structure_id=unscaled.plan.structure_id
    )
    dec_scaled = decode_portfolio_decision(
        scaled,
        jnp.asarray(w) / jnp.asarray((0.5, 2.0)),
        structure_id=scaled.plan.structure_id,
    )
    assert float(dec_unscaled.objective) == pytest.approx(expected_obj, abs=1e-12)
    assert float(dec_scaled.objective) == pytest.approx(expected_obj, abs=1e-12)

    # Small constraint_scale=1e-4 MUST NOT hide a 1e-3 physical budget violation.
    infeasible = jnp.asarray((0.301, 0.7)) / jnp.asarray((0.5, 2.0))
    with pytest.raises(ValueError, match="violates"):
        decode_portfolio_decision(
            scaled,
            infeasible,
            structure_id=scaled.plan.structure_id,
            feasibility_tolerance=1e-5,
        )


def test_finite_scenario_kelly_wealth_scaling_matches_scipy_reference() -> None:
    pytest.importorskip("clarabel")
    returns = np.asarray(
        ((0.40, 0.02), (-0.60, 0.02), (0.25, 0.02), (-0.20, 0.02)), dtype=np.float64
    )
    probs = np.asarray((0.35, 0.20, 0.25, 0.20), dtype=np.float64)
    forecast = ForecastLaw(
        ("risky", "safe"),
        jnp.asarray(probs @ returns),
        jnp.eye(2),
        law=PhysicalLaw("kelly-law", "synthetic", "assets", "decision"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        scenario_returns=jnp.asarray(returns),
        scenario_probabilities=jnp.asarray(probs),
    )
    constraints = PortfolioConstraints(
        lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)
    )
    policy = ConvexSolvePolicy(
        ClarabelInteriorPoint(presolve=False),
        termination=ConvexTermination(absolute=1e-9, relative=1e-9, maximum_steps=300),
        failure=FailurePolicy("status"),
    )
    unit_res = solve_portfolio_problem(
        compile_portfolio_problem(
            PortfolioProblem(
                forecast,
                FiniteScenarioKellyObjective(initial_wealth=1.0, bankruptcy_floor=0.7),
                constraints,
                problem_id="kelly-unit",
                decision_time_ns=2,
            )
        ),
        policy=policy,
        feasibility_tolerance=1e-6,
    )
    scaled_res = solve_portfolio_problem(
        compile_portfolio_problem(
            PortfolioProblem(
                forecast,
                FiniteScenarioKellyObjective(initial_wealth=100.0, bankruptcy_floor=70.0),
                constraints,
                problem_id="kelly-100",
                decision_time_ns=2,
            )
        ),
        policy=policy,
        feasibility_tolerance=1e-6,
    )
    assert bool(unit_res.certificate.certified)
    assert bool(scaled_res.certificate.certified)
    np.testing.assert_allclose(
        scaled_res.decision.weights, unit_res.decision.weights, atol=1e-5
    )
    assert float(scaled_res.decision.objective) == pytest.approx(
        float(unit_res.decision.objective), abs=1e-6
    )

    ref = minimize(
        lambda w: float(-np.sum(probs * np.log1p(returns @ w))),
        np.asarray((0.3, 0.7), dtype=np.float64),
        method="SLSQP",
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        constraints=[
            {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            {"type": "ineq", "fun": lambda w: 1.0 + returns @ w - 0.7},
        ],
        options={"ftol": 1e-13, "maxiter": 500},
    )
    assert ref.success
    np.testing.assert_allclose(scaled_res.decision.weights, ref.x, atol=2e-4)
    assert float(scaled_res.decision.objective) == pytest.approx(float(ref.fun), abs=1e-6)


def test_replay_wasserstein_zero_trade_buy_and_hold_complex_rejection_and_bankruptcy() -> (
    None
):
    usd = Currency("USD", 2)
    a0 = AssetReference(FinancialIdentifier("asset", "a0"), "equity", usd, "US")
    a1 = AssetReference(FinancialIdentifier("asset", "a1"), "equity", usd, "US")
    # Zero-trade buy-and-hold ledger with initial holdings and empty ReplayCostInputs.
    buy_hold_ledger = PortfolioLedger(
        "buy-hold",
        usd,
        initial_holdings=(
            Holding(a0, 6.0),
            Holding(a1, 4.0),
        ),
        initial_cash=(CashBalance("main", CurrencyAmount(usd, 0)),),
        trades=(),
    )
    empty_costs = ReplayCostInputs(
        jnp.empty((0,), dtype=jnp.float64), jnp.empty((0,), dtype=jnp.float64)
    )
    market = PortfolioReplayMarket(
        (a0, a1),
        (usd,),
        jnp.asarray(((100.0, 100.0), (105.0, 98.0), (102.0, 104.0), (110.0, 101.0))),
        jnp.ones((4, 1)),
        jnp.zeros((3, 1)),
        jnp.zeros((3, 1)),
        jnp.zeros((3, 2)),
        jnp.zeros((4, 2)),
        base_currency=usd,
    )
    scenario_forecast = ForecastLaw(
        (a0.asset_id, a1.asset_id),
        jnp.zeros(2),
        jnp.eye(2),
        law=PhysicalLaw("replay-dro", "synthetic", "assets", "decision"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        scenario_returns=jnp.asarray(((0.05, -0.02), (-0.03, 0.06))),
        scenario_probabilities=jnp.asarray((0.5, 0.5)),
    )
    for objective in (
        WassersteinDROObjective(0.02, metric="l2", order=2),
        WassersteinDROObjective(0.02, metric="l1", order=1, cvar_confidence=0.75),
    ):
        problem = PortfolioProblem(
            scenario_forecast,
            objective,
            PortfolioConstraints(),
            problem_id="replay-dro-prob",
            decision_time_ns=2,
        )
        realized = jax.jit(
            lambda p, prob=problem: replay_self_financing(
                buy_hold_ledger,
                PortfolioReplayMarket(
                    (a0, a1),
                    (usd,),
                    p,
                    jnp.ones((4, 1)),
                    jnp.zeros((3, 1)),
                    jnp.zeros((3, 1)),
                    jnp.zeros((3, 2)),
                    jnp.zeros((4, 2)),
                    base_currency=usd,
                ),
                prob,
                empty_costs,
            )
        )(market.prices)
        assert bool(realized.valid)
        assert bool(jnp.isfinite(realized.realized_objective))
        grad = jax.jit(
            jax.grad(
                lambda p, prob=problem: (
                    replay_self_financing(
                        buy_hold_ledger,
                        PortfolioReplayMarket(
                            (a0, a1),
                            (usd,),
                            p,
                            jnp.ones((4, 1)),
                            jnp.zeros((3, 1)),
                            jnp.zeros((3, 1)),
                            jnp.zeros((3, 2)),
                            jnp.zeros((4, 2)),
                            base_currency=usd,
                        ),
                        prob,
                        empty_costs,
                    ).realized_objective
                )
            )
        )(market.prices)
        assert bool(jnp.all(jnp.isfinite(grad)))

    # Complex dtypes on funding / borrow rates are rejected.
    with pytest.raises(TypeError, match="real-valued"):
        PortfolioReplayMarket(
            (a0, a1),
            (usd,),
            market.prices,
            market.fx_to_base,
            jnp.zeros((3, 1), dtype=jnp.complex128),
            market.cash_borrow_rates,
            market.asset_borrow_rates,
            market.transaction_cost_rates,
            base_currency=usd,
        )

    # Leveraged bankruptcy (nav goes negative at t=1 and more negative at t=2):
    # valid=False and post-bankruptcy period_returns[1] is NaN (never a fake positive return).
    leveraged_ledger = PortfolioLedger(
        "bankrupt-ledger",
        usd,
        initial_holdings=(Holding(a0, 2.0),),
        initial_cash=(CashBalance("main", CurrencyAmount(usd, -15_000)),),
        trades=(),
    )
    crash_market = PortfolioReplayMarket(
        (a0, a1),
        (usd,),
        jnp.asarray(((100.0, 100.0), (60.0, 100.0), (40.0, 100.0))),
        jnp.ones((3, 1)),
        jnp.zeros((2, 1)),
        jnp.zeros((2, 1)),
        jnp.zeros((2, 2)),
        jnp.zeros((3, 2)),
        base_currency=usd,
    )
    mv_problem = PortfolioProblem(
        scenario_forecast,
        MeanVarianceObjective(1.0),
        PortfolioConstraints(),
        problem_id="bankrupt-mv",
        decision_time_ns=2,
    )
    bankrupt_res = replay_self_financing(
        leveraged_ledger, crash_market, mv_problem, empty_costs
    )
    # t=0 NAV = 200 - 150 = +50; t=1 NAV = 120 - 150 = -30; t=2 NAV = 80 - 150 = -70.
    assert float(bankrupt_res.net_asset_value[0]) == pytest.approx(50.0)
    assert float(bankrupt_res.net_asset_value[1]) == pytest.approx(-30.0)
    assert float(bankrupt_res.net_asset_value[2]) == pytest.approx(-70.0)
    assert not bool(bankrupt_res.valid)
    assert float(bankrupt_res.period_returns[0]) == pytest.approx(-1.6)
    assert bool(jnp.isnan(bankrupt_res.period_returns[1]))
    assert bool(jnp.isnan(bankrupt_res.realized_objective))


def test_portfolio_input_validation_rejects_complex_bool_infinities_and_bare_str() -> (
    None
):
    with pytest.raises(TypeError, match="real"):
        MeanVarianceObjective(True)
    with pytest.raises(TypeError, match="real"):
        TrackingErrorObjective(jnp.asarray([1.0 + 1.0j, 0.0]))
    with pytest.raises(TypeError, match="real"):
        TrackingErrorObjective(jnp.asarray([True, False]))
    with pytest.raises(ValueError, match="positive infinity"):
        PortfolioConstraints(
            linear_matrix=jnp.asarray([[1.0, 1.0]]),
            linear_lower=jnp.asarray([jnp.inf]),
            linear_upper=jnp.asarray([jnp.inf]),
        )
    with pytest.raises(ValueError, match="negative infinity"):
        PortfolioConstraints(
            linear_matrix=jnp.asarray([[1.0, 1.0]]),
            linear_lower=jnp.asarray([-jnp.inf]),
            linear_upper=jnp.asarray([-jnp.inf]),
        )
    with pytest.raises(TypeError, match="real"):
        PortfolioConstraints(
            linear_matrix=jnp.asarray([[1.0, 1.0]]),
            linear_lower=jnp.asarray([0.0 + 1.0j]),
            linear_upper=jnp.asarray([1.0]),
        )
    with pytest.raises(TypeError, match="sequence"):
        ForecastLaw(
            "ab",  # ty: ignore[invalid-argument-type]
            jnp.zeros(2),
            jnp.eye(2),
            law=PhysicalLaw("bare-str", "synthetic", "assets", "decision"),
            as_of_time_ns=1,
            available_time_ns=2,
            evidence=_evidence(),
        )
    with pytest.raises(TypeError, match="real"):
        ForecastLaw(
            ("a", "b"),
            jnp.zeros(2),
            jnp.eye(2),
            law=PhysicalLaw("complex-scen", "synthetic", "assets", "decision"),
            as_of_time_ns=1,
            available_time_ns=2,
            evidence=_evidence(),
            scenario_returns=jnp.ones((2, 2), dtype=jnp.complex128),
            scenario_probabilities=jnp.asarray((0.5, 0.5)),
        )
    with pytest.raises(ValueError, match="benchmark_weights"):
        PortfolioProblem(
            _forecast(),
            TrackingErrorObjective(jnp.asarray((0.5, 0.3, 0.2))),
            PortfolioConstraints(),
            problem_id="bad-benchmark",
            decision_time_ns=2,
        )
