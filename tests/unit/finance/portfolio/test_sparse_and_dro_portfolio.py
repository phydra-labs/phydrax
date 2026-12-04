#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any

from phydrax import config as pxconfig


pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import linprog, minimize

from phydrax.backends import (
    BackendUnavailableError,
    clarabel_availability,
    mpax_availability,
)
from phydrax.finance.core import FinanceEvidenceBinding, PhysicalLaw
from phydrax.finance.portfolio import (
    compile_portfolio_problem,
    CVaRObjective,
    decode_portfolio_decision,
    ForecastLaw,
    MeanVarianceObjective,
    PortfolioConstraints,
    PortfolioProblem,
    PortfolioScaling,
    PowerImpactTerm,
    refresh_portfolio_compilation,
    RobustSOCConstraint,
    ScenarioTree,
    solve_portfolio_problem,
    TrackingErrorObjective,
    WassersteinDROObjective,
    WassersteinMetric,
)
from phydrax.linalg import FailurePolicy
from phydrax.optim import (
    ClarabelInteriorPoint,
    ConicOuterApproximation,
    ConicProgram,
    ConvexSolvePolicy,
    ConvexTermination,
    DensePrimalDualQP,
    LinearProgram,
    MixedIntegerProgram,
    MixedIntegerSolvePolicy,
    MPAXr2HPDHG,
    MPAXraPDHG,
    NativeConicNewtonRoute,
    NativeHomogeneousConic,
    NativeMixedIntegerBranchAndBound,
    PowerCone,
    ProductCone,
    QuadraticProgram,
    SecondOrderCone,
)
from phydrax.sparse import SparseCoordinateOperator


def _evidence() -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(("data",), ("model",), ("numerics",), ("use",))


def _law(law_id: str = "synthetic-law") -> PhysicalLaw:
    return PhysicalLaw(law_id, "synthetic", "assets", "decision")


def _clarabel_policy(*, tolerance: float = 1e-8, steps: int = 200) -> ConvexSolvePolicy:
    availability = clarabel_availability()
    if not availability.available:
        pytest.skip(availability.reason)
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
    *,
    tolerance: float = 1e-7,
    steps: int = 120,
    newton: NativeConicNewtonRoute = "factorized",
) -> ConvexSolvePolicy:
    return ConvexSolvePolicy(
        NativeHomogeneousConic(newton=newton),
        termination=ConvexTermination(absolute=tolerance, maximum_steps=steps),
        failure=FailurePolicy("status"),
    )


def _empirical_cvar(
    losses: np.ndarray, probabilities: np.ndarray, confidence: float, /
) -> float:
    """Independent Rockafellar--Uryasev empirical CVaR via exact tail integration."""

    order = np.argsort(losses)
    sorted_losses = losses[order]
    sorted_probs = probabilities[order]
    tail_mass = 1.0 - confidence
    # Integrate the upper tail of the empirical quantile function directly.
    cumulative = np.cumsum(sorted_probs)
    previous = np.concatenate((np.asarray((0.0,), dtype=np.float64), cumulative[:-1]))
    overlap = np.maximum(cumulative - confidence, 0.0) - np.maximum(
        previous - confidence, 0.0
    )
    return float(np.sum(overlap * sorted_losses) / tail_mass)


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
    probabilities = np.asarray((0.2, 0.15, 0.15, 0.2, 0.15, 0.15), dtype=np.float64)
    mean = probabilities @ returns
    centered = returns - mean[None, :]
    covariance = (centered * probabilities[:, None]).T @ centered + 1e-3 * np.eye(
        4, dtype=np.float64
    )
    return ForecastLaw(
        ("asset:0", "asset:1", "asset:2", "asset:3"),
        jnp.asarray(mean),
        jnp.asarray(covariance),
        law=_law("scenario-law"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        scenario_returns=jnp.asarray(returns),
        scenario_probabilities=jnp.asarray(probabilities),
    )


def test_power_impact_validation_contracts() -> None:
    term = PowerImpactTerm(jnp.asarray((0.4, 0.6)))
    assert term.exponent == pytest.approx(1.5)
    assert term.power_cone_exponent == pytest.approx(2.0 / 3.0)
    assert term.spread_costs is None

    quad_term = PowerImpactTerm(
        jnp.asarray((0.4, 0.6)),
        exponent=2.0,
        spread_costs=jnp.asarray((0.0, 0.01)),
    )
    assert quad_term.power_cone_exponent == pytest.approx(0.5)

    with pytest.raises(ValueError, match="strictly positive"):
        PowerImpactTerm(jnp.asarray((0.4, 0.0)))
    with pytest.raises(ValueError, match="strictly positive"):
        PowerImpactTerm(jnp.asarray((-0.1, 0.5)))
    with pytest.raises(ValueError, match=r"\(1, 2\]"):
        PowerImpactTerm(jnp.asarray((0.4, 0.6)), exponent=1.0)
    with pytest.raises(ValueError, match=r"\(1, 2\]"):
        PowerImpactTerm(jnp.asarray((0.4, 0.6)), exponent=2.1)
    with pytest.raises(TypeError, match="real"):
        PowerImpactTerm(jnp.asarray((0.4, 0.6)), exponent=True)
    with pytest.raises(ValueError, match="non-negative"):
        PowerImpactTerm(
            jnp.asarray((0.4, 0.6)),
            spread_costs=jnp.asarray((-0.01, 0.02)),
        )
    with pytest.raises(ValueError, match="same shape"):
        PowerImpactTerm(
            jnp.asarray((0.4, 0.6)),
            spread_costs=jnp.asarray((0.01,)),
        )

    forecast = ForecastLaw(
        ("asset:a", "asset:b"),
        jnp.asarray((0.1, 0.0)),
        jnp.eye(2),
        law=_law(),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    with pytest.raises(ValueError, match="current_weights"):
        PortfolioProblem(
            forecast,
            MeanVarianceObjective(0.0),
            PortfolioConstraints(lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)),
            problem_id="missing-current",
            decision_time_ns=2,
            impact_term=term,
        )
    with pytest.raises(ValueError, match="shape"):
        PortfolioProblem(
            forecast,
            MeanVarianceObjective(0.0),
            PortfolioConstraints(lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)),
            problem_id="bad-shape",
            decision_time_ns=2,
            current_weights=jnp.asarray((0.5, 0.5)),
            impact_term=PowerImpactTerm(jnp.asarray((0.4, 0.6, 0.2))),
        )


@pytest.mark.parametrize("exponent", (1.5, 2.0), ids=("p=1.5", "p=2.0"))
@pytest.mark.parametrize(
    "spread", (0.0, 0.02, 0.08), ids=("no-spread", "with-spread", "no-trade-spread")
)
def test_power_impact_closed_form_kkt_matches_p15_and_p20(
    exponent: float, spread: float
) -> None:
    expected = np.asarray((0.14, 0.02), dtype=np.float64)
    coeffs = np.asarray((0.35, 0.45), dtype=np.float64)
    current = np.asarray((0.5, 0.5), dtype=np.float64)
    spread_vec = None if spread == 0.0 else np.asarray((spread, spread), dtype=np.float64)
    forecast = ForecastLaw(
        ("asset:a", "asset:b"),
        jnp.asarray(expected),
        jnp.zeros((2, 2)),
        law=_law(),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    impact = PowerImpactTerm(
        jnp.asarray(coeffs),
        exponent=exponent,
        spread_costs=None if spread_vec is None else jnp.asarray(spread_vec),
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(0.0, return_weight=1.0),
        PortfolioConstraints(lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)),
        problem_id=f"impact-kkt-{exponent}-{spread}",
        decision_time_ns=2,
        current_weights=jnp.asarray(current),
        impact_term=impact,
    )
    dense_compiled = compile_portfolio_problem(problem, lowering="dense")
    sparse_compiled = compile_portfolio_problem(problem, lowering="sparse")

    assert isinstance(dense_compiled.program, ConicProgram)
    assert isinstance(sparse_compiled.program, ConicProgram)
    assert isinstance(dense_compiled.program.cone, ProductCone)
    power_cones = [
        block
        for block in dense_compiled.program.cone.cones
        if isinstance(block, PowerCone)
    ]
    assert len(power_cones) == 2
    assert all(cone.exponent == pytest.approx(1.0 / exponent) for cone in power_cones)

    policy = _clarabel_policy()
    dense_result = solve_portfolio_problem(
        dense_compiled, policy=policy, feasibility_tolerance=1e-6
    )
    sparse_result = solve_portfolio_problem(
        sparse_compiled, policy=policy, feasibility_tolerance=1e-6
    )

    # Independent closed-form KKT solution:
    # f(d) = -mu0*(0.5+d) - mu1*(0.5-d) + (c0+c1)*d^p + 2*spread*d
    # f'(d) = -(mu0 - mu1 - 2*spread) + p*(c0+c1)*d^(p-1) = 0
    edge = max((expected[0] - expected[1]) - 2.0 * spread, 0.0)
    delta_star = (edge / (exponent * float(np.sum(coeffs)))) ** (1.0 / (exponent - 1.0))
    w_star = np.asarray((0.5 + delta_star, 0.5 - delta_star), dtype=np.float64)
    obj_star = (
        -float(expected @ w_star)
        + float(np.sum(coeffs)) * (delta_star**exponent)
        + 2.0 * spread * delta_star
    )

    assert bool(dense_result.certificate.certified)
    assert bool(sparse_result.certificate.certified)
    np.testing.assert_allclose(dense_result.decision.weights, w_star, atol=2e-5)
    np.testing.assert_allclose(sparse_result.decision.weights, w_star, atol=2e-5)
    assert float(dense_result.decision.objective) == pytest.approx(obj_star, abs=1e-6)
    assert float(sparse_result.decision.objective) == pytest.approx(obj_star, abs=1e-6)


@pytest.mark.parametrize("exponent", (1.5, 2.0), ids=("p=1.5", "p=2.0"))
def test_power_impact_multi_asset_mean_variance_matches_scipy_reference(
    exponent: float,
) -> None:
    expected = np.asarray((0.12, 0.09, 0.06, 0.03), dtype=np.float64)
    covariance = np.asarray(
        (
            (0.05, 0.01, 0.005, 0.0),
            (0.01, 0.04, 0.008, 0.002),
            (0.005, 0.008, 0.03, 0.004),
            (0.0, 0.002, 0.004, 0.02),
        ),
        dtype=np.float64,
    )
    current = np.asarray((0.25, 0.25, 0.25, 0.25), dtype=np.float64)
    coeffs = np.asarray((0.15, 0.20, 0.12, 0.18), dtype=np.float64)
    spreads = np.asarray((0.004, 0.003, 0.005, 0.002), dtype=np.float64)
    risk_aversion = 2.0

    forecast = ForecastLaw(
        ("a0", "a1", "a2", "a3"),
        jnp.asarray(expected),
        jnp.asarray(covariance),
        law=_law("mv-impact"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(risk_aversion, return_weight=1.0),
        PortfolioConstraints(lower_weights=jnp.zeros(4), upper_weights=jnp.ones(4)),
        problem_id=f"mv-impact-{exponent}",
        decision_time_ns=2,
        current_weights=jnp.asarray(current),
        impact_term=PowerImpactTerm(
            jnp.asarray(coeffs),
            exponent=exponent,
            spread_costs=jnp.asarray(spreads),
        ),
    )
    compiled = compile_portfolio_problem(problem, lowering="dense")
    result = solve_portfolio_problem(
        compiled, policy=_clarabel_policy(), feasibility_tolerance=1e-6
    )
    assert bool(result.certificate.certified)

    # Independent smooth split-variable SciPy SLSQP reference:
    # w = current + u - v with u, v >= 0, sum(u - v) = 0, 0 <= w <= 1.
    def scipy_objective(uv: np.ndarray) -> float:
        u, v = uv[:4], uv[4:]
        w = current + u - v
        trade = u + v
        return float(
            risk_aversion * (w @ covariance @ w)
            - expected @ w
            + np.sum(coeffs * np.power(np.maximum(trade, 0.0), exponent))
            + np.sum(spreads * trade)
        )

    def scipy_grad(uv: np.ndarray) -> np.ndarray:
        u, v = uv[:4], uv[4:]
        w = current + u - v
        trade = np.maximum(u + v, 0.0)
        grad_w = 2.0 * risk_aversion * (covariance @ w) - expected
        grad_trade = exponent * coeffs * np.power(trade, exponent - 1.0) + spreads
        return np.concatenate((grad_w + grad_trade, -grad_w + grad_trade))

    ref = minimize(
        scipy_objective,
        np.full((8,), 0.05, dtype=np.float64),
        jac=scipy_grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 8,
        constraints=[
            {"type": "eq", "fun": lambda uv: float(np.sum(uv[:4] - uv[4:]))},
            {"type": "ineq", "fun": lambda uv: current + uv[:4] - uv[4:]},
            {"type": "ineq", "fun": lambda uv: 1.0 - (current + uv[:4] - uv[4:])},
        ],
        options={"ftol": 1e-13, "maxiter": 500},
    )
    assert ref.success
    ref_weights = current + ref.x[:4] - ref.x[4:]
    np.testing.assert_allclose(result.decision.weights, ref_weights, atol=2e-4)
    assert float(result.decision.objective) == pytest.approx(float(ref.fun), abs=1e-6)


def test_wasserstein_dro_validation_contracts() -> None:
    dro_l1 = WassersteinDROObjective(0.05, metric="l1")
    assert dro_l1.order == 1
    assert dro_l1.effective_radius == pytest.approx(0.05)

    dro_l2 = WassersteinDROObjective(0.05, metric="l2", cvar_confidence=0.75)
    assert dro_l2.order == 2
    assert dro_l2.effective_radius == pytest.approx(0.05 / np.sqrt(0.25))

    dro_w1_l2 = WassersteinDROObjective(0.05, metric="l2", order=1, cvar_confidence=0.75)
    assert dro_w1_l2.order == 1
    assert dro_w1_l2.effective_radius == pytest.approx(0.05 / 0.25)

    with pytest.raises(ValueError, match="positive"):
        WassersteinDROObjective(0.0)
    with pytest.raises(ValueError, match="positive"):
        WassersteinDROObjective(-0.02)
    with pytest.raises(TypeError, match="real"):
        WassersteinDROObjective(True)
    with pytest.raises(ValueError, match="metric"):
        WassersteinDROObjective(0.05, metric="linf")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="order"):
        WassersteinDROObjective(0.05, order=True)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="cvar_confidence"):
        WassersteinDROObjective(0.05, cvar_confidence=1.0)

    no_scenario = ForecastLaw(
        ("a", "b"),
        jnp.asarray((0.05, 0.02)),
        jnp.eye(2),
        law=_law(),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    with pytest.raises(ValueError, match="finite scenarios"):
        PortfolioProblem(
            no_scenario,
            dro_l1,
            PortfolioConstraints(),
            problem_id="no-scenarios",
            decision_time_ns=2,
        )


@pytest.mark.parametrize("metric", ("l1", "l2"), ids=("metric=l1", "metric=l2"))
def test_wasserstein_dro_expected_loss_duality_and_radius_monotonicity(
    metric: WassersteinMetric,
) -> None:
    forecast = _scenario_forecast()
    returns = np.asarray(forecast.scenario_returns, dtype=np.float64)
    probs = np.asarray(forecast.scenario_probabilities, dtype=np.float64)
    mean_returns = probs @ returns
    radii = (0.005, 0.02, 0.08, 0.25)
    objectives: list[float] = []

    for radius in radii:
        problem = PortfolioProblem(
            forecast,
            WassersteinDROObjective(
                radius, metric=metric, risk_weight=1.0, return_weight=0.0
            ),
            PortfolioConstraints(lower_weights=jnp.zeros(4), upper_weights=jnp.ones(4)),
            problem_id=f"dro-exp-{metric}-{radius}",
            decision_time_ns=2,
        )
        compiled = compile_portfolio_problem(problem, lowering="dense")
        if metric == "l1":
            assert isinstance(compiled.program, LinearProgram)
        else:
            assert isinstance(compiled.program, ConicProgram)
            assert isinstance(compiled.program.cone, ProductCone)
            assert any(
                isinstance(block, SecondOrderCone)
                for block in compiled.program.cone.cones
            )

        result = solve_portfolio_problem(
            compiled, policy=_clarabel_policy(), feasibility_tolerance=1e-6
        )
        assert bool(result.certificate.certified)
        w = np.asarray(result.decision.weights, dtype=np.float64)
        obj = float(result.decision.objective)
        objectives.append(obj)

        # Independent worst-case dual evaluation at w*:
        dual_norm = (
            float(np.max(np.abs(w))) if metric == "l1" else float(np.linalg.norm(w))
        )
        expected_worst_loss = float(-(mean_returns @ w) + radius * dual_norm)
        assert obj == pytest.approx(expected_worst_loss, abs=1e-6)

        # Independent primal adversarial shift delta with ||delta||_q <= radius:
        if metric == "l1":
            worst_idx = int(np.argmax(np.abs(w)))
            delta = np.zeros_like(w)
            delta[worst_idx] = -radius * np.sign(w[worst_idx])
            assert float(np.sum(np.abs(delta))) == pytest.approx(radius, abs=1e-12)
        else:
            delta = -radius * w / max(float(np.linalg.norm(w)), 1e-15)
            assert float(np.linalg.norm(delta)) == pytest.approx(radius, abs=1e-12)
        adversarial_loss = float(-(probs @ ((returns + delta[None, :]) @ w)))
        assert adversarial_loss == pytest.approx(obj, abs=1e-6)

        # Independent solver cross-check (LP via scipy.linprog for l1, SLSQP for l2):
        if metric == "l1":
            # Minimize -mean·w + radius*lam s.t. sum(w)=1, w>=0, w_i - lam <= 0.
            c_lp = np.concatenate(
                (-mean_returns, np.asarray((radius,), dtype=np.float64))
            )
            a_ub = np.hstack((np.eye(4), -np.ones((4, 1))))
            b_ub = np.zeros((4,), dtype=np.float64)
            a_eq = np.asarray([[1.0, 1.0, 1.0, 1.0, 0.0]], dtype=np.float64)
            b_eq = np.asarray([1.0], dtype=np.float64)
            lp_ref = linprog(
                c_lp,
                A_ub=a_ub,
                b_ub=b_ub,
                A_eq=a_eq,
                b_eq=b_eq,
                bounds=[(0.0, 1.0)] * 4 + [(0.0, None)],
                method="highs",
            )
            assert lp_ref.success
            assert lp_ref.fun is not None
            assert obj == pytest.approx(float(lp_ref.fun), abs=1e-6)
        else:
            socp_ref = minimize(
                lambda x: float(-(mean_returns @ x) + radius * np.linalg.norm(x)),
                np.full((4,), 0.25, dtype=np.float64),
                method="SLSQP",
                bounds=[(0.0, 1.0)] * 4,
                constraints=[{"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0)}],
                options={"ftol": 1e-13, "maxiter": 500},
            )
            assert socp_ref.success
            assert obj == pytest.approx(float(socp_ref.fun), abs=1e-6)

    # Strict monotonicity across strictly increasing ambiguity radii (since ||w||_* > 0 on simplex).
    assert all(
        left < right for left, right in zip(objectives, objectives[1:], strict=False)
    )


def test_wasserstein_dro_cvar_duality_w1_w2_and_scaling_invariance() -> None:
    forecast = _scenario_forecast()
    returns = np.asarray(forecast.scenario_returns, dtype=np.float64)
    probs = np.asarray(forecast.scenario_probabilities, dtype=np.float64)
    confidence = 0.75
    radius = 0.03

    cases: tuple[tuple[WassersteinMetric, Any], ...] = (
        ("l1", 1),
        ("l2", 1),
        ("l2", 2),
    )
    optimal_values: dict[tuple[str, int], float] = {}

    for metric, order in cases:
        problem = PortfolioProblem(
            forecast,
            WassersteinDROObjective(
                radius,
                metric=metric,
                order=order,
                risk_weight=1.0,
                return_weight=0.0,
                cvar_confidence=confidence,
            ),
            PortfolioConstraints(lower_weights=jnp.zeros(4), upper_weights=jnp.ones(4)),
            problem_id=f"dro-cvar-{metric}-w{order}",
            decision_time_ns=2,
        )
        compiled = compile_portfolio_problem(problem, lowering="dense")
        result = solve_portfolio_problem(
            compiled, policy=_clarabel_policy(), feasibility_tolerance=1e-6
        )
        assert bool(result.certificate.certified)
        w = np.asarray(result.decision.weights, dtype=np.float64)
        obj = float(result.decision.objective)
        optimal_values[(metric, int(order))] = obj

        # Independent worst-case CVaR evaluation: empirical CVaR + exact dual norm shift.
        empirical = _empirical_cvar(-(returns @ w), probs, confidence)
        dual_norm = (
            float(np.max(np.abs(w))) if metric == "l1" else float(np.linalg.norm(w))
        )
        tail = 1.0 - confidence
        factor = radius / (tail if order == 1 else float(np.sqrt(tail)))
        assert obj == pytest.approx(empirical + factor * dual_norm, abs=1e-6)

        # Scaling invariance check on non-unit weight/objective/constraint scales.
        scaled_problem = PortfolioProblem(
            forecast,
            problem.objective,
            problem.constraints,
            problem_id=f"dro-cvar-scaled-{metric}-w{order}",
            decision_time_ns=2,
            scaling=PortfolioScaling(
                jnp.asarray((0.5, 2.0, 0.25, 4.0)),
                objective_scale=3.0,
                constraint_scale=2.5,
            ),
        )
        scaled_compiled = compile_portfolio_problem(scaled_problem, lowering="sparse")
        scaled_result = solve_portfolio_problem(
            scaled_compiled, policy=_clarabel_policy(), feasibility_tolerance=1e-5
        )
        assert bool(scaled_result.certificate.certified)
        np.testing.assert_allclose(scaled_result.decision.weights, w, atol=2e-4)
        assert float(scaled_result.decision.objective) == pytest.approx(obj, abs=1e-5)

    # Since W_1 <= W_2, B_r^{W_2} is contained in B_r^{W_1}, so W_2 worst-case CVaR <= W_1 worst-case CVaR.
    assert optimal_values[("l2", 2)] <= optimal_values[("l2", 1)] + 1e-8


def test_wasserstein_dro_order2_scenario_tree_matches_analytic_weighted_l2() -> None:
    pytest.importorskip("clarabel")
    tree = ScenarioTree(jnp.asarray(((0, 1), (0, 2)), dtype=jnp.int32))
    returns = np.asarray(
        (((0.08, 0.02), (0.14, -0.02)), ((0.08, 0.02), (0.05, 0.05))),
        dtype=np.float64,
    )
    probs = np.asarray((0.35, 0.65), dtype=np.float64)
    radius = 0.06
    forecast = ForecastLaw(
        ("a0", "a1"),
        jnp.zeros(2, dtype=jnp.float64),
        jnp.eye(2, dtype=jnp.float64),
        law=_law("dro-w2-tree"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        scenario_returns=jnp.asarray(returns),
        scenario_probabilities=jnp.asarray(probs),
    )
    problem = PortfolioProblem(
        forecast,
        WassersteinDROObjective(radius, metric="l2", order=2),
        PortfolioConstraints(
            lower_weights=jnp.zeros(2, dtype=jnp.float64),
            upper_weights=jnp.ones(2, dtype=jnp.float64),
            scenario_tree=tree,
        ),
        problem_id="dro-w2-tree",
        decision_time_ns=2,
    )
    compiled = compile_portfolio_problem(problem, lowering="dense")
    result = solve_portfolio_problem(
        compiled, policy=_clarabel_policy(tolerance=1e-9), feasibility_tolerance=1e-6
    )
    assert bool(result.certificate.certified)
    w = np.asarray(result.decision.weights, dtype=np.float64)  # shape (2, 2, 2)
    # Nonanticipativity at root stage 0: w[0, 0] == w[1, 0].
    np.testing.assert_allclose(w[0, 0], w[1, 0], atol=1e-6)
    # Exact W_2 value: -E[r^T w] + radius * sqrt(sum_s p_s ||w_s||_2^2).
    expected_return = float(np.sum(probs[:, None, None] * returns * w))
    weighted_l2 = float(np.sqrt(np.sum(probs * np.sum(w.reshape(2, 4) ** 2, axis=1))))
    analytic_value = -expected_return + radius * weighted_l2
    assert float(result.decision.objective) == pytest.approx(analytic_value, abs=1e-6)

    # Independent SciPy SLSQP optimization over (w_root, w_s0_t1, w_s1_t1) on simplex.
    def scipy_w2_obj(x: np.ndarray) -> float:
        w0, w10, w11 = x[0], x[1], x[2]
        mat = np.asarray(
            (((w0, 1.0 - w0), (w10, 1.0 - w10)), ((w0, 1.0 - w0), (w11, 1.0 - w11))),
            dtype=np.float64,
        )
        ret = float(np.sum(probs[:, None, None] * returns * mat))
        norm = float(np.sqrt(np.sum(probs * np.sum(mat.reshape(2, 4) ** 2, axis=1))))
        return -ret + radius * norm

    ref = minimize(
        scipy_w2_obj,
        np.asarray((0.5, 0.5, 0.5), dtype=np.float64),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 3,
        options={"ftol": 1e-13, "maxiter": 500},
    )
    assert ref.success
    assert float(result.decision.objective) == pytest.approx(float(ref.fun), abs=1e-6)
    # Verify it strictly differs from the wrong W_1 max-norm upper bound when adaptive weights differ.
    wrong_w1 = -expected_return + radius * float(
        np.max(np.linalg.norm(w.reshape(2, 4), axis=1))
    )
    assert float(result.decision.objective) < wrong_w1 - 1e-4

    # Refuses unsupported order=2 ScenarioTree variants (CVaR or l1) instead of compiling wrong W_1.
    with pytest.raises(ValueError, match="Order-2 WassersteinDROObjective"):
        PortfolioProblem(
            forecast,
            WassersteinDROObjective(radius, metric="l2", order=2, cvar_confidence=0.75),
            PortfolioConstraints(scenario_tree=tree),
            problem_id="dro-w2-tree-cvar-refusal",
            decision_time_ns=2,
        )
    with pytest.raises(ValueError, match="Order-2 WassersteinDROObjective"):
        PortfolioProblem(
            forecast,
            WassersteinDROObjective(radius, metric="l1", order=2),
            PortfolioConstraints(scenario_tree=tree),
            problem_id="dro-w2-tree-l1-refusal",
            decision_time_ns=2,
        )


def test_sparse_vs_dense_parity_and_refresh_contracts() -> None:
    rng = np.random.default_rng(7)
    n_assets, n_factors = 12, 3
    loadings = rng.normal(0.0, 0.3, size=(n_assets, n_factors))
    factor_cov = np.asarray(
        ((0.04, 0.01, -0.005), (0.01, 0.03, 0.004), (-0.005, 0.004, 0.02)),
        dtype=np.float64,
    )
    idio = rng.uniform(0.01, 0.04, size=(n_assets,))
    expected = rng.normal(0.07, 0.03, size=(n_assets,))
    asset_ids = tuple(f"asset:{i}" for i in range(n_assets))
    factor_forecast = ForecastLaw(
        asset_ids,
        jnp.asarray(expected),
        law=_law("factor-parity"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        factor_loadings=jnp.asarray(loadings),
        factor_covariance=jnp.asarray(factor_cov),
        idiosyncratic_variance=jnp.asarray(idio),
    )
    assert factor_forecast.covariance is None
    assert factor_forecast.has_factor_covariance

    sector = np.zeros((2, n_assets), dtype=np.float64)
    sector[0, :6] = 1.0
    sector[1, 6:] = 1.0
    constraints = PortfolioConstraints(
        lower_weights=jnp.full((n_assets,), -0.1),
        upper_weights=jnp.full((n_assets,), 0.4),
        linear_matrix=jnp.asarray(sector),
        linear_lower=jnp.asarray((0.3, 0.3)),
        linear_upper=jnp.asarray((0.7, 0.7)),
        gross_limit=1.4,
    )
    scaling = PortfolioScaling(
        jnp.linspace(0.5, 1.5, n_assets),
        objective_scale=2.0,
        constraint_scale=1.5,
    )
    benchmark = np.full((n_assets,), 1.0 / n_assets, dtype=np.float64)
    impact_n = 4
    impact_forecast = ForecastLaw(
        tuple(f"imp:{i}" for i in range(impact_n)),
        jnp.asarray(expected[:impact_n]),
        law=_law("factor-impact-parity"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        factor_loadings=jnp.asarray(loadings[:impact_n]),
        factor_covariance=jnp.asarray(factor_cov),
        idiosyncratic_variance=jnp.asarray(idio[:impact_n]),
    )
    problems = (
        PortfolioProblem(
            factor_forecast,
            MeanVarianceObjective(2.0, return_weight=1.0),
            constraints,
            problem_id="parity-factor-mv",
            decision_time_ns=2,
            scaling=scaling,
        ),
        PortfolioProblem(
            factor_forecast,
            TrackingErrorObjective(
                jnp.asarray(benchmark), tracking_aversion=1.5, return_weight=0.5
            ),
            constraints,
            problem_id="parity-factor-te",
            decision_time_ns=2,
            scaling=scaling,
        ),
        PortfolioProblem(
            impact_forecast,
            MeanVarianceObjective(1.5, return_weight=1.0),
            PortfolioConstraints(
                lower_weights=jnp.zeros(impact_n),
                upper_weights=jnp.full((impact_n,), 0.6),
            ),
            problem_id="parity-factor-impact",
            decision_time_ns=2,
            current_weights=jnp.full((impact_n,), 1.0 / impact_n),
            impact_term=PowerImpactTerm(
                jnp.full((impact_n,), 0.25),
                exponent=1.5,
                spread_costs=jnp.full((impact_n,), 0.002),
            ),
        ),
    )

    policy = _clarabel_policy()
    for problem in problems:
        dense = compile_portfolio_problem(problem, lowering="dense")
        sparse = compile_portfolio_problem(problem, lowering="sparse")
        assert dense.plan.lowering == "dense"
        assert sparse.plan.lowering == "sparse"
        assert isinstance(sparse.program, ConicProgram)
        assert sparse.program.constraint_is_sparse
        assert sparse.program.quadratic_is_sparse
        assert isinstance(sparse.program.constraint_matrix, SparseCoordinateOperator)
        assert isinstance(sparse.program.quadratic, SparseCoordinateOperator)

        dense_res = solve_portfolio_problem(
            dense, policy=policy, feasibility_tolerance=1e-5
        )
        sparse_res = solve_portfolio_problem(
            sparse, policy=policy, feasibility_tolerance=1e-5
        )
        assert bool(dense_res.certificate.certified)
        assert bool(sparse_res.certificate.certified)
        np.testing.assert_allclose(
            sparse_res.decision.weights, dense_res.decision.weights, atol=1e-5
        )
        assert float(sparse_res.decision.objective) == pytest.approx(
            float(dense_res.decision.objective), abs=1e-5
        )

    # Numeric refresh preserves sparse lowering; structural changes are refused.
    mv_problem = problems[0]
    sparse_compiled = compile_portfolio_problem(mv_problem, lowering="sparse")
    numeric_updated = PortfolioProblem(
        ForecastLaw(
            asset_ids,
            jnp.asarray(expected * 1.1),
            law=_law("factor-parity"),
            as_of_time_ns=1,
            available_time_ns=2,
            evidence=_evidence(),
            factor_loadings=jnp.asarray(loadings * 0.9),
            factor_covariance=jnp.asarray(factor_cov * 1.2),
            idiosyncratic_variance=jnp.asarray(idio * 1.05),
        ),
        MeanVarianceObjective(2.5, return_weight=1.0),
        constraints,
        problem_id="parity-factor-mv",
        decision_time_ns=2,
        scaling=scaling,
    )
    refreshed = refresh_portfolio_compilation(sparse_compiled, numeric_updated)
    assert refreshed.plan.lowering == "sparse"
    assert int(refreshed.numeric_version) == 1
    assert isinstance(refreshed.program, ConicProgram)
    assert refreshed.program.constraint_is_sparse

    with pytest.raises(ValueError, match="lowering"):
        compile_portfolio_problem(
            mv_problem,
            lowering="coo",  # ty: ignore[invalid-argument-type]
        )


def _build_500_asset_factor_portfolio() -> tuple[PortfolioProblem, np.ndarray, int, int]:
    rng = np.random.default_rng(123)
    n_assets, n_factors = 500, 5
    asset_ids = tuple(f"equity:{i:04d}" for i in range(n_assets))
    loadings = rng.normal(0.0, 0.25, size=(n_assets, n_factors))
    factor_cov = np.diag(np.asarray((0.05, 0.04, 0.03, 0.025, 0.02), dtype=np.float64))
    idio = rng.uniform(0.01, 0.05, size=(n_assets,))
    expected = rng.normal(0.08, 0.03, size=(n_assets,))

    # Construct 5 disjoint sector exposure rows (each covers 100 assets).
    sector = np.zeros((5, n_assets), dtype=np.float64)
    for group in range(5):
        sector[group, group * 100 : (group + 1) * 100] = 1.0

    forecast = ForecastLaw(
        asset_ids,
        jnp.asarray(expected),
        law=_law("scale-500"),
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
            lower_weights=jnp.zeros(n_assets),
            upper_weights=jnp.full((n_assets,), 0.05),
            linear_matrix=jnp.asarray(sector),
            linear_lower=jnp.full((5,), 0.1),
            linear_upper=jnp.full((5,), 0.35),
        ),
        problem_id="scale-500-mv",
        decision_time_ns=2,
    )
    return problem, sector, n_assets, n_factors


def test_sparse_500_asset_factor_portfolio_compiles_and_solves() -> None:
    rng = np.random.default_rng(123)
    problem, sector, n_assets, n_factors = _build_500_asset_factor_portfolio()
    compiled = compile_portfolio_problem(problem, lowering="sparse")
    assert isinstance(compiled.program, ConicProgram)
    assert isinstance(compiled.program.constraint_matrix, SparseCoordinateOperator)
    assert isinstance(compiled.program.quadratic, SparseCoordinateOperator)

    # Verify O(N*K) sparsity: far below dense N^2 = 250,000 entries.
    constraint_nnz = compiled.program.constraint_matrix.sparse_storage().nnz
    quadratic_nnz = compiled.program.quadratic.sparse_storage().nnz
    assert constraint_nnz < 5_000
    assert quadratic_nnz == n_assets + n_factors * n_factors

    native_result = solve_portfolio_problem(
        compiled,
        policy=_native_conic_policy(tolerance=1e-7, steps=80, newton="factorized"),
        feasibility_tolerance=1e-5,
    )
    assert bool(native_result.certificate.certified)
    weights = np.asarray(native_result.decision.weights, dtype=np.float64)
    assert float(np.sum(weights)) == pytest.approx(1.0, abs=1e-6)
    assert float(np.min(weights)) >= -1e-6
    assert float(np.max(weights)) <= 0.05 + 1e-6
    sector_exposures = sector @ weights
    assert bool(np.all(sector_exposures >= 0.1 - 1e-6))
    assert bool(np.all(sector_exposures <= 0.35 + 1e-6))

    # Also verify 1,500-asset factor + PowerImpactTerm sparse compilation avoids O(N^2).
    big_n, big_k = 1_500, 8
    big_forecast = ForecastLaw(
        tuple(f"u:{i}" for i in range(big_n)),
        jnp.zeros((big_n,), dtype=jnp.float64),
        law=_law("scale-1500"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        factor_loadings=jnp.asarray(rng.normal(0.0, 0.1, size=(big_n, big_k))),
        factor_covariance=jnp.eye(big_k, dtype=jnp.float64) * 0.02,
        idiosyncratic_variance=jnp.full((big_n,), 0.01, dtype=jnp.float64),
    )
    big_problem = PortfolioProblem(
        big_forecast,
        MeanVarianceObjective(1.0, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(big_n),
            upper_weights=jnp.full((big_n,), 0.02),
        ),
        problem_id="scale-1500-impact",
        decision_time_ns=2,
        current_weights=jnp.full((big_n,), 1.0 / big_n),
        impact_term=PowerImpactTerm(jnp.full((big_n,), 0.1), exponent=1.5),
    )
    big_compiled = compile_portfolio_problem(big_problem, lowering="sparse")
    assert isinstance(big_compiled.program, ConicProgram)
    assert isinstance(big_compiled.program.constraint_matrix, SparseCoordinateOperator)
    assert isinstance(big_compiled.program.quadratic, SparseCoordinateOperator)
    assert big_compiled.program.constraint_matrix.sparse_storage().nnz < 20_000
    assert big_compiled.program.quadratic.sparse_storage().nnz == big_n + big_k * big_k


def test_sparse_500_asset_factor_portfolio_clarabel_parity() -> None:
    clarabel_policy = _clarabel_policy(tolerance=1e-7)
    problem, sector, _, _ = _build_500_asset_factor_portfolio()
    compiled = compile_portfolio_problem(problem, lowering="sparse")
    native_result = solve_portfolio_problem(
        compiled,
        policy=_native_conic_policy(tolerance=1e-7, steps=80, newton="factorized"),
        feasibility_tolerance=1e-5,
    )
    clarabel_result = solve_portfolio_problem(
        compiled,
        policy=clarabel_policy,
        feasibility_tolerance=1e-5,
    )
    assert bool(native_result.certificate.certified)
    assert bool(clarabel_result.certificate.certified)
    np.testing.assert_allclose(
        native_result.decision.weights, clarabel_result.decision.weights, atol=1e-4
    )
    assert float(native_result.decision.objective) == pytest.approx(
        float(clarabel_result.decision.objective), abs=1e-5
    )
    weights = np.asarray(clarabel_result.decision.weights, dtype=np.float64)
    assert float(np.sum(weights)) == pytest.approx(1.0, abs=1e-6)
    assert float(np.min(weights)) >= -1e-6
    assert float(np.max(weights)) <= 0.05 + 1e-6
    sector_exposures = sector @ weights
    assert bool(np.all(sector_exposures >= 0.1 - 1e-6))
    assert bool(np.all(sector_exposures <= 0.35 + 1e-6))


def _dispatch_lp_qp_problems() -> tuple[PortfolioProblem, PortfolioProblem]:
    scenario_forecast = _scenario_forecast()
    lp_problem = PortfolioProblem(
        scenario_forecast,
        CVaRObjective(0.75, risk_weight=1.0, return_weight=0.2),
        PortfolioConstraints(lower_weights=jnp.zeros(4), upper_weights=jnp.ones(4)),
        problem_id="dispatch-lp",
        decision_time_ns=2,
    )
    two_asset = ForecastLaw(
        ("asset:a", "asset:b"),
        jnp.zeros(2),
        jnp.asarray(((1.0, 0.0), (0.0, 4.0))),
        law=_law("dispatch-qp-law"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )
    qp_problem = PortfolioProblem(
        two_asset,
        MeanVarianceObjective(1.0, return_weight=0.0),
        PortfolioConstraints(lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)),
        problem_id="dispatch-qp",
        decision_time_ns=2,
    )
    return lp_problem, qp_problem


def _dispatch_mip_forecast() -> ForecastLaw:
    return ForecastLaw(
        ("a0", "a1", "a2"),
        jnp.asarray((0.12, 0.08, 0.02)),
        jnp.zeros((3, 3)),
        law=_law("dispatch-mip-law"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
    )


def test_solve_portfolio_problem_dispatch_across_lp_qp_conic_and_mip() -> None:
    lp_problem, qp_problem = _dispatch_lp_qp_problems()

    # 1. LP route (CVaRObjective) with default DensePrimalDualQP and NativeHomogeneousConic.
    lp_compiled = compile_portfolio_problem(lp_problem)
    assert isinstance(lp_compiled.program, LinearProgram)
    lp_default = solve_portfolio_problem(lp_compiled, feasibility_tolerance=1e-5)
    lp_native = solve_portfolio_problem(
        lp_compiled,
        policy=_native_conic_policy(tolerance=1e-7, steps=100),
        feasibility_tolerance=1e-5,
    )
    assert bool(lp_default.certificate.certified)
    assert bool(lp_native.certificate.certified)
    assert float(lp_default.decision.objective) == pytest.approx(
        float(lp_native.decision.objective), abs=1e-5
    )

    # 2. QP route (MeanVarianceObjective) across DensePrimalDualQP and NativeHomogeneousConic.
    qp_compiled = compile_portfolio_problem(qp_problem)
    assert isinstance(qp_compiled.program, QuadraticProgram)
    qp_policies: tuple[ConvexSolvePolicy | None, ...] = (
        None,
        ConvexSolvePolicy(DensePrimalDualQP()),
        _native_conic_policy(tolerance=1e-7, steps=80),
    )
    for qp_policy in qp_policies:
        qp_res = solve_portfolio_problem(
            qp_compiled, policy=qp_policy, feasibility_tolerance=2e-5
        )
        assert bool(qp_res.certificate.certified)
        np.testing.assert_allclose(
            qp_res.decision.weights, jnp.asarray((0.8, 0.2)), atol=2e-4
        )

    # 3. Conic route with NativeHomogeneousConic + refusal of DensePrimalDualQP.
    sparse_qp = compile_portfolio_problem(qp_problem, lowering="sparse")
    assert isinstance(sparse_qp.program, ConicProgram)
    conic_native = solve_portfolio_problem(
        sparse_qp,
        policy=_native_conic_policy(tolerance=1e-7, steps=80, newton="factorized"),
        feasibility_tolerance=2e-5,
    )
    assert bool(conic_native.certificate.certified)
    np.testing.assert_allclose(
        conic_native.decision.weights, jnp.asarray((0.8, 0.2)), atol=2e-4
    )
    with pytest.raises(ValueError, match="conic"):
        solve_portfolio_problem(sparse_qp, policy=ConvexSolvePolicy(DensePrimalDualQP()))
    with pytest.raises(TypeError, match="ConvexSolvePolicy"):
        solve_portfolio_problem(sparse_qp, policy=MixedIntegerSolvePolicy())

    # 4. MIP route via NativeMixedIntegerBranchAndBound (lot + cardinality).
    mip_problem = PortfolioProblem(
        _dispatch_mip_forecast(),
        MeanVarianceObjective(0.0, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(3),
            upper_weights=jnp.asarray((0.75, 0.75, 0.75)),
            lot_sizes=jnp.asarray((0.25, 0.25, 0.25)),
            maximum_cardinality=2,
        ),
        problem_id="dispatch-mip-bnb",
        decision_time_ns=2,
    )
    mip_compiled = compile_portfolio_problem(mip_problem)
    assert isinstance(mip_compiled.program, MixedIntegerProgram)
    bnb_policy = MixedIntegerSolvePolicy(NativeMixedIntegerBranchAndBound())
    mip_result = solve_portfolio_problem(
        mip_compiled, policy=bnb_policy, feasibility_tolerance=1e-5
    )
    assert bool(mip_result.certificate.certified)
    np.testing.assert_allclose(
        mip_result.decision.weights, jnp.asarray((0.75, 0.25, 0.0)), atol=1e-6
    )
    np.testing.assert_array_equal(mip_result.decision.lot_counts, jnp.asarray((3, 1, 0)))
    with pytest.raises(TypeError, match="MixedIntegerSolvePolicy"):
        solve_portfolio_problem(mip_compiled, policy=ConvexSolvePolicy())


def test_solve_portfolio_problem_clarabel_dispatch_parity_across_lp_qp_and_conic() -> (
    None
):
    clarabel_policy = _clarabel_policy()
    lp_problem, qp_problem = _dispatch_lp_qp_problems()

    # 1. LP parity against native default and NativeHomogeneousConic.
    lp_compiled = compile_portfolio_problem(lp_problem)
    lp_default = solve_portfolio_problem(lp_compiled, feasibility_tolerance=1e-5)
    lp_native = solve_portfolio_problem(
        lp_compiled,
        policy=_native_conic_policy(tolerance=1e-7, steps=100),
        feasibility_tolerance=1e-5,
    )
    lp_clarabel = solve_portfolio_problem(
        lp_compiled, policy=clarabel_policy, feasibility_tolerance=1e-5
    )
    assert bool(lp_clarabel.certificate.certified)
    assert float(lp_default.decision.objective) == pytest.approx(
        float(lp_clarabel.decision.objective), abs=1e-5
    )
    assert float(lp_native.decision.objective) == pytest.approx(
        float(lp_clarabel.decision.objective), abs=1e-5
    )

    # 2. QP route via ClarabelInteriorPoint.
    qp_compiled = compile_portfolio_problem(qp_problem)
    qp_clarabel = solve_portfolio_problem(
        qp_compiled, policy=clarabel_policy, feasibility_tolerance=2e-5
    )
    assert bool(qp_clarabel.certificate.certified)
    np.testing.assert_allclose(
        qp_clarabel.decision.weights, jnp.asarray((0.8, 0.2)), atol=2e-4
    )

    # 3. Sparse conic route via ClarabelInteriorPoint.
    sparse_qp = compile_portfolio_problem(qp_problem, lowering="sparse")
    conic_clarabel = solve_portfolio_problem(
        sparse_qp, policy=clarabel_policy, feasibility_tolerance=2e-5
    )
    assert bool(conic_clarabel.certificate.certified)
    np.testing.assert_allclose(
        conic_clarabel.decision.weights, jnp.asarray((0.8, 0.2)), atol=2e-4
    )


def test_solve_portfolio_problem_conic_mip_outer_approximation_with_clarabel() -> None:
    clarabel_policy = _clarabel_policy(tolerance=1e-7)
    conic_mip_problem = PortfolioProblem(
        _dispatch_mip_forecast(),
        MeanVarianceObjective(0.0, return_weight=1.0),
        PortfolioConstraints(
            lower_weights=jnp.zeros(3),
            upper_weights=jnp.asarray((0.75, 0.75, 0.75)),
            lot_sizes=jnp.asarray((0.25, 0.25, 0.25)),
            maximum_cardinality=2,
            robust=(
                RobustSOCConstraint(
                    jnp.zeros(3),
                    jnp.eye(3),
                    radius=1.0,
                    bound=0.72,
                    constraint_id="l2-concentration",
                ),
            ),
        ),
        problem_id="dispatch-mip-oa",
        decision_time_ns=2,
    )
    conic_mip_compiled = compile_portfolio_problem(conic_mip_problem)
    assert isinstance(conic_mip_compiled.program, MixedIntegerProgram)
    assert isinstance(conic_mip_compiled.program.relaxation, ConicProgram)
    oa_policy = MixedIntegerSolvePolicy(
        ConicOuterApproximation(
            conic=clarabel_policy,
            maximum_rounds=20,
        )
    )
    oa_result = solve_portfolio_problem(
        conic_mip_compiled, policy=oa_policy, feasibility_tolerance=1e-5
    )
    assert bool(oa_result.certificate.certified)
    # (0.75, 0.25, 0) violates ||w||_2 <= 0.72 (0.7906 > 0.72); unique optimal lot vector is (0.50, 0.50, 0) (0.7071 <= 0.72).
    np.testing.assert_allclose(
        oa_result.decision.weights, jnp.asarray((0.50, 0.50, 0.0)), atol=1e-5
    )


def test_solve_portfolio_problem_refuses_absent_mpax_explicitly() -> None:
    if mpax_availability().available:
        pytest.skip(
            "MPAX is installed in this environment; refusal path applies when absent."
        )

    forecast = _scenario_forecast()
    lp_problem = PortfolioProblem(
        forecast,
        WassersteinDROObjective(0.02, metric="l1"),
        PortfolioConstraints(lower_weights=jnp.zeros(4), upper_weights=jnp.ones(4)),
        problem_id="mpax-refusal",
        decision_time_ns=2,
    )
    dense_lp = compile_portfolio_problem(lp_problem, lowering="dense")
    sparse_lp = compile_portfolio_problem(lp_problem, lowering="sparse")

    with pytest.raises(BackendUnavailableError):
        solve_portfolio_problem(
            dense_lp,
            policy=ConvexSolvePolicy(MPAXr2HPDHG()),
        )
    with pytest.raises(BackendUnavailableError):
        solve_portfolio_problem(
            sparse_lp,
            policy=ConvexSolvePolicy(MPAXr2HPDHG(representation="sparse")),
        )
    with pytest.raises(BackendUnavailableError):
        solve_portfolio_problem(
            dense_lp,
            policy=ConvexSolvePolicy(MPAXraPDHG()),
        )


def test_sparse_decode_evaluates_objective_without_densification() -> None:
    forecast = ForecastLaw(
        ("a", "b"),
        jnp.asarray((0.05, 0.02)),
        law=_law("decode-sparse"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        factor_loadings=jnp.asarray(((0.5,), (0.5,))),
        factor_covariance=jnp.asarray(((0.04,),)),
        idiosyncratic_variance=jnp.asarray((0.01, 0.04)),
    )
    problem = PortfolioProblem(
        forecast,
        MeanVarianceObjective(1.0, return_weight=1.0),
        PortfolioConstraints(lower_weights=jnp.zeros(2), upper_weights=jnp.ones(2)),
        problem_id="decode-sparse",
        decision_time_ns=2,
    )
    compiled = compile_portfolio_problem(problem, lowering="sparse")
    # w = (0.6, 0.4), factor exposure y = 0.5*0.6 + 0.5*0.4 = 0.5
    primal = jnp.asarray((0.6, 0.4, 0.5))
    decoded = decode_portfolio_decision(
        compiled, primal, structure_id=compiled.plan.structure_id
    )
    expected_obj = (
        0.01 * 0.6**2 + 0.04 * 0.4**2 + 0.04 * 0.5**2 - (0.05 * 0.6 + 0.02 * 0.4)
    )
    assert float(decoded.objective) == pytest.approx(expected_obj, abs=1e-12)
