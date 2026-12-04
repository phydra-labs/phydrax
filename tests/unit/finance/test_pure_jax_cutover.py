#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from math import isfinite, log1p, pi

from phydrax import config as pxconfig


pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

from phydrax.dynamics import TimeGrid
from phydrax.finance.core import (
    AssetReference,
    Currency,
    CurrencyAmount,
    FinanceEvidenceBinding,
    FinancialIdentifier,
    FinancialTimestamp,
    PhysicalLaw,
    PricingLaw,
    TemporalAdmissibilityPolicy,
)
from phydrax.finance.econometrics._datasets import PreparedPointInTimePanel
from phydrax.finance.econometrics._returns import (
    compute_realized_measures,
    compute_returns,
    CorporateActionBinding,
    RealizedMeasureDefinition,
    RealizedMeasureKind,
    ReturnDefinition,
    ReturnResult,
)
from phydrax.finance.execution._impact import (
    AlmgrenChrissModel,
    diagnose_transient_manipulation,
    obizhaeva_wang_path,
    ObizhaevaWangModel,
    solve_almgren_chriss_schedule,
    transient_impact_path,
    TransientPropagatorModel,
)
from phydrax.finance.market._lineage import DataLineage
from phydrax.finance.market._status import MarketStatus
from phydrax.finance.market._transforms import (
    CorporateAction,
    CorporateActionKind,
    CorporateActionSeries,
    realized_measure,
    RealizedMeasureKind as MarketRealizedMeasureKind,
    ReturnBatch,
    ReturnKind as MarketReturnKind,
)
from phydrax.finance.models._rates import (
    CIRModel,
    CIRPlusPlusModel,
    FiniteFactorHJMModel,
    HullWhiteModel,
    LiborMarketModel,
    LMMMeasure,
    simulate_hjm_paths,
    simulate_lmm_paths,
    simulate_short_rate_paths,
    VasicekModel,
)
from phydrax.finance.portfolio._constraints import (
    PortfolioConstraints,
    RobustSOCConstraint,
)
from phydrax.finance.portfolio._ledger import (
    CashBalance,
    Holding,
    LedgerTrade,
    PortfolioLedger,
)
from phydrax.finance.portfolio._objectives import (
    BlackLittermanObjective,
    CVaRObjective,
    DrawdownRiskObjective,
    EVaRObjective,
    FiniteScenarioKellyObjective,
    KLDivergenceRobustObjective,
    MeanVarianceObjective,
    PortfolioObjective,
    SpectralRiskObjective,
    TrackingErrorObjective,
)
from phydrax.finance.portfolio._problem import ForecastLaw, PortfolioProblem
from phydrax.finance.portfolio._replay import (
    PortfolioReplayMarket,
    replay_self_financing,
    ReplayCostInputs,
)
from phydrax.finance.risk._measures import (
    cvar_atoms,
    drawdown_risk,
    entropic_value_at_risk,
    expected_shortfall,
    gaussian_var_es,
    historical_var_es,
    kelly_risk,
    spectral_risk,
    value_at_risk,
)
from phydrax.stochastic import WienerRealization


_DYNAMIC_ERRORS = (ValueError, eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError)


def _central_fd(
    fn: Callable[[Array], Array], x: Array, /, *, eps: float = 1.0e-6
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


def _physical_law(name: str = "physical") -> PhysicalLaw:
    return PhysicalLaw(name, "synthetic-physical", "factors", "daily")


def _pricing_law(layout: str = "rate-layout", measure: str = "Q") -> PricingLaw:
    return PricingLaw(
        "pricing-law",
        "synthetic-pricing",
        layout,
        "market-filtration",
        measure,
        "cash-account",
        "uncollateralized",
    )


def _evidence() -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(("data",), ("model",), ("numerics",), ("use",))


# ---------------------------------------------------------------------------
# 1. Risk measures: pure-JAX jit, grad, finite-difference, and refusals
# ---------------------------------------------------------------------------


def test_cvar_atoms_and_expected_shortfall_jit_grad_and_finite_difference() -> None:
    losses = jnp.asarray([1.8, -0.4, 3.2, 0.5, 2.1], dtype=jnp.float64)
    probabilities = jnp.asarray([0.15, 0.25, 0.1, 0.3, 0.2], dtype=jnp.float64)
    confidence = 0.65

    eager = cvar_atoms(losses, probabilities, confidence)
    jitted = jax.jit(lambda loss, prob: cvar_atoms(loss, prob, confidence))(
        losses, probabilities
    )

    np.testing.assert_allclose(jitted.tail_weights, eager.tail_weights, rtol=1e-13)
    np.testing.assert_allclose(jitted.value_at_risk, eager.value_at_risk, rtol=1e-13)
    np.testing.assert_allclose(
        jitted.expected_shortfall, eager.expected_shortfall, rtol=1e-13
    )
    np.testing.assert_allclose(
        value_at_risk(losses, probabilities, confidence),
        eager.value_at_risk,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        expected_shortfall(losses, probabilities, confidence),
        eager.expected_shortfall,
        rtol=1e-13,
    )
    hist = jax.jit(
        lambda loss, prob: historical_var_es(loss, prob, confidence, _physical_law())
    )(losses, probabilities)
    np.testing.assert_allclose(hist.expected_shortfall, eager.expected_shortfall)

    def es_of_loss(loss: Array) -> Array:
        return expected_shortfall(loss, probabilities, confidence)

    grad_loss = jax.jit(jax.grad(es_of_loss))(losses)
    fd_loss = _central_fd(es_of_loss, losses)
    np.testing.assert_allclose(grad_loss, eager.tail_weights, atol=1e-12)
    np.testing.assert_allclose(grad_loss, fd_loss, rtol=1e-7, atol=1e-8)

    # Differentiate w.r.t. softmax-parameterized probabilities (staying on simplex).
    logits = jnp.asarray([0.2, 0.7, -0.3, 0.9, 0.4], dtype=jnp.float64)

    def es_of_logits(raw: Array) -> Array:
        probs = jax.nn.softmax(raw)
        return expected_shortfall(losses, probs, confidence)

    grad_logits = jax.jit(jax.grad(es_of_logits))(logits)
    fd_logits = _central_fd(es_of_logits, logits)
    np.testing.assert_allclose(grad_logits, fd_logits, rtol=1e-6, atol=1e-7)


def test_entropic_value_at_risk_jit_grad_degenerate_and_finite_difference() -> None:
    law = _physical_law()
    losses = jnp.asarray([-0.5, 0.2, 1.4, 2.7, 4.1], dtype=jnp.float64)
    probabilities = jnp.asarray([0.2, 0.3, 0.25, 0.15, 0.1], dtype=jnp.float64)
    confidence = 0.7

    eager = entropic_value_at_risk(losses, probabilities, confidence, law)
    jitted = jax.jit(
        lambda loss, prob: entropic_value_at_risk(loss, prob, confidence, law)
    )(losses, probabilities)

    np.testing.assert_allclose(jitted.value, eager.value, rtol=1e-13)
    np.testing.assert_allclose(
        jitted.optimal_temperature, eager.optimal_temperature, rtol=1e-13
    )

    # Verify KKT optimality condition: KL(q(tau*) || p) == -log(1 - alpha)
    tau = float(np.asarray(eager.optimal_temperature))
    radius = -log1p(-confidence)
    loss_np = np.asarray(losses)
    prob_np = np.asarray(probabilities)
    shifted = (loss_np - np.max(loss_np)) / tau
    tilted = prob_np * np.exp(shifted)
    tilted /= np.sum(tilted)
    kl = float(np.sum(tilted * np.log(tilted / prob_np)))
    assert kl == pytest.approx(radius, rel=1e-10, abs=1e-11)

    # Verify Envelope Theorem gradient matches tilted probabilities AND finite differences.
    def evar_of_loss(loss: Array) -> Array:
        return entropic_value_at_risk(loss, probabilities, confidence, law).value

    grad_loss = jax.jit(jax.grad(evar_of_loss))(losses)
    fd_loss = _central_fd(evar_of_loss, losses)
    np.testing.assert_allclose(grad_loss, tilted, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(grad_loss, fd_loss, rtol=1e-6, atol=1e-7)

    # Gradient w.r.t. simplex-parameterized probabilities.
    logits = jnp.asarray([0.1, 0.5, 0.3, -0.2, -0.6], dtype=jnp.float64)

    def evar_of_logits(raw: Array) -> Array:
        return entropic_value_at_risk(losses, jax.nn.softmax(raw), confidence, law).value

    grad_logits = jax.jit(jax.grad(evar_of_logits))(logits)
    fd_logits = _central_fd(evar_of_logits, logits)
    np.testing.assert_allclose(grad_logits, fd_logits, rtol=1e-5, atol=1e-6)

    # Degenerate constant losses: finite value, inf temperature, NaN-free gradient.
    constant = jnp.asarray([2.5, 2.5, 2.5], dtype=jnp.float64)
    uniform = jnp.asarray([0.2, 0.3, 0.5], dtype=jnp.float64)
    deg = jax.jit(lambda x: entropic_value_at_risk(x, uniform, confidence, law))(constant)
    assert float(deg.value) == pytest.approx(2.5)
    assert bool(jnp.isposinf(deg.optimal_temperature))
    deg_grad = jax.jit(
        jax.grad(lambda x: entropic_value_at_risk(x, uniform, confidence, law).value)
    )(constant)
    assert bool(jnp.all(jnp.isfinite(deg_grad)))
    np.testing.assert_allclose(deg_grad, uniform, atol=1e-12)

    # Zero-probability atom must not poison gradients with NaN.
    with_zero_prob = jnp.asarray([0.5, 0.5, 0.0], dtype=jnp.float64)
    zero_losses = jnp.asarray([1.0, 3.0, 100.0], dtype=jnp.float64)
    zero_grad = jax.jit(
        jax.grad(lambda x: entropic_value_at_risk(x, with_zero_prob, 0.4, law).value)
    )(zero_losses)
    assert bool(jnp.all(jnp.isfinite(zero_grad)))
    assert float(zero_grad[2]) == 0.0

    # High-confidence boundary regime (radius > -log(p_max)): approaches max loss cleanly.
    boundary = jax.jit(lambda x: entropic_value_at_risk(x, probabilities, 0.99, law))(
        losses
    )
    assert float(boundary.value) == pytest.approx(float(jnp.max(losses)), rel=1e-6)
    boundary_grad = jax.jit(
        jax.grad(lambda x: entropic_value_at_risk(x, probabilities, 0.99, law).value)
    )(losses)
    assert bool(jnp.all(jnp.isfinite(boundary_grad)))


def test_spectral_risk_jit_grad_and_finite_difference() -> None:
    losses = jnp.asarray([0.4, -0.2, 2.3, 1.1, 3.5], dtype=jnp.float64)
    probabilities = jnp.asarray([0.2, 0.25, 0.15, 0.2, 0.2], dtype=jnp.float64)
    confidences = jnp.asarray([0.5, 0.72, 0.88], dtype=jnp.float64)
    weights = jnp.asarray([0.25, 0.35, 0.40], dtype=jnp.float64)

    eager = spectral_risk(losses, probabilities, confidences, weights)
    jitted = jax.jit(spectral_risk)(losses, probabilities, confidences, weights)
    np.testing.assert_allclose(jitted, eager, rtol=1e-13)

    expected_mix = sum(
        float(w) * float(expected_shortfall(losses, probabilities, float(c)))
        for c, w in zip(np.asarray(confidences), np.asarray(weights), strict=True)
    )
    assert float(jitted) == pytest.approx(expected_mix, rel=1e-13)

    grad_loss = jax.jit(
        jax.grad(lambda x: spectral_risk(x, probabilities, confidences, weights))
    )(losses)
    fd_loss = _central_fd(
        lambda x: spectral_risk(x, probabilities, confidences, weights), losses
    )
    np.testing.assert_allclose(grad_loss, fd_loss, rtol=1e-7, atol=1e-8)

    grad_conf = jax.jit(
        jax.grad(lambda c: spectral_risk(losses, probabilities, c, weights))
    )(confidences)
    fd_conf = _central_fd(
        lambda c: spectral_risk(losses, probabilities, c, weights), confidences
    )
    np.testing.assert_allclose(grad_conf, fd_conf, rtol=1e-6, atol=1e-7)

    w_logits = jnp.asarray([0.1, 0.4, 0.6], dtype=jnp.float64)

    def spec_of_w(raw: Array) -> Array:
        return spectral_risk(losses, probabilities, confidences, jax.nn.softmax(raw))

    np.testing.assert_allclose(
        jax.jit(jax.grad(spec_of_w))(w_logits),
        _central_fd(spec_of_w, w_logits),
        rtol=1e-6,
        atol=1e-7,
    )


def test_kelly_gaussian_and_drawdown_risk_jit_grad_and_parity() -> None:
    law = _physical_law()
    returns = jnp.asarray([0.08, -0.04, 0.15, -0.10], dtype=jnp.float64)
    probabilities = jnp.asarray([0.3, 0.25, 0.25, 0.2], dtype=jnp.float64)

    kelly_eager = kelly_risk(returns, probabilities, law)
    kelly_jitted = jax.jit(lambda r, p: kelly_risk(r, p, law))(returns, probabilities)
    np.testing.assert_allclose(
        kelly_jitted.expected_log_growth, kelly_eager.expected_log_growth, rtol=1e-13
    )
    kelly_grad = jax.jit(
        jax.grad(lambda r: kelly_risk(r, probabilities, law).expected_log_growth)
    )(returns)
    np.testing.assert_allclose(kelly_grad, probabilities / (1.0 + returns), rtol=1e-12)
    np.testing.assert_allclose(
        kelly_grad,
        _central_fd(
            lambda r: kelly_risk(r, probabilities, law).expected_log_growth, returns
        ),
        rtol=1e-6,
        atol=1e-7,
    )

    # Gaussian VaR/ES jit + grad
    mean = jnp.asarray(0.5, dtype=jnp.float64)
    std = jnp.asarray(1.2, dtype=jnp.float64)
    g_jit = jax.jit(lambda m, s: gaussian_var_es(m, s, 0.95, law))(mean, std)
    g_eager = gaussian_var_es(mean, std, 0.95, law)
    np.testing.assert_allclose(g_jit.value_at_risk, g_eager.value_at_risk, rtol=1e-13)
    np.testing.assert_allclose(
        g_jit.expected_shortfall, g_eager.expected_shortfall, rtol=1e-13
    )
    g_grad_m, g_grad_s = jax.jit(
        jax.grad(
            lambda m, s: gaussian_var_es(m, s, 0.95, law).expected_shortfall,
            argnums=(0, 1),
        )
    )(mean, std)
    assert float(g_grad_m) == pytest.approx(1.0, rel=1e-12)
    assert float(g_grad_s) == pytest.approx(
        float((g_eager.expected_shortfall - mean) / std), rel=1e-12
    )

    # Drawdown risk 1D and 2D jit + grad + exact duration parity
    wealth_1d = jnp.asarray(
        [100.0, 120.0, 96.0, 108.0, 84.0, 125.0, 110.0], dtype=jnp.float64
    )
    dd_eager = drawdown_risk(wealth_1d)
    dd_jit = jax.jit(drawdown_risk)(wealth_1d)
    np.testing.assert_allclose(dd_jit.drawdown, dd_eager.drawdown, rtol=1e-13)
    assert float(dd_jit.maximum_drawdown) == pytest.approx(
        (120.0 - 84.0) / 120.0, rel=1e-12
    )
    assert int(dd_jit.maximum_duration) == 3

    dd_grad = jax.jit(jax.grad(lambda w: drawdown_risk(w).maximum_drawdown))(wealth_1d)
    dd_fd = _central_fd(lambda w: drawdown_risk(w).maximum_drawdown, wealth_1d)
    np.testing.assert_allclose(dd_grad, dd_fd, rtol=1e-6, atol=1e-7)

    wealth_2d = jnp.asarray(
        [
            [100.0, 110.0, 99.0, 105.0, 112.0, 100.0],
            [50.0, 45.0, 40.0, 35.0, 30.0, 55.0],
        ],
        dtype=jnp.float64,
    )
    dd_batch = jax.jit(drawdown_risk)(wealth_2d)
    np.testing.assert_array_equal(
        dd_batch.maximum_duration, jnp.asarray([2, 4], dtype=jnp.int32)
    )
    np.testing.assert_allclose(
        dd_batch.maximum_drawdown,
        jnp.asarray([(112.0 - 100.0) / 112.0, (50.0 - 30.0) / 50.0]),
        rtol=1e-12,
    )


def test_risk_measures_refuse_invalid_static_and_dynamic_inputs() -> None:
    law = _physical_law()
    with pytest.raises(ValueError, match="non-empty"):
        cvar_atoms(
            jnp.zeros((0,), dtype=jnp.float64), jnp.zeros((0,), dtype=jnp.float64), 0.9
        )
    with pytest.raises(ValueError, match="confidence"):
        cvar_atoms(jnp.asarray([1.0]), jnp.asarray([1.0]), 1.0)
    with pytest.raises(TypeError, match="real-valued"):
        cvar_atoms(jnp.asarray([1.0 + 1.0j]), jnp.asarray([1.0]), 0.5)
    with pytest.raises(TypeError, match="PhysicalLaw"):
        # ty: ignore[invalid-argument-type]
        entropic_value_at_risk(
            jnp.asarray([1.0]), jnp.asarray([1.0]), 0.5, _pricing_law()
        )
    with pytest.raises(ValueError, match="wealth"):
        drawdown_risk(jnp.ones((2, 2, 2), dtype=jnp.float64))

    # Dynamic refusals under jax.jit
    jitted_cvar = jax.jit(lambda loss, prob: cvar_atoms(loss, prob, 0.5))
    with pytest.raises(_DYNAMIC_ERRORS, match="sum to one"):
        jitted_cvar(jnp.asarray([0.0, 1.0]), jnp.asarray([0.4, 0.4]))
    with pytest.raises(_DYNAMIC_ERRORS, match="non-negative"):
        jitted_cvar(jnp.asarray([0.0, 1.0]), jnp.asarray([-0.2, 1.2]))
    with pytest.raises(_DYNAMIC_ERRORS, match="strictly positive"):
        jax.jit(drawdown_risk)(jnp.asarray([10.0, 0.0, 5.0]))
    with pytest.raises(_DYNAMIC_ERRORS, match="Spectral confidence"):
        jax.jit(spectral_risk)(
            jnp.asarray([0.0, 1.0]),
            jnp.asarray([0.5, 0.5]),
            jnp.asarray([0.0, 0.5]),
            jnp.asarray([0.5, 0.5]),
        )
    with pytest.raises(_DYNAMIC_ERRORS, match="non-negative"):
        jax.jit(lambda m, s: gaussian_var_es(m, s, 0.95, law))(
            jnp.asarray(0.0), jnp.asarray(-0.1)
        )
    with pytest.raises(ValueError, match="floor"):
        kelly_risk(jnp.asarray([0.1]), jnp.asarray([1.0]), law, floor=-0.5)


# ---------------------------------------------------------------------------
# 2. Portfolio replay: pure-JAX lax.scan, jit, grad, objectives, and refusals
# ---------------------------------------------------------------------------


def _replay_fixture(
    *,
    objective: PortfolioObjective | None = None,
    with_constraints: bool = True,
    with_benchmark: bool = False,
) -> tuple[PortfolioLedger, PortfolioReplayMarket, PortfolioProblem, ReplayCostInputs]:
    usd = Currency("USD", 2)
    eur = Currency("EUR", 2)
    us = AssetReference(FinancialIdentifier("asset", "us"), "equity", usd, "US")
    eu = AssetReference(FinancialIdentifier("asset", "eu"), "equity", eur, "EU")
    zero_usd = CurrencyAmount(usd, 0)
    zero_eur = CurrencyAmount(eur, 0)
    trades = (
        LedgerTrade(
            "t0-buy-us",
            "main",
            us,
            2.0,
            CurrencyAmount(usd, -20_000),
            zero_usd,
            zero_usd,
            execution_index=0,
            settlement_index=1,
        ),
        LedgerTrade(
            "t0-short-eu",
            "main",
            eu,
            -1.5,
            CurrencyAmount(eur, 15_000),
            zero_eur,
            zero_eur,
            execution_index=0,
            settlement_index=2,
        ),
        LedgerTrade(
            "t2-sell-us",
            "main",
            us,
            -0.5,
            CurrencyAmount(usd, 5_500),
            zero_usd,
            zero_usd,
            execution_index=2,
            settlement_index=3,
        ),
    )
    ledger = PortfolioLedger(
        "replay-ledger",
        usd,
        initial_holdings=(Holding(us, 1.0), Holding(eu, -0.5)),
        initial_cash=(
            CashBalance("main", CurrencyAmount(usd, 50_000)),
            CashBalance("main", CurrencyAmount(eur, -10_000)),
        ),
        trades=trades,
    )
    scenario_returns = jnp.asarray(
        [
            [[0.02, -0.01], [0.01, 0.03]],
            [[-0.03, 0.02], [0.02, -0.02]],
        ],
        dtype=jnp.float64,
    )
    scenario_probs = jnp.asarray([0.5, 0.5], dtype=jnp.float64)
    use_3d = isinstance(objective, DrawdownRiskObjective)
    forecast = ForecastLaw(
        (us.asset_id, eu.asset_id),
        jnp.asarray([0.05, 0.03], dtype=jnp.float64),
        jnp.asarray([[0.04, 0.01], [0.01, 0.03]], dtype=jnp.float64),
        law=_physical_law("replay-forecast"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence(),
        scenario_returns=scenario_returns if use_3d else scenario_returns[:, 0, :],
        scenario_probabilities=scenario_probs,
    )
    constraints = (
        PortfolioConstraints(
            lower_weights=jnp.asarray([-0.5, -0.5], dtype=jnp.float64),
            upper_weights=jnp.asarray([1.5, 1.5], dtype=jnp.float64),
            linear_matrix=jnp.asarray([[1.0, -1.0]], dtype=jnp.float64),
            linear_lower=jnp.asarray([-0.8], dtype=jnp.float64),
            linear_upper=jnp.asarray([0.8], dtype=jnp.float64),
            gross_limit=2.0,
            turnover_limit=1.0,
            robust=(
                RobustSOCConstraint(
                    jnp.asarray([0.1, 0.2], dtype=jnp.float64),
                    jnp.asarray([[0.05, 0.0], [0.0, 0.04]], dtype=jnp.float64),
                    radius=0.5,
                    bound=0.3,
                ),
            ),
        )
        if with_constraints
        else PortfolioConstraints()
    )
    chosen_objective: PortfolioObjective = (
        MeanVarianceObjective(2.0, return_weight=0.5) if objective is None else objective
    )
    if use_3d:
        from phydrax.finance.portfolio._constraints import ScenarioTree

        constraints = PortfolioConstraints(
            scenario_tree=ScenarioTree(jnp.asarray([[0, 1], [0, 2]], dtype=jnp.int32))
        )
    problem = PortfolioProblem(
        forecast,
        chosen_objective,
        constraints,
        problem_id="replay-problem",
        decision_time_ns=2,
        current_weights=jnp.asarray([0.2, -0.1], dtype=jnp.float64),
    )
    prices = jnp.asarray(
        [
            [100.0, 80.0],
            [104.0, 82.0],
            [101.0, 79.0],
            [108.0, 85.0],
            [103.0, 83.0],
        ],
        dtype=jnp.float64,
    )
    fx = jnp.asarray(
        [
            [1.0, 1.15],
            [1.0, 1.18],
            [1.0, 1.12],
            [1.0, 1.20],
            [1.0, 1.17],
        ],
        dtype=jnp.float64,
    )
    funding = jnp.asarray(
        [[0.002, 0.001], [0.002, 0.0015], [0.0025, 0.001], [0.002, 0.0012]],
        dtype=jnp.float64,
    )
    cash_borrow = jnp.asarray(
        [[0.005, 0.004], [0.005, 0.0045], [0.0055, 0.004], [0.005, 0.0042]],
        dtype=jnp.float64,
    )
    asset_borrow = jnp.asarray(
        [[0.003, 0.006], [0.003, 0.005], [0.0035, 0.0055], [0.003, 0.006]],
        dtype=jnp.float64,
    )
    tc_rates = jnp.full((5, 2), 0.0015, dtype=jnp.float64)
    benchmark = (
        jnp.asarray([0.01, -0.005, 0.02, -0.01], dtype=jnp.float64)
        if with_benchmark
        else None
    )
    market = PortfolioReplayMarket(
        (us, eu),
        (usd, eur),
        prices,
        fx,
        funding,
        cash_borrow,
        asset_borrow,
        tc_rates,
        base_currency=usd,
        benchmark_returns=benchmark,
    )
    costs = ReplayCostInputs(
        jnp.asarray([1.5, 2.0, 0.75], dtype=jnp.float64),
        jnp.asarray([0.5, 0.8, 0.25], dtype=jnp.float64),
    )
    return ledger, market, problem, costs


def test_replay_self_financing_jit_parity_and_independent_accounting() -> None:
    ledger, market, problem, costs = _replay_fixture()
    eager = replay_self_financing(ledger, market, problem, costs, risk_confidence=0.8)
    jitted = jax.jit(
        lambda ldg, mkt, prb, cst: replay_self_financing(
            ldg, mkt, prb, cst, risk_confidence=0.8
        )
    )(ledger, market, problem, costs)

    for field in (
        "net_asset_value",
        "period_returns",
        "holdings",
        "cash",
        "unsettled_payables",
        "weights",
        "market_and_fx_pnl",
        "funding_pnl",
        "asset_borrow_cost",
        "transaction_cost",
        "tax_cost",
        "constraint_violation",
        "self_financing_residual",
        "realized_objective",
        "realized_var",
        "realized_expected_shortfall",
    ):
        np.testing.assert_allclose(
            getattr(jitted, field), getattr(eager, field), rtol=1e-13, atol=1e-13
        )
    assert bool(jitted.valid)
    np.testing.assert_allclose(jitted.self_financing_residual, 0.0, atol=1e-10)
    # Short EUR asset generates strictly positive borrow cost after t=0.
    assert bool(jnp.all(jitted.asset_borrow_cost[1:] > 0.0))
    # Cash funding/borrowing accrual is non-zero after t=0.
    assert bool(jnp.any(jitted.funding_pnl[1:] != 0.0))


def test_replay_self_financing_grad_wrt_market_costs_and_weights() -> None:
    ledger, market, problem, costs = _replay_fixture()

    def nav_from_prices(prices: Array) -> Array:
        updated = eqx.tree_at(lambda m: m.prices, market, prices)
        return replay_self_financing(ledger, updated, problem, costs).net_asset_value[-1]

    np.testing.assert_allclose(
        jax.jit(jax.grad(nav_from_prices))(market.prices),
        _central_fd(nav_from_prices, market.prices),
        rtol=1e-6,
        atol=1e-6,
    )

    def nav_from_funding(funding: Array) -> Array:
        updated = eqx.tree_at(lambda m: m.funding_rates, market, funding)
        return replay_self_financing(ledger, updated, problem, costs).net_asset_value[-1]

    np.testing.assert_allclose(
        jax.jit(jax.grad(nav_from_funding))(market.funding_rates),
        _central_fd(nav_from_funding, market.funding_rates),
        rtol=1e-6,
        atol=1e-6,
    )

    def nav_from_tc(tc: Array) -> Array:
        updated = eqx.tree_at(lambda m: m.transaction_cost_rates, market, tc)
        return replay_self_financing(ledger, updated, problem, costs).net_asset_value[-1]

    np.testing.assert_allclose(
        jax.jit(jax.grad(nav_from_tc))(market.transaction_cost_rates),
        _central_fd(nav_from_tc, market.transaction_cost_rates),
        rtol=1e-6,
        atol=1e-6,
    )

    def nav_from_commissions(comm: Array) -> Array:
        updated = eqx.tree_at(lambda c: c.commissions, costs, comm)
        return replay_self_financing(ledger, market, problem, updated).net_asset_value[-1]

    np.testing.assert_allclose(
        jax.jit(jax.grad(nav_from_commissions))(costs.commissions),
        _central_fd(nav_from_commissions, costs.commissions),
        rtol=1e-6,
        atol=1e-6,
    )

    def violation_from_current_weights(weights: Array) -> Array:
        updated = eqx.tree_at(lambda p: p.current_weights, problem, weights)
        return jnp.sum(
            replay_self_financing(ledger, market, updated, costs).constraint_violation
        )

    assert problem.current_weights is not None
    grad_w = jax.jit(jax.grad(violation_from_current_weights))(problem.current_weights)
    fd_w = _central_fd(violation_from_current_weights, problem.current_weights)
    np.testing.assert_allclose(grad_w, fd_w, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("name", "objective", "with_benchmark"),
    [
        ("cvar", CVaRObjective(0.75, risk_weight=1.2, return_weight=0.3), False),
        (
            "spectral",
            SpectralRiskObjective(
                jnp.asarray([0.5, 0.8], dtype=jnp.float64),
                jnp.asarray([0.4, 0.6], dtype=jnp.float64),
                risk_weight=1.1,
                return_weight=0.2,
            ),
            False,
        ),
        ("evar", EVaRObjective(0.7, risk_weight=1.0, return_weight=0.25), False),
        (
            "kl-robust",
            KLDivergenceRobustObjective(0.35, risk_weight=0.9, return_weight=0.1),
            False,
        ),
        ("drawdown", DrawdownRiskObjective(risk_weight=1.5, return_weight=0.4), False),
        (
            "tracking",
            TrackingErrorObjective(
                jnp.asarray([0.6, 0.4], dtype=jnp.float64),
                tracking_aversion=2.0,
                return_weight=0.5,
            ),
            True,
        ),
        ("kelly", FiniteScenarioKellyObjective(), False),
        (
            "black-litterman",
            BlackLittermanObjective(
                jnp.asarray([0.04, 0.03], dtype=jnp.float64),
                jnp.asarray([[1.0, -1.0]], dtype=jnp.float64),
                jnp.asarray([0.01], dtype=jnp.float64),
                jnp.asarray([[0.02]], dtype=jnp.float64),
                risk_aversion=1.5,
            ),
            False,
        ),
    ],
    ids=[
        "cvar",
        "spectral",
        "evar",
        "kl-robust",
        "drawdown",
        "tracking",
        "kelly",
        "black-litterman",
    ],
)
def test_replay_canonical_risk_objectives_jit_and_grad(
    name: str, objective: PortfolioObjective, with_benchmark: bool
) -> None:
    ledger, market, problem, costs = _replay_fixture(
        objective=objective, with_constraints=False, with_benchmark=with_benchmark
    )

    def obj_from_prices(prices: Array) -> Array:
        updated = eqx.tree_at(lambda m: m.prices, market, prices)
        return replay_self_financing(ledger, updated, problem, costs).realized_objective

    val_eager = obj_from_prices(market.prices)
    val_jit = jax.jit(obj_from_prices)(market.prices)
    np.testing.assert_allclose(val_jit, val_eager, rtol=1e-13)
    assert isfinite(float(val_jit)), f"{name} produced non-finite objective"

    grad_prices = jax.jit(jax.grad(obj_from_prices))(market.prices)
    fd_prices = _central_fd(obj_from_prices, market.prices)
    assert bool(jnp.all(jnp.isfinite(grad_prices)))
    np.testing.assert_allclose(grad_prices, fd_prices, rtol=1e-5, atol=1e-6)


def test_replay_refusals_preserve_constructor_and_runtime_contracts() -> None:
    ledger, market, problem, costs = _replay_fixture()
    with pytest.raises(ValueError, match="strictly positive"):
        PortfolioReplayMarket(
            market.assets,
            market.currencies,
            market.prices.at[0, 0].set(-1.0),
            market.fx_to_base,
            market.funding_rates,
            market.cash_borrow_rates,
            market.asset_borrow_rates,
            market.transaction_cost_rates,
            base_currency=market.currencies[0],
        )
    with pytest.raises(ValueError, match="base-currency FX"):
        PortfolioReplayMarket(
            market.assets,
            market.currencies,
            market.prices,
            market.fx_to_base.at[0, 0].set(1.05),
            market.funding_rates,
            market.cash_borrow_rates,
            market.asset_borrow_rates,
            market.transaction_cost_rates,
            base_currency=market.currencies[0],
        )
    with pytest.raises(ValueError, match="non-negative"):
        ReplayCostInputs(jnp.asarray([-1.0]), jnp.asarray([0.0]))
    with pytest.raises(ValueError, match="risk_confidence"):
        replay_self_financing(ledger, market, problem, costs, risk_confidence=1.2)

    # Non-positive initial NAV fails closed under jit
    huge_commissions = eqx.tree_at(
        lambda c: c.commissions,
        costs,
        jnp.asarray([1.0e7, 0.0, 0.0], dtype=jnp.float64),
    )
    with pytest.raises(_DYNAMIC_ERRORS, match="strictly positive"):
        jax.jit(replay_self_financing)(ledger, market, problem, huge_commissions)


# ---------------------------------------------------------------------------
# 3. Execution impact: pure-JAX lax.scan, jit, grad, parity, and refusals
# ---------------------------------------------------------------------------


def test_transient_impact_path_jit_grad_and_reference_parity() -> None:
    grid = TimeGrid(
        jnp.asarray([0.0, 0.25, 0.75, 1.5, 2.0], dtype=jnp.float64),
        time_id="nonuniform-impact",
    )
    model = TransientPropagatorModel(
        jnp.asarray([0.6, 0.35], dtype=jnp.float64),
        jnp.asarray([1.2, 0.3], dtype=jnp.float64),
        model_id="two-exp",
    )
    rates = jnp.asarray([2.0, -1.0, 3.0, 0.5], dtype=jnp.float64)

    eager = transient_impact_path(model, grid, rates)
    jitted = jax.jit(transient_impact_path)(model, grid, rates)
    np.testing.assert_allclose(
        jitted.component_states, eager.component_states, rtol=1e-13
    )
    np.testing.assert_allclose(jitted.impact, eager.impact, rtol=1e-13)

    # Independent NumPy reference recurrence
    dt = np.diff(np.asarray(grid.times))
    w_np = np.asarray(model.weights)
    rho_np = np.asarray(model.decay_rates)
    r_np = np.asarray(rates)
    ref_states = np.zeros((dt.size + 1, w_np.size), dtype=np.float64)
    for k in range(dt.size):
        ref_states[k + 1] = np.exp(-rho_np * dt[k]) * (
            ref_states[k] + w_np * r_np[k] * dt[k]
        )
    np.testing.assert_allclose(jitted.component_states, ref_states, rtol=1e-13)
    np.testing.assert_allclose(jitted.impact, np.sum(ref_states, axis=-1), rtol=1e-13)

    # Differentiate w.r.t. trading rates and model parameters
    def total_impact_of_rates(r: Array) -> Array:
        return jnp.sum(transient_impact_path(model, grid, r).impact)

    np.testing.assert_allclose(
        jax.jit(jax.grad(total_impact_of_rates))(rates),
        _central_fd(total_impact_of_rates, rates),
        rtol=1e-6,
        atol=1e-7,
    )

    def total_impact_of_decay(decays: Array) -> Array:
        m = eqx.tree_at(lambda x: x.decay_rates, model, decays)
        return jnp.sum(transient_impact_path(m, grid, rates).impact)

    np.testing.assert_allclose(
        jax.jit(jax.grad(total_impact_of_decay))(model.decay_rates),
        _central_fd(total_impact_of_decay, model.decay_rates),
        rtol=1e-6,
        atol=1e-7,
    )

    # Manipulation diagnostics and Almgren-Chriss are also jit/grad safe
    evidence = jax.jit(diagnose_transient_manipulation)(model, grid)
    assert bool(evidence.passed)
    ac = AlmgrenChrissModel(
        volatility=0.3,
        risk_aversion=1.5,
        temporary_impact=0.8,
        permanent_impact=0.1,
        model_id="ac-jit",
    )
    qty = jnp.asarray(5.0, dtype=jnp.float64)
    ac_grad = jax.jit(
        jax.grad(lambda q: solve_almgren_chriss_schedule(ac, grid, q).objective)
    )(qty)
    np.testing.assert_allclose(
        ac_grad,
        _central_fd(lambda q: solve_almgren_chriss_schedule(ac, grid, q).objective, qty),
        rtol=1e-6,
        atol=1e-7,
    )


def test_obizhaeva_wang_path_jit_grad_and_reference_parity() -> None:
    grid = TimeGrid(
        jnp.asarray([0.0, 0.2, 0.5, 1.0, 1.8], dtype=jnp.float64),
        time_id="ow-grid",
    )
    model = ObizhaevaWangModel(
        depth=4.0, resilience=1.5, maximum_trade_quantity=5.0, model_id="ow-ref"
    )
    quantities = jnp.asarray([2.0, -0.5, 1.5, 1.0], dtype=jnp.float64)

    eager = obizhaeva_wang_path(model, grid, quantities)
    jitted = jax.jit(obizhaeva_wang_path)(model, grid, quantities)
    np.testing.assert_allclose(
        jitted.pre_trade_displacement, eager.pre_trade_displacement, rtol=1e-13
    )
    np.testing.assert_allclose(
        jitted.post_trade_displacement, eager.post_trade_displacement, rtol=1e-13
    )
    np.testing.assert_allclose(
        jitted.recovered_displacement, eager.recovered_displacement, rtol=1e-13
    )
    np.testing.assert_allclose(jitted.execution_cost, eager.execution_cost, rtol=1e-13)

    # Independent NumPy reference
    dt = np.diff(np.asarray(grid.times))
    q_np = np.asarray(quantities)
    disp = 0.0
    cost = 0.0
    pre_ref, post_ref, rec_ref = [], [], []
    for k in range(dt.size):
        pre_ref.append(disp)
        post = disp + q_np[k] / 4.0
        post_ref.append(post)
        cost += q_np[k] * (disp + 0.5 * q_np[k] / 4.0)
        nxt = post * np.exp(-1.5 * dt[k])
        rec_ref.append(post - nxt)
        disp = nxt
    np.testing.assert_allclose(jitted.pre_trade_displacement, pre_ref, rtol=1e-13)
    np.testing.assert_allclose(jitted.post_trade_displacement, post_ref, rtol=1e-13)
    np.testing.assert_allclose(jitted.recovered_displacement, rec_ref, rtol=1e-13)
    assert float(jitted.execution_cost) == pytest.approx(cost, rel=1e-13)

    def ow_cost(q: Array) -> Array:
        return obizhaeva_wang_path(model, grid, q).execution_cost

    np.testing.assert_allclose(
        jax.jit(jax.grad(ow_cost))(quantities),
        _central_fd(ow_cost, quantities),
        rtol=1e-6,
        atol=1e-7,
    )


def test_execution_impact_refusals() -> None:
    grid = TimeGrid(jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64), time_id="err-grid")
    ow = ObizhaevaWangModel(
        depth=2.0, resilience=1.0, maximum_trade_quantity=1.0, model_id="ow-err"
    )
    with pytest.raises(_DYNAMIC_ERRORS, match="consumption bound"):
        jax.jit(obizhaeva_wang_path)(ow, grid, jnp.asarray([1.5, 0.0], dtype=jnp.float64))
    with pytest.raises(_DYNAMIC_ERRORS, match="finite"):
        jax.jit(obizhaeva_wang_path)(ow, grid, jnp.asarray([jnp.nan, 0.0]))
    with pytest.raises(ValueError, match="strictly positive"):
        TransientPropagatorModel(
            jnp.asarray([1.0]), jnp.asarray([0.0]), model_id="bad-decay"
        )
    tm = TransientPropagatorModel(
        jnp.asarray([1.0]), jnp.asarray([0.5]), model_id="good-tm"
    )
    with pytest.raises(_DYNAMIC_ERRORS, match="finite"):
        jax.jit(transient_impact_path)(tm, grid, jnp.asarray([jnp.inf, 0.0]))


# ---------------------------------------------------------------------------
# 4. Interest-rate models: lax.scan, Cholesky factor_correlation, jit, grad
# ---------------------------------------------------------------------------


def test_simulate_hjm_paths_applies_factor_correlation_jit_and_grad() -> None:
    tenors = jnp.asarray([0.0, 0.5, 1.0, 1.5, 2.0], dtype=jnp.float64)
    vol = jnp.asarray(
        [
            [0.015, 0.008],
            [0.014, 0.006],
            [0.012, 0.004],
            [0.011, 0.002],
            [0.010, -0.002],
        ],
        dtype=jnp.float64,
    )
    rho = 0.75
    corr = jnp.asarray([[1.0, rho], [rho, 1.0]], dtype=jnp.float64)
    model = FiniteFactorHJMModel(
        tenors,
        vol,
        corr,
        factor_ids=("level", "slope"),
        currency_id="USD",
        pricing_measure_id="Q-bank",
        state_layout_id="hjm-layout",
        model_id="hjm-corr",
    )
    law = _pricing_law("hjm-layout", "Q-bank")
    obs_times = jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64)
    init_curve = jnp.asarray([0.02, 0.025, 0.03, 0.033, 0.035], dtype=jnp.float64)
    realization = WienerRealization(
        jr.key(11),
        (2,),
        support=(0.0, 2.0),
        sample_shape=(1024,),
    )

    eager = simulate_hjm_paths(model, law, realization, obs_times, init_curve)
    jitted = jax.jit(lambda m, r, t, c0: simulate_hjm_paths(m, law, r, t, c0))(
        model, realization, obs_times, init_curve
    )
    np.testing.assert_allclose(jitted.values, eager.values, rtol=1e-13, atol=1e-13)
    assert bool(jnp.all(jitted.valid))

    # Independent NumPy Cholesky reference on exact Wiener increments
    inc = np.asarray(realization.increments(obs_times[:-1], obs_times[1:])).reshape(
        (1024, 2, 2)
    )
    chol = np.linalg.cholesky(np.asarray(corr))
    vol_corr = np.asarray(vol) @ chol
    step0_shock = inc[:, 0, :] @ vol_corr.T
    # Step 0 empirical covariance on live tenors (T > t_0 = 0.0) vs sigma C sigma^T * dt;
    # matured tenor index 0 (T == 0.0) stays frozen.
    df0 = np.asarray(jitted.values[:, 1, :] - jitted.values[:, 0, :])
    np.testing.assert_array_equal(df0[:, 0], 0.0)
    emp_cov = np.cov(df0[:, 1:], rowvar=False)
    target_cov = (np.asarray(vol) @ np.asarray(corr) @ np.asarray(vol).T) * 0.5
    uncorr_cov = (np.asarray(vol) @ np.asarray(vol).T) * 0.5
    np.testing.assert_allclose(emp_cov, target_cov[1:, 1:], rtol=0.12, atol=5e-6)
    assert np.max(np.abs(emp_cov - target_cov[1:, 1:])) < 0.25 * np.max(
        np.abs(emp_cov - uncorr_cov[1:, 1:])
    )
    # Exact pathwise increment match on live tenors against Cholesky shock.
    df0_centered = df0[:, 1:] - np.mean(df0[:, 1:], axis=0, keepdims=True)
    shock_centered = step0_shock[:, 1:] - np.mean(
        step0_shock[:, 1:], axis=0, keepdims=True
    )
    np.testing.assert_allclose(df0_centered, shock_centered, rtol=1e-12, atol=1e-13)

    # Differentiate w.r.t. initial curve, volatility, and correlation parameter
    small_realization = WienerRealization(
        jr.key(21), (2,), support=(0.0, 2.0), sample_shape=(8,)
    )

    def hjm_mean_of_curve(c0: Array) -> Array:
        return jnp.mean(
            simulate_hjm_paths(model, law, small_realization, obs_times, c0).values[
                :, -1, :
            ]
        )

    np.testing.assert_allclose(
        jax.jit(jax.grad(hjm_mean_of_curve))(init_curve),
        _central_fd(hjm_mean_of_curve, init_curve),
        rtol=1e-6,
        atol=1e-7,
    )

    def hjm_mean_of_rho(rho_val: Array) -> Array:
        c_mat = jnp.asarray([[1.0, rho_val], [rho_val, 1.0]], dtype=jnp.float64)
        updated = eqx.tree_at(lambda m: m.factor_correlation, model, c_mat)
        return jnp.mean(
            simulate_hjm_paths(
                updated, law, small_realization, obs_times, init_curve
            ).values[:, -1, :]
        )

    rho_scalar = jnp.asarray(0.5, dtype=jnp.float64)
    np.testing.assert_allclose(
        jax.jit(jax.grad(hjm_mean_of_rho))(rho_scalar),
        _central_fd(hjm_mean_of_rho, rho_scalar),
        rtol=1e-6,
        atol=1e-7,
    )

    # Singular PSD correlation matrix [[1, 1], [1, 1]] falls back cleanly to spectral root
    psd_model = FiniteFactorHJMModel(
        tenors,
        vol,
        jnp.ones((2, 2), dtype=jnp.float64),
        factor_ids=("level", "slope"),
        currency_id="USD",
        pricing_measure_id="Q-bank",
        state_layout_id="hjm-layout",
        model_id="hjm-psd",
    )
    psd_batch = jax.jit(
        lambda m: simulate_hjm_paths(m, law, realization, obs_times, init_curve)
    )(psd_model)
    assert bool(jnp.all(psd_batch.valid))
    psd_df0 = np.asarray(psd_batch.values[:, 1, :] - psd_batch.values[:, 0, :])
    np.testing.assert_array_equal(psd_df0[:, 0], 0.0)
    psd_cov = np.cov(psd_df0[:, 1:], rowvar=False)
    expected_psd_cov = (np.asarray(vol) @ np.ones((2, 2)) @ np.asarray(vol).T) * 0.5
    np.testing.assert_allclose(psd_cov, expected_psd_cov[1:, 1:], rtol=0.12, atol=5e-6)


@pytest.mark.parametrize("measure", ["terminal", "spot"], ids=["terminal", "spot"])
def test_simulate_lmm_paths_applies_factor_correlation_jit_and_grad(
    measure: LMMMeasure,
) -> None:
    tenors = jnp.asarray([0.0, 0.5, 1.0, 1.5, 2.0], dtype=jnp.float64)
    displacements = jnp.asarray([0.02, 0.02, 0.02, 0.02], dtype=jnp.float64)
    vol = jnp.asarray(
        [
            [0.20, 0.12],
            [0.18, 0.10],
            [0.16, 0.08],
            [0.15, 0.06],
        ],
        dtype=jnp.float64,
    )
    corr = jnp.asarray([[1.0, -0.65], [-0.65, 1.0]], dtype=jnp.float64)
    pricing_id = f"Q-{measure}"
    model = LiborMarketModel(
        tenors,
        displacements,
        vol,
        corr,
        factor_ids=("level", "slope"),
        measure=measure,
        currency_id="USD",
        pricing_measure_id=pricing_id,
        state_layout_id="lmm-layout",
        model_id=f"lmm-{measure}",
    )
    law = _pricing_law("lmm-layout", pricing_id)
    obs_times = jnp.asarray([0.0, 0.25, 0.5, 0.75], dtype=jnp.float64)
    alive = (0, 0, 1)
    init_fwds = jnp.asarray([0.03, 0.032, 0.035, 0.038], dtype=jnp.float64)
    realization = WienerRealization(
        jr.key(31), (2,), support=(0.0, 1.0), sample_shape=(1024,)
    )

    eager = simulate_lmm_paths(model, law, realization, obs_times, init_fwds, alive)
    jitted = jax.jit(lambda m, r, t, f0: simulate_lmm_paths(m, law, r, t, f0, alive))(
        model, realization, obs_times, init_fwds
    )
    np.testing.assert_allclose(jitted.values, eager.values, rtol=1e-13, atol=1e-13)
    assert bool(jnp.all(jitted.valid))
    # Forward 0 freezes on interval 2 where alive_index == 1.
    np.testing.assert_allclose(
        jitted.values[:, 3, 0], jitted.values[:, 2, 0], rtol=1e-14, atol=1e-14
    )

    # Verify normalized first-step covariance matches sigma C sigma^T * dt
    shifted0 = np.asarray(init_fwds + displacements)
    rel_step0 = (
        np.asarray(jitted.values[:, 1, :] - jitted.values[:, 0, :]) / shifted0[None, :]
    )
    emp_cov = np.cov(rel_step0, rowvar=False)
    target_cov = (np.asarray(vol) @ np.asarray(corr) @ np.asarray(vol).T) * 0.25
    uncorr_cov = (np.asarray(vol) @ np.asarray(vol).T) * 0.25
    np.testing.assert_allclose(emp_cov, target_cov, rtol=0.12, atol=5e-4)
    assert np.max(np.abs(emp_cov - target_cov)) < 0.25 * np.max(
        np.abs(emp_cov - uncorr_cov)
    )

    # Grad w.r.t. initial forwards and correlation parameter
    small_realization = WienerRealization(
        jr.key(37), (2,), support=(0.0, 1.0), sample_shape=(8,)
    )

    def lmm_mean_of_fwds(f0: Array) -> Array:
        return jnp.mean(
            simulate_lmm_paths(
                model, law, small_realization, obs_times, f0, alive
            ).values[:, -1, :]
        )

    np.testing.assert_allclose(
        jax.jit(jax.grad(lmm_mean_of_fwds))(init_fwds),
        _central_fd(lmm_mean_of_fwds, init_fwds),
        rtol=1e-6,
        atol=1e-7,
    )

    def lmm_mean_of_rho(rho_val: Array) -> Array:
        c_mat = jnp.asarray([[1.0, rho_val], [rho_val, 1.0]], dtype=jnp.float64)
        updated = eqx.tree_at(lambda m: m.factor_correlation, model, c_mat)
        return jnp.mean(
            simulate_lmm_paths(
                updated, law, small_realization, obs_times, init_fwds, alive
            ).values[:, -1, :]
        )

    rho_scalar = jnp.asarray(-0.4, dtype=jnp.float64)
    np.testing.assert_allclose(
        jax.jit(jax.grad(lmm_mean_of_rho))(rho_scalar),
        _central_fd(lmm_mean_of_rho, rho_scalar),
        rtol=1e-6,
        atol=1e-7,
    )


def test_simulate_short_rate_paths_jit_and_grad() -> None:
    law = _pricing_law("short-layout", "Q")
    times = jnp.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float64)
    realization = WienerRealization(
        jr.key(41), (1,), support=(0.0, 1.0), sample_shape=(8,)
    )
    r0 = jnp.asarray(0.03, dtype=jnp.float64)

    vasicek = VasicekModel(
        0.4, 0.05, 0.015, currency_id="USD", state_layout_id="short-layout", model_id="v"
    )
    hw = HullWhiteModel(
        0.3,
        0.012,
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        jnp.asarray([0.015, 0.02], dtype=jnp.float64),
        currency_id="USD",
        state_layout_id="short-layout",
        model_id="hw",
    )
    cir = CIRModel(
        0.6, 0.04, 0.05, currency_id="USD", state_layout_id="short-layout", model_id="cir"
    )
    cir_pp = CIRPlusPlusModel(
        cir,
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        jnp.asarray([0.005, 0.008], dtype=jnp.float64),
        model_id="cir-pp",
    )

    for model in (vasicek, hw, cir, cir_pp):
        eager = simulate_short_rate_paths(model, law, realization, times, r0)
        jitted = jax.jit(
            lambda m, r, t, init: simulate_short_rate_paths(m, law, r, t, init)
        )(model, realization, times, r0)
        np.testing.assert_allclose(jitted.values, eager.values, rtol=1e-13, atol=1e-13)

        def mean_terminal(
            init: Array,
            current_model: VasicekModel
            | HullWhiteModel
            | CIRModel
            | CIRPlusPlusModel = model,
        ) -> Array:
            return jnp.mean(
                simulate_short_rate_paths(
                    current_model, law, realization, times, init
                ).values[:, -1, 0]
            )

        np.testing.assert_allclose(
            jax.jit(jax.grad(mean_terminal))(r0),
            _central_fd(mean_terminal, r0),
            rtol=1e-6,
            atol=1e-7,
        )


def test_rates_simulation_refusals() -> None:
    tenors = jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float64)
    hjm = FiniteFactorHJMModel(
        tenors,
        jnp.asarray([[0.01, 0.005], [0.01, 0.004], [0.01, 0.003]], dtype=jnp.float64),
        jnp.eye(2, dtype=jnp.float64),
        factor_ids=("f0", "f1"),
        currency_id="USD",
        pricing_measure_id="Q",
        state_layout_id="hjm-layout",
        model_id="hjm-err",
    )
    law = _pricing_law("hjm-layout", "Q")
    realization = WienerRealization(
        jr.key(51), (2,), support=(0.0, 1.5), sample_shape=(4,)
    )
    with pytest.raises(_DYNAMIC_ERRORS, match="tenor"):
        jax.jit(
            lambda t: simulate_hjm_paths(hjm, law, realization, t, jnp.full(3, 0.03))
        )(jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64))
    with pytest.raises(_DYNAMIC_ERRORS, match="Wiener support"):
        jax.jit(
            lambda t: simulate_hjm_paths(hjm, law, realization, t, jnp.full(3, 0.03))
        )(jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float64))

    lmm = LiborMarketModel(
        tenors,
        jnp.asarray([0.02, 0.02], dtype=jnp.float64),
        jnp.asarray([[0.2, 0.1], [0.18, 0.09]], dtype=jnp.float64),
        jnp.eye(2, dtype=jnp.float64),
        factor_ids=("f0", "f1"),
        measure="terminal",
        currency_id="USD",
        pricing_measure_id="Q",
        state_layout_id="lmm-layout",
        model_id="lmm-err",
    )
    lmm_law = _pricing_law("lmm-layout", "Q")
    with pytest.raises(_DYNAMIC_ERRORS, match="Initial displaced"):
        jax.jit(
            lambda f0: simulate_lmm_paths(
                lmm,
                lmm_law,
                realization,
                jnp.asarray([0.0, 0.5], dtype=jnp.float64),
                f0,
                (0,),
            )
        )(jnp.asarray([-0.03, 0.03], dtype=jnp.float64))


# ---------------------------------------------------------------------------
# 5. Econometrics realized measures: vectorized vmap, jit, grad, provenance
# ---------------------------------------------------------------------------


def _returns_fixture() -> ReturnResult:
    starts = jnp.broadcast_to(jnp.arange(0, 60, 10, dtype=jnp.int64)[None, :], (3, 6))
    ends = starts + 10
    values = jnp.asarray(
        [
            [0.01, -0.02, 0.015, 0.005, -0.01, 0.025],
            [0.02, 0.0, -0.03, 0.01, 0.004, -0.008],
            [0.05, 0.04, 0.03, 0.02, 0.01, 0.06],
        ],
        dtype=jnp.float64,
    )
    valid_mask = jnp.asarray(
        [
            [True, True, True, True, True, True],
            [True, True, False, True, True, True],
            [True, True, True, True, True, True],
        ],
        dtype=jnp.bool_,
    )
    status = jnp.asarray(
        [
            [0, 0, 0, 0, 0, 0],
            [0, 0, MarketStatus.MISSING_FACTOR.value, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=jnp.int32,
    )
    lineage0 = DataLineage("synthetic", "channel-0")
    lineage1 = DataLineage("synthetic", "channel-1")
    batch0 = ReturnBatch(
        starts[0],
        ends[0],
        values[0],
        valid_mask[0],
        status[0],
        MarketReturnKind.LOG,
        lineage0,
        "batch-0",
    )
    batch1 = ReturnBatch(
        starts[1],
        ends[1],
        values[1],
        valid_mask[1],
        status[1],
        MarketReturnKind.LOG,
        lineage1,
        "batch-1",
    )
    # Channel 2 deliberately has no ReturnBatch entry (inactive channel contract).
    return ReturnResult(
        values=values,
        valid_mask=valid_mask,
        status=status,
        interval_start_ns=starts,
        interval_end_ns=ends,
        batches=(batch0, batch1),
        batch_channels=(0, 1),
        source_panel_id="panel-id",
        adjustment_id="raw",
        definition_id="ret-def",
        result_id="ret-result",
        kind="log",
    )


@pytest.mark.parametrize(
    ("kind", "market_kind"),
    [
        ("variance", MarketRealizedMeasureKind.VARIANCE),
        ("volatility", MarketRealizedMeasureKind.VOLATILITY),
        ("bipower-variation", MarketRealizedMeasureKind.BIPOWER_VARIATION),
    ],
    ids=["variance", "volatility", "bipower-variation"],
)
def test_compute_realized_measures_vectorized_parity_jit_grad_and_provenance(
    kind: RealizedMeasureKind, market_kind: MarketRealizedMeasureKind
) -> None:
    returns = _returns_fixture()
    definition = RealizedMeasureDefinition(kind=kind, window=3, annualization=252.0)

    eager = compute_realized_measures(returns, definition)
    jitted = jax.jit(lambda r: compute_realized_measures(r, definition))(returns)

    np.testing.assert_allclose(jitted.values, eager.values, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(jitted.valid_mask, eager.valid_mask)
    np.testing.assert_array_equal(jitted.status, eager.status)
    np.testing.assert_array_equal(jitted.effective_counts, eager.effective_counts)
    np.testing.assert_array_equal(jitted.window_start_ns, eager.window_start_ns)
    np.testing.assert_array_equal(jitted.window_end_ns, eager.window_end_ns)

    # Independent reference calling canonical market._transforms.realized_measure per window
    output_count = returns.values.shape[1] - definition.window + 1
    ref_values = np.zeros((3, output_count), dtype=np.float64)
    ref_valid = np.zeros((3, output_count), dtype=np.bool_)
    ref_status = np.zeros((3, output_count), dtype=np.int32)
    ref_counts = np.zeros((3, output_count), dtype=np.int32)
    for channel, batch in zip(returns.batch_channels, returns.batches, strict=True):
        for start in range(output_count):
            end = start + definition.window
            sub = ReturnBatch(
                returns.interval_start_ns[channel, start:end],
                returns.interval_end_ns[channel, start:end],
                returns.values[channel, start:end],
                returns.valid_mask[channel, start:end],
                returns.status[channel, start:end],
                MarketReturnKind.LOG,
                batch.lineage,
                f"ref-{channel}-{start}",
            )
            m = realized_measure(
                sub, kind=market_kind, annualization=definition.annualization
            )
            ref_values[channel, start] = float(m.value)
            ref_valid[channel, start] = bool(m.valid)
            ref_status[channel, start] = int(m.status)
            ref_counts[channel, start] = int(m.observation_count)

    np.testing.assert_allclose(jitted.values, ref_values, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(jitted.valid_mask, ref_valid)
    np.testing.assert_array_equal(jitted.status, ref_status)
    np.testing.assert_array_equal(jitted.effective_counts, ref_counts)

    # Provenance: one per active channel (no O(channels * windows) object blowup),
    # linking upstream batch lineage cleanly.
    assert len(jitted.measures) == len(returns.batch_channels)
    for idx, batch in enumerate(returns.batches):
        assert (
            batch.lineage.lineage_id in jitted.measures[idx].lineage.upstream_lineage_ids
        )
    assert jitted.return_result_id == returns.result_id
    assert jitted.definition_id == definition.definition_id
    assert jitted.result_id == eager.result_id

    # Gradient w.r.t. return values verified against central finite differences
    def total_realized(vals: Array) -> Array:
        updated = eqx.tree_at(lambda r: r.values, returns, vals)
        return jnp.sum(compute_realized_measures(updated, definition).values)

    grad_vals = jax.jit(jax.grad(total_realized))(returns.values)
    fd_vals = _central_fd(total_realized, returns.values)
    assert bool(jnp.all(jnp.isfinite(grad_vals)))
    np.testing.assert_allclose(grad_vals, fd_vals, rtol=1e-6, atol=1e-7)

    # Zero-return window must still have finite (NaN-free) gradient for volatility
    if kind == "volatility":
        zero_vals = jnp.zeros_like(returns.values)
        zero_grad = jax.jit(jax.grad(total_realized))(zero_vals)
        assert bool(jnp.all(jnp.isfinite(zero_grad)))
        np.testing.assert_array_equal(zero_grad, jnp.zeros_like(returns.values))


def test_compute_realized_measures_refusals() -> None:
    returns = _returns_fixture()
    with pytest.raises(ValueError, match="window"):
        RealizedMeasureDefinition(kind="variance", window=1)
    with pytest.raises(ValueError, match="annualization"):
        RealizedMeasureDefinition(kind="variance", window=2, annualization=0.0)
    with pytest.raises(ValueError, match="smaller than"):
        compute_realized_measures(
            returns, RealizedMeasureDefinition(kind="variance", window=10)
        )
    with pytest.raises(TypeError, match="ReturnResult"):
        # ty: ignore[invalid-argument-type]
        compute_realized_measures(
            "bad", RealizedMeasureDefinition(kind="variance", window=2)
        )
    # Verify bipower scale constant sanity check (pi/2)
    assert pi / 2.0 == pytest.approx(1.5707963267948966)


def test_risk_measures_bool_rejection_tail_renorm_and_evar_boundary_exact() -> None:
    law = _physical_law("measures-reg-law")
    with pytest.raises(TypeError, match="real-valued"):
        cvar_atoms(jnp.asarray([True, False]), jnp.asarray([0.5, 0.5]), 0.5)
    with pytest.raises(TypeError, match="real-valued"):
        cvar_atoms(jnp.asarray([1.0, 2.0]), jnp.asarray([True, False]), 0.5)
    with pytest.raises(TypeError, match="real-valued"):
        entropic_value_at_risk(
            jnp.asarray([True, False]), jnp.asarray([0.5, 0.5]), 0.5, law
        )
    with pytest.raises(TypeError, match="real-valued"):
        kelly_risk(jnp.asarray([True, False]), jnp.asarray([0.5, 0.5]), law)

    # Tail weight renormalization keeps sum(tail_weights) == 1.0 even when probability
    # sum drifts within tolerance at high confidence in float32.
    eps32 = float(jnp.finfo(jnp.float32).eps)
    drifted_probs = jnp.asarray(
        [0.5 - 20.0 * eps32, 0.3 - 20.0 * eps32, 0.2 - 20.0 * eps32], dtype=jnp.float32
    )
    losses32 = jnp.asarray([1.0, 2.0, 5.0], dtype=jnp.float32)
    atoms = cvar_atoms(losses32, drifted_probs, 0.999)
    assert float(jnp.sum(atoms.tail_weights)) == pytest.approx(1.0, rel=1e-6, abs=1e-6)
    assert float(atoms.expected_shortfall) == pytest.approx(5.0, rel=1e-6, abs=1e-6)

    # EVaR boundary regime (1 - confidence <= p_max): exact max loss, temperature == 0.0,
    # and exact finite gradients even for large spans and tied max losses.
    tied_losses = jnp.asarray([0.0, 1.0e6, 1.0e6], dtype=jnp.float64)
    tied_probs = jnp.asarray([0.7, 0.1, 0.2], dtype=jnp.float64)  # p_max = 0.3
    boundary = jax.jit(lambda x: entropic_value_at_risk(x, tied_probs, 0.75, law))(
        tied_losses
    )
    assert float(boundary.value) == pytest.approx(1.0e6, rel=1e-14)
    assert float(boundary.optimal_temperature) == 0.0
    grad_l = jax.jit(
        jax.grad(lambda x: entropic_value_at_risk(x, tied_probs, 0.75, law).value)
    )(tied_losses)
    np.testing.assert_allclose(
        np.asarray(grad_l), np.asarray([0.0, 1.0 / 3.0, 2.0 / 3.0]), atol=1e-12
    )
    grad_p = jax.jit(
        jax.grad(
            lambda logits: (
                entropic_value_at_risk(
                    tied_losses, jax.nn.softmax(logits), 0.75, law
                ).value
            )
        )
    )(jnp.asarray([0.8, -0.5, 0.2], dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(grad_p)))
    np.testing.assert_allclose(np.asarray(grad_p), np.zeros((3,)), atol=1e-12)

    # Near-boundary interior EVaR with tiny gap between runner-up and max loss.
    tiny_gap_losses = jnp.asarray([0.0, 1.0 - 1.0e-6, 1.0], dtype=jnp.float64)
    tiny_gap_probs = jnp.asarray([0.5, 0.3, 0.2], dtype=jnp.float64)
    interior = entropic_value_at_risk(tiny_gap_losses, tiny_gap_probs, 0.75, law)
    assert float(interior.optimal_temperature) > 0.0
    tau = float(interior.optimal_temperature)
    shifted = (np.asarray(tiny_gap_losses) - 1.0) / tau
    tilted = np.asarray(tiny_gap_probs) * np.exp(shifted)
    tilted /= np.sum(tilted)
    pos_t = tilted > 0.0
    kl = float(
        np.sum(tilted[pos_t] * np.log(tilted[pos_t] / np.asarray(tiny_gap_probs)[pos_t]))
    )
    assert kl == pytest.approx(-log1p(-0.75), rel=1e-8, abs=1e-9)


def test_returns_validation_gap_and_padded_status_and_nan_free_realized_ad() -> None:
    with pytest.raises(TypeError, match="maximum_gap_ns"):
        ReturnDefinition(maximum_gap_ns=True)
    with pytest.raises(TypeError, match="maximum_gap_ns"):
        ReturnDefinition(maximum_gap_ns=1.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="window"):
        RealizedMeasureDefinition(window=True)
    with pytest.raises(TypeError, match="window"):
        RealizedMeasureDefinition(window=2.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="annualization"):
        RealizedMeasureDefinition(window=2, annualization=True)

    # CorporateActionBinding refuses non-QuoteTiePolicy via parse.
    usd = Currency("USD", 2)
    lineage = DataLineage("synthetic", "prices")
    ts = FinancialTimestamp(
        10, 10, 10, 10, "v0", TemporalAdmissibilityPolicy(True, True, False)
    )
    series = CorporateActionSeries(
        (CorporateAction("split-1", CorporateActionKind.SPLIT, 2.0, ts, lineage),)
    )
    with pytest.raises(TypeError, match="QuoteTiePolicy"):
        CorporateActionBinding(
            "quote:a",
            series,
            usd,
            lineage,
            ts,
            tie_policy="reject",  # ty: ignore[invalid-argument-type]
        )

    # Gap-rejected and padded returns must carry non-SUCCESS MarketStatus codes.
    panel = PreparedPointInTimePanel(
        values=jnp.asarray(
            [[100.0, 105.0, 110.0, 0.0], [50.0, 0.0, 0.0, 0.0]], dtype=jnp.float64
        ),
        valid_mask=jnp.asarray(
            [[True, True, True, False], [True, False, False, False]], dtype=jnp.bool_
        ),
        overflow=jnp.zeros((2,), dtype=jnp.bool_),
        event_times_ns=jnp.asarray([[0, 10, 50, 0], [0, 0, 0, 0]], dtype=jnp.int64),
        published_times_ns=jnp.asarray([[0, 10, 50, 0], [0, 0, 0, 0]], dtype=jnp.int64),
        received_times_ns=jnp.asarray([[0, 10, 50, 0], [0, 0, 0, 0]], dtype=jnp.int64),
        available_times_ns=jnp.asarray([[0, 10, 50, 0], [0, 0, 0, 0]], dtype=jnp.int64),
        observation_ids=(("q0", "q1", "q2", ""), ("q0", "", "", "")),
        vintage_ids=(("v0", "v1", "v2", ""), ("v0", "", "", "")),
        quote_key_ids=("k0", "k1"),
        analysis_time_ns=100,
        clock="event",
        reference_data_id="ref",
        market_data_id="mkt",
        resolved_id="res",
        prepared_id="panel-gap",
        capacity=4,
    )
    ret = compute_returns(
        panel, ReturnDefinition(kind="simple", maximum_gap_ns=15), (lineage, lineage)
    )
    # Channel 0: edge 0 (dt=10) valid/SUCCESS; edge 1 (dt=40 > 15) invalid/STALE; edge 2 padded/MISSING_FACTOR.
    assert bool(ret.valid_mask[0, 0]) and int(ret.status[0, 0]) == int(
        MarketStatus.SUCCESS
    )
    assert not bool(ret.valid_mask[0, 1])
    assert int(ret.status[0, 1]) & int(MarketStatus.STALE)
    assert not bool(ret.valid_mask[0, 2])
    assert int(ret.status[0, 2]) == int(MarketStatus.MISSING_FACTOR)
    # Channel 1 (< 2 obs): all padded slots carry MISSING_FACTOR.
    assert not bool(jnp.any(ret.valid_mask[1]))
    assert bool(jnp.all(ret.status[1] == int(MarketStatus.MISSING_FACTOR)))

    # Double-where AD safety: NaN in invalid slots AND inactive channels never poisons grad.
    fixture = _returns_fixture()
    poisoned_vals = fixture.values.at[1, 2].set(jnp.nan).at[2, 0].set(jnp.nan)
    for measure_kind in ("variance", "volatility", "bipower-variation"):
        defn = RealizedMeasureDefinition(kind=measure_kind, window=3, annualization=252.0)

        def loss_fn(vals: Array, d: RealizedMeasureDefinition = defn) -> Array:
            updated = eqx.tree_at(lambda r: r.values, fixture, vals)
            return jnp.sum(compute_realized_measures(updated, d).values)

        grad = jax.jit(jax.grad(loss_fn))(poisoned_vals)
        assert bool(jnp.all(jnp.isfinite(grad))), f"NaN gradient for {measure_kind}"
        assert float(grad[1, 2]) == 0.0
        assert bool(jnp.all(grad[2] == 0.0))
