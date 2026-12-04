#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Tests for sequential e-processes, adaptive conformal, DP holdout, and OT scenarios."""

from __future__ import annotations

import math
import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array
from jax.typing import ArrayLike

import phydrax as phx
from phydrax._score_field import StateTimeScoreField
from phydrax.finance.core import (
    FinanceEvidenceBinding,
    FinancialScenarioSet,
    PhysicalLaw,
    PricingLaw,
    StressLaw,
)
from phydrax.finance.econometrics._sequential import (
    anytime_confidence_sequence,
    audit_financial_martingale,
    EProcessBettingMethod,
    evaluate_e_process_path,
    initial_e_process_state,
    kelly_dual_betting_fraction,
    SequentialTestSpec,
    update_e_process,
)
from phydrax.finance.qualification._reusable_holdout import (
    create_reusable_holdout,
    query_reusable_holdout,
    ReusableHoldoutSpec,
    ThresholdoutMechanism,
)
from phydrax.finance.risk._conformal import (
    calibrate_financial_conformal,
    evaluate_adaptive_conformal_path,
    FinancialConformalPlan,
    initial_adaptive_conformal_state,
    update_adaptive_conformal,
)
from phydrax.finance.risk._generative_scenarios import (
    _build_tilted_scenario_set,
    GenerativeScenarioAdapter,
    reduce_scenarios_wasserstein,
    sample_conditional_scenarios,
    tilt_scenarios_maxent,
)
from phydrax.privacy import (
    AccountingMethod,
    NeighboringRelation,
    PrivacyBudget,
    PrivacyDefinition,
    PrivacyUnit,
    PrivateDataScope,
)
from phydrax.stochastic._martingale import martingale_increments, MartingaleProblem
from phydrax.stochastic._trajectory import StochasticTrajectory
from phydrax.stochastic._wiener import WienerRealization
from phydrax.transport._costs import AbstractGroundCost, SquaredEuclideanCost
from phydrax.transport.continuous import (
    ConditionalContinuousFlowLaw,
    ContinuousFlowLaw,
    ContinuousTransport,
)
from phydrax.transport.diffusion import (
    GuidedScoreField,
    ReverseDiffusion,
    ScoreContext,
    TimeConditionedLikelihoodGuidance,
)
from phydrax.uq._conformal import FunctionalConformal, NormalizedConformal, SplitConformal


def _physical_law(law_id: str = "synthetic-p-law") -> PhysicalLaw:
    return PhysicalLaw(
        law_id,
        "synthetic-unit-test-distribution",
        "factor-layout-1",
        "filtration-daily",
    )


def _pricing_law(law_id: str = "synthetic-q-law") -> PricingLaw:
    return PricingLaw(
        law_id,
        "synthetic-risk-neutral-test",
        "factor-layout-1",
        "filtration-daily",
        "risk-neutral-q",
        "cash-account-numeraire",
        "ois-collateral",
    )


def _stress_law(law_id: str = "synthetic-stress-law") -> StressLaw:
    return StressLaw(
        law_id,
        "synthetic-stress-regime",
        "factor-layout-1",
        "filtration-daily",
    )


def _evidence_binding(prefix: str) -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (f"{prefix}-data-1",),
        (f"{prefix}-model-1",),
        (f"{prefix}-num-1",),
        (f"{prefix}-use-1",),
    )


# ---------------------------------------------------------------------------
# 1. Anytime-Valid Sequential E-Processes & Martingale Audits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "bet_fraction"),
    [
        pytest.param("ons", None, id="ons"),
        pytest.param("grapa", None, id="grapa"),
        pytest.param("fixed_fraction", 0.25, id="fixed_fraction"),
    ],
)
def test_e_process_type_i_error_controlled_under_continuous_peeking(
    method: EProcessBettingMethod,
    bet_fraction: float | None,
) -> None:
    alpha = 0.05
    spec = SequentialTestSpec(
        _physical_law(),
        null_mean=0.0,
        alpha=alpha,
        scale_bound=1.0,
        method=method,
        bet_fraction=bet_fraction,
        alternative="greater",
    )
    rng = np.random.default_rng(12345)
    # Symmetric Rademacher * Uniform bounded zero-mean null paths in [-0.8, 0.8].
    num_paths = 240
    horizon = 160
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(num_paths, horizon))
    mags = rng.uniform(0.05, 0.8, size=(num_paths, horizon))
    null_paths = jnp.asarray(signs * mags, dtype=jnp.float64)

    evaluate_batch = eqx.filter_jit(
        jax.vmap(lambda path: evaluate_e_process_path(path, spec))
    )
    results = evaluate_batch(null_paths)

    assert bool(jnp.all(results.valid))
    assert bool(jnp.all(results.within_support))
    assert bool(jnp.all(results.strictly_positive_wealth))
    assert bool(jnp.all(results.e_values > 0.0))
    # Continuous peeking: reject if E_t ever crossed 1/alpha at any t = 1..T.
    peeking_rate = float(jnp.mean(results.rejected.astype(jnp.float64)))
    assert peeking_rate <= alpha + 0.025


@pytest.mark.parametrize(
    ("method", "bet_fraction"),
    [
        pytest.param("ons", None, id="ons"),
        pytest.param("grapa", None, id="grapa"),
        pytest.param("fixed_fraction", 0.35, id="fixed_fraction"),
    ],
)
def test_e_process_rapid_rejection_on_planted_positive_drift_and_step_parity(
    method: EProcessBettingMethod,
    bet_fraction: float | None,
) -> None:
    spec = SequentialTestSpec(
        _physical_law(),
        null_mean=0.0,
        alpha=0.01,
        scale_bound=1.0,
        method=method,
        bet_fraction=bet_fraction,
        alternative="greater",
    )
    rng = np.random.default_rng(77)
    drifted = jnp.asarray(
        np.clip(rng.normal(0.22, 0.25, size=(120,)), -0.9, 0.9), dtype=jnp.float64
    )
    result = eqx.filter_jit(evaluate_e_process_path)(drifted, spec)

    assert bool(result.valid)
    assert bool(result.rejected)
    stop_step = int(result.stopping_time)
    assert 1 <= stop_step < 120
    assert float(result.e_values[stop_step - 1]) >= 1.0 / spec.alpha - 1.0e-9

    # Step-by-step online update matches scan path exactly on first 15 observations.
    state = initial_e_process_state(spec)
    for idx in range(15):
        state = update_e_process(state, drifted[idx], spec)
        assert np.isclose(
            float(state.log_e_value),
            float(result.log_e_values[idx]),
            rtol=1.0e-12,
            atol=1.0e-12,
        )


def test_e_process_fails_closed_on_out_of_support_or_nonfinite_observation() -> None:
    spec = SequentialTestSpec(
        _physical_law(),
        null_mean=0.0,
        alpha=0.05,
        scale_bound=0.5,
        method="ons",
    )
    observations = jnp.asarray([0.3, 0.4, 0.8, 0.4, 0.4], dtype=jnp.float64)
    result = evaluate_e_process_path(observations, spec)

    assert not bool(result.within_support)
    assert not bool(result.valid)
    assert not bool(result.rejected)


def test_anytime_confidence_sequence_covers_true_mean_uniformly_and_shrinks() -> None:
    spec = SequentialTestSpec(
        _physical_law(),
        null_mean=0.0,
        alpha=0.05,
        scale_bound=1.0,
        method="ons",
        alternative="two-sided",
    )
    rng = np.random.default_rng(2026)
    true_mean = 0.25
    # Bounded observations in [-1, 1] with exact mean 0.25:
    # 0.625 probability of +0.65, 0.375 probability of -0.4166666667 -> mean = 0.25.
    draws = rng.uniform(size=(300,))
    obs = jnp.asarray(np.where(draws < 0.625, 0.65, -5.0 / 12.0), dtype=jnp.float64)
    cs = eqx.filter_jit(
        lambda x: anytime_confidence_sequence(
            x, spec, domain_bounds=(-1.0, 1.0), grid_size=161
        )
    )(obs)

    assert bool(cs.valid)
    assert cs.lower.shape == (300,)
    assert cs.upper.shape == (300,)
    # Monotone tightening across time.
    assert bool(jnp.all(jnp.diff(cs.lower) >= -1.0e-14))
    assert bool(jnp.all(jnp.diff(cs.upper) <= 1.0e-14))
    # Anytime-valid uniform containment of the true mean at every t = 1..300.
    assert bool(jnp.all(cs.lower <= true_mean))
    assert bool(jnp.all(cs.upper >= true_mean))
    # Substantial shrinkage from initial width 2.0.
    assert float(cs.width[-1]) < 0.55


def test_kelly_dual_betting_fraction_matches_analytic_and_kl_duality() -> None:
    spec = SequentialTestSpec(
        _physical_law(),
        null_mean=0.0,
        alpha=0.05,
        scale_bound=1.0,
        method="ons",
        alternative="greater",
    )
    # Exact Bernoulli coin: X in {-1, +1} with P(+1) = 0.65 -> Kelly bet = 0.30.
    outcomes = jnp.asarray([-1.0, 1.0], dtype=jnp.float64)
    probs = jnp.asarray([0.35, 0.65], dtype=jnp.float64)
    kelly = eqx.filter_jit(
        lambda x, p: kelly_dual_betting_fraction(x, spec, probabilities=p)
    )(outcomes, probs)

    expected_growth = 0.65 * math.log(1.30) + 0.35 * math.log(0.70)
    assert bool(kelly.valid)
    assert bool(kelly.interior_optimum)
    assert np.isclose(float(kelly.betting_fraction), 0.30, atol=1.0e-11)
    assert np.isclose(float(kelly.expected_log_growth), expected_growth, atol=1.0e-11)
    assert np.allclose(np.asarray(kelly.dual_probabilities), [0.5, 0.5], atol=1.0e-11)
    assert float(kelly.dual_mean_residual) < 1.0e-11
    assert float(kelly.duality_gap) < 1.0e-11

    # Multi-point asymmetric distribution also satisfies exact KL duality.
    multi_x = jnp.asarray([-0.6, -0.1, 0.25, 0.8], dtype=jnp.float64)
    multi_p = jnp.asarray([0.2, 0.2, 0.35, 0.25], dtype=jnp.float64)
    multi_kelly = kelly_dual_betting_fraction(multi_x, spec, probabilities=multi_p)
    assert bool(multi_kelly.valid)
    assert bool(multi_kelly.interior_optimum)
    assert float(multi_kelly.expected_log_growth) > 0.0
    assert float(multi_kelly.dual_mean_residual) < 1.0e-10
    assert float(multi_kelly.duality_gap) < 1.0e-10

    # Negative drift under one-sided greater alternative yields zero bet.
    neg_kelly = kelly_dual_betting_fraction(
        outcomes, spec, probabilities=jnp.asarray([0.65, 0.35], dtype=jnp.float64)
    )
    assert float(neg_kelly.betting_fraction) == 0.0
    assert float(neg_kelly.expected_log_growth) == 0.0


def test_audit_financial_martingale_tracks_law_provenance_and_detects_drift() -> None:
    rng = np.random.default_rng(99)
    num_paths = 64
    num_times = 8
    times = jnp.broadcast_to(
        jnp.linspace(0.0, 1.0, num_times, dtype=jnp.float64)[None, :],
        (num_paths, num_times),
    )
    steps = rng.normal(0.0, 0.1, size=(num_paths, num_times - 1))
    zeros = np.zeros((num_paths, 1))
    martingale_states = jnp.asarray(
        np.concatenate([zeros, np.cumsum(steps, axis=1)], axis=1), dtype=jnp.float64
    )[..., None]
    drifted_states = martingale_states + 0.8 * times[..., None]
    wiener = WienerRealization.independent(
        jr.key(99),
        (1,),
        support=(0.0, 1.0),
        sample_shape=(num_paths,),
        noise_id="martingale-test-noise",
    )
    problem = MartingaleProblem(
        lambda state: state[0],
        lambda state, _time: jnp.asarray(0.0, dtype=state.dtype),
        label="discounted-price",
    )

    q_traj = StochasticTrajectory(
        times,
        martingale_states,
        valid=jnp.ones((num_paths, num_times), dtype=jnp.bool_),
        realization_axes=("sample",),
        realizations=(wiener,),
    )
    q_residuals = martingale_increments(q_traj, problem)
    q_law = _pricing_law()
    q_audit = audit_financial_martingale(q_residuals, q_law, confidence=0.99)
    assert q_audit.passed
    assert q_audit.law_family == "pricing"
    assert q_audit.numeraire_id == q_law.numeraire_id

    p_traj = StochasticTrajectory(
        times,
        drifted_states,
        valid=jnp.ones((num_paths, num_times), dtype=jnp.bool_),
        realization_axes=("sample",),
        realizations=(wiener,),
    )
    p_residuals = martingale_increments(p_traj, problem)
    p_audit = audit_financial_martingale(p_residuals, _physical_law(), confidence=0.95)
    assert not p_audit.passed
    assert p_audit.law_family == "physical"
    assert p_audit.numeraire_id is None

    with pytest.raises(TypeError):
        # ty: ignore[invalid-argument-type]
        audit_financial_martingale(q_residuals, _stress_law())


def test_sequential_spec_rejects_invalid_law_method_and_missing_fraction() -> None:
    with pytest.raises(TypeError):
        # ty: ignore[invalid-argument-type]
        SequentialTestSpec(_pricing_law())
    with pytest.raises(ValueError, match="method"):
        # ty: ignore[invalid-argument-type]
        SequentialTestSpec(_physical_law(), method="invalid")
    with pytest.raises(ValueError, match="bet_fraction is required"):
        SequentialTestSpec(_physical_law(), method="fixed_fraction")


# ---------------------------------------------------------------------------
# 2. Distribution-Free Adaptive Conformal Risk
# ---------------------------------------------------------------------------


def test_static_financial_conformal_matches_native_uq_conformal_parity() -> None:
    law = _physical_law()
    rng = np.random.default_rng(314)
    n_cal = 60
    cal_center = jnp.asarray(rng.normal(0.0, 1.0, size=(n_cal,)), dtype=jnp.float64)
    cal_scale = jnp.asarray(rng.uniform(0.5, 2.0, size=(n_cal,)), dtype=jnp.float64)
    cal_target = cal_center + cal_scale * jnp.asarray(
        rng.normal(0.0, 0.4, size=(n_cal,)), dtype=jnp.float64
    )
    eval_center = jnp.asarray([0.1, -0.2, 0.3], dtype=jnp.float64)
    eval_scale = jnp.asarray([1.0, 1.5, 0.8], dtype=jnp.float64)

    # Split conformal parity.
    split_plan = FinancialConformalPlan(law, mode="split", alpha=0.1)
    split_res = calibrate_financial_conformal(
        split_plan, cal_center, cal_target, evaluation_center=eval_center
    )
    split_ref = SplitConformal.calibrate(cal_center, cal_target, alpha=0.1)
    assert bool(split_res.valid)
    assert np.isclose(float(split_res.radius), float(split_ref.radius), atol=1.0e-14)
    assert split_res.interval is not None
    ref_split_interval = split_ref.interval(eval_center)
    assert np.allclose(
        np.asarray(split_res.interval.lower.data),
        np.asarray(ref_split_interval.lower.data),
    )
    assert np.allclose(
        np.asarray(split_res.interval.upper.data),
        np.asarray(ref_split_interval.upper.data),
    )

    # Normalized conformal parity.
    norm_plan = FinancialConformalPlan(law, mode="normalized", alpha=0.1)
    norm_res = calibrate_financial_conformal(
        norm_plan,
        cal_center,
        cal_target,
        calibration_scale=cal_scale,
        evaluation_center=eval_center,
        evaluation_scale=eval_scale,
    )
    norm_ref = NormalizedConformal.calibrate(cal_center, cal_scale, cal_target, alpha=0.1)
    assert np.isclose(float(norm_res.radius), float(norm_ref.radius), atol=1.0e-14)
    assert norm_res.interval is not None
    ref_norm_interval = norm_ref.interval(eval_center, eval_scale)
    assert np.allclose(
        np.asarray(norm_res.interval.upper.data),
        np.asarray(ref_norm_interval.upper.data),
    )

    # Functional conformal parity (e.g., volatility surface grid per scenario).
    cal_surf_c = jnp.asarray(rng.normal(0.2, 0.02, size=(n_cal, 4, 5)), dtype=jnp.float64)
    cal_surf_y = cal_surf_c + jnp.asarray(
        rng.normal(0.0, 0.01, size=(n_cal, 4, 5)), dtype=jnp.float64
    )
    eval_surf_c = jnp.asarray(rng.normal(0.2, 0.02, size=(3, 4, 5)), dtype=jnp.float64)
    func_plan = FinancialConformalPlan(
        law, mode="functional", alpha=0.1, functional_score="max"
    )
    func_res = calibrate_financial_conformal(
        func_plan, cal_surf_c, cal_surf_y, evaluation_center=eval_surf_c
    )
    func_ref = FunctionalConformal.calibrate(
        cal_surf_c, cal_surf_y, alpha=0.1, score="max"
    )
    assert np.isclose(float(func_res.radius), float(func_ref.radius), atol=1.0e-14)
    assert func_res.interval is not None
    assert func_res.interval.simultaneous

    with pytest.raises(TypeError):
        # ty: ignore[invalid-argument-type]
        FinancialConformalPlan(_pricing_law(), mode="split")


def test_adaptive_conformal_tracks_coverage_across_volatility_and_mean_shift() -> None:
    alpha = 0.1
    step_size = 0.05
    plan = FinancialConformalPlan(
        _physical_law(),
        mode="adaptive_aci",
        alpha=alpha,
        step_size=step_size,
        window_size=50,
    )
    rng = np.random.default_rng(2027)
    # Three regimes: calm -> 4x vol + mean shift -> ultra-calm.
    seg1 = rng.normal(0.0, 0.5, size=(200,))
    seg2 = rng.normal(1.5, 2.0, size=(200,))
    seg3 = rng.normal(0.0, 0.25, size=(200,))
    targets = jnp.asarray(np.concatenate([seg1, seg2, seg3]), dtype=jnp.float64)
    centers = jnp.zeros_like(targets)
    warmup = jnp.asarray(np.abs(rng.normal(0.0, 0.5, size=(50,))), dtype=jnp.float64)

    result = eqx.filter_jit(
        lambda c, y, w: evaluate_adaptive_conformal_path(plan, c, y, warmup_scores=w)
    )(centers, targets, warmup)

    assert bool(result.valid)
    assert result.empirical_coverage is not None
    assert result.adaptive_state is not None
    assert result.radius_trajectory is not None
    assert result.alpha_trajectory is not None

    # Exact Gibbs-Candes Theorem 4.1 telescoping identity:
    # (1/T) sum err_t - alpha == (alpha_1 - alpha_{T+1}) / (T * gamma)
    emp_miscoverage = 1.0 - float(result.empirical_coverage)
    final_alpha = float(result.adaptive_state.alpha_t)
    telescoped_gap = (alpha - final_alpha) / (targets.shape[0] * step_size)
    assert np.isclose(emp_miscoverage - alpha, telescoped_gap, atol=1.0e-13)
    # Long-run coverage stays tight around nominal 1 - alpha = 0.90 despite regime shift.
    assert abs(float(result.empirical_coverage) - (1.0 - alpha)) <= 0.03

    # Adaptive radius widens significantly in the high-volatility regime vs calm regime.
    radii = np.asarray(result.radius_trajectory)
    calm_finite = radii[50:190][np.isfinite(radii[50:190])]
    shock_finite = radii[260:390][np.isfinite(radii[260:390])]
    assert float(np.median(shock_finite)) > 2.0 * float(np.median(calm_finite))

    # Step-by-step online update matches scan output exactly.
    step_state = initial_adaptive_conformal_state(plan, calibration_scores=warmup)
    for idx in range(20):
        step_out = update_adaptive_conformal(step_state, plan, centers[idx], targets[idx])
        step_state = step_out.state
        assert np.isclose(
            float(step_out.alpha_used),
            float(result.alpha_trajectory[idx]),
            atol=1.0e-14,
        )
        assert np.isclose(
            float(step_out.radius),
            float(result.radius_trajectory[idx]),
            atol=1.0e-14,
            equal_nan=True,
        )


def test_adaptive_conformal_supports_surface_valued_fields() -> None:
    plan = FinancialConformalPlan(
        _physical_law(),
        mode="adaptive_aci",
        alpha=0.1,
        step_size=0.05,
        window_size=40,
    )
    rng = np.random.default_rng(88)
    horizon = 250
    centers = jnp.asarray(rng.normal(0.25, 0.02, size=(horizon, 3, 4)), dtype=jnp.float64)
    scales = jnp.asarray(rng.uniform(0.01, 0.03, size=(horizon, 3, 4)), dtype=jnp.float64)
    targets = centers + scales * jnp.asarray(
        rng.normal(0.0, 1.0, size=(horizon, 3, 4)), dtype=jnp.float64
    )
    result = evaluate_adaptive_conformal_path(plan, centers, targets, scales=scales)

    assert bool(result.valid)
    assert result.lower is not None and result.upper is not None
    assert result.lower.shape == (horizon, 3, 4)
    assert result.upper.shape == (horizon, 3, 4)
    assert result.empirical_coverage is not None
    assert abs(float(result.empirical_coverage) - 0.90) <= 0.05


# ---------------------------------------------------------------------------
# 3. DP-Governed Reusable Holdout Ledger (Thresholdout)
# ---------------------------------------------------------------------------


def _holdout_scope(name: str = "finance-holdout-scope") -> PrivateDataScope:
    definition = PrivacyDefinition(
        PrivacyUnit("holdout-observation"),
        NeighboringRelation.ADD_OR_REMOVE_ONE,
    )
    return PrivateDataScope(name, definition)


@pytest.mark.parametrize(
    ("mechanism", "accounting_method"),
    [
        pytest.param("gaussian", AccountingMethod.PLD, id="gaussian-pld"),
        pytest.param("laplace", AccountingMethod.RDP, id="laplace-rdp"),
    ],
)
def test_reusable_holdout_accounting_reproducibility_and_budget_exhaustion(
    mechanism: ThresholdoutMechanism,
    accounting_method: AccountingMethod,
) -> None:
    rng = np.random.default_rng(55)
    holdout_values = jnp.asarray(rng.uniform(0.35, 0.65, size=(250,)), dtype=jnp.float64)
    spec = ReusableHoldoutSpec(
        _holdout_scope(f"scope-{mechanism}"),
        PrivacyBudget(1.5, 1.0e-5),
        mechanism=mechanism,
        threshold=0.06,
        noise_scale=0.02,
        score_lower=0.0,
        score_upper=1.0,
        accounting_method=accounting_method,
        minimum_holdout_size=249,
    )
    init_key = jr.key(101)
    ledger = create_reusable_holdout(holdout_values, spec, key=init_key)
    replay_ledger = create_reusable_holdout(holdout_values, spec, key=init_key)
    assert ledger.ledger_id == replay_ledger.ledger_id
    assert np.isclose(
        float(ledger.perturbed_threshold), float(replay_ledger.perturbed_threshold)
    )
    assert not ledger.budget_exhausted
    assert ledger.research_only
    assert not ledger.public_release_allowed

    # Training score uses the public synthetic distribution mean, not the holdout.
    holdout_mean = float(jnp.mean(holdout_values))
    q1_key = jr.key(202)
    ledger1, receipt1 = query_reusable_holdout(
        ledger,
        0.5,
        key=q1_key,
        evaluator=lambda data: data,
        query_id="cand-generalizing",
    )
    replay1, replay_receipt1 = query_reusable_holdout(
        replay_ledger,
        0.5,
        key=q1_key,
        evaluator=lambda data: data,
        query_id="cand-generalizing",
    )
    assert ledger1.ledger_id == replay1.ledger_id
    assert receipt1.receipt_id == replay_receipt1.receipt_id
    assert np.isclose(
        float(receipt1.released_score), float(replay_receipt1.released_score)
    )
    assert not receipt1.overfit_triggered
    assert float(receipt1.released_score) == 0.5
    # Research-only non-production certificate flags preserved!
    assert not receipt1.public_release_allowed
    assert not receipt1.qualification_released
    assert receipt1.research_only
    with pytest.raises(PermissionError, match="not qualified"):
        receipt1.certificate.require_public_release()

    # Overfitting query: training score severely inflated (0.98 vs holdout ~0.50).
    ledger2, receipt2 = query_reusable_holdout(
        ledger1,
        0.98,
        key=jr.key(303),
        evaluator=lambda row: row,
        query_id="cand-overfit",
    )
    assert receipt2.overfit_triggered
    # Released score is noisy holdout (~0.50), NOT the inflated training score (0.98).
    assert abs(float(receipt2.released_score) - holdout_mean) < 0.20
    # The same comparison-and-release bound applies on either outcome.
    assert receipt1.trace == receipt2.trace
    assert ledger2.epsilon_spent > ledger1.epsilon_spent
    assert ledger2.epsilon_spent <= spec.budget.epsilon + 1.0e-8

    # Exhaust a tight budget and confirm fail-closed refusal.
    tight_spec = ReusableHoldoutSpec(
        _holdout_scope(f"tight-{mechanism}"),
        PrivacyBudget(0.65, 1.0e-5),
        mechanism=mechanism,
        threshold=0.05,
        noise_scale=0.025,
        score_lower=0.0,
        score_upper=1.0,
        minimum_holdout_size=249,
        accounting_method=accounting_method,
    )
    tight_ledger = create_reusable_holdout(holdout_values, tight_spec, key=jr.key(404))
    queries_completed = 0
    while not tight_ledger.budget_exhausted and queries_completed < 40:
        queries_completed += 1
        tight_ledger, _ = query_reusable_holdout(
            tight_ledger,
            0.95,
            key=jr.key(500 + queries_completed),
            evaluator=lambda row: row,
            query_id=f"tight-q-{queries_completed}",
        )
    assert tight_ledger.budget_exhausted
    assert queries_completed >= 1
    assert tight_ledger.epsilon_spent <= tight_spec.budget.epsilon + 1.0e-8
    with pytest.raises(ValueError, match="exhausted"):
        query_reusable_holdout(
            tight_ledger,
            0.5,
            key=jr.key(999),
            evaluator=lambda row: row,
            query_id="after-exhaustion",
        )


def test_reusable_holdout_rejects_legacy_keys_and_duplicate_query_ids() -> None:
    holdout = jnp.asarray(np.linspace(0.2, 0.8, 100), dtype=jnp.float64)
    spec = ReusableHoldoutSpec(
        _holdout_scope("validation-scope"),
        PrivacyBudget(2.0, 1.0e-5),
        noise_scale=0.04,
        minimum_holdout_size=99,
    )
    with pytest.raises(TypeError, match="PRNG"):
        create_reusable_holdout(holdout, spec, key=jr.PRNGKey(0))

    ledger = create_reusable_holdout(holdout, spec, key=jr.key(1))
    ledger1, _ = query_reusable_holdout(
        ledger, 0.5, key=jr.key(2), evaluator=lambda row: row, query_id="dup-id"
    )
    with pytest.raises(ValueError, match="Duplicate"):
        query_reusable_holdout(
            ledger1, 0.5, key=jr.key(3), evaluator=lambda row: row, query_id="dup-id"
        )


def test_sealed_holdout_bounds_every_row_score_before_noising() -> None:
    candidates = jnp.array([jnp.nan, jnp.inf, -jnp.inf, -2.0, 2.0, 0.0])
    bounded = jnp.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.0])
    indices = jnp.arange(240) % candidates.size
    rows = jnp.column_stack((indices, bounded[indices]))
    spec = ReusableHoldoutSpec(
        _holdout_scope(),
        PrivacyBudget(4.0, 1e-5),
        threshold=0.1,
        noise_scale=0.01,
        score_lower=-0.5,
        score_upper=0.5,
        minimum_holdout_size=239,
    )
    ledger = create_reusable_holdout(rows, spec, key=jr.key(11))
    # Reuse keys only to compare these separate synthetic replays.
    key = jr.key(12)
    charged, receipt = query_reusable_holdout(
        ledger, 0.5, key=key, evaluator=lambda row: candidates[row[0].astype(jnp.int32)]
    )
    _, reference = query_reusable_holdout(
        ledger, 0.5, key=key, evaluator=lambda row: row[1]
    )
    assert receipt.overfit_triggered and reference.overfit_triggered
    assert float(receipt.released_score) == pytest.approx(float(reference.released_score))
    assert charged.query_count == 1
    assert 0.0 < charged.epsilon_spent <= spec.budget.epsilon


def test_add_remove_holdout_evidence_does_not_depend_on_private_size_or_values() -> None:
    spec = ReusableHoldoutSpec(
        _holdout_scope(),
        PrivacyBudget(4.0, 1e-5),
        mechanism="laplace",
        noise_scale=0.025,
        minimum_holdout_size=79,
        accounting_method=AccountingMethod.RDP,
    )
    smaller = jnp.zeros(79)
    larger = jnp.append(smaller, 1.0)
    receipts = []
    for data, index in ((smaller, 13), (larger, 15)):
        ledger = create_reusable_holdout(data, spec, key=jr.key(index))
        _, receipt = query_reusable_holdout(
            ledger, 0.0, key=jr.key(index + 1), evaluator=lambda row: row
        )
        receipts.append(receipt)
        sensitivity = 1.0 / 80  # attained by adding a score of 1 to 79 zeros
        assert receipt.certificate.query_l2_sensitivity == pytest.approx(sensitivity)
        assert receipt.trace.event_record == {
            "kind": "composed",
            "events": [
                {"kind": "laplace", "noise_multiplier": 8.0},
                {"kind": "laplace", "noise_multiplier": 2.0},
            ],
        }
    assert receipts[0].epsilon_spent == receipts[1].epsilon_spent
    assert receipts[0].score_provenance_id == receipts[1].score_provenance_id


def test_external_holdout_scores_validate_public_inputs() -> None:
    spec = ReusableHoldoutSpec(
        _holdout_scope(),
        PrivacyBudget(4.0, 1e-5),
        noise_scale=0.025,
        minimum_holdout_size=79,
    )
    ledger = create_reusable_holdout(jnp.zeros(79), spec, key=jr.key(16))
    out_of_range = jnp.asarray([2.0])
    with pytest.raises(ValueError, match="must be finite"):
        query_reusable_holdout(
            ledger,
            0.0,
            key=jr.key(17),
            holdout_scores=jnp.asarray([jnp.nan]),
            clip_scores=True,
        )
    with pytest.raises(ValueError, match="must lie within"):
        query_reusable_holdout(ledger, 0.0, key=jr.key(18), holdout_scores=out_of_range)
    _, receipt = query_reusable_holdout(
        ledger, 0.0, key=jr.key(19), holdout_scores=out_of_range, clip_scores=True
    )
    assert receipt.overfit_triggered
    assert float(receipt.released_score) == pytest.approx(1.0, abs=0.1)


# ---------------------------------------------------------------------------
# 4. MaxEnt Entropy Pooling, Wasserstein Reduction, and Generative Scenarios
# ---------------------------------------------------------------------------


def _synthetic_scenario_set(
    *,
    num_scenarios: int = 160,
    num_times: int = 3,
    num_factors: int = 2,
    seed: int = 42,
) -> FinancialScenarioSet:
    rng = np.random.default_rng(seed)
    increments = rng.normal(0.0, 0.08, size=(num_scenarios, num_times, num_factors))
    values = jnp.asarray(np.cumsum(increments, axis=1), dtype=jnp.float64)
    weights = jnp.full((num_scenarios,), 1.0 / num_scenarios, dtype=jnp.float64)
    times = jnp.linspace(0.25, 0.25 * num_times, num_times, dtype=jnp.float64)
    valid = jnp.ones((num_scenarios, num_times), dtype=jnp.bool_)
    return FinancialScenarioSet(
        values,
        weights,
        times,
        valid,
        _physical_law(),
        "synthetic-factor-paths",
        f"realization-{seed}",
    )


def test_tilt_scenarios_maxent_matches_moments_below_1e_6_and_flags_infeasible() -> None:
    scenarios = _synthetic_scenario_set(num_scenarios=200, num_times=2, num_factors=2)
    terminal = scenarios.values[:, -1, :]
    observables = jnp.stack([terminal[:, 0], terminal[:, 1], terminal[:, 0] ** 2], axis=1)
    prior_mean = jnp.mean(observables, axis=0)
    target = jnp.asarray(
        [
            float(prior_mean[0]) + 0.025,
            float(prior_mean[1]) - 0.02,
            float(prior_mean[2]) * 1.15,
        ],
        dtype=jnp.float64,
    )
    result = tilt_scenarios_maxent(
        scenarios,
        observables,
        target,
        numeric_id="tilted-moments-1",
        observable_names=("f0_mean", "f1_mean", "f0_second_moment"),
        regularization=1.0e-10,
    )

    assert bool(result.converged)
    assert bool(result.within_convex_support)
    assert bool(result.support_valid)
    assert float(result.max_moment_residual) < 1.0e-6
    assert float(result.relative_entropy) > 0.0
    assert float(result.effective_sample_size) > 20.0
    assert result.scenarios.law == scenarios.law
    assert result.scenarios.semantic_id == scenarios.semantic_id
    assert np.isclose(float(jnp.sum(result.scenarios.weights)), 1.0, atol=1.0e-10)

    # Moment target strictly outside convex hull fails support check closed.
    infeasible_target = jnp.asarray([10.0, 0.0, float(prior_mean[2])], dtype=jnp.float64)
    infeasible = tilt_scenarios_maxent(
        scenarios,
        observables,
        infeasible_target,
        numeric_id="tilted-infeasible",
    )
    assert not bool(infeasible.within_convex_support)
    assert not bool(infeasible.support_valid)


def test_reduce_scenarios_wasserstein_preserves_law_and_reports_distortion() -> None:
    # Build 4 well-separated scenario clusters (32 total scenarios).
    rng = np.random.default_rng(17)
    centers = np.asarray(
        [
            [[-1.0, -1.0], [-1.2, -0.8]],
            [[1.0, -1.0], [1.2, -0.9]],
            [[-1.0, 1.0], [-0.9, 1.1]],
            [[1.0, 1.0], [1.1, 1.2]],
        ],
        dtype=np.float64,
    )
    points = np.concatenate(
        [c[None, :, :] + rng.normal(0.0, 0.05, size=(8, 2, 2)) for c in centers],
        axis=0,
    )
    weights = jnp.full((32,), 1.0 / 32.0, dtype=jnp.float64)
    times = jnp.asarray([0.5, 1.0], dtype=jnp.float64)
    valid = jnp.ones((32, 2), dtype=jnp.bool_)
    scenarios = FinancialScenarioSet(
        jnp.asarray(points, dtype=jnp.float64),
        weights,
        times,
        valid,
        _physical_law(),
        "clustered-paths",
        "clustered-source-1",
    )

    free_res = reduce_scenarios_wasserstein(
        scenarios,
        4,
        numeric_id="reduced-free-4",
        method="free_support_barycenter",
        epsilon=0.05,
        outer_iterations=15,
    )
    fixed_res = reduce_scenarios_wasserstein(
        scenarios,
        4,
        numeric_id="reduced-fixed-4",
        method="fixed_support_sinkhorn",
        epsilon=0.05,
    )
    coarse_res = reduce_scenarios_wasserstein(
        scenarios,
        2,
        numeric_id="reduced-free-2",
        method="free_support_barycenter",
        epsilon=0.05,
        outer_iterations=15,
    )

    for res in (free_res, fixed_res):
        assert bool(res.converged)
        assert res.scenarios.law == scenarios.law
        assert res.scenarios.semantic_id == scenarios.semantic_id
        assert res.scenarios.scenario_capacity == 4
        assert np.isclose(float(jnp.sum(res.scenarios.weights)), 1.0, atol=1.0e-8)
        assert float(res.transport_cost) >= 0.0
        assert float(res.wasserstein_distance) >= 0.0
        assert res.coupling.shape == (32, 4)

    # Free-support barycenter centers each cluster tightly -> small nearest distortion.
    assert float(free_res.nearest_distortion) < float(coarse_res.nearest_distortion)
    assert float(free_res.nearest_distortion) < 0.05


class _LinearShiftVectorField(phx.StrictModule):
    matrix: Array
    shift: Array

    def __call__(self, _time: Array, state: Array, _args: object) -> Array:
        return self.matrix @ state + self.shift


def _make_flow_law(
    matrix: Array,
    shift: Array,
    *,
    conditional: bool = False,
    context_id: str = "regime-calm",
) -> ContinuousFlowLaw | ConditionalContinuousFlowLaw:
    dim = matrix.shape[0]
    system = phx.dynamics.ContinuousSystem(
        _LinearShiftVectorField(matrix=matrix, shift=shift),
        state_layout=phx.dynamics.StateLayout((dim,)),
        system_id="finance-generative-flow-test",
    )
    evolution = phx.solver.ContinuousEvolution(
        system,
        rtol=1.0e-7,
        atol=1.0e-9,
        max_steps=1024,
    )
    family = phx.uq.MultivariateNormalFamily(dim)
    base_law = family.law_from_location_covariance(
        jnp.zeros((dim,), dtype=jnp.float64),
        4.0e-4 * jnp.eye(dim, dtype=jnp.float64),
    )
    transport = ContinuousTransport(base_law, evolution)
    if conditional:
        return ConditionalContinuousFlowLaw(
            transport,
            jnp.asarray([1.0], dtype=jnp.float64),
            input_policy="fixed-context",
            context_id=context_id,
        )
    return ContinuousFlowLaw(transport)


def test_generative_scenario_adapter_flow_and_positivity_audit() -> None:
    # 2 time steps x 2 factors = 4D state.
    # Factor 0: positive spot around +10, Factor 1: decreasing discount [0.95, 0.80].
    matrix = jnp.zeros((4, 4), dtype=jnp.float64)
    shift = jnp.asarray([10.0, 0.95, 10.5, 0.80], dtype=jnp.float64)
    cond_flow = _make_flow_law(matrix, shift, conditional=True, context_id="vol-low")
    p_law = _physical_law("flow-p-law")
    grid_times = jnp.asarray([0.5, 1.0], dtype=jnp.float64)
    adapter = GenerativeScenarioAdapter(
        cond_flow,
        p_law,
        times=grid_times,
        factor_count=2,
        semantic_id="flow-generated-factors",
        positive_factor_indices=(0, 1),
        monotone_decreasing_time_indices=(1,),
        arbitrage_tolerance=1.0e-6,
    )
    result = sample_conditional_scenarios(
        adapter,
        jr.key(11),
        24,
        numeric_id="flow-sample-1",
    )

    assert bool(result.generator_successful)
    assert bool(result.audit.passed)
    assert bool(result.accepted)
    assert result.context_id == "vol-low"
    assert result.scenarios.law == p_law
    assert result.scenarios.values.shape == (24, 2, 2)
    assert np.isclose(float(jnp.sum(result.scenarios.weights)), 1.0, atol=1.0e-12)

    # Negative-shift flow triggers fail-closed positivity audit under StressLaw.
    neg_flow = _make_flow_law(
        matrix,
        jnp.asarray([-5.0, 0.9, -5.0, 0.8], dtype=jnp.float64),
        conditional=False,
    )
    stress_adapter = GenerativeScenarioAdapter(
        neg_flow,
        _stress_law("stress-neg-flow"),
        times=grid_times,
        factor_count=2,
        semantic_id="stress-flow-paths",
        positive_factor_indices=(0,),
    )
    stress_res = sample_conditional_scenarios(
        stress_adapter,
        jr.key(12),
        12,
        numeric_id="stress-sample-1",
    )
    assert bool(stress_res.generator_successful)
    assert not bool(stress_res.audit.positivity_passed)
    assert not bool(stress_res.accepted)
    assert float(stress_res.audit.positivity_violation) > 0.0

    # Generative adapter strictly refuses PricingLaw to prevent silent P/Q relabeling.
    with pytest.raises(TypeError):
        GenerativeScenarioAdapter(
            cond_flow,
            # ty: ignore[invalid-argument-type]
            _pricing_law(),
            times=grid_times,
            factor_count=2,
            semantic_id="forbidden-q-flow",
        )


def test_generative_scenario_adapter_guided_reverse_diffusion() -> None:
    initial_scale = 0.05
    terminal_scale = 1.0
    log_ratio = math.log(terminal_scale / initial_scale)
    process = phx.stochastic.VarianceExplodingDiffusion(
        2, initial_scale=initial_scale, terminal_scale=terminal_scale
    )
    state_domain = phx.domain.HyperRectangle(
        jnp.full((2,), -50.0), jnp.full((2,), 50.0), label="x"
    )
    target_domain = phx.domain.HyperRectangle(
        jnp.full((2,), -10.0), jnp.full((2,), 10.0), label="target"
    )
    domain = state_domain @ phx.domain.TimeInterval(0.0, 1.0) @ target_domain

    def base_score_fn(state: Array, time: Array) -> Array:
        variance = (initial_scale * jnp.exp(log_ratio * time)) ** 2
        return -state / variance

    def guidance_log_lik(state: Array, time: Array, target: Array) -> Array:
        variance = (initial_scale * jnp.exp(log_ratio * time)) ** 2
        return -0.5 * jnp.sum((state - target) ** 2) / variance

    base_fn = domain.Function("x", "t")(base_score_fn)
    reverse = ReverseDiffusion(
        process,
        base_fn,
        process.asymptotic_terminal_reference(),
        score_id="ve-gaussian-base",
        dt0=0.05,
        wiener_tolerance=1.0e-3,
    )
    base_field = StateTimeScoreField(base_fn, state_label="x", time_label="t")
    guidance = TimeConditionedLikelihoodGuidance(
        domain.Function("x", "t", "target")(guidance_log_lik),
        context_labels=("target",),
    )
    guided = GuidedScoreField(base_field, (guidance,))
    stress = _stress_law("guided-diffusion-stress")
    adapter = GenerativeScenarioAdapter(
        reverse,
        stress,
        times=jnp.asarray([1.0], dtype=jnp.float64),
        factor_count=2,
        semantic_id="guided-diffusion-scenarios",
        guided_score=guided,
    )
    ctx = ScoreContext({"target": jnp.asarray([2.0, -2.0], dtype=jnp.float64)})
    result = sample_conditional_scenarios(
        adapter,
        jr.key(21),
        16,
        numeric_id="guided-diff-1",
        context=ctx,
    )

    assert bool(result.generator_successful)
    assert bool(result.accepted)
    assert result.scenarios.law == stress
    assert result.scenarios.values.shape == (16, 1, 2)
    mean_sample = np.mean(np.asarray(result.scenarios.values[:, 0, :]), axis=0)
    # Equal-precision base N(0, var) and likelihood N([2, -2], var) -> mean [1, -1].
    assert mean_sample[0] > 0.7
    assert mean_sample[1] < -0.7


@pytest.mark.strict_jax
def test_strict_jax_dtype_promotion_for_sequential_and_aci_kernels() -> None:
    p_law = _physical_law("strict-jax-p-law")
    seq_spec = SequentialTestSpec(p_law, null_mean=0.0, alpha=0.05, scale_bound=1.0)
    obs = jnp.asarray([0.1, 0.2, -0.05, 0.15, 0.25], dtype=jnp.float64)
    seq_res = eqx.filter_jit(evaluate_e_process_path)(obs, seq_spec)
    assert bool(seq_res.valid)
    assert seq_res.e_values.dtype == jnp.dtype(jnp.float64)

    aci_plan = FinancialConformalPlan(
        p_law, mode="adaptive_aci", alpha=0.1, step_size=0.05, window_size=10
    )
    centers = jnp.zeros((15,), dtype=jnp.float64)
    targets = jnp.linspace(-0.2, 0.2, 15, dtype=jnp.float64)
    aci_res = eqx.filter_jit(
        lambda c, y: evaluate_adaptive_conformal_path(aci_plan, c, y)
    )(centers, targets)
    assert bool(aci_res.valid)
    assert aci_res.alpha_trajectory is not None
    assert aci_res.alpha_trajectory.dtype == jnp.dtype(jnp.float64)


# ---------------------------------------------------------------------------
# 5. Targeted Regression Tests (Sequential, Holdout, Conformal, Scenarios)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "bet_fraction"),
    [
        pytest.param("ons", None, id="ons"),
        pytest.param("grapa", None, id="grapa"),
        pytest.param("fixed_fraction", 0.3, id="fixed_fraction"),
    ],
)
def test_two_sided_e_process_predictable_bets_satisfy_exact_wealth_ratio(
    method: EProcessBettingMethod,
    bet_fraction: float | None,
) -> None:
    null_mean = 0.05
    spec = SequentialTestSpec(
        _physical_law("two-sided-bet-law"),
        null_mean=null_mean,
        alpha=0.05,
        scale_bound=1.0,
        method=method,
        bet_fraction=bet_fraction,
        alternative="two-sided",
    )
    rng = np.random.default_rng(707)
    obs = jnp.asarray(
        np.clip(rng.normal(0.18, 0.35, size=(40,)), -0.8, 0.8), dtype=jnp.float64
    )
    res = evaluate_e_process_path(obs, spec)
    assert bool(res.valid)
    e_prev = jnp.concatenate((jnp.asarray([1.0], dtype=jnp.float64), res.e_values[:-1]))
    ratios = res.e_values / e_prev
    expected_ratios = 1.0 + res.predictable_bets * (obs - null_mean)
    np.testing.assert_allclose(
        np.asarray(ratios), np.asarray(expected_ratios), rtol=1.0e-12, atol=1.0e-12
    )


def test_update_e_process_rejects_complex_without_warning_and_cs_alternatives_empty() -> (
    None
):
    spec = SequentialTestSpec(
        _physical_law("complex-check-law"),
        null_mean=0.0,
        alpha=0.05,
        scale_bound=1.0,
        method="ons",
        alternative="two-sided",
    )
    state = initial_e_process_state(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError, match="real-valued"):
            update_e_process(state, 0.1 + 0.2j, spec)

    # Empty confidence set (all grid points {-1, 0, +1} rejected by constant X=0.5):
    # valid must be False and empty steps must emit NaN (never zero-width point interval).
    const_obs = jnp.full((80,), 0.5, dtype=jnp.float64)
    empty_cs = anytime_confidence_sequence(
        const_obs, spec, domain_bounds=(-1.0, 1.0), grid_size=3
    )
    assert not bool(empty_cs.valid)
    empty_mask = ~np.asarray(empty_cs.nonempty_at_time)
    assert bool(np.any(empty_mask))
    assert bool(np.all(np.isnan(np.asarray(empty_cs.lower)[empty_mask])))
    assert bool(np.all(np.isnan(np.asarray(empty_cs.upper)[empty_mask])))
    assert bool(np.all(np.isnan(np.asarray(empty_cs.width)[empty_mask])))

    # Matching one-sided confidence sequences ("greater" and "less").
    rng = np.random.default_rng(2028)
    draws = rng.uniform(size=(200,))
    obs = jnp.asarray(np.where(draws < 0.625, 0.65, -5.0 / 12.0), dtype=jnp.float64)
    true_mean = 0.25
    spec_gt = SequentialTestSpec(
        _physical_law("cs-gt"), alpha=0.05, scale_bound=1.0, alternative="greater"
    )
    spec_lt = SequentialTestSpec(
        _physical_law("cs-lt"), alpha=0.05, scale_bound=1.0, alternative="less"
    )
    cs_gt = anytime_confidence_sequence(
        obs, spec_gt, domain_bounds=(-1.0, 1.0), grid_size=101
    )
    cs_lt = anytime_confidence_sequence(
        obs, spec_lt, domain_bounds=(-1.0, 1.0), grid_size=101
    )
    cs_2s = anytime_confidence_sequence(
        obs, spec, domain_bounds=(-1.0, 1.0), grid_size=101
    )

    assert bool(cs_gt.valid) and bool(cs_lt.valid) and bool(cs_2s.valid)
    np.testing.assert_allclose(np.asarray(cs_gt.upper), 1.0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(cs_lt.lower), -1.0, atol=1e-14)
    assert bool(jnp.all(cs_gt.lower <= true_mean))
    assert bool(jnp.all(cs_lt.upper >= true_mean))
    assert float(cs_gt.lower[-1]) > float(cs_2s.lower[-1]) - 1e-12
    assert float(cs_lt.upper[-1]) < float(cs_2s.upper[-1]) + 1e-12


def test_reusable_holdout_adjacency_sensitivity_zero_delta_and_external_provenance() -> (
    None
):
    holdout = jnp.asarray(np.linspace(0.2, 0.8, 50), dtype=jnp.float64)
    add_remove_scope = PrivateDataScope(
        "add-remove-scope",
        PrivacyDefinition(
            PrivacyUnit("row"),
            NeighboringRelation.ADD_OR_REMOVE_ONE,
        ),
    )
    replace_scope = PrivateDataScope(
        "replace-scope",
        PrivacyDefinition(
            PrivacyUnit("row"),
            NeighboringRelation.REPLACE_ONE,
        ),
    )
    add_spec = ReusableHoldoutSpec(
        add_remove_scope,
        PrivacyBudget(5.0, 1.0e-5),
        mechanism="gaussian",
        noise_scale=0.15,
        score_lower=0.0,
        score_upper=2.0,
        minimum_holdout_size=40,
        accounting_method=AccountingMethod.PLD,
    )
    rep_spec = ReusableHoldoutSpec(
        replace_scope,
        PrivacyBudget(5.0, 1.0e-5),
        mechanism="gaussian",
        noise_scale=0.15,
        score_lower=0.0,
        score_upper=2.0,
        accounting_method=AccountingMethod.PLD,
    )
    add_ledger = create_reusable_holdout(holdout, add_spec, key=jr.key(1))
    rep_ledger = create_reusable_holdout(holdout, rep_spec, key=jr.key(1))

    # Add/remove uses the public domain; replacement preserves the observed size.
    assert add_ledger.sensitivity == pytest.approx(2.0 / 41.0, rel=1e-13)
    assert rep_ledger.sensitivity == pytest.approx(2.0 / 50.0, rel=1e-13)

    # Fresh ledger (query_count == 0) reports 0.0 delta_spent and epsilon_spent.
    assert add_ledger.query_count == 0
    assert add_ledger.delta_spent == 0.0
    assert add_ledger.epsilon_spent == 0.0

    # The smallest admissible sample depends on the declared public domain.
    singleton = jnp.asarray([0.5], dtype=jnp.float64)
    with pytest.raises(ValueError, match="public minimum_holdout_size"):
        create_reusable_holdout(singleton, add_spec, key=jr.key(2))
    rep_single = create_reusable_holdout(singleton, rep_spec, key=jr.key(2))
    assert rep_single.sensitivity == pytest.approx(2.0, rel=1e-13)

    # Provenance distinguishes sealed_evaluator vs external_scores.
    ledger_eval, receipt_eval = query_reusable_holdout(
        add_ledger,
        0.5,
        key=jr.key(10),
        evaluator=lambda data: data,
        query_id="q-sealed",
    )
    ledger_ext, receipt_ext = query_reusable_holdout(
        add_ledger,
        0.5,
        key=jr.key(10),
        holdout_scores=jnp.asarray([0.25, 0.75]),
        query_id="q-sealed",
    )
    assert receipt_eval.score_source == "sealed_evaluator"
    assert receipt_eval.score_provenance_id == add_remove_scope.scope_contract_id
    assert receipt_ext.score_source == "external_scores"
    assert receipt_ext.score_provenance_id != add_ledger.holdout_data_id
    assert receipt_eval.receipt_id != receipt_ext.receipt_id
    assert ledger_eval.ledger_id != ledger_ext.ledger_id


def test_adaptive_conformal_empty_interval_and_invalid_step_accounting() -> None:
    plan = FinancialConformalPlan(
        _physical_law("aci-empty-invalid"),
        mode="adaptive_aci",
        alpha=0.3,
        step_size=0.05,
        window_size=5,
    )
    warmup = jnp.asarray([0.1, 0.2, 0.3, 0.4, 0.5], dtype=jnp.float64)
    base_state = initial_adaptive_conformal_state(plan, calibration_scores=warmup)
    # Force alpha_t >= 1.0 to exercise empty_set=True.
    high_alpha_state = eqx.tree_at(
        lambda s: s.alpha_t, base_state, jnp.asarray(1.05, dtype=jnp.float64)
    )
    step = update_adaptive_conformal(
        high_alpha_state,
        plan,
        jnp.asarray(1.5, dtype=jnp.float64),
        jnp.asarray(1.5, dtype=jnp.float64),
    )
    assert bool(step.valid)
    assert bool(step.empty_set)
    assert bool(step.miscovered)
    assert bool(jnp.isposinf(step.lower))
    assert bool(jnp.isneginf(step.upper))

    # Invalid step must not increment state.step and must be excluded from averages.
    centers = jnp.zeros((4,), dtype=jnp.float64)
    # Step 0 covered (err=0), Step 1 miscovered (err=1), Step 2 NaN -> invalid for steps 2 & 3.
    targets = jnp.asarray([0.05, 10.0, jnp.nan, 0.05], dtype=jnp.float64)
    path_res = evaluate_adaptive_conformal_path(
        plan, centers, targets, warmup_scores=warmup
    )
    assert not bool(path_res.valid)
    assert path_res.adaptive_state is not None
    assert int(path_res.adaptive_state.step) == 2
    assert float(path_res.adaptive_state.empirical_miscoverage) == pytest.approx(0.5)
    assert path_res.empirical_coverage is not None
    assert float(path_res.empirical_coverage) == pytest.approx(0.5)

    # All-invalid path has step == 0 and NaN empirical_coverage.
    all_bad = evaluate_adaptive_conformal_path(
        plan, centers, jnp.full((4,), jnp.nan, dtype=jnp.float64), warmup_scores=warmup
    )
    assert not bool(all_bad.valid)
    assert all_bad.adaptive_state is not None
    assert int(all_bad.adaptive_state.step) == 0
    assert all_bad.empirical_coverage is not None
    assert math.isnan(float(all_bad.empirical_coverage))


class _LinearEuclideanCost(AbstractGroundCost):
    """Linear L2 ground cost ||x - y||_2 for 1-Wasserstein testing."""

    def pairwise(self, left: ArrayLike, right: ArrayLike, /) -> Array:
        diff = jnp.asarray(left, dtype=jnp.float64) - jnp.asarray(
            right, dtype=jnp.float64
        )
        return jnp.sqrt(jnp.sum(diff * diff) + jnp.asarray(1.0e-30, dtype=jnp.float64))

    @property
    def cost_id(self) -> str:
        return "linear-euclidean-test"


def test_wasserstein_distance_linear_vs_squared_cost_and_maxent_empty_retained() -> None:
    scenarios = _synthetic_scenario_set(
        num_scenarios=24, num_times=2, num_factors=2, seed=9
    )
    linear_res = reduce_scenarios_wasserstein(
        scenarios,
        4,
        numeric_id="linear-w1",
        method="fixed_support_sinkhorn",
        cost=_LinearEuclideanCost(),
        epsilon=0.05,
    )
    squared_res = reduce_scenarios_wasserstein(
        scenarios,
        4,
        numeric_id="squared-w2",
        method="fixed_support_sinkhorn",
        cost=SquaredEuclideanCost(),
        epsilon=0.05,
    )
    assert bool(linear_res.converged) and bool(squared_res.converged)
    # Linear cost: W_1 == transport_cost (NOT sqrt(transport_cost)).
    np.testing.assert_allclose(
        float(linear_res.wasserstein_distance),
        float(linear_res.transport_cost),
        rtol=1e-12,
        atol=1e-12,
    )
    # Squared-L2 cost: W_2 == sqrt(transport_cost).
    np.testing.assert_allclose(
        float(squared_res.wasserstein_distance),
        math.sqrt(float(squared_res.transport_cost)),
        rtol=1e-12,
        atol=1e-12,
    )

    # Empty retained_local in MaxEnt tilting fails closed.
    active_host = np.arange(scenarios.scenario_capacity, dtype=np.int64)
    with pytest.raises(ValueError, match="no finite positive-probability scenarios"):
        _build_tilted_scenario_set(
            scenarios,
            active_host,
            jnp.zeros((scenarios.scenario_capacity,), dtype=jnp.float64),
            "empty-tilt",
        )
    with pytest.raises(ValueError, match="no finite positive-probability scenarios"):
        _build_tilted_scenario_set(
            scenarios,
            active_host,
            jnp.full((scenarios.scenario_capacity,), jnp.nan, dtype=jnp.float64),
            "nan-tilt",
        )
