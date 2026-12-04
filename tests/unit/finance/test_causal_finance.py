#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax import causal
from phydrax.finance.core import (
    FinanceEvidenceBinding,
    PhysicalLaw,
    PricingLaw,
    StressLaw,
)
from phydrax.finance.econometrics._causal_structure import (
    CausalStructurePlan,
    discover_financial_causal_graph,
    estimate_competing_risks_survival,
    evaluate_regime_transportability,
    falsify_causal_factor_graph,
)
from phydrax.finance.execution._causal_impact import (
    CausalImpactDataset,
    estimate_impact_aipw,
    estimate_impact_iv,
    estimate_impact_msm,
    estimate_impact_tmle,
    evaluate_off_policy_execution,
)
from phydrax.finance.risk._counterfactual import (
    CounterfactualStressPlan,
    evaluate_counterfactual_stress,
)


def _physical_law(
    law_id: str = "physical-exec-law", layout: str = "layout-alpha"
) -> PhysicalLaw:
    return PhysicalLaw(law_id, "synthetic-physical-provenance", layout, "filtration-base")


def _pricing_law() -> PricingLaw:
    return PricingLaw(
        "pricing-law-q",
        "synthetic-pricing-provenance",
        "layout-alpha",
        "filtration-base",
        "risk-neutral",
        "cash-account",
        "uncollateralized",
    )


def _stress_law(law_id: str = "stress-counterfactual-law") -> StressLaw:
    return StressLaw(
        law_id,
        "synthetic-stress-provenance",
        "layout-alpha",
        "filtration-base",
    )


def _evidence(tag: str = "ws3") -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (f"data-{tag}",),
        (f"model-{tag}",),
        (f"num-{tag}",),
        (f"use-{tag}",),
    )


def _confounded_execution_dataset(
    *,
    n_slices: int = 1200,
    true_impact: float = 0.75,
    seed: int = 42,
) -> tuple[CausalImpactDataset, float]:
    rng = np.random.default_rng(seed)
    drift = rng.uniform(-1.5, 1.5, size=n_slices)
    vol = rng.uniform(-1.5, 1.5, size=n_slices)
    covariates = np.column_stack((drift, vol))
    logits = 1.4 * drift - 0.5 * vol
    propensity = 1.0 / (1.0 + np.exp(-logits))
    action = (rng.uniform(size=n_slices) < propensity).astype(np.float64)
    noise = rng.normal(scale=0.25, size=n_slices)
    price_change = true_impact * action + 2.5 * drift + 0.6 * vol + noise
    slice_times = np.arange(1, n_slices + 1, dtype=np.int64) * 1_000_000
    available_times = slice_times - 10_000
    naive_ols = float(
        np.mean(price_change[action > 0.5]) - np.mean(price_change[action <= 0.5])
    )
    dataset = CausalImpactDataset(
        pre_trade_covariates=covariates,
        signed_trade_sizes=action,
        post_trade_price_changes=price_change,
        slice_times_ns=slice_times,
        available_times_ns=available_times,
        covariate_names=("pre_drift", "pre_vol"),
        law=_physical_law(),
        evidence=_evidence("exec"),
    )
    return dataset, naive_ols


def test_aipw_and_tmle_deconfound_market_impact_when_naive_ols_is_biased() -> None:
    true_impact = 0.75
    dataset, naive_ols = _confounded_execution_dataset(
        n_slices=1200,
        true_impact=true_impact,
        seed=42,
    )
    assert abs(naive_ols - true_impact) > 1.2

    aipw = estimate_impact_aipw(dataset, key=jax.random.key(11))
    tmle = estimate_impact_tmle(dataset, key=jax.random.key(13))

    assert bool(aipw.successful)
    assert aipw.overlap is not None and bool(aipw.overlap.successful)
    assert aipw.identification_basis == causal.IdentificationBasis.ADJUSTMENT.value
    assert aipw.law == dataset.law
    assert float(aipw.effect) == pytest.approx(true_impact, abs=0.06)
    assert float(aipw.per_unit_impact) == pytest.approx(true_impact, abs=0.06)
    assert float(aipw.standard_error) > 0.0
    assert float(aipw.interval_lower) < true_impact < float(aipw.interval_upper)
    assert float(aipw.e_value) > 1.5
    assert float(aipw.e_value_ci) > 1.5

    assert bool(tmle.successful)
    assert tmle.overlap is not None and bool(tmle.overlap.successful)
    assert float(tmle.effect) == pytest.approx(true_impact, abs=0.06)
    assert float(tmle.standard_error) > 0.0
    assert float(tmle.interval_lower) < true_impact < float(tmle.interval_upper)
    assert tmle.influence is not None
    assert float(jnp.mean(tmle.influence)) == pytest.approx(0.0, abs=1.0e-10)
    assert float(tmle.e_value) > 1.5


def test_aipw_and_tmle_fail_closed_on_overlap_violation() -> None:
    dataset, _ = _confounded_execution_dataset(n_slices=400, seed=7)
    impossible_overlap = causal.OverlapPolicy(
        minimum_propensity=0.45,
        maximum_inverse_weight=10.0,
        minimum_effective_sample_size=20.0,
    )

    aipw = estimate_impact_aipw(
        dataset,
        overlap_policy=impossible_overlap,
        key=jax.random.key(1),
    )
    tmle = estimate_impact_tmle(
        dataset,
        overlap_policy=impossible_overlap,
        key=jax.random.key(2),
    )

    assert not bool(aipw.successful)
    assert aipw.overlap is not None and not bool(aipw.overlap.successful)
    assert int(aipw.overlap.status) == int(causal.OverlapStatus.MINIMUM_PROPENSITY)
    assert bool(jnp.isnan(aipw.effect))
    assert bool(jnp.isnan(aipw.e_value))

    assert not bool(tmle.successful)
    assert tmle.overlap is not None and not bool(tmle.overlap.successful)
    assert bool(jnp.isnan(tmle.effect))
    assert bool(jnp.isnan(tmle.e_value))


def test_longitudinal_msm_recovers_causal_impact_under_time_varying_confounding() -> None:
    rng = np.random.default_rng(101)
    n_episodes = 2000
    # True marginal structural effect: E[Y(a0, a1)] = 1.40 * (a0 + a1),
    # because L1 = 0.6 * A0 + 0.7 * L0 + eta1 and Y = 0.5 * A0 + 1.4 * A1 + 1.5 * L1 + 1.8 * L0 + eps
    # yields total effect of A0 = 0.5 + 1.5 * 0.6 = 1.40 and of A1 = 1.40.
    true_effect = 1.40
    l0 = rng.uniform(-1.5, 1.5, size=n_episodes)
    p0 = 1.0 / (1.0 + np.exp(-0.9 * l0))
    a0 = (rng.uniform(size=n_episodes) < p0).astype(np.float64)
    l1 = 0.6 * a0 + 0.7 * l0 + rng.uniform(-0.8, 0.8, size=n_episodes)
    p1 = 1.0 / (1.0 + np.exp(-(0.9 * l1 + 0.4 * a0)))
    a1 = (rng.uniform(size=n_episodes) < p1).astype(np.float64)
    terminal_outcome = (
        0.5 * a0
        + 1.4 * a1
        + 1.5 * l1
        + 1.8 * l0
        + rng.normal(scale=0.25, size=n_episodes)
    )
    # Naive unadjusted OLS on cumulative exposure is severely confounded upward.
    cum_a = a0 + a1
    design_naive = np.column_stack((np.ones(n_episodes), cum_a))
    naive_slope = float(np.linalg.lstsq(design_naive, terminal_outcome, rcond=None)[0][1])
    assert abs(naive_slope - true_effect) > 1.0

    # Assemble 2-slice longitudinal CausalImpactDataset (2 rows per episode).
    covariates = np.empty((2 * n_episodes, 1), dtype=np.float64)
    sizes = np.empty((2 * n_episodes,), dtype=np.float64)
    changes = np.empty((2 * n_episodes,), dtype=np.float64)
    slice_times = np.empty((2 * n_episodes,), dtype=np.int64)
    avail_times = np.empty((2 * n_episodes,), dtype=np.int64)
    episodes = np.empty((2 * n_episodes,), dtype=np.int32)
    covariates[0::2, 0] = l0
    covariates[1::2, 0] = l1
    sizes[0::2] = a0
    sizes[1::2] = a1
    changes[0::2] = 0.0
    changes[1::2] = terminal_outcome
    slice_times[0::2] = 1_000_000
    slice_times[1::2] = 2_000_000
    avail_times[0::2] = 900_000
    avail_times[1::2] = 1_900_000
    episodes[0::2] = np.arange(n_episodes, dtype=np.int32)
    episodes[1::2] = np.arange(n_episodes, dtype=np.int32)

    dataset = CausalImpactDataset(
        pre_trade_covariates=covariates,
        signed_trade_sizes=sizes,
        post_trade_price_changes=changes,
        slice_times_ns=slice_times,
        available_times_ns=avail_times,
        episode_ids=episodes,
        covariate_names=("book_state",),
        law=_physical_law("physical-msm-law"),
        evidence=_evidence("msm"),
    )

    msm_cum = estimate_impact_msm(
        dataset,
        model_kind="cumulative",
        outcome_aggregation="terminal",
        key=jax.random.key(31),
    )
    msm_slice = estimate_impact_msm(
        dataset,
        model_kind="per_slice",
        outcome_aggregation="terminal",
        key=jax.random.key(33),
    )

    assert bool(msm_cum.successful)
    assert float(msm_cum.effect) == pytest.approx(true_effect, abs=0.12)
    assert float(msm_cum.standard_error) > 0.0
    assert float(msm_cum.effective_sample_size) > 200.0
    assert float(msm_cum.e_value) > 1.5
    assert bool(msm_slice.successful)
    assert msm_slice.msm_coefficients is not None
    assert float(msm_slice.msm_coefficients[1]) == pytest.approx(true_effect, abs=0.15)
    assert float(msm_slice.msm_coefficients[2]) == pytest.approx(true_effect, abs=0.15)


def test_iv_late_recovers_continuous_impact_with_unobserved_confounder() -> None:
    rng = np.random.default_rng(77)
    n = 3000
    true_impact = 0.80
    unobserved = rng.normal(size=n)
    observed_cov = rng.normal(size=(n, 1))
    instrument = rng.uniform(size=n) < 0.5
    signed_size = (
        1.5 * instrument.astype(np.float64)
        + 1.8 * unobserved
        + rng.normal(scale=0.3, size=n)
    )
    price_change = (
        true_impact * signed_size + 2.5 * unobserved + rng.normal(scale=0.3, size=n)
    )
    naive_ols = float(
        np.linalg.lstsq(
            np.column_stack((np.ones(n), signed_size)),
            price_change,
            rcond=None,
        )[0][1]
    )
    assert abs(naive_ols - true_impact) > 1.0

    dataset = CausalImpactDataset(
        pre_trade_covariates=observed_cov,
        signed_trade_sizes=signed_size,
        post_trade_price_changes=price_change,
        instrument=instrument,
        law=_physical_law("physical-iv-law"),
        evidence=_evidence("iv"),
    )
    iv = estimate_impact_iv(dataset)

    assert bool(iv.successful)
    assert float(iv.effect) == pytest.approx(true_impact, abs=0.12)
    assert iv.first_stage is not None
    assert float(iv.first_stage) == pytest.approx(1.5, abs=0.15)
    assert float(iv.standard_error) > 0.0
    assert float(iv.interval_lower) < true_impact < float(iv.interval_upper)
    assert float(iv.e_value) > 1.5

    # Weak/zero first stage fails closed.
    weak_dataset = CausalImpactDataset(
        pre_trade_covariates=observed_cov,
        signed_trade_sizes=np.ones(n, dtype=np.float64),
        post_trade_price_changes=price_change,
        instrument=instrument,
        law=_physical_law("physical-iv-weak"),
        evidence=_evidence("iv-weak"),
    )
    weak_iv = estimate_impact_iv(weak_dataset)
    assert not bool(weak_iv.successful)
    assert bool(jnp.isnan(weak_iv.effect))


def test_off_policy_execution_evaluates_dynamic_regime_and_sensitivity() -> None:
    rng = np.random.default_rng(19)
    n_episodes = 1600
    state = rng.normal(size=n_episodes)
    # Logged randomized 2-slice execution policy with known p = 0.5 per slice.
    a0 = rng.uniform(size=n_episodes) < 0.5
    a1 = rng.uniform(size=n_episodes) < 0.5
    # Optimal dynamic regime matches sign(state) on both slices.
    opt_action = state > 0.0
    match0 = (a0 == opt_action).astype(np.float64)
    match1 = (a1 == opt_action).astype(np.float64)
    # Value is 2.0 per matched slice -> expected value 2.0 under random policy, 4.0 under optimal.
    outcome = 2.0 * (match0 + match1) + rng.normal(scale=0.15, size=n_episodes)

    covariates = np.repeat(state[:, None], 2, axis=0)
    sizes = np.empty((2 * n_episodes,), dtype=np.float64)
    sizes[0::2] = a0.astype(np.float64)
    sizes[1::2] = a1.astype(np.float64)
    changes = np.zeros((2 * n_episodes,), dtype=np.float64)
    changes[1::2] = outcome
    episodes = np.repeat(np.arange(n_episodes, dtype=np.int32), 2)
    slice_times = np.tile(np.asarray([100, 200], dtype=np.int64), n_episodes)

    dataset = CausalImpactDataset(
        pre_trade_covariates=covariates,
        signed_trade_sizes=sizes,
        post_trade_price_changes=changes,
        slice_times_ns=slice_times,
        episode_ids=episodes,
        law=_physical_law("physical-ope-law"),
        evidence=_evidence("ope"),
    )
    recommended = np.column_stack((opt_action, opt_action))
    result = evaluate_off_policy_execution(
        dataset,
        recommended,
        behavior_propensity=np.full((n_episodes, 2), 0.5, dtype=np.float64),
        absolute_bias_bound=0.25,
        outcome_aggregation="terminal",
    )

    assert bool(result.successful)
    assert float(result.policy_value) == pytest.approx(4.0, abs=0.08)
    assert float(result.observed_value) == pytest.approx(2.0, abs=0.08)
    assert float(result.value_gain) > 1.8
    assert float(result.adherence_rate) == pytest.approx(0.25, abs=0.05)
    assert float(result.effective_sample_size) > 300.0
    assert float(result.sensitivity.bias_bound) == pytest.approx(0.25)
    assert float(result.sensitivity.lower) == pytest.approx(
        float(result.policy_value) - 0.25
    )
    assert float(result.sensitivity.upper) == pytest.approx(
        float(result.policy_value) + 0.25
    )


def test_causal_impact_dataset_enforces_bitemporal_point_in_time_and_law_kind() -> None:
    law = _physical_law()
    evidence = _evidence("pit")
    with pytest.raises(ValueError, match="Point-in-time violation"):
        CausalImpactDataset(
            pre_trade_covariates=np.ones((4, 2), dtype=np.float64),
            signed_trade_sizes=np.asarray([0.0, 1.0, 0.0, 1.0], dtype=np.float64),
            post_trade_price_changes=np.zeros((4,), dtype=np.float64),
            slice_times_ns=np.asarray([100, 200, 300, 400], dtype=np.int64),
            available_times_ns=np.asarray([90, 250, 290, 390], dtype=np.int64),
            law=law,
            evidence=evidence,
        )

    with pytest.raises(TypeError, match="expected PhysicalLaw"):
        CausalImpactDataset(
            pre_trade_covariates=np.ones((4, 2), dtype=np.float64),
            signed_trade_sizes=np.asarray([0.0, 1.0, 0.0, 1.0], dtype=np.float64),
            post_trade_price_changes=np.zeros((4,), dtype=np.float64),
            law=_pricing_law(),  # ty: ignore[invalid-argument-type]
            evidence=evidence,
        )


def test_temporal_fci_with_kernel_ci_refuses_future_to_past_edges() -> None:
    rng = np.random.default_rng(55)
    n = 160
    # Nonlinear quadratic mechanism x_t0 -> y_t1 (zero linear correlation!),
    # followed by linear y_t1 -> z_t2 across strict temporal tiers (0, 1, 2).
    x_t0 = rng.normal(size=n)
    y_t1 = (x_t0 * x_t0 - 1.0) + rng.normal(scale=0.25, size=n)
    z_t2 = 0.9 * y_t1 + rng.normal(scale=0.25, size=n)
    matrix = np.column_stack((x_t0, y_t1, z_t2))
    names = ("factor_t0", "factor_t1", "return_t2")

    plan = CausalStructurePlan(
        algorithm="conservative_fci",
        ci_test_kind="kernel_ci",
        alpha=0.05,
        kernel_bandwidth=1.0,
        kernel_ridge=1.0e-3,
        kernel_permutations=99,
        maximum_conditioning_depth=1,
        law=_physical_law("physical-discovery-law"),
        evidence=_evidence("fci"),
    )
    result = discover_financial_causal_graph(
        matrix,
        names,
        plan,
        temporal_tiers=(0, 1, 2),
        key=jax.random.key(99),
    )

    assert result.successful
    assert result.temporally_admissible
    assert result.future_to_past_violations == ()
    assert isinstance(result.graph, causal.CausalPAG)
    # Background knowledge automatically forbids all future-to-past orientations.
    assert set(result.background_knowledge.forbidden_orientations) == {
        ("factor_t1", "factor_t0"),
        ("return_t2", "factor_t0"),
        ("return_t2", "factor_t1"),
    }
    # Kernel CI detects the nonlinear quadratic edge factor_t0 -> factor_t1 and orients
    # arrows strictly into the later temporal tier (no future-to-past edge possible).
    edge_pairs = {
        (left, right): (m_l, m_r) for left, m_l, right, m_r in result.graph.endpoint_edges
    }
    assert ("factor_t0", "factor_t1") in edge_pairs
    assert edge_pairs[("factor_t0", "factor_t1")][1] is causal.EndpointMark.ARROW
    assert ("factor_t1", "return_t2") in edge_pairs
    assert edge_pairs[("factor_t1", "return_t2")][1] is causal.EndpointMark.ARROW

    # Attempting to force a future-to-past orientation is rejected at validation.
    with pytest.raises(ValueError, match="requires and forbids"):
        discover_financial_causal_graph(
            matrix,
            names,
            plan,
            temporal_tiers=(0, 1, 2),
            required_orientations=(("return_t2", "factor_t0"),),
            key=jax.random.key(100),
        )


def test_lagged_pc_stable_and_dag_local_markov_falsification() -> None:
    rng = np.random.default_rng(123)
    n = 1200
    f0 = rng.normal(size=n)
    f1 = 0.85 * f0 + rng.normal(scale=0.5, size=n)
    f2 = 0.85 * f1 + rng.normal(scale=0.5, size=n)
    data = np.column_stack((f0, f1, f2))
    schema = causal.CausalSchema(
        tuple(causal.CausalVariable(name=name) for name in ("f0", "f1", "f2"))
    )
    true_dag = causal.CausalDAG(
        schema=schema,
        directed_edges=(("f0", "f1"), ("f1", "f2")),
    )
    misspecified_dag = causal.CausalDAG(
        schema=schema,
        directed_edges=(("f0", "f1"), ("f0", "f2")),
    )
    law = _physical_law("physical-falsify-law")
    evidence = _evidence("falsify")

    true_check = falsify_causal_factor_graph(
        data,
        true_dag,
        law,
        evidence,
        ci_test=causal.FisherZTest(alpha=0.001),
    )
    wrong_check = falsify_causal_factor_graph(
        data,
        misspecified_dag,
        law,
        evidence,
        ci_test=causal.FisherZTest(alpha=0.001),
    )

    assert true_check.status is causal.GraphFalsificationStatus.NOT_REJECTED
    assert not true_check.rejected
    assert true_check.tested_implications >= 1
    assert wrong_check.status is causal.GraphFalsificationStatus.REJECTED
    assert wrong_check.rejected

    # VAR(1) panel with automatic max_lag=1 temporal precedence under PC-stable and GES.
    t_steps = 800
    series = np.zeros((t_steps, 2), dtype=np.float64)
    eps = rng.normal(scale=0.5, size=(t_steps, 2))
    for step in range(1, t_steps):
        series[step, 0] = 0.65 * series[step - 1, 0] + eps[step, 0]
        series[step, 1] = 0.85 * series[step - 1, 0] + eps[step, 1]
    pc_plan = CausalStructurePlan(
        algorithm="pc_stable",
        ci_test_kind="fisher_z",
        alpha=0.001,
        max_lag=1,
        maximum_conditioning_depth=2,
        law=law,
        evidence=evidence,
    )
    pc_result = discover_financial_causal_graph(series, ("driver", "target"), pc_plan)
    assert pc_result.successful
    assert pc_result.temporally_admissible
    assert pc_result.future_to_past_violations == ()
    assert isinstance(pc_result.graph, (causal.CausalCPDAG, causal.CausalPDAG))
    assert ("driver_lag1", "target") in pc_result.graph.directed_edges

    ges_plan = CausalStructurePlan(
        algorithm="ges",
        max_lag=0,
        ges_maximum_steps=8,
        law=law,
        evidence=evidence,
    )
    ges_result = discover_financial_causal_graph(data[:, :2], ("f0", "f1"), ges_plan)
    assert ges_result.successful
    assert isinstance(ges_result.graph, causal.CausalCPDAG)
    assert ges_result.graph.undirected_edges == (("f0", "f1"),)


def test_counterfactual_stress_passes_on_identifiable_scm_with_perfect_and_soft_interventions() -> (
    None
):
    schema = causal.CausalSchema(
        (
            causal.CausalVariable(name="macro"),
            causal.CausalVariable(name="vol"),
            causal.CausalVariable(name="portfolio_return"),
        )
    )
    graph = causal.CausalDAG(
        schema=schema,
        directed_edges=(
            ("macro", "vol"),
            ("macro", "portfolio_return"),
            ("vol", "portfolio_return"),
        ),
    )
    macro_mech = causal.InvertibleNoiseMechanism(
        output="macro",
        parents=(),
        noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
        forward=lambda parents, noise: noise,
        inverse=lambda parents, value: value,
        semantic_ids=("m-n", "m-f", "m-i"),
        numeric_ids=("m-n0", "m-f0", "m-i0"),
    )
    vol_mech = causal.InvertibleNoiseMechanism(
        output="vol",
        parents=("macro",),
        noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
        forward=lambda parents, noise: 0.5 * parents[0] + noise,
        inverse=lambda parents, value: value - 0.5 * parents[0],
        semantic_ids=("v-n", "v-f", "v-i"),
        numeric_ids=("v-n0", "v-f0", "v-i0"),
    )
    ret_mech = causal.InvertibleNoiseMechanism(
        output="portfolio_return",
        parents=("macro", "vol"),
        noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
        forward=lambda parents, noise: 1.2 * parents[0] - 2.0 * parents[1] + noise,
        inverse=lambda parents, value: value - 1.2 * parents[0] + 2.0 * parents[1],
        semantic_ids=("r-n", "r-f", "r-i"),
        numeric_ids=("r-n0", "r-f0", "r-i0"),
    )
    scm = causal.SCMPlan(
        graph=graph,
        mechanisms=(macro_mech, vol_mech, ret_mech),
        exogenous_independence=True,
    )
    # Two factual scenarios: macro=[1.0, -1.0], vol=[1.0, 0.0], ret=[0.2, -0.7]
    factual = causal.FactualObservation(
        schema=schema,
        values=(
            jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            jnp.asarray([1.0, 0.0], dtype=jnp.float64),
            jnp.asarray([0.2, -0.7], dtype=jnp.float64),
        ),
    )
    stress_law = _stress_law()
    evidence = _evidence("stress-id")

    # 1. Perfect intervention do(vol = 3.0) with portfolio loading 10.0 on portfolio_return:
    #    vol changes by +2.0 and +3.0 => portfolio_return changes by -4.0 and -6.0
    #    => PnL delta = [-40.0, -60.0], expected = -50.0, worst = -60.0.
    perfect_plan = CounterfactualStressPlan(
        outcome_variable="portfolio_return",
        interventions=(causal.PerfectIntervention(variable="vol", value=3.0),),
        pnl_variables=("portfolio_return",),
        pnl_weights=jnp.asarray([10.0], dtype=jnp.float64),
        law=stress_law,
        evidence=evidence,
    )
    perfect_res = evaluate_counterfactual_stress(
        graph,
        scm,
        perfect_plan,
        factual=factual,
    )
    assert perfect_res.identifiable
    assert perfect_res.successful
    assert perfect_res.hedge_witness is None
    assert perfect_res.law == stress_law
    assert np.asarray(perfect_res.counterfactual_value("vol")) == pytest.approx(
        [3.0, 3.0]
    )
    assert np.asarray(perfect_res.pnl_delta) == pytest.approx([-40.0, -60.0])
    assert float(perfect_res.expected_pnl_delta) == pytest.approx(-50.0)
    assert float(perfect_res.worst_pnl_delta) == pytest.approx(-60.0)

    # 2. Soft mechanism intervention doubling vol's macro sensitivity: vol = 1.5*macro + u_vol.
    #    u_vol = vol - 0.5*macro = [0.5, 0.5]
    #    new vol = [2.0, -1.0], delta_vol = [+1.0, -1.0] => delta_ret = [-2.0, +2.0].
    soft_vol_mech = causal.InvertibleNoiseMechanism(
        output="vol",
        parents=("macro",),
        noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
        forward=lambda parents, noise: 1.5 * parents[0] + noise,
        inverse=lambda parents, value: value - 1.5 * parents[0],
        semantic_ids=("sv-n", "sv-f", "sv-i"),
        numeric_ids=("sv-n0", "sv-f0", "sv-i0"),
    )
    soft_plan = CounterfactualStressPlan(
        outcome_variable="portfolio_return",
        interventions=(
            causal.SoftMechanismIntervention(variable="vol", mechanism=soft_vol_mech),
        ),
        pnl_variables=("portfolio_return",),
        pnl_weights=jnp.asarray([10.0], dtype=jnp.float64),
        law=stress_law,
        evidence=evidence,
    )
    soft_res = evaluate_counterfactual_stress(graph, scm, soft_plan, factual=factual)
    assert soft_res.identifiable
    assert soft_res.successful
    assert np.asarray(soft_res.counterfactual_value("vol")) == pytest.approx([2.0, -1.0])
    assert np.asarray(soft_res.pnl_delta) == pytest.approx([-20.0, 20.0])
    assert float(soft_res.expected_pnl_delta) == pytest.approx(0.0, abs=1.0e-12)


def test_counterfactual_stress_fails_closed_with_hedge_witness_on_bow_arc_admg() -> None:
    schema = causal.CausalSchema(
        (
            causal.CausalVariable(name="shock", scale=causal.VariableScale.BINARY),
            causal.CausalVariable(name="loss", scale=causal.VariableScale.BINARY),
        )
    )
    bow_admg = causal.CausalADMG(
        schema=schema,
        directed_edges=(("shock", "loss"),),
        bidirected_edges=(("shock", "loss"),),
    )
    dag_for_scm = causal.CausalDAG(
        schema=schema,
        directed_edges=(("shock", "loss"),),
    )
    finite_scm = causal.SCMPlan(
        graph=dag_for_scm,
        mechanisms=(
            causal.FiniteConditionalMechanism(
                output="shock",
                parents=(),
                probabilities=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
            ),
            causal.FiniteConditionalMechanism(
                output="loss",
                parents=("shock",),
                probabilities=jnp.asarray([[0.8, 0.2], [0.2, 0.8]], dtype=jnp.float64),
            ),
        ),
        exogenous_independence=True,
    )
    compiled = causal.compile_finite_scm(causal.baseline_regime(finite_scm))
    plan = CounterfactualStressPlan(
        outcome_variable="loss",
        interventions=(causal.PerfectIntervention(variable="shock", value=1),),
        pnl_weights=jnp.asarray([-100.0], dtype=jnp.float64),
        law=_stress_law("stress-bow-arc"),
        evidence=_evidence("bow"),
    )

    result = evaluate_counterfactual_stress(bow_admg, compiled, plan)

    assert not result.identifiable
    assert not result.successful
    assert result.identification_status is causal.IdentificationStatus.NOT_IDENTIFIED
    assert result.identification_basis is None
    assert isinstance(result.hedge_witness, causal.HedgeWitness)
    assert result.hedge_witness.district == ("loss", "shock")
    assert result.hedge_witness.graph_id == bow_admg.graph_id
    assert bool(jnp.isnan(result.factual_pnl))
    assert bool(jnp.isnan(result.counterfactual_pnl))
    assert bool(jnp.isnan(result.pnl_delta))
    assert bool(jnp.isnan(result.expected_pnl_delta))
    with pytest.raises(ValueError, match="unavailable"):
        result.counterfactual_value("loss")


def test_counterfactual_stress_identifies_frontdoor_admg_and_enforces_stress_law() -> (
    None
):
    schema = causal.CausalSchema(
        tuple(
            causal.CausalVariable(name=name, scale=causal.VariableScale.BINARY)
            for name in ("shock", "channel", "loss")
        )
    )
    frontdoor = causal.CausalADMG(
        schema=schema,
        directed_edges=(("shock", "channel"), ("channel", "loss")),
        bidirected_edges=(("shock", "loss"),),
    )
    # Build exact frontdoor observational joint from latent confounder U.
    p_u = np.asarray([0.5, 0.5])
    p_x_u = np.asarray([[0.8, 0.2], [0.2, 0.8]])
    p_m_x = np.asarray([[0.9, 0.1], [0.2, 0.8]])
    p_y_mu = np.asarray([[[0.95, 0.05], [0.6, 0.4]], [[0.7, 0.3], [0.1, 0.9]]])
    joint = np.zeros((2, 2, 2), dtype=np.float64)
    do_mean = np.zeros((2,), dtype=np.float64)
    for u, x, m, y in itertools.product(range(2), repeat=4):
        joint[x, m, y] += p_u[u] * p_x_u[u, x] * p_m_x[x, m] * p_y_mu[m, u, y]
        do_mean[x] += y * p_u[u] * p_m_x[x, m] * p_y_mu[m, u, y]
    p_x = joint.sum(axis=(1, 2))
    p_m_given_x = joint.sum(axis=2) / p_x[:, None]
    p_y_given_xm = joint / joint.sum(axis=2, keepdims=True)
    obs_dag = causal.CausalDAG(
        schema=schema,
        directed_edges=(("shock", "channel"), ("shock", "loss"), ("channel", "loss")),
    )
    obs_scm = causal.SCMPlan(
        graph=obs_dag,
        mechanisms=(
            causal.FiniteConditionalMechanism(
                output="shock", parents=(), probabilities=jnp.asarray(p_x)
            ),
            causal.FiniteConditionalMechanism(
                output="channel",
                parents=("shock",),
                probabilities=jnp.asarray(p_m_given_x),
            ),
            causal.FiniteConditionalMechanism(
                output="loss",
                parents=("shock", "channel"),
                probabilities=jnp.asarray(p_y_given_xm),
            ),
        ),
        exogenous_independence=True,
    )
    compiled = causal.compile_finite_scm(causal.baseline_regime(obs_scm))
    plan = CounterfactualStressPlan(
        outcome_variable="loss",
        interventions=(causal.PerfectIntervention(variable="shock", value=1),),
        pnl_weights=jnp.asarray([-100.0], dtype=jnp.float64),
        law=_stress_law("stress-frontdoor"),
        evidence=_evidence("frontdoor"),
    )
    results = [
        evaluate_counterfactual_stress(frontdoor, model, plan)
        for model in (compiled, obs_scm)
    ]
    factual_loss_mean = float(joint[:, :, 1].sum())
    expected_delta = -100.0 * (do_mean[1] - factual_loss_mean)

    for result in results:
        assert result.identifiable
        assert result.successful
        assert result.identification_basis is causal.IdentificationBasis.GENERAL_ID
        assert float(result.expected_pnl_delta) == pytest.approx(
            expected_delta, abs=1.0e-8
        )

    # PhysicalLaw cannot substitute for StressLaw.
    with pytest.raises(TypeError, match="expected StressLaw"):
        CounterfactualStressPlan(
            outcome_variable="loss",
            interventions=(causal.PerfectIntervention(variable="shock", value=1),),
            law=_physical_law(),  # ty: ignore[invalid-argument-type]
            evidence=_evidence("bad-law"),
        )


def test_finite_scm_plan_counterfactual_stress_supports_perfect_and_soft_regimes() -> (
    None
):
    schema = causal.CausalSchema(
        (
            causal.CausalVariable(name="regime", scale=causal.VariableScale.BINARY),
            causal.CausalVariable(name="stress_event", scale=causal.VariableScale.BINARY),
            causal.CausalVariable(name="default", scale=causal.VariableScale.BINARY),
        )
    )
    dag = causal.CausalDAG(
        schema=schema,
        directed_edges=(
            ("regime", "stress_event"),
            ("regime", "default"),
            ("stress_event", "default"),
        ),
    )
    scm = causal.SCMPlan(
        graph=dag,
        mechanisms=(
            causal.FiniteConditionalMechanism(
                output="regime",
                parents=(),
                probabilities=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
            ),
            causal.FiniteConditionalMechanism(
                output="stress_event",
                parents=("regime",),
                probabilities=jnp.asarray([[0.8, 0.2], [0.2, 0.8]], dtype=jnp.float64),
            ),
            causal.FiniteConditionalMechanism(
                output="default",
                parents=("regime", "stress_event"),
                probabilities=jnp.asarray(
                    [
                        [[0.9, 0.1], [0.5, 0.5]],
                        [[0.7, 0.3], [0.1, 0.9]],
                    ],
                    dtype=jnp.float64,
                ),
            ),
        ),
        exogenous_independence=True,
    )
    # Baseline E[default] = 0.5*(0.8*0.1 + 0.2*0.5) + 0.5*(0.2*0.3 + 0.8*0.9) = 0.09 + 0.39 = 0.48
    # Under do(stress_event = 1): E[default] = 0.5*0.5 + 0.5*0.9 = 0.70 => delta = +0.22
    perfect_plan = CounterfactualStressPlan(
        outcome_variable="default",
        interventions=(causal.PerfectIntervention(variable="stress_event", value=1),),
        pnl_weights=jnp.asarray([-100.0], dtype=jnp.float64),
        law=_stress_law("stress-finite-perfect"),
        evidence=_evidence("finite-perfect"),
    )
    perfect_res = evaluate_counterfactual_stress(dag, scm, perfect_plan)
    assert perfect_res.identifiable
    assert perfect_res.successful
    assert perfect_res.baseline_probabilities is not None
    assert perfect_res.counterfactual_probabilities is not None
    assert float(jnp.sum(perfect_res.counterfactual_probabilities)) == pytest.approx(1.0)
    assert float(perfect_res.factual_pnl) == pytest.approx(-48.0, abs=1.0e-10)
    assert float(perfect_res.counterfactual_pnl) == pytest.approx(-70.0, abs=1.0e-10)
    assert float(perfect_res.expected_pnl_delta) == pytest.approx(-22.0, abs=1.0e-10)

    # Under soft intervention: stress_event occurs with probability 0.9 regardless of regime.
    # E[default] = 0.5*(0.1*0.1 + 0.9*0.5) + 0.5*(0.1*0.3 + 0.9*0.9) = 0.23 + 0.42 = 0.65
    soft_mech = causal.FiniteConditionalMechanism(
        output="stress_event",
        parents=("regime",),
        probabilities=jnp.asarray([[0.1, 0.9], [0.1, 0.9]], dtype=jnp.float64),
    )
    soft_plan = CounterfactualStressPlan(
        outcome_variable="default",
        interventions=(
            causal.SoftMechanismIntervention(
                variable="stress_event", mechanism=soft_mech
            ),
        ),
        pnl_weights=jnp.asarray([-100.0], dtype=jnp.float64),
        law=_stress_law("stress-finite-soft"),
        evidence=_evidence("finite-soft"),
    )
    soft_res = evaluate_counterfactual_stress(dag, scm, soft_plan)
    assert soft_res.identifiable
    assert soft_res.successful
    assert float(soft_res.counterfactual_pnl) == pytest.approx(-65.0, abs=1.0e-10)
    assert float(soft_res.expected_pnl_delta) == pytest.approx(-17.0, abs=1.0e-10)


def test_regime_transportability_weights_and_overlap_refusal() -> None:
    rng = np.random.default_rng(2026)
    source_x = rng.normal(loc=0.0, scale=1.0, size=(800, 1))
    target_x = rng.normal(loc=0.6, scale=1.0, size=(800, 1))
    source_law = _physical_law("regime-source", layout="factors-v1")
    target_law = _physical_law("regime-target", layout="factors-v1")
    evidence = _evidence("transport")

    report = evaluate_regime_transportability(
        source_x,
        target_x,
        source_law,
        target_law,
        evidence,
        overlap_policy=causal.OverlapPolicy(
            minimum_propensity=0.01,
            maximum_inverse_weight=100.0,
            minimum_effective_sample_size=50.0,
        ),
        key=jax.random.key(7),
    )

    assert bool(report.successful)
    assert int(report.overlap_status) == int(causal.OverlapStatus.SUCCESS)
    assert bool(jnp.all(report.weights > 0.0))
    assert float(jnp.sum(report.normalized_weights)) == pytest.approx(1.0, abs=1.0e-12)
    assert float(report.effective_sample_size) > 300.0
    reweighted_mean = float(
        jnp.sum(report.normalized_weights * jnp.asarray(source_x[:, 0]))
    )
    assert reweighted_mean == pytest.approx(0.6, abs=0.12)

    # Severe disjoint regime shift fails closed on positivity/overlap.
    far_target_x = rng.normal(loc=6.0, scale=0.3, size=(400, 1))
    near_source_x = rng.normal(loc=0.0, scale=0.3, size=(400, 1))
    failed = evaluate_regime_transportability(
        near_source_x,
        far_target_x,
        source_law,
        target_law,
        evidence,
        key=jax.random.key(8),
    )
    assert not bool(failed.successful)
    assert int(failed.overlap_status) != int(causal.OverlapStatus.SUCCESS)

    # Incompatible factor layouts are refused.
    other_layout_law = _physical_law("regime-other", layout="factors-other")
    with pytest.raises(ValueError, match="factor_layout_id"):
        evaluate_regime_transportability(
            source_x,
            target_x,
            source_law,
            other_layout_law,
            evidence,
        )


def test_competing_risks_aalen_johansen_survival_and_incidence() -> None:
    # 5 subjects; 1 masked invalid row is excluded cleanly.
    times = jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 99.0], dtype=jnp.float64)
    types = jnp.asarray([1, 2, 0, 1, 2, 1], dtype=jnp.int32)
    valid = jnp.asarray([True, True, True, True, True, False], dtype=jnp.bool_)

    result = estimate_competing_risks_survival(
        times,
        types,
        ("exit_a", "exit_b"),
        _physical_law("physical-survival-law"),
        _evidence("survival"),
        valid_mask=valid,
    )

    assert result.at_risk_count == 5
    assert result.event_counts == (2, 2)
    assert result.censored_count == 1
    assert float(result.conservation_residual) < 1.0e-12
    assert bool(jnp.all(jnp.diff(result.survival) <= 0.0))
    cif_a = result.incidence_for("exit_a")
    cif_b = result.incidence_for("exit_b")
    assert bool(jnp.all(jnp.diff(cif_a) >= 0.0))
    assert bool(jnp.all(jnp.diff(cif_b) >= 0.0))
    # Independent hand calculation on active subjects (times=[1,2,3,4,5], types=[1,2,0,1,2]):
    # t=1: n=5, d1=1, d2=0 -> CIF=(0.2, 0.0), S=0.8
    # t=2: n=4, d1=0, d2=1 -> CIF=(0.2, 0.2), S=0.6
    # t=4: n=2, d1=1, d2=0 -> CIF=(0.2 + 0.6*0.5=0.5, 0.2), S=0.3
    # t=5: n=1, d1=0, d2=1 -> CIF=(0.5, 0.2 + 0.3*1.0=0.5), S=0.0
    assert np.asarray(result.times) == pytest.approx([1.0, 2.0, 4.0, 5.0])
    assert np.asarray(result.survival) == pytest.approx([0.8, 0.6, 0.3, 0.0])
    assert np.asarray(cif_a) == pytest.approx([0.2, 0.2, 0.5, 0.5])
    assert np.asarray(cif_b) == pytest.approx([0.0, 0.2, 0.2, 0.5])


def test_competing_risks_orders_events_separated_by_one_nanosecond() -> None:
    start = 1_800_000_000_000_000_000
    result = estimate_competing_risks_survival(
        np.array([start + 2, start, start + 1], dtype=np.int64),
        np.array([2, 1, 0], dtype=np.int32),
        ("first", "second"),
        _physical_law(),
        _evidence(),
    )
    np.testing.assert_array_equal(result.times, [start, start + 2])
    np.testing.assert_allclose(result.survival, [2 / 3, 0])
    np.testing.assert_allclose(result.incidence_for("second"), [0, 2 / 3])


# ---------------------------------------------------------------------------
# Audited Bug Regressions (Counterfactual, Causal Structure, Causal Impact)
# ---------------------------------------------------------------------------


def test_counterfactual_stress_gates_pnl_variables_multi_interventions_and_soft_mechanisms() -> (
    None
):
    stress_law = _stress_law("stress-gate-reg")
    evidence = _evidence("stress-gate")

    # 1. Every variable in pnl_variables must be gated, not just outcome_variable.
    schema_pnl = causal.CausalSchema(
        tuple(
            causal.CausalVariable(name=n, scale=causal.VariableScale.BINARY)
            for n in ("shock", "y_good", "y_bad")
        )
    )
    admg_pnl = causal.CausalADMG(
        schema=schema_pnl,
        directed_edges=(("shock", "y_good"), ("shock", "y_bad")),
        bidirected_edges=(("shock", "y_bad"),),
    )
    dag_pnl = causal.CausalDAG(
        schema=schema_pnl,
        directed_edges=(("shock", "y_good"), ("shock", "y_bad")),
    )
    scm_pnl = causal.SCMPlan(
        graph=dag_pnl,
        mechanisms=(
            causal.FiniteConditionalMechanism(
                output="shock",
                parents=(),
                probabilities=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
            ),
            causal.FiniteConditionalMechanism(
                output="y_good",
                parents=("shock",),
                probabilities=jnp.asarray([[0.8, 0.2], [0.3, 0.7]], dtype=jnp.float64),
            ),
            causal.FiniteConditionalMechanism(
                output="y_bad",
                parents=("shock",),
                probabilities=jnp.asarray([[0.7, 0.3], [0.2, 0.8]], dtype=jnp.float64),
            ),
        ),
        exogenous_independence=True,
    )
    compiled_pnl = causal.compile_finite_scm(causal.baseline_regime(scm_pnl))
    plan_pnl = CounterfactualStressPlan(
        outcome_variable="y_good",
        interventions=(causal.PerfectIntervention(variable="shock", value=1),),
        pnl_variables=("y_good", "y_bad"),
        pnl_weights=jnp.asarray([-50.0, -50.0], dtype=jnp.float64),
        law=stress_law,
        evidence=evidence,
    )
    res_pnl = evaluate_counterfactual_stress(admg_pnl, compiled_pnl, plan_pnl)
    assert not res_pnl.identifiable
    assert not res_pnl.successful
    assert res_pnl.identification_status is causal.IdentificationStatus.NOT_IDENTIFIED
    assert isinstance(res_pnl.hedge_witness, causal.HedgeWitness)

    # 2. Joint identifiability gate: every marginal P(y_i | do(x_j)) and P(y_i | do(x1, x2))
    #    is identified, yet joint P(y1, y2 | do(x1, x2)) has a 4-node hedge!
    schema_joint = causal.CausalSchema(
        tuple(
            causal.CausalVariable(name=n, scale=causal.VariableScale.BINARY)
            for n in ("x1", "x2", "y1", "y2")
        )
    )
    admg_joint = causal.CausalADMG(
        schema=schema_joint,
        directed_edges=(("x1", "y1"), ("x2", "y2")),
        bidirected_edges=(("x1", "y2"), ("y1", "y2"), ("x2", "y1")),
    )
    dag_joint = causal.CausalDAG(
        schema=schema_joint,
        directed_edges=(("x1", "y1"), ("x2", "y2")),
    )
    scm_joint = causal.SCMPlan(
        graph=dag_joint,
        mechanisms=(
            causal.FiniteConditionalMechanism(
                output="x1",
                parents=(),
                probabilities=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
            ),
            causal.FiniteConditionalMechanism(
                output="x2",
                parents=(),
                probabilities=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
            ),
            causal.FiniteConditionalMechanism(
                output="y1",
                parents=("x1",),
                probabilities=jnp.asarray([[0.8, 0.2], [0.2, 0.8]], dtype=jnp.float64),
            ),
            causal.FiniteConditionalMechanism(
                output="y2",
                parents=("x2",),
                probabilities=jnp.asarray([[0.7, 0.3], [0.3, 0.7]], dtype=jnp.float64),
            ),
        ),
        exogenous_independence=True,
    )
    plan_joint_bad = CounterfactualStressPlan(
        outcome_variable="y1",
        interventions=(
            causal.PerfectIntervention(variable="x1", value=1),
            causal.PerfectIntervention(variable="x2", value=1),
        ),
        pnl_variables=("y1", "y2"),
        pnl_weights=jnp.asarray([-10.0, -10.0], dtype=jnp.float64),
        law=stress_law,
        evidence=evidence,
    )
    res_joint_bad = evaluate_counterfactual_stress(admg_joint, scm_joint, plan_joint_bad)
    assert not res_joint_bad.identifiable
    assert not res_joint_bad.successful
    assert isinstance(res_joint_bad.hedge_witness, causal.HedgeWitness)
    assert set(res_joint_bad.hedge_witness.district) == {"x1", "x2", "y1", "y2"}

    # Explicit single-exposure adjustment_set on multi-intervention fails closed.
    plan_joint_adj = CounterfactualStressPlan(
        outcome_variable="y1",
        interventions=(
            causal.PerfectIntervention(variable="x1", value=1),
            causal.PerfectIntervention(variable="x2", value=1),
        ),
        pnl_variables=("y1",),
        pnl_weights=jnp.asarray([-10.0], dtype=jnp.float64),
        adjustment_set=(),
        law=stress_law,
        evidence=evidence,
    )
    res_joint_adj = evaluate_counterfactual_stress(dag_joint, scm_joint, plan_joint_adj)
    assert not res_joint_adj.identifiable
    assert res_joint_adj.identification_status is causal.IdentificationStatus.UNSUPPORTED

    # Jointly identifiable multi-intervention on Markovian DAG succeeds, and finite-SCM
    # distributional routes report worst_pnl_delta as NaN (not aliased to expected_pnl_delta).
    res_joint_ok = evaluate_counterfactual_stress(dag_joint, scm_joint, plan_joint_bad)
    assert res_joint_ok.identifiable
    assert res_joint_ok.successful
    assert bool(jnp.isnan(res_joint_ok.worst_pnl_delta))

    compiled_joint = causal.compile_finite_scm(causal.baseline_regime(scm_joint))
    with pytest.raises(ValueError, match="single PerfectIntervention"):
        evaluate_counterfactual_stress(dag_joint, compiled_joint, plan_joint_bad)
    plan_single_ok = CounterfactualStressPlan(
        outcome_variable="y1",
        interventions=(causal.PerfectIntervention(variable="x1", value=1),),
        pnl_variables=("y1",),
        pnl_weights=jnp.asarray([-10.0], dtype=jnp.float64),
        law=stress_law,
        evidence=evidence,
    )
    res_compiled_ok = evaluate_counterfactual_stress(
        dag_joint, compiled_joint, plan_single_ok
    )
    assert res_compiled_ok.identifiable
    assert res_compiled_ok.successful
    assert bool(jnp.isnan(res_compiled_ok.worst_pnl_delta))

    # 3. SoftMechanismIntervention gating on confounded frontdoor ADMG:
    #    - Abductive InvertibleNoiseMechanism on confounded shock (shock <-> loss) fails closed!
    #    - Soft mechanism depending on a descendant (creating a cycle) fails closed!
    fd_schema = causal.CausalSchema(
        (
            causal.CausalVariable(name="shock"),
            causal.CausalVariable(name="channel"),
            causal.CausalVariable(name="loss"),
        )
    )
    fd_admg = causal.CausalADMG(
        schema=fd_schema,
        directed_edges=(("shock", "channel"), ("channel", "loss")),
        bidirected_edges=(("shock", "loss"),),
    )
    fd_dag = causal.CausalDAG(
        schema=fd_schema,
        directed_edges=(("shock", "channel"), ("channel", "loss")),
    )
    fd_scm = causal.SCMPlan(
        graph=fd_dag,
        mechanisms=(
            causal.InvertibleNoiseMechanism(
                output="shock",
                parents=(),
                noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
                forward=lambda parents, noise: noise,
                inverse=lambda parents, value: value,
                semantic_ids=("s-n", "s-f", "s-i"),
                numeric_ids=("s-n0", "s-f0", "s-i0"),
            ),
            causal.InvertibleNoiseMechanism(
                output="channel",
                parents=("shock",),
                noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
                forward=lambda parents, noise: parents[0] + noise,
                inverse=lambda parents, value: value - parents[0],
                semantic_ids=("c-n", "c-f", "c-i"),
                numeric_ids=("c-n0", "c-f0", "c-i0"),
            ),
            causal.InvertibleNoiseMechanism(
                output="loss",
                parents=("channel",),
                noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
                forward=lambda parents, noise: parents[0] + noise,
                inverse=lambda parents, value: value - parents[0],
                semantic_ids=("l-n", "l-f", "l-i"),
                numeric_ids=("l-n0", "l-f0", "l-i0"),
            ),
        ),
        exogenous_independence=True,
    )
    fd_factual = causal.FactualObservation(
        schema=fd_schema,
        values=(
            jnp.asarray([0.5, 1.0], dtype=jnp.float64),
            jnp.asarray([0.6, 1.1], dtype=jnp.float64),
            jnp.asarray([0.7, 1.2], dtype=jnp.float64),
        ),
    )
    # Front-door identifies an average do-effect, not the coupling required to
    # predict what would have happened to these same factual observations.
    pathwise = evaluate_counterfactual_stress(
        fd_admg,
        fd_scm,
        CounterfactualStressPlan(
            outcome_variable="loss",
            interventions=(causal.PerfectIntervention(variable="shock", value=2.0),),
            law=stress_law,
            evidence=evidence,
        ),
        factual=fd_factual,
    )
    assert not pathwise.identifiable
    assert not pathwise.successful
    assert pathwise.identification_status is causal.IdentificationStatus.UNSUPPORTED
    assert bool(jnp.isnan(pathwise.expected_pnl_delta))
    assert bool(jnp.isnan(pathwise.worst_pnl_delta))

    abductive_soft = causal.InvertibleNoiseMechanism(
        output="shock",
        parents=(),
        noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
        forward=lambda parents, noise: 2.0 * noise,
        inverse=lambda parents, value: 0.5 * value,
        semantic_ids=("as-n", "as-f", "as-i"),
        numeric_ids=("as-n0", "as-f0", "as-i0"),
    )
    res_soft_confounded = evaluate_counterfactual_stress(
        fd_admg,
        fd_scm,
        CounterfactualStressPlan(
            outcome_variable="loss",
            interventions=(
                causal.SoftMechanismIntervention(
                    variable="shock", mechanism=abductive_soft
                ),
            ),
            law=stress_law,
            evidence=evidence,
        ),
        factual=fd_factual,
    )
    assert not res_soft_confounded.identifiable
    assert not res_soft_confounded.successful
    assert isinstance(res_soft_confounded.hedge_witness, causal.HedgeWitness)

    cyclic_soft = causal.InvertibleNoiseMechanism(
        output="shock",
        parents=("channel",),
        noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
        forward=lambda parents, noise: parents[0] + noise,
        inverse=lambda parents, value: value - parents[0],
        semantic_ids=("cy-n", "cy-f", "cy-i"),
        numeric_ids=("cy-n0", "cy-f0", "cy-i0"),
    )
    res_soft_cyclic = evaluate_counterfactual_stress(
        fd_dag,
        fd_scm,
        CounterfactualStressPlan(
            outcome_variable="loss",
            interventions=(
                causal.SoftMechanismIntervention(variable="shock", mechanism=cyclic_soft),
            ),
            law=stress_law,
            evidence=evidence,
        ),
        factual=fd_factual,
    )
    assert not res_soft_cyclic.identifiable
    assert (
        res_soft_cyclic.identification_status is causal.IdentificationStatus.UNSUPPORTED
    )


def test_causal_structure_ges_knowledge_refusal_pag_r1_conflict_and_transport_dtype() -> (
    None
):
    rng = np.random.default_rng(2027)
    data = rng.normal(size=(120, 3))
    law = _physical_law("physical-struct-reg")
    evidence = _evidence("struct-reg")

    # 1. GES must fail closed whenever temporal tiers, lags, or background knowledge are supplied.
    ges_plan = CausalStructurePlan(algorithm="ges", max_lag=0, law=law, evidence=evidence)
    with pytest.raises(ValueError, match="GES discovery does not support"):
        discover_financial_causal_graph(
            data, ("a", "b", "c"), ges_plan, temporal_tiers=(0, 1, 2)
        )
    with pytest.raises(ValueError, match="GES discovery does not support"):
        discover_financial_causal_graph(
            data, ("a", "b", "c"), ges_plan, forbidden_orientations=(("b", "a"),)
        )
    ges_lag_plan = CausalStructurePlan(
        algorithm="ges", max_lag=1, law=law, evidence=evidence
    )
    with pytest.raises(ValueError, match="GES discovery does not support"):
        discover_financial_causal_graph(data, ("a", "b", "c"), ges_lag_plan)

    # 2. FCI temporal precedence before R1 closure and explicit conflict surfacing (no silent <->).
    #    t0 -> t1a -> t1b (t1a and t1b share tier 1, so t0 -> t1a forces R1: t1a -> t1b!).
    n = 600
    t0 = rng.normal(size=n)
    t1a = 0.9 * t0 + rng.normal(scale=0.35, size=n)
    t1b = 0.9 * t1a + rng.normal(scale=0.35, size=n)
    chain_data = np.column_stack((t0, t1a, t1b))
    fci_plan = CausalStructurePlan(
        algorithm="conservative_fci",
        ci_test_kind="fisher_z",
        alpha=0.001,
        maximum_conditioning_depth=1,
        law=law,
        evidence=evidence,
    )
    fci_res = discover_financial_causal_graph(
        chain_data, ("t0", "t1a", "t1b"), fci_plan, temporal_tiers=(0, 1, 1)
    )
    assert fci_res.successful
    assert fci_res.temporally_admissible
    assert isinstance(fci_res.graph, causal.CausalPAG)
    edge_map = {
        (left, right): (m_l, m_r)
        for left, m_l, right, m_r in fci_res.graph.endpoint_edges
    }
    assert edge_map[("t0", "t1a")][1] is causal.EndpointMark.ARROW
    assert edge_map[("t1a", "t1b")] == (
        causal.EndpointMark.TAIL,
        causal.EndpointMark.ARROW,
    )

    # Directly verify an existing future-to-past <- PAG edge surfaces as a conflict instead of
    # silently being rewritten to <->.
    from phydrax.finance.econometrics._causal_structure import (
        _enforce_pag_temporal_precedence,
    )

    conflict_schema = causal.CausalSchema(
        (
            causal.CausalVariable(name="early", temporal_tier=0),
            causal.CausalVariable(name="late", temporal_tier=1),
        )
    )
    bad_pag = causal.CausalPAG(
        schema=conflict_schema,
        endpoint_edges=(
            ("early", causal.EndpointMark.ARROW, "late", causal.EndpointMark.TAIL),
        ),
        provenance_id="synthetic-bad-pag",
    )
    fake_discovery = causal.DiscoveryResult(
        status=causal.DiscoveryStatus.SUCCESS,
        graph=bad_pag,
        separation_evidence=(),
        orientation_evidence=(),
        ci_tests=1,
        data_id="synthetic-data",
        test_id="synthetic-test",
        knowledge_id="synthetic-knowledge",
        policy_id="synthetic-policy",
        reason="synthetic",
        result_id="synthetic-result",
    )
    oriented_pag, _, conflicts = _enforce_pag_temporal_precedence(
        fake_discovery, conflict_schema
    )
    assert ("late", "early") in conflicts
    # Must NOT have been silently converted into <-> (ARROW, ARROW).
    assert oriented_pag.endpoint_edges[0] != (
        "early",
        causal.EndpointMark.ARROW,
        "late",
        causal.EndpointMark.ARROW,
    )

    # 3. Transportability rejects complex and boolean probability arrays.
    src_x = rng.normal(size=(20, 1))
    tgt_x = rng.normal(size=(20, 1))
    src_law = _physical_law("tr-src", layout="ly")
    tgt_law = _physical_law("tr-tgt", layout="ly")
    with pytest.raises(TypeError, match="real-valued"):
        evaluate_regime_transportability(
            src_x,
            tgt_x,
            src_law,
            tgt_law,
            evidence,
            target_probability=np.ones(20, dtype=np.bool_),
            source_probability=np.full(20, 0.5, dtype=np.float64),
        )
    with pytest.raises(TypeError, match="real-valued"):
        evaluate_regime_transportability(
            src_x,
            tgt_x,
            src_law,
            tgt_law,
            evidence,
            target_probability=np.full(20, 0.5 + 0.1j, dtype=np.complex128),
            source_probability=np.full(20, 0.5, dtype=np.float64),
        )


def test_causal_impact_iv_scale_invariance_aipw_exposure_bias_msm_if_clusters_and_ope() -> (
    None
):
    rng = np.random.default_rng(2028)
    law = _physical_law("physical-impact-reg")
    evidence = _evidence("impact-reg")

    # 1. IV E-value invariance to trade-size rescaling + cluster-robust SE by episode_ids.
    n_iv = 1200
    u_iv = rng.normal(size=n_iv)
    x_iv = rng.normal(size=(n_iv, 1))
    z_iv = rng.uniform(size=n_iv) < 0.5
    d_iv = 1.6 * z_iv.astype(np.float64) + 1.2 * u_iv + rng.normal(scale=0.3, size=n_iv)
    y_iv = 0.75 * d_iv + 1.8 * u_iv + rng.normal(scale=0.3, size=n_iv)
    ds_iv_1 = CausalImpactDataset(
        pre_trade_covariates=x_iv,
        signed_trade_sizes=d_iv,
        post_trade_price_changes=y_iv,
        instrument=z_iv,
        law=law,
        evidence=evidence,
    )
    ds_iv_100 = CausalImpactDataset(
        pre_trade_covariates=x_iv,
        signed_trade_sizes=100.0 * d_iv,
        post_trade_price_changes=y_iv,
        instrument=z_iv,
        law=law,
        evidence=evidence,
    )
    iv_1 = estimate_impact_iv(ds_iv_1)
    iv_100 = estimate_impact_iv(ds_iv_100)
    assert bool(iv_1.successful) and bool(iv_100.successful)
    assert float(iv_100.effect) == pytest.approx(float(iv_1.effect) / 100.0, rel=1.0e-10)
    assert float(iv_100.e_value) == pytest.approx(float(iv_1.e_value), rel=1.0e-10)
    assert float(iv_100.e_value_ci) == pytest.approx(float(iv_1.e_value_ci), rel=1.0e-10)

    # Cluster-robust SE in IV and TMLE: duplicating each episode 4x with shared episode_ids
    # preserves cluster-level SE rather than shrinking it by 1/sqrt(4) = 0.5.
    ep_ids_4 = np.repeat(np.arange(n_iv, dtype=np.int32), 4)
    ds_iv_dup = CausalImpactDataset(
        pre_trade_covariates=np.repeat(x_iv, 4, axis=0),
        signed_trade_sizes=np.repeat(d_iv, 4),
        post_trade_price_changes=np.repeat(y_iv, 4),
        instrument=np.repeat(z_iv, 4),
        episode_ids=ep_ids_4,
        law=law,
        evidence=evidence,
    )
    iv_dup = estimate_impact_iv(ds_iv_dup)
    assert bool(iv_dup.successful)
    assert float(iv_dup.standard_error) == pytest.approx(
        float(iv_1.standard_error), rel=1.0e-6
    )

    # 2. AIPW and TMLE per_unit_impact must adjust for confounder-dependent trade sizes.
    n_c = 1500
    x_c = rng.uniform(-1.5, 1.5, size=(n_c, 1))
    p_c = 1.0 / (1.0 + np.exp(-1.0 * x_c[:, 0]))
    a_c = (rng.uniform(size=n_c) < p_c).astype(np.float64)
    # Trade size D stays strictly positive for A=1 and strictly negative for A=0 so overlap
    # holds, while its magnitude depends strongly on confounder X:
    # True E[D(1) - D(0)] = 6.0, whereas naive E[D|A=1] - E[D|A=0] ~= 7.4 (+23% biased!).
    true_beta = 0.60
    d_c = np.where(a_c > 0.5, 3.0 + 1.4 * x_c[:, 0], -3.0 + 1.4 * x_c[:, 0]) + rng.normal(
        scale=0.15, size=n_c
    )
    y_c = true_beta * d_c + 1.4 * x_c[:, 0] + rng.normal(scale=0.2, size=n_c)
    ds_c = CausalImpactDataset(
        pre_trade_covariates=x_c,
        signed_trade_sizes=d_c,
        post_trade_price_changes=y_c,
        law=law,
        evidence=evidence,
    )
    aipw_c = estimate_impact_aipw(ds_c, key=jax.random.key(41))
    tmle_c = estimate_impact_tmle(ds_c, key=jax.random.key(42))
    assert bool(aipw_c.successful) and bool(tmle_c.successful)
    assert float(aipw_c.exposure_contrast) == pytest.approx(6.0, abs=0.18)
    assert float(aipw_c.per_unit_impact) == pytest.approx(true_beta, abs=0.05)
    assert float(tmle_c.exposure_contrast) == pytest.approx(6.0, abs=0.18)
    assert float(tmle_c.per_unit_impact) == pytest.approx(true_beta, abs=0.05)

    # Cluster-robust SE in TMLE on duplicated episodes matches episode-level SE.
    n_t = 300
    x_t = rng.uniform(-1.0, 1.0, size=(n_t, 1))
    a_t = (rng.uniform(size=n_t) < 0.5).astype(np.float64)
    y_t = 0.7 * a_t + 0.5 * x_t[:, 0] + rng.normal(scale=0.3, size=n_t)
    ds_t1 = CausalImpactDataset(
        pre_trade_covariates=x_t,
        signed_trade_sizes=a_t,
        post_trade_price_changes=y_t,
        law=law,
        evidence=evidence,
    )
    ds_t2 = CausalImpactDataset(
        pre_trade_covariates=np.repeat(x_t, 2, axis=0),
        signed_trade_sizes=np.repeat(a_t, 2),
        post_trade_price_changes=np.repeat(y_t, 2),
        episode_ids=np.repeat(np.arange(n_t, dtype=np.int32), 2),
        law=law,
        evidence=evidence,
    )
    tmle_1 = estimate_impact_tmle(ds_t1, key=jax.random.key(43))
    tmle_2 = estimate_impact_tmle(ds_t2, key=jax.random.key(43))
    assert bool(tmle_1.successful) and bool(tmle_2.successful)
    # Cluster SE on 2x duplicated episodes stays near single-copy SE (not 1/sqrt(2) smaller).
    assert float(tmle_2.standard_error) > 0.85 * float(tmle_1.standard_error)

    # 3. MSM sandwich influence function, uncensored mask validation, and shape ValueError.
    n_ep = 300
    cov_m = rng.normal(size=(2 * n_ep, 1))
    a_m = (rng.uniform(size=2 * n_ep) < 0.5).astype(np.float64)
    y_m = np.zeros((2 * n_ep,), dtype=np.float64)
    y_m[1::2] = 0.9 * (a_m[0::2] + a_m[1::2]) + rng.normal(scale=0.3, size=n_ep)
    ep_m = np.repeat(np.arange(n_ep, dtype=np.int32), 2)
    ts_m = np.tile(np.asarray([100, 200], dtype=np.int64), n_ep)
    ds_m = CausalImpactDataset(
        pre_trade_covariates=cov_m,
        signed_trade_sizes=a_m,
        post_trade_price_changes=y_m,
        slice_times_ns=ts_m,
        episode_ids=ep_m,
        law=law,
        evidence=evidence,
    )
    unc_mask = np.ones((n_ep, 2), dtype=np.bool_)
    unc_mask[:30, 1] = False
    msm_res = estimate_impact_msm(
        ds_m,
        model_kind="cumulative",
        outcome_aggregation="terminal",
        uncensored=unc_mask,
        key=jax.random.key(44),
    )
    assert bool(msm_res.successful)
    assert msm_res.influence is not None
    assert msm_res.influence.shape == (n_ep,)
    # Sandwich influence function is mean-zero and reproduces standard_error exactly.
    assert float(jnp.mean(msm_res.influence)) == pytest.approx(0.0, abs=1.0e-10)
    if_se = float(jnp.sqrt(jnp.sum(msm_res.influence * msm_res.influence)) / n_ep)
    assert if_se == pytest.approx(float(msm_res.standard_error), rel=1.0e-10)

    # Wrong propensity shape raises ValueError (NOT silent successful=False).
    with pytest.raises(ValueError, match="denominator_propensity must have shape"):
        estimate_impact_msm(
            ds_m, denominator_propensity=np.full((n_ep, 3), 0.5, dtype=np.float64)
        )
    # Non-monotone uncensored mask raises ValueError; non-bool raises TypeError.
    bad_unc = np.ones((n_ep, 2), dtype=np.bool_)
    bad_unc[0, 0] = False
    with pytest.raises(ValueError, match="monotone non-increasing"):
        estimate_impact_msm(ds_m, uncensored=bad_unc)
    with pytest.raises(TypeError, match="boolean dtype"):
        estimate_impact_msm(ds_m, uncensored=np.ones((n_ep, 2), dtype=np.float64))

    # 4. Off-policy execution: strict action dtype, shape ValueError, log-space long horizon,
    #    and real IPW SE inside sensitivity computation.
    with pytest.raises(TypeError, match="boolean or binary 0/1 integer"):
        evaluate_off_policy_execution(
            ds_m,
            np.full((n_ep, 2), 0.3, dtype=np.float64),
            behavior_propensity=np.full((n_ep, 2), 0.5, dtype=np.float64),
        )
    with pytest.raises(ValueError, match="behavior_propensity must have shape"):
        evaluate_off_policy_execution(
            ds_m,
            np.ones((n_ep, 2), dtype=np.bool_),
            behavior_propensity=np.full((n_ep, 3), 0.5, dtype=np.float64),
        )

    # Long horizon (n_times = 1200, p = 0.5 -> product 0.5**1200 underflows float64 to 0.0
    # in naive probability space, but log-space IPW remains exact and finite!).
    n_long_ep = 6
    n_long_t = 1200
    cov_l = np.zeros((n_long_ep * n_long_t, 1), dtype=np.float64)
    act_l = np.ones((n_long_ep * n_long_t,), dtype=np.float64)
    out_l = np.zeros((n_long_ep * n_long_t,), dtype=np.float64)
    ep_outcomes = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    out_l[n_long_t - 1 :: n_long_t] = ep_outcomes
    ep_l = np.repeat(np.arange(n_long_ep, dtype=np.int32), n_long_t)
    ts_l = np.tile(np.arange(n_long_t, dtype=np.int64), n_long_ep)
    ds_l = CausalImpactDataset(
        pre_trade_covariates=cov_l,
        signed_trade_sizes=act_l,
        post_trade_price_changes=out_l,
        slice_times_ns=ts_l,
        episode_ids=ep_l,
        law=law,
        evidence=evidence,
    )
    ope_long = evaluate_off_policy_execution(
        ds_l,
        np.ones((n_long_ep, n_long_t), dtype=np.bool_),
        behavior_propensity=np.full((n_long_ep, n_long_t), 0.5, dtype=np.float64),
        absolute_bias_bound=0.1,
        outcome_aggregation="terminal",
    )
    assert bool(ope_long.successful)
    assert float(ope_long.policy_value) == pytest.approx(3.5, abs=1.0e-12)
    assert float(ope_long.effective_sample_size) == pytest.approx(
        float(n_long_ep), abs=1.0e-10
    )
    assert float(ope_long.sensitivity.lower) == pytest.approx(3.4, abs=1.0e-12)
    assert float(ope_long.sensitivity.upper) == pytest.approx(3.6, abs=1.0e-12)
    from phydrax.finance.execution._causal_impact import _compute_logspace_ipw_statistics

    ipw_val, _, ipw_ess, ipw_if, ipw_se, ipw_ok = _compute_logspace_ipw_statistics(
        outcomes=jnp.asarray(ep_outcomes, dtype=jnp.float64),
        observed_actions=jnp.ones((n_long_ep, n_long_t), dtype=jnp.bool_),
        recommended=jnp.ones((n_long_ep, n_long_t), dtype=jnp.bool_),
        propensities=jnp.full((n_long_ep, n_long_t), 0.5, dtype=jnp.float64),
    )
    assert bool(ipw_ok)
    assert float(ipw_val) == pytest.approx(3.5, abs=1.0e-12)
    assert float(ipw_ess) == pytest.approx(float(n_long_ep), abs=1.0e-10)
    expected_se = float(np.std(ep_outcomes, ddof=1) / np.sqrt(n_long_ep))
    assert float(ipw_se) == pytest.approx(expected_se, rel=1.0e-10)
    assert float(jnp.mean(ipw_if)) == pytest.approx(0.0, abs=1.0e-12)


def test_off_policy_execution_keeps_wide_episode_ids_distinct() -> None:
    dataset = CausalImpactDataset(
        pre_trade_covariates=np.zeros((4, 1)),
        signed_trade_sizes=np.ones(4),
        post_trade_price_changes=np.array([0.0, 2.0, 0.0, 4.0]),
        episode_ids=np.repeat(np.array([5, 2**32 + 5], dtype=np.int64), 2),
        slice_times_ns=np.array([1, 2, 1, 2], dtype=np.int64),
        law=_physical_law(),
        evidence=_evidence(),
    )
    result = evaluate_off_policy_execution(
        dataset,
        np.ones((2, 2), dtype=np.bool_),
        behavior_propensity=np.full((2, 2), 0.5),
        outcome_aggregation="terminal",
    )
    assert bool(result.successful)
    assert float(result.policy_value) == pytest.approx(3.0)
    assert float(result.effective_sample_size) == pytest.approx(2.0)


def test_execution_clock_rejects_unsigned_overflow() -> None:
    with pytest.raises(ValueError, match="signed 64-bit nanoseconds"):
        CausalImpactDataset(
            pre_trade_covariates=np.zeros((2, 1)),
            signed_trade_sizes=np.ones(2),
            post_trade_price_changes=np.zeros(2),
            slice_times_ns=np.array([0, 1], dtype=np.uint64),
            available_times_ns=np.array([0, 2**63], dtype=np.uint64),
            law=_physical_law(),
            evidence=_evidence(),
        )
