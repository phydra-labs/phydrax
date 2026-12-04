#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for CPCV, PBO, DSR, White RC, Hansen SPA, MCS, and causal-clock auditing."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array
from jax.scipy.special import ndtr, ndtri

from phydrax.finance.core import PhysicalLaw, PricingLaw, StressLaw
from phydrax.finance.econometrics._experiments import (
    AbstractWalkForwardEstimator,
    WalkForwardFoldFit,
)
from phydrax.finance.econometrics._inference import HypothesisFamilyDefinition
from phydrax.finance.econometrics._validation import (
    audit_causal_clock_trace,
    audit_estimator_causality,
    CPCVPlan,
    deflated_sharpe_ratio,
    evaluate_cpcv,
    hansen_spa_test,
    model_confidence_set,
    prepare_cpcv,
    prepare_cpcv_from_indices,
    probability_of_backtest_overfitting,
    VALIDATION_STATUS_DEGENERATE,
    VALIDATION_STATUS_NONFINITE,
    VALIDATION_STATUS_OK,
    white_reality_check,
)


def _physical_law(law_id: str = "synthetic-validation-p-law") -> PhysicalLaw:
    return PhysicalLaw(
        law_id,
        "synthetic-historical-test-distribution",
        "factor-layout-validation",
        "filtration-daily",
    )


def _pricing_law() -> PricingLaw:
    return PricingLaw(
        "synthetic-q-law",
        "synthetic-risk-neutral",
        "factor-layout-validation",
        "filtration-daily",
        "risk-neutral-q",
        "cash-numeraire",
        "ois-collateral",
    )


def _stress_law() -> StressLaw:
    return StressLaw(
        "synthetic-stress-law",
        "synthetic-stress",
        "factor-layout-validation",
        "filtration-daily",
    )


class _MeanFoldEstimator(AbstractWalkForwardEstimator):
    """Minimal strict-module estimator asserting held-out labels are masked to zero."""

    estimator_id: str = "synthetic-masked-mean-estimator"

    def __call__(
        self,
        features: Array,
        labels: Array,
        train_mask: Array,
        /,
    ) -> WalkForwardFoldFit:
        count = jnp.maximum(jnp.sum(train_mask), 1).astype(labels.dtype)
        # Uses labels directly without re-masking to verify caller zeroed non-train rows.
        mean_label = jnp.sum(labels) / count
        preds = jnp.full(labels.shape, mean_label, dtype=labels.dtype)
        return WalkForwardFoldFit(
            predictions=preds,
            intercept=mean_label,
            numerical_status=jnp.asarray(0, dtype=jnp.int32),
        )


# ---------------------------------------------------------------------------
# 1. Combinatorial Purged Cross-Validation (CPCV)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_groups", "n_test_groups"),
    [(4, 1), (5, 2), (6, 2), (8, 3)],
    ids=["N4_k1", "N5_k2", "N6_k2", "N8_k3"],
)
def test_cpcv_exact_split_count_path_count_and_bijection(
    n_groups: int,
    n_test_groups: int,
) -> None:
    plan = CPCVPlan(n_groups=n_groups, n_test_groups=n_test_groups)
    expected_splits = math.comb(n_groups, n_test_groups)
    expected_paths = (expected_splits * n_test_groups) // n_groups
    assert plan.num_splits == expected_splits
    assert plan.num_paths == expected_paths

    num_obs = 60
    prepared = prepare_cpcv_from_indices(num_obs, plan, label_horizon=2, step_ns=10)
    assert prepared.num_splits == expected_splits
    assert prepared.num_paths == expected_paths
    assert prepared.train_mask.shape == (expected_splits, num_obs)
    assert prepared.test_mask.shape == (expected_splits, num_obs)
    assert prepared.path_split_map.shape == (expected_paths, n_groups)
    assert prepared.path_observation_split_map.shape == (expected_paths, num_obs)

    # Every (split, test_group) pair appears in exactly one reconstructed path.
    path_map = np.asarray(prepared.path_split_map)
    used_pairs: set[tuple[int, int]] = set()
    for p in range(expected_paths):
        for g in range(n_groups):
            s = int(path_map[p, g])
            assert g in prepared.test_group_combinations[s]
            used_pairs.add((s, g))
    assert len(used_pairs) == expected_splits * n_test_groups

    # Every observation on every reconstructed path comes strictly from a test split.
    obs_split_map = np.asarray(prepared.path_observation_split_map)
    test_masks = np.asarray(prepared.test_mask)
    train_masks = np.asarray(prepared.train_mask)
    for p in range(expected_paths):
        for t in range(num_obs):
            s = int(obs_split_map[p, t])
            assert bool(test_masks[s, t])
            assert not bool(train_masks[s, t])


def test_cpcv_zero_label_overlap_leakage_with_purging_and_embargo() -> None:
    rng = np.random.default_rng(101)
    num_obs = 96
    step = 100
    obs_times = np.arange(num_obs, dtype=np.int64) * step
    # Multi-horizon overlapping labels (3 to 7 bars forward).
    horizons = rng.integers(3, 8, size=num_obs, dtype=np.int64) * step
    end_times = obs_times + horizons

    embargo_ns = 250
    embargo_bars = 2
    plan = CPCVPlan(
        n_groups=6,
        n_test_groups=2,
        embargo_ns=embargo_ns,
        embargo_bars=embargo_bars,
    )
    prepared = prepare_cpcv(obs_times, end_times, plan)

    assert bool(jnp.all(prepared.train_test_disjoint))
    assert bool(jnp.all(prepared.label_overlap_removed))
    assert bool(jnp.all(prepared.embargo_respected))
    assert int(jnp.sum(prepared.purged_counts)) > 0
    assert int(jnp.sum(prepared.embargoed_counts)) > 0

    train_masks = np.asarray(prepared.train_mask)
    test_masks = np.asarray(prepared.test_mask)
    purged_masks = np.asarray(prepared.purged_mask)
    embargoed_masks = np.asarray(prepared.embargoed_mask)

    # Independent O(T^2) brute-force pairwise overlap & post-test embargo oracle.
    for s in range(prepared.num_splits):
        # Masks form a disjoint partition of all valid observations.
        partition_sum = (
            train_masks[s].astype(np.int32)
            + test_masks[s].astype(np.int32)
            + purged_masks[s].astype(np.int32)
            + embargoed_masks[s].astype(np.int32)
        )
        np.testing.assert_array_equal(partition_sum, np.ones(num_obs, dtype=np.int32))

        train_idx = np.flatnonzero(train_masks[s])
        test_idx = np.flatnonzero(test_masks[s])
        for i in train_idx:
            for j in test_idx:
                overlaps = (obs_times[i] < end_times[j]) and (end_times[i] > obs_times[j])
                assert not overlaps, (
                    f"Split {s}: train {i} [{obs_times[i]}, {end_times[i]}] overlaps "
                    f"test {j} [{obs_times[j]}, {end_times[j]}]."
                )

        # Post-test embargo checks per test group.
        for g in prepared.test_group_combinations[s]:
            g_start, g_stop = prepared.group_bounds[g]
            g_end_max = int(np.max(end_times[g_start:g_stop]))
            post_train = train_idx[train_idx >= g_stop]
            for i in post_train:
                assert obs_times[i] >= g_end_max + embargo_ns
            unpurged_after_g = [
                k for k in range(g_stop, num_obs) if obs_times[k] >= g_end_max
            ]
            embargoed_bar_indices = set(unpurged_after_g[:embargo_bars])
            assert embargoed_bar_indices.isdisjoint(set(post_train.tolist()))

    # Verify split accessor contract.
    split_zero = prepared.split(0)
    assert split_zero.index == 0
    assert split_zero.test_groups == (0, 1)
    np.testing.assert_array_equal(
        np.asarray(split_zero.train_mask), np.asarray(prepared.train_mask[0])
    )
    with pytest.raises(IndexError):
        prepared.split(prepared.num_splits)


def test_cpcv_matrix_and_estimator_evaluation_modes() -> None:
    rng = np.random.default_rng(7)
    num_obs = 120
    num_trials = 6
    plan = CPCVPlan(n_groups=6, n_test_groups=2, embargo_bars=1)
    prepared = prepare_cpcv_from_indices(num_obs, plan, label_horizon=3, step_ns=1)

    returns = rng.normal(0.0, 0.01, size=(num_obs, num_trials))
    returns[:, 2] += 0.004  # Strong synthetic trial
    matrix_res = evaluate_cpcv(
        prepared,
        returns,
        metric="sharpe",
        annualization_factor=252.0,
        law=_physical_law(),
    )
    assert matrix_res.mode == "matrix"
    assert matrix_res.is_scores.shape == (15, num_trials)
    assert matrix_res.oos_scores.shape == (15, num_trials)
    assert matrix_res.reconstructed_paths.shape == (5, num_obs)
    assert matrix_res.path_scores.shape == (5,)
    assert bool(jnp.all(matrix_res.split_valid))
    assert bool(jnp.all(matrix_res.numerical_status == VALIDATION_STATUS_OK))
    assert matrix_res.split_predictions is None

    # Verify reconstructed paths match hand-stitched IS-winner OOS returns.
    selected = np.asarray(matrix_res.selected_trial_indices)
    obs_map = np.asarray(prepared.path_observation_split_map)
    for p in range(5):
        expected_path = np.array(
            [returns[t, selected[obs_map[p, t]]] for t in range(num_obs)]
        )
        np.testing.assert_allclose(
            np.asarray(matrix_res.reconstructed_paths[p]), expected_path, atol=1e-12
        )

    # Estimator mode: StrictModule estimator verifies held-out labels are zeroed.
    features = jnp.asarray(rng.normal(size=(num_obs, 3)), dtype=jnp.float64)
    labels = jnp.asarray(0.5 + 0.1 * rng.normal(size=(num_obs,)), dtype=jnp.float64)
    est_res = evaluate_cpcv(
        prepared,
        _MeanFoldEstimator(),
        features=features,
        labels=labels,
        loss="squared",
        law=_physical_law(),
    )
    assert est_res.mode == "estimator"
    assert est_res.is_scores.shape == (15, 1)
    assert est_res.oos_scores.shape == (15, 1)
    assert est_res.split_predictions is not None
    assert est_res.split_predictions.shape == (15, num_obs)
    assert est_res.reconstructed_paths.shape == (5, num_obs)
    assert est_res.path_scores.shape == (5,)
    assert bool(jnp.all(est_res.split_valid))
    assert bool(jnp.all(jnp.isfinite(est_res.path_scores)))

    # Verify the estimator saw strictly masked (zeroed) non-training labels:
    # its constant prediction on split 0 must equal mean(labels[train_mask[0]]).
    train_0 = np.asarray(prepared.train_mask[0])
    expected_mean_0 = float(np.mean(np.asarray(labels)[train_0]))
    np.testing.assert_allclose(
        np.asarray(est_res.split_predictions[0]),
        np.full((num_obs,), expected_mean_0),
        rtol=1e-12,
        atol=1e-12,
    )


def test_cpcv_input_and_law_validation() -> None:
    with pytest.raises(ValueError):
        CPCVPlan(n_groups=1, n_test_groups=1)
    with pytest.raises(ValueError):
        CPCVPlan(n_groups=4, n_test_groups=4)

    plan = CPCVPlan(n_groups=4, n_test_groups=1)
    with pytest.raises(ValueError):
        prepare_cpcv(
            np.asarray([0, 2, 1, 3], dtype=np.int64),
            np.asarray([1, 3, 2, 4], dtype=np.int64),
            plan,
        )
    with pytest.raises(ValueError):
        prepare_cpcv(
            np.asarray([0, 1, 2, 3], dtype=np.int64),
            np.asarray([1, 0, 3, 4], dtype=np.int64),
            plan,
        )

    prepared = prepare_cpcv_from_indices(20, plan)
    with pytest.raises(TypeError):
        evaluate_cpcv(
            prepared,
            jnp.zeros((20, 2), dtype=jnp.float64),
            law=_pricing_law(),  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError):
        evaluate_cpcv(
            prepared,
            jnp.zeros((20, 2), dtype=jnp.float64),
            law=_stress_law(),  # ty: ignore[invalid-argument-type]
        )


# ---------------------------------------------------------------------------
# 2. Probability of Backtest Overfitting (PBO)
# ---------------------------------------------------------------------------


def test_pbo_pure_noise_vs_planted_signal_via_cpcv() -> None:
    rng = np.random.default_rng(2026)
    num_obs = 640
    num_trials = 50
    plan = CPCVPlan(n_groups=8, n_test_groups=4)  # C(8, 4) = 70 balanced CSCV splits
    prepared = prepare_cpcv_from_indices(num_obs, plan, label_horizon=1, step_ns=1)

    noise_returns = rng.normal(0.0, 0.01, size=(num_obs, num_trials))
    noise_cpcv = evaluate_cpcv(prepared, noise_returns, metric="sharpe")
    noise_pbo = probability_of_backtest_overfitting(
        noise_cpcv.is_scores, noise_cpcv.oos_scores, law=_physical_law()
    )
    assert bool(noise_pbo.valid)
    assert int(noise_pbo.status) == VALIDATION_STATUS_OK
    assert 0.25 <= float(noise_pbo.pbo) <= 0.75
    assert abs(float(noise_pbo.rank_degradation_slope)) < 0.25

    # Plant one genuinely strong positive-drift strategy among 49 noise strategies.
    planted_returns = noise_returns.copy()
    planted_returns[:, 0] = rng.normal(0.004, 0.01, size=(num_obs,))
    planted_cpcv = evaluate_cpcv(prepared, planted_returns, metric="sharpe")
    planted_pbo = probability_of_backtest_overfitting(
        planted_cpcv.is_scores, planted_cpcv.oos_scores, law=_physical_law()
    )
    assert bool(planted_pbo.valid)
    assert float(planted_pbo.pbo) < 0.05
    assert float(planted_pbo.first_order_dominance_mean_gap) > 0.20
    assert float(jnp.median(planted_pbo.logits)) > 1.0


def test_pbo_exact_analytic_oracle_ties_and_orientation() -> None:
    # 4 splits x 4 trials:
    # Split 0: IS winner 2 -> OOS rank 4 -> omega=4/5 > 0.5 -> logit > 0
    # Split 1: IS winner 0 -> OOS rank 1 -> omega=1/5 < 0.5 -> logit < 0
    # Split 2: IS winner 1 -> all tied midrank 2.5 -> omega=0.5 -> logit = 0 (<= 0)
    # Split 3: IS winner 3 -> OOS rank 3 -> omega=3/5 > 0.5 -> logit > 0
    is_scores = jnp.asarray(
        [
            [0.1, 0.2, 0.9, 0.3],
            [0.8, 0.2, 0.1, 0.3],
            [0.1, 0.7, 0.2, 0.3],
            [0.1, 0.2, 0.3, 0.9],
        ],
        dtype=jnp.float64,
    )
    oos_scores = jnp.asarray(
        [
            [0.1, 0.2, 0.9, 0.3],
            [0.1, 0.4, 0.5, 0.6],
            [0.2, 0.2, 0.2, 0.2],
            [0.1, 0.2, 0.4, 0.3],
        ],
        dtype=jnp.float64,
    )
    res = probability_of_backtest_overfitting(
        is_scores, oos_scores, higher_is_better=True
    )
    expected_omega = np.array([4.0 / 5.0, 1.0 / 5.0, 0.5, 3.0 / 5.0])
    expected_logits = np.log(expected_omega / (1.0 - expected_omega))
    np.testing.assert_allclose(np.asarray(res.relative_ranks), expected_omega, atol=1e-12)
    np.testing.assert_allclose(np.asarray(res.logits), expected_logits, atol=1e-12)
    # 2 of 4 splits have logit <= 0 (splits 1 and 2) -> PBO = 0.5.
    np.testing.assert_allclose(float(res.pbo), 0.5, atol=1e-12)

    # Negating scores with higher_is_better=False yields identical PBO and logits.
    res_lower = probability_of_backtest_overfitting(
        -is_scores, -oos_scores, higher_is_better=False
    )
    np.testing.assert_allclose(float(res_lower.pbo), float(res.pbo), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(res_lower.logits), np.asarray(res.logits), atol=1e-12
    )


def test_pbo_fail_closed_and_jit_compatible() -> None:
    jitted = jax.jit(lambda a, b: probability_of_backtest_overfitting(a, b).pbo)
    is_ok = jnp.asarray([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], dtype=jnp.float64)
    oos_ok = jnp.asarray([[0.5, 1.0, 2.0], [2.0, 1.0, 0.5]], dtype=jnp.float64)
    np.testing.assert_allclose(float(jitted(is_ok, oos_ok)), 0.0, atol=1e-12)

    # Non-finite input fails closed.
    is_nan = is_ok.at[0, 1].set(jnp.nan)
    res_nan = probability_of_backtest_overfitting(is_nan, oos_ok)
    assert not bool(res_nan.valid)
    assert int(res_nan.status) == VALIDATION_STATUS_NONFINITE
    assert math.isnan(float(res_nan.pbo))

    # Flat/degenerate OOS scores fail closed.
    flat = jnp.ones((3, 4), dtype=jnp.float64)
    res_flat = probability_of_backtest_overfitting(flat, flat)
    assert not bool(res_flat.valid)
    assert int(res_flat.status) == VALIDATION_STATUS_DEGENERATE
    assert math.isnan(float(res_flat.pbo))

    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(jnp.ones((4, 1)), jnp.ones((4, 1)))


# ---------------------------------------------------------------------------
# 3. Deflated Sharpe Ratio (DSR)
# ---------------------------------------------------------------------------


def test_dsr_matches_exact_analytic_formula_for_normal_moments() -> None:
    # Construct an exact finite sample with skew == 0 and raw kurtosis == 3 (excess == 0):
    # pattern [-sqrt(3), 0, 0, 0, 0, +sqrt(3)] has exact m1=0, m2=1, m3=0, m4=3.
    base = np.array(
        [-math.sqrt(3.0), 0.0, 0.0, 0.0, 0.0, math.sqrt(3.0)], dtype=np.float64
    )
    unit = np.tile(base, 50)  # T = 300
    mu_true = 0.0012
    sigma_pop = 0.01
    returns = mu_true + sigma_pop * unit
    num_obs = returns.shape[0]
    sample_std = float(np.std(returns, ddof=1))
    sr_expected = float(np.mean(returns)) / sample_std

    res_single = deflated_sharpe_ratio(
        returns,
        num_trials=1,
        benchmark_sharpe=0.0,
        annualization_factor=252.0,
        autocorrelation_lags=0,
        target_confidence=0.95,
        law=_physical_law(),
    )
    assert bool(res_single.valid)
    assert int(res_single.status) == VALIDATION_STATUS_OK
    np.testing.assert_allclose(float(res_single.skewness), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(res_single.excess_kurtosis), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(res_single.sample_sharpe), sr_expected, rtol=1e-12)

    se_analytic = math.sqrt((1.0 + 0.5 * sr_expected**2) / (num_obs - 1))
    z_analytic = sr_expected / se_analytic
    dsr_analytic = float(ndtr(z_analytic))
    z_95 = float(ndtri(0.95))
    mintrl_analytic = 1.0 + (1.0 + 0.5 * sr_expected**2) * (z_95 / sr_expected) ** 2

    np.testing.assert_allclose(
        float(res_single.sharpe_standard_error), se_analytic, rtol=1e-12
    )
    np.testing.assert_allclose(float(res_single.dsr), dsr_analytic, rtol=1e-12)
    np.testing.assert_allclose(float(res_single.psr), dsr_analytic, rtol=1e-12)
    np.testing.assert_allclose(
        float(res_single.min_track_record_length), mintrl_analytic, rtol=1e-12
    )

    # Multi-trial analytic verification with explicit cross_sectional_variance.
    cs_var = 0.0025
    n_trials = 40
    em = 0.5772156649015328606
    sr0_analytic = math.sqrt(cs_var) * (
        (1.0 - em) * float(ndtri(1.0 - 1.0 / n_trials))
        + em * float(ndtri(1.0 - 1.0 / (n_trials * math.e)))
    )
    dsr_multi_analytic = float(ndtr((sr_expected - sr0_analytic) / se_analytic))
    res_multi = deflated_sharpe_ratio(
        returns,
        num_trials=n_trials,
        cross_sectional_variance=cs_var,
        benchmark_sharpe=0.0,
        annualization_factor=252.0,
    )
    np.testing.assert_allclose(
        float(res_multi.expected_max_sharpe), sr0_analytic, rtol=1e-12
    )
    np.testing.assert_allclose(float(res_multi.dsr), dsr_multi_analytic, rtol=1e-12)
    assert float(res_multi.dsr) < float(res_multi.psr)


def test_dsr_monotonic_in_trials_and_integrates_hypothesis_family() -> None:
    rng = np.random.default_rng(42)
    returns = rng.normal(0.001, 0.01, size=(252,))
    trial_counts = (1, 2, 10, 50, 200)
    dsrs = []
    sr0s = []
    for n in trial_counts:
        r = deflated_sharpe_ratio(returns, num_trials=n)
        dsrs.append(float(r.dsr))
        sr0s.append(float(r.expected_max_sharpe))

    assert all(sr0s[i] < sr0s[i + 1] for i in range(len(sr0s) - 1))
    assert all(dsrs[i] > dsrs[i + 1] for i in range(len(dsrs) - 1))

    family = HypothesisFamilyDefinition([f"trial-{i}" for i in range(25)])
    res_family = deflated_sharpe_ratio(returns, hypothesis_family=family)
    res_count = deflated_sharpe_ratio(returns, num_trials=25)
    assert res_family.num_trials == 25
    assert res_family.hypothesis_family_id == family.family_id
    np.testing.assert_allclose(float(res_family.dsr), float(res_count.dsr), atol=1e-14)

    with pytest.raises(ValueError):
        deflated_sharpe_ratio(returns, num_trials=10, hypothesis_family=family)


def test_dsr_penalizes_negative_skew_fat_tails_and_positive_autocorrelation() -> None:
    # Two return series with identical sample mean and std (identical positive Sharpe):
    # one symmetric normal-kurtosis, one negatively skewed and fat-tailed.
    base_sym = np.tile(
        np.array([-math.sqrt(3.0), 0.0, 0.0, 0.0, 0.0, math.sqrt(3.0)]), 60
    )
    # Negatively skewed, leptokurtic sequence, standardized to match mean and std.
    rng = np.random.default_rng(9)
    raw_crash = rng.normal(0.0, 1.0, size=base_sym.shape[0])
    raw_crash[::30] -= 7.0
    z_crash = (raw_crash - np.mean(raw_crash)) / np.std(raw_crash, ddof=1)
    z_sym = (base_sym - np.mean(base_sym)) / np.std(base_sym, ddof=1)

    r_sym = 0.0015 + 0.01 * z_sym
    r_crash = 0.0015 + 0.01 * z_crash

    res_sym = deflated_sharpe_ratio(r_sym, num_trials=1)
    res_crash = deflated_sharpe_ratio(r_crash, num_trials=1)
    np.testing.assert_allclose(
        float(res_sym.sample_sharpe), float(res_crash.sample_sharpe), rtol=1e-12
    )
    assert float(res_crash.skewness) < -1.0
    assert float(res_crash.excess_kurtosis) > 3.0
    assert float(res_crash.sharpe_standard_error) > float(res_sym.sharpe_standard_error)
    assert float(res_crash.dsr) < float(res_sym.dsr)
    assert float(res_crash.min_track_record_length) > float(
        res_sym.min_track_record_length
    )

    # Positively autocorrelated AR(1) synthetic returns: Lo (2002) SE increases with lags.
    eps = rng.normal(0.0, 0.01, size=500)
    ar1 = np.empty_like(eps)
    ar1[0] = eps[0]
    for t in range(1, eps.shape[0]):
        ar1[t] = 0.65 * ar1[t - 1] + eps[t]
    ar1 = ar1 + 0.002

    res_iid = deflated_sharpe_ratio(ar1, num_trials=1, autocorrelation_lags=0)
    res_hac = deflated_sharpe_ratio(ar1, num_trials=1, autocorrelation_lags=6)
    assert float(res_hac.autocorrelation_multiplier) > 1.5
    assert float(res_hac.sharpe_standard_error) > float(res_iid.sharpe_standard_error)
    assert float(res_hac.dsr) < float(res_iid.dsr)


def test_dsr_panel_mode_fail_closed_and_jit() -> None:
    rng = np.random.default_rng(12)
    panel = rng.normal(0.0, 0.01, size=(200, 8))
    panel[:, 0] += 0.003
    res_panel = deflated_sharpe_ratio(panel)
    assert res_panel.num_trials == 8
    assert res_panel.dsr.shape == (8,)
    assert bool(jnp.all(res_panel.valid))
    expected_cs_var = float(np.var(np.asarray(res_panel.sample_sharpe), ddof=1))
    np.testing.assert_allclose(
        float(res_panel.cross_sectional_variance[0]), expected_cs_var, rtol=1e-12
    )

    # Constant returns fail closed.
    const_res = deflated_sharpe_ratio(jnp.ones((50,), dtype=jnp.float64))
    assert not bool(const_res.valid)
    assert int(const_res.status) == VALIDATION_STATUS_DEGENERATE
    assert math.isnan(float(const_res.dsr))

    # NaN returns fail closed.
    bad = jnp.asarray(panel[:, 0]).at[5].set(jnp.nan)
    nan_res = deflated_sharpe_ratio(bad)
    assert not bool(nan_res.valid)
    assert int(nan_res.status) == VALIDATION_STATUS_NONFINITE
    assert math.isnan(float(nan_res.dsr))

    # JIT-compatible.
    jitted_dsr = jax.jit(lambda x: deflated_sharpe_ratio(x, num_trials=10).dsr)
    val = float(jitted_dsr(jnp.asarray(panel[:, 0])))
    assert 0.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# 4. Multiple-Testing Reality Checks & Model Confidence Set
# ---------------------------------------------------------------------------


def test_white_rc_and_hansen_spa_null_irrelevant_models_and_planted_signal() -> None:
    rng = np.random.default_rng(314)
    num_obs = 400
    num_models = 20

    # Pure null returns: non-significant p-values.
    null_returns = jnp.asarray(
        rng.normal(0.0, 0.01, size=(num_obs, num_models)), dtype=jnp.float64
    )
    key = jr.key(123)
    rc_null = white_reality_check(
        null_returns, key=key, num_bootstrap=400, mean_block_length=5.0
    )
    spa_null = hansen_spa_test(
        null_returns, key=key, num_bootstrap=400, mean_block_length=5.0
    )
    assert bool(rc_null.valid) and bool(spa_null.valid)
    assert float(rc_null.p_value) > 0.10
    assert float(spa_null.p_consistent) > 0.10
    assert (
        0.0
        < float(spa_null.p_lower)
        <= float(spa_null.p_consistent)
        <= float(spa_null.p_upper)
        <= 1.0
    )

    # Null model 0 + 25 strongly negative irrelevant bad models: SPA remains conservative.
    bad_null = np.hstack(
        [
            rng.normal(0.0, 0.01, size=(num_obs, 1)),
            rng.normal(-0.008, 0.01, size=(num_obs, 25)),
        ]
    )
    spa_bad_null = hansen_spa_test(
        bad_null, key=jr.key(456), num_bootstrap=400, mean_block_length=5.0
    )
    assert (
        float(spa_bad_null.p_lower)
        <= float(spa_bad_null.p_consistent)
        <= float(spa_bad_null.p_upper)
    )
    assert float(spa_bad_null.p_consistent) > 0.05
    assert float(spa_bad_null.p_upper) >= float(spa_bad_null.p_consistent)

    # Planted positive-drift model among noise & bad models: both reject cleanly.
    planted = np.hstack(
        [
            rng.normal(0.003, 0.01, size=(num_obs, 1)),
            rng.normal(0.0, 0.01, size=(num_obs, 10)),
            rng.normal(-0.008, 0.01, size=(num_obs, 15)),
        ]
    )
    rc_planted = white_reality_check(
        planted, key=jr.key(789), num_bootstrap=500, mean_block_length=5.0
    )
    spa_planted = hansen_spa_test(
        planted,
        key=jr.key(789),
        num_bootstrap=500,
        mean_block_length=5.0,
        law=_physical_law(),
    )
    assert int(rc_planted.best_model_index) == 0
    assert int(spa_planted.best_model_index) == 0
    assert float(rc_planted.p_value) < 0.05
    assert float(spa_planted.p_consistent) < 0.05
    assert (
        float(spa_planted.p_lower)
        <= float(spa_planted.p_consistent)
        <= float(spa_planted.p_upper)
    )

    # Moderate signal + 30 terrible models: consistent SPA has strictly higher power
    # (smaller p-value) than conservative least-favorable upper SPA.
    borderline = np.hstack(
        [
            rng.normal(0.0012, 0.01, size=(num_obs, 1)),
            rng.normal(-0.01, 0.01, size=(num_obs, 30)),
        ]
    )
    spa_border = hansen_spa_test(
        borderline, key=jr.key(999), num_bootstrap=600, mean_block_length=4.0
    )
    assert float(spa_border.p_consistent) < float(spa_border.p_upper)

    # Loss orientation equivalence (higher_is_better=False on -returns).
    spa_loss = hansen_spa_test(
        -planted,
        key=jr.key(789),
        num_bootstrap=500,
        mean_block_length=5.0,
        higher_is_better=False,
    )
    np.testing.assert_allclose(
        float(spa_loss.p_consistent), float(spa_planted.p_consistent), atol=1e-14
    )


@pytest.mark.parametrize("statistic", ["range", "max"], ids=["mcs_range", "mcs_max"])
def test_model_confidence_set_retains_superior_and_eliminates_inferior(
    statistic: str,
) -> None:
    rng = np.random.default_rng(2027)
    num_obs = 400
    # 2 equally superior models (low loss ~0.2) and 4 strictly inferior models.
    common = rng.normal(0.0, 0.08, size=(num_obs, 1))
    losses = np.hstack(
        [
            0.20 + common + rng.normal(0.0, 0.04, size=(num_obs, 1)),
            0.205 + common + rng.normal(0.0, 0.04, size=(num_obs, 1)),
            0.70 + common + rng.normal(0.0, 0.06, size=(num_obs, 1)),
            1.10 + common + rng.normal(0.0, 0.06, size=(num_obs, 1)),
            1.50 + common + rng.normal(0.0, 0.06, size=(num_obs, 1)),
            2.00 + common + rng.normal(0.0, 0.06, size=(num_obs, 1)),
        ]
    )
    res = model_confidence_set(
        losses,
        alpha=0.10,
        key=jr.key(42),
        num_bootstrap=400,
        mean_block_length=5.0,
        statistic=statistic,  # ty: ignore[invalid-argument-type]
        law=_physical_law(),
    )
    assert bool(res.valid)
    assert int(res.status) == VALIDATION_STATUS_OK
    included = np.asarray(res.included_mask)
    assert bool(included[0]) and bool(included[1])
    assert not bool(np.any(included[2:]))

    order = np.asarray(res.elimination_order)
    pvals = np.asarray(res.mcs_pvalues)
    assert sorted(order.tolist()) == list(range(6))
    # Inferior models are eliminated before superior models.
    assert set(order[-2:].tolist()) == {0, 1}
    # MCS p-values along elimination order are non-decreasing and end at 1.0.
    ordered_p = pvals[order]
    assert np.all(np.diff(ordered_p) >= -1e-14)
    np.testing.assert_allclose(ordered_p[-1], 1.0, atol=1e-14)
    assert res.test_statistic_trace.shape == (5,)
    assert res.step_pvalues.shape == (5,)


def test_reality_check_and_mcs_edge_cases_fail_closed_and_key_contract() -> None:
    # Identical tied losses retain all models with p == 1.0 and zero NaNs.
    rng = np.random.default_rng(11)
    base = rng.normal(0.5, 0.1, size=(100, 1))
    tied = np.repeat(base, 3, axis=1)
    mcs_tied = model_confidence_set(
        tied, alpha=0.10, key=jr.key(1), num_bootstrap=100, mean_block_length=3.0
    )
    assert bool(jnp.all(mcs_tied.included_mask))
    np.testing.assert_allclose(np.asarray(mcs_tied.mcs_pvalues), np.ones(3), atol=1e-14)

    # Single-model MCS succeeds trivially.
    mcs_one = model_confidence_set(
        base, alpha=0.10, key=jr.key(2), num_bootstrap=50, mean_block_length=2.0
    )
    assert bool(mcs_one.included_mask[0])
    np.testing.assert_allclose(float(mcs_one.mcs_pvalues[0]), 1.0, atol=1e-14)

    # NaN inputs fail closed.
    bad = jnp.asarray(tied, dtype=jnp.float64).at[3, 1].set(jnp.nan)
    mcs_bad = model_confidence_set(bad, key=jr.key(3), num_bootstrap=50)
    assert not bool(mcs_bad.valid)
    assert int(mcs_bad.status) == VALIDATION_STATUS_NONFINITE
    assert not bool(jnp.any(mcs_bad.included_mask))

    spa_bad = hansen_spa_test(bad, key=jr.key(3), num_bootstrap=50)
    assert not bool(spa_bad.valid)
    assert int(spa_bad.status) == VALIDATION_STATUS_NONFINITE
    assert math.isnan(float(spa_bad.p_value))

    # Legacy uint32[2] PRNGKey is rejected by @checked PRNGKey contract.
    legacy_key = jax.random.PRNGKey(0)
    with pytest.raises(TypeError):
        white_reality_check(tied, key=legacy_key, num_bootstrap=50)
    with pytest.raises(TypeError):
        hansen_spa_test(tied, key=legacy_key, num_bootstrap=50)
    with pytest.raises(TypeError):
        model_confidence_set(tied, key=legacy_key, num_bootstrap=50)

    # Pure-JAX JIT execution works without host sync.
    jitted_spa = jax.jit(
        lambda x, k: hansen_spa_test(x, key=k, num_bootstrap=100).p_consistent
    )
    p_jit = float(jitted_spa(jnp.asarray(tied), jr.key(7)))
    assert 0.0 < p_jit <= 1.0


# ---------------------------------------------------------------------------
# 5. Structural Causal-Clock Trace Auditor & Future-Perturbation Auditor
# ---------------------------------------------------------------------------


def test_audit_causal_clock_trace_passes_and_detects_exact_violations() -> None:
    decision = jnp.asarray([100, 200, 300, 400, 500], dtype=jnp.int64)
    causal_avail = jnp.asarray(
        [
            [90, 100],
            [180, 200],
            [290, 300],
            [350, 400],
            [450, 500],
        ],
        dtype=jnp.int64,
    )
    names = ("lagged_feature", "contemporaneous_feature")

    ok = audit_causal_clock_trace(
        decision,
        causal_avail,
        feature_names=names,
        allow_equality=True,
        law=_physical_law(),
    )
    assert bool(ok.passed)
    assert int(ok.violation_count) == 0
    assert int(ok.max_lookahead_ns) == 0
    assert int(ok.first_violation_index) == -1
    assert not bool(jnp.any(ok.feature_violation_mask))
    assert ok.feature_names == names

    # Disallowing equality catches contemporaneous_feature (accessed == decision).
    strict = audit_causal_clock_trace(
        decision,
        causal_avail,
        feature_names=names,
        allow_equality=False,
    )
    assert not bool(strict.passed)
    assert int(strict.violation_count) == 5
    assert int(strict.max_lookahead_ns) == 0
    assert int(strict.first_violation_index) == 0
    np.testing.assert_array_equal(
        np.asarray(strict.feature_violation_mask), np.array([False, True])
    )

    # Inject lookahead on step 2 (+35 ns, feature 1) and step 4 (+120 ns, feature 0).
    leaky_avail = causal_avail.at[2, 1].set(335).at[4, 0].set(620)
    bad = audit_causal_clock_trace(
        decision, leaky_avail, feature_names=names, allow_equality=True
    )
    assert not bool(bad.passed)
    assert int(bad.violation_count) == 2
    assert int(bad.max_lookahead_ns) == 120
    assert int(bad.first_violation_index) == 2
    np.testing.assert_array_equal(
        np.asarray(bad.feature_violation_mask), np.array([True, True])
    )
    np.testing.assert_array_equal(
        np.asarray(bad.feature_violation_counts), np.array([1, 1], dtype=np.int32)
    )


def test_audit_estimator_causality_passes_causal_and_fails_leaky_estimators() -> None:
    rng = np.random.default_rng(77)
    num_steps = 24
    step_ns = 1_000_000_000  # 1 second bars
    times = jnp.arange(num_steps, dtype=jnp.int64) * jnp.asarray(step_ns, dtype=jnp.int64)
    features = jnp.asarray(rng.normal(size=(num_steps, 2)), dtype=jnp.float64)

    # Strictly causal 3-bar trailing moving average.
    def causal_ma(t: Array, x: Array) -> Array:
        del t
        padded = jnp.pad(x[:, 0], (2, 0), mode="edge")
        return (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0

    causal_res = audit_estimator_causality(
        causal_ma,
        times,
        features,
        perturbation_scale=1.0,
        tolerance=1e-10,
        feature_names=("f0", "f1"),
        law=_physical_law(),
    )
    assert bool(causal_res.passed)
    assert int(causal_res.violation_count) == 0
    assert int(causal_res.max_lookahead_ns) == 0
    assert int(causal_res.first_violation_index) == -1
    assert float(causal_res.max_future_sensitivity) == 0.0
    assert not bool(jnp.any(causal_res.feature_violation_mask))

    # Deliberately leaky centered 3-bar moving average (reads t + 1).
    def centered_leaky_ma(t: Array, x: Array) -> Array:
        del t
        padded = jnp.pad(x[:, 0], (1, 1), mode="edge")
        return (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0

    leaky_res = audit_estimator_causality(
        centered_leaky_ma,
        times,
        features,
        perturbation_scale=1.0,
        tolerance=1e-10,
        feature_names=("f0", "f1"),
        per_feature=True,
    )
    assert not bool(leaky_res.passed)
    assert int(leaky_res.violation_count) == num_steps - 1
    assert int(leaky_res.max_lookahead_ns) == step_ns
    assert int(leaky_res.first_violation_index) == 0
    assert float(leaky_res.max_future_sensitivity) > 0.0
    # Only feature 0 was used in the leaky average; feature 1 had zero sensitivity.
    np.testing.assert_array_equal(
        np.asarray(leaky_res.feature_violation_mask), np.array([True, False])
    )

    # Future-difference leak (x[t+2] - x[t+1]) defeats naive constant-shift perturbations.
    def future_diff_leaky(t: Array, x: Array) -> Array:
        del t
        padded = jnp.pad(x[:, 1], (0, 2), mode="edge")
        return padded[2:] - padded[1:-1]

    diff_res = audit_estimator_causality(
        future_diff_leaky, times, features, perturbation_scale=1.0, tolerance=1e-10
    )
    assert not bool(diff_res.passed)
    assert int(diff_res.max_lookahead_ns) == 2 * step_ns
    assert int(diff_res.first_violation_index) == 0

    # Global-mean leak looks all the way to the end of the series.
    def global_mean_leaky(t: Array, x: Array) -> Array:
        del t
        return jnp.broadcast_to(jnp.mean(x[:, 0]), (x.shape[0],))

    global_res = audit_estimator_causality(
        global_mean_leaky, times, features, perturbation_scale=1.0, tolerance=1e-10
    )
    assert not bool(global_res.passed)
    assert int(global_res.violation_count) == num_steps - 1
    assert int(global_res.max_lookahead_ns) == (num_steps - 1) * step_ns

    # Non-callable estimator rejected by @checked.
    with pytest.raises(TypeError):
        audit_estimator_causality(
            "not-a-callable",  # ty: ignore[invalid-argument-type]
            times,
            features,
        )


def test_cpcv_mean_sum_metrics_absolute_loss_and_masked_rows() -> None:
    rng = np.random.default_rng(55)
    num_obs = 48
    plan = CPCVPlan(n_groups=4, n_test_groups=1, embargo_bars=1)
    row_valid = np.ones((num_obs,), dtype=np.bool_)
    row_valid[5] = False
    row_valid[30] = False
    prepared = prepare_cpcv_from_indices(
        num_obs, plan, label_horizon=2, step_ns=1, row_valid=row_valid
    )
    assert bool(jnp.all(prepared.train_test_disjoint))
    assert bool(jnp.all(prepared.label_overlap_removed))
    assert not bool(jnp.any(prepared.train_mask[:, 5]))
    assert not bool(jnp.any(prepared.test_mask[:, 5]))

    mat = rng.normal(0.001, 0.01, size=(num_obs, 3))
    res_mean = evaluate_cpcv(prepared, mat, metric="mean")
    res_sum = evaluate_cpcv(prepared, mat, metric="sum")
    assert bool(jnp.all(res_mean.split_valid))
    assert bool(jnp.all(res_sum.split_valid))
    np.testing.assert_allclose(
        np.asarray(res_mean.is_scores) * np.asarray(prepared.train_counts)[:, None],
        np.asarray(res_sum.is_scores),
        rtol=1e-12,
    )

    feats = jnp.asarray(rng.normal(size=(num_obs, 2)), dtype=jnp.float64)
    labels = jnp.asarray(rng.normal(size=(num_obs,)), dtype=jnp.float64)
    res_abs = evaluate_cpcv(
        prepared,
        _MeanFoldEstimator(),
        features=feats,
        labels=labels,
        loss="absolute",
    )
    assert res_abs.metric == "absolute"
    assert bool(jnp.all(res_abs.split_valid))
    assert bool(jnp.all(res_abs.oos_scores >= 0.0))


@pytest.mark.strict_jax
def test_validation_preserves_float32_under_strict_jax() -> None:
    rng = np.random.default_rng(88)
    mat32 = jnp.asarray(rng.normal(0.0, 0.01, size=(80, 4)), dtype=jnp.float32)
    plan = CPCVPlan(n_groups=4, n_test_groups=2)
    prepared = prepare_cpcv_from_indices(80, plan)
    cpcv_res = evaluate_cpcv(prepared, mat32, metric="sharpe")
    assert cpcv_res.is_scores.dtype == jnp.float32
    assert cpcv_res.oos_scores.dtype == jnp.float32

    pbo_res = probability_of_backtest_overfitting(cpcv_res.is_scores, cpcv_res.oos_scores)
    assert pbo_res.pbo.dtype == jnp.float32
    assert bool(pbo_res.valid)

    dsr_res = deflated_sharpe_ratio(mat32[:, 0], num_trials=4, autocorrelation_lags=2)
    assert dsr_res.dsr.dtype == jnp.float32
    assert bool(dsr_res.valid)

    rc_res = white_reality_check(mat32, key=jr.key(10), num_bootstrap=64)
    spa_res = hansen_spa_test(mat32, key=jr.key(10), num_bootstrap=64)
    mcs_res = model_confidence_set(jnp.abs(mat32), key=jr.key(10), num_bootstrap=64)
    assert rc_res.p_value.dtype == jnp.float32
    assert spa_res.p_consistent.dtype == jnp.float32
    assert mcs_res.mcs_pvalues.dtype == jnp.float32


# ---------------------------------------------------------------------------
# 6. Targeted Regression Tests (Midranks, Exact SSD, CPCV, DSR, Causal Clock)
# ---------------------------------------------------------------------------


def test_pbo_exact_step_function_ssd_left_tail_and_loss_orientation_nan() -> None:
    # Split 0: all_oos=[0.0, 4.0], IS picks trial 1 (4.0).
    # Split 1: all_oos=[6.0, 10.0], IS picks trial 0 (6.0).
    # Winner OOS = {4, 6} (mean 5), All OOS = {0, 4, 6, 10} (mean 5).
    # FSD fails at z=6 (F_all=0.75 < F_opt=1.0 -> fsd_min = -0.25),
    # while exact step-function SSD holds: I(0)=0, I(4)=+1, I(6)=+1, I(10)=0 -> ssd_min == 0.0.
    is_scores = jnp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float64)
    oos_scores = jnp.asarray([[0.0, 4.0], [6.0, 10.0]], dtype=jnp.float64)
    res_ssd_ok = probability_of_backtest_overfitting(
        is_scores, oos_scores, higher_is_better=True
    )
    assert bool(res_ssd_ok.valid)
    np.testing.assert_allclose(
        float(res_ssd_ok.first_order_dominance_min_gap), -0.25, atol=1e-12
    )
    np.testing.assert_allclose(
        float(res_ssd_ok.second_order_dominance_min_gap), 0.0, atol=1e-12
    )
    np.testing.assert_allclose(float(res_ssd_ok.probability_oos_loss), 0.0, atol=1e-12)

    # Reverse winner selection -> winner = {0, 10} (mean-preserving spread of all):
    # I(0)=0, I(4)=-1.0, I(6)=-1.0, I(10)=0 -> exact ssd_min == -1.0.
    res_ssd_fail = probability_of_backtest_overfitting(
        -is_scores, oos_scores, higher_is_better=True
    )
    np.testing.assert_allclose(
        float(res_ssd_fail.second_order_dominance_min_gap), -1.0, atol=1e-12
    )

    # higher_is_better=False (e.g., positive losses): probability_oos_loss must be NaN, not 1.0.
    pos_losses_is = jnp.asarray([[0.2, 0.5, 0.9], [0.8, 0.1, 0.4]], dtype=jnp.float64)
    pos_losses_oos = jnp.asarray([[0.3, 0.6, 1.0], [0.9, 0.2, 0.5]], dtype=jnp.float64)
    res_loss = probability_of_backtest_overfitting(
        pos_losses_is, pos_losses_oos, higher_is_better=False
    )
    assert bool(res_loss.valid)
    assert math.isnan(float(res_loss.probability_oos_loss))

    # O(M log M) midranks match exact pairwise midrank slope on heavy ties.
    tied_is = jnp.asarray(
        [[1.0, 2.0, 2.0, 2.0, 5.0], [3.0, 3.0, 1.0, 4.0, 4.0]], dtype=jnp.float64
    )
    tied_oos = jnp.asarray(
        [[0.5, 1.5, 1.5, 3.0, 3.0], [2.0, 1.0, 1.0, 5.0, 5.0]], dtype=jnp.float64
    )
    res_tied = probability_of_backtest_overfitting(tied_is, tied_oos)
    slopes_ref = []
    for s in range(2):
        x = np.asarray(tied_is[s])
        y = np.asarray(tied_oos[s])
        rx = (
            np.sum(x[None, :] < x[:, None], axis=1)
            + 0.5 * (np.sum(x[None, :] == x[:, None], axis=1) + 1.0)
        ) / 6.0
        ry = (
            np.sum(y[None, :] < y[:, None], axis=1)
            + 0.5 * (np.sum(y[None, :] == y[:, None], axis=1) + 1.0)
        ) / 6.0
        rx_c = rx - rx.mean()
        ry_c = ry - ry.mean()
        slopes_ref.append(float(np.sum(rx_c * ry_c) / np.sum(rx_c * rx_c)))
    np.testing.assert_allclose(
        float(res_tied.rank_degradation_slope), float(np.mean(slopes_ref)), atol=1e-12
    )


def test_cpcv_multi_group_embargo_not_eaten_by_purge_and_invalid_split_guards() -> None:
    # 4 groups of 4 bars each (indices 0..15). Test split (0, 2) has test groups [0..3] and [8..11].
    # Give bar 4 (immediately after group 0) a long label reaching into group 2 (end=9),
    # so bar 4 is purged by group 2. With embargo_bars=2, the 2 surviving unpurged bars
    # after group 0 (bars 5 and 6) must BOTH be embargoed, leaving bar 7 in train!
    obs_times = np.arange(16, dtype=np.int64)
    end_times = obs_times + 1
    end_times[4] = 9  # Overlaps test group 2 ([8, 12))
    plan = CPCVPlan(n_groups=4, n_test_groups=2, embargo_bars=2)
    prepared = prepare_cpcv(obs_times, end_times, plan)

    split_02_idx = prepared.test_group_combinations.index((0, 2))
    split_02 = prepared.split(split_02_idx)
    assert bool(split_02.purged_mask[4])
    assert bool(split_02.embargoed_mask[5])
    assert bool(split_02.embargoed_mask[6])
    assert bool(split_02.train_mask[7])
    # Disjoint complete partition of all observations.
    partition = (
        np.asarray(split_02.train_mask, dtype=np.int32)
        + np.asarray(split_02.test_mask, dtype=np.int32)
        + np.asarray(split_02.purged_mask, dtype=np.int32)
        + np.asarray(split_02.embargoed_mask, dtype=np.int32)
    )
    np.testing.assert_array_equal(partition, np.ones((16,), dtype=np.int32))

    # Invalid-split guard during path reconstruction (both matrix and estimator modes).
    # With uniform 1-bar labels and embargo_bars=2 on 16 bars (4 groups of 4),
    # split (0, 2) has 2 non-adjacent test groups -> 4 embargoed bars -> 4 train rows (< 6),
    # while all other 5 splits have >= 6 train rows. Path 2 avoids split (0, 2) entirely.
    uniform_end = obs_times + 1
    strict_plan = CPCVPlan(
        n_groups=4, n_test_groups=2, embargo_bars=2, minimum_training_rows=6
    )
    prepared_strict = prepare_cpcv(obs_times, uniform_end, strict_plan)
    assert not bool(prepared_strict.split_valid[split_02_idx])
    rng = np.random.default_rng(123)
    returns = rng.normal(0.001, 0.01, size=(16, 3))
    mat_res = evaluate_cpcv(prepared_strict, returns, metric="mean")
    assert not bool(mat_res.split_valid[split_02_idx])
    path_split_map = np.asarray(prepared_strict.path_split_map)
    split_valid_np = np.asarray(mat_res.split_valid)
    assert bool(jnp.any(mat_res.path_valid)) and not bool(jnp.all(mat_res.path_valid))
    for p in range(prepared_strict.num_paths):
        expected_valid = all(bool(split_valid_np[s]) for s in path_split_map[p].tolist())
        assert bool(mat_res.path_valid[p]) == expected_valid
        assert math.isnan(float(mat_res.path_scores[p])) == (not expected_valid)

    # Estimator mode: invalid split also masks reconstructed paths and path scores to NaN.
    feats = jnp.asarray(rng.normal(size=(16, 2)), dtype=jnp.float64)
    labels = jnp.asarray(rng.normal(size=(16,)), dtype=jnp.float64)
    est_res = evaluate_cpcv(
        prepared_strict, _MeanFoldEstimator(), features=feats, labels=labels
    )
    est_split_valid = np.asarray(est_res.split_valid)
    assert bool(jnp.any(est_res.path_valid)) and not bool(jnp.all(est_res.path_valid))
    for p in range(prepared_strict.num_paths):
        expected_valid = all(bool(est_split_valid[s]) for s in path_split_map[p].tolist())
        assert bool(est_res.path_valid[p]) == expected_valid
        assert math.isnan(float(est_res.path_scores[p])) == (not expected_valid)


def test_dsr_valid_column_cs_variance_clamped_mintrl_and_fft_hac_parity() -> None:
    rng = np.random.default_rng(321)
    valid_panel = rng.normal(0.001, 0.01, size=(200, 4))
    const_col = np.full((200, 1), 0.005, dtype=np.float64)
    nan_col = rng.normal(0.0, 0.01, size=(200, 1))
    nan_col[10, 0] = np.nan
    mixed_panel = np.hstack([valid_panel, const_col, nan_col])

    res_clean = deflated_sharpe_ratio(valid_panel, num_trials=6)
    res_mixed = deflated_sharpe_ratio(mixed_panel)
    assert np.array_equal(
        np.asarray(res_mixed.valid), np.array([True, True, True, True, False, False])
    )
    # Valid columns' cross_sectional_variance matches clean panel exactly (no contamination).
    np.testing.assert_allclose(
        np.asarray(res_mixed.cross_sectional_variance[:4]),
        np.asarray(res_clean.cross_sectional_variance),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(res_mixed.dsr[:4]), np.asarray(res_clean.dsr), rtol=1e-12, atol=1e-12
    )

    # Panel with fewer than 2 valid columns fails closed on all entries.
    one_valid_panel = np.hstack([valid_panel[:, :1], const_col])
    res_fail = deflated_sharpe_ratio(one_valid_panel)
    assert not bool(jnp.any(res_fail.valid))
    assert bool(jnp.all(jnp.isnan(res_fail.cross_sectional_variance)))
    assert bool(jnp.all(jnp.isnan(res_fail.dsr)))

    # Target confidence < 0.5 clamps z_alpha to 0 -> MinTRL == 1.0 when SR > SR0.
    pos_series = rng.normal(0.004, 0.01, size=(200,))
    res_low_conf = deflated_sharpe_ratio(
        pos_series, num_trials=1, benchmark_sharpe=0.0, target_confidence=0.25
    )
    assert bool(res_low_conf.valid)
    np.testing.assert_allclose(
        float(res_low_conf.min_track_record_length), 1.0, atol=1e-12
    )

    # Vectorized FFT Lo HAC multiplier matches direct Bartlett lag-loop reference (1D & 2D).
    lags = 8
    centered_2d = valid_panel - np.mean(valid_panel, axis=0, keepdims=True)
    m2_2d = np.mean(centered_2d**2, axis=0)
    accum_ref = np.zeros_like(m2_2d)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        acov = (
            np.sum(centered_2d[lag:] * centered_2d[:-lag], axis=0) / centered_2d.shape[0]
        )
        accum_ref += w * (acov / m2_2d)
    eta_ref = 1.0 + 2.0 * accum_ref
    res_hac_2d = deflated_sharpe_ratio(valid_panel, autocorrelation_lags=lags)
    np.testing.assert_allclose(
        np.asarray(res_hac_2d.autocorrelation_multiplier), eta_ref, rtol=1e-12, atol=1e-12
    )
    res_hac_1d = deflated_sharpe_ratio(valid_panel[:, 0], autocorrelation_lags=lags)
    np.testing.assert_allclose(
        float(res_hac_1d.autocorrelation_multiplier),
        float(eta_ref[0]),
        rtol=1e-12,
        atol=1e-12,
    )


def test_audit_causal_clock_trace_catches_non_chronological_across_invalid_rows() -> None:
    decision = jnp.asarray([100, 999, 50, 200], dtype=jnp.int64)
    avail = jnp.asarray([90, 999, 40, 190], dtype=jnp.int64)
    row_valid = jnp.asarray([True, False, True, True], dtype=jnp.bool_)
    res_bad = audit_causal_clock_trace(decision, avail, row_valid=row_valid)
    assert bool(res_bad.passed)
    assert not bool(res_bad.chronological)

    decision_ok = jnp.asarray([999, 100, 50, 200], dtype=jnp.int64)
    avail_ok = jnp.asarray([999, 90, 40, 190], dtype=jnp.int64)
    valid_ok = jnp.asarray([False, True, False, True], dtype=jnp.bool_)
    res_ok = audit_causal_clock_trace(decision_ok, avail_ok, row_valid=valid_ok)
    assert bool(res_ok.passed)
    assert bool(res_ok.chronological)
