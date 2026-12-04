#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import importlib

from phydrax import config as pxconfig


pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax.finance.risk as finance_risk
from phydrax._numerics import solve_weighted_least_squares
from phydrax._strict import StrictModule
from phydrax.finance.econometrics import (
    AbstractWalkForwardEstimator,
    BacktestDecisions,
    compare_forecasts,
    CrossSectionalRankTransform,
    evaluate_index_walk_forward,
    evaluate_nested_backtest,
    evaluate_walk_forward,
    ForecastComparisonDefinition,
    IndexWalkForwardPlan,
    IrregularSSMForecastAdapter,
    nested_backtest_splits,
    NestedBacktestDecisions,
    NestedBacktestPlan,
    prepare_walk_forward,
    PreparedFeatureLabelDataset,
    StreamingSignatureEncoder,
    validate_no_lookahead,
    walk_forward_splits,
    WalkForwardDefinition,
    WalkForwardFoldFit,
)
from phydrax.finance.execution import (
    diagnose_hawkes_stability,
    hawkes_intensity_path,
    HawkesOrderFlowModel,
)
from phydrax.stochastic import (
    evaluate_hawkes_likelihood,
    evaluate_marked_hawkes_likelihood,
    evaluate_sum_of_exponentials_hawkes_likelihood,
    ExponentialHawkesProcess,
    HAWKES_SUCCESS,
    HAWKES_UNSTABLE,
    MarkedHawkesProcess,
    PointProcessObservation,
    prepare_hawkes_likelihood,
    simulate_hawkes,
    simulate_sum_of_exponentials_hawkes,
    SumOfExponentialsHawkesProcess,
)


def _bruteforce_multi_kernel_hawkes(
    times: np.ndarray,
    channels: np.ndarray,
    valid: np.ndarray,
    start_time: float,
    end_time: float,
    baseline: np.ndarray,
    excitation: np.ndarray,
    decay: np.ndarray,
    tie_policy: str,
    mark_scales: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Independent O(N^2 * K) NumPy reference for multi-kernel/marked Hawkes likelihood."""
    active_idx = np.flatnonzero(valid)
    t_act = times[active_idx]
    c_act = channels[active_idx]
    n_act = t_act.shape[0]
    n_ch = baseline.shape[0]
    scales = (
        np.ones((n_act, excitation.shape[0], n_ch), dtype=np.float64)
        if mark_scales is None
        else np.broadcast_to(mark_scales[active_idx], (n_act, excitation.shape[0], n_ch))
    )
    event_intensities = np.zeros((n_act,), dtype=np.float64)
    for n in range(n_act):
        lam = baseline.copy()
        for m in range(n):
            dt = t_act[n] - t_act[m]
            if tie_policy == "simultaneous" and dt <= 0.0:
                continue
            src = c_act[m]
            lam += np.sum(
                scales[m] * excitation[:, :, src] * np.exp(-decay[:, :, src] * dt),
                axis=0,
            )
        event_intensities[n] = lam[c_act[n]]

    compensator = float(np.sum(baseline) * (end_time - start_time))
    for n in range(n_act):
        rem = end_time - t_act[n]
        src = c_act[n]
        compensator += float(
            np.sum(
                scales[n]
                * (excitation[:, :, src] / decay[:, :, src])
                * (1.0 - np.exp(-decay[:, :, src] * rem))
            )
        )
    log_likelihood = float(np.sum(np.log(event_intensities)) - compensator)
    return event_intensities, compensator, log_likelihood


def _bruteforce_intensity_path(
    event_times: np.ndarray,
    event_channels: np.ndarray,
    query_times: np.ndarray,
    baseline: np.ndarray,
    excitation: np.ndarray,
    decay: np.ndarray,
    side: str,
) -> np.ndarray:
    """Independent O(Q * N * K) NumPy reference for causal Hawkes query intensities."""
    out = np.zeros((query_times.shape[0], baseline.shape[0]), dtype=np.float64)
    for q_idx, q_time in enumerate(query_times):
        lam = baseline.copy()
        for e_time, src in zip(event_times, event_channels, strict=True):
            dt = q_time - e_time
            include = dt > 0.0 if side == "left" else dt >= 0.0
            if include:
                lam += np.sum(
                    excitation[:, :, src] * np.exp(-decay[:, :, src] * dt),
                    axis=0,
                )
        out[q_idx] = lam
    return out


class _PowerMarkImpact(StrictModule):
    scale: Array
    exponent: Array

    def __call__(self, mark: Array) -> Array:
        return (1.0 + self.scale * mark) ** self.exponent


class _PlainRidgeEstimator(StrictModule):
    ridge: float = eqx.field(static=True)

    def __call__(self, features: Array, labels: Array, train_mask: Array) -> Array:
        design = jnp.concatenate(
            (jnp.ones((features.shape[0], 1), dtype=features.dtype), features),
            axis=-1,
        )
        fit = solve_weighted_least_squares(
            design,
            labels,
            mask=train_mask,
            ridge=self.ridge,
            min_samples=features.shape[1] + 2,
            max_features=features.shape[1] + 1,
        )
        return design @ fit.raw_coefficients


class _StructuredLinearEstimator(AbstractWalkForwardEstimator):
    feature_scale: Array
    ridge: float = eqx.field(static=True)
    estimator_id: str = eqx.field(static=True)

    def __call__(
        self,
        features: Array,
        labels: Array,
        train_mask: Array,
        /,
    ) -> WalkForwardFoldFit:
        scaled = features * self.feature_scale[None, :]
        design = jnp.concatenate(
            (jnp.ones((scaled.shape[0], 1), dtype=scaled.dtype), scaled),
            axis=-1,
        )
        fit = solve_weighted_least_squares(
            design,
            labels,
            mask=train_mask,
            ridge=self.ridge,
            min_samples=scaled.shape[1] + 2,
            max_features=scaled.shape[1] + 1,
        )
        params = fit.raw_coefficients
        return WalkForwardFoldFit(
            predictions=design @ params,
            coefficients=params[1:] * self.feature_scale,
            intercept=params[0],
            rank=fit.rank,
            condition_number=fit.condition_number,
            numerical_status=fit.status,
        )


class _LabelEchoProbingEstimator(StrictModule):
    """Adversarial estimator attempting to copy labels directly to test leakage isolation."""

    def __call__(self, features: Array, labels: Array, train_mask: Array) -> Array:
        del features, train_mask
        return labels


class _NonCallableStrictModule(StrictModule):
    value: Array


def test_sum_of_exponentials_k1_matches_exponential_hawkes_to_machine_precision() -> None:
    baseline = jnp.asarray([0.6, 0.9], dtype=jnp.float64)
    excitation = jnp.asarray([[0.35, 0.12], [0.08, 0.28]], dtype=jnp.float64)
    decay = jnp.asarray([[1.4, 1.1], [0.9, 1.3]], dtype=jnp.float64)

    exp_proc = ExponentialHawkesProcess(baseline, excitation, decay)
    sum_proc = SumOfExponentialsHawkesProcess(
        baseline, excitation[None, :, :], decay[None, :, :]
    )

    np.testing.assert_allclose(
        sum_proc.branching_matrix, exp_proc.branching_matrix, rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        sum_proc.spectral_radius, exp_proc.spectral_radius, rtol=1e-14, atol=1e-14
    )
    assert bool(sum_proc.stable) == bool(exp_proc.stable)
    assert sum_proc.kernel_count == 1

    obs = PointProcessObservation(
        jnp.asarray([0.3, 0.7, 0.7, 1.5, 2.2, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0, 1, 0, 1, 0, 0, 0], dtype=jnp.int32),
        jnp.asarray([True, True, True, True, True, False, False], dtype=jnp.bool_),
        start_time=0.0,
        end_time=3.0,
        channel_count=2,
    )
    for policy in ("simultaneous", "ordered"):
        exp_plan = prepare_hawkes_likelihood(obs, exp_proc, tie_policy=policy)
        sum_plan = prepare_hawkes_likelihood(obs, sum_proc, tie_policy=policy)
        exp_res = evaluate_hawkes_likelihood(obs, exp_proc, plan=exp_plan)
        sum_res = evaluate_sum_of_exponentials_hawkes_likelihood(
            obs, sum_proc, plan=sum_plan
        )
        np.testing.assert_allclose(
            sum_res.log_likelihood, exp_res.log_likelihood, rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(
            sum_res.compensator, exp_res.compensator, rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(
            sum_res.event_intensity, exp_res.event_intensity, rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(
            sum_res.channel_intensity, exp_res.channel_intensity, rtol=1e-14, atol=1e-14
        )
        assert int(sum_res.status) == int(exp_res.status) == HAWKES_SUCCESS
        assert int(sum_res.tied_event_count) == int(exp_res.tied_event_count) == 1

    exp_sim = simulate_hawkes(
        exp_proc,
        jr.key(101),
        start_time=0.0,
        end_time=4.0,
        capacity=24,
        max_proposals=256,
    )
    sum_sim = simulate_sum_of_exponentials_hawkes(
        sum_proc,
        jr.key(101),
        start_time=0.0,
        end_time=4.0,
        capacity=24,
        max_proposals=256,
    )
    np.testing.assert_allclose(
        sum_sim.observation.times, exp_sim.observation.times, rtol=1e-14, atol=1e-14
    )
    np.testing.assert_array_equal(
        sum_sim.observation.channels, exp_sim.observation.channels
    )
    np.testing.assert_array_equal(sum_sim.observation.valid, exp_sim.observation.valid)
    assert int(sum_sim.generated_event_count) == int(exp_sim.generated_event_count)
    assert int(sum_sim.proposal_count) == int(exp_sim.proposal_count)


def test_sum_of_exponentials_k3_likelihood_matches_bruteforce_oracle_and_stability() -> (
    None
):
    baseline = np.asarray([0.5, 0.8], dtype=np.float64)
    # Three timescales approximating multi-scale power-law memory.
    excitation = np.asarray(
        [
            [[0.90, 0.25], [0.20, 0.75]],
            [[0.22, 0.08], [0.07, 0.20]],
            [[0.04, 0.02], [0.015, 0.035]],
        ],
        dtype=np.float64,
    )
    decay_scales = np.asarray([6.0, 1.4, 0.3], dtype=np.float64)
    decay_full = np.broadcast_to(decay_scales[:, None, None], (3, 2, 2))
    process = SumOfExponentialsHawkesProcess(baseline, excitation, decay_scales)

    expected_branching = np.sum(excitation / decay_full, axis=0)
    expected_radius = float(np.max(np.abs(np.linalg.eigvals(expected_branching))))
    np.testing.assert_allclose(
        process.branching_matrix, expected_branching, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(process.spectral_radius, expected_radius, rtol=1e-13)
    assert bool(process.stable)

    times = np.asarray([0.2, 0.45, 0.45, 1.1, 2.0, 2.6, 0.0, 0.0], dtype=np.float64)
    channels = np.asarray([0, 1, 0, 0, 1, 1, 0, 0], dtype=np.int32)
    valid = np.asarray([True, True, True, True, True, True, False, False], dtype=np.bool_)
    obs = PointProcessObservation(
        times, channels, valid, start_time=0.0, end_time=3.5, channel_count=2
    )

    for policy in ("simultaneous", "ordered"):
        plan = prepare_hawkes_likelihood(obs, process, tie_policy=policy)
        result = evaluate_sum_of_exponentials_hawkes_likelihood(obs, process, plan=plan)
        ref_int, ref_comp, ref_ll = _bruteforce_multi_kernel_hawkes(
            times, channels, valid, 0.0, 3.5, baseline, excitation, decay_full, policy
        )
        assert bool(result.successful)
        np.testing.assert_allclose(
            result.event_intensity[:6], ref_int, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(result.compensator, ref_comp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.log_likelihood, ref_ll, rtol=1e-12, atol=1e-12)

    # Fault-adequate stability check: each single kernel has rho < 0.5, but sum has rho > 1.
    unstable_exc = np.asarray(
        [
            [[0.45, 0.0], [0.0, 0.45]],
            [[0.45, 0.0], [0.0, 0.45]],
            [[0.30, 0.0], [0.0, 0.30]],
        ],
        dtype=np.float64,
    )
    unstable = SumOfExponentialsHawkesProcess(
        baseline, unstable_exc, np.asarray([1.0, 1.0, 1.0], dtype=np.float64)
    )
    assert not bool(unstable.stable)
    np.testing.assert_allclose(unstable.spectral_radius, 1.2, rtol=1e-12)
    unstable_res = evaluate_sum_of_exponentials_hawkes_likelihood(obs, unstable)
    assert int(unstable_res.status) == HAWKES_UNSTABLE
    assert not bool(unstable_res.successful)

    # Reverse-mode autodiff matches finite differences.
    def ll_fn(exc: Array) -> Array:
        proc = SumOfExponentialsHawkesProcess(baseline, exc, decay_scales)
        return evaluate_sum_of_exponentials_hawkes_likelihood(obs, proc).log_likelihood

    grad_ad = jax.grad(ll_fn)(jnp.asarray(excitation))
    eps = 1.0e-6
    pert = np.zeros_like(excitation)
    pert[1, 0, 1] = eps
    fd = float(
        (ll_fn(jnp.asarray(excitation + pert)) - ll_fn(jnp.asarray(excitation - pert)))
        / (2.0 * eps)
    )
    np.testing.assert_allclose(float(grad_ad[1, 0, 1]), fd, rtol=1e-6, atol=1e-8)


def test_sum_of_exponentials_k3_ogata_simulation_prefix_overflow_and_stability() -> None:
    process = SumOfExponentialsHawkesProcess(
        jnp.asarray([1.2, 0.9], dtype=jnp.float64),
        jnp.asarray(
            [
                [[0.6, 0.15], [0.1, 0.5]],
                [[0.15, 0.05], [0.04, 0.12]],
                [[0.03, 0.01], [0.01, 0.02]],
            ],
            dtype=jnp.float64,
        ),
        jnp.asarray([5.0, 1.2, 0.25], dtype=jnp.float64),
    )
    assert bool(process.stable)

    small = simulate_sum_of_exponentials_hawkes(
        process, jr.key(7), start_time=0.0, end_time=5.0, capacity=4, max_proposals=512
    )
    large = simulate_sum_of_exponentials_hawkes(
        process, jr.key(7), start_time=0.0, end_time=5.0, capacity=64, max_proposals=512
    )
    assert bool(large.successful)
    stored = int(small.stored_event_count)
    assert stored > 0
    np.testing.assert_allclose(
        small.observation.times[:stored],
        large.observation.times[:stored],
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_array_equal(
        small.observation.channels[:stored],
        large.observation.channels[:stored],
    )
    assert bool(small.overflow) == (int(small.generated_event_count) > 4)

    exhausted = simulate_sum_of_exponentials_hawkes(
        process, jr.key(8), start_time=0.0, end_time=50.0, capacity=16, max_proposals=1
    )
    assert bool(exhausted.proposal_exhausted)
    assert not bool(exhausted.successful)

    unstable = SumOfExponentialsHawkesProcess(
        jnp.asarray([0.5], dtype=jnp.float64),
        jnp.asarray([[[0.7]], [[0.5]]], dtype=jnp.float64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
    )
    with pytest.raises(RuntimeError, match="spectral radius"):
        simulate_sum_of_exponentials_hawkes(
            unstable,
            jr.key(9),
            start_time=0.0,
            end_time=2.0,
            capacity=8,
            require_stable=True,
        )


def test_marked_hawkes_likelihood_matches_bruteforce_oracle_and_tracks_stability() -> (
    None
):
    baseline = np.asarray([0.4, 0.7], dtype=np.float64)
    excitation = np.asarray(
        [
            [[0.30, 0.10], [0.08, 0.25]],
            [[0.09, 0.04], [0.03, 0.08]],
        ],
        dtype=np.float64,
    )
    decay_scales = np.asarray([2.0, 0.5], dtype=np.float64)
    decay_full = np.broadcast_to(decay_scales[:, None, None], (2, 2, 2))
    base = SumOfExponentialsHawkesProcess(baseline, excitation, decay_scales)

    impact = _PowerMarkImpact(
        scale=jnp.asarray(0.5, dtype=jnp.float64),
        exponent=jnp.asarray(0.75, dtype=jnp.float64),
    )
    marked = MarkedHawkesProcess(base, impact, expected_mark_impact=1.2)
    np.testing.assert_allclose(
        marked.branching_matrix, base.branching_matrix * 1.2, rtol=1e-13, atol=1e-13
    )

    times = np.asarray([0.25, 0.8, 0.8, 1.6, 2.3, 0.0, 0.0], dtype=np.float64)
    channels = np.asarray([0, 1, 0, 1, 0, 0, 0], dtype=np.int32)
    valid = np.asarray([True, True, True, True, True, False, False], dtype=np.bool_)
    marks = np.asarray([1.0, 3.0, 0.5, 2.5, 4.0, 0.0, 0.0], dtype=np.float64)
    obs = PointProcessObservation(
        times, channels, valid, start_time=0.0, end_time=3.0, channel_count=2
    )
    ref_scales = ((1.0 + 0.5 * marks) ** 0.75)[:, None, None]

    for policy in ("simultaneous", "ordered"):
        plan = prepare_hawkes_likelihood(obs, marked, tie_policy=policy)
        res = evaluate_marked_hawkes_likelihood(obs, marked, marks, plan=plan)
        ref_int, ref_comp, ref_ll = _bruteforce_multi_kernel_hawkes(
            times,
            channels,
            valid,
            0.0,
            3.0,
            baseline,
            excitation,
            decay_full,
            policy,
            mark_scales=ref_scales,
        )
        assert bool(res.successful)
        np.testing.assert_allclose(
            res.event_intensity[:5], ref_int, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(res.compensator, ref_comp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res.log_likelihood, ref_ll, rtol=1e-12, atol=1e-12)

    # Unit mark impact phi(m) == 1 matches unmarked sum-of-exponentials identically.
    unit_marked = MarkedHawkesProcess(base, lambda m: jnp.ones_like(m))
    unmarked_res = evaluate_sum_of_exponentials_hawkes_likelihood(obs, base)
    unit_res = evaluate_marked_hawkes_likelihood(obs, unit_marked, marks)
    np.testing.assert_allclose(
        unit_res.log_likelihood, unmarked_res.log_likelihood, rtol=1e-14, atol=1e-14
    )

    # Target-channel vector mark scaling with vector marks matches brute-force oracle.
    vec_marks = np.asarray(
        [
            [1.0, 0.5],
            [2.0, 1.5],
            [0.5, 0.2],
            [1.2, 0.8],
            [3.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    vec_marked = MarkedHawkesProcess(
        base, lambda m: jnp.asarray([1.0 + 0.4 * m[0], 1.0 + 0.6 * m[1]])
    )
    vec_res = evaluate_marked_hawkes_likelihood(obs, vec_marked, vec_marks)
    vec_ref_scales = np.stack(
        (1.0 + 0.4 * vec_marks[:, 0], 1.0 + 0.6 * vec_marks[:, 1]), axis=-1
    )[:, None, :]
    _, vec_ref_comp, vec_ref_ll = _bruteforce_multi_kernel_hawkes(
        times,
        channels,
        valid,
        0.0,
        3.0,
        baseline,
        excitation,
        decay_full,
        "simultaneous",
        mark_scales=vec_ref_scales,
    )
    np.testing.assert_allclose(vec_res.compensator, vec_ref_comp, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vec_res.log_likelihood, vec_ref_ll, rtol=1e-12, atol=1e-12)

    # Gradient w.r.t. StrictModule mark-impact exponent matches finite difference.
    def marked_ll(exp_val: Array) -> Array:
        proc = MarkedHawkesProcess(
            base,
            _PowerMarkImpact(scale=jnp.asarray(0.5, dtype=jnp.float64), exponent=exp_val),
        )
        return evaluate_marked_hawkes_likelihood(obs, proc, marks).log_likelihood

    grad_exp = float(jax.grad(marked_ll)(jnp.asarray(0.75, dtype=jnp.float64)))
    eps = 1.0e-6
    fd_exp = float(
        (
            marked_ll(jnp.asarray(0.75 + eps, dtype=jnp.float64))
            - marked_ll(jnp.asarray(0.75 - eps, dtype=jnp.float64))
        )
        / (2.0 * eps)
    )
    np.testing.assert_allclose(grad_exp, fd_exp, rtol=1e-6, atol=1e-8)

    # Expected mark scaling pushing rho >= 1 reports HAWKES_UNSTABLE even when base is stable.
    assert bool(base.stable)
    unstable_marked = MarkedHawkesProcess(base, impact, expected_mark_impact=5.0)
    assert not bool(unstable_marked.stable)
    unstable_res = evaluate_marked_hawkes_likelihood(obs, unstable_marked, marks)
    assert int(unstable_res.status) == HAWKES_UNSTABLE

    # Negative mark scaling fails closed.
    bad_marked = MarkedHawkesProcess(base, lambda m: -m)
    with pytest.raises(RuntimeError, match="nonnegative"):
        evaluate_marked_hawkes_likelihood(obs, bad_marked, marks)


def test_hawkes_order_flow_composes_stochastic_process_and_jit_intensity_path() -> None:
    baseline = np.asarray([0.8, 1.1], dtype=np.float64)
    exc_single = np.asarray([[0.25, 0.12], [0.09, 0.30]], dtype=np.float64)
    decay_single = np.asarray([1.5, 1.2], dtype=np.float64)
    single_model = HawkesOrderFlowModel(
        baseline, exc_single, decay_single, model_id="single-flow"
    )
    assert isinstance(single_model.process, ExponentialHawkesProcess)
    np.testing.assert_allclose(
        single_model.branching_matrix,
        exc_single / decay_single[:, None],
        rtol=1e-14,
        atol=1e-14,
    )
    stab = jax.jit(diagnose_hawkes_stability)(single_model)
    assert bool(stab.stable)
    np.testing.assert_allclose(
        stab.spectral_radius, single_model.process.spectral_radius, rtol=1e-14
    )

    # Multi-timescale K=3 model via from_process and direct constructor.
    exc_multi = np.asarray(
        [
            [[0.70, 0.20], [0.15, 0.65]],
            [[0.18, 0.06], [0.05, 0.16]],
            [[0.03, 0.01], [0.01, 0.025]],
        ],
        dtype=np.float64,
    )
    decay_multi = np.asarray([5.0, 1.2, 0.25], dtype=np.float64)
    decay_multi_full = np.broadcast_to(decay_multi[:, None, None], (3, 2, 2))
    multi_proc = SumOfExponentialsHawkesProcess(baseline, exc_multi, decay_multi)
    multi_model = HawkesOrderFlowModel.from_process(multi_proc, model_id="multi-flow")
    assert isinstance(multi_model.process, SumOfExponentialsHawkesProcess)
    assert multi_model.kernel_count == 3
    assert bool(diagnose_hawkes_stability(multi_model).stable)

    event_times = np.asarray([0.3, 0.8, 0.8, 1.4, 2.5], dtype=np.float64)
    event_channels = np.asarray([0, 1, 0, 1, 0], dtype=np.int32)
    query_times = np.asarray([0.1, 0.3, 0.8, 1.0, 1.4, 3.0], dtype=np.float64)

    jit_left = jax.jit(
        lambda m, et, ec, qt: hawkes_intensity_path(m, et, ec, qt, side="left")
    )
    jit_ord = jax.jit(
        lambda m, et, ec, qt: hawkes_intensity_path(m, et, ec, qt, side="ordered")
    )
    for model, exc_3d, dec_3d in (
        (
            single_model,
            exc_single[None, :, :],
            np.broadcast_to(decay_single[None, :, None], (1, 2, 2)),
        ),
        (multi_model, exc_multi, decay_multi_full),
    ):
        for side, runner in (("left", jit_left), ("ordered", jit_ord)):
            path = runner(
                model,
                jnp.asarray(event_times),
                jnp.asarray(event_channels),
                jnp.asarray(query_times),
            )
            expected = _bruteforce_intensity_path(
                event_times, event_channels, query_times, baseline, exc_3d, dec_3d, side
            )
            np.testing.assert_allclose(path.intensities, expected, rtol=1e-12, atol=1e-12)
            assert path.side == side

    # Empty event sequence produces exact baseline intensity across queries.
    empty_path = jit_left(
        multi_model,
        jnp.zeros((0,), dtype=jnp.float64),
        jnp.zeros((0,), dtype=jnp.int32),
        jnp.asarray(query_times),
    )
    np.testing.assert_allclose(
        empty_path.intensities,
        np.broadcast_to(baseline[None, :], (query_times.shape[0], 2)),
        rtol=1e-14,
        atol=1e-14,
    )

    # Pure-JAX state decay and event updates work for vector and kernel-tensor states.
    vec_state = single_model.apply_event(
        jnp.zeros((2,), dtype=jnp.float64), jnp.asarray(1)
    )
    vec_decayed = single_model.decay_excitation(vec_state, jnp.asarray(0.5))
    np.testing.assert_allclose(
        vec_decayed, exc_single[:, 1] * np.exp(-decay_single * 0.5), rtol=1e-13
    )
    tensor_state = multi_model.apply_event(
        jnp.zeros((3, 2, 2), dtype=jnp.float64), jnp.asarray(0)
    )
    tensor_decayed = multi_model.decay_excitation(tensor_state, jnp.asarray(0.4))
    expected_tensor = np.zeros((3, 2, 2), dtype=np.float64)
    expected_tensor[:, :, 0] = exc_multi[:, :, 0] * np.exp(
        -decay_multi_full[:, :, 0] * 0.4
    )
    np.testing.assert_allclose(tensor_decayed, expected_tensor, rtol=1e-13)


def _synthetic_walk_forward_dataset(
    labels_override: Array | None = None,
) -> PreparedFeatureLabelDataset:
    rows = 24
    decision = jnp.arange(rows, dtype=jnp.int64) * 10
    grid = jnp.arange(rows, dtype=jnp.float64)
    features = jnp.stack((jnp.sin(0.3 * grid), jnp.cos(0.2 * grid)), axis=-1)
    true_labels = 0.5 + 1.2 * features[:, 0] - 0.7 * features[:, 1]
    labels = true_labels if labels_override is None else labels_override
    return PreparedFeatureLabelDataset(
        features=features,
        labels=labels,
        row_valid=jnp.ones((rows,), dtype=jnp.bool_),
        decision_times_ns=decision,
        feature_start_times_ns=decision - 10,
        feature_available_times_ns=decision,
        label_start_times_ns=decision,
        label_end_times_ns=decision + 10,
        label_available_times_ns=decision + 10,
        asset_indices=jnp.zeros((rows,), dtype=jnp.int32),
        feature_names=("sin-feature", "cos-feature"),
        target_quote_key_id="synthetic-target",
        panel_id="panel-0",
        return_result_id="returns-0",
        contract_id="contract-0",
        dataset_id="dataset-0",
        row_capacity=rows,
    )


def test_walk_forward_accepts_pluggable_strict_module_estimator_without_label_leakage() -> (
    None
):
    dataset = _synthetic_walk_forward_dataset()
    definition = WalkForwardDefinition(
        training_span_ns=120,
        validation_span_ns=40,
        test_span_ns=40,
        step_ns=40,
        purge_ns=0,
        embargo_ns=10,
        minimum_training_rows=6,
        fold_capacity=2,
    )
    plan, _ = prepare_walk_forward(dataset, definition)

    builtin_linear = evaluate_walk_forward(
        dataset, plan, estimator="linear", loss="squared", ridge=1.0e-3
    )
    plain_custom = evaluate_walk_forward(
        dataset,
        plan,
        estimator=_PlainRidgeEstimator(ridge=1.0e-3),
        loss="squared",
    )
    structured_custom = evaluate_walk_forward(
        dataset,
        plan,
        estimator=_StructuredLinearEstimator(
            feature_scale=jnp.ones((2,), dtype=jnp.float64),
            ridge=1.0e-3,
            estimator_id="structured-ridge-1e-3",
        ),
        loss="squared",
    )
    different_scale = evaluate_walk_forward(
        dataset,
        plan,
        estimator=_StructuredLinearEstimator(
            feature_scale=jnp.asarray([2.0, 1.0], dtype=jnp.float64),
            ridge=1.0e-3,
            estimator_id="structured-ridge-1e-3",
        ),
        loss="squared",
    )

    np.testing.assert_allclose(
        plain_custom.predictions, builtin_linear.predictions, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        plain_custom.losses, builtin_linear.losses, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        structured_custom.predictions, builtin_linear.predictions, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        structured_custom.coefficients,
        builtin_linear.coefficients,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        structured_custom.intercepts, builtin_linear.intercepts, rtol=1e-12, atol=1e-12
    )
    assert structured_custom.estimator == "structured-ridge-1e-3"
    assert structured_custom.result_id != different_scale.result_id

    # Forecast comparison works directly between custom StrictModule and builtin estimators.
    mean_result = evaluate_walk_forward(dataset, plan, estimator="mean", loss="squared")
    comparison = compare_forecasts(
        structured_custom,
        mean_result,
        ForecastComparisonDefinition(hac_lags=1, horizon=1),
    )
    assert bool(comparison.result.successful)
    assert bool(comparison.result.first_has_lower_loss)

    # Structural anti-leakage proof: mutating out-of-sample test labels cannot alter predictions.
    perturbed_labels = dataset.labels.at[12:].set(dataset.labels[12:] + 1000.0)
    perturbed_dataset = _synthetic_walk_forward_dataset(labels_override=perturbed_labels)
    probe_clean = evaluate_walk_forward(
        dataset, plan, estimator=_LabelEchoProbingEstimator(), loss="absolute"
    )
    probe_perturbed = evaluate_walk_forward(
        perturbed_dataset, plan, estimator=_LabelEchoProbingEstimator(), loss="absolute"
    )
    # Forecast-row predictions from an estimator that returns its input labels are strictly 0.0.
    np.testing.assert_array_equal(
        probe_clean.predictions, jnp.zeros_like(probe_clean.predictions)
    )
    np.testing.assert_array_equal(probe_clean.predictions, probe_perturbed.predictions)

    # Non-StrictModule callables and non-callable StrictModules are refused.
    with pytest.raises(TypeError):
        evaluate_walk_forward(
            dataset,
            plan,
            estimator=lambda x, y, m: jnp.zeros_like(y),  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="callable StrictModule"):
        evaluate_walk_forward(
            dataset,
            plan,
            estimator=_NonCallableStrictModule(value=jnp.asarray(1.0)),
        )


def test_index_and_nested_walk_forward_cutover_and_lookahead_refusal() -> None:
    # Clean cutover: risk package no longer exports backtest APIs or _backtest module.
    for removed in (
        "BacktestDecisions",
        "NestedBacktestDecisions",
        "NestedBacktestPlan",
        "NestedBacktestResult",
        "NestedBacktestSplits",
        "WalkForwardPlan",
        "WalkForwardResult",
        "WalkForwardSplit",
        "evaluate_nested_backtest",
        "evaluate_walk_forward",
        "nested_backtest_splits",
        "validate_no_lookahead",
        "walk_forward_splits",
    ):
        assert not hasattr(finance_risk, removed)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("phydrax.finance.risk._backtest")

    returns = jnp.asarray(
        [[0.01 * (idx + 1), -0.005 * (idx + 1)] for idx in range(18)],
        dtype=jnp.float64,
    )
    anchored_plan = IndexWalkForwardPlan(6, 3, step=3, embargo=1, anchored=True)
    splits = walk_forward_splits(18, anchored_plan)
    assert len(splits) == 3
    assert all(split.train_start == 0 for split in splits)
    assert splits[0].train_stop == 6 and splits[0].test_start == 7

    weights = jnp.asarray([[0.6, 0.4], [0.5, 0.5], [0.2, 0.8]], dtype=jnp.float64)
    cutoffs = jnp.asarray([5, 8, 11], dtype=jnp.int32)
    decisions = BacktestDecisions(weights, cutoffs)
    validate_no_lookahead(splits, decisions)
    res = evaluate_index_walk_forward(
        returns, anchored_plan, decisions, initial_wealth=100.0
    )
    assert bool(res.valid)
    expected_segments = jnp.concatenate(
        tuple(
            returns[s.test_start : s.test_stop] @ weights[i] for i, s in enumerate(splits)
        )
    )
    np.testing.assert_allclose(
        res.out_of_sample_returns, expected_segments, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        res.wealth, 100.0 * jnp.cumprod(1.0 + expected_segments), rtol=1e-13, atol=1e-13
    )

    # Single-level lookahead refusal (cutoff == train_stop).
    with pytest.raises(ValueError, match="training window"):
        evaluate_index_walk_forward(
            returns, anchored_plan, BacktestDecisions(weights, jnp.asarray([6, 8, 11]))
        )

    # Nested backtest inner AND outer lookahead refusal.
    nested_plan = NestedBacktestPlan(
        IndexWalkForwardPlan(10, 3, step=3),
        IndexWalkForwardPlan(4, 2, step=2),
    )
    nested_splits = nested_backtest_splits(22, nested_plan)
    outer_n = len(nested_splits.outer)
    inner_n = len(nested_splits.inner[0])
    ret22 = jnp.tile(jnp.asarray([0.015, -0.005], dtype=jnp.float64), (22, 1))
    cand_w = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    inner_w = jnp.broadcast_to(cand_w, (outer_n, inner_n, 2, 2))
    outer_w = jnp.broadcast_to(cand_w, (outer_n, 2, 2))
    valid_inner_cut = jnp.asarray(
        [
            [[inner.train_stop - 1, inner.train_stop - 1] for inner in group]
            for group in nested_splits.inner
        ],
        dtype=jnp.int32,
    )
    valid_outer_cut = jnp.asarray(
        [[outer.train_stop - 1, outer.train_stop - 1] for outer in nested_splits.outer],
        dtype=jnp.int32,
    )
    ok_nested = evaluate_nested_backtest(
        ret22,
        nested_plan,
        NestedBacktestDecisions(inner_w, valid_inner_cut, outer_w, valid_outer_cut),
    )
    assert bool(ok_nested.valid)
    np.testing.assert_array_equal(
        ok_nested.selected_candidate, jnp.zeros((outer_n,), dtype=jnp.int32)
    )

    bad_inner_cut = valid_inner_cut.at[0, 0, 0].set(nested_splits.inner[0][0].train_stop)
    with pytest.raises(ValueError, match="inner training window"):
        evaluate_nested_backtest(
            ret22,
            nested_plan,
            NestedBacktestDecisions(inner_w, bad_inner_cut, outer_w, valid_outer_cut),
        )

    bad_outer_cut = valid_outer_cut.at[0, 0].set(nested_splits.outer[0].train_stop)
    with pytest.raises(ValueError, match="outer training window"):
        evaluate_nested_backtest(
            ret22,
            nested_plan,
            NestedBacktestDecisions(inner_w, valid_inner_cut, outer_w, bad_outer_cut),
        )

    # Checked runtime nominal boundary refuses wrong plan type.
    with pytest.raises(TypeError):
        walk_forward_splits(20, nested_plan)  # ty: ignore[invalid-argument-type]


def test_walk_forward_definition_rejects_bool_float_and_disjoint_purge_embargo() -> None:
    base_kwargs = {
        "training_span_ns": 60,
        "validation_span_ns": 20,
        "test_span_ns": 20,
        "step_ns": 20,
        "fold_capacity": 2,
    }
    for field_name in (
        "training_span_ns",
        "validation_span_ns",
        "test_span_ns",
        "step_ns",
        "purge_ns",
        "embargo_ns",
        "minimum_training_rows",
        "fold_capacity",
    ):
        with pytest.raises(TypeError, match=field_name):
            WalkForwardDefinition(**{**base_kwargs, field_name: True})  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match=field_name):
            WalkForwardDefinition(**{**base_kwargs, field_name: 10.5})  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="expanding"):
        WalkForwardDefinition(**base_kwargs, expanding=1)  # ty: ignore[invalid-argument-type]

    # Disjoint purged_mask and embargoed_mask across expanding & rolling multi-fold plans.
    rows = 20
    decision = jnp.arange(rows, dtype=jnp.int64) * 10
    dataset = PreparedFeatureLabelDataset(
        features=jnp.arange(float(rows * 2), dtype=jnp.float64).reshape(rows, 2),
        labels=jnp.arange(float(rows), dtype=jnp.float64),
        row_valid=jnp.ones((rows,), dtype=jnp.bool_),
        decision_times_ns=decision,
        feature_start_times_ns=decision - 10,
        feature_available_times_ns=decision,
        label_start_times_ns=decision,
        label_end_times_ns=decision + 25,
        label_available_times_ns=decision + 25,
        asset_indices=jnp.zeros((rows,), dtype=jnp.int32),
        feature_names=("f0", "f1"),
        target_quote_key_id="synthetic-target",
        panel_id="panel-0",
        return_result_id="ret-0",
        contract_id="contract-0",
        dataset_id="dataset-disjoint",
        row_capacity=rows,
    )
    for expanding in (True, False):
        defn = WalkForwardDefinition(
            training_span_ns=80,
            validation_span_ns=20,
            test_span_ns=20,
            step_ns=20,
            purge_ns=0,
            embargo_ns=30,
            minimum_training_rows=2,
            fold_capacity=3,
            expanding=expanding,
        )
        plan, evidence = prepare_walk_forward(dataset, defn)
        assert not bool(jnp.any(plan.purged_mask & plan.embargoed_mask))
        assert not bool(jnp.any(plan.train_mask & plan.purged_mask))
        assert not bool(jnp.any(plan.train_mask & plan.embargoed_mask))
        assert bool(jnp.all(evidence.label_overlap_removed))
        assert bool(jnp.all(evidence.embargo_respected))
        # Fold 0: train [0, 80), val [80, 100), embargo_boundary=50.
        # Rows 6, 7 have label_end 85, 95 > 80 -> purged; row 5 has decision 50 >= 50
        # and label_end 75 <= 80 -> embargoed only!
        fold0 = plan.fold(0)
        assert bool(fold0.purged_mask[6]) and bool(fold0.purged_mask[7])
        assert not bool(fold0.embargoed_mask[6]) and not bool(fold0.embargoed_mask[7])
        assert bool(fold0.embargoed_mask[5]) and not bool(fold0.purged_mask[5])


def test_representation_weighted_pav_scale_invariance_top_k_descending_and_time_guard() -> (
    None
):
    scores = jnp.asarray([[0.1, 0.8, 0.3, 1.5], [2.0, -1.0, 0.5, 0.2]], dtype=jnp.float64)
    prob_weights = jnp.asarray(
        [[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]], dtype=jnp.float64
    )
    large_weights = 250.0 * prob_weights

    for descending in (False, True):
        for center in (False, True):
            tx = CrossSectionalRankTransform(
                mode="weighted_pav",
                temperature=0.05,
                axis=-1,
                descending=descending,
                center=center,
            )
            r_prob = tx(scores, weights=prob_weights)
            r_large = tx(scores, weights=large_weights)
            np.testing.assert_allclose(r_prob, r_large, rtol=1e-12, atol=1e-12)
            lo = -1.0 if center else 0.0
            assert bool(jnp.all((r_prob >= lo - 1e-9) & (r_prob <= 1.0 + 1e-9)))
            # Largest element (index 3 in row 0) gets highest rank when ascending, lowest when descending.
            if descending:
                assert float(r_prob[0, 3]) < float(r_prob[0, 0])
            else:
                assert float(r_prob[0, 3]) > float(r_prob[0, 0])

    # Non-default axis=0 also normalizes along axis=0.
    tx_ax0 = CrossSectionalRankTransform(
        mode="weighted_pav", temperature=0.05, axis=0, center=True
    )
    w_ax0 = jnp.asarray([[0.2, 0.5], [0.8, 0.5]], dtype=jnp.float64)
    s_ax0 = jnp.asarray([[1.0, 5.0], [3.0, 2.0]], dtype=jnp.float64)
    r_ax0 = tx_ax0(s_ax0, weights=w_ax0)
    np.testing.assert_allclose(r_ax0, tx_ax0(s_ax0, weights=10.0 * w_ax0), atol=1e-12)
    assert bool(jnp.all((r_ax0 >= -1.0 - 1e-9) & (r_ax0 <= 1.0 + 1e-9)))

    # top_k_values validates ndim >= 1 and honors descending order.
    tx_asc = CrossSectionalRankTransform(temperature=0.02, descending=False)
    tx_desc = CrossSectionalRankTransform(temperature=0.02, descending=True)
    with pytest.raises(ValueError, match="at least one dimension"):
        tx_asc.top_k_values(jnp.asarray(1.0, dtype=jnp.float64), 1)
    vec = jnp.asarray([0.1, 4.0, 2.0, 1.0], dtype=jnp.float64)
    top_asc = tx_asc.top_k_values(vec, 2)
    top_desc = tx_desc.top_k_values(vec, 2)
    np.testing.assert_allclose(top_desc, jnp.flip(top_asc, axis=-1), atol=1e-12)
    assert float(top_asc[0]) < float(top_asc[1])
    assert float(top_desc[0]) > float(top_desc[1])

    # StreamingSignatureEncoder rejects times when include_time=False consistently.
    no_time_enc = StreamingSignatureEncoder(
        input_dimension=2, depth=2, include_time=False
    )
    stream = jnp.ones((5, 2), dtype=jnp.float64)
    times = jnp.arange(5, dtype=jnp.float64)
    with pytest.raises(ValueError, match="include_time is False"):
        no_time_enc.encode_stream(stream, times=times)
    out = no_time_enc(stream)
    assert out.shape[0] == 5


def test_irregular_ssm_adapter_unifies_dtypes_under_strict_jax() -> None:
    adapter_f32 = IrregularSSMForecastAdapter(
        in_channels=2,
        out_channels=3,
        state_size=4,
        hidden_channels=4,
        dtype=jnp.float32,
        key=jr.key(19),
    )
    inputs_f64 = jnp.asarray(
        [[0.1, -0.2], [0.3, 0.1], [-0.1, 0.4], [0.2, 0.0]], dtype=jnp.float64
    )
    times_f64 = jnp.asarray([0.0, 0.25, 0.6, 1.0], dtype=jnp.float64)
    adapter_f64 = IrregularSSMForecastAdapter(
        in_channels=2,
        out_channels=3,
        state_size=4,
        hidden_channels=4,
        dtype=jnp.float64,
        key=jr.key(23),
    )
    mixed_readout = eqx.tree_at(
        lambda m: m.readout_weight,
        adapter_f32,
        adapter_f32.readout_weight.astype(jnp.float64),
    )
    with pxconfig.context(pxconfig.NumericsConfig(dtype_promotion="strict")):
        forecast_f32, _ = adapter_f32.evaluate_with_diagnostics(inputs_f64, times_f64)
        forecast_f64, _ = adapter_f64.evaluate_with_diagnostics(
            inputs_f64.astype(jnp.float32), times_f64.astype(jnp.float32)
        )
        forecast_mixed, _ = mixed_readout.evaluate_with_diagnostics(inputs_f64, times_f64)
    assert forecast_f32.shape == (4, 3)
    assert forecast_f32.dtype == jnp.dtype(jnp.float32)
    assert bool(jnp.all(jnp.isfinite(forecast_f32)))
    assert forecast_f64.shape == (4, 3)
    assert forecast_f64.dtype == jnp.dtype(jnp.float64)
    assert bool(jnp.all(jnp.isfinite(forecast_f64)))
    assert forecast_mixed.shape == (4, 3)
    assert forecast_mixed.dtype == jnp.dtype(jnp.float64)
    assert bool(jnp.all(jnp.isfinite(forecast_mixed)))
