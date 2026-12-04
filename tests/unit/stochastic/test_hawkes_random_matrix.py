import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

from phydrax.ml.covariance._random_matrix import (
    clean_covariance_spectrum,
    marchenko_pastur_diagnostics,
)
from phydrax.stochastic._point_process import (
    evaluate_hawkes_likelihood,
    evaluate_marked_hawkes_likelihood,
    evaluate_sum_of_exponentials_hawkes_likelihood,
    ExponentialHawkesProcess,
    HAWKES_UNSTABLE,
    MarkedHawkesProcess,
    PointProcessObservation,
    prepare_hawkes_likelihood,
    simulate_hawkes,
    simulate_sum_of_exponentials_hawkes,
    SumOfExponentialsHawkesProcess,
)


def test_univariate_hawkes_likelihood_matches_compensator_oracle() -> None:
    process = ExponentialHawkesProcess(
        jnp.asarray([0.5]), jnp.asarray([[0.2]]), jnp.asarray([[1.0]])
    )
    observation = PointProcessObservation(
        jnp.asarray([1.0, 2.0, 0.0]),
        jnp.asarray([0, 0, 0]),
        jnp.asarray([True, True, False]),
        start_time=0.0,
        end_time=3.0,
        channel_count=1,
    )

    result = evaluate_hawkes_likelihood(observation, process)

    expected_intensity = jnp.asarray([0.5, 0.5 + 0.2 * jnp.exp(-1.0)])
    expected_compensator = 1.5 + 0.2 * (1.0 - jnp.exp(-2.0)) + 0.2 * (1.0 - jnp.exp(-1.0))
    expected = jnp.sum(jnp.log(expected_intensity)) - expected_compensator
    assert result.successful
    assert jnp.allclose(result.event_intensity[:2], expected_intensity)
    assert jnp.isclose(result.compensator, expected_compensator)
    assert jnp.isclose(result.log_likelihood, expected)


def test_simultaneous_tie_policy_does_not_create_artificial_excitation() -> None:
    process = ExponentialHawkesProcess(
        jnp.asarray([0.4]), jnp.asarray([[0.3]]), jnp.asarray([[1.2]])
    )
    observation = PointProcessObservation(
        jnp.asarray([1.0, 1.0]),
        jnp.asarray([0, 0]),
        jnp.asarray([True, True]),
        start_time=0.0,
        end_time=2.0,
        channel_count=1,
    )
    simultaneous = prepare_hawkes_likelihood(
        observation, process, tie_policy="simultaneous"
    )
    ordered = prepare_hawkes_likelihood(observation, process, tie_policy="ordered")

    simultaneous_result = evaluate_hawkes_likelihood(
        observation, process, plan=simultaneous
    )
    ordered_result = evaluate_hawkes_likelihood(observation, process, plan=ordered)

    assert jnp.allclose(simultaneous_result.event_intensity, jnp.asarray([0.4, 0.4]))
    assert jnp.allclose(ordered_result.event_intensity, jnp.asarray([0.4, 0.7]))
    assert simultaneous_result.tied_event_count == 1


def test_hawkes_stability_evidence_and_seeded_prefix_are_explicit() -> None:
    unstable = ExponentialHawkesProcess(
        jnp.asarray([0.2]), jnp.asarray([[2.0]]), jnp.asarray([[1.0]])
    )
    observation = PointProcessObservation(
        jnp.asarray([0.5]),
        jnp.asarray([0]),
        jnp.asarray([True]),
        start_time=0.0,
        end_time=1.0,
        channel_count=1,
    )
    plan = prepare_hawkes_likelihood(observation, unstable, require_stable=True)
    assert (
        evaluate_hawkes_likelihood(observation, unstable, plan=plan).status
        == HAWKES_UNSTABLE
    )

    stable = ExponentialHawkesProcess(
        jnp.asarray([2.0]), jnp.asarray([[0.2]]), jnp.asarray([[1.0]])
    )
    small = simulate_hawkes(
        stable, jr.key(11), start_time=0.0, end_time=4.0, capacity=4, max_proposals=128
    )
    large = simulate_hawkes(
        stable, jr.key(11), start_time=0.0, end_time=4.0, capacity=12, max_proposals=128
    )
    stored = int(small.stored_event_count)
    assert jnp.array_equal(
        small.observation.times[:stored], large.observation.times[:stored]
    )
    assert jnp.array_equal(
        small.observation.channels[:stored], large.observation.channels[:stored]
    )

    exhausted = simulate_hawkes(
        ExponentialHawkesProcess(
            jnp.asarray([100.0]),
            jnp.asarray([[0.0]]),
            jnp.asarray([[1.0]]),
        ),
        jr.key(12),
        start_time=0.0,
        end_time=100.0,
        capacity=10,
        max_proposals=1,
    )
    assert exhausted.proposal_exhausted
    assert not exhausted.overflow
    assert not exhausted.successful


def test_rmt_cleaning_is_psd_trace_preserving_and_diagnosed() -> None:
    covariance = jnp.diag(jnp.asarray([0.1, 0.5, 1.0, 10.0]))

    diagnostics = marchenko_pastur_diagnostics(covariance, 100)
    cleaned = clean_covariance_spectrum(covariance, 100, preserve_trace=True)

    assert jnp.array_equal(
        diagnostics.noise_eigenvalue_mask, jnp.asarray([True, True, True, False])
    )
    assert jnp.all(jnp.linalg.eigvalsh(cleaned.covariance) >= 0.0)
    assert cleaned.psd
    assert jnp.isclose(cleaned.cleaned_trace, cleaned.raw_trace)
    assert jnp.isclose(jnp.trace(cleaned.covariance), jnp.trace(covariance))
    assert jnp.isfinite(cleaned.condition_number)


def test_hawkes_padded_nan_timestamps_yield_finite_gradients_both_kernels() -> None:
    times_padded = jnp.asarray([0.4, 1.2, jnp.nan, -10.0], dtype=jnp.float64)
    channels = jnp.asarray([0, 1, 0, 1], dtype=jnp.int32)
    valid = jnp.asarray([True, True, False, False], dtype=jnp.bool_)
    baseline = jnp.asarray([0.5, 0.7], dtype=jnp.float64)
    exc = jnp.asarray([[0.2, 0.1], [0.05, 0.25]], dtype=jnp.float64)
    decay = jnp.asarray([[1.2, 1.0], [1.1, 1.3]], dtype=jnp.float64)

    def exp_ll(b: Array, a: Array, d: Array, t: Array) -> Array:
        proc = ExponentialHawkesProcess(b, a, d)
        o = PointProcessObservation(
            t, channels, valid, start_time=0.0, end_time=2.5, channel_count=2
        )
        return evaluate_hawkes_likelihood(o, proc).log_likelihood

    g_b, g_a, g_d, g_t = jax.grad(exp_ll, argnums=(0, 1, 2, 3))(
        baseline, exc, decay, times_padded
    )
    assert bool(jnp.all(jnp.isfinite(g_b)))
    assert bool(jnp.all(jnp.isfinite(g_a)))
    assert bool(jnp.all(jnp.isfinite(g_d)))
    assert bool(jnp.all(jnp.isfinite(g_t)))
    assert bool(jnp.all(g_t[2:] == 0.0))

    def soe_ll(b: Array, a: Array, d: Array, t: Array) -> Array:
        proc = SumOfExponentialsHawkesProcess(b, a[None, :, :], d[None, :, :])
        o = PointProcessObservation(
            t, channels, valid, start_time=0.0, end_time=2.5, channel_count=2
        )
        return evaluate_sum_of_exponentials_hawkes_likelihood(o, proc).log_likelihood

    s_b, s_a, s_d, s_t = jax.grad(soe_ll, argnums=(0, 1, 2, 3))(
        baseline, exc, decay, times_padded
    )
    np.testing.assert_allclose(s_b, g_b, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(s_a, g_a, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(s_d, g_d, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(s_t, g_t, rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.strict_jax
def test_hawkes_strict_jax_dtypes_empty_rejection_and_checked_boundary() -> None:
    with pytest.raises(ValueError, match="capacity >= 1"):
        PointProcessObservation(
            jnp.zeros((0,), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.bool_),
            start_time=0.0,
            end_time=1.0,
            channel_count=1,
        )

    for dtype in (jnp.float32, jnp.float64):
        obs = PointProcessObservation(
            jnp.asarray([0.5, 1.2, 0.0], dtype=dtype),
            jnp.asarray([0, 0, 0], dtype=jnp.int32),
            jnp.asarray([True, True, False], dtype=jnp.bool_),
            start_time=jnp.asarray(0.0, dtype=dtype),
            end_time=jnp.asarray(2.0, dtype=dtype),
            channel_count=1,
        )
        proc = ExponentialHawkesProcess(
            jnp.asarray([0.5], dtype=dtype),
            jnp.asarray([[0.2]], dtype=dtype),
            jnp.asarray([[1.0]], dtype=dtype),
        )
        res = evaluate_hawkes_likelihood(obs, proc)
        assert bool(res.successful)
        assert res.log_likelihood.dtype == dtype

        soe = SumOfExponentialsHawkesProcess(
            jnp.asarray([0.5], dtype=dtype),
            jnp.asarray([[[0.2]]], dtype=dtype),
            jnp.asarray([1.0], dtype=dtype),
        )
        res_soe = evaluate_sum_of_exponentials_hawkes_likelihood(obs, soe)
        assert bool(res_soe.successful)
        assert res_soe.log_likelihood.dtype == dtype
        np.testing.assert_allclose(
            res_soe.log_likelihood,
            res.log_likelihood,
            rtol=1.0e-5 if dtype == jnp.float32 else 1.0e-12,
        )

        sim = simulate_hawkes(
            proc,
            jr.key(19),
            start_time=0.0,
            end_time=2.0,
            capacity=16,
            max_proposals=64,
        )
        assert sim.observation.times.dtype == dtype

        with pytest.raises(TypeError):
            evaluate_hawkes_likelihood(
                obs,
                soe,  # ty: ignore[invalid-argument-type]
            )


def test_hawkes_likelihood_unifies_mixed_observation_and_process_dtypes() -> None:
    obs_f32 = PointProcessObservation(
        jnp.asarray([0.5, 1.2, 0.0], dtype=jnp.float32),
        jnp.asarray([0, 0, 0], dtype=jnp.int32),
        jnp.asarray([True, True, False], dtype=jnp.bool_),
        start_time=jnp.asarray(0.0, dtype=jnp.float32),
        end_time=jnp.asarray(2.0, dtype=jnp.float32),
        channel_count=1,
    )
    proc_f64 = ExponentialHawkesProcess(
        jnp.asarray([0.5], dtype=jnp.float64),
        jnp.asarray([[0.2]], dtype=jnp.float64),
        jnp.asarray([[1.0]], dtype=jnp.float64),
    )
    res = evaluate_hawkes_likelihood(obs_f32, proc_f64)
    assert bool(res.successful)
    assert res.log_likelihood.dtype == jnp.float64

    soe_f64 = SumOfExponentialsHawkesProcess(
        jnp.asarray([0.5], dtype=jnp.float64),
        jnp.asarray([[[0.2]]], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
    )
    res_soe = evaluate_sum_of_exponentials_hawkes_likelihood(obs_f32, soe_f64)
    assert bool(res_soe.successful)
    assert res_soe.log_likelihood.dtype == jnp.float64
    np.testing.assert_allclose(res_soe.log_likelihood, res.log_likelihood, rtol=1.0e-12)


def test_marked_hawkes_target_and_matrix_branching_axis_and_while_loop_early_exit() -> (
    None
):
    base = ExponentialHawkesProcess(
        jnp.asarray([0.5, 0.6], dtype=jnp.float64),
        jnp.asarray([[0.2, 0.3], [0.1, 0.4]], dtype=jnp.float64),
        jnp.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=jnp.float64),
    )
    # Vector expected_mark_impact scales TARGET rows (matching _normalize_mark_scales).
    target_scale = jnp.asarray([2.0, 0.5], dtype=jnp.float64)
    marked_vec = MarkedHawkesProcess(
        base, lambda m: target_scale * m, expected_mark_impact=target_scale
    )
    expected_branching = base.branching_matrix * target_scale[:, None]
    np.testing.assert_allclose(
        marked_vec.branching_matrix, expected_branching, rtol=1.0e-14, atol=1.0e-14
    )

    # Full (target, source) matrix expected_mark_impact scales entrywise.
    mat_scale = jnp.asarray([[1.5, 2.0], [0.5, 3.0]], dtype=jnp.float64)
    marked_mat = MarkedHawkesProcess(
        base, lambda m: jnp.ones((2,), dtype=jnp.float64), expected_mark_impact=mat_scale
    )
    np.testing.assert_allclose(
        marked_mat.branching_matrix,
        base.branching_matrix * mat_scale,
        rtol=1.0e-14,
        atol=1.0e-14,
    )
    assert not bool(marked_mat.stable)

    obs = PointProcessObservation(
        jnp.asarray([0.3, 0.8], dtype=jnp.float64),
        jnp.asarray([0, 1], dtype=jnp.int32),
        jnp.asarray([True, True], dtype=jnp.bool_),
        start_time=0.0,
        end_time=1.5,
        channel_count=2,
    )
    res_marked = evaluate_marked_hawkes_likelihood(
        obs, marked_vec, jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    )
    assert bool(res_marked.successful)

    # while_loop exits early once candidate >= end_time and matches between exp & SOE.
    sim_exp = simulate_hawkes(
        base, jr.key(99), start_time=0.0, end_time=1.0, capacity=32, max_proposals=4096
    )
    soe = SumOfExponentialsHawkesProcess(
        base.baseline, base.excitation[None, :, :], base.decay[None, :, :]
    )
    sim_soe = simulate_sum_of_exponentials_hawkes(
        soe, jr.key(99), start_time=0.0, end_time=1.0, capacity=32, max_proposals=4096
    )
    assert bool(sim_exp.successful)
    assert bool(sim_soe.successful)
    assert int(sim_exp.proposal_count) < 100
    assert int(sim_exp.proposal_count) == int(sim_soe.proposal_count)
    np.testing.assert_allclose(
        sim_exp.observation.times, sim_soe.observation.times, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_array_equal(
        sim_exp.observation.channels, sim_soe.observation.channels
    )
