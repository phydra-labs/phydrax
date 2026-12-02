from typing import Any

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np

import phydrax as phx


def _problem() -> Any:
    observations = phx.stochastic.ObservationSequence(
        jnp.asarray([0.5, 1.0, 1.5]),
        jnp.asarray([[0.5], [1.0], [1.5]]),
        case_ids=("only",),
        sequence_id="fixed-lag-sequence",
    )
    prior = phx.stochastic.GaussianStatePrior(
        jnp.asarray([0.0]),
        jnp.asarray([[1.0]]),
        state_shape=(1,),
        prior_id="fixed-lag-prior",
    )
    transition = phx.stochastic.LinearGaussianTransitionKernel(
        jnp.asarray([[1.0]]),
        jnp.asarray([[0.1]]),
        state_shape=(1,),
        process_id="fixed-lag-process",
    )
    observation = phx.stochastic.LinearGaussianObservationModel(
        jnp.asarray([[1.0]]),
        jnp.asarray([[0.2]]),
        state_shape=(1,),
        observation_shape=(1,),
    )
    model = phx.stochastic.StateSpaceModel(
        prior,
        transition,
        observation,
        model_id="fixed-lag-model",
    )
    return phx.stochastic.StateSpaceProblem(
        model,
        observations,
        initial_time=0.0,
        problem_id="fixed-lag-problem",
    )


def test_fixed_lag_kalman_matches_filtered_and_full_rts_limits() -> None:
    filtered = phx.uq.kalman_filter(_problem())
    zero = phx.uq.fixed_lag_kalman_smoother(filtered, 0)
    full = phx.uq.fixed_lag_kalman_smoother(filtered, 10)
    expected = phx.uq.rts_smoother(filtered)

    assert jnp.allclose(zero.means, filtered.filtered_means)
    assert jnp.allclose(zero.covariances, filtered.filtered_covariances)
    assert jnp.allclose(full.means, expected.means)
    assert jnp.allclose(full.covariances, expected.covariances)
    assert jnp.array_equal(full.horizons, jnp.asarray([2, 2, 2]))
    assert jnp.all(full.valid)


def test_fixed_lag_particle_recovers_genealogy_and_normalized_weights() -> None:
    filtered = phx.uq.bootstrap_particle_filter(
        jr.key(9),
        _problem(),
        num_particles=64,
        resampling_policy="always",
    )
    zero = phx.uq.fixed_lag_particle_smoother(filtered, 0)
    full = phx.uq.fixed_lag_particle_smoother(filtered, 10)

    assert jnp.allclose(zero.log_weights, filtered.log_weights)
    assert jnp.allclose(jnp.sum(jnp.exp(full.log_weights), axis=-1), 1.0)
    assert jnp.array_equal(full.horizons, jnp.asarray([2, 2, 2]))
    assert jnp.array_equal(full.lineage_indices[-1], jnp.arange(64))
    assert full.means.shape == (3, 1)
    assert jnp.all(full.valid)


def test_compiled_partial_genalogy_agrees_with_host_descendant_weights() -> None:
    filtered = phx.uq.bootstrap_particle_filter(
        jr.key(23), _problem(), num_particles=16, resampling_policy="always"
    )
    smoothed = eqx.filter_jit(phx.uq.fixed_lag_particle_smoother)(filtered, 1)
    for t in (0, 1):
        links = np.asarray(filtered.ancestor_indices[t + 1])
        weights = np.exp(np.asarray(filtered.log_weights[t + 1]))
        expected = np.bincount(links, weights=weights, minlength=16)
        np.testing.assert_array_equal(smoothed.lineage_indices[t], links)
        np.testing.assert_allclose(
            np.exp(smoothed.log_weights[t]), expected / expected.sum(), atol=1e-12
        )
    np.testing.assert_array_equal(smoothed.horizons, [1, 2, 2])


def test_partial_rts_window_observes_failure_only_within_its_horizon() -> None:
    filtered = phx.uq.kalman_filter(_problem())
    damaged = eqx.tree_at(lambda r: r.valid, filtered, filtered.valid.at[2].set(False))
    smoothed = eqx.filter_jit(phx.uq.fixed_lag_kalman_smoother)(damaged, 1)
    np.testing.assert_array_equal(smoothed.valid, [True, False, False])
    np.testing.assert_allclose(smoothed.means[1:], filtered.filtered_means[1:])
    # One-step scalar RTS update is independent of the failing third step.
    gain = (
        filtered.filtered_covariances[0, 0, 0]
        * filtered.transition_matrices[1, 0, 0]
        / filtered.predicted_covariances[1, 0, 0]
    )
    expected = filtered.filtered_means[0] + gain * (
        filtered.filtered_means[1] - filtered.predicted_means[1]
    )
    np.testing.assert_allclose(smoothed.means[0], expected)
