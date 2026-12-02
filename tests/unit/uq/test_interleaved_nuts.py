#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr

from phydrax._sampling._hamiltonian_primitives import (
    build_hmc_kernel,
    build_nuts_kernel,
    gaussian_euclidean_metric,
    nuts_init,
    window_adaptation,
)
from phydrax.uq._interleaved_nuts import build_interleaved_nuts_advancer


def _logdensity(position: Any) -> Any:
    precision = jnp.asarray([[2.0, 0.35], [0.35, 1.25]])
    return -0.5 * position @ precision @ position


def _draw_keys(seed: Any, *, num_chains: Any, num_draws: Any, start: Any = 0) -> Any:
    sample_keys = jr.split(jr.key(seed), num_chains)
    indices = jnp.arange(start, start + num_draws, dtype=jnp.uint32)
    return jax.vmap(
        lambda sample_key: jax.vmap(lambda index: jr.fold_in(sample_key, index))(indices)
    )(sample_keys)


def _run_sequential_nuts(
    logdensity_fn: Any,
    states: Any,
    draw_keys: Any,
    step_sizes: Any,
    inverse_mass_matrices: Any,
    *,
    max_num_doublings: Any,
) -> Any:
    kernel = build_nuts_kernel()

    def run_chain(state: Any, keys: Any, step_size: Any, inverse_mass_matrix: Any) -> Any:
        def one_step(current: Any, draw_key: Any) -> Any:
            next_state, info = kernel(
                draw_key,
                current,
                logdensity_fn,
                step_size,
                inverse_mass_matrix,
                max_num_doublings,
            )
            return next_state, (next_state, info)

        return jax.lax.scan(one_step, state, keys)

    return jax.jit(jax.vmap(run_chain))(
        states,
        draw_keys,
        step_sizes,
        inverse_mass_matrices,
    )


def _assert_tree_close(left: Any, right: Any, *, atol: Any = 1e-12) -> None:
    comparisons = jax.tree_util.tree_map(
        lambda x, y: jnp.allclose(x, y, rtol=0.0, atol=atol),
        left,
        right,
    )
    assert all(jax.tree_util.tree_leaves(comparisons))


def test_interleaved_nuts_contracts() -> None:
    for dense in [False, True]:
        positions = jnp.asarray([[0.2, -0.7], [1.3, 0.1], [-0.5, 2.0]])
        states = jax.vmap(lambda position: nuts_init(position, _logdensity))(positions)
        step_sizes = jnp.asarray([0.2, 0.35, 0.5])
        if dense:
            inverse_mass_matrices = jnp.asarray(
                [
                    [[1.2, 0.1], [0.1, 0.9]],
                    [[0.8, -0.05], [-0.05, 1.4]],
                    [[1.5, 0.2], [0.2, 0.7]],
                ]
            )
        else:
            inverse_mass_matrices = jnp.asarray([[1.0, 1.0], [0.8, 1.3], [1.5, 0.6]])
        draw_keys = _draw_keys(101, num_chains=3, num_draws=5)
        baseline_states, (baseline_draws, baseline_info) = _run_sequential_nuts(
            _logdensity,
            states,
            draw_keys,
            step_sizes,
            inverse_mass_matrices,
            max_num_doublings=6,
        )
        advancer = build_interleaved_nuts_advancer(
            _logdensity,
            max_num_doublings=6,
        )
        final_states, samples, metrics, stats = advancer(
            states,
            step_sizes,
            inverse_mass_matrices,
            draw_keys,
        )

        _assert_tree_close(samples, baseline_draws.position)
        _assert_tree_close(final_states, baseline_states)
        assert jnp.allclose(
            metrics["log_density"],
            baseline_draws.logdensity,
            rtol=0.0,
            atol=1e-12,
        )
        assert jnp.allclose(
            metrics["acceptance_rate"],
            baseline_info.acceptance_rate,
            rtol=0.0,
            atol=1e-12,
        )
        assert jnp.allclose(
            metrics["energy"],
            baseline_info.energy,
            rtol=0.0,
            atol=1e-12,
        )
        assert jnp.array_equal(metrics["divergent"], baseline_info.is_divergent)
        assert jnp.array_equal(
            metrics["num_integration_steps"],
            baseline_info.num_integration_steps,
        )
        assert jnp.array_equal(
            metrics["num_trajectory_expansions"],
            baseline_info.num_trajectory_expansions,
        )
        _assert_tree_close(
            final_states.position,
            jax.tree_util.tree_map(lambda value: value[:, -1], samples),
            atol=0.0,
        )
        interleaved_steps = jnp.max(jnp.sum(metrics["num_integration_steps"], axis=1))
        lockstep_steps = jnp.sum(jnp.max(metrics["num_integration_steps"], axis=0))
        assert stats.num_scheduler_steps == interleaved_steps
        assert interleaved_steps <= lockstep_steps
        if not dense:
            assert interleaved_steps < lockstep_steps
    for step_size, max_num_doublings, expect_all_divergent in [
        (0.01, 1, False),
        (20.0, 3, True),
    ]:
        positions = jnp.asarray([[1.0, 1.0], [-1.0, 0.5]])
        states = jax.vmap(lambda position: nuts_init(position, _logdensity))(positions)
        step_sizes = jnp.full((2,), step_size)
        inverse_mass_matrices = jnp.ones((2, 2))
        draw_keys = _draw_keys(333, num_chains=2, num_draws=2)
        _, (_, baseline_info) = _run_sequential_nuts(
            _logdensity,
            states,
            draw_keys,
            step_sizes,
            inverse_mass_matrices,
            max_num_doublings=max_num_doublings,
        )
        _, _, metrics, _ = build_interleaved_nuts_advancer(
            _logdensity,
            max_num_doublings=max_num_doublings,
        )(
            states,
            step_sizes,
            inverse_mass_matrices,
            draw_keys,
        )

        assert jnp.array_equal(metrics["divergent"], baseline_info.is_divergent)
        assert jnp.array_equal(
            metrics["num_integration_steps"],
            baseline_info.num_integration_steps,
        )
        assert jnp.array_equal(
            metrics["num_trajectory_expansions"],
            baseline_info.num_trajectory_expansions,
        )
        assert bool(jnp.all(metrics["divergent"])) is expect_all_divergent
        if max_num_doublings == 1:
            assert jnp.all(metrics["num_trajectory_expansions"] == 1)


def test_interleaved_nuts_preserves_pytree_positions_and_nonzero_draw_indices() -> None:
    def tree_logdensity(position: Any) -> Any:
        return -0.5 * (
            jnp.sum(position["coefficient"] ** 2) + jnp.sum(position["noise"] ** 2)
        )

    positions = {
        "coefficient": jnp.asarray([[0.2], [1.0]]),
        "noise": jnp.asarray([[0.1, -0.7], [0.5, 0.4]]),
    }
    states = jax.vmap(lambda position: nuts_init(position, tree_logdensity))(positions)
    step_sizes = jnp.asarray([0.25, 0.4])
    inverse_mass_matrices = jnp.asarray([[1.0, 0.8, 1.2], [0.7, 1.4, 0.9]])
    draw_keys = _draw_keys(202, num_chains=2, num_draws=4, start=7)
    baseline_states, (baseline_draws, baseline_info) = _run_sequential_nuts(
        tree_logdensity,
        states,
        draw_keys,
        step_sizes,
        inverse_mass_matrices,
        max_num_doublings=5,
    )
    final_states, samples, metrics, _ = build_interleaved_nuts_advancer(
        tree_logdensity,
        max_num_doublings=5,
    )(
        states,
        step_sizes,
        inverse_mass_matrices,
        draw_keys,
    )

    _assert_tree_close(samples, baseline_draws.position)
    _assert_tree_close(final_states, baseline_states)
    assert jnp.array_equal(
        metrics["num_integration_steps"],
        baseline_info.num_integration_steps,
    )
    assert jnp.array_equal(metrics["divergent"], baseline_info.is_divergent)


def test_dense_native_nuts_preserves_gaussian_pair_law() -> None:
    precision = jnp.asarray([[2.0, 1.1], [1.1, 1.5]])
    covariance = jnp.linalg.inv(precision)
    inverse_mass = jnp.asarray([[1.0, -0.55], [-0.55, 0.85]])
    metric = gaussian_euclidean_metric(inverse_mass)
    target = lambda x: -0.5 * x @ precision @ x
    kernel = build_nuts_kernel()
    n = 4096
    position_key, transition_key, momentum_key = jr.split(jr.key(627), 3)
    original = jr.normal(position_key, (n, 2)) @ jnp.linalg.cholesky(covariance).T
    keys = jr.split(transition_key, n)

    def one_step(key: jax.Array, x: jax.Array) -> jax.Array:
        return kernel(key, nuts_init(x, target), target, 0.37, metric, 5)[0].position

    updated = jax.jit(jax.vmap(one_step))(keys, original)
    momentum_keys = jr.split(momentum_key, n)
    momenta = jax.vmap(lambda key: metric.sample_momentum(key, original[0]))(
        momentum_keys
    )
    assert jnp.allclose(jnp.cov(momenta.T), jnp.linalg.inv(inverse_mass), atol=0.07)
    assert jnp.allclose(jnp.cov(updated.T), covariance, atol=0.07)
    assert bool(jnp.any(updated != original))
    # Detailed balance implies any antisymmetric statistic of the pair has zero mean.
    imbalance = jnp.sin(original[:, 0]) * jnp.cos(updated[:, 1]) - jnp.sin(
        updated[:, 0]
    ) * jnp.cos(original[:, 1])
    assert abs(float(jnp.mean(imbalance))) < 4.0 * float(jnp.std(imbalance)) / n**0.5


def test_hmc_rejects_infinite_target_and_zero_warmup_retains_step_size() -> None:
    def target(x: jax.Array) -> jax.Array:
        return jnp.where(jnp.linalg.norm(x) < 1e-8, -0.5 * jnp.vdot(x, x), jnp.inf)

    initial = jnp.zeros(2)
    state = nuts_init(initial, target)
    step = build_hmc_kernel()
    sampled, info = step(jr.key(17), state, target, 0.5, jnp.ones(2), 1)
    assert jnp.array_equal(sampled.position, initial)
    assert bool(info.is_divergent)
    assert float(info.acceptance_rate) == 0.0

    adapt = window_adaptation(
        "hmc", target, initial_step_size=0.125, num_integration_steps=1
    )
    result, _ = adapt.run(jr.key(17), initial, num_steps=0)
    assert jnp.allclose(result.parameters["step_size"], 0.125)


def test_mixed_precision_tree_keeps_leaf_dtypes_across_nuts_trajectory() -> None:
    initial = (jnp.zeros(1, dtype=jnp.float32), jnp.zeros(1, dtype=jnp.float64))

    def target(x: tuple[jax.Array, jax.Array]) -> jax.Array:
        return -0.5 * (jnp.sum(x[0] ** 2) + jnp.sum(x[1] ** 2))

    states, info = build_nuts_kernel()(
        jr.key(18), nuts_init(initial, target), target, jnp.asarray(0.2), jnp.ones(2), 3
    )
    assert states.position[0].dtype == jnp.float32
    assert states.position[1].dtype == jnp.float64
    assert not bool(info.is_divergent)
