from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import phydrax as phx


def test_ising_and_potts_constructors_preserve_declared_scores_and_cardinality() -> None:
    ising = phx.pgm.ising_factor_graph(
        jnp.asarray([0.2, -0.1]),
        jnp.asarray([[0, 1]]),
        jnp.asarray([0.4]),
    )
    states = jnp.asarray([[0, 0], [0, 1], [1, 0], [1, 1]])
    spins = 2 * states - 1
    expected = 0.2 * spins[:, 0] - 0.1 * spins[:, 1] + 0.4 * spins[:, 0] * spins[:, 1]

    assert jnp.allclose(phx.pgm.factor_graph_log_score(ising, states), expected)

    cardinality = 300
    unary = jnp.zeros((1, cardinality)).at[0, 280].set(5.0)
    potts = phx.pgm.potts_factor_graph(
        unary,
        jnp.zeros((0, 2), dtype=jnp.int32),
        jnp.zeros((0, cardinality, cardinality)),
    )
    exact = phx.pgm.enumerate_factor_graph(potts, max_configurations=cardinality)

    assert exact.map_assignment.dtype == jnp.int32
    assert int(exact.map_assignment[0]) == 280


def test_logical_and_cardinality_factors_match_declared_hard_semantics() -> None:
    variables = phx.pgm.DiscreteVariableGroup("x", shape=(3,), num_states=2)
    logical = phx.pgm.LogicalFactorGroup(
        (
            phx.pgm.VariableSelection(variables, [0]),
            phx.pgm.VariableSelection(variables, [1]),
        ),
        phx.pgm.VariableSelection(variables, [2]),
        kind="or",
    )
    cardinality = phx.pgm.BinaryCardinalityFactorGroup(
        (
            phx.pgm.VariableSelection(variables, [0]),
            phx.pgm.VariableSelection(variables, [1]),
        ),
        jnp.asarray([[-jnp.inf, 0.0, -jnp.inf]]),
    )
    graph = phx.pgm.DiscreteFactorGraph((variables,), (logical, cardinality))

    assert jnp.isfinite(phx.pgm.factor_graph_log_score(graph, jnp.asarray([1, 0, 1])))
    assert jnp.isneginf(phx.pgm.factor_graph_log_score(graph, jnp.asarray([1, 1, 1])))
    assert jnp.isneginf(phx.pgm.factor_graph_log_score(graph, jnp.asarray([1, 0, 0])))


def test_factor_graph_moments_return_empirical_configuration_probabilities() -> None:
    graph = phx.pgm.ising_factor_graph(
        jnp.zeros((2,)),
        jnp.asarray([[0, 1]]),
        jnp.asarray([0.0]),
    )
    moments = phx.pgm.factor_graph_moments(
        graph,
        jnp.asarray([[0, 0], [0, 1], [0, 1], [1, 1]]),
    )

    assert moments[0].shape == (2, 2)
    assert moments[1].shape == (1, 2, 2)
    assert jnp.allclose(moments[1][0], jnp.asarray([[0.25, 0.5], [0.0, 0.25]]))

    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError),
        match="outside graph support",
    ):
        phx.pgm.factor_graph_moments(graph, jnp.asarray([[0, 2]]))


def test_cardinality_cavity_gradient_matches_dense_enumeration_with_impossible_counts() -> (
    None
):
    from itertools import product

    from phydrax.pgm._structured_messages import cardinality_factor_messages

    variables = phx.pgm.DiscreteVariableGroup("nodes", shape=(4,), num_states=2)
    selections = tuple(phx.pgm.VariableSelection(variables, [i]) for i in range(4))
    policy = jnp.asarray([[-jnp.inf, 0.4, -0.7, 0.1, -jnp.inf]])
    group = phx.pgm.BinaryCardinalityFactorGroup(selections, policy)
    incoming = jnp.asarray([[0.0, 0.2], [0.3, -0.7], [0.4, 0.2], [1.2, -0.1]])

    def structured(values: jax.Array) -> jax.Array:
        return cardinality_factor_messages(
            group, tuple(v[None, :] for v in values), mode="sum"
        )[0][0, 1]

    states = jnp.asarray(tuple(product((0, 1), repeat=3)), dtype=jnp.int32)

    def reference(values: jax.Array) -> jax.Array:
        scores = jnp.sum(values[jnp.arange(1, 4)[None, :], states], axis=1)
        total = jnp.sum(states, axis=1)
        logits = jnp.stack(
            [jax.scipy.special.logsumexp(scores + policy[0, total + i]) for i in (0, 1)]
        )
        return (logits - jnp.max(logits))[1]

    assert jnp.allclose(structured(incoming), reference(incoming))
    assert jnp.allclose(
        jax.grad(structured)(incoming), jax.grad(reference)(incoming), atol=1e-12
    )


def test_exact_likelihood_and_contrastive_divergence_have_correct_values_and_gradients() -> (
    None
):
    variables = phx.pgm.DiscreteVariableGroup("x", shape=(1,), num_states=2)
    factor = phx.pgm.DenseTableFactorGroup(
        (phx.pgm.VariableSelection.all(variables),),
        jnp.asarray([[0.2, -0.3]]),
    )
    graph = phx.pgm.DiscreteFactorGraph((variables,), (factor,))
    exact = phx.pgm.enumerate_factor_graph(graph)
    objective, diagnostics = phx.pgm.exact_factor_graph_negative_log_likelihood(
        graph,
        jnp.asarray([[0], [0], [1]]),
        exact,
    )
    expected = exact.log_normalizer - (0.2 + 0.2 - 0.3) / 3

    assert objective == pytest.approx(float(expected))
    assert diagnostics.valid

    cd, cd_diagnostics = phx.pgm.contrastive_divergence_loss(
        graph,
        jnp.asarray([[0], [0]]),
        jnp.asarray([[1], [1]]),
    )
    assert cd == pytest.approx(-0.5)
    assert cd_diagnostics.valid

    base = factor.log_potentials

    def loss(table: Any) -> Any:
        updated_graph = eqx.tree_at(
            lambda value: value.factor_groups[0].log_potentials,
            graph,
            table,
        )
        updated_exact = phx.pgm.enumerate_factor_graph(updated_graph)
        return phx.pgm.exact_factor_graph_negative_log_likelihood(
            updated_graph,
            jnp.asarray([[0]]),
            updated_exact,
        )[0]

    gradient = jax.grad(loss)(base)
    expected_gradient = exact.factor_probabilities[0] - jnp.asarray([[1.0, 0.0]])
    assert jnp.allclose(gradient, expected_gradient, atol=1e-10)

    stale_graph = eqx.tree_at(
        lambda value: value.factor_groups[0].log_potentials,
        graph,
        factor.log_potentials + jnp.asarray([[1.0, 0.0]]),
    )
    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError),
        match="numeric factors",
    ):
        phx.pgm.exact_factor_graph_negative_log_likelihood(
            stale_graph,
            jnp.asarray([[0]]),
            exact,
        )

    other_variables = phx.pgm.DiscreteVariableGroup("y", shape=(1,), num_states=2)
    other_graph = phx.pgm.DiscreteFactorGraph(
        (other_variables,),
        (
            phx.pgm.DenseTableFactorGroup(
                (phx.pgm.VariableSelection.all(other_variables),),
                factor.log_potentials,
            ),
        ),
    )
    with pytest.raises(ValueError, match="another graph structure"):
        phx.pgm.exact_factor_graph_negative_log_likelihood(
            other_graph,
            jnp.asarray([[0]]),
            exact,
        )
