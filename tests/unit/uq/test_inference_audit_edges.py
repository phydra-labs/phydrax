# Copyright © 2026 PHYDRA, Inc. All rights reserved.

import jax.numpy as jnp
import jax.random as jr
import pytest
from jax import Array

import phydrax as phx


def test_initial_design_refuses_insufficient_separation_before_observing() -> None:
    categorical = phx.optim.FiniteProductSpace(
        {"model": phx.optim.FiniteAxis(jnp.asarray([0.0]))}
    )
    domain = phx.uq.BayesianOptimizationDomain(categorical=categorical)
    calls: list[phx.uq.BayesianOptimizationPoint] = []

    def objective(point: phx.uq.BayesianOptimizationPoint) -> Array:
        calls.append(point)
        return jnp.asarray(0.0)

    problem = phx.uq.BayesianOptimizationProblem(objective, domain)
    plan = phx.uq.GaussianProcessBayesianOptimization(
        2,
        objective_surrogate=phx.uq.GaussianProcessLikelihoodState(
            kernel=phx.kernels.SquaredExponentialKernel(length_scale=0.5),
            noise_scale=0.05,
        ),
        initial_evaluations=2,
        fantasy_count=2,
    )

    with pytest.raises(
        ValueError, match="too few separated points for the initial design"
    ):
        phx.uq.bayesian_optimize(problem, plan, jr.key(10))
    assert not calls


@pytest.mark.parametrize("device_guard", [False, True], ids=["host", "device"])
def test_all_rejected_observations_do_not_call_physics_or_consume_proposal_keys(
    device_guard: bool,
) -> None:
    domain = phx.uq.BayesianOptimizationDomain(
        jnp.asarray([0.5]),
        lower_bounds=jnp.asarray([0.0]),
        upper_bounds=jnp.asarray([1.0]),
    )
    checked: list[Array] = []
    observed: list[Array] = []

    def admissible(point: phx.uq.BayesianOptimizationPoint) -> bool | Array:
        checked.append(point.encoded)
        return jnp.asarray(False) if device_guard else False

    def objective(point: phx.uq.BayesianOptimizationPoint, key: Array) -> Array:
        observed.append(point.encoded)
        return jr.normal(key, (2,))

    problem = phx.uq.MultiObjectiveBayesianOptimizationProblem(
        objective,
        domain,
        objective_names=("cost", "loss"),
        directions=("min", "min"),
        scales=jnp.ones((2,)),
        reference=jnp.full((2,), 3.0),
        validity=admissible,
    )
    kernel = phx.kernels.SquaredExponentialKernel(length_scale=0.5)
    objective_state = phx.uq.MultiOutputGaussianProcessLikelihoodState(
        kernel=phx.uq.IntrinsicCoregionalizationKernel(
            kernel,
            phx.uq.Coregionalization(
                jnp.ones((2, 1)),
                jnp.ones((2,)),
                output_names=problem.objective_names,
            ),
        ),
        noise_scale=jnp.full((2,), 0.05),
    )
    plan = phx.uq.GaussianProcessMultiObjectiveBayesianOptimization(
        3,
        objective_surrogate=objective_state,
        initial_evaluations=1,
        candidate_tuple_count=2,
        fantasy_count=2,
    )
    key = jr.key(13)
    after_design, _ = jr.split(key)
    after_evaluation, evaluation_key = jr.split(after_design)

    result = phx.uq.multiobjective_bayesian_optimize(problem, plan, key)

    assert len(checked) == result.evaluation_count == result.invalid_evaluation_count == 1
    assert not observed
    assert result.termination_reason == "no_valid_training_observations"
    assert result.fantasy_keys.size == result.candidate_keys.size == 0
    assert jnp.array_equal(jr.key_data(result.final_key), jr.key_data(after_evaluation))
    assert jnp.array_equal(
        jr.key_data(result.evaluation_keys[0]), jr.key_data(evaluation_key)
    )


@pytest.mark.parametrize("algorithm", ["sghmc", "psgld"])
def test_advanced_sgmcmc_replays_across_a_minibatch_epoch(algorithm: str) -> None:
    data = jnp.asarray([-0.5, 0.0, 0.5])
    source = phx.uq.ArrayMinibatchSource(data, batch_size=1, seed=19)
    space = phx.uq.ParameterSpace(jnp.zeros((1,)), priors=phx.uq.Normal(0.0, 1.0))

    def log_factors(position: Array, batch: phx.uq.LikelihoodBatch) -> Array:
        return -0.5 * jnp.square(jnp.asarray(batch.data) - position[0])

    problem = phx.uq.MinibatchPosteriorProblem(
        space, log_factors, num_factors=source.num_factors
    )
    key = jr.key(28)
    schedule = phx.uq.SGMCMCStepSchedule.constant(0.02)

    def sample(
        draws: int, continuation: phx.uq.AdvancedSGMCMCResult | None = None
    ) -> phx.uq.AdvancedSGMCMCResult:
        if algorithm == "sghmc":
            return phx.uq.sample_sghmc(
                problem,
                source,
                key=key,
                schedule=schedule,
                friction=0.3,
                num_chains=2,
                num_burnin=0,
                num_samples=draws,
                continuation=continuation,
            )
        return phx.uq.sample_psgld(
            problem,
            source,
            key=key,
            schedule=schedule,
            num_chains=2,
            num_burnin=0,
            num_samples=draws,
            continuation=continuation,
        )

    uninterrupted = sample(4)
    prefix = sample(2)
    suffix = sample(2, prefix)

    full_draws = uninterrupted.unconstrained_samples
    assert jnp.array_equal(prefix.unconstrained_samples, full_draws[:, :2])
    assert jnp.array_equal(suffix.unconstrained_samples, full_draws[:, 2:])
    assert not jnp.array_equal(full_draws[0], full_draws[1])
    assert suffix.final_update == 4
