#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import optax

import phydrax as phx
import phydrax.ein as ein
from benchmarks._runtime import (
    measure_lower_and_compile,
    measure_repeated,
    measure_synchronized,
)
from phydrax.axes import AxisArray
from phydrax.optim import adam
from phydrax.uq._conditional_moments import _condition_affine_gaussian_diagonal

from .configuration import BenchmarkConfiguration
from .gravitational_waves import GRAVITATIONAL_WAVE_SCENARIOS
from .report import Metric, metric, ScenarioResult


Scenario = Callable[[BenchmarkConfiguration, int], ScenarioResult]


def _timed_call(function: Callable[[], Any]) -> tuple[Any, float]:
    return measure_synchronized(function)


def _jit_timings(
    function: Callable[..., Any],
    *args: Any,
    repetitions: int,
) -> tuple[float, float, float]:
    jitted = jax.jit(function)
    compiled, compilation = measure_lower_and_compile(
        lambda: jitted.lower(*args),
        lambda lowered: lowered.compile(),
    )
    _, first_execution_seconds = measure_synchronized(lambda: compiled(*args))
    _, steady = measure_repeated(
        lambda: compiled(*args),
        warmup=0,
        repeats=int(repetitions),
    )
    compile_seconds = compilation.lowering_seconds + compilation.compilation_seconds
    return (
        compile_seconds + first_execution_seconds,
        compile_seconds,
        # ty: ignore[invalid-argument-type]
        float(steady.median_seconds),
    )


def _performance_metrics(
    *,
    wall_seconds: float,
    cold_seconds: float,
    compile_seconds: float,
    execution_seconds: float,
    sample_memory_bytes: int | float = 0,
) -> dict[str, Metric]:
    return {
        "wall_seconds": metric(wall_seconds, "performance", unit="s"),
        "forward_cold_seconds": metric(cold_seconds, "performance", unit="s"),
        "forward_compile_seconds": metric(compile_seconds, "performance", unit="s"),
        "forward_execute_seconds": metric(execution_seconds, "performance", unit="s"),
        "sample_memory_bytes": metric(sample_memory_bytes, "performance", unit="byte"),
    }


def _convergence_limits(configuration: BenchmarkConfiguration) -> tuple[float, float]:
    if configuration.profile == "smoke":
        return 1.08, 30.0
    return 1.03, 400.0


def _binomial_bounds(nominal: float, count: int, *, standard_errors: float = 4.0) -> Any:
    standard_error = math.sqrt(nominal * (1.0 - nominal) / float(count))
    return (
        max(0.0, nominal - standard_errors * standard_error),
        min(1.0, nominal + standard_errors * standard_error),
    )


def _calibration_statistics(
    *,
    mean: Any,
    scale: Any,
    truth: Any,
    observation_scale: float,
    key: Any,
    num_cases: int,
) -> dict[str, float]:
    mean_array = jnp.asarray(mean, dtype="float64")
    scale_array = jnp.maximum(
        jnp.asarray(scale, dtype="float64"), jnp.finfo(jnp.float64).eps
    )
    truth_array = jnp.asarray(truth, dtype="float64")
    targets = truth_array + observation_scale * jr.normal(
        key,
        (int(num_cases), *truth_array.shape),
    )
    standardized = (targets - mean_array) / scale_array
    coverage_90 = jnp.mean(jnp.abs(standardized) <= 1.6448536269514722)
    coverage_95 = jnp.mean(jnp.abs(standardized) <= 1.959963984540054)
    nll = jnp.mean(-phx.uq.GaussianLikelihood(scale_array).log_prob(mean_array, targets))
    crps = jnp.mean(phx.uq.gaussian_crps(mean_array, scale_array, targets))
    return {
        "coverage_90": float(coverage_90),
        "coverage_95": float(coverage_95),
        "nll": float(nll),
        "crps": float(crps),
    }


def _calibration_metrics(
    statistics: dict[str, float],
    *,
    num_cases: int,
) -> dict[str, Metric]:
    lower_90, upper_90 = _binomial_bounds(0.90, num_cases)
    lower_95, upper_95 = _binomial_bounds(0.95, num_cases)
    return {
        "predictive_coverage_90": metric(
            statistics["coverage_90"],
            "calibration",
            minimum=lower_90,
            maximum=upper_90,
        ),
        "predictive_coverage_95": metric(
            statistics["coverage_95"],
            "calibration",
            minimum=lower_95,
            maximum=upper_95,
        ),
        "predictive_nll": metric(statistics["nll"], "calibration"),
        "predictive_crps": metric(statistics["crps"], "calibration"),
    }


def _merge_chain_draws(samples: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda value: value.reshape((-1, *value.shape[2:])),
        samples,
    )


def _tree_nbytes(tree: Any) -> int:
    return sum(jnp.asarray(leaf).nbytes for leaf in jax.tree_util.tree_leaves(tree))


def _elliptic_solution(parameters: Any, *, num_interior: int = 31) -> Any:
    theta = jnp.asarray(parameters)
    spacing = 1.0 / float(num_interior + 1)
    interfaces = jnp.linspace(0.0, 1.0, num_interior + 1)
    conductivity = jnp.exp(theta[0] + theta[1] * interfaces)
    diagonal = (conductivity[:-1] + conductivity[1:]) / spacing**2
    upper = -conductivity[1:-1] / spacing**2
    matrix = jnp.diag(diagonal) + jnp.diag(upper, 1) + jnp.diag(upper, -1)
    return jnp.linalg.solve(matrix, jnp.ones(num_interior))


def elliptic_coefficient_inverse(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Recover a spatial log-conductivity from a differentiable elliptic solve."""
    started = time.perf_counter()
    root_key = jr.key(seed)
    data_key, calibration_key = jr.split(root_key)
    true_parameters = jnp.asarray([0.2, -0.55])
    true_solution = _elliptic_solution(true_parameters)
    sensor_indices = jnp.arange(1, true_solution.size, 3)
    observation_scale = 0.0025
    observations = true_solution[sensor_indices] + observation_scale * jr.normal(
        data_key,
        sensor_indices.shape,
    )
    likelihood = phx.uq.GaussianLikelihood(observation_scale)
    space = phx.uq.ParameterSpace(
        jnp.asarray([0.0, 0.0]),
        priors=phx.uq.Normal(0.0, 1.0),
    )
    problem = phx.uq.PosteriorProblem(
        space,
        lambda parameters: jnp.sum(
            likelihood.log_prob(
                _elliptic_solution(parameters)[sensor_indices],
                observations,
            )
        ),
    )
    cold, compile_seconds, execute = _jit_timings(
        _elliptic_solution,
        true_parameters,
        repetitions=configuration.jit_warm_repetitions,
    )
    mode, map_seconds = _timed_call(
        lambda: phx.uq.find_map(problem, gradient_tolerance=1e-6)
    )
    nuts, nuts_seconds = _timed_call(
        lambda: phx.uq.sample_nuts(
            problem,
            key=jr.fold_in(root_key, 1),
            num_chains=configuration.num_chains,
            num_warmup=configuration.num_warmup,
            num_samples=configuration.num_draws,
            initial_step_size=0.08,
            target_acceptance_rate=0.9,
            max_num_doublings=8,
            chain_method="vectorized",
        )
    )
    max_rhat, min_ess = _convergence_limits(configuration)
    convergence = nuts.convergence_report(
        max_rhat=max_rhat,
        min_bulk_ess=min_ess,
        min_tail_ess=min_ess,
    )
    flat_parameters = _merge_chain_draws(nuts.samples)
    solution_samples = jax.vmap(_elliptic_solution)(flat_parameters)
    prediction_mean = jnp.mean(solution_samples, axis=0)
    prediction_scale = jnp.sqrt(
        jnp.var(solution_samples, axis=0, ddof=1) + observation_scale**2
    )
    calibration = _calibration_statistics(
        mean=prediction_mean,
        scale=prediction_scale,
        truth=true_solution,
        observation_scale=observation_scale,
        key=calibration_key,
        num_cases=configuration.calibration_cases,
    )
    lower_90 = jnp.quantile(flat_parameters, 0.05, axis=0)
    upper_90 = jnp.quantile(flat_parameters, 0.95, axis=0)
    lower_95 = jnp.quantile(flat_parameters, 0.025, axis=0)
    upper_95 = jnp.quantile(flat_parameters, 0.975, axis=0)
    metrics = {
        "map_parameter_rmse": metric(
            jnp.sqrt(jnp.mean((mode.parameters - true_parameters) ** 2)),
            "accuracy",
            maximum=0.12,
        ),
        "posterior_parameter_rmse": metric(
            jnp.sqrt(
                jnp.mean((jnp.mean(flat_parameters, axis=0) - true_parameters) ** 2)
            ),
            "accuracy",
            maximum=0.12,
        ),
        "field_rmse": metric(
            jnp.sqrt(jnp.mean((prediction_mean - true_solution) ** 2)),
            "accuracy",
            maximum=0.006,
        ),
        "parameter_coverage_90": metric(
            jnp.mean((true_parameters >= lower_90) & (true_parameters <= upper_90)),
            "calibration",
            minimum=0.5,
        ),
        "parameter_coverage_95": metric(
            jnp.mean((true_parameters >= lower_95) & (true_parameters <= upper_95)),
            "calibration",
            minimum=0.5,
        ),
        "max_rhat": metric(nuts.diagnostics.max_rhat, "convergence", maximum=max_rhat),
        "min_bulk_ess": metric(
            nuts.diagnostics.min_bulk_ess,
            "convergence",
            minimum=min_ess,
        ),
        "min_tail_ess": metric(
            nuts.diagnostics.min_tail_ess,
            "convergence",
            minimum=min_ess,
        ),
        "divergence_count": metric(
            nuts.diagnostics.divergence_count,
            "convergence",
            maximum=0.0,
        ),
        "map_seconds": metric(map_seconds, "performance", unit="s"),
        "nuts_seconds": metric(nuts_seconds, "performance", unit="s"),
        "samples_per_second": metric(
            nuts.samples_per_second,
            "performance",
            unit="sample/s",
        ),
        **_calibration_metrics(
            calibration,
            num_cases=configuration.calibration_cases,
        ),
        **_performance_metrics(
            wall_seconds=time.perf_counter() - started,
            cold_seconds=cold,
            compile_seconds=compile_seconds,
            execution_seconds=execute,
            sample_memory_bytes=nuts.sample_memory_bytes,
        ),
    }
    return ScenarioResult(
        name="elliptic_coefficient_inverse",
        description=elliptic_coefficient_inverse.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "equation": "-d/dx(k(x) du/dx) = 1",
            "conductivity": "k(x)=exp(theta_0 + theta_1 x)",
            "num_interior": true_solution.size,
            "num_sensors": sensor_indices.size,
            "calibration_cases": configuration.calibration_cases,
            "convergence_report_passed": convergence.passed,
        },
    )


def nonlinear_transformed_ode(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Compare NUTS, Laplace, and Pathfinder on a positive-rate decay inverse."""
    started = time.perf_counter()
    root_key = jr.key(seed)
    data_key, calibration_key = jr.split(root_key)
    sensor_time = jnp.linspace(0.0, 2.0, 30)
    query_time = jnp.linspace(0.0, 2.5, 41)
    true_amplitude = 1.7
    true_rate = 0.8
    observation_scale = 0.03

    def forward(parameters: Any, locations: Any) -> Any:
        return parameters["amplitude"] * jnp.exp(-parameters["rate"] * locations)

    observations = forward(
        {"amplitude": true_amplitude, "rate": true_rate},
        sensor_time,
    ) + observation_scale * jr.normal(data_key, sensor_time.shape)
    space = phx.uq.ParameterSpace(
        {"amplitude": jnp.asarray(1.4), "rate": jnp.log(jnp.asarray(0.6))},
        priors={
            "amplitude": phx.uq.Normal(0.0, 3.0),
            "rate": phx.uq.LogNormal(jnp.log(0.8), 0.5),
        },
        bijectors={
            "amplitude": phx.uq.IdentityBijector(),
            "rate": phx.uq.ExpBijector(),
        },
    )
    likelihood = phx.uq.GaussianLikelihood(observation_scale)
    problem = phx.uq.PosteriorProblem(
        space,
        lambda parameters: jnp.sum(
            likelihood.log_prob(forward(parameters, sensor_time), observations)
        ),
        predict=lambda parameters, locations: AxisArray(
            forward(parameters, locations), dims=("time",)
        ),
    )
    timing_parameters = {"amplitude": jnp.asarray(1.7), "rate": jnp.asarray(0.8)}
    cold, compile_seconds, execute = _jit_timings(
        forward,
        timing_parameters,
        query_time,
        repetitions=configuration.jit_warm_repetitions,
    )
    mode, map_seconds = _timed_call(
        lambda: phx.uq.find_map(problem, gradient_tolerance=1e-7)
    )
    laplace, laplace_seconds = _timed_call(
        lambda: phx.uq.fit_laplace(problem, mode.position)
    )
    pathfinder, pathfinder_seconds = _timed_call(
        lambda: phx.uq.fit_pathfinder(
            problem,
            key=jr.fold_in(root_key, 2),
            num_samples=configuration.pathfinder_samples,
            num_elbo_samples=min(200, configuration.pathfinder_samples),
            max_steps=60,
        )
    )
    nuts, nuts_seconds = _timed_call(
        lambda: phx.uq.sample_nuts(
            problem,
            key=jr.fold_in(root_key, 3),
            num_chains=configuration.num_chains,
            num_warmup=configuration.num_warmup,
            num_samples=configuration.num_draws,
            initial_step_size=0.05,
            target_acceptance_rate=0.9,
            max_num_doublings=8,
            chain_method="vectorized",
        )
    )
    max_rhat, min_ess = _convergence_limits(configuration)
    flat_amplitude = nuts.samples["amplitude"].reshape((-1,))
    flat_rate = nuts.samples["rate"].reshape((-1,))
    prediction_samples = flat_amplitude[:, None] * jnp.exp(
        -flat_rate[:, None] * query_time[None, :]
    )
    prediction_mean = jnp.mean(prediction_samples, axis=0)
    prediction_scale = jnp.sqrt(
        jnp.var(prediction_samples, axis=0, ddof=1) + observation_scale**2
    )
    truth = true_amplitude * jnp.exp(-true_rate * query_time)
    calibration = _calibration_statistics(
        mean=prediction_mean,
        scale=prediction_scale,
        truth=truth,
        observation_scale=observation_scale,
        key=calibration_key,
        num_cases=configuration.calibration_cases,
    )
    laplace_samples = laplace.sample(
        jr.fold_in(root_key, 4),
        num_samples=configuration.posterior_prediction_samples,
    )
    metrics = {
        "map_amplitude_error": metric(
            jnp.abs(mode.parameters["amplitude"] - true_amplitude),
            "accuracy",
            maximum=0.03,
        ),
        "map_rate_error": metric(
            jnp.abs(mode.parameters["rate"] - true_rate),
            "accuracy",
            maximum=0.03,
        ),
        "posterior_field_rmse": metric(
            jnp.sqrt(jnp.mean((prediction_mean - truth) ** 2)),
            "accuracy",
            maximum=0.01,
        ),
        "laplace_nuts_amplitude_delta": metric(
            jnp.abs(jnp.mean(laplace_samples["amplitude"]) - jnp.mean(flat_amplitude)),
            "accuracy",
            maximum=0.015,
        ),
        "laplace_nuts_rate_delta": metric(
            jnp.abs(jnp.mean(laplace_samples["rate"]) - jnp.mean(flat_rate)),
            "accuracy",
            maximum=0.015,
        ),
        "pathfinder_nuts_amplitude_delta": metric(
            jnp.abs(jnp.mean(pathfinder.samples["amplitude"]) - jnp.mean(flat_amplitude)),
            "accuracy",
            maximum=0.015,
        ),
        "pathfinder_nuts_rate_delta": metric(
            jnp.abs(jnp.mean(pathfinder.samples["rate"]) - jnp.mean(flat_rate)),
            "accuracy",
            maximum=0.015,
        ),
        "max_rhat": metric(nuts.diagnostics.max_rhat, "convergence", maximum=max_rhat),
        "min_bulk_ess": metric(
            nuts.diagnostics.min_bulk_ess, "convergence", minimum=min_ess
        ),
        "min_tail_ess": metric(
            nuts.diagnostics.min_tail_ess, "convergence", minimum=min_ess
        ),
        "divergence_count": metric(
            nuts.diagnostics.divergence_count, "convergence", maximum=0.0
        ),
        "map_seconds": metric(map_seconds, "performance", unit="s"),
        "laplace_seconds": metric(laplace_seconds, "performance", unit="s"),
        "pathfinder_seconds": metric(pathfinder_seconds, "performance", unit="s"),
        "nuts_seconds": metric(nuts_seconds, "performance", unit="s"),
        **_calibration_metrics(calibration, num_cases=configuration.calibration_cases),
        **_performance_metrics(
            wall_seconds=time.perf_counter() - started,
            cold_seconds=cold,
            compile_seconds=compile_seconds,
            execution_seconds=execute,
            sample_memory_bytes=(
                nuts.sample_memory_bytes
                + _tree_nbytes(laplace_samples)
                + pathfinder.sample_memory_bytes
            ),
        ),
    }
    return ScenarioResult(
        name="nonlinear_transformed_ode",
        description=nonlinear_transformed_ode.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "model": "amplitude * exp(-rate * time)",
            "positive_parameter_bijector": "ExpBijector",
            "calibration_cases": configuration.calibration_cases,
        },
    )


def neural_selected_subspace(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Infer an explicitly selected neural last layer with structured GGN Laplace."""
    started = time.perf_counter()
    root_key = jr.key(seed)
    data_key, calibration_key = jr.split(root_key)
    sensor_x = jnp.linspace(-1.0, 1.0, 36)
    query_x = jnp.linspace(-1.2, 1.2, 49)
    observation_scale = 0.04
    model = {
        "features": {
            "bias": jnp.asarray([-0.3, 0.1, 0.25, -0.15]),
            "weight": jnp.asarray([-2.0, -0.7, 0.8, 1.9]),
        },
        "head": {
            "bias": jnp.asarray(0.0),
            "weight": jnp.zeros(4),
        },
    }
    true_model = {
        **model,
        "head": {
            "bias": jnp.asarray(0.12),
            "weight": jnp.asarray([0.7, -1.0, 0.45, 0.8]),
        },
    }
    subspace = phx.nn.parameters.ParameterSubspace.from_subtree_paths(
        model, ("['head']",)
    )

    def full_forward(full_model: Any, locations: Any) -> Any:
        hidden = jnp.tanh(
            locations[:, None] * full_model["features"]["weight"][None, :]
            + full_model["features"]["bias"][None, :]
        )
        return hidden @ full_model["head"]["weight"] + full_model["head"]["bias"]

    def selected_forward(selected: Any, locations: Any) -> Any:
        return full_forward(subspace.reconstruct(selected), locations)

    sensor_truth = full_forward(true_model, sensor_x)
    observations = sensor_truth + observation_scale * jr.normal(data_key, sensor_x.shape)
    priors = jax.tree_util.tree_map(
        lambda _: phx.uq.Normal(0.0, 2.0),
        subspace.initial,
    )
    space = phx.uq.ParameterSpace(subspace.initial, priors=priors)

    def normalized_residual(selected: Any) -> Any:
        return (selected_forward(selected, sensor_x) - observations) / observation_scale

    problem = phx.uq.PosteriorProblem(
        space,
        lambda selected: -0.5 * jnp.sum(normalized_residual(selected) ** 2),
        gauss_newton_residual=normalized_residual,
    )
    cold, compile_seconds, execute = _jit_timings(
        selected_forward,
        subspace.initial,
        query_x,
        repetitions=configuration.jit_warm_repetitions,
    )
    mode, map_seconds = _timed_call(
        lambda: phx.uq.find_map(problem, gradient_tolerance=1e-6)
    )
    structured, laplace_seconds = _timed_call(
        lambda: phx.uq.fit_laplace(
            problem,
            mode.position,
            curvature="full",
            likelihood_curvature="ggn",
        )
    )
    nuts, nuts_seconds = _timed_call(
        lambda: phx.uq.sample_nuts(
            problem,
            key=jr.fold_in(root_key, 1),
            num_chains=configuration.num_chains,
            num_warmup=configuration.num_warmup,
            num_samples=configuration.num_draws,
            initial_step_size=0.08,
            target_acceptance_rate=0.9,
            max_num_doublings=8,
            chain_method="vectorized",
        )
    )
    flat_selected = _merge_chain_draws(nuts.samples)
    prediction_samples = jax.vmap(lambda selected: selected_forward(selected, query_x))(
        flat_selected
    )
    prediction_mean = jnp.mean(prediction_samples, axis=0)
    prediction_scale = jnp.sqrt(
        jnp.var(prediction_samples, axis=0, ddof=1) + observation_scale**2
    )
    truth = full_forward(true_model, query_x)
    calibration = _calibration_statistics(
        mean=prediction_mean,
        scale=prediction_scale,
        truth=truth,
        observation_scale=observation_scale,
        key=calibration_key,
        num_cases=configuration.calibration_cases,
    )
    laplace_draws = structured.sample(
        jr.fold_in(root_key, 2),
        num_samples=configuration.posterior_prediction_samples,
    )
    laplace_prediction = jax.vmap(lambda selected: selected_forward(selected, query_x))(
        laplace_draws
    )
    posterior_selected_mean = jax.tree_util.tree_map(
        lambda value: jnp.mean(value, axis=0),
        flat_selected,
    )
    inferred_model = subspace.reconstruct(posterior_selected_mean)
    max_rhat, min_ess = _convergence_limits(configuration)
    metrics = {
        "selected_dimension": metric(
            subspace.total_dimension,
            "diagnostic",
            minimum=5.0,
            maximum=5.0,
        ),
        "last_layer_parameter_rmse": metric(
            jnp.sqrt(
                (
                    jnp.sum(
                        (inferred_model["head"]["weight"] - true_model["head"]["weight"])
                        ** 2
                    )
                    + (inferred_model["head"]["bias"] - true_model["head"]["bias"]) ** 2
                )
                / 5.0
            ),
            "diagnostic",
        ),
        "posterior_field_rmse": metric(
            jnp.sqrt(jnp.mean((prediction_mean - truth) ** 2)),
            "accuracy",
            maximum=0.035,
        ),
        "structured_nuts_field_delta": metric(
            jnp.sqrt(
                jnp.mean((jnp.mean(laplace_prediction, axis=0) - prediction_mean) ** 2)
            ),
            "accuracy",
            maximum=0.012,
        ),
        "max_rhat": metric(nuts.diagnostics.max_rhat, "convergence", maximum=max_rhat),
        "min_bulk_ess": metric(
            nuts.diagnostics.min_bulk_ess, "convergence", minimum=min_ess
        ),
        "min_tail_ess": metric(
            nuts.diagnostics.min_tail_ess, "convergence", minimum=min_ess
        ),
        "divergence_count": metric(
            nuts.diagnostics.divergence_count, "convergence", maximum=0.0
        ),
        "map_seconds": metric(map_seconds, "performance", unit="s"),
        "structured_laplace_seconds": metric(laplace_seconds, "performance", unit="s"),
        "nuts_seconds": metric(nuts_seconds, "performance", unit="s"),
        **_calibration_metrics(calibration, num_cases=configuration.calibration_cases),
        **_performance_metrics(
            wall_seconds=time.perf_counter() - started,
            cold_seconds=cold,
            compile_seconds=compile_seconds,
            execution_seconds=execute,
            sample_memory_bytes=(
                nuts.sample_memory_bytes + structured.approximate_memory_bytes
            ),
        ),
    }
    return ScenarioResult(
        name="neural_selected_subspace",
        description=neural_selected_subspace.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "subspace_leaf_paths": list(subspace.leaf_paths),
            "curvature": structured.curvature,
            "likelihood_curvature": structured.likelihood_curvature,
            "calibration_cases": configuration.calibration_cases,
        },
    )


def multimodal_tempered_inference(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Require tempered SMC to preserve both modes that local Pathfinder misses."""
    started = time.perf_counter()
    root_key = jr.key(seed)
    prior_scale = 3.0
    likelihood_scale = 0.3
    mode_location = 2.0
    component_variance = 1.0 / (1.0 / likelihood_scale**2 + 1.0 / prior_scale**2)
    component_mean = component_variance * mode_location / likelihood_scale**2
    expected_variance = component_variance + component_mean**2

    def log_likelihood(value: Any) -> Any:
        return jsp.special.logsumexp(
            jnp.stack(
                [
                    -0.5 * ((value - mode_location) / likelihood_scale) ** 2,
                    -0.5 * ((value + mode_location) / likelihood_scale) ** 2,
                ]
            )
        )

    problem = phx.uq.PosteriorProblem(
        phx.uq.ParameterSpace(
            jnp.asarray(1.8),
            priors=phx.uq.Normal(0.0, prior_scale),
        ),
        log_likelihood,
    )
    cold, compile_seconds, execute = _jit_timings(
        log_likelihood,
        jnp.asarray(1.0),
        repetitions=configuration.jit_warm_repetitions,
    )
    smc, smc_seconds = _timed_call(
        lambda: phx.uq.sample_tempered_smc(
            problem,
            key=jr.fold_in(root_key, 1),
            num_particles=configuration.smc_particles,
            target_ess=0.8,
            num_mcmc_steps=5,
            step_size=0.15,
            num_integration_steps=8,
        )
    )
    pathfinder, pathfinder_seconds = _timed_call(
        lambda: phx.uq.fit_pathfinder(
            problem,
            key=jr.fold_in(root_key, 2),
            num_samples=configuration.pathfinder_samples,
            num_elbo_samples=min(200, configuration.pathfinder_samples),
            max_steps=50,
        )
    )
    positive_mass = jnp.mean(smc.samples > 0.0)
    local_positive_mass = jnp.mean(pathfinder.samples > 0.0)
    metrics = {
        "positive_mode_mass": metric(
            positive_mass,
            "accuracy",
            minimum=0.40,
            maximum=0.60,
        ),
        "posterior_mean_error": metric(
            jnp.abs(jnp.mean(smc.samples)),
            "accuracy",
            maximum=0.22,
        ),
        "posterior_variance_relative_error": metric(
            jnp.abs(jnp.var(smc.samples) - expected_variance) / expected_variance,
            "accuracy",
            maximum=0.12,
        ),
        "pathfinder_single_mode_mass": metric(
            jnp.maximum(local_positive_mass, 1.0 - local_positive_mass),
            "diagnostic",
            minimum=0.95,
        ),
        "final_temperature": metric(
            smc.temperatures[-1],
            "convergence",
            minimum=1.0,
            maximum=1.0,
        ),
        "max_divergence_rate": metric(
            jnp.max(smc.divergence_rates),
            "convergence",
            maximum=0.01,
        ),
        "minimum_relative_ess": metric(
            jnp.min(smc.effective_sample_sizes[1:]) / configuration.smc_particles,
            "convergence",
            minimum=0.35,
        ),
        "unique_initial_particle_fraction": metric(
            smc.num_unique_initial_particles / configuration.smc_particles,
            "convergence",
            minimum=0.15,
        ),
        "tempering_steps": metric(
            smc.num_tempering_steps,
            "diagnostic",
            minimum=2.0,
        ),
        "smc_seconds": metric(smc_seconds, "performance", unit="s"),
        "pathfinder_seconds": metric(pathfinder_seconds, "performance", unit="s"),
        **_performance_metrics(
            wall_seconds=time.perf_counter() - started,
            cold_seconds=cold,
            compile_seconds=compile_seconds,
            execution_seconds=execute,
            sample_memory_bytes=(
                smc.sample_memory_bytes + pathfinder.sample_memory_bytes
            ),
        ),
    }
    return ScenarioResult(
        name="multimodal_tempered_inference",
        description=multimodal_tempered_inference.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "expected_modes": [-float(component_mean), float(component_mean)],
            "smc_particles": configuration.smc_particles,
            "resampling_method": smc.resampling_method,
        },
    )


def flow_assisted_multimodal(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Measure exact flow-assisted transport across represented posterior modes."""
    started = time.perf_counter()
    root_key = jr.key(seed)
    dimension = 4
    prior_scale = 4.0
    positive_weight = 0.7
    component_location = jnp.asarray([2.2, -1.8, 1.5, 2.0])
    likelihood_covariance = jnp.asarray(
        [
            [0.20, 0.04, 0.00, 0.02],
            [0.04, 0.16, 0.03, 0.00],
            [0.00, 0.03, 0.18, -0.02],
            [0.02, 0.00, -0.02, 0.22],
        ]
    )
    likelihood_precision = jnp.linalg.inv(likelihood_covariance)
    component_covariance = jnp.linalg.inv(
        likelihood_precision + jnp.eye(dimension) / prior_scale**2
    )
    component_mean = component_covariance @ likelihood_precision @ component_location
    exact_mean = (2.0 * positive_weight - 1.0) * component_mean
    exact_covariance = component_covariance + 4.0 * positive_weight * (
        1.0 - positive_weight
    ) * jnp.outer(component_mean, component_mean)

    def component_log_density(value: Any, location: Any) -> Any:
        difference = value - location
        return -0.5 * difference @ likelihood_precision @ difference

    def log_likelihood(value: Any) -> Any:
        return jsp.special.logsumexp(
            jnp.stack(
                (
                    jnp.log(1.0 - positive_weight)
                    + component_log_density(value, -component_location),
                    jnp.log(positive_weight)
                    + component_log_density(value, component_location),
                )
            )
        )

    problem = phx.uq.PosteriorProblem(
        phx.uq.ParameterSpace(
            jnp.zeros((dimension,)),
            priors=phx.uq.Normal(0.0, prior_scale),
        ),
        log_likelihood,
    )
    initial_signs = jnp.where(
        jnp.arange(configuration.num_chains) % 2 == 0,
        -1.0,
        1.0,
    )
    initial_positions = initial_signs[:, None] * component_mean[None, :]
    cold, compile_seconds, execute = _jit_timings(
        log_likelihood,
        component_mean,
        repetitions=configuration.jit_warm_repetitions,
    )
    nuts, nuts_seconds = _timed_call(
        lambda: phx.uq.sample_nuts(
            problem,
            key=jr.fold_in(root_key, 1),
            num_chains=configuration.num_chains,
            num_warmup=configuration.num_warmup,
            num_samples=configuration.num_draws,
            initial_positions=initial_positions,
            initial_step_size=0.12,
            target_acceptance_rate=0.9,
            max_num_doublings=8,
            chain_method="vectorized",
        )
    )
    flow_config = phx.uq.FlowNUTSConfig(
        num_adaptation_rounds=configuration.flow_adaptation_rounds,
        num_local_adaptation_steps=configuration.flow_local_adaptation_steps,
        num_global_adaptation_steps=configuration.flow_global_adaptation_steps,
        num_stabilization_steps=20,
        num_local_steps=configuration.flow_local_steps,
        num_global_steps=configuration.flow_global_steps,
        history_capacity_per_chain=configuration.flow_history_capacity,
        history_thinning=1,
        flow_layers=3,
        nn_width=32,
        nn_depth=2,
        learning_rate=1e-3,
        max_epochs=configuration.flow_epochs,
        max_patience=configuration.flow_epochs,
        batch_size=64,
        validation_fraction=0.2,
    )
    flow, flow_seconds = _timed_call(
        lambda: phx.uq.sample_flow_nuts(
            problem,
            key=jr.fold_in(root_key, 2),
            num_chains=configuration.num_chains,
            num_warmup=configuration.num_warmup,
            num_samples=configuration.num_draws,
            initial_positions=initial_positions,
            initial_step_size=0.12,
            target_acceptance_rate=0.9,
            max_num_doublings=8,
            config=flow_config,
            chain_method="vectorized",
        )
    )
    flat_flow = flow.samples.reshape((-1, dimension))
    flat_nuts = nuts.samples.reshape((-1, dimension))
    flow_positive = flat_flow @ component_mean > 0.0
    nuts_positive = flat_nuts @ component_mean > 0.0
    chain_modes = flow.samples @ component_mean > 0.0
    nuts_chain_modes = nuts.samples @ component_mean > 0.0
    flow_transitions = jnp.sum(
        chain_modes[:, 1:] != chain_modes[:, :-1],
        axis=1,
    )
    nuts_transitions = jnp.sum(
        nuts_chain_modes[:, 1:] != nuts_chain_modes[:, :-1],
        axis=1,
    )
    estimated_covariance = jnp.cov(flat_flow, rowvar=False)
    proposal_ess_fraction = flow.adaptation_proposal_ess[-1] / (
        configuration.num_chains * configuration.flow_global_adaptation_steps
    )
    max_rhat = 1.15 if configuration.profile == "smoke" else 1.05
    min_ess = 20.0 if configuration.profile == "smoke" else 200.0
    mode_mass_error = 0.15 if configuration.profile == "smoke" else 0.06
    mean_rmse = 0.30 if configuration.profile == "smoke" else 0.12
    covariance_error = 0.30 if configuration.profile == "smoke" else 0.15
    minimum_global_acceptance = 0.03 if configuration.profile == "smoke" else 0.05
    minimum_proposal_ess_fraction = 0.05 if configuration.profile == "smoke" else 0.10
    sample_count = configuration.num_chains * configuration.num_draws
    metrics = {
        "flow_mode_mass_error": metric(
            jnp.abs(jnp.mean(flow_positive) - positive_weight),
            "accuracy",
            maximum=mode_mass_error,
        ),
        "flow_posterior_mean_rmse": metric(
            jnp.sqrt(jnp.mean((jnp.mean(flat_flow, axis=0) - exact_mean) ** 2)),
            "accuracy",
            maximum=mean_rmse,
        ),
        "flow_covariance_relative_frobenius_error": metric(
            jnp.linalg.norm(estimated_covariance - exact_covariance)
            / jnp.linalg.norm(exact_covariance),
            "accuracy",
            maximum=covariance_error,
        ),
        "ordinary_nuts_mode_mass_error": metric(
            jnp.abs(jnp.mean(nuts_positive) - positive_weight),
            "diagnostic",
        ),
        "minimum_flow_mode_transitions_per_chain": metric(
            jnp.min(flow_transitions),
            "convergence",
            minimum=1.0,
        ),
        "minimum_nuts_mode_transitions_per_chain": metric(
            jnp.min(nuts_transitions),
            "diagnostic",
        ),
        "max_rhat": metric(
            flow.diagnostics.max_rhat,
            "convergence",
            maximum=max_rhat,
        ),
        "min_bulk_ess": metric(
            flow.diagnostics.min_bulk_ess,
            "convergence",
            minimum=min_ess,
        ),
        "divergence_count": metric(
            flow.diagnostics.divergence_count,
            "convergence",
            maximum=0.0,
        ),
        "global_acceptance_rate": metric(
            jnp.mean(flow.global_acceptance_rate),
            "convergence",
            minimum=minimum_global_acceptance,
        ),
        "proposal_ess_fraction": metric(
            proposal_ess_fraction,
            "diagnostic",
            minimum=minimum_proposal_ess_fraction,
        ),
        "nuts_seconds": metric(nuts_seconds, "performance", unit="s"),
        "flow_seconds": metric(flow_seconds, "performance", unit="s"),
        "flow_adaptation_seconds": metric(
            flow.adaptation_duration_seconds,
            "performance",
            unit="s",
        ),
        "flow_training_seconds": metric(
            sum(flow.flow_training_duration_seconds),
            "performance",
            unit="s",
        ),
        "flow_production_seconds": metric(
            flow.sampling_duration_seconds,
            "performance",
            unit="s",
        ),
        "flow_samples_per_second": metric(
            sample_count / flow.sampling_duration_seconds,
            "performance",
            unit="sample/s",
        ),
        "flow_min_bulk_ess_per_second": metric(
            flow.diagnostics.min_bulk_ess / flow_seconds,
            "performance",
            unit="1/s",
        ),
        "flow_parameter_memory_bytes": metric(
            flow.flow_parameter_memory_bytes,
            "performance",
            unit="byte",
        ),
        "flow_history_memory_bytes": metric(
            flow.history_memory_bytes,
            "performance",
            unit="byte",
        ),
        "production_global_target_evaluations": metric(
            sample_count * configuration.flow_global_steps,
            "performance",
        ),
        "production_local_integration_steps": metric(
            jnp.sum(flow.num_integration_steps),
            "performance",
        ),
        **_performance_metrics(
            wall_seconds=time.perf_counter() - started,
            cold_seconds=cold,
            compile_seconds=compile_seconds,
            execution_seconds=execute,
            sample_memory_bytes=(
                nuts.sample_memory_bytes
                + flow.sample_memory_bytes
                + flow.flow_parameter_memory_bytes
                + flow.history_memory_bytes
            ),
        ),
    }
    return ScenarioResult(
        name="flow_assisted_multimodal",
        description=flow_assisted_multimodal.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "dimension": dimension,
            "positive_mode_weight": positive_weight,
            "component_means": [
                (-component_mean).tolist(),
                component_mean.tolist(),
            ],
            "component_covariance": component_covariance.tolist(),
            "exact_mean": exact_mean.tolist(),
            "exact_covariance": exact_covariance.tolist(),
            "initial_positions": initial_positions.tolist(),
            "flow_config": flow_config.as_dict(),
        },
    )


def _poisson_basis(x: Any) -> Any:
    return 0.5 * x * (1.0 - x)


def _fit_pde_discrepancy_routes(
    baseline_problem: phx.uq.PosteriorProblem,
    fixed_problem: phx.uq.PosteriorProblem,
    sparse_problem: phx.uq.PosteriorProblem,
    joint_problem: phx.uq.PosteriorProblem,
    /,
) -> tuple[Any, ...]:
    baseline_mode, baseline_map_seconds = _timed_call(
        lambda: phx.uq.find_map(baseline_problem)
    )
    fixed_mode, fixed_map_seconds = _timed_call(lambda: phx.uq.find_map(fixed_problem))
    sparse_mode, sparse_map_seconds = _timed_call(lambda: phx.uq.find_map(sparse_problem))
    joint_mode, joint_map_seconds = _timed_call(
        lambda: phx.uq.find_map(joint_problem, gradient_tolerance=1e-5)
    )
    joint_laplace, joint_laplace_seconds = _timed_call(
        lambda: phx.uq.fit_laplace(
            joint_problem,
            joint_mode.position,
            damping=1e-6,
            stationarity_tolerance=1e-4,
        )
    )
    return (
        baseline_mode,
        fixed_mode,
        sparse_mode,
        joint_mode,
        joint_laplace,
        baseline_map_seconds,
        fixed_map_seconds,
        sparse_map_seconds,
        joint_map_seconds,
        joint_laplace_seconds,
    )


def _pde_identifiability(
    configuration: BenchmarkConfiguration,
    true_parameter: float,
    baseline_parameters_array: jax.Array,
    fixed_parameters_array: jax.Array,
    joint_parameters_array: jax.Array,
    baseline_nll: list[jax.Array],
    fixed_nll: list[jax.Array],
    baseline_crps: list[jax.Array],
    fixed_crps: list[jax.Array],
    fixed_coverage: list[jax.Array],
    joint_correlations: list[jax.Array],
    /,
) -> phx.uq.DiscrepancyIdentifiabilityReport:
    identifiability = phx.uq.discrepancy_identifiability_report(
        true_parameters=true_parameter,
        baseline_parameter_estimates=baseline_parameters_array,
        fixed_gp_parameter_estimates=fixed_parameters_array,
        joint_gp_parameter_estimates=joint_parameters_array,
        baseline_nll=jnp.stack(baseline_nll),
        fixed_gp_nll=jnp.stack(fixed_nll),
        baseline_crps=jnp.stack(baseline_crps),
        fixed_gp_crps=jnp.stack(fixed_crps),
        fixed_gp_coverage=jnp.stack(fixed_coverage),
        joint_parameter_gp_correlations=jnp.stack(joint_correlations),
        thresholds=phx.uq.DiscrepancyIdentifiabilityThresholds(
            min_repeats=configuration.gp_repeats,
        ),
    )
    return identifiability


class _PDERepeatBank(NamedTuple):
    baseline_parameters: list[jax.Array]
    fixed_parameters: list[jax.Array]
    joint_parameters: list[jax.Array]
    baseline_rmse: list[jax.Array]
    fixed_rmse: list[jax.Array]
    sparse_rmse: list[jax.Array]
    baseline_nll: list[jax.Array]
    fixed_nll: list[jax.Array]
    baseline_crps: list[jax.Array]
    fixed_crps: list[jax.Array]
    fixed_coverage: list[jax.Array]
    joint_correlations: list[jax.Array]
    sparse_exact_mean_delta: list[jax.Array]
    sparse_exact_variance_delta: list[jax.Array]
    exact_condition_stage_seconds: list[float]
    fitc_condition_stage_seconds: list[float]


def _record_pde_discrepancy_repeat(
    repeat_bank: _PDERepeatBank,
    baseline_mode: Any,
    fixed_mode: Any,
    sparse_mode: Any,
    joint_mode: Any,
    joint_laplace: phx.uq.LaplaceResult,
    exact_conditioner: Any,
    sparse_conditioner: Any,
    exact_gp: Any,
    sparse_gp: Any,
    observation_x: jax.Array,
    test_x: jax.Array,
    physical: Callable[[Any, Any], Any],
    truth: Callable[[Any], Any],
    likelihood: phx.uq.GaussianLikelihood,
    observation_scale: float,
    /,
) -> None:
    baseline_parameter = baseline_mode.parameters["parameter"]
    fixed_parameter = fixed_mode.parameters["parameter"]
    sparse_parameter = sparse_mode.parameters["parameter"]
    joint_parameter = joint_mode.parameters["parameter"]
    exact_condition, exact_condition_seconds = _timed_call(
        lambda: exact_conditioner.condition(
            exact_gp.residual(physical(fixed_parameter, observation_x))
        )
    )
    sparse_condition, sparse_condition_seconds = _timed_call(
        lambda: sparse_conditioner.condition(
            sparse_gp.residual(physical(sparse_parameter, observation_x))
        )
    )
    repeat_bank.exact_condition_stage_seconds.append(exact_condition_seconds)
    repeat_bank.fitc_condition_stage_seconds.append(sparse_condition_seconds)
    target = truth(test_x)
    baseline_mean = physical(baseline_parameter, test_x)
    fixed_mean = physical(fixed_parameter, test_x) + exact_condition.mean
    sparse_mean = physical(sparse_parameter, test_x) + sparse_condition.mean
    fixed_scale = jnp.sqrt(exact_condition.variance + observation_scale**2)
    interval_radius = 1.6448536269514722 * jnp.sqrt(exact_condition.variance)
    repeat_bank.baseline_parameters.append(baseline_parameter)
    repeat_bank.fixed_parameters.append(fixed_parameter)
    repeat_bank.joint_parameters.append(joint_parameter)
    repeat_bank.baseline_rmse.append(jnp.sqrt(jnp.mean((baseline_mean - target) ** 2)))
    repeat_bank.fixed_rmse.append(jnp.sqrt(jnp.mean((fixed_mean - target) ** 2)))
    repeat_bank.sparse_rmse.append(jnp.sqrt(jnp.mean((sparse_mean - target) ** 2)))
    repeat_bank.baseline_nll.append(jnp.mean(-likelihood.log_prob(baseline_mean, target)))
    repeat_bank.fixed_nll.append(
        jnp.mean(-phx.uq.GaussianLikelihood(fixed_scale).log_prob(fixed_mean, target))
    )
    repeat_bank.baseline_crps.append(
        jnp.mean(phx.uq.gaussian_crps(baseline_mean, observation_scale, target))
    )
    repeat_bank.fixed_crps.append(
        jnp.mean(phx.uq.gaussian_crps(fixed_mean, fixed_scale, target))
    )
    repeat_bank.fixed_coverage.append(
        jnp.mean(
            (target >= fixed_mean - interval_radius)
            & (target <= fixed_mean + interval_radius)
        )
    )
    paths = phx.nn.parameters.ParameterSubspace.array_leaf_paths(joint_mode.parameters)
    parameter_index = paths.index("['parameter']")
    gp_indices = jnp.asarray(
        [index for index, path in enumerate(paths) if path != "['parameter']"]
    )
    repeat_bank.joint_correlations.append(
        joint_laplace.physical_correlation()[parameter_index, gp_indices]
    )
    repeat_bank.sparse_exact_mean_delta.append(
        jnp.sqrt(jnp.mean((sparse_mean - fixed_mean) ** 2))
    )
    repeat_bank.sparse_exact_variance_delta.append(
        jnp.sqrt(jnp.mean((sparse_condition.variance - exact_condition.variance) ** 2))
    )


def _pde_accuracy_metrics(
    repeat_bank: _PDERepeatBank,
    true_parameter: float,
    baseline_parameters_array: jax.Array,
    fixed_parameters_array: jax.Array,
    joint_parameters_array: jax.Array,
    identifiability: phx.uq.DiscrepancyIdentifiabilityReport,
    /,
) -> dict[str, Metric]:
    baseline_bias = jnp.abs(jnp.mean(baseline_parameters_array) - true_parameter)
    fixed_bias = jnp.abs(jnp.mean(fixed_parameters_array) - true_parameter)
    joint_bias = jnp.abs(jnp.mean(joint_parameters_array) - true_parameter)
    mean_baseline_rmse = jnp.mean(jnp.stack(repeat_bank.baseline_rmse))
    mean_fixed_rmse = jnp.mean(jnp.stack(repeat_bank.fixed_rmse))
    mean_sparse_rmse = jnp.mean(jnp.stack(repeat_bank.sparse_rmse))
    return {
        "baseline_parameter_bias": metric(baseline_bias, "accuracy"),
        "fixed_gp_parameter_bias": metric(
            fixed_bias, "accuracy", maximum=0.75 * float(baseline_bias)
        ),
        "joint_gp_parameter_bias": metric(
            joint_bias, "accuracy", maximum=0.75 * float(baseline_bias)
        ),
        "baseline_field_rmse": metric(mean_baseline_rmse, "accuracy"),
        "fixed_gp_field_rmse": metric(
            mean_fixed_rmse, "accuracy", maximum=0.35 * float(mean_baseline_rmse)
        ),
        "sparse_gp_field_rmse": metric(
            mean_sparse_rmse, "accuracy", maximum=0.45 * float(mean_baseline_rmse)
        ),
        "sparse_exact_mean_rmse": metric(
            jnp.mean(jnp.stack(repeat_bank.sparse_exact_mean_delta)),
            "accuracy",
            maximum=0.02,
        ),
        "sparse_exact_variance_rmse": metric(
            jnp.mean(jnp.stack(repeat_bank.sparse_exact_variance_delta)),
            "accuracy",
            maximum=0.004,
        ),
        "nll_improvement": metric(
            identifiability.nll_improvement, "calibration", minimum=0.0
        ),
        "crps_improvement": metric(
            identifiability.crps_improvement, "calibration", minimum=0.0
        ),
        "latent_coverage_90": metric(
            identifiability.mean_coverage, "calibration", minimum=0.85
        ),
        "max_parameter_gp_correlation": metric(
            identifiability.max_abs_parameter_gp_correlation,
            "diagnostic",
            maximum=0.95,
        ),
        "identifiability_passed": metric(
            float(identifiability.passed),
            "diagnostic",
            minimum=1.0,
            maximum=1.0,
        ),
    }


class _PDETimingBank(NamedTuple):
    baseline_map_stage_seconds: list[float]
    fixed_exact_map_stage_seconds: list[float]
    sparse_fitc_map_stage_seconds: list[float]
    joint_hyperparameter_map_stage_seconds: list[float]
    joint_map_compilation_seconds: list[float]
    joint_map_execution_seconds: list[float]
    joint_map_steps: list[int]
    joint_map_objective_evaluations: list[int]
    joint_laplace_stage_seconds: list[float]


def _pde_runtime_metrics(
    configuration: BenchmarkConfiguration,
    timings: _PDETimingBank,
    repeat_bank: _PDERepeatBank,
    exact_storage: int,
    sparse_storage: int,
    exact_factor_build_seconds: float,
    fitc_factor_build_seconds: float,
    exact_conditioner_build_seconds: float,
    fitc_conditioner_build_seconds: float,
    cold: float,
    compile_seconds: float,
    execute: float,
    started: float,
    /,
) -> dict[str, Metric]:
    mean_reused_compilation_seconds = sum(timings.joint_map_compilation_seconds[1:]) / (
        len(timings.joint_map_compilation_seconds) - 1
    )
    compilation_reuse_ratio = mean_reused_compilation_seconds / max(
        timings.joint_map_compilation_seconds[0], 1e-12
    )
    return {
        "sparse_storage_ratio": metric(
            sparse_storage / exact_storage,
            "performance",
            maximum=0.75,
        ),
        "exact_factor_build_seconds": metric(exact_factor_build_seconds, "performance"),
        "fitc_factor_build_seconds": metric(fitc_factor_build_seconds, "performance"),
        "exact_conditioner_build_seconds": metric(
            exact_conditioner_build_seconds, "performance"
        ),
        "fitc_conditioner_build_seconds": metric(
            fitc_conditioner_build_seconds, "performance"
        ),
        "baseline_map_stage_seconds": metric(
            sum(timings.baseline_map_stage_seconds), "performance"
        ),
        "fixed_exact_map_stage_seconds": metric(
            sum(timings.fixed_exact_map_stage_seconds), "performance"
        ),
        "sparse_fitc_map_stage_seconds": metric(
            sum(timings.sparse_fitc_map_stage_seconds), "performance"
        ),
        "joint_hyperparameter_map_stage_seconds": metric(
            sum(timings.joint_hyperparameter_map_stage_seconds), "performance"
        ),
        "joint_map_first_compilation_seconds": metric(
            timings.joint_map_compilation_seconds[0], "performance"
        ),
        "joint_map_reused_compilation_seconds": metric(
            sum(timings.joint_map_compilation_seconds[1:]), "performance"
        ),
        "joint_map_mean_reused_compilation_seconds": metric(
            mean_reused_compilation_seconds, "performance"
        ),
        "joint_map_compilation_reuse_ratio": metric(
            compilation_reuse_ratio,
            "performance",
            maximum=0.1,
        ),
        "joint_map_execution_seconds": metric(
            sum(timings.joint_map_execution_seconds), "performance"
        ),
        "joint_map_max_steps": metric(max(timings.joint_map_steps), "performance"),
        "joint_map_total_objective_evaluations": metric(
            sum(timings.joint_map_objective_evaluations), "performance"
        ),
        "joint_map_converged_count": metric(
            len(timings.joint_map_steps),
            "diagnostic",
            minimum=configuration.gp_repeats,
            maximum=configuration.gp_repeats,
        ),
        "joint_laplace_stage_seconds": metric(
            sum(timings.joint_laplace_stage_seconds), "performance"
        ),
        "exact_condition_stage_seconds": metric(
            sum(repeat_bank.exact_condition_stage_seconds), "performance"
        ),
        "fitc_condition_stage_seconds": metric(
            sum(repeat_bank.fitc_condition_stage_seconds), "performance"
        ),
        **_performance_metrics(
            wall_seconds=time.perf_counter() - started,
            cold_seconds=cold,
            compile_seconds=compile_seconds,
            execution_seconds=execute,
            sample_memory_bytes=8 * (exact_storage + sparse_storage),
        ),
    }


def _prepare_pde_discrepancy_factors(
    observation_x: jax.Array,
    inducing_x: jax.Array,
    test_x: jax.Array,
    fixed_state: phx.uq.GaussianProcessLikelihoodState,
    /,
) -> tuple[Any, ...]:
    exact_factor, exact_factor_build_seconds = _timed_call(
        lambda: phx.uq.ExactGaussianProcessFactor(
            observation_x,
            state=fixed_state,
        )
    )
    sparse_factor, fitc_factor_build_seconds = _timed_call(
        lambda: phx.uq.SparseGaussianProcessFactor(
            observation_x,
            inducing_x,
            state=fixed_state,
        )
    )
    exact_conditioner, exact_conditioner_build_seconds = _timed_call(
        lambda: exact_factor.conditioner(test_x)
    )
    sparse_conditioner, fitc_conditioner_build_seconds = _timed_call(
        lambda: sparse_factor.conditioner(test_x)
    )
    exact_storage = exact_factor.factor_storage_elements
    sparse_storage = sparse_factor.factor_storage_elements
    return (
        exact_factor,
        exact_factor_build_seconds,
        sparse_factor,
        fitc_factor_build_seconds,
        exact_conditioner,
        exact_conditioner_build_seconds,
        sparse_conditioner,
        fitc_conditioner_build_seconds,
        exact_storage,
        sparse_storage,
    )


def _pde_hyperparameter_space(
    fixed_amplitude: float,
    fixed_length_scale: float,
    observation_scale: float,
    /,
) -> phx.uq.ParameterSpace:
    return phx.uq.ParameterSpace(
        {
            "parameter": jnp.asarray(1.0),
            "amplitude": jnp.log(jnp.asarray(fixed_amplitude)),
            "length_scale": jnp.log(jnp.asarray(fixed_length_scale)),
            "noise_scale": jnp.log(jnp.asarray(observation_scale)),
        },
        priors={
            "parameter": phx.uq.Normal(0.0, 3.0),
            "amplitude": phx.uq.LogNormal(jnp.log(fixed_amplitude), 0.5),
            "length_scale": phx.uq.LogNormal(jnp.log(fixed_length_scale), 0.5),
            "noise_scale": phx.uq.LogNormal(jnp.log(observation_scale), 0.3),
        },
        bijectors={
            "parameter": phx.uq.IdentityBijector(),
            "amplitude": phx.uq.ExpBijector(),
            "length_scale": phx.uq.ExpBijector(),
            "noise_scale": phx.uq.ExpBijector(),
        },
    )


def misspecified_pde_discrepancy(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Gate exact, sparse, and inferred GP corrections for an omitted PDE source."""
    started = time.perf_counter()
    root_key = jr.key(seed)
    observation_x = jnp.linspace(0.0, 1.0, 24)
    test_x = jnp.linspace(0.02, 0.98, 37)
    true_parameter = 1.2
    observation_scale = 0.03
    fixed_amplitude = 0.25
    fixed_length_scale = 0.22

    def physical(parameter: Any, locations: Any) -> Any:
        return parameter * locations

    def truth(locations: Any) -> Any:
        return physical(true_parameter, locations) + 0.3 * jnp.sin(jnp.pi * locations)

    def joint_physical_mean(parameters: Any) -> Any:
        return physical(parameters["parameter"], observation_x)

    def gp_state(amplitude: Any, length_scale: Any, noise_scale: Any) -> Any:
        return phx.uq.GaussianProcessLikelihoodState(
            kernel=phx.kernels.AmplitudeKernel(
                phx.kernels.Matern32Kernel(length_scale=length_scale),
                amplitude,
            ),
            noise_scale=noise_scale,
        )

    def joint_state(parameters: Any) -> Any:
        return gp_state(
            parameters["amplitude"],
            parameters["length_scale"],
            parameters["noise_scale"],
        )

    cold, compile_seconds, execute = _jit_timings(
        truth,
        test_x,
        repetitions=configuration.jit_warm_repetitions,
    )
    repeat_bank = _PDERepeatBank(
        baseline_parameters=[],
        fixed_parameters=[],
        joint_parameters=[],
        baseline_rmse=[],
        fixed_rmse=[],
        sparse_rmse=[],
        baseline_nll=[],
        fixed_nll=[],
        baseline_crps=[],
        fixed_crps=[],
        fixed_coverage=[],
        joint_correlations=[],
        sparse_exact_mean_delta=[],
        sparse_exact_variance_delta=[],
        exact_condition_stage_seconds=[],
        fitc_condition_stage_seconds=[],
    )
    inducing_indices = jnp.round(jnp.linspace(0, observation_x.size - 1, 9)).astype(
        jnp.int32
    )
    inducing_x = observation_x[inducing_indices]
    timings = _PDETimingBank(
        baseline_map_stage_seconds=[],
        fixed_exact_map_stage_seconds=[],
        sparse_fitc_map_stage_seconds=[],
        joint_hyperparameter_map_stage_seconds=[],
        joint_map_compilation_seconds=[],
        joint_map_execution_seconds=[],
        joint_map_steps=[],
        joint_map_objective_evaluations=[],
        joint_laplace_stage_seconds=[],
    )
    likelihood = phx.uq.GaussianLikelihood(observation_scale)
    fixed_state = gp_state(
        fixed_amplitude,
        fixed_length_scale,
        observation_scale,
    )
    (
        exact_factor,
        exact_factor_build_seconds,
        sparse_factor,
        fitc_factor_build_seconds,
        exact_conditioner,
        exact_conditioner_build_seconds,
        sparse_conditioner,
        fitc_conditioner_build_seconds,
        exact_storage,
        sparse_storage,
    ) = _prepare_pde_discrepancy_factors(
        observation_x,
        inducing_x,
        test_x,
        fixed_state,
    )

    for repeat in range(configuration.gp_repeats):
        observations = truth(observation_x) + observation_scale * jr.normal(
            jr.fold_in(root_key, repeat), observation_x.shape
        )
        exact_gp = phx.uq.ExactGaussianProcessDiscrepancy(
            observation_x,
            observations,
        )
        sparse_gp = phx.uq.SparseGaussianProcessDiscrepancy(
            observation_x,
            observations,
            inducing_x,
        )
        physical_space = phx.uq.ParameterSpace(
            {"parameter": jnp.asarray(1.0)},
            priors={"parameter": phx.uq.Normal(0.0, 3.0)},
        )
        baseline_problem = phx.uq.PosteriorProblem(
            physical_space,
            lambda parameters: jnp.sum(
                likelihood.log_prob(
                    physical(parameters["parameter"], observation_x), observations
                )
            ),
        )
        fixed_problem = phx.uq.PosteriorProblem(
            physical_space,
            lambda parameters: exact_factor.log_probability(
                exact_gp.residual(physical(parameters["parameter"], observation_x))
            ),
        )
        sparse_problem = phx.uq.PosteriorProblem(
            physical_space,
            lambda parameters: sparse_factor.log_probability(
                sparse_gp.residual(physical(parameters["parameter"], observation_x))
            ),
        )
        joint_space = _pde_hyperparameter_space(
            fixed_amplitude,
            fixed_length_scale,
            observation_scale,
        )
        joint_problem = phx.uq.PosteriorProblem.from_terms(
            joint_space,
            [
                phx.uq.GaussianProcessMarginalLikelihood(
                    exact_gp,
                    joint_physical_mean,
                    state=joint_state,
                    label="joint_gp_discrepancy",
                )
            ],
        )
        (
            baseline_mode,
            fixed_mode,
            sparse_mode,
            joint_mode,
            joint_laplace,
            baseline_map_seconds,
            fixed_map_seconds,
            sparse_map_seconds,
            joint_map_seconds,
            joint_laplace_seconds,
        ) = _fit_pde_discrepancy_routes(
            baseline_problem,
            fixed_problem,
            sparse_problem,
            joint_problem,
        )
        timings.baseline_map_stage_seconds.append(baseline_map_seconds)
        timings.fixed_exact_map_stage_seconds.append(fixed_map_seconds)
        timings.sparse_fitc_map_stage_seconds.append(sparse_map_seconds)
        timings.joint_hyperparameter_map_stage_seconds.append(joint_map_seconds)
        timings.joint_laplace_stage_seconds.append(joint_laplace_seconds)
        timings.joint_map_compilation_seconds.append(joint_mode.compilation_seconds)
        timings.joint_map_execution_seconds.append(joint_mode.execution_seconds)
        timings.joint_map_steps.append(joint_mode.num_steps)
        timings.joint_map_objective_evaluations.append(joint_mode.objective_evaluations)
        if not isinstance(joint_laplace, phx.uq.LaplaceResult):
            raise RuntimeError("Joint discrepancy benchmark requires dense Laplace.")
        _record_pde_discrepancy_repeat(
            repeat_bank,
            baseline_mode,
            fixed_mode,
            sparse_mode,
            joint_mode,
            joint_laplace,
            exact_conditioner,
            sparse_conditioner,
            exact_gp,
            sparse_gp,
            observation_x,
            test_x,
            physical,
            truth,
            likelihood,
            observation_scale,
        )

    baseline_parameters_array = jnp.stack(repeat_bank.baseline_parameters)
    fixed_parameters_array = jnp.stack(repeat_bank.fixed_parameters)
    joint_parameters_array = jnp.stack(repeat_bank.joint_parameters)
    identifiability = _pde_identifiability(
        configuration,
        true_parameter,
        baseline_parameters_array,
        fixed_parameters_array,
        joint_parameters_array,
        repeat_bank.baseline_nll,
        repeat_bank.fixed_nll,
        repeat_bank.baseline_crps,
        repeat_bank.fixed_crps,
        repeat_bank.fixed_coverage,
        repeat_bank.joint_correlations,
    )
    metrics = {
        **_pde_accuracy_metrics(
            repeat_bank,
            true_parameter,
            baseline_parameters_array,
            fixed_parameters_array,
            joint_parameters_array,
            identifiability,
        ),
        **_pde_runtime_metrics(
            configuration,
            timings,
            repeat_bank,
            exact_storage,
            sparse_storage,
            exact_factor_build_seconds,
            fitc_factor_build_seconds,
            exact_conditioner_build_seconds,
            fitc_conditioner_build_seconds,
            cold,
            compile_seconds,
            execute,
            started,
        ),
    }
    return ScenarioResult(
        name="misspecified_pde_discrepancy",
        description=misspecified_pde_discrepancy.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "equation": "-u'' = omitted source with u(0)=0 and u(1)=parameter",
            "gp_repeats": configuration.gp_repeats,
            "num_observations": observation_x.size,
            "num_inducing": 9,
            "identifiability_failures": list(identifiability.failures),
        },
    )


def correlated_vector_discrepancy(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Validate heterotopic correlated-output GP discrepancy and scoring."""
    started = time.perf_counter()
    root_key = jr.key(seed)
    observation_x = jnp.linspace(0.0, 1.0, 18)
    query_x = jnp.linspace(0.0, 1.0, 31)
    output_names = ("velocity", "pressure")
    output_covariance = jnp.asarray([[1.0, -0.75], [-0.75, 1.0]])
    amplitude = 0.15
    length_scale = 0.25
    noise_scale = jnp.asarray([0.01, 0.015])
    observation_mask = jnp.ones((observation_x.size, 2), dtype="bool")
    observation_mask = observation_mask.at[1::3, 1].set(False).at[2::4, 0].set(False)

    def base(locations: Any) -> Any:
        return jnp.stack([locations, 2.0 * locations], axis=1)

    def discrepancy(locations: Any) -> Any:
        latent = amplitude * jnp.sin(2.0 * jnp.pi * locations)
        return jnp.stack([latent, -0.6 * latent], axis=1)

    observation_base = base(observation_x)
    observations = observation_base + discrepancy(observation_x)
    model = phx.uq.MultiOutputGaussianProcessDiscrepancy.from_dense(
        observation_x,
        observations,
        output_names=output_names,
        mask=observation_mask,
    )
    coregionalization = phx.uq.Coregionalization(
        jnp.linalg.cholesky(output_covariance),
        jnp.zeros((2,)),
        output_names=output_names,
    )
    state = phx.uq.MultiOutputGaussianProcessLikelihoodState(
        kernel=phx.uq.IntrinsicCoregionalizationKernel(
            phx.kernels.AmplitudeKernel(
                phx.kernels.SquaredExponentialKernel(length_scale=length_scale),
                amplitude,
            ),
            coregionalization,
        ),
        noise_scale=noise_scale,
    )
    query_design = phx.uq.MultiOutputDesign.from_dense(
        query_x,
        output_names=output_names,
    )
    cold, compile_seconds, execute = _jit_timings(
        base,
        query_x,
        repetitions=configuration.jit_warm_repetitions,
    )
    condition, condition_seconds = _timed_call(
        lambda: model.condition(
            observation_base,
            query_design,
            state=state,
        )
    )
    sample_count = min(configuration.posterior_prediction_samples, 1_024)
    discrepancy_samples, sampling_seconds = _timed_call(
        lambda: condition.sample(
            jr.fold_in(root_key, 1),
            num_samples=sample_count,
        ).reshape((sample_count, query_x.size, 2))
    )
    query_base = base(query_x)
    target = query_base + discrepancy(query_x)
    predictive_samples = query_base + discrepancy_samples
    predictive_mean = query_base + condition.dense_mean()
    mean_rmse = jnp.sqrt(jnp.mean((predictive_mean - target) ** 2))
    midpoint = query_x.size // 2 + 1
    first_index = 2 * midpoint
    second_index = first_index + 1
    posterior_cross_correlation = condition.covariance[
        first_index, second_index
    ] / jnp.sqrt(
        condition.covariance[first_index, first_index]
        * condition.covariance[second_index, second_index]
    )
    empirical_cross_correlation = jnp.corrcoef(
        discrepancy_samples[:, midpoint, 0],
        discrepancy_samples[:, midpoint, 1],
    )[0, 1]
    lower_90 = jnp.quantile(predictive_samples, 0.05, axis=0)
    upper_90 = jnp.quantile(predictive_samples, 0.95, axis=0)
    lower_95 = jnp.quantile(predictive_samples, 0.025, axis=0)
    upper_95 = jnp.quantile(predictive_samples, 0.975, axis=0)
    predictive_scale = jnp.sqrt(condition.dense_variance() + noise_scale[None, :] ** 2)
    calibration = _calibration_statistics(
        mean=predictive_mean,
        scale=predictive_scale,
        truth=target,
        observation_scale=float(jnp.mean(noise_scale)),
        key=jr.fold_in(root_key, 2),
        num_cases=configuration.calibration_cases,
    )
    metrics = {
        "field_rmse": metric(mean_rmse, "accuracy", maximum=0.012),
        "latent_coverage_90": metric(
            jnp.mean((target >= lower_90) & (target <= upper_90)),
            "calibration",
            minimum=0.80,
        ),
        "latent_coverage_95": metric(
            jnp.mean((target >= lower_95) & (target <= upper_95)),
            "calibration",
            minimum=0.85,
        ),
        "posterior_cross_correlation": metric(
            posterior_cross_correlation,
            "diagnostic",
            maximum=-0.05,
        ),
        "empirical_correlation_error": metric(
            jnp.abs(empirical_cross_correlation - posterior_cross_correlation),
            "diagnostic",
            maximum=0.10,
        ),
        "energy_score": metric(
            phx.uq.energy_score(
                predictive_samples,
                target,
                chunk_size=128,
            ),
            "calibration",
            minimum=0.0,
        ),
        "heterotopic_observation_fraction": metric(
            jnp.mean(observation_mask),
            "diagnostic",
            minimum=0.5,
            maximum=0.95,
        ),
        "condition_seconds": metric(condition_seconds, "performance", unit="s"),
        "sampling_seconds": metric(sampling_seconds, "performance", unit="s"),
        **_calibration_metrics(calibration, num_cases=configuration.calibration_cases),
        **_performance_metrics(
            wall_seconds=time.perf_counter() - started,
            cold_seconds=cold,
            compile_seconds=compile_seconds,
            execution_seconds=execute,
            sample_memory_bytes=(predictive_samples.nbytes + condition.covariance.nbytes),
        ),
    }
    return ScenarioResult(
        name="correlated_vector_discrepancy",
        description=correlated_vector_discrepancy.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "output_names": list(condition.output_names),
            "declared_output_covariance": output_covariance.tolist(),
            "num_prediction_samples": sample_count,
            "observation_mask": observation_mask.tolist(),
            "calibration_cases": configuration.calibration_cases,
        },
    )


def operator_conditioned_inverse_pde(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Infer an elliptic coefficient through value and operator observations."""
    started = time.perf_counter()
    value_points = jnp.linspace(0.0, 1.0, 8)
    operator_points = jnp.linspace(0.05, 0.95, 10)
    query_points = jnp.linspace(0.0, 1.0, 41)
    true_diffusion = 1.7
    wrong_diffusion = jnp.asarray(1.0)

    def field(points: Any) -> Any:
        return jnp.sin(jnp.pi * points)

    forcing = true_diffusion * jnp.pi**2 * field(operator_points)
    value = phx.uq.value_functional(1)
    laplacian = phx.uq.laplacian_functional(1)
    state = phx.uq.FunctionalGaussianProcessLikelihoodState(
        kernel=phx.kernels.AmplitudeKernel(
            phx.kernels.SquaredExponentialKernel(length_scale=0.25),
            1.0,
        ),
        noise_scale=jnp.asarray([0.005, 0.02]),
    )

    def discrepancy(diffusion: Any) -> Any:
        return phx.uq.FunctionalGaussianProcessDiscrepancy(
            (
                phx.uq.FunctionalObservationBlock(
                    value_points,
                    value,
                    name="field-values",
                ),
                phx.uq.FunctionalObservationBlock(
                    operator_points,
                    -diffusion * laplacian,
                    name="elliptic-operator",
                ),
            ),
            (field(value_points), forcing),
        )

    zero_mean = (
        jnp.zeros_like(value_points),
        jnp.zeros_like(operator_points),
    )

    def log_likelihood(diffusion: Any) -> Any:
        return discrepancy(diffusion).log_marginal_likelihood(
            zero_mean,
            state=state,
        )

    cold, compile_seconds, execute = _jit_timings(
        log_likelihood,
        jnp.asarray(true_diffusion),
        repetitions=configuration.jit_warm_repetitions,
    )
    candidates = jnp.linspace(0.7, 2.7, 41)
    scores = jax.vmap(log_likelihood)(candidates)
    selected_diffusion = candidates[jnp.argmax(scores)]
    query_design = phx.uq.FunctionalDesign.from_inputs(
        query_points,
        value,
        name="query-values",
    )
    condition, condition_seconds = _timed_call(
        lambda: discrepancy(selected_diffusion).condition(
            zero_mean,
            query_design,
            state=state,
        )
    )
    field_rmse = jnp.sqrt(jnp.mean((condition.mean - field(query_points)) ** 2))
    score_margin = log_likelihood(true_diffusion) - log_likelihood(wrong_diffusion)
    wrong_gradient = jax.grad(log_likelihood)(wrong_diffusion)
    metrics = {
        "diffusion_absolute_error": metric(
            jnp.abs(selected_diffusion - true_diffusion),
            "accuracy",
            maximum=0.051,
        ),
        "field_reconstruction_rmse": metric(
            field_rmse,
            "accuracy",
            maximum=1.0e-3,
        ),
        "true_wrong_log_likelihood_margin": metric(
            score_margin,
            "diagnostic",
            minimum=1.0,
        ),
        "wrong_diffusion_gradient": metric(
            wrong_gradient,
            "diagnostic",
            minimum=0.0,
        ),
        "minimum_query_variance": metric(
            jnp.min(condition.variance),
            "diagnostic",
            minimum=0.0,
        ),
        "condition_seconds": metric(condition_seconds, "performance", unit="s"),
        **_performance_metrics(
            wall_seconds=time.perf_counter() - started,
            cold_seconds=cold,
            compile_seconds=compile_seconds,
            execution_seconds=execute,
            sample_memory_bytes=condition.covariance.nbytes,
        ),
    }
    return ScenarioResult(
        name="operator_conditioned_inverse_pde",
        description=operator_conditioned_inverse_pde.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "true_diffusion": true_diffusion,
            "selected_diffusion": float(selected_diffusion),
            "num_value_observations": value_points.size,
            "num_operator_observations": operator_points.size,
            "operator": "-diffusion * Laplacian",
        },
    )


class _BenchmarkFeatureMap(eqx.Module):
    weight: jax.Array
    bias: jax.Array

    def __call__(self, point: Any) -> Any:
        return jnp.tanh(self.weight @ point + self.bias)


def deep_kernel_likelihood_timing(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Measure learned-feature gradients and fixed-factor likelihood reuse."""
    started = time.perf_counter()
    num_observations = 48 if configuration.profile == "smoke" else 128
    coordinate = jnp.linspace(-1.0, 1.0, num_observations)
    points = jnp.stack((coordinate, coordinate**2), axis=1)
    observations = 0.7 * coordinate + 0.12 * jnp.sin(3.0 * coordinate)
    physical_mean = 0.7 * coordinate
    model = phx.uq.ExactGaussianProcessDiscrepancy(points, observations)
    weight_key, bias_key = jr.split(jr.key(seed))
    feature_map = _BenchmarkFeatureMap(
        0.5 * jr.normal(weight_key, (4, 2)),
        0.1 * jr.normal(bias_key, (4,)),
    )

    def deep_state(candidate: Any) -> Any:
        return phx.uq.GaussianProcessLikelihoodState(
            kernel=phx.kernels.AmplitudeKernel(
                phx.kernels.InputTransformedKernel(
                    phx.kernels.SquaredExponentialKernel(length_scale=jnp.ones((4,))),
                    candidate,
                    transform_id="benchmark-learned-features",
                    max_derivative_order=None,
                ),
                0.2,
            ),
            noise_scale=0.02,
        )

    def deep_objective(candidate: Any) -> Any:
        return model.log_marginal_likelihood(
            physical_mean,
            state=deep_state(candidate),
        )

    def stationary_objective(log_length_scale: Any) -> Any:
        state = phx.uq.GaussianProcessLikelihoodState(
            kernel=phx.kernels.AmplitudeKernel(
                phx.kernels.SquaredExponentialKernel(
                    length_scale=jnp.exp(log_length_scale)
                ),
                0.2,
            ),
            noise_scale=0.02,
        )
        return model.log_marginal_likelihood(physical_mean, state=state)

    fixed_state = deep_state(feature_map)
    factor, factor_build_seconds = _timed_call(lambda: model.factor(state=fixed_state))
    deep_rebuild_timing = _jit_timings(
        lambda mean: model.log_marginal_likelihood(mean, state=fixed_state),
        physical_mean,
        repetitions=configuration.jit_warm_repetitions,
    )
    deep_reuse_timing = _jit_timings(
        lambda mean: factor.log_probability(model.residual(mean)),
        physical_mean,
        repetitions=configuration.jit_warm_repetitions,
    )
    deep_gradient_timing = _jit_timings(
        jax.value_and_grad(deep_objective),
        feature_map,
        repetitions=configuration.jit_warm_repetitions,
    )
    stationary_gradient_timing = _jit_timings(
        jax.value_and_grad(stationary_objective),
        jnp.log(jnp.asarray([0.4, 0.4])),
        repetitions=configuration.jit_warm_repetitions,
    )
    deep_value, deep_gradient = jax.value_and_grad(deep_objective)(feature_map)
    gradient_leaves = jax.tree.leaves(deep_gradient)
    gradient_norm = jnp.sqrt(sum(jnp.vdot(leaf, leaf) for leaf in gradient_leaves))
    query_coordinate = jnp.linspace(-0.95, 0.95, 33)
    query = jnp.stack((query_coordinate, query_coordinate**2), axis=1)
    condition, condition_seconds = _timed_call(
        lambda: model.condition(
            physical_mean,
            query,
            state=fixed_state,
            output_dim="query",
        )
    )
    condition_finite = jnp.all(
        jnp.isfinite(condition.mean)
        & jnp.isfinite(condition.variance)
        & (condition.variance >= 0.0)
    )
    metrics = {
        "wall_seconds": metric(
            time.perf_counter() - started,
            "performance",
            unit="s",
        ),
        "deep_kernel_factor_build_seconds": metric(
            factor_build_seconds,
            "performance",
            unit="s",
        ),
        "deep_kernel_rebuild_compile_seconds": metric(
            deep_rebuild_timing[1],
            "performance",
            unit="s",
        ),
        "deep_kernel_rebuild_warm_seconds": metric(
            deep_rebuild_timing[2],
            "performance",
            unit="s",
        ),
        "deep_kernel_reuse_warm_seconds": metric(
            deep_reuse_timing[2],
            "performance",
            unit="s",
        ),
        "deep_kernel_factor_reuse_speedup": metric(
            deep_rebuild_timing[2] / deep_reuse_timing[2],
            "performance",
            description="Warm learned-feature likelihood speedup from factor reuse.",
        ),
        "deep_kernel_gradient_compile_seconds": metric(
            deep_gradient_timing[1],
            "performance",
            unit="s",
        ),
        "deep_kernel_gradient_warm_seconds": metric(
            deep_gradient_timing[2],
            "performance",
            unit="s",
        ),
        "stationary_gradient_warm_seconds": metric(
            stationary_gradient_timing[2],
            "performance",
            unit="s",
        ),
        "deep_stationary_gradient_time_ratio": metric(
            deep_gradient_timing[2] / stationary_gradient_timing[2],
            "performance",
        ),
        "condition_seconds": metric(condition_seconds, "performance", unit="s"),
        "deep_log_likelihood": metric(deep_value, "diagnostic"),
        "feature_gradient_norm": metric(
            gradient_norm,
            "diagnostic",
            minimum=1.0e-12,
        ),
        "finite_condition": metric(
            condition_finite,
            "diagnostic",
            minimum=1.0,
            maximum=1.0,
        ),
        "minimum_query_variance": metric(
            jnp.min(condition.variance),
            "diagnostic",
            minimum=0.0,
        ),
    }
    return ScenarioResult(
        name="deep_kernel_likelihood_timing",
        description=deep_kernel_likelihood_timing.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "num_observations": num_observations,
            "input_dimension": 2,
            "feature_dimension": 4,
            "feature_parameter_count": sum(
                leaf.size for leaf in jax.tree.leaves(feature_map)
            ),
            "factor_storage_elements": factor.factor_storage_elements,
        },
    )


def _small_deep_ensemble_predictions(
    train_inputs: jax.Array,
    train_targets: jax.Array,
    prediction_inputs: jax.Array,
    /,
    *,
    key: jax.Array,
    num_members: int,
    num_steps: int,
) -> jax.Array:
    """Fit independent bootstrapped nonlinear regressors for a robust baseline."""
    optimizer = adam(1.0e-2)

    def predict(parameters: Any, inputs: Any) -> Any:
        hidden = jnp.tanh(
            inputs[:, None] * parameters["input_weight"][None, :]
            + parameters["hidden_bias"][None, :]
        )
        return hidden @ parameters["output_weight"] + parameters["output_bias"]

    def loss(parameters: Any, inputs: Any, targets: Any) -> Any:
        residual = predict(parameters, inputs) - targets
        return jnp.mean(residual**2)

    @jax.jit
    def train_step(
        parameters: Any, optimizer_state: Any, inputs: Any, targets: Any
    ) -> Any:
        gradients = jax.grad(loss)(parameters, inputs, targets)
        updates, next_optimizer_state = optimizer.update(
            gradients,
            optimizer_state,
            parameters,
        )
        return (
            optax.apply_updates(parameters, updates),
            next_optimizer_state,
        )

    predictions = []
    member_keys = jr.split(key, int(num_members))
    for member_key in member_keys:
        bootstrap_key, input_key, output_key = jr.split(member_key, 3)
        bootstrap = jr.randint(
            bootstrap_key,
            train_inputs.shape,
            0,
            train_inputs.shape[0],
        )
        member_inputs = train_inputs[bootstrap]
        member_targets = train_targets[bootstrap]
        parameters = {
            "input_weight": 0.25 * jr.normal(input_key, (8,)),
            "hidden_bias": jnp.zeros((8,)),
            "output_weight": 0.25 * jr.normal(output_key, (8,)),
            "output_bias": jnp.asarray(0.0),
        }
        optimizer_state = optimizer.init(parameters)
        for _ in range(int(num_steps)):
            parameters, optimizer_state = train_step(
                parameters,
                optimizer_state,
                member_inputs,
                member_targets,
            )
        predictions.append(predict(parameters, prediction_inputs))
    return jnp.stack(predictions)


class _RegressionSamplers(NamedTuple):
    controlled: phx.uq.SGMCMCResult
    controlled_seconds: float
    laplace: phx.uq.LaplaceResult
    laplace_seconds: float
    nuts: phx.uq.MCMCResult
    nuts_seconds: float
    refined: phx.uq.SGMCMCResult
    refined_seconds: float
    sgld: phx.uq.SGMCMCResult
    sgld_seconds: float
    sgnht: phx.uq.SGMCMCResult
    sgnht_seconds: float
    step_size: float


def _run_regression_samplers(
    center: Any,
    configuration: BenchmarkConfiguration,
    control: Any,
    exact_problem: phx.uq.PosteriorProblem,
    problem: phx.uq.MinibatchPosteriorProblem,
    root_key: jax.Array,
    source: phx.uq.ArrayMinibatchSource,
    /,
) -> _RegressionSamplers:
    step_size = 5.0e-4
    sgld, sgld_seconds = _timed_call(
        lambda: phx.uq.sample_sgld(
            problem,
            source,
            key=jr.fold_in(root_key, 2),
            step_size=step_size,
            num_chains=configuration.num_chains,
            num_burnin=configuration.sgmcmc_burnin,
            num_samples=configuration.sgmcmc_draws,
            steps_per_sample=configuration.sgmcmc_steps_per_sample,
            chain_method="vectorized",
        )
    )
    refined, refined_seconds = _timed_call(
        lambda: phx.uq.sample_sgld(
            problem,
            source,
            key=jr.fold_in(root_key, 3),
            step_size=step_size / 2.0,
            num_chains=configuration.num_chains,
            num_burnin=configuration.sgmcmc_burnin,
            num_samples=configuration.sgmcmc_draws,
            steps_per_sample=configuration.sgmcmc_steps_per_sample,
            chain_method="vectorized",
        )
    )
    controlled, controlled_seconds = _timed_call(
        lambda: phx.uq.sample_sgld(
            problem,
            source,
            key=jr.fold_in(root_key, 4),
            step_size=step_size / 2.0,
            control_variate=control,
            num_chains=configuration.num_chains,
            num_burnin=configuration.sgmcmc_burnin,
            num_samples=configuration.sgmcmc_draws,
            steps_per_sample=configuration.sgmcmc_steps_per_sample,
            chain_method="vectorized",
        )
    )
    sgnht, sgnht_seconds = _timed_call(
        lambda: phx.uq.sample_sgnht(
            problem,
            source,
            key=jr.fold_in(root_key, 5),
            step_size=5.0e-3,
            diffusion=0.1,
            control_variate=control,
            num_chains=configuration.num_chains,
            num_burnin=configuration.sgmcmc_burnin,
            num_samples=configuration.sgmcmc_draws,
            steps_per_sample=configuration.sgmcmc_steps_per_sample,
            chain_method="vectorized",
        )
    )
    nuts, nuts_seconds = _timed_call(
        lambda: phx.uq.sample_nuts(
            exact_problem,
            key=jr.fold_in(root_key, 6),
            num_chains=configuration.num_chains,
            num_warmup=configuration.num_warmup,
            num_samples=configuration.num_draws,
            initial_step_size=0.05,
            target_acceptance_rate=0.9,
            max_num_doublings=7,
            chain_method="vectorized",
        )
    )
    laplace, laplace_seconds = _timed_call(
        lambda: phx.uq.fit_laplace(
            exact_problem,
            center,
            stationarity_tolerance=1.0e-6,
        )
    )
    return _RegressionSamplers(
        controlled,
        controlled_seconds,
        laplace,
        laplace_seconds,
        nuts,
        nuts_seconds,
        refined,
        refined_seconds,
        sgld,
        sgld_seconds,
        sgnht,
        sgnht_seconds,
        step_size,
    )


class _RegressionPredictions(NamedTuple):
    analytic_prediction_mean: jax.Array
    analytic_prediction_variance: jax.Array
    ensemble_members: int
    ensemble_predictions: jax.Array
    ensemble_seconds: float
    ensemble_steps: int
    matrices: dict[str, jax.Array]
    prediction_design: jax.Array
    sample_covariances: dict[str, jax.Array]
    sample_means: dict[str, jax.Array]


def _regression_predictions(
    analytic_covariance: jax.Array,
    analytic_mean: jax.Array,
    configuration: BenchmarkConfiguration,
    inputs: jax.Array,
    observations: jax.Array,
    root_key: jax.Array,
    samplers: _RegressionSamplers,
    /,
) -> _RegressionPredictions:
    prediction_inputs = jnp.linspace(-1.75, 1.75, 81)
    prediction_design = jnp.stack(
        (jnp.ones_like(prediction_inputs), prediction_inputs),
        axis=1,
    )
    analytic_prediction_mean = prediction_design @ analytic_mean
    analytic_prediction_variance = ein.contract(
        "ni,ij,nj->n",
        prediction_design,
        analytic_covariance,
        prediction_design,
    )
    ensemble_members = 4 if configuration.profile == "smoke" else 8
    ensemble_steps = 300 if configuration.profile == "smoke" else 800
    ensemble_predictions, ensemble_seconds = _timed_call(
        lambda: _small_deep_ensemble_predictions(
            inputs,
            observations,
            prediction_inputs,
            key=jr.fold_in(root_key, 7),
            num_members=ensemble_members,
            num_steps=ensemble_steps,
        )
    )

    def sample_matrix(result: Any) -> Any:
        return jnp.stack(
            (
                result.unconstrained_samples["offset"].reshape(-1),
                result.unconstrained_samples["nested"]["positive_rate"].reshape(-1),
            ),
            axis=1,
        )

    matrices = {
        "sgld": sample_matrix(samplers.sgld),
        "sgld_refined": sample_matrix(samplers.refined),
        "sgld_control_variate": sample_matrix(samplers.controlled),
        "sgnht": sample_matrix(samplers.sgnht),
        "nuts": sample_matrix(samplers.nuts),
    }
    sample_means = {name: jnp.mean(values, axis=0) for name, values in matrices.items()}
    sample_covariances = {
        name: jnp.cov(values, rowvar=False) for name, values in matrices.items()
    }

    return _RegressionPredictions(
        analytic_prediction_mean,
        analytic_prediction_variance,
        ensemble_members,
        ensemble_predictions,
        ensemble_seconds,
        ensemble_steps,
        matrices,
        prediction_design,
        sample_covariances,
        sample_means,
    )


def _regression_gradient_variance(
    analytic_mean: jax.Array,
    analytic_scale: jax.Array,
    control: Any,
    position_from_vector: Callable[[jax.Array], Any],
    problem: phx.uq.MinibatchPosteriorProblem,
    source: phx.uq.ArrayMinibatchSource,
    /,
) -> Metric:
    ordinary_gradient = jax.grad(problem.log_density_estimate)
    probe = position_from_vector(
        analytic_mean + jnp.asarray([0.2, -0.2]) * analytic_scale
    )
    epoch_batches = tuple(source.epoch(0))

    def gradient_vector(gradient: Any) -> Any:
        return jnp.stack(
            (
                gradient["offset"],
                gradient["nested"]["positive_rate"],
            )
        )

    ordinary_gradients = jnp.stack(
        [gradient_vector(ordinary_gradient(probe, batch)) for batch in epoch_batches]
    )
    controlled_gradients = jnp.stack(
        [
            gradient_vector(
                jax.tree_util.tree_map(
                    lambda full, current, at_center: full + current - at_center,
                    control.full_gradient,
                    ordinary_gradient(probe, batch),
                    ordinary_gradient(control.center, batch),
                )
            )
            for batch in epoch_batches
        ]
    )
    ordinary_variance = jnp.sum(jnp.var(ordinary_gradients, axis=0))
    controlled_variance = jnp.sum(jnp.var(controlled_gradients, axis=0))
    return metric(
        ordinary_variance / jnp.maximum(controlled_variance, jnp.finfo(jnp.float64).eps),
        "diagnostic",
        minimum=10.0,
    )


def _regression_sampler_metrics(
    analytic_covariance: jax.Array,
    analytic_mean: jax.Array,
    analytic_scale: jax.Array,
    configuration: BenchmarkConfiguration,
    control: Any,
    control_seconds: float,
    diagnostics: Any,
    first_batch: Any,
    num_factors: int,
    predictions: _RegressionPredictions,
    samplers: _RegressionSamplers,
    source: phx.uq.ArrayMinibatchSource,
    /,
) -> tuple[dict[str, Metric], jax.Array]:
    max_rhat, min_ess = _convergence_limits(configuration)
    metrics: dict[str, Metric] = {
        "full_density_reconstruction": metric(
            int(
                diagnostics.full_log_density_matches is True
                and diagnostics.full_gradient_matches is True
            ),
            "diagnostic",
            minimum=1.0,
        ),
        "source_epoch_factor_fraction": metric(
            diagnostics.epoch_active_factor_count / num_factors,
            "diagnostic",
            minimum=1.0,
            maximum=1.0,
        ),
        "control_variate_construction_seconds": metric(
            control_seconds,
            "performance",
            unit="s",
        ),
        "control_variate_gradient_evaluations": metric(
            control.construction_gradient_evaluations,
            "performance",
        ),
        "sgld_seconds": metric(samplers.sgld_seconds, "performance", unit="s"),
        "sgld_refined_seconds": metric(
            samplers.refined_seconds,
            "performance",
            unit="s",
        ),
        "sgld_control_variate_seconds": metric(
            samplers.controlled_seconds,
            "performance",
            unit="s",
        ),
        "sgnht_seconds": metric(samplers.sgnht_seconds, "performance", unit="s"),
        "nuts_seconds": metric(samplers.nuts_seconds, "performance", unit="s"),
        "laplace_seconds": metric(samplers.laplace_seconds, "performance", unit="s"),
        "deep_ensemble_seconds": metric(
            predictions.ensemble_seconds,
            "performance",
            unit="s",
        ),
        "sgld_samples_per_second": metric(
            samplers.sgld.samples_per_second,
            "performance",
            unit="sample/s",
        ),
        "sgld_updates_per_second": metric(
            samplers.sgld.updates_per_second,
            "performance",
            unit="update/s",
        ),
        "sgnht_samples_per_second": metric(
            samplers.sgnht.samples_per_second,
            "performance",
            unit="sample/s",
        ),
        "sgld_gradient_evaluations_per_second": metric(
            samplers.sgld.gradient_evaluations_per_second,
            "performance",
            unit="gradient/s",
        ),
        "sgld_sample_memory_bytes": metric(
            samplers.sgld.sample_memory_bytes,
            "performance",
            unit="byte",
        ),
        "sgnht_sample_memory_bytes": metric(
            samplers.sgnht.sample_memory_bytes,
            "performance",
            unit="byte",
        ),
        "batch_memory_fraction": metric(
            sum(
                jnp.asarray(leaf).nbytes
                for leaf in jax.tree_util.tree_leaves(first_batch.data)
            )
            / sum(
                jnp.asarray(leaf).nbytes
                for leaf in jax.tree_util.tree_leaves(source.data)
            ),
            "performance",
        ),
    }

    accuracy_gates = {
        "sgld": (0.75, 0.75),
        "sgld_refined": (0.65, 0.65),
        "sgld_control_variate": (0.65, 0.65),
        "sgnht": (0.65, 0.75),
        "nuts": (0.55, 0.55),
    }
    chain_results = {
        "sgld": samplers.sgld,
        "sgld_refined": samplers.refined,
        "sgld_control_variate": samplers.controlled,
        "sgnht": samplers.sgnht,
    }
    covariance_norm = jnp.linalg.norm(analytic_covariance)
    for name, values in predictions.matrices.items():
        mean_error = jnp.sqrt(
            jnp.mean(
                ((predictions.sample_means[name] - analytic_mean) / analytic_scale) ** 2
            )
        )
        covariance_error = (
            jnp.linalg.norm(predictions.sample_covariances[name] - analytic_covariance)
            / covariance_norm
        )
        prediction_mean = predictions.prediction_design @ predictions.sample_means[name]
        prediction_variance = ein.contract(
            "ni,ij,nj->n",
            predictions.prediction_design,
            predictions.sample_covariances[name],
            predictions.prediction_design,
        )
        mean_gate, covariance_gate = accuracy_gates[name]
        metrics[f"{name}_posterior_mean_standardized_rmse"] = metric(
            mean_error,
            "accuracy",
            maximum=mean_gate,
        )
        metrics[f"{name}_covariance_relative_error"] = metric(
            covariance_error,
            "accuracy",
            maximum=covariance_gate,
        )
        metrics[f"{name}_predictive_mean_rmse"] = metric(
            jnp.sqrt(
                jnp.mean((prediction_mean - predictions.analytic_prediction_mean) ** 2)
            ),
            "accuracy",
            maximum=0.08,
        )
        metrics[f"{name}_predictive_variance_relative_rmse"] = metric(
            jnp.sqrt(
                jnp.mean(
                    (prediction_variance - predictions.analytic_prediction_variance) ** 2
                )
            )
            / jnp.mean(predictions.analytic_prediction_variance),
            "accuracy",
            maximum=0.8,
        )
        if name in chain_results:
            result = chain_results[name]
            metrics[f"{name}_max_rhat"] = metric(
                result.diagnostics.max_rhat,
                "convergence",
                maximum=(
                    1.12
                    if name == "sgnht" and configuration.profile == "smoke"
                    else (1.05 if name == "sgnht" else max_rhat)
                ),
            )
            metrics[f"{name}_min_ess"] = metric(
                jnp.minimum(
                    result.diagnostics.min_bulk_ess,
                    result.diagnostics.min_tail_ess,
                ),
                "convergence",
                minimum=min_ess,
            )
            metrics[f"{name}_ess_per_second"] = metric(
                jnp.minimum(
                    result.diagnostics.min_bulk_ess,
                    result.diagnostics.min_tail_ess,
                )
                / max(result.sampling_duration_seconds, 1.0e-12),
                "performance",
                unit="ESS/s",
            )
    return metrics, covariance_norm


def stochastic_gradient_regression(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Benchmark fixed-step SG-MCMC against exact Gaussian and ensemble references."""
    started = time.perf_counter()
    root_key = jr.key(seed)
    observation_key = jr.fold_in(root_key, 1)
    num_factors = 128
    inputs = jnp.linspace(-1.5, 1.5, num_factors)
    design = jnp.stack((jnp.ones_like(inputs), inputs), axis=1)
    true_position = jnp.asarray([0.4, -0.7])
    observation_scale = 0.6
    observations = design @ true_position + observation_scale * jr.normal(
        observation_key, (num_factors,)
    )
    prior_scale = 2.0
    precision = jnp.eye(2) / prior_scale**2 + design.T @ design / observation_scale**2
    analytic_covariance = jnp.linalg.inv(precision)
    analytic_mean = analytic_covariance @ (design.T @ observations / observation_scale**2)
    analytic_scale = jnp.sqrt(jnp.diag(analytic_covariance))

    def position_from_vector(vector: Any) -> Any:
        return {
            "offset": vector[0],
            "nested": {"positive_rate": vector[1]},
        }

    def vector_from_physical(parameters: Any) -> Any:
        return jnp.stack(
            (
                parameters["offset"],
                jnp.log(parameters["nested"]["positive_rate"]),
            )
        )

    parameter_space = phx.uq.ParameterSpace(
        position_from_vector(jnp.zeros((2,))),
        priors={
            "offset": phx.uq.Normal(0.0, prior_scale),
            "nested": {"positive_rate": phx.uq.LogNormal(0.0, prior_scale)},
        },
        bijectors={
            "offset": phx.uq.IdentityBijector(),
            "nested": {"positive_rate": phx.uq.ExpBijector()},
        },
    )
    source = phx.uq.ArrayMinibatchSource(
        {"input": inputs, "target": observations},
        batch_size=configuration.sgmcmc_batch_size,
        seed=seed + 1,
    )

    def likelihood_factors(parameters: Any, batch: Any) -> Any:
        vector = vector_from_physical(parameters)
        prediction = vector[0] + vector[1] * batch.data["input"]
        return -0.5 * ((batch.data["target"] - prediction) / observation_scale) ** 2

    def full_log_likelihood(parameters: Any) -> Any:
        vector = vector_from_physical(parameters)
        return jnp.sum(-0.5 * ((observations - design @ vector) / observation_scale) ** 2)

    problem = phx.uq.MinibatchPosteriorProblem(
        parameter_space,
        likelihood_factors,
        num_factors=num_factors,
        full_log_likelihood=full_log_likelihood,
    )
    exact_problem = phx.uq.PosteriorProblem(
        parameter_space,
        full_log_likelihood,
    )
    diagnostics = phx.uq.diagnose_minibatch_posterior(problem, source)
    center = position_from_vector(analytic_mean)
    control, control_seconds = _timed_call(
        lambda: phx.uq.build_sgmcmc_control_variate(
            problem,
            source,
            center,
        )
    )
    first_batch = next(source.epoch(0))
    cold, compile_seconds, execute = _jit_timings(
        lambda position, batch: jax.value_and_grad(problem.log_density_estimate)(
            position, batch
        ),
        problem.initial_position,
        first_batch,
        repetitions=configuration.jit_warm_repetitions,
    )

    samplers = _run_regression_samplers(
        center,
        configuration,
        control,
        exact_problem,
        problem,
        root_key,
        source,
    )

    predictions = _regression_predictions(
        analytic_covariance,
        analytic_mean,
        configuration,
        inputs,
        observations,
        root_key,
        samplers,
    )
    metrics, covariance_norm = _regression_sampler_metrics(
        analytic_covariance,
        analytic_mean,
        analytic_scale,
        configuration,
        control,
        control_seconds,
        diagnostics,
        first_batch,
        num_factors,
        predictions,
        samplers,
        source,
    )

    metrics["control_variate_gradient_variance_reduction"] = (
        _regression_gradient_variance(
            analytic_mean,
            analytic_scale,
            control,
            position_from_vector,
            problem,
            source,
        )
    )
    metrics["step_halving_mean_discrepancy"] = metric(
        jnp.linalg.norm(
            predictions.sample_means["sgld"] - predictions.sample_means["sgld_refined"]
        )
        / jnp.linalg.norm(analytic_scale),
        "diagnostic",
    )
    metrics["step_halving_covariance_discrepancy"] = metric(
        jnp.linalg.norm(
            predictions.sample_covariances["sgld"]
            - predictions.sample_covariances["sgld_refined"]
        )
        / covariance_norm,
        "diagnostic",
    )
    metrics["laplace_mean_error"] = metric(
        jnp.linalg.norm(
            jnp.asarray(
                [
                    samplers.laplace.map_position["offset"],
                    samplers.laplace.map_position["nested"]["positive_rate"],
                ]
            )
            - analytic_mean
        ),
        "accuracy",
        maximum=1.0e-8,
    )
    laplace_order = jnp.asarray([1, 0])
    laplace_covariance = samplers.laplace.covariance[
        jnp.ix_(laplace_order, laplace_order)
    ]
    metrics["laplace_covariance_relative_error"] = metric(
        jnp.linalg.norm(laplace_covariance - analytic_covariance) / covariance_norm,
        "accuracy",
        maximum=1.0e-8,
    )
    ensemble_mean = jnp.mean(predictions.ensemble_predictions, axis=0)
    ensemble_variance = jnp.var(predictions.ensemble_predictions, axis=0)
    metrics["deep_ensemble_predictive_mean_rmse"] = metric(
        jnp.sqrt(jnp.mean((ensemble_mean - predictions.analytic_prediction_mean) ** 2)),
        "accuracy",
        maximum=0.2,
    )
    metrics["deep_ensemble_predictive_variance_relative_rmse"] = metric(
        jnp.sqrt(
            jnp.mean((ensemble_variance - predictions.analytic_prediction_variance) ** 2)
        )
        / jnp.mean(predictions.analytic_prediction_variance),
        "accuracy",
    )
    metrics.update(
        _performance_metrics(
            wall_seconds=time.perf_counter() - started,
            cold_seconds=cold,
            compile_seconds=compile_seconds,
            execution_seconds=execute,
            sample_memory_bytes=sum(
                result.sample_memory_bytes
                for result in (
                    samplers.sgld,
                    samplers.refined,
                    samplers.controlled,
                    samplers.sgnht,
                )
            ),
        )
    )
    return ScenarioResult(
        name="stochastic_gradient_regression",
        description=stochastic_gradient_regression.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "num_factors": num_factors,
            "batch_size": configuration.sgmcmc_batch_size,
            "num_chains": configuration.num_chains,
            "num_burnin": configuration.sgmcmc_burnin,
            "num_draws": configuration.sgmcmc_draws,
            "steps_per_sample": configuration.sgmcmc_steps_per_sample,
            "sgld_step_size": samplers.step_size,
            "sgnht_step_size": 5.0e-3,
            "sgnht_diffusion": 0.1,
            "approximation": "unadjusted_fixed_step",
            "source_fingerprint": source.fingerprint,
            "analytic_mean": analytic_mean.tolist(),
            "analytic_covariance": analytic_covariance.tolist(),
            "parameter_structure": "nested_with_positive_log_coordinate",
            "deep_ensemble_members": predictions.ensemble_members,
            "deep_ensemble_steps": predictions.ensemble_steps,
        },
    )


class _AffineNonlinearPropagation(NamedTuple):
    affine_errors: tuple[float, ...]
    affine_hutchinson_error: jax.Array
    common_effect_error: jax.Array
    nonlinear_covariance_errors: list[float]
    nonlinear_mean_errors: list[float]
    nonlinear_scales: tuple[float, ...]


def _affine_nonlinear_propagation(
    affine_key: jax.Array,
    configuration: BenchmarkConfiguration,
    qmc_key: jax.Array,
    root_key: jax.Array,
    /,
) -> _AffineNonlinearPropagation:
    affine_input_dimension = 6
    affine_output_dimension = 4
    affine_matrix = jr.normal(
        affine_key,
        (affine_output_dimension, affine_input_dimension),
    ) / jnp.sqrt(affine_input_dimension)
    affine_center = jnp.linspace(-0.4, 0.6, affine_input_dimension)
    affine_variance = jnp.linspace(0.2, 1.1, affine_input_dimension)
    affine_covariance = jnp.diag(affine_variance)
    affine_expected = affine_matrix @ affine_covariance @ affine_matrix.T
    affine_representations = (
        phx.uq.DiagonalCovariance(affine_variance),
        phx.uq.DenseCovariance(affine_covariance),
        phx.uq.FactorCovariance(jnp.diag(jnp.sqrt(affine_variance))),
        phx.uq.CovarianceOperator(lambda vector: affine_covariance @ vector),
    )
    affine_results = tuple(
        phx.uq.propagate_linearized(
            lambda value: affine_matrix @ value,
            affine_center,
            covariance,
        )
        for covariance in affine_representations
    )
    affine_errors = tuple(
        jnp.linalg.norm(result.materialize_covariance().matrix - affine_expected)
        / jnp.linalg.norm(affine_expected)
        for result in affine_results
    )
    affine_hutchinson = affine_results[-1].estimate_variance(
        jr.fold_in(root_key, 1),
        num_probes=configuration.linearized_hutchinson_probes,
        batch_size=min(configuration.linearized_hutchinson_probes, 128),
    )
    affine_hutchinson_error = jnp.linalg.norm(
        affine_hutchinson.variance - jnp.diag(affine_expected)
    ) / jnp.linalg.norm(jnp.diag(affine_expected))

    common_effect = phx.uq.propagate_linearized(
        lambda value: jnp.asarray([value[0] + value[2], value[1] + value[2]]),
        jnp.zeros(3),
        phx.uq.DiagonalCovariance(jnp.asarray([1.0, 1.0, 9.0])),
    )
    common_effect_expected = jnp.asarray([[10.0, 9.0], [9.0, 10.0]])
    common_effect_error = jnp.linalg.norm(
        common_effect.materialize_covariance().matrix - common_effect_expected
    ) / jnp.linalg.norm(common_effect_expected)

    nonlinear_center = jnp.asarray([0.6, -0.4])
    nonlinear_base_covariance = jnp.asarray([[1.0, 0.35], [0.35, 0.8]])

    def nonlinear_map(value: Any) -> Any:
        return jnp.asarray(
            [
                jnp.sin(value[0]) + 0.1 * value[1] ** 2,
                jnp.exp(0.2 * value[0] - 0.1 * value[1]),
                value[0] * value[1],
            ]
        )

    unit_design = phx.sampling.materialize_design(
        phx.sampling.SobolDesign(scrambled=True),
        count=configuration.linearized_qmc_samples,
        dimension=2,
        key=qmc_key,
    )
    epsilon = jnp.finfo(unit_design.dtype).eps
    normal_design = jsp.special.ndtri(jnp.clip(unit_design, epsilon, 1.0 - epsilon))
    nonlinear_scales = (0.25, 0.125, 0.0625)
    nonlinear_covariance_errors: list[float] = []
    nonlinear_mean_errors: list[float] = []
    for scale in nonlinear_scales:
        covariance = scale**2 * nonlinear_base_covariance
        linearized = phx.uq.propagate_linearized(
            nonlinear_map,
            nonlinear_center,
            phx.uq.DenseCovariance(covariance),
        )
        samples = nonlinear_center + normal_design @ jnp.linalg.cholesky(covariance).T
        outputs = jax.vmap(nonlinear_map)(samples)
        qmc_mean = jnp.mean(outputs, axis=0)
        qmc_covariance = jnp.cov(outputs, rowvar=False)
        linearized_covariance = linearized.materialize_covariance().matrix
        nonlinear_covariance_errors.append(
            float(
                jnp.linalg.norm(linearized_covariance - qmc_covariance)
                / jnp.linalg.norm(qmc_covariance)
            )
        )
        nonlinear_mean_errors.append(float(jnp.linalg.norm(linearized.mean - qmc_mean)))
    return _AffineNonlinearPropagation(
        affine_errors,
        affine_hutchinson_error,
        common_effect_error,
        nonlinear_covariance_errors,
        nonlinear_mean_errors,
        nonlinear_scales,
    )


class _LatentRegressionReference(NamedTuple):
    eiv_log_likelihood: Any
    eiv_mean: Any
    eiv_variance: Any
    latent_mean: Any
    latent_reference_log_likelihood: Any
    latent_variance: Any
    ordinary_mean: Any


def _latent_regression_reference(
    data_key: jax.Array,
    /,
) -> _LatentRegressionReference:
    true_slope = 2.0
    input_scale = 0.5
    observation_scale = 0.12
    latent_inputs = jnp.linspace(-2.0, 2.0, 12)
    input_noise_key, observation_noise_key = jr.split(data_key)
    measured_inputs = latent_inputs + input_scale * jr.normal(
        input_noise_key,
        latent_inputs.shape,
    )
    measured_targets = true_slope * latent_inputs + observation_scale * jr.normal(
        observation_noise_key,
        latent_inputs.shape,
    )
    measurement_term = phx.uq.LinearizedGaussianMeasurementLikelihood(
        lambda slope, value: slope * value[0],
        measured_inputs[:, None],
        measured_targets,
        input_covariance=jnp.asarray([[input_scale**2]]),
        observation_covariance=jnp.asarray([[observation_scale**2]]),
    )
    slope_grid = jnp.linspace(0.5, 3.0, 1_024)
    eiv_log_likelihood = jax.vmap(measurement_term.log_prob)(slope_grid)

    def latent_log_likelihood(slope: Any) -> Any:
        effective_scale = jnp.sqrt(observation_scale**2 + slope**2 * input_scale**2)
        residual = measured_targets - slope * measured_inputs
        return jnp.sum(
            -0.5 * (residual / effective_scale) ** 2
            - jnp.log(effective_scale * jnp.sqrt(2.0 * jnp.pi))
        )

    latent_reference_log_likelihood = jax.vmap(latent_log_likelihood)(slope_grid)
    prior_log_density = -0.5 * (slope_grid / 3.0) ** 2
    eiv_weights = jax.nn.softmax(eiv_log_likelihood + prior_log_density)
    latent_weights = jax.nn.softmax(latent_reference_log_likelihood + prior_log_density)
    ordinary_log_likelihood = jnp.sum(
        -0.5
        * (
            (measured_targets[None, :] - slope_grid[:, None] * measured_inputs[None, :])
            / observation_scale
        )
        ** 2,
        axis=1,
    )
    ordinary_weights = jax.nn.softmax(ordinary_log_likelihood + prior_log_density)
    eiv_mean = jnp.sum(eiv_weights * slope_grid)
    latent_mean = jnp.sum(latent_weights * slope_grid)
    ordinary_mean = jnp.sum(ordinary_weights * slope_grid)
    eiv_variance = jnp.sum(eiv_weights * (slope_grid - eiv_mean) ** 2)
    latent_variance = jnp.sum(latent_weights * (slope_grid - latent_mean) ** 2)
    return _LatentRegressionReference(
        eiv_log_likelihood,
        eiv_mean,
        eiv_variance,
        latent_mean,
        latent_reference_log_likelihood,
        latent_variance,
        ordinary_mean,
    )


class _LowRankPropagation(NamedTuple):
    cold: Any
    compile_seconds: Any
    dense_output_memory: Any
    execute: Any
    factor_rank: Any
    input_dimension: Any
    low_rank_action_error: Any
    low_rank_hutchinson_error: Any
    low_rank_hutchinson_normalized_error: Any
    low_rank_variance_error: Any
    output_dimension: Any
    represented_memory: Any


def _low_rank_propagation(
    configuration: BenchmarkConfiguration,
    low_rank_key: jax.Array,
    output_key: jax.Array,
    probe_key: jax.Array,
    root_key: jax.Array,
    /,
) -> _LowRankPropagation:
    input_dimension = configuration.linearized_input_dimension
    output_dimension = configuration.linearized_output_dimension
    factor_rank = min(configuration.linearized_factor_rank, input_dimension)
    factors = jr.normal(low_rank_key, (factor_rank, input_dimension)) / jnp.sqrt(
        factor_rank
    )
    output_matrix = jr.normal(
        output_key,
        (output_dimension, input_dimension),
    ) / jnp.sqrt(input_dimension)
    low_rank = phx.uq.propagate_linearized(
        lambda value: output_matrix @ value,
        jnp.zeros(input_dimension),
        phx.uq.FactorCovariance(factors),
    )
    propagated_factors = output_matrix @ factors.T
    expected_variance = jnp.sum(propagated_factors**2, axis=1)
    observed_variance = low_rank.exact_variance(batch_size=max(1, factor_rank // 2))
    operator_low_rank = phx.uq.propagate_linearized(
        lambda value: output_matrix @ value,
        jnp.zeros(input_dimension),
        phx.uq.CovarianceOperator(lambda vector: factors.T @ (factors @ vector)),
    )
    output_probe = jr.normal(probe_key, (output_dimension,))
    expected_action = propagated_factors @ (propagated_factors.T @ output_probe)
    observed_action = operator_low_rank.covariance_vector_product(output_probe)
    low_rank_variance_error = jnp.linalg.norm(
        observed_variance - expected_variance
    ) / jnp.linalg.norm(expected_variance)
    low_rank_action_error = jnp.linalg.norm(
        observed_action - expected_action
    ) / jnp.linalg.norm(expected_action)
    hutchinson = operator_low_rank.estimate_variance(
        jr.fold_in(root_key, 2),
        num_probes=configuration.linearized_hutchinson_probes,
        batch_size=min(configuration.linearized_hutchinson_probes, 64),
    )
    low_rank_hutchinson_error = jnp.linalg.norm(
        hutchinson.variance - expected_variance
    ) / jnp.linalg.norm(expected_variance)
    low_rank_hutchinson_normalized_error = jnp.linalg.norm(
        hutchinson.variance - expected_variance
    ) / jnp.maximum(
        jnp.linalg.norm(hutchinson.standard_error),
        jnp.finfo(jnp.float64).eps,
    )
    cold, compile_seconds, execute = _jit_timings(
        lambda vector: operator_low_rank.covariance_vector_product(vector),
        output_probe,
        repetitions=configuration.jit_warm_repetitions,
    )
    represented_memory = factors.nbytes
    dense_output_memory = (
        output_dimension * output_dimension * jnp.dtype(jnp.float64).itemsize
    )
    return _LowRankPropagation(
        cold,
        compile_seconds,
        dense_output_memory,
        execute,
        factor_rank,
        input_dimension,
        low_rank_action_error,
        low_rank_hutchinson_error,
        low_rank_hutchinson_normalized_error,
        low_rank_variance_error,
        output_dimension,
        represented_memory,
    )


def linearized_uncertainty_propagation(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Validate matrix-free local covariance propagation and normalized EIV inference."""
    started = time.perf_counter()
    root_key = jr.key(seed)
    (
        affine_key,
        qmc_key,
        data_key,
        low_rank_key,
        output_key,
        probe_key,
    ) = jr.split(root_key, 6)

    propagation = _affine_nonlinear_propagation(
        affine_key,
        configuration,
        qmc_key,
        root_key,
    )

    latent = _latent_regression_reference(data_key)

    low_rank = _low_rank_propagation(
        configuration,
        low_rank_key,
        output_key,
        probe_key,
        root_key,
    )

    metrics = {
        "affine_representation_relative_error": metric(
            max(float(value) for value in propagation.affine_errors),
            "accuracy",
            maximum=1.0e-11,
        ),
        "affine_hutchinson_relative_error": metric(
            propagation.affine_hutchinson_error,
            "accuracy",
            maximum=0.15,
        ),
        "jcgm_common_effect_relative_error": metric(
            propagation.common_effect_error,
            "accuracy",
            maximum=1.0e-12,
        ),
        "nonlinear_qmc_covariance_relative_error": metric(
            propagation.nonlinear_covariance_errors[-1],
            "accuracy",
            maximum=0.08,
        ),
        "nonlinear_qmc_error_contraction": metric(
            propagation.nonlinear_covariance_errors[-1]
            / propagation.nonlinear_covariance_errors[0],
            "diagnostic",
        ),
        "eiv_latent_log_likelihood_max_error": metric(
            jnp.max(
                jnp.abs(
                    latent.eiv_log_likelihood - latent.latent_reference_log_likelihood
                )
            ),
            "accuracy",
            maximum=1.0e-8,
        ),
        "eiv_latent_posterior_mean_error": metric(
            jnp.abs(latent.eiv_mean - latent.latent_mean),
            "accuracy",
            maximum=1.0e-8,
        ),
        "eiv_latent_posterior_variance_relative_error": metric(
            jnp.abs(latent.eiv_variance - latent.latent_variance)
            / latent.latent_variance,
            "accuracy",
            maximum=1.0e-7,
        ),
        "ordinary_eiv_posterior_mean_discrepancy": metric(
            jnp.abs(latent.ordinary_mean - latent.latent_mean),
            "diagnostic",
        ),
        "low_rank_variance_relative_error": metric(
            low_rank.low_rank_variance_error,
            "accuracy",
            maximum=1.0e-11,
        ),
        "low_rank_operator_relative_error": metric(
            low_rank.low_rank_action_error,
            "accuracy",
            maximum=1.0e-11,
        ),
        "low_rank_hutchinson_relative_error": metric(
            low_rank.low_rank_hutchinson_error,
            "diagnostic",
        ),
        "low_rank_hutchinson_normalized_error": metric(
            low_rank.low_rank_hutchinson_normalized_error,
            "accuracy",
            maximum=3.0,
        ),
        "matrix_free_memory_reduction": metric(
            low_rank.dense_output_memory / low_rank.represented_memory,
            "diagnostic",
            minimum=100.0,
        ),
        "input_dimension": metric(low_rank.input_dimension, "diagnostic"),
        "output_dimension": metric(low_rank.output_dimension, "diagnostic"),
        "factor_rank": metric(low_rank.factor_rank, "diagnostic"),
        "represented_covariance_memory_bytes": metric(
            low_rank.represented_memory,
            "performance",
            unit="byte",
        ),
        "dense_output_covariance_memory_bytes": metric(
            low_rank.dense_output_memory,
            "diagnostic",
            unit="byte",
        ),
    }
    metrics.update(
        _performance_metrics(
            wall_seconds=time.perf_counter() - started,
            cold_seconds=low_rank.cold,
            compile_seconds=low_rank.compile_seconds,
            execution_seconds=low_rank.execute,
            sample_memory_bytes=low_rank.represented_memory,
        )
    )
    return ScenarioResult(
        name="linearized_uncertainty_propagation",
        description=linearized_uncertainty_propagation.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "qmc_design": phx.sampling.design_signature("sobol_scrambled"),
            "qmc_samples": configuration.linearized_qmc_samples,
            "nonlinear_scales": list(propagation.nonlinear_scales),
            "nonlinear_covariance_relative_errors": propagation.nonlinear_covariance_errors,
            "nonlinear_mean_errors": propagation.nonlinear_mean_errors,
            "input_dimension": low_rank.input_dimension,
            "output_dimension": low_rank.output_dimension,
            "factor_rank": low_rank.factor_rank,
            "hutchinson_probes": configuration.linearized_hutchinson_probes,
            "represented_covariance_memory_bytes": low_rank.represented_memory,
            "dense_output_covariance_memory_bytes": low_rank.dense_output_memory,
            "eiv_posterior_mean": float(latent.eiv_mean),
            "latent_reference_posterior_mean": float(latent.latent_mean),
            "ordinary_posterior_mean": float(latent.ordinary_mean),
        },
    )


class _VolatilityTrajectory(NamedTuple):
    factor_persistence: jax.Array
    idiosyncratic_variance: jax.Array
    loadings: jax.Array
    observation_array: jax.Array
    stationary_factor_variance: jax.Array
    stationary_volatility_variance: jax.Array
    true_factors_array: jax.Array
    true_volatilities_array: jax.Array
    volatility_innovation_variance: jax.Array
    volatility_mean: jax.Array
    volatility_persistence: jax.Array


def _simulate_volatility_trajectory(
    assets: int,
    factors: int,
    initial_key: jax.Array,
    loading_key: jax.Array,
    observation_key: jax.Array,
    steps: int,
    transition_key: jax.Array,
    /,
) -> _VolatilityTrajectory:
    factor_persistence = jnp.linspace(0.65, 0.8, factors)
    volatility_persistence = jnp.linspace(0.88, 0.95, factors)
    volatility_mean = jnp.linspace(-2.2, -1.7, factors)
    volatility_innovation_variance = jnp.linspace(0.025, 0.045, factors)
    idiosyncratic_variance = jnp.linspace(0.12, 0.2, assets)
    loadings = jr.normal(loading_key, (assets, factors)) / jnp.sqrt(factors)
    stationary_volatility_variance = volatility_innovation_variance / (
        1.0 - volatility_persistence**2
    )
    stationary_factor_variance = jnp.exp(volatility_mean) / (1.0 - factor_persistence**2)

    initial_factor_key, initial_volatility_key = jr.split(initial_key)
    factor = jnp.sqrt(stationary_factor_variance) * jr.normal(
        initial_factor_key, (factors,)
    )
    volatility = volatility_mean + jnp.sqrt(stationary_volatility_variance) * jr.normal(
        initial_volatility_key, (factors,)
    )
    true_factors = []
    true_volatilities = []
    observations = []
    transition_keys = jr.split(transition_key, steps)
    observation_keys = jr.split(observation_key, steps)
    for step in range(steps):
        volatility_noise_key, factor_noise_key = jr.split(transition_keys[step])
        volatility = (
            volatility_mean
            + volatility_persistence * (volatility - volatility_mean)
            + jnp.sqrt(volatility_innovation_variance)
            * jr.normal(volatility_noise_key, (factors,))
        )
        factor = factor_persistence * factor + jnp.exp(0.5 * volatility) * jr.normal(
            factor_noise_key, (factors,)
        )
        observation = loadings @ factor + jnp.sqrt(idiosyncratic_variance) * jr.normal(
            observation_keys[step], (assets,)
        )
        true_factors.append(factor)
        true_volatilities.append(volatility)
        observations.append(observation)
    true_factors_array = jnp.stack(true_factors)
    true_volatilities_array = jnp.stack(true_volatilities)
    observation_array = jnp.stack(observations)
    return _VolatilityTrajectory(
        factor_persistence,
        idiosyncratic_variance,
        loadings,
        observation_array,
        stationary_factor_variance,
        stationary_volatility_variance,
        true_factors_array,
        true_volatilities_array,
        volatility_innovation_variance,
        volatility_mean,
        volatility_persistence,
    )


class _JointVolatilityEstimates(NamedTuple):
    bellman: phx.uq.BellmanFilterResult
    bellman_seconds: float
    particle_filter: phx.uq.ParticleFilterResult
    particle_seconds: float


def _run_joint_volatility_filters(
    factors: int,
    joint_problem: phx.stochastic.StateSpaceProblem,
    particle_key: jax.Array,
    particles: int,
    /,
) -> _JointVolatilityEstimates:
    bellman, bellman_seconds = _timed_call(
        lambda: phx.uq.bellman_filter(
            joint_problem,
            method="optimization",
            curvature_damping=1.0e-6,
            optimizer_max_steps=64,
            max_dimension=max(64, 2 * factors),
        )
    )
    particle_filter, particle_seconds = _timed_call(
        lambda: phx.uq.bootstrap_particle_filter(
            particle_key,
            joint_problem,
            num_particles=particles,
            resampling_policy="ess",
        )
    )
    return _JointVolatilityEstimates(
        bellman,
        bellman_seconds,
        particle_filter,
        particle_seconds,
    )


class _MarginalizedVolatilityEstimates(NamedTuple):
    rb_filter: phx.uq.RaoBlackwellizedFilterResult
    rb_seconds: float
    rb_smoother: phx.uq.RaoBlackwellizedSmootherResult
    smoother_seconds: float


def _run_marginalized_volatility_filters(
    particles: int,
    rb_key: jax.Array,
    rb_problem: phx.uq.RaoBlackwellizedStateSpaceProblem,
    smoother_key: jax.Array,
    smoother_paths: int,
    /,
) -> _MarginalizedVolatilityEstimates:
    rb_filter, rb_seconds = _timed_call(
        lambda: phx.uq.rao_blackwellized_particle_filter(
            rb_key,
            rb_problem,
            num_particles=particles,
            resampling_policy="ess",
        )
    )
    rb_smoother, smoother_seconds = _timed_call(
        lambda: phx.uq.rao_blackwellized_particle_smoother(
            smoother_key,
            rb_filter,
            sample_shape=(smoother_paths,),
        )
    )
    return _MarginalizedVolatilityEstimates(
        rb_filter,
        rb_seconds,
        rb_smoother,
        smoother_seconds,
    )


def _compare_volatility_conditioners(
    assets: int,
    configuration: BenchmarkConfiguration,
    factors: int,
    idiosyncratic_variance: jax.Array,
    loadings: jax.Array,
    observation_array: jax.Array,
    stationary_factor_variance: jax.Array,
    /,
) -> tuple[float, float, float]:
    micro_mean = jnp.zeros(factors)
    micro_covariance = jnp.diag(stationary_factor_variance)
    micro_value = observation_array[0]
    micro_mask = jnp.ones(assets, dtype="bool")

    def diagonal_condition(mean: Any, covariance: Any, value: Any) -> Any:
        return _condition_affine_gaussian_diagonal(
            mean,
            covariance,
            loadings,
            jnp.zeros(assets),
            idiosyncratic_variance,
            value,
            micro_mask,
        )[:3]

    def dense_condition(mean: Any, covariance: Any, value: Any) -> Any:
        innovation = value - loadings @ mean
        innovation_covariance = loadings @ covariance @ loadings.T + jnp.diag(
            idiosyncratic_variance
        )
        scale = jnp.linalg.cholesky(innovation_covariance)
        gain = jnp.linalg.solve(innovation_covariance, loadings @ covariance).T
        posterior_mean = mean + gain @ innovation
        posterior_covariance = covariance - gain @ loadings @ covariance
        solved = jax.scipy.linalg.solve_triangular(
            scale, innovation[:, None], lower=True
        )[:, 0]
        log_likelihood = -0.5 * (
            jnp.sum(solved**2)
            + 2.0 * jnp.sum(jnp.log(jnp.diag(scale)))
            + assets * jnp.log(2.0 * jnp.pi)
        )
        return posterior_mean, posterior_covariance, log_likelihood

    diagonal_output = diagonal_condition(micro_mean, micro_covariance, micro_value)
    dense_output = dense_condition(micro_mean, micro_covariance, micro_value)
    _, _, diagonal_execute = _jit_timings(
        diagonal_condition,
        micro_mean,
        micro_covariance,
        micro_value,
        repetitions=configuration.jit_warm_repetitions,
    )
    _, _, dense_execute = _jit_timings(
        dense_condition,
        micro_mean,
        micro_covariance,
        micro_value,
        repetitions=configuration.jit_warm_repetitions,
    )
    conditional_error = max(
        float(jnp.max(jnp.abs(left - right)))
        for left, right in zip(diagonal_output, dense_output, strict=True)
    )
    return (
        conditional_error,
        dense_execute,
        diagonal_execute,
    )


def _volatility_run_evidence(
    trajectory: _VolatilityTrajectory,
    joint: _JointVolatilityEstimates,
    marginalized: _MarginalizedVolatilityEstimates,
    configuration: BenchmarkConfiguration,
    assets: int,
    factors: int,
    started: float,
    /,
) -> tuple[dict[str, Metric], float, float]:
    particle_weights = jnp.exp(joint.particle_filter.log_weights)
    particle_mean = jnp.sum(
        particle_weights[..., None] * joint.particle_filter.particles, axis=-2
    )
    rb_weights = jnp.exp(marginalized.rb_filter.log_weights)
    rb_factor_mean = jnp.sum(
        rb_weights[..., None] * marginalized.rb_filter.linear_means, axis=-2
    )
    rb_volatility_mean = jnp.sum(
        rb_weights[..., None] * marginalized.rb_filter.nonlinear_particles, axis=-2
    )
    smoothed_factor_mean = jnp.mean(marginalized.rb_smoother.linear_means, axis=0)
    smoothed_volatility_mean = jnp.mean(
        marginalized.rb_smoother.backward_simulation.nonlinear_paths, axis=0
    )

    def rmse(estimate: Any, truth: Any) -> Any:
        return jnp.sqrt(jnp.mean((estimate - truth) ** 2))

    (
        conditional_error,
        dense_execute,
        diagonal_execute,
    ) = _compare_volatility_conditioners(
        assets,
        configuration,
        factors,
        trajectory.idiosyncratic_variance,
        trajectory.loadings,
        trajectory.observation_array,
        trajectory.stationary_factor_variance,
    )

    def array_bytes(value: Any) -> Any:
        return sum(
            leaf.size * leaf.dtype.itemsize
            for leaf in jax.tree_util.tree_leaves(value)
            if eqx.is_array(leaf)
        )

    metrics = {
        "bellman_factor_rmse": metric(
            rmse(
                joint.bellman.filtered_modes[..., :factors], trajectory.true_factors_array
            ),
            "diagnostic",
        ),
        "bellman_log_volatility_rmse": metric(
            rmse(
                joint.bellman.filtered_modes[..., factors:],
                trajectory.true_volatilities_array,
            ),
            "diagnostic",
        ),
        "particle_factor_rmse": metric(
            rmse(particle_mean[..., :factors], trajectory.true_factors_array),
            "diagnostic",
        ),
        "particle_log_volatility_rmse": metric(
            rmse(particle_mean[..., factors:], trajectory.true_volatilities_array),
            "diagnostic",
        ),
        "rb_factor_rmse": metric(
            rmse(rb_factor_mean, trajectory.true_factors_array), "diagnostic"
        ),
        "rb_log_volatility_rmse": metric(
            rmse(rb_volatility_mean, trajectory.true_volatilities_array), "diagnostic"
        ),
        "rb_smoothed_factor_rmse": metric(
            rmse(smoothed_factor_mean, trajectory.true_factors_array), "diagnostic"
        ),
        "rb_smoothed_log_volatility_rmse": metric(
            rmse(smoothed_volatility_mean, trajectory.true_volatilities_array),
            "diagnostic",
        ),
        "bellman_pseudo_log_likelihood": metric(
            joint.bellman.final_state.pseudo_log_likelihood, "diagnostic"
        ),
        "particle_log_likelihood": metric(
            joint.particle_filter.final_state.log_likelihood, "diagnostic"
        ),
        "rb_log_likelihood": metric(
            marginalized.rb_filter.final_state.log_likelihood, "diagnostic"
        ),
        "particle_mean_effective_sample_size": metric(
            jnp.mean(joint.particle_filter.effective_sample_sizes), "diagnostic"
        ),
        "rb_mean_effective_sample_size": metric(
            jnp.mean(marginalized.rb_filter.effective_sample_sizes), "diagnostic"
        ),
        "bellman_valid_fraction": metric(
            jnp.mean(joint.bellman.valid), "convergence", minimum=1.0
        ),
        "particle_valid_fraction": metric(
            jnp.mean(joint.particle_filter.valid), "convergence", minimum=1.0
        ),
        "rb_valid_fraction": metric(
            jnp.mean(marginalized.rb_filter.valid), "convergence", minimum=1.0
        ),
        "rb_smoother_valid_fraction": metric(
            jnp.mean(marginalized.rb_smoother.valid), "convergence", minimum=1.0
        ),
        "bellman_pseudo_likelihood_valid_fraction": metric(
            jnp.mean(joint.bellman.pseudo_likelihood_valid),
            "convergence",
            minimum=1.0,
        ),
        "bellman_successful_step_count": metric(
            jnp.sum(joint.bellman.valid), "diagnostic"
        ),
        "particle_successful_step_count": metric(
            jnp.sum(joint.particle_filter.valid), "diagnostic"
        ),
        "rb_successful_step_count": metric(
            jnp.sum(marginalized.rb_filter.valid), "diagnostic"
        ),
        "rb_smoother_successful_step_count": metric(
            jnp.sum(marginalized.rb_smoother.valid), "diagnostic"
        ),
        "particle_resampling_count": metric(
            jnp.sum(joint.particle_filter.resampled), "diagnostic"
        ),
        "rb_resampling_count": metric(
            jnp.sum(marginalized.rb_filter.resampled), "diagnostic"
        ),
        "conditional_diagonal_dense_max_error": metric(
            conditional_error, "accuracy", maximum=1.0e-10
        ),
        "conditional_diagonal_speedup": metric(
            dense_execute / diagonal_execute, "diagnostic"
        ),
        "bellman_seconds": metric(joint.bellman_seconds, "performance", unit="s"),
        "particle_seconds": metric(joint.particle_seconds, "performance", unit="s"),
        "rb_filter_seconds": metric(marginalized.rb_seconds, "performance", unit="s"),
        "rb_smoother_seconds": metric(
            marginalized.smoother_seconds, "performance", unit="s"
        ),
        "bellman_result_memory_bytes": metric(
            array_bytes(joint.bellman), "performance", unit="byte"
        ),
        "particle_result_memory_bytes": metric(
            array_bytes(joint.particle_filter), "performance", unit="byte"
        ),
        "rb_filter_result_memory_bytes": metric(
            array_bytes(marginalized.rb_filter), "performance", unit="byte"
        ),
        "rb_smoother_result_memory_bytes": metric(
            array_bytes(marginalized.rb_smoother), "performance", unit="byte"
        ),
        "wall_seconds": metric(time.perf_counter() - started, "performance", unit="s"),
    }
    return metrics, dense_execute, diagonal_execute


def _volatility_status_counts(values: jax.Array, /) -> dict[str, int]:
    codes = tuple(jax.device_get(values).reshape(-1).tolist())
    return {str(code): codes.count(code) for code in sorted(set(codes))}


def dynamic_factor_stochastic_volatility(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Compare generic Bellman, bootstrap, and conditionally linear DFSV inference."""
    started = time.perf_counter()
    root_key = jr.key(seed)
    (
        loading_key,
        initial_key,
        transition_key,
        observation_key,
        particle_key,
        rb_key,
        smoother_key,
    ) = jr.split(root_key, 7)
    assets = configuration.dfsv_assets
    steps = configuration.dfsv_steps
    factors = configuration.dfsv_factors
    particles = configuration.dfsv_particles
    smoother_paths = configuration.dfsv_smoother_paths
    trajectory = _simulate_volatility_trajectory(
        assets,
        factors,
        initial_key,
        loading_key,
        observation_key,
        steps,
        transition_key,
    )
    (
        factor_persistence,
        idiosyncratic_variance,
        loadings,
        observation_array,
        stationary_factor_variance,
        stationary_volatility_variance,
        _,
        _,
        volatility_innovation_variance,
        volatility_mean,
        volatility_persistence,
    ) = trajectory
    schedule = phx.stochastic.ObservationSequence(
        jnp.arange(1, steps + 1, dtype="float64"),
        observation_array,
        case_ids=("dfsv",),
        sequence_id=f"dfsv-{configuration.profile}",
    )
    joint_mean = jnp.concatenate((jnp.zeros(factors), volatility_mean))
    joint_covariance = jnp.diag(
        jnp.concatenate((stationary_factor_variance, stationary_volatility_variance))
    )

    def joint_sample(key: Any, state: Any, t0: Any, t1: Any, context: Any) -> Any:
        del t0, t1, context
        factor_key, volatility_key = jr.split(key)
        previous_factor = state[:factors]
        previous_volatility = state[factors:]
        next_volatility = (
            volatility_mean
            + volatility_persistence * (previous_volatility - volatility_mean)
            + jnp.sqrt(volatility_innovation_variance)
            * jr.normal(volatility_key, (factors,))
        )
        next_factor = factor_persistence * previous_factor + jnp.exp(
            0.5 * next_volatility
        ) * jr.normal(factor_key, (factors,))
        return jnp.concatenate((next_factor, next_volatility))

    def diagonal_gaussian_log_prob(value: Any, mean: Any, variance: Any) -> Any:
        residual = value - mean
        return -0.5 * jnp.sum(residual**2 / variance + jnp.log(2.0 * jnp.pi * variance))

    def joint_log_prob(
        next_state: Any, state: Any, t0: Any, t1: Any, context: Any
    ) -> Any:
        del t0, t1, context
        previous_factor = state[:factors]
        previous_volatility = state[factors:]
        next_factor = next_state[:factors]
        next_volatility = next_state[factors:]
        volatility_location = volatility_mean + volatility_persistence * (
            previous_volatility - volatility_mean
        )
        factor_location = factor_persistence * previous_factor
        return diagonal_gaussian_log_prob(
            next_volatility,
            volatility_location,
            volatility_innovation_variance,
        ) + diagonal_gaussian_log_prob(
            next_factor, factor_location, jnp.exp(next_volatility)
        )

    def observation_log_prob(
        value: Any, state: Any, time: Any, mask: Any, context: Any
    ) -> Any:
        del time, context
        residual = value - loadings @ state[:factors]
        terms = -0.5 * (
            residual**2 / idiosyncratic_variance
            + jnp.log(2.0 * jnp.pi * idiosyncratic_variance)
        )
        return jnp.sum(jnp.where(mask, terms, 0.0))

    joint_transition = phx.stochastic.CallableTransitionKernel(
        joint_sample,
        state_shape=(2 * factors,),
        process_id="dfsv-joint",
        approximation_id="exact-dfsv-transition",
        log_prob_fn=joint_log_prob,
    )
    joint_observation = phx.stochastic.CallableObservationModel(
        lambda state, time, context: loadings @ state[:factors],
        observation_log_prob,
        lambda key, state, time, sample_shape, context: (
            loadings @ state[:factors]
            + jnp.sqrt(idiosyncratic_variance) * jr.normal(key, sample_shape + (assets,))
        ),
        state_shape=(2 * factors,),
        observation_shape=(assets,),
        observation_id="dfsv-returns",
    )
    joint_problem = phx.stochastic.StateSpaceProblem(
        phx.stochastic.StateSpaceModel(
            phx.stochastic.GaussianStatePrior(
                joint_mean,
                joint_covariance,
                state_shape=(2 * factors,),
                prior_id="dfsv-joint-prior",
            ),
            joint_transition,
            joint_observation,
            model_id="dfsv-joint-model",
        ),
        schedule,
        initial_time=0.0,
        problem_id="dfsv-joint-problem",
    )

    joint = _run_joint_volatility_filters(
        factors,
        joint_problem,
        particle_key,
        particles,
    )

    def volatility_sample(key: Any, state: Any, t0: Any, t1: Any, context: Any) -> Any:
        del t0, t1, context
        return (
            volatility_mean
            + volatility_persistence * (state - volatility_mean)
            + jnp.sqrt(volatility_innovation_variance) * jr.normal(key, (factors,))
        )

    def volatility_log_prob(
        next_state: Any, state: Any, t0: Any, t1: Any, context: Any
    ) -> Any:
        del t0, t1, context
        location = volatility_mean + volatility_persistence * (state - volatility_mean)
        return diagonal_gaussian_log_prob(
            next_state, location, volatility_innovation_variance
        )

    diagonal_observation_noise = phx.uq.DiagonalCovariance(idiosyncratic_variance)
    rb_model = phx.uq.RaoBlackwellizedStateSpaceModel(
        phx.stochastic.GaussianStatePrior(
            volatility_mean,
            jnp.diag(stationary_volatility_variance),
            state_shape=(factors,),
            prior_id="dfsv-volatility-prior",
        ),
        phx.stochastic.CallableTransitionKernel(
            volatility_sample,
            state_shape=(factors,),
            process_id="dfsv-volatility",
            approximation_id="exact-dfsv-volatility",
            log_prob_fn=volatility_log_prob,
        ),
        lambda nonlinear, args: (
            jnp.zeros(factors),
            jnp.diag(stationary_factor_variance),
        ),
        lambda previous, nonlinear, t0, t1, context: (
            jnp.diag(factor_persistence),
            jnp.zeros(factors),
            jnp.diag(jnp.exp(nonlinear)),
        ),
        lambda nonlinear, time, context: (
            loadings,
            jnp.zeros(assets),
            diagonal_observation_noise,
        ),
        linear_state_shape=(factors,),
        observation_shape=(assets,),
        model_id="dfsv-conditionally-linear-model",
    )
    rb_problem = phx.uq.RaoBlackwellizedStateSpaceProblem(
        rb_model,
        schedule,
        initial_time=0.0,
        problem_id="dfsv-conditionally-linear-problem",
    )
    marginalized = _run_marginalized_volatility_filters(
        particles,
        rb_key,
        rb_problem,
        smoother_key,
        smoother_paths,
    )

    metrics, dense_execute, diagonal_execute = _volatility_run_evidence(
        trajectory,
        joint,
        marginalized,
        configuration,
        assets,
        factors,
        started,
    )
    return ScenarioResult(
        name="dynamic_factor_stochastic_volatility",
        description=dynamic_factor_stochastic_volatility.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "assets": assets,
            "steps": steps,
            "factors": factors,
            "particles": particles,
            "smoother_paths": smoother_paths,
            "bellman_curvature_damping": joint.bellman.curvature_damping,
            "bellman_status_counts": _volatility_status_counts(joint.bellman.status),
            "particle_status_counts": _volatility_status_counts(
                joint.particle_filter.status
            ),
            "rb_filter_status_counts": _volatility_status_counts(
                marginalized.rb_filter.status
            ),
            "rb_smoother_status_counts": _volatility_status_counts(
                marginalized.rb_smoother.status
            ),
            "diagonal_observation_noise": True,
            "conditional_dense_execute_seconds": dense_execute,
            "conditional_diagonal_execute_seconds": diagonal_execute,
        },
    )


class _ScalarFamilyWitness(NamedTuple):
    bernoulli_cold: Any
    bernoulli_compile: Any
    bernoulli_execute: Any
    bernoulli_loss: Any
    bernoulli_natural: Any
    bernoulli_score: Any
    bernoulli_targets: Any
    bernoulli_values: Any
    direct_bernoulli: Any
    direct_poisson: Any
    direct_projection_mean: Any
    merged: Any
    merged_seconds: Any
    one_shot: Any
    one_shot_seconds: Any
    poisson_cold: Any
    poisson_compile: Any
    poisson_execute: Any
    poisson_family: Any
    poisson_loss: Any
    poisson_natural: Any
    poisson_score: Any
    poisson_targets: Any
    poisson_values: Any


def _scalar_family_witness(
    keys: jax.Array,
    repetitions: int,
    sample_count: int,
    /,
) -> _ScalarFamilyWitness:
    bernoulli_family = phx.uq.BernoulliFamily()
    poisson_family = phx.uq.PoissonFamily()
    bernoulli_natural = 0.6 * jr.normal(keys[0], (sample_count,))
    bernoulli_targets = jr.bernoulli(keys[1], jax.nn.sigmoid(bernoulli_natural)).astype(
        "float64"
    )
    poisson_natural = 0.3 + 0.4 * jr.normal(keys[2], (sample_count,))
    poisson_targets = jr.poisson(keys[3], jnp.exp(poisson_natural)).astype("float64")

    def bernoulli_log_prob(natural: Any, targets: Any) -> Any:
        return bernoulli_family.log_prob(
            bernoulli_family.natural(natural[..., None]), targets
        )

    def poisson_log_prob(natural: Any, targets: Any) -> Any:
        return poisson_family.log_prob(
            poisson_family.natural(natural[..., None]), targets
        )

    bernoulli_cold, bernoulli_compile, bernoulli_execute = _jit_timings(
        bernoulli_log_prob,
        bernoulli_natural,
        bernoulli_targets,
        repetitions=repetitions,
    )
    poisson_cold, poisson_compile, poisson_execute = _jit_timings(
        poisson_log_prob,
        poisson_natural,
        poisson_targets,
        repetitions=repetitions,
    )
    bernoulli_values = bernoulli_log_prob(bernoulli_natural, bernoulli_targets)
    poisson_values = poisson_log_prob(poisson_natural, poisson_targets)
    direct_bernoulli = bernoulli_targets * jax.nn.log_sigmoid(bernoulli_natural) + (
        1.0 - bernoulli_targets
    ) * jax.nn.log_sigmoid(-bernoulli_natural)
    direct_poisson = (
        poisson_targets * poisson_natural
        - jnp.exp(poisson_natural)
        - jsp.special.gammaln(poisson_targets + 1.0)
    )
    bernoulli_coordinates = bernoulli_family.natural(bernoulli_natural[..., None])
    poisson_coordinates = poisson_family.natural(poisson_natural[..., None])
    bernoulli_loss = bernoulli_family.canonical_loss(
        bernoulli_coordinates, bernoulli_targets
    )
    poisson_loss = poisson_family.canonical_loss(poisson_coordinates, poisson_targets)
    bernoulli_score = bernoulli_family.canonical_score(
        bernoulli_coordinates, bernoulli_targets
    )[..., 0]
    poisson_score = poisson_family.canonical_score(poisson_coordinates, poisson_targets)[
        ..., 0
    ]

    projection_log_weights = 0.7 * jr.normal(keys[4], (sample_count,))
    one_shot, one_shot_seconds = _timed_call(
        lambda: phx.uq.project_exponential_family(
            bernoulli_family,
            bernoulli_targets,
            log_weights=projection_log_weights,
        )
    )
    midpoint = sample_count // 2

    def merged_projection() -> Any:
        left = phx.uq.ExponentialFamilyProjectionAccumulator.from_log_weights(
            bernoulli_family,
            bernoulli_targets[:midpoint],
            projection_log_weights[:midpoint],
        )
        right = phx.uq.ExponentialFamilyProjectionAccumulator.from_log_weights(
            bernoulli_family,
            bernoulli_targets[midpoint:],
            projection_log_weights[midpoint:],
        )
        return left.merge(right).finalize()

    merged, merged_seconds = _timed_call(merged_projection)
    direct_projection_mean = jnp.sum(
        jax.nn.softmax(projection_log_weights) * bernoulli_targets
    )
    return _ScalarFamilyWitness(
        bernoulli_cold,
        bernoulli_compile,
        bernoulli_execute,
        bernoulli_loss,
        bernoulli_natural,
        bernoulli_score,
        bernoulli_targets,
        bernoulli_values,
        direct_bernoulli,
        direct_poisson,
        direct_projection_mean,
        merged,
        merged_seconds,
        one_shot,
        one_shot_seconds,
        poisson_cold,
        poisson_compile,
        poisson_execute,
        poisson_family,
        poisson_loss,
        poisson_natural,
        poisson_score,
        poisson_targets,
        poisson_values,
    )


class _FisherWitness(NamedTuple):
    dense_fisher_action: Any
    direct_parameter_action: Any
    fisher_action: Any
    fisher_cold: Any
    fisher_compile: Any
    fisher_execute: Any
    natural_dimension: Any
    parameter_action: Any
    parameter_cold: Any
    parameter_compile: Any
    parameter_dimension: Any
    parameter_execute: Any


def _fisher_witness(
    configuration: BenchmarkConfiguration,
    keys: jax.Array,
    poisson_family: phx.uq.PoissonFamily,
    repetitions: int,
    /,
) -> _FisherWitness:
    normal_family = phx.uq.NormalFamily()
    normal_natural = jnp.asarray([0.2, -0.7])
    normal_direction = jnp.asarray([0.4, -0.3])

    def family_fisher(natural: Any, direction: Any) -> Any:
        return phx.uq.exponential_family_fisher_action(
            normal_family,
            normal_family.natural(natural),
            direction,
        ).action

    fisher_cold, fisher_compile, fisher_execute = _jit_timings(
        family_fisher,
        normal_natural,
        normal_direction,
        repetitions=repetitions,
    )
    fisher_action = family_fisher(normal_natural, normal_direction)
    dense_fisher_action = (
        jax.hessian(
            lambda values: normal_family.log_normalizer(normal_family.natural(values))
        )(normal_natural)
        @ normal_direction
    )

    parameter_dimension = int(configuration.linearized_input_dimension)
    natural_dimension = 4 * parameter_dimension
    design = jr.normal(keys[5], (natural_dimension, parameter_dimension)) / jnp.sqrt(
        parameter_dimension
    )
    parameters = 0.2 * jr.normal(keys[6], (parameter_dimension,))
    parameter_direction = jr.normal(keys[7], (parameter_dimension,))

    def natural_fn(values: Any) -> Any:
        return (design @ values - 0.2)[..., None]

    def parameter_fisher(values: Any, direction: Any) -> Any:
        return phx.uq.exponential_family_parameter_fisher_action(
            poisson_family,
            natural_fn,
            values,
            direction,
        ).action

    parameter_cold, parameter_compile, parameter_execute = _jit_timings(
        parameter_fisher,
        parameters,
        parameter_direction,
        repetitions=repetitions,
    )
    parameter_action = parameter_fisher(parameters, parameter_direction)
    rates = jnp.exp(design @ parameters - 0.2)
    direct_parameter_action = design.T @ (rates * (design @ parameter_direction))
    return _FisherWitness(
        dense_fisher_action,
        direct_parameter_action,
        fisher_action,
        fisher_cold,
        fisher_compile,
        fisher_execute,
        natural_dimension,
        parameter_action,
        parameter_cold,
        parameter_compile,
        parameter_dimension,
        parameter_execute,
    )


class _CategoricalWitness(NamedTuple):
    categorical_cold: Any
    categorical_compile: Any
    categorical_execute: Any
    categorical_values: Any
    direct_categorical: Any
    structured_count: Any


def _categorical_witness(
    keys: jax.Array,
    repetitions: int,
    sample_count: int,
    /,
) -> _CategoricalWitness:
    structured_count = min(sample_count, 2_048)
    categorical_family = phx.uq.CategoricalFamily(5)
    categorical_logits = 0.7 * jr.normal(keys[8], (structured_count, 5))
    categorical_targets = jr.categorical(keys[9], categorical_logits).astype("float64")

    def categorical_log_prob(logits: Any, targets: Any) -> Any:
        return categorical_family.log_prob(
            categorical_family.natural_from_logits(logits), targets
        )

    categorical_cold, categorical_compile, categorical_execute = _jit_timings(
        categorical_log_prob,
        categorical_logits,
        categorical_targets,
        repetitions=repetitions,
    )
    categorical_values = categorical_log_prob(categorical_logits, categorical_targets)
    direct_categorical = jnp.take_along_axis(
        jax.nn.log_softmax(categorical_logits, axis=-1),
        categorical_targets.astype(jnp.int32)[..., None],
        axis=-1,
    )[..., 0]
    return _CategoricalWitness(
        categorical_cold,
        categorical_compile,
        categorical_execute,
        categorical_values,
        direct_categorical,
        structured_count,
    )


class _GammaWitness(NamedTuple):
    direct_gamma_mean: Any
    gamma_cold: Any
    gamma_compile: Any
    gamma_conversion: Any
    gamma_execute: Any
    gamma_mean: Any
    gamma_natural: Any


def _gamma_witness(
    keys: jax.Array,
    repetitions: int,
    structured_count: int,
    /,
) -> _GammaWitness:
    gamma_family = phx.uq.GammaFamily()
    gamma_shapes = 0.2 + jnp.exp(0.6 * jr.normal(keys[10], (structured_count,)))
    gamma_rates = 0.2 + jnp.exp(0.5 * jr.normal(keys[11], (structured_count,)))
    gamma_natural = gamma_family.natural_from_shape_rate(gamma_shapes, gamma_rates)
    gamma_mean = gamma_family.mean_from_natural(gamma_natural).values
    direct_gamma_mean = jnp.stack(
        (
            jsp.special.digamma(gamma_shapes) - jnp.log(gamma_rates),
            gamma_shapes / gamma_rates,
        ),
        axis=-1,
    )

    def gamma_round_trip(values: Any) -> Any:
        return gamma_family.natural_from_mean(
            gamma_family.mean_from_natural(gamma_family.natural(values))
        )

    gamma_cold, gamma_compile, gamma_execute = _jit_timings(
        gamma_round_trip,
        gamma_natural.values,
        repetitions=repetitions,
    )
    gamma_conversion = gamma_round_trip(gamma_natural.values)
    return _GammaWitness(
        direct_gamma_mean,
        gamma_cold,
        gamma_compile,
        gamma_conversion,
        gamma_execute,
        gamma_mean,
        gamma_natural,
    )


class _MultivariateNormalWitness(NamedTuple):
    dense_multivariate_fisher: Any
    factor_covariance: Any
    factor_location: Any
    multivariate_covariance: Any
    multivariate_fisher: Any
    multivariate_location: Any
    reconstructed_covariance: Any
    reconstructed_location: Any


def _multivariate_normal_witness() -> _MultivariateNormalWitness:
    multivariate_family = phx.uq.MultivariateNormalFamily(4)
    multivariate_location = jnp.asarray([0.2, -0.4, 0.7, 0.1])
    covariance_root = jnp.asarray(
        [
            [1.1, 0.0, 0.0, 0.0],
            [0.2, 0.9, 0.0, 0.0],
            [-0.1, 0.3, 1.2, 0.0],
            [0.1, 0.0, 0.2, 0.8],
        ]
    )
    multivariate_covariance = covariance_root @ covariance_root.T
    multivariate_natural = multivariate_family.natural_from_location_covariance(
        multivariate_location, multivariate_covariance
    )
    reconstructed_location, reconstructed_covariance = (
        multivariate_family.location_covariance_from_natural(multivariate_natural)
    )
    multivariate_direction = jnp.linspace(
        -0.4, 0.6, multivariate_family.signature.dimension
    )
    multivariate_fisher = multivariate_family.fisher_action(
        multivariate_natural, multivariate_direction
    )
    dense_multivariate_fisher = (
        jax.hessian(
            lambda values: multivariate_family.log_normalizer(
                multivariate_family.natural(values)
            )
        )(multivariate_natural.values)
        @ multivariate_direction
    )
    factor_location, gaussian_factor = phx.uq.gaussian_factor_from_multivariate_normal(
        multivariate_family.law(multivariate_natural)
    )
    factor_conversion = phx.uq.multivariate_normal_from_gaussian_factor(
        multivariate_family, factor_location, gaussian_factor
    )
    factor_location, factor_covariance = (
        multivariate_family.location_covariance_from_natural(factor_conversion.natural)
    )
    return _MultivariateNormalWitness(
        dense_multivariate_fisher,
        factor_covariance,
        factor_location,
        multivariate_covariance,
        multivariate_fisher,
        multivariate_location,
        reconstructed_covariance,
        reconstructed_location,
    )


class _SimplexConjugateWitness(NamedTuple):
    direct_dirichlet_mean: Any
    direct_simplex_log_volume: Any
    dirichlet_categorical: Any
    dirichlet_cold: Any
    dirichlet_compile: Any
    dirichlet_conversion: Any
    dirichlet_execute: Any
    dirichlet_mean: Any
    dirichlet_natural: Any
    gamma_poisson: Any
    gamma_poisson_rate: Any
    gamma_poisson_shape: Any
    simplex_bijector: Any
    simplex_raw: Any


def _simplex_conjugate_witness(
    keys: jax.Array,
    repetitions: int,
    structured_count: int,
    /,
) -> _SimplexConjugateWitness:
    dirichlet_family = phx.uq.DirichletFamily(5)
    dirichlet_concentration = 0.15 + jnp.exp(
        0.7 * jr.normal(keys[12], (structured_count, 5))
    )
    dirichlet_natural = dirichlet_family.natural_from_concentration(
        dirichlet_concentration
    )
    dirichlet_mean = dirichlet_family.mean_from_natural(dirichlet_natural).values
    direct_dirichlet_mean = jsp.special.digamma(
        dirichlet_concentration
    ) - jsp.special.digamma(jnp.sum(dirichlet_concentration, axis=-1, keepdims=True))

    def dirichlet_round_trip(values: Any) -> Any:
        return dirichlet_family.natural_from_mean(
            dirichlet_family.mean_from_natural(dirichlet_family.natural(values))
        )

    dirichlet_cold, dirichlet_compile, dirichlet_execute = _jit_timings(
        dirichlet_round_trip,
        dirichlet_natural.values,
        repetitions=repetitions,
    )
    dirichlet_conversion = dirichlet_round_trip(dirichlet_natural.values)
    simplex_bijector = phx.uq.SimplexBijector(5)
    simplex_raw = 0.5 * jr.normal(keys[13], (4,))
    simplex_jacobian = jax.jacobian(simplex_bijector.forward)(simplex_raw)
    direct_simplex_log_volume = (
        0.5 * jnp.linalg.slogdet(simplex_jacobian.T @ simplex_jacobian)[1]
    )

    gamma_poisson = phx.uq.GammaPoissonConjugacy(2.0, 1.5).update(
        jnp.asarray([0.0, 2.0, 3.0]),
        exposure=jnp.asarray([1.0, 0.5, 2.0]),
    )
    gamma_poisson_shape, gamma_poisson_rate = gamma_poisson.posterior_shape_rate
    dirichlet_categorical = phx.uq.DirichletCategoricalConjugacy(
        jnp.asarray([1.0, 2.0, 3.0])
    ).update(jnp.asarray([0, 2, 1, 2, 2]))
    return _SimplexConjugateWitness(
        direct_dirichlet_mean,
        direct_simplex_log_volume,
        dirichlet_categorical,
        dirichlet_cold,
        dirichlet_compile,
        dirichlet_conversion,
        dirichlet_execute,
        dirichlet_mean,
        dirichlet_natural,
        gamma_poisson,
        gamma_poisson_rate,
        gamma_poisson_shape,
        simplex_bijector,
        simplex_raw,
    )


def _exponential_family_accuracy_metrics(
    scalar: _ScalarFamilyWitness,
    fisher: _FisherWitness,
    categorical: _CategoricalWitness,
    gamma: _GammaWitness,
    multivariate: _MultivariateNormalWitness,
    simplex: _SimplexConjugateWitness,
    /,
) -> dict[str, Metric]:
    maximum_kernel_error = jnp.maximum(
        jnp.max(jnp.abs(scalar.bernoulli_values - scalar.direct_bernoulli)),
        jnp.max(jnp.abs(scalar.poisson_values - scalar.direct_poisson)),
    )
    maximum_loss_error = jnp.maximum(
        jnp.max(
            jnp.abs(
                scalar.bernoulli_loss
                - (
                    jax.nn.softplus(scalar.bernoulli_natural)
                    - scalar.bernoulli_targets * scalar.bernoulli_natural
                )
            )
        ),
        jnp.max(
            jnp.abs(
                scalar.poisson_loss
                - (
                    jnp.exp(scalar.poisson_natural)
                    - scalar.poisson_targets * scalar.poisson_natural
                )
            )
        ),
    )
    maximum_score_error = jnp.maximum(
        jnp.max(
            jnp.abs(
                scalar.bernoulli_score
                - (jax.nn.sigmoid(scalar.bernoulli_natural) - scalar.bernoulli_targets)
            )
        ),
        jnp.max(
            jnp.abs(
                scalar.poisson_score
                - (jnp.exp(scalar.poisson_natural) - scalar.poisson_targets)
            )
        ),
    )
    return {
        "canonical_log_probability_max_error": metric(
            maximum_kernel_error, "accuracy", maximum=2.0e-12
        ),
        "canonical_loss_max_error": metric(
            maximum_loss_error, "accuracy", maximum=2.0e-12
        ),
        "canonical_score_max_error": metric(
            maximum_score_error, "accuracy", maximum=2.0e-12
        ),
        "categorical_log_probability_max_error": metric(
            jnp.max(
                jnp.abs(categorical.categorical_values - categorical.direct_categorical)
            ),
            "accuracy",
            maximum=2.0e-12,
        ),
        "gamma_mean_coordinates_max_error": metric(
            jnp.max(jnp.abs(gamma.gamma_mean - gamma.direct_gamma_mean)),
            "accuracy",
            maximum=2.0e-12,
        ),
        "gamma_inverse_max_error": metric(
            jnp.max(
                jnp.abs(
                    gamma.gamma_conversion.natural.values - gamma.gamma_natural.values
                )
            ),
            "accuracy",
            maximum=2.0e-8,
        ),
        "gamma_inverse_valid_fraction": metric(
            jnp.mean(gamma.gamma_conversion.valid.astype("float64")),
            "convergence",
            minimum=1.0,
        ),
        "multivariate_normal_round_trip_max_error": metric(
            jnp.maximum(
                jnp.max(
                    jnp.abs(
                        multivariate.reconstructed_location
                        - multivariate.multivariate_location
                    )
                ),
                jnp.max(
                    jnp.abs(
                        multivariate.reconstructed_covariance
                        - multivariate.multivariate_covariance
                    )
                ),
            ),
            "accuracy",
            maximum=2.0e-11,
        ),
        "multivariate_normal_fisher_max_error": metric(
            jnp.max(
                jnp.abs(
                    multivariate.multivariate_fisher
                    - multivariate.dense_multivariate_fisher
                )
            ),
            "accuracy",
            maximum=2.0e-10,
        ),
        "gaussian_factor_bridge_max_error": metric(
            jnp.maximum(
                jnp.max(
                    jnp.abs(
                        multivariate.factor_location - multivariate.multivariate_location
                    )
                ),
                jnp.max(
                    jnp.abs(
                        multivariate.factor_covariance
                        - multivariate.multivariate_covariance
                    )
                ),
            ),
            "accuracy",
            maximum=2.0e-11,
        ),
        "dirichlet_mean_coordinates_max_error": metric(
            jnp.max(jnp.abs(simplex.dirichlet_mean - simplex.direct_dirichlet_mean)),
            "accuracy",
            maximum=2.0e-12,
        ),
        "dirichlet_inverse_max_error": metric(
            jnp.max(
                jnp.abs(
                    simplex.dirichlet_conversion.natural.values
                    - simplex.dirichlet_natural.values
                )
            ),
            "accuracy",
            maximum=3.0e-8,
        ),
        "dirichlet_inverse_valid_fraction": metric(
            jnp.mean(simplex.dirichlet_conversion.valid.astype("float64")),
            "convergence",
            minimum=1.0,
        ),
        "simplex_hausdorff_jacobian_error": metric(
            jnp.abs(
                simplex.simplex_bijector.forward_log_det_jacobian(simplex.simplex_raw)
                - simplex.direct_simplex_log_volume
            ),
            "accuracy",
            maximum=2.0e-12,
        ),
        "gamma_poisson_posterior_max_error": metric(
            jnp.maximum(
                jnp.abs(simplex.gamma_poisson_shape - 7.0),
                jnp.abs(simplex.gamma_poisson_rate - 5.0),
            ),
            "accuracy",
            maximum=2.0e-12,
        ),
        "dirichlet_categorical_posterior_max_error": metric(
            jnp.max(
                jnp.abs(
                    simplex.dirichlet_categorical.posterior_concentration
                    - jnp.asarray([2.0, 3.0, 6.0])
                )
            ),
            "accuracy",
            maximum=2.0e-12,
        ),
        "conjugate_update_valid_fraction": metric(
            0.5
            * (
                simplex.gamma_poisson.valid.astype("float64")
                + simplex.dirichlet_categorical.valid.astype("float64")
            ),
            "convergence",
            minimum=1.0,
        ),
        "projection_mean_max_error": metric(
            jnp.abs(
                scalar.one_shot.mean_coordinates.values[0] - scalar.direct_projection_mean
            ),
            "accuracy",
            maximum=2.0e-12,
        ),
        "merged_projection_max_error": metric(
            jnp.max(
                jnp.abs(
                    scalar.merged.mean_coordinates.values
                    - scalar.one_shot.mean_coordinates.values
                )
            ),
            "accuracy",
            maximum=2.0e-12,
        ),
        "family_fisher_max_error": metric(
            jnp.max(jnp.abs(fisher.fisher_action - fisher.dense_fisher_action)),
            "accuracy",
            maximum=2.0e-11,
        ),
        "parameter_fisher_max_error": metric(
            jnp.max(jnp.abs(fisher.parameter_action - fisher.direct_parameter_action)),
            "accuracy",
            maximum=2.0e-11,
        ),
        "projection_valid_fraction": metric(
            0.5
            * (
                scalar.one_shot.valid.astype("float64")
                + scalar.merged.valid.astype("float64")
            ),
            "convergence",
            minimum=1.0,
        ),
    }


def exponential_family_geometry(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Benchmark scalar, structured, simplex, conjugate, and Fisher kernels."""
    started = time.perf_counter()
    sample_count = int(configuration.exponential_family_samples)
    repetitions = int(configuration.exponential_family_repetitions)
    keys = jr.split(jr.key(seed), 14)
    scalar = _scalar_family_witness(keys, repetitions, sample_count)

    fisher = _fisher_witness(configuration, keys, scalar.poisson_family, repetitions)

    categorical = _categorical_witness(keys, repetitions, sample_count)

    gamma = _gamma_witness(keys, repetitions, categorical.structured_count)

    multivariate = _multivariate_normal_witness()

    simplex = _simplex_conjugate_witness(keys, repetitions, categorical.structured_count)

    metrics = {
        **_exponential_family_accuracy_metrics(
            scalar, fisher, categorical, gamma, multivariate, simplex
        ),
        "bernoulli_cold_seconds": metric(scalar.bernoulli_cold, "performance", unit="s"),
        "bernoulli_compile_seconds": metric(
            scalar.bernoulli_compile, "performance", unit="s"
        ),
        "bernoulli_execute_seconds": metric(
            scalar.bernoulli_execute, "performance", unit="s"
        ),
        "bernoulli_throughput": metric(
            sample_count / scalar.bernoulli_execute,
            "performance",
            unit="observation/s",
        ),
        "poisson_cold_seconds": metric(scalar.poisson_cold, "performance", unit="s"),
        "poisson_compile_seconds": metric(
            scalar.poisson_compile, "performance", unit="s"
        ),
        "poisson_execute_seconds": metric(
            scalar.poisson_execute, "performance", unit="s"
        ),
        "poisson_throughput": metric(
            sample_count / scalar.poisson_execute,
            "performance",
            unit="observation/s",
        ),
        "categorical_cold_seconds": metric(
            categorical.categorical_cold, "performance", unit="s"
        ),
        "categorical_compile_seconds": metric(
            categorical.categorical_compile, "performance", unit="s"
        ),
        "categorical_execute_seconds": metric(
            categorical.categorical_execute, "performance", unit="s"
        ),
        "categorical_throughput": metric(
            categorical.structured_count / categorical.categorical_execute,
            "performance",
            unit="observation/s",
        ),
        "gamma_inverse_cold_seconds": metric(gamma.gamma_cold, "performance", unit="s"),
        "gamma_inverse_compile_seconds": metric(
            gamma.gamma_compile, "performance", unit="s"
        ),
        "gamma_inverse_execute_seconds": metric(
            gamma.gamma_execute, "performance", unit="s"
        ),
        "dirichlet_inverse_cold_seconds": metric(
            simplex.dirichlet_cold, "performance", unit="s"
        ),
        "dirichlet_inverse_compile_seconds": metric(
            simplex.dirichlet_compile, "performance", unit="s"
        ),
        "dirichlet_inverse_execute_seconds": metric(
            simplex.dirichlet_execute, "performance", unit="s"
        ),
        "one_shot_projection_seconds": metric(
            scalar.one_shot_seconds, "performance", unit="s"
        ),
        "merged_projection_seconds": metric(
            scalar.merged_seconds, "performance", unit="s"
        ),
        "projection_merge_time_ratio": metric(
            scalar.merged_seconds / scalar.one_shot_seconds, "diagnostic"
        ),
        "family_fisher_cold_seconds": metric(fisher.fisher_cold, "performance", unit="s"),
        "family_fisher_compile_seconds": metric(
            fisher.fisher_compile, "performance", unit="s"
        ),
        "family_fisher_execute_seconds": metric(
            fisher.fisher_execute, "performance", unit="s"
        ),
        "parameter_fisher_cold_seconds": metric(
            fisher.parameter_cold, "performance", unit="s"
        ),
        "parameter_fisher_compile_seconds": metric(
            fisher.parameter_compile, "performance", unit="s"
        ),
        "parameter_fisher_execute_seconds": metric(
            fisher.parameter_execute, "performance", unit="s"
        ),
        "dense_parameter_fisher_reference_bytes": metric(
            fisher.parameter_dimension
            * fisher.parameter_dimension
            * jnp.dtype(jnp.float64).itemsize,
            "performance",
            unit="byte",
        ),
        "matrix_free_action_bytes": metric(
            fisher.parameter_action.nbytes, "performance", unit="byte"
        ),
        "wall_seconds": metric(time.perf_counter() - started, "performance", unit="s"),
    }
    return ScenarioResult(
        name="exponential_family_geometry",
        description=exponential_family_geometry.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "sample_count": sample_count,
            "timing_repetitions": repetitions,
            "structured_sample_count": categorical.structured_count,
            "symmetric_coordinate_chart": "orthonormal-svec",
            "simplex_measure": "hausdorff",
            "parameter_dimension": fisher.parameter_dimension,
            "parameter_natural_dimension": fisher.natural_dimension,
            "fisher_materialization": "matrix_free",
        },
    )


def multifidelity_target_prediction(
    configuration: BenchmarkConfiguration,
    seed: int,
) -> ScenarioResult:
    """Predict a fine-model QoI and select evaluations from a biased cheap model."""
    started = time.perf_counter()
    low = phx.fidelity.FidelityLevelSpec(
        "coarse",
        problem_id="parametric-response",
        observable_id="terminal-qoi",
        model_id="coarse-model",
        approximation_id="coarse",
        observable_contract_id="scalar-qoi",
    )
    high = phx.fidelity.FidelityLevelSpec(
        "fine",
        problem_id="parametric-response",
        observable_id="terminal-qoi",
        model_id="fine-model",
        approximation_id="fine",
        observable_contract_id="scalar-qoi",
    )
    hierarchy = phx.fidelity.FidelityHierarchy(
        (low, high),
        (phx.fidelity.FidelityRelation("coarse", "fine"),),
        target_level_id="fine",
    )
    path = hierarchy.linear_path()
    train_points = jnp.linspace(-1.0, 1.0, 13)
    cases = tuple(
        phx.fidelity.FidelityCaseSpec(
            jnp.asarray([point]),
            case_id=f"case-{index}",
        )
        for index, point in enumerate(train_points)
    )

    def target_function(x: Any) -> Any:
        return jnp.sin(2.0 * jnp.pi * x) + 0.2 * x

    def low_function(x: Any) -> Any:
        return 0.9 * jnp.sin(2.0 * jnp.pi * x) + 0.2 * x + 0.1

    high_indices = frozenset((1, 4, 7, 10))
    evaluations = []
    for index, point in enumerate(train_points):
        evaluations.append(
            phx.fidelity.FidelityEvaluation(
                low_function(point),
                case_id=f"case-{index}",
                pair_id=f"case-{index}",
                level_id="coarse",
                evaluator_id="benchmark-models",
                valid=True,
                cost=1.0,
                cost_unit="relative",
            )
        )
        if index in high_indices:
            evaluations.append(
                phx.fidelity.FidelityEvaluation(
                    target_function(point),
                    case_id=f"case-{index}",
                    pair_id=f"case-{index}",
                    level_id="fine",
                    evaluator_id="benchmark-models",
                    valid=True,
                    cost=25.0,
                    cost_unit="relative",
                )
            )
    dataset = phx.fidelity.FidelityDataset(
        hierarchy,
        cases,
        tuple(evaluations),
    )
    model = phx.uq.FidelityGaussianProcess(path, dataset)
    kernel = phx.uq.AutoregressiveFidelityKernel(
        path,
        (
            phx.kernels.SquaredExponentialKernel(length_scale=0.25),
            phx.kernels.AmplitudeKernel(
                phx.kernels.SquaredExponentialKernel(length_scale=0.25),
                0.2,
            ),
        ),
        transfer_coefficients=jnp.asarray([1.0]),
    )
    state = phx.uq.MultiOutputGaussianProcessLikelihoodState(
        kernel=kernel,
        noise_scale=jnp.asarray([0.01, 0.01]),
        jitter=1e-8,
    )
    query = jnp.linspace(-0.95, 0.95, 65)[:, None]
    condition, condition_seconds = _timed_call(
        lambda: model.condition_target(query, state=state)
    )
    truth = target_function(query[:, 0])
    rmse = jnp.sqrt(jnp.mean((condition.mean - truth) ** 2))
    candidate_points = jnp.linspace(-0.9, 0.9, 11)[:, None]
    acquisition_points = jnp.repeat(candidate_points, 2, axis=0)
    candidate_levels = tuple(
        level for _ in range(candidate_points.shape[0]) for level in ("coarse", "fine")
    )
    acquisition = phx.uq.select_fidelity_acquisition(
        model,
        state,
        acquisition_points,
        candidate_levels,
        phx.uq.TargetVarianceAcquisitionPolicy(
            path,
            query,
            jnp.asarray([1.0, 25.0]),
            batch_size=3,
            cost_unit="relative",
        ),
    )
    metrics = {
        "target_rmse": metric(float(rmse), "accuracy", maximum=0.3),
        "target_variance_reduction": metric(
            float(
                acquisition.initial_target_variance - acquisition.final_target_variance
            ),
            "convergence",
            minimum=1e-8,
        ),
        "condition_seconds": metric(
            condition_seconds,
            "performance",
            unit="s",
        ),
        "wall_seconds": metric(
            time.perf_counter() - started,
            "performance",
            unit="s",
        ),
    }
    return ScenarioResult(
        name="multifidelity_target_prediction",
        description=multifidelity_target_prediction.__doc__ or "",
        seed=seed,
        metrics=metrics,
        metadata={
            "profile": configuration.profile,
            "low_observations": train_points.size,
            "high_observations": len(high_indices),
            "selected_levels": list(acquisition.selected_level_ids),
            "path_id": path.path_id,
        },
    )


SCENARIOS: dict[str, Scenario] = {
    "elliptic_coefficient_inverse": elliptic_coefficient_inverse,
    "nonlinear_transformed_ode": nonlinear_transformed_ode,
    "neural_selected_subspace": neural_selected_subspace,
    "multimodal_tempered_inference": multimodal_tempered_inference,
    "misspecified_pde_discrepancy": misspecified_pde_discrepancy,
    "operator_conditioned_inverse_pde": operator_conditioned_inverse_pde,
    "correlated_vector_discrepancy": correlated_vector_discrepancy,
    "deep_kernel_likelihood_timing": deep_kernel_likelihood_timing,
    "flow_assisted_multimodal": flow_assisted_multimodal,
    "stochastic_gradient_regression": stochastic_gradient_regression,
    "linearized_uncertainty_propagation": linearized_uncertainty_propagation,
    "dynamic_factor_stochastic_volatility": dynamic_factor_stochastic_volatility,
    "multifidelity_target_prediction": multifidelity_target_prediction,
    "exponential_family_geometry": exponential_family_geometry,
    **GRAVITATIONAL_WAVE_SCENARIOS,
}


__all__ = ["SCENARIOS"]
