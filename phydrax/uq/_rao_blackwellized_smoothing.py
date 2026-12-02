#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import prod
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from .._strict import StrictModule
from ..linalg._dense_svd import economy_svd
from ..stochastic._state_space import _state_space_case_key, StateSpaceStepContext
from ..typing import PRNGKey
from ._backward_gaussian import (
    append_rows,
    assimilate_rows,
    GaussianRows,
    observation_rows,
    predicted_root,
    pullback_message,
    SquareRootState,
)
from ._gaussian_factor import (
    compress_gaussian_factor,
    gaussian_factor_from_covariance,
    GaussianFactor,
)
from ._particle import normalize_log_weights
from ._rao_blackwellized import (
    RaoBlackwellizedFilterResult,
    RaoBlackwellizedStateSpaceModel,
)


RAO_BLACKWELLIZED_SMOOTHER_SUCCESS = 0
RAO_BLACKWELLIZED_SMOOTHER_NONFINITE = 1


class RaoBlackwellizedBackwardSimulationResult(StrictModule):
    """Full-interval nonlinear paths with their particle-index provenance."""

    initial_nonlinear_states: Array
    nonlinear_paths: Array
    particle_indices: Array
    step_valid: Array
    valid: Array
    filter_result: RaoBlackwellizedFilterResult
    sample_shape: tuple[int, ...] = eqx.field(static=True)
    method_id: str = eqx.field(static=True)
    ancestry_gradient: str = eqx.field(static=True)
    model_id: str = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)
    sequence_id: str = eqx.field(static=True)
    input_id: str | None = eqx.field(static=True)
    process_id: str = eqx.field(static=True)
    approximation_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.valid


class RaoBlackwellizedSmootherResult(StrictModule):
    """Conditional RTS moments along full-interval nonlinear FFBSi paths."""

    linear_means: Array
    linear_covariances: Array
    gains: Array
    lag_one_covariances: Array
    valid: Array
    status: Array
    backward_simulation: RaoBlackwellizedBackwardSimulationResult
    sample_shape: tuple[int, ...] = eqx.field(static=True)
    method_id: str = eqx.field(static=True)
    ancestry_gradient: str = eqx.field(static=True)
    model_id: str = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)
    sequence_id: str = eqx.field(static=True)
    input_id: str | None = eqx.field(static=True)
    process_id: str = eqx.field(static=True)
    approximation_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        step_valid = self.backward_simulation.step_valid
        prefix = (1,) * len(self.sample_shape)
        schedule = step_valid.reshape(prefix + step_valid.shape)
        return jnp.all(self.valid | ~schedule, axis=-1)


def _sample_shape(value: tuple[int, ...], /) -> tuple[tuple[int, ...], int]:
    shape = tuple(value)
    if any(size <= 0 for size in shape):
        raise ValueError("sample_shape dimensions must be positive.")
    return shape, prod(shape) if shape else 1


class _Bank(NamedTuple):
    modes: Array
    means: Array
    covariances: Array
    weights: Array


class _History(NamedTuple):
    initial: _Bank
    steps: _Bank
    initial_time: Array
    times: Array
    active: Array
    valid: Array
    values: Array
    masks: Array


def _case_history(result: RaoBlackwellizedFilterResult, case: Array) -> _History:
    def aligned(data: Array) -> Array:
        return data.reshape(
            (len(result.case_ids),) + data.shape[len(result.case_shape) :]
        )[case]

    return _History(
        _Bank(
            *(
                aligned(v)
                for v in (
                    result.initial_nonlinear_particles,
                    result.initial_linear_means,
                    result.initial_linear_covariances,
                    result.initial_log_weights,
                )
            )
        ),
        _Bank(
            *(
                aligned(v)
                for v in (
                    result.nonlinear_particles,
                    result.linear_means,
                    result.linear_covariances,
                    result.log_weights,
                )
            )
        ),
        aligned(result.problem.initial_time),
        aligned(result.times),
        aligned(result.step_valid),
        aligned(result.valid),
        aligned(result.problem.observations.values),
        aligned(result.problem.observations.observation_mask),
    )


def _dynamics(
    model: RaoBlackwellizedStateSpaceModel,
    previous: Array,
    selected: Array,
    start: Array,
    end: Array,
    context: StateSpaceStepContext,
) -> tuple[Array, Array, Array, Array]:
    d = prod(model.linear_state_shape)

    def transition() -> tuple[Array, Array, Array, Array]:
        matrix, offset, noise = model.linear_transition_parameters(
            previous, selected, start, end, context
        )
        root = gaussian_factor_from_covariance(noise)
        return matrix, offset, root.factor, root.valid

    def identity() -> tuple[Array, Array, Array, Array]:
        return (
            jnp.eye(d, dtype=jnp.float64),
            jnp.zeros(d, dtype=jnp.float64),
            jnp.zeros((d, d), dtype=jnp.float64),
            jnp.asarray(True),
        )

    return jax.lax.cond(start == end, identity, transition)


def _backward_weights(
    model: RaoBlackwellizedStateSpaceModel,
    bank: _Bank,
    selected: Array,
    start: Array,
    end: Array,
    context: StateSpaceStepContext,
    rows: GaussianRows,
) -> tuple[Array, Array]:
    def score(particle: _Bank) -> Array:
        mode, mean, covariance, weight = particle
        nonlinear_density = jax.lax.cond(
            start == end,
            lambda: jnp.where(jnp.all(selected == mode), 0.0, -jnp.inf),
            lambda: (
                model.nonlinear_transition.log_prob(selected, mode, start, end, context)
                .reshape(())
                .astype(mean.dtype)
            ),
        )
        matrix, offset, noise, admitted = _dynamics(
            model, mode, selected, start, end, context
        )
        updated, _ = assimilate_rows(
            predicted_root(mean, covariance, matrix, offset, noise), rows
        )
        return jnp.where(
            admitted & updated.valid,
            weight + nonlinear_density + updated.log_density,
            -jnp.inf,
        )

    weights, _, valid = normalize_log_weights(jax.lax.map(score, bank))
    return weights, valid


def _case_path(
    result: RaoBlackwellizedFilterResult,
    case: Array,
    member: Array,
    draw_base: Array,
    initial_base: Array,
) -> tuple[Array, Array, Array, Array]:
    history = _case_history(result, case)
    model = result.problem.model
    terminal = jnp.sum(history.active.astype(jnp.int32), dtype=jnp.int32) - 1
    weights, _, valid = normalize_log_weights(history.steps.weights[terminal])

    def sample(base: Array, step: Array, probabilities: Array) -> Array:
        key = jr.fold_in(
            jr.fold_in(base, step.astype(jnp.uint32)), member.astype(jnp.uint32)
        )
        return jr.categorical(key, probabilities).astype(jnp.int32)

    index = sample(draw_base, terminal, weights)
    d = prod(model.linear_state_shape)
    neutral = GaussianRows(
        jnp.zeros((d, d), dtype=jnp.float64),
        jnp.zeros(d, dtype=jnp.float64),
        jnp.ones(d, dtype=jnp.float64),
    )
    type Carry = tuple[Array, GaussianRows, Array]

    def step(carry: Carry, k: Array) -> tuple[Carry, Array]:
        selected_index, suffix, live = carry

        def choose() -> Carry:
            selected = history.steps.modes[k, selected_index]
            previous = jax.lax.cond(
                k == 0,
                lambda: history.initial,
                lambda: _Bank(*(v[k - 1] for v in history.steps)),
            )
            start = jnp.where(k == 0, history.initial_time, history.times[k - 1])
            end = history.times[k]
            context = result.problem.step_context(case, k)
            observation, observed = observation_rows(
                *model.observation_parameters(selected, end, context),
                history.values[k],
                history.masks[k],
            )
            rows = append_rows(observation, suffix)
            scores, supported = _backward_weights(
                model, previous, selected, start, end, context, rows
            )
            chosen = sample(
                jax.lax.select(k == 0, initial_base, draw_base),
                jnp.maximum(k - 1, 0),
                scores,
            )

            def propagate() -> tuple[GaussianRows, Array]:
                matrix, offset, noise, admitted = _dynamics(
                    model, previous.modes[chosen], selected, start, end, context
                )
                reduced, ok = pullback_message(rows, matrix, offset, noise)
                return reduced, ok & admitted

            reduced, ok = jax.lax.cond(
                k > 0, propagate, lambda: (suffix, jnp.asarray(True))
            )
            return chosen, reduced, live & supported & observed & ok & context.input_valid

        return jax.lax.cond(history.active[k] & live, choose, lambda: carry), jnp.where(
            history.active[k], selected_index, -1
        )

    live = valid & jnp.all(history.valid | ~history.active)
    (first, _, ok), indices = jax.lax.scan(
        step,
        (index, neutral, live),
        jnp.arange(history.times.size, dtype=jnp.int32),
        reverse=True,
    )
    path = history.steps.modes[
        jnp.arange(history.times.size), jnp.maximum(indices, 0)
    ].astype(jnp.float64)
    mask = (history.active & ok).reshape(
        (history.times.size,) + (1,) * len(model.nonlinear_state_shape)
    )
    return (
        jnp.where(mask, path, jnp.nan),
        jnp.where(ok, history.initial.modes[first].astype(jnp.float64), jnp.nan),
        jnp.where(ok, jnp.concatenate((first[None], indices)), -1),
        ok,
    )


@eqx.filter_jit
def _draw_paths(
    result: RaoBlackwellizedFilterResult, key: PRNGKey, count: int
) -> tuple[Array, Array, Array, Array]:
    bases = jnp.stack(
        [
            _state_space_case_key(key, "rao-blackwellized-backward-simulation", name)
            for name in result.case_ids
        ]
    )
    initial = jnp.stack(
        [
            _state_space_case_key(
                key, "rao-blackwellized-backward-simulation-initial", name
            )
            for name in result.case_ids
        ]
    )
    n = len(result.case_ids)

    def draw(lane: Array) -> tuple[Array, Array, Array, Array]:
        case = lane % n
        return _case_path(result, case, lane // n, bases[case], initial[case])

    return jax.lax.map(draw, jnp.arange(count * n, dtype=jnp.int32))


def rao_blackwellized_backward_simulation(
    key: PRNGKey,
    result: RaoBlackwellizedFilterResult,
    /,
    *,
    sample_shape: tuple[int, ...] = (),
) -> RaoBlackwellizedBackwardSimulationResult:
    """Draw nonlinear FFBSi paths using the complete normalized transition density."""
    if not isinstance(result, RaoBlackwellizedFilterResult):
        raise TypeError("result must be a RaoBlackwellizedFilterResult.")
    transition = result.problem.model.nonlinear_transition
    if not transition.has_log_density:
        raise ValueError(
            "Rao-Blackwellized backward simulation requires a normalized nonlinear transition density."
        )
    samples, sample_count = _sample_shape(sample_shape)
    paths, initial, indices, valid = _draw_paths(result, key, sample_count)
    prefix = samples + result.case_shape
    num_steps = result.step_valid.shape[-1]
    output_paths = paths.reshape(prefix + (num_steps,) + result.nonlinear_state_shape)
    output_initial = initial.reshape(prefix + result.nonlinear_state_shape)
    output_indices = jax.lax.stop_gradient(indices.reshape(prefix + (num_steps + 1,)))
    output_valid = valid.reshape(prefix)
    problem = result.problem
    return RaoBlackwellizedBackwardSimulationResult(
        initial_nonlinear_states=output_initial,
        nonlinear_paths=output_paths,
        particle_indices=output_indices,
        step_valid=result.step_valid,
        valid=output_valid,
        filter_result=result,
        sample_shape=samples,
        method_id="rao-blackwellized-ffbsi",
        ancestry_gradient="stop",
        model_id=problem.model.model_id,
        problem_id=problem.problem_id,
        sequence_id=problem.observations.sequence_id,
        input_id=None if problem.input_signal is None else problem.input_signal.input_id,
        process_id=problem.model.nonlinear_transition.process_id,
        approximation_id=problem.model.nonlinear_transition.approximation_id,
    )


def sample_rao_blackwellized_backward_paths(
    key: PRNGKey,
    result: RaoBlackwellizedFilterResult,
    /,
    *,
    sample_shape: tuple[int, ...] = (),
) -> Array:
    """Draw full-interval nonlinear paths and return only observation-time states."""
    return rao_blackwellized_backward_simulation(
        key, result, sample_shape=sample_shape
    ).nonlinear_paths


class _FilterStep(NamedTuple):
    forecast: Array
    mean: Array
    covariance: Array
    gain: Array
    conditional_covariance: Array
    valid: Array


def _case_moments(
    result: RaoBlackwellizedFilterResult, case: Array, indices: Array, valid: Array
) -> tuple[Array, Array, Array, Array, Array, Array]:
    history = _case_history(result, case)
    model = result.problem.model
    n = history.times.size
    d = prod(model.linear_state_shape)
    initial = jnp.maximum(indices[0], 0)
    root = gaussian_factor_from_covariance(history.initial.covariances[initial])
    type FilterCarry = tuple[Array, Array, Array, Array]

    def forward(carry: FilterCarry, step: Array) -> tuple[FilterCarry, _FilterStep]:
        mode, mean, factor, time = carry
        covariance = factor @ factor.T

        def advance() -> tuple[FilterCarry, _FilterStep]:
            selected = history.steps.modes[step, jnp.maximum(indices[step + 1], 0)]
            end = history.times[step]
            context = result.problem.step_context(case, step)
            matrix, offset, noise, admitted = _dynamics(
                model, mode, selected, time, end, context
            )
            rows, observed = observation_rows(
                *model.observation_parameters(selected, end, context),
                history.values[step],
                history.masks[step],
            )
            forecast = matrix @ mean + offset
            forecast_root = jnp.concatenate((matrix @ factor, noise), axis=1)
            joint_prev = jnp.concatenate((factor, jnp.zeros_like(noise)), axis=1)
            left, singular, right = economy_svd(forecast_root)
            active = singular > (
                jnp.finfo(singular.dtype).eps * max(forecast_root.shape) * singular[0]
            )
            gain = (
                (joint_prev @ right.T)
                * jnp.where(active, 1.0 / jnp.where(active, singular, 1.0), 0.0)
            ) @ left.T
            conditional_root = joint_prev - gain @ forecast_root
            prior = SquareRootState(
                forecast, forecast_root, jnp.zeros((), mean.dtype), admitted & observed
            )
            updated, _ = assimilate_rows(prior, rows)
            compressed = compress_gaussian_factor(GaussianFactor(updated.factor))
            ok = updated.valid & compressed.valid & jnp.all(jnp.isfinite(gain))
            return (selected, updated.mean, compressed.factor, end), _FilterStep(
                forecast,
                updated.mean,
                compressed.covariance,
                gain,
                conditional_root @ conditional_root.T,
                ok,
            )

        def inactive() -> tuple[FilterCarry, _FilterStep]:
            return carry, _FilterStep(
                mean,
                mean,
                covariance,
                jnp.zeros_like(covariance),
                covariance,
                jnp.asarray(True),
            )

        return jax.lax.cond(history.active[step] & valid, advance, inactive)

    _, records = jax.lax.scan(
        forward,
        (
            history.initial.modes[initial],
            history.initial.means[initial].ravel(),
            root.factor,
            history.initial_time,
        ),
        jnp.arange(n, dtype=jnp.int32),
    )

    def reverse(
        carry: tuple[Array, Array], k: Array
    ) -> tuple[tuple[Array, Array], tuple[Array, Array, Array]]:
        next_mean, next_cov = carry
        connected = (k + 1 < n) & history.active[jnp.minimum(k + 1, n - 1)]
        next_k = jnp.minimum(k + 1, n - 1)
        gain = records.gain[next_k]
        mean = jnp.where(
            connected,
            records.mean[k] + gain @ (next_mean - records.forecast[next_k]),
            records.mean[k],
        )
        cov = jnp.where(
            connected,
            records.conditional_covariance[next_k] + gain @ next_cov @ gain.T,
            records.covariance[k],
        )
        return (mean, cov), (mean, cov, jnp.where(connected, next_cov @ gain.T, 0.0))

    _, (means, covariances, lag) = jax.lax.scan(
        reverse,
        (jnp.zeros(d, root.factor.dtype), jnp.zeros_like(root.factor)),
        jnp.arange(n, dtype=jnp.int32),
        reverse=True,
    )
    ok = (
        valid
        & root.valid
        & jnp.all(records.valid)
        & jnp.all(jnp.isfinite(means))
        & jnp.all(jnp.isfinite(covariances))
    )
    mask = ok & history.active
    status = jnp.where(
        mask, RAO_BLACKWELLIZED_SMOOTHER_SUCCESS, RAO_BLACKWELLIZED_SMOOTHER_NONFINITE
    ).astype(jnp.int32)
    return (
        jnp.where(mask[:, None], means, jnp.nan),
        jnp.where(mask[:, None, None], covariances, jnp.nan),
        jnp.where(mask[1:, None, None], records.gain[1:], 0.0),
        jnp.where(mask[1:, None, None], lag[:-1], 0.0),
        mask,
        status,
    )


@eqx.filter_jit
def _path_moments(
    result: RaoBlackwellizedFilterResult, indices: Array, valid: Array
) -> tuple[Array, Array, Array, Array, Array, Array]:
    banks = indices.reshape((-1, indices.shape[-1]))
    mask = valid.ravel()

    def smooth(lane: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
        return _case_moments(result, lane % len(result.case_ids), banks[lane], mask[lane])

    return jax.lax.map(smooth, jnp.arange(mask.size, dtype=jnp.int32))


def rao_blackwellized_particle_smoother(
    key: PRNGKey,
    result: RaoBlackwellizedFilterResult,
    /,
    *,
    sample_shape: tuple[int, ...] = (),
) -> RaoBlackwellizedSmootherResult:
    """Conditionally smooth the linear state along nonlinear FFBSi trajectories."""
    backward = rao_blackwellized_backward_simulation(
        key, result, sample_shape=sample_shape
    )
    samples = backward.sample_shape
    prefix = samples + result.case_shape
    n = result.step_valid.shape[-1]
    d = prod(result.linear_state_shape)
    means, covs, gains, lag, valid, status = _path_moments(
        result, backward.particle_indices, backward.valid
    )
    output_means = means.reshape(prefix + (n,) + result.linear_state_shape)
    output_covariances = covs.reshape(prefix + (n, d, d))
    output_gains = gains.reshape(prefix + (n - 1, d, d))
    output_lag_one = lag.reshape(output_gains.shape)
    output_valid_array = valid.reshape(prefix + (n,))
    output_status = status.reshape(output_valid_array.shape)
    return RaoBlackwellizedSmootherResult(
        linear_means=output_means,
        linear_covariances=output_covariances,
        gains=output_gains,
        lag_one_covariances=output_lag_one,
        valid=output_valid_array,
        status=output_status,
        backward_simulation=backward,
        sample_shape=samples,
        method_id="rao-blackwellized-ffbsi-rts",
        ancestry_gradient="stop",
        model_id=backward.model_id,
        problem_id=backward.problem_id,
        sequence_id=backward.sequence_id,
        input_id=backward.input_id,
        process_id=backward.process_id,
        approximation_id=backward.approximation_id,
    )


__all__ = [
    "RAO_BLACKWELLIZED_SMOOTHER_NONFINITE",
    "RAO_BLACKWELLIZED_SMOOTHER_SUCCESS",
    "RaoBlackwellizedBackwardSimulationResult",
    "RaoBlackwellizedSmootherResult",
    "rao_blackwellized_backward_simulation",
    "rao_blackwellized_particle_smoother",
    "sample_rao_blackwellized_backward_paths",
]
