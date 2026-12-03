#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from math import isfinite, prod
from typing import Any, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._custom_root import custom_root
from .._frozendict import frozendict
from .._numerics._online_checkpoint import unvmap_any, write_once
from .._strict import StrictModule
from .._tree_math import tree_where
from ..linalg import DenseLinearOperator, FactorizationPolicy, factorize
from ..nonlinear import (
    NonlinearStatus,
    NonlinearTermination,
    scalar_root,
    ScalarRootProblem,
    TOMS748,
)
from ..stochastic import (
    AbstractJumpProcess,
    CompositeStochasticRealization,
    JUMP_INVALID_INTENSITY,
    JUMP_MAX_EVENTS,
    JUMP_SOLVER_FAILURE,
    JUMP_SUCCESS,
    JumpEventBatch,
    PoissonClockRealization,
    StochasticRealization,
    StochasticTrajectory,
    WienerRealization,
)
from ..stochastic._trajectory import _TrajectoryRecord
from ..typing import checked, parse, PyTree
from ._differential import DifferentialProblem
from ._differential_solve import (
    _controller_targets,
    _is_step_to_controller,
    _reset_pid_history,
    _resolve_controller,
    _validate_stochastic_solver,
)
from ._hybrid_event import (
    _event_differentials,
    _simultaneous_event,
    empty_hybrid_event_tape,
    HybridEventPlan,
    HybridEventTape,
)
from ._hybrid_schedule import (
    HybridSchedulePlan,
    HybridScheduleResult,
    prepare_hybrid_schedule,
    PreparedHybridSchedule,
    ScheduledHybridGuard,
)
from ._solution_validation import validate_solution_arrays
from ._temporal_adjoint import (
    AbstractTemporalAdjoint,
    ForwardModeAdjoint,
    OnlineBinomialAdjoint,
    run_forward_mode_loop,
    run_online_binomial_loop,
)
from ._temporal_controllers import (
    _clamp_to_targets,
    AbstractDifferentialStepController,
    ConstantStepSize,
)
from ._temporal_interpolation import AbstractLocalInterpolation
from ._temporal_solvers import (
    AbstractTemporalSolver,
    build_wiener_diffusion_apply,
    Euler,
    EulerHeun,
    evaluate_vector_field,
    TemporalStepContext,
    Tsit5,
)
from ._temporal_status import temporal_status_array, TemporalStatus


JumpAlgorithm: TypeAlias = Literal["next_reaction", "direct_ssa"]
GeneratorBoundaryPolicy: TypeAlias = Literal["error", "suppress", "leak"]

_JumpPathResult: TypeAlias = tuple[Array, Array, Array, Array, Array, Array, Array, Array]
# (time, state, integrated, counts, event_index, status, active, event_times,
#  channels, marks, valid, pre_states, post_states)
_NextReactionCarry: TypeAlias = tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]
# (time, state, counts, event_index, status, active, event_times, channels,
#  marks, valid, pre_states, post_states)
_DirectSSACarry: TypeAlias = tuple[
    Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array
]
# (states, valid, jump_status, temporal_status, terminal, numerical_ok, times,
#  channels, marks, valid, pre_states, post_states, det_tape)
type _HybridPathResult = tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    HybridEventTape | None,
]


def _time_interval(
    t0: ArrayLike,
    t1: ArrayLike,
    /,
    *,
    support: tuple[float, float],
) -> tuple[Array, Array]:
    start = jnp.asarray(t0, dtype=jnp.float64)
    end = jnp.asarray(t1, dtype=jnp.float64)
    if start.shape != () or end.shape != ():
        raise ValueError("Jump solve time bounds must be scalar.")
    valid = jnp.isfinite(start) & jnp.isfinite(end) & (end > start)
    start = eqx.error_if(start, ~valid, "Jump solve requires finite bounds with t1 > t0.")
    end = eqx.error_if(
        end,
        (start < support[0]) | (end > support[1]),
        "Jump solve interval must lie within realization support.",
    )
    return start, end


def _query_times(values: ArrayLike, /, *, t0: Array, t1: Array) -> Array:
    times = jnp.asarray(values, dtype=jnp.float64)
    if times.ndim != 1 or times.shape[0] <= 0:
        raise ValueError("save_times must be a non-empty vector.")
    times = eqx.error_if(
        times,
        jnp.any(~jnp.isfinite(times)) | jnp.any(jnp.diff(times) <= 0.0),
        "save_times must be finite and strictly increasing.",
    )
    times = eqx.error_if(
        times,
        (times[0] < t0) | (times[-1] > t1),
        "save_times must lie within the solve interval.",
    )
    return times


def _initial_state(process: AbstractJumpProcess, value: ArrayLike, /) -> Array:
    state = jnp.asarray(value)
    if tuple(state.shape) != process.state_shape:
        raise ValueError(
            f"initial_state must have shape {process.state_shape}; got {state.shape}."
        )
    state = eqx.error_if(
        state,
        jnp.any(~jnp.isfinite(state)),
        "initial_state must be finite.",
    )
    return state


def _event_capacity(
    realization: PoissonClockRealization,
    value: int | None,
    /,
) -> int:
    available = realization.num_channels * realization.max_events_per_channel
    capacity = available if value is None else int(value)
    if not 0 < capacity <= available:
        raise ValueError(f"max_events must lie in [1, {available}].")
    return capacity


def _empty_event_arrays(
    capacity: int,
    state_shape: tuple[int, ...],
    mark_shape: tuple[int, ...],
    state_dtype: jnp.dtype,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    return (
        jnp.full((capacity,), jnp.nan, dtype=jnp.float64),
        jnp.full((capacity,), -1, dtype=jnp.int32),
        jnp.zeros((capacity,) + mark_shape, dtype=state_dtype),
        jnp.zeros((capacity,), dtype=jnp.bool_),
        jnp.zeros((capacity,) + state_shape, dtype=state_dtype),
        jnp.zeros((capacity,) + state_shape, dtype=state_dtype),
    )


def _extend_next_reaction_thresholds(
    realization: PoissonClockRealization,
    thresholds: Array,
    /,
) -> Array:
    """Append one prefix-consistent lookahead threshold per channel for cap checking."""
    path_count = realization.num_paths
    channels = jnp.arange(realization.num_channels, dtype=jnp.uint32)
    extra_index = jnp.uint32(realization.max_events_per_channel)
    flat_paths = realization.path_keys.reshape(
        (path_count,) + tuple(realization.root_key.shape)
    )

    def one_path(path_key: Array) -> Array:
        namespaced = jr.fold_in(path_key, 0)
        channel_keys = jax.vmap(lambda index: jr.fold_in(namespaced, index))(channels)
        return jax.vmap(
            lambda ch_key: jr.exponential(
                jr.fold_in(ch_key, extra_index), dtype=thresholds.dtype
            )
        )(channel_keys)

    extra_increment = jax.vmap(one_path)(flat_paths)
    extra_threshold = thresholds[..., -1:] + extra_increment[..., None]
    return jnp.concatenate((thresholds, extra_threshold), axis=-1)


def _extend_direct_proposal_keys(
    realization: PoissonClockRealization,
    proposal_keys: Array,
    /,
) -> Array:
    """Append one prefix-consistent lookahead proposal key for cap checking."""
    path_count = realization.num_paths
    extra_index = jnp.uint32(
        realization.num_channels * realization.max_events_per_channel
    )
    flat_paths = realization.path_keys.reshape(
        (path_count,) + tuple(realization.root_key.shape)
    )
    extra_keys = jax.vmap(
        lambda path_key: jr.fold_in(jr.fold_in(path_key, 2), extra_index)
    )(flat_paths)[:, None, ...]
    return jnp.concatenate((proposal_keys, extra_keys), axis=1)


def _next_reaction_one(
    process: AbstractJumpProcess,
    initial_state: Array,
    start: Array,
    end: Array,
    thresholds: Array,
    mark_keys: Array,
    args: Any,
    max_events: int,
) -> _JumpPathResult:
    channels = process.num_channels
    per_channel = mark_keys.shape[1]
    times, event_channels, marks, valid, pre_states, post_states = _empty_event_arrays(
        max_events,
        process.state_shape,
        process.mark_shape,
        initial_state.dtype,
    )
    initial = (
        start,
        initial_state,
        jnp.zeros((channels,), dtype=jnp.float64),
        jnp.zeros((channels,), dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(JUMP_SUCCESS, dtype=jnp.int32),
        jnp.asarray(True),
        times,
        event_channels,
        marks,
        valid,
        pre_states,
        post_states,
    )

    def condition(carry: _NextReactionCarry) -> Array:
        return carry[6] & (carry[4] < max_events)

    def body(carry: _NextReactionCarry) -> _NextReactionCarry:
        (
            time,
            state,
            integrated,
            counts,
            event_index,
            status,
            active,
            event_times,
            selected_channels,
            event_marks,
            event_valid,
            before_states,
            after_states,
        ) = carry
        rates = process.intensities(time, state, args)
        valid_rates = jnp.all(jnp.isfinite(rates) & (rates >= 0.0))
        safe_counts = jnp.minimum(counts, per_channel)
        next_thresholds = thresholds[jnp.arange(channels), safe_counts]
        remaining = jnp.maximum(next_thresholds - integrated, 0.0)
        safe_rates = jnp.where(rates > 0.0, rates, jnp.ones_like(rates))
        waiting = jnp.where(rates > 0.0, remaining / safe_rates, jnp.inf)
        channel = jnp.argmin(waiting).astype(jnp.int32)
        elapsed = waiting[channel]
        event_time = time + elapsed
        within_horizon = jnp.isfinite(elapsed) & (event_time <= end)
        exhausted = within_horizon & (counts[channel] >= per_channel)
        has_event = valid_rates & ~exhausted & within_horizon

        def apply_event(_: None) -> _NextReactionCarry:
            mark_index = jnp.minimum(counts[channel], per_channel - 1)
            mark_key = mark_keys[channel, mark_index]
            mark = process.sample_mark(mark_key, event_time, state, channel, args)
            next_state = process.jump(state, channel, mark, args)
            next_integrated = integrated + rates * elapsed
            next_counts = counts.at[channel].add(1)
            return (
                event_time,
                next_state,
                next_integrated,
                next_counts,
                event_index + 1,
                status,
                jnp.asarray(True),
                event_times.at[event_index].set(event_time),
                selected_channels.at[event_index].set(channel),
                event_marks.at[event_index].set(mark),
                event_valid.at[event_index].set(True),
                before_states.at[event_index].set(state),
                after_states.at[event_index].set(next_state),
            )

        def finish(_: None) -> _NextReactionCarry:
            resolved_status = jnp.where(
                ~valid_rates,
                JUMP_INVALID_INTENSITY,
                jnp.where(exhausted, JUMP_MAX_EVENTS, JUMP_SUCCESS),
            ).astype(jnp.int32)
            return (
                end,
                state,
                integrated,
                counts,
                event_index,
                resolved_status,
                jnp.asarray(False),
                event_times,
                selected_channels,
                event_marks,
                event_valid,
                before_states,
                after_states,
            )

        return jax.lax.cond(has_event, apply_event, finish, operand=None)

    result = jax.lax.while_loop(condition, body, initial)
    at_cap = result[6] & (result[4] >= max_events)

    def check_overflow(_: None) -> Array:
        time, state, integrated, counts = result[0], result[1], result[2], result[3]
        rates = process.intensities(time, state, args)
        valid_rates = jnp.all(jnp.isfinite(rates) & (rates >= 0.0))
        safe_counts = jnp.minimum(counts, per_channel)
        next_thresholds = thresholds[jnp.arange(channels), safe_counts]
        remaining = jnp.maximum(next_thresholds - integrated, 0.0)
        safe_rates = jnp.where(rates > 0.0, rates, jnp.ones_like(rates))
        waiting = jnp.where(rates > 0.0, remaining / safe_rates, jnp.inf)
        elapsed = jnp.min(waiting)
        event_time = time + elapsed
        has_next = jnp.isfinite(elapsed) & (event_time <= end)
        return jnp.where(
            ~valid_rates,
            JUMP_INVALID_INTENSITY,
            jnp.where(has_next, JUMP_MAX_EVENTS, JUMP_SUCCESS),
        ).astype(jnp.int32)

    status = jax.lax.cond(at_cap, check_overflow, lambda _: result[5], operand=None)
    return (
        result[1],
        status,
        result[7],
        result[8],
        result[9],
        result[10],
        result[11],
        result[12],
    )


def _direct_ssa_one(
    process: AbstractJumpProcess,
    initial_state: Array,
    start: Array,
    end: Array,
    proposal_keys: Array,
    mark_keys: Array,
    args: Any,
    max_events: int,
) -> _JumpPathResult:
    per_channel = mark_keys.shape[1]
    times, event_channels, marks, valid, pre_states, post_states = _empty_event_arrays(
        max_events,
        process.state_shape,
        process.mark_shape,
        initial_state.dtype,
    )
    initial = (
        start,
        initial_state,
        jnp.zeros((process.num_channels,), dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(JUMP_SUCCESS, dtype=jnp.int32),
        jnp.asarray(True),
        times,
        event_channels,
        marks,
        valid,
        pre_states,
        post_states,
    )

    def condition(carry: _DirectSSACarry) -> Array:
        return carry[5] & (carry[3] < max_events)

    def body(carry: _DirectSSACarry) -> _DirectSSACarry:
        (
            time,
            state,
            counts,
            event_index,
            status,
            active,
            event_times,
            selected_channels,
            event_marks,
            event_valid,
            before_states,
            after_states,
        ) = carry
        rates = process.intensities(time, state, args)
        valid_rates = jnp.all(jnp.isfinite(rates) & (rates >= 0.0))
        total = jnp.sum(rates)
        wait_key = jr.fold_in(proposal_keys[event_index], 0)
        channel_key = jr.fold_in(proposal_keys[event_index], 1)
        safe_total = jnp.where(total > 0.0, total, jnp.ones_like(total))
        elapsed = jnp.where(
            total > 0.0,
            jr.exponential(wait_key, dtype=rates.dtype) / safe_total,
            jnp.inf,
        )
        event_time = time + elapsed
        safe_rates = jnp.where(rates > 0.0, rates, jnp.ones_like(rates))
        channel = jr.categorical(
            channel_key,
            jnp.where(rates > 0.0, jnp.log(safe_rates), -jnp.inf),
        ).astype(jnp.int32)
        within_horizon = (total > 0.0) & jnp.isfinite(event_time) & (event_time <= end)
        exhausted = within_horizon & (counts[channel] >= per_channel)
        has_event = valid_rates & ~exhausted & within_horizon

        def apply_event(_: None) -> _DirectSSACarry:
            mark_index = jnp.minimum(counts[channel], per_channel - 1)
            mark_key = mark_keys[channel, mark_index]
            mark = process.sample_mark(mark_key, event_time, state, channel, args)
            next_state = process.jump(state, channel, mark, args)
            return (
                event_time,
                next_state,
                counts.at[channel].add(1),
                event_index + 1,
                status,
                jnp.asarray(True),
                event_times.at[event_index].set(event_time),
                selected_channels.at[event_index].set(channel),
                event_marks.at[event_index].set(mark),
                event_valid.at[event_index].set(True),
                before_states.at[event_index].set(state),
                after_states.at[event_index].set(next_state),
            )

        def finish(_: None) -> _DirectSSACarry:
            resolved_status = jnp.where(
                ~valid_rates,
                JUMP_INVALID_INTENSITY,
                jnp.where(exhausted, JUMP_MAX_EVENTS, JUMP_SUCCESS),
            ).astype(jnp.int32)
            return (
                end,
                state,
                counts,
                event_index,
                resolved_status,
                jnp.asarray(False),
                event_times,
                selected_channels,
                event_marks,
                event_valid,
                before_states,
                after_states,
            )

        return jax.lax.cond(has_event, apply_event, finish, operand=None)

    result = jax.lax.while_loop(condition, body, initial)
    at_cap = result[5] & (result[3] >= max_events)

    def check_overflow(_: None) -> Array:
        time, state = result[0], result[1]
        rates = process.intensities(time, state, args)
        valid_rates = jnp.all(jnp.isfinite(rates) & (rates >= 0.0))
        total = jnp.sum(rates)
        wait_key = jr.fold_in(proposal_keys[max_events], 0)
        safe_total = jnp.where(total > 0.0, total, jnp.ones_like(total))
        elapsed = jnp.where(
            total > 0.0,
            jr.exponential(wait_key, dtype=rates.dtype) / safe_total,
            jnp.inf,
        )
        event_time = time + elapsed
        has_next = (total > 0.0) & jnp.isfinite(event_time) & (event_time <= end)
        return jnp.where(
            ~valid_rates,
            JUMP_INVALID_INTENSITY,
            jnp.where(has_next, JUMP_MAX_EVENTS, JUMP_SUCCESS),
        ).astype(jnp.int32)

    status = jax.lax.cond(at_cap, check_overflow, lambda _: result[4], operand=None)
    return (
        result[1],
        status,
        result[6],
        result[7],
        result[8],
        result[9],
        result[10],
        result[11],
    )


@eqx.filter_jit
def _next_reaction_paths(
    process: AbstractJumpProcess,
    initial_state: Array,
    start: Array,
    end: Array,
    thresholds: Array,
    mark_keys: Array,
    args: Any,
    max_events: int,
) -> _JumpPathResult:
    return jax.vmap(
        lambda path_thresholds, path_marks: _next_reaction_one(
            process,
            initial_state,
            start,
            end,
            path_thresholds,
            path_marks,
            args,
            max_events,
        )
    )(thresholds, mark_keys)


@eqx.filter_jit
def _direct_ssa_paths(
    process: AbstractJumpProcess,
    initial_state: Array,
    start: Array,
    end: Array,
    proposal_keys: Array,
    mark_keys: Array,
    args: Any,
    max_events: int,
) -> _JumpPathResult:
    return jax.vmap(
        lambda path_proposals, path_marks: _direct_ssa_one(
            process,
            initial_state,
            start,
            end,
            path_proposals,
            path_marks,
            args,
            max_events,
        )
    )(proposal_keys, mark_keys)


class JumpSolution(StrictModule):
    """Saved pure-jump states and their complete masked event stream."""

    times: Array
    states: Array
    valid: Array
    events: JumpEventBatch
    realization: PoissonClockRealization
    metadata: frozendict[str, Any]
    state_shape: tuple[int, ...] = eqx.field(static=True)
    algorithm: JumpAlgorithm = eqx.field(static=True)

    @checked
    def __init__(
        self,
        times: ArrayLike,
        states: ArrayLike,
        valid: ArrayLike,
        events: JumpEventBatch,
        realization: PoissonClockRealization,
        /,
        *,
        state_shape: Sequence[int],
        algorithm: JumpAlgorithm,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        algorithm = parse(algorithm, JumpAlgorithm, "algorithm")
        arrays = validate_solution_arrays(
            times,
            states,
            valid,
            sample_shape=realization.sample_shape,
            state_shape=state_shape,
            time_layout="shared",
            owner="JumpSolution",
        )
        shape = arrays.state_shape
        time_values = arrays.times
        state_values = arrays.states
        valid_values = arrays.valid
        if events.batch_shape != realization.sample_shape:
            raise ValueError("Event and realization batch shapes must match.")
        self.times = time_values
        self.states = state_values
        self.valid = valid_values
        self.events = events
        self.realization = realization
        self.metadata = frozendict({} if metadata is None else metadata)
        self.state_shape = shape
        self.algorithm = algorithm

    @property
    def successful(self) -> Array:
        return self.events.successful

    def to_stochastic_trajectory(
        self,
        /,
        *,
        realization_axes: Sequence[str] | None = None,
        state_axes: Sequence[str] | None = None,
    ) -> StochasticTrajectory:
        resolved_realization_axes = (
            tuple(
                f"process_{index}" for index in range(len(self.realization.sample_shape))
            )
            if realization_axes is None
            else tuple(realization_axes)
        )
        resolved_state_axes = (
            tuple(f"state_{index}" for index in range(len(self.state_shape)))
            if state_axes is None
            else tuple(state_axes)
        )
        record = _TrajectoryRecord(
            self.times,
            self.states,
            state_shape=self.state_shape,
            realization_shape=self.realization.sample_shape,
            valid=self.valid,
            realizations=(self.realization,),
            uncertainty_source="process",
            metadata={
                **dict(self.metadata),
                "process_id": self.realization.process_id,
                "jump_algorithm": self.algorithm,
            },
        )
        return record.to_stochastic_trajectory(
            realization_axes=resolved_realization_axes,
            state_axes=resolved_state_axes,
        )


def _solution_from_paths(
    process: AbstractJumpProcess,
    realization: PoissonClockRealization,
    initial_state: Array,
    times: Array,
    arrays: tuple[Array, ...],
    /,
    *,
    algorithm: JumpAlgorithm,
) -> JumpSolution:
    sample_shape = realization.sample_shape
    path_count = prod(sample_shape) if sample_shape else 1
    state_shape = process.state_shape
    capacity = arrays[2].shape[-1]
    terminal, status, event_times, channels, marks, valid, before, after = arrays
    del terminal
    event_times = event_times.reshape(sample_shape + (capacity,))
    channels = channels.reshape(sample_shape + (capacity,))
    marks = marks.reshape(sample_shape + (capacity,) + process.mark_shape)
    valid = valid.reshape(sample_shape + (capacity,))
    status = status.reshape(sample_shape)
    before = before.reshape(sample_shape + (capacity,) + state_shape)
    after = after.reshape(sample_shape + (capacity,) + state_shape)
    events = JumpEventBatch(
        event_times,
        channels,
        marks,
        valid,
        status,
        mark_shape=process.mark_shape,
        state_shape=state_shape,
        pre_states=before,
        post_states=after,
    )
    states = events.states_at(times, initial_state)
    successful = events.successful
    solution_valid = jnp.broadcast_to(successful[..., None], sample_shape + times.shape)
    if path_count == 1 and not sample_shape:
        states = states.reshape(times.shape + state_shape)
    return JumpSolution(
        times,
        states,
        solution_valid,
        events,
        realization,
        state_shape=state_shape,
        algorithm=algorithm,
        metadata={"max_events": capacity},
    )


def _pooled_path_chunks(
    runner: Callable[..., tuple[Array, ...]],
    path_arrays: tuple[Array, ...],
    path_count: int,
    lane_count: int | None,
    /,
) -> tuple[Array, ...]:
    if lane_count is None or int(lane_count) >= path_count:
        return runner(*path_arrays)
    lanes = int(lane_count)
    if lanes < 1:
        raise ValueError("lane_count must be positive.")
    outputs: list[list[Array]] | None = None
    for start in range(0, path_count, lanes):
        stop = min(start + lanes, path_count)
        count = stop - start
        chunks = []
        for values in path_arrays:
            chunk = values[start:stop]
            if count < lanes:
                padding = jnp.broadcast_to(
                    values[:1],
                    (lanes - count,) + values.shape[1:],
                )
                chunk = jnp.concatenate((chunk, padding), axis=0)
            chunks.append(chunk)
        solved = runner(*chunks)
        if outputs is None:
            outputs = [[] for _ in solved]
        for target, value in zip(outputs, solved, strict=True):
            target.append(value[:count])
    if outputs is None:
        raise RuntimeError("A positive path count produced no jump-process chunks.")
    return tuple(jnp.concatenate(tuple(values), axis=0) for values in outputs)


def solve_next_reaction(
    process: AbstractJumpProcess,
    realization: PoissonClockRealization,
    initial_state: ArrayLike,
    /,
    *,
    t0: ArrayLike,
    t1: ArrayLike,
    save_times: ArrayLike,
    args: Any = None,
    max_events: int | None = None,
    lane_count: int | None = None,
) -> JumpSolution:
    """Solve a pure-jump process using reusable per-channel Poisson clocks."""
    if not isinstance(process, AbstractJumpProcess):
        raise TypeError("process must implement AbstractJumpProcess.")
    if not isinstance(realization, PoissonClockRealization):
        raise TypeError("realization must be a PoissonClockRealization.")
    if process.process_id != realization.process_id:
        raise ValueError("Process and Poisson realization process_id values must match.")
    if process.num_channels != realization.num_channels:
        raise ValueError("Process and realization channel counts must match.")
    start, end = _time_interval(t0, t1, support=realization.support)
    times = _query_times(save_times, t0=start, t1=end)
    state = _initial_state(process, initial_state)
    capacity = _event_capacity(realization, max_events)
    path_count = realization.num_paths
    thresholds = _extend_next_reaction_thresholds(
        realization,
        realization.thresholds.reshape(
            (path_count, process.num_channels, realization.max_events_per_channel)
        ),
    )
    mark_keys = realization.mark_keys.reshape(
        (path_count, process.num_channels, realization.max_events_per_channel)
        + tuple(realization.root_key.shape)
    )
    arrays = _pooled_path_chunks(
        lambda local_thresholds, local_marks: _next_reaction_paths(
            process,
            state,
            start,
            end,
            local_thresholds,
            local_marks,
            args,
            capacity,
        ),
        (thresholds, mark_keys),
        path_count,
        lane_count,
    )
    return _solution_from_paths(
        process,
        realization,
        state,
        times,
        arrays,
        algorithm="next_reaction",
    )


def solve_direct_ssa(
    process: AbstractJumpProcess,
    realization: PoissonClockRealization,
    initial_state: ArrayLike,
    /,
    *,
    t0: ArrayLike,
    t1: ArrayLike,
    save_times: ArrayLike,
    args: Any = None,
    max_events: int | None = None,
    lane_count: int | None = None,
) -> JumpSolution:
    """Solve a pure-jump process with Gillespie's total-rate direct method."""
    if not isinstance(process, AbstractJumpProcess):
        raise TypeError("process must implement AbstractJumpProcess.")
    if not isinstance(realization, PoissonClockRealization):
        raise TypeError("realization must be a PoissonClockRealization.")
    if process.process_id != realization.process_id:
        raise ValueError("Process and Poisson realization process_id values must match.")
    if process.num_channels != realization.num_channels:
        raise ValueError("Process and realization channel counts must match.")
    start, end = _time_interval(t0, t1, support=realization.support)
    times = _query_times(save_times, t0=start, t1=end)
    state = _initial_state(process, initial_state)
    capacity = _event_capacity(realization, max_events)
    path_count = realization.num_paths
    proposal_keys = _extend_direct_proposal_keys(
        realization,
        realization.direct_event_keys.reshape(
            (path_count, process.num_channels * realization.max_events_per_channel)
            + tuple(realization.root_key.shape)
        ),
    )
    mark_keys = realization.mark_keys.reshape(
        (path_count, process.num_channels, realization.max_events_per_channel)
        + tuple(realization.root_key.shape)
    )
    arrays = _pooled_path_chunks(
        lambda local_proposals, local_marks: _direct_ssa_paths(
            process,
            state,
            start,
            end,
            local_proposals,
            local_marks,
            args,
            capacity,
        ),
        (proposal_keys, mark_keys),
        path_count,
        lane_count,
    )
    return _solution_from_paths(
        process,
        realization,
        state,
        times,
        arrays,
        algorithm="direct_ssa",
    )


class FiniteStateGenerator(StrictModule):
    """Finite-state generator with explicit escaped-rate diagnostics."""

    states: Array
    matrix: Array
    escaped_rates: Array
    process_id: str = eqx.field(static=True)
    boundary_policy: GeneratorBoundaryPolicy = eqx.field(static=True)

    def transition_matrix(self, duration: ArrayLike, /) -> Array:
        time = jnp.asarray(duration, dtype=self.matrix.dtype)
        if time.shape != ():
            raise ValueError("duration must be scalar.")
        return jsp.linalg.expm(time * self.matrix)

    def stationary_distribution(self) -> Array:
        values, vectors = jnp.linalg.eig(self.matrix.T)
        index = jnp.argmin(jnp.abs(values))
        vector = jnp.real(vectors[:, index])
        vector = jnp.where(jnp.sum(vector) < 0.0, -vector, vector)
        vector = jnp.maximum(vector, 0.0)
        return vector / jnp.sum(vector)


def finite_state_generator(
    process: AbstractJumpProcess,
    states: ArrayLike,
    /,
    *,
    t: ArrayLike = 0.0,
    args: Any = None,
    boundary_policy: GeneratorBoundaryPolicy = "error",
) -> FiniteStateGenerator:
    """Construct a finite generator for an unmarked discrete jump process."""
    if not isinstance(process, AbstractJumpProcess):
        raise TypeError("process must implement AbstractJumpProcess.")
    if process.mark_shape:
        raise ValueError("Finite generators currently require unmarked jump processes.")
    boundary_policy = parse(boundary_policy, GeneratorBoundaryPolicy, "boundary_policy")
    state_values = jnp.asarray(states)
    if state_values.ndim != len(process.state_shape) + 1:
        raise ValueError("states must have one leading enumeration axis.")
    if tuple(state_values.shape[1:]) != process.state_shape:
        raise ValueError("Enumerated states have incompatible state shape.")
    count = state_values.shape[0]
    if count <= 0:
        raise ValueError("states must be non-empty.")
    host = np.asarray(jax.device_get(state_values)).reshape((count, -1))
    if np.unique(host, axis=0).shape[0] != count:
        raise ValueError("Enumerated finite states must be unique.")

    def one_state(state: Array) -> tuple[Array, Array]:
        rates = process.intensities(t, state, args)
        channels = jnp.arange(process.num_channels, dtype=jnp.int32)
        next_states = jax.vmap(
            lambda channel: process.jump(
                state,
                channel,
                jnp.asarray(0, dtype=state.dtype),
                args,
            )
        )(channels)
        return rates, next_states

    rates, next_states = jax.vmap(one_state)(state_values)
    matches = jnp.all(
        next_states[:, :, None, ...] == state_values[None, None, ...],
        axis=tuple(range(3, 3 + len(process.state_shape))),
    )
    matched = jnp.any(matches, axis=-1)
    escaped = jnp.sum(jnp.where(matched, 0.0, rates), axis=-1)
    if boundary_policy == "error" and bool(jnp.any(escaped > 0.0)):
        raise ValueError(
            "Finite state set omits reachable states; choose an explicit boundary policy."
        )
    off_diagonal = ein.contract("ik,ikj->ij", rates, matches.astype(rates.dtype))
    included_rates = jnp.sum(jnp.where(matched, rates, 0.0), axis=-1)
    diagonal_rates = (
        jnp.sum(rates, axis=-1) if boundary_policy == "leak" else included_rates
    )
    matrix = off_diagonal.at[jnp.arange(count), jnp.arange(count)].add(-diagonal_rates)
    return FiniteStateGenerator(
        states=state_values,
        matrix=matrix,
        escaped_rates=escaped,
        process_id=process.process_id,
        boundary_policy=boundary_policy,
    )


class JumpDifferentialProblem(StrictModule):
    """Continuous differential dynamics composed with finite-activity jumps."""

    differential: DifferentialProblem
    jumps: AbstractJumpProcess
    process_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        differential: DifferentialProblem,
        jumps: AbstractJumpProcess,
        /,
        *,
        process_id: str | None = None,
    ) -> None:
        if tuple(differential.initial_state.shape) != jumps.state_shape:
            raise ValueError("Differential and jump state shapes must match.")
        resolved_id = jumps.process_id if process_id is None else str(process_id)
        if not resolved_id:
            raise ValueError("process_id must be non-empty.")
        self.differential = differential
        self.jumps = jumps
        self.process_id = resolved_id


def _validate_sample_flag(
    value: ArrayLike,
    sample_shape: tuple[int, ...],
    dtype: jnp.dtype,
    name: str,
    /,
) -> Array:
    arr = jnp.asarray(value, dtype=dtype)
    if arr.shape not in ((), sample_shape):
        raise ValueError(f"{name} must be scalar or have sample shape {sample_shape}.")
    return jnp.broadcast_to(arr, sample_shape)


def _validate_deterministic_events(
    deterministic_events: HybridScheduleResult | None,
    sample_shape: tuple[int, ...],
    state_shape: tuple[int, ...],
    /,
) -> None:
    if deterministic_events is None:
        return
    if not isinstance(deterministic_events, HybridScheduleResult):
        raise TypeError("deterministic_events must be a HybridScheduleResult or None.")
    capacity = deterministic_events.tape.active.shape[-1]
    event_shape = sample_shape + (capacity,)
    event_state_shape = event_shape + state_shape
    if (
        deterministic_events.valid.shape != event_shape
        or deterministic_events.terminal.shape != event_shape
        or deterministic_events.event_times.shape != event_shape
        or deterministic_events.event_indices.shape != event_shape
        or deterministic_events.event_states_before.shape != event_state_shape
        or deterministic_events.event_states_after.shape != event_state_shape
        or deterministic_events.event_count.shape != sample_shape
        or deterministic_events.capacity_exceeded.shape != sample_shape
    ):
        raise ValueError(
            "Deterministic event evidence must match the realization batch, "
            "event capacity, and hybrid state shape."
        )


@final
class JumpDifferentialSolution(StrictModule):
    """Saved hybrid states with continuous, jump, and guard-event evidence."""

    times: Array
    states: Array
    valid: Array
    events: JumpEventBatch
    deterministic_events: HybridScheduleResult | None
    realization: StochasticRealization
    terminal: Array
    numerical_successful: Array
    temporal_status: Array
    metadata: frozendict[str, Any]
    state_shape: tuple[int, ...] = eqx.field(static=True)
    solver_name: str = eqx.field(static=True)

    def __init__(
        self,
        times: ArrayLike,
        states: ArrayLike,
        valid: ArrayLike,
        events: JumpEventBatch,
        realization: StochasticRealization,
        /,
        *,
        state_shape: Sequence[int],
        solver_name: str,
        deterministic_events: HybridScheduleResult | None = None,
        terminal: ArrayLike = False,
        numerical_successful: ArrayLike | None = None,
        temporal_status: ArrayLike | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        arrays = validate_solution_arrays(
            times,
            states,
            valid,
            sample_shape=realization.sample_shape,
            state_shape=state_shape,
            time_layout="shared",
            owner="JumpDifferentialSolution",
        )
        shape = arrays.state_shape
        sample_shape = realization.sample_shape
        if events.batch_shape != sample_shape:
            raise ValueError("Hybrid event and realization batch shapes must match.")
        _validate_deterministic_events(deterministic_events, sample_shape, shape)
        terminal_values = _validate_sample_flag(
            terminal, sample_shape, jnp.dtype(jnp.bool_), "terminal"
        )
        numerical_values = _validate_sample_flag(
            events.successful if numerical_successful is None else numerical_successful,
            sample_shape,
            jnp.dtype(jnp.bool_),
            "numerical_successful",
        )
        if temporal_status is None:
            default_status = jnp.where(
                numerical_values,
                jnp.where(
                    terminal_values,
                    temporal_status_array(TemporalStatus.EVENT_OCCURRED),
                    temporal_status_array(TemporalStatus.SUCCESS),
                ),
                temporal_status_array(TemporalStatus.NONFINITE_STATE),
            )
            status_values = jnp.broadcast_to(default_status, sample_shape)
        else:
            status_values = _validate_sample_flag(
                temporal_status,
                sample_shape,
                jnp.dtype(jnp.int32),
                "temporal_status",
            )
        if not isinstance(solver_name, str) or not solver_name:
            raise ValueError("solver_name must be non-empty.")
        self.times = arrays.times
        self.states = arrays.states
        self.valid = arrays.valid
        self.events = events
        self.deterministic_events = deterministic_events
        self.realization = realization
        self.terminal = terminal_values
        self.numerical_successful = numerical_values
        self.temporal_status = status_values
        self.metadata = frozendict({} if metadata is None else metadata)
        self.state_shape = shape
        self.solver_name = solver_name

    @property
    def successful(self) -> Array:
        """Whether every numerical component executed successfully."""
        return self.numerical_successful

    @property
    def completed(self) -> Array:
        """Whether the requested horizon completed without physical termination."""
        return self.successful & ~self.terminal

    def to_stochastic_trajectory(
        self,
        /,
        *,
        realization_axes: Sequence[str] | None = None,
        state_axes: Sequence[str] | None = None,
    ) -> StochasticTrajectory:
        resolved_realization_axes = (
            tuple(
                f"process_{index}" for index in range(len(self.realization.sample_shape))
            )
            if realization_axes is None
            else tuple(realization_axes)
        )
        resolved_state_axes = (
            tuple(f"state_{index}" for index in range(len(self.state_shape)))
            if state_axes is None
            else tuple(state_axes)
        )
        trajectory_metadata = dict(self.metadata)
        trajectory_metadata.update(
            {
                "terminal": self.terminal,
                "numerical_successful": self.numerical_successful,
                "temporal_status": self.temporal_status,
                "completed": self.completed,
            }
        )
        if self.deterministic_events is not None:
            trajectory_metadata.update(
                {
                    "deterministic_event_count": self.deterministic_events.event_count,
                    "deterministic_capacity_exceeded": (
                        self.deterministic_events.capacity_exceeded
                    ),
                }
            )
        record = _TrajectoryRecord(
            self.times,
            self.states,
            state_shape=self.state_shape,
            realization_shape=self.realization.sample_shape,
            valid=self.valid,
            realizations=(self.realization,),
            solver_name=self.solver_name,
            uncertainty_source="process",
            metadata=trajectory_metadata,
        )
        return record.to_stochastic_trajectory(
            realization_axes=resolved_realization_axes,
            state_axes=resolved_state_axes,
        )


@final
class _HybridSolveSpec(StrictModule):
    """Static and shared arguments for one batched hybrid solve."""

    problem: JumpDifferentialProblem
    wiener: WienerRealization | None
    prepared_schedule: PreparedHybridSchedule | None
    save_times: Array
    solver: AbstractTemporalSolver
    controller: AbstractDifferentialStepController
    adjoint: AbstractTemporalAdjoint
    dt0: Array | None
    termination: NonlinearTermination
    max_steps: int = eqx.field(static=True)
    max_events: int = eqx.field(static=True)


@final
class _HybridRunConfig(StrictModule):
    """Loop-invariant configuration for one single-pass hybrid path."""

    problem: JumpDifferentialProblem
    prepared_schedule: PreparedHybridSchedule | None
    solver: AbstractTemporalSolver
    controller: AbstractDifferentialStepController
    ctx: TemporalStepContext
    termination: NonlinearTermination
    save_times: Array
    t1_clock: Array
    per_channel: int = eqx.field(static=True)
    max_events: int = eqx.field(static=True)
    use_custom_vjp_saves: bool = eqx.field(static=True)


@final
class _SaveVjpMeta(StrictModule):
    """Zero-leaf static metadata carried in save-writer VJP residuals."""

    interp_pert: tuple[bool, ...] = eqx.field(static=True)
    end_state_pert: bool = eqx.field(static=True)
    save_times_pert: bool = eqx.field(static=True)
    save_states_pert: bool = eqx.field(static=True)


@final
class _DetTapeArrays(StrictModule):
    """Write-once per-slot arrays for deterministic guard events (no 0D scalars)."""

    event_indices: Array
    event_times: Array
    states_before: Array
    states_after: Array
    guard_residuals: Array
    transversality: Array
    saltation_valid: Array
    determinant_signs: Array
    log_abs_determinants: Array
    log_jacobian_valid: Array
    active: Array


@final
class _HybridLoopBuffers(StrictModule):
    """Write-once save and event buffers kept outside online-binomial checkpoints."""

    save_states: Array
    event_times: Array
    event_channels: Array
    event_marks: Array
    event_valid: Array
    pre_states: Array
    post_states: Array
    det_tape: _DetTapeArrays | None


@final
class _HybridLoopState(StrictModule):
    """Compact checkpointable state for the single-pass hybrid integration loop."""

    t_prev: Array
    t_next: Array
    state: Array
    hazards: Array
    solver_state: Any
    controller_state: Any
    made_jump: Array
    counts: Array
    jump_index: Array
    jump_status: Array
    temporal_status: Array
    numerical_ok: Array
    done: Array
    terminal_time: Array
    terminal_state: Array
    last_deterministic_time: Array
    save_index: Array
    det_event_count: Array
    det_terminal: Array
    det_capacity_exceeded: Array
    det_status: Array


@final
class _GuardCandidate(StrictModule):
    priority: int = eqx.field(static=True)
    terminal: bool = eqx.field(static=True)
    direction: int = eqx.field(static=True)
    grazing_tolerance: float = eqx.field(static=True)
    g_prev: Array
    crossed: Array
    separated: Array
    root_ok: Array
    t_primal: Array
    residual_cc: Any


@final
class _StepEventOutcome(StrictModule):
    jump_occurred: Array
    det_occurred: Array
    det_index: Array
    t_event: Array
    root_failed: Array


@final
class _DetActionOutcome(StrictModule):
    reset_state: Array
    guard_residual: Array
    transversality: Array
    saltation_valid: Array
    determinant_sign: Array
    log_abs_determinant: Array
    log_jacobian_valid: Array
    reset_ok: Array
    is_terminal: Array


@final
class _StepAdvance(StrictModule):
    accepted: Array
    hard_fail: Array
    fail_status: Array
    exhausted_step: Array
    trunc_failed: Array
    trunc_status: Array
    valid_event_step: Array
    t_seg_end: Array
    state_next: Array
    state_b: Array
    hazards_b: Array
    interp_seg: AbstractLocalInterpolation
    seg_sstate: Any
    adapt_t0_next: Array
    adapt_t1_next: Array
    adapt_cstate: Any
    adapt_made_jump: Array


@final
class _EventCommit(StrictModule):
    channel: Array
    jump_mark: Array
    jumped_state: Array
    jump_committed: Array
    jump_cap_exceeded: Array
    det_action: _DetActionOutcome
    det_committed: Array
    det_cap_exceeded: Array
    det_reset_failed: Array
    det_terminal_now: Array
    state_after: Array


def _retarget_after_event(
    controller: AbstractDifferentialStepController,
    t_star: Array,
    t_prev: Array,
    t_next: Array,
    adapt_t0_next: Array,
    adapt_t1_next: Array,
    t_final: Array,
    controller_state: Any,
    trigger: Array,
    /,
) -> tuple[Array, Array, Any]:
    """Resume cleanly at ``t_star`` after a non-terminal jump or guard reset."""
    zero = jnp.asarray(0.0, dtype=t_star.dtype)
    one = jnp.asarray(1.0, dtype=t_star.dtype)
    planned_dt = jnp.abs(adapt_t1_next - adapt_t0_next)
    fallback_dt = jnp.where(planned_dt > zero, planned_dt, jnp.abs(t_next - t_prev))
    step_ts, jump_ts = _controller_targets(controller)
    t_proposed = t_final if _is_step_to_controller(controller) else (t_star + fallback_dt)
    retargeted_t1, _, _ = _clamp_to_targets(
        t_star, t_proposed, t_final, one, step_ts, jump_ts
    )
    return (
        jnp.where(trigger, t_star, adapt_t0_next),
        jnp.where(trigger, retargeted_t1, adapt_t1_next),
        _reset_pid_history(controller_state, trigger),
    )


def _build_augmented_context(
    problem: JumpDifferentialProblem,
    wiener: WienerRealization | None,
    path_key: Array | None,
    path_sign: Array | None,
    initial_state: Array,
    /,
) -> tuple[TemporalStepContext, Callable[[Array, PyTree[Any], Any], tuple[Array, Array]]]:
    """Construct the native ``TemporalStepContext`` on ``(state, hazards)``."""
    differential, jumps = problem.differential, problem.jumps

    def augmented_drift(
        time: Array, aug_state: PyTree[Any], args: Any
    ) -> tuple[Array, Array]:
        state = jnp.asarray(aug_state[0])
        rates = jnp.asarray(jumps.intensities(time, state, args), dtype=jnp.float64)
        safe_rates = jnp.where(
            jnp.all(jnp.isfinite(rates) & (rates >= 0.0)),
            rates,
            jnp.asarray(jnp.nan, dtype=jnp.float64),
        )
        drift_val = jnp.asarray(
            evaluate_vector_field(differential.drift, time, state, args),
            dtype=state.dtype,
        )
        return (drift_val, safe_rates)

    if not differential.stochastic:
        return TemporalStepContext(drift=augmented_drift), augmented_drift
    if wiener is None or path_key is None or path_sign is None:
        raise ValueError("Stochastic hybrid dynamics require a Wiener realization.")
    real_dtype = jnp.empty((), dtype=initial_state.dtype).real.dtype
    brownian_dtype = jnp.float32 if real_dtype == jnp.dtype(jnp.float32) else jnp.float64
    brownian = wiener.brownian_tree(path_key, dtype=brownian_dtype)
    state_diffusion = build_wiener_diffusion_apply(
        differential.wiener_terms, differential.noise_layout
    )
    zero_hazards = jnp.zeros((jumps.num_channels,), dtype=jnp.float64)

    def augmented_diffusion(
        time: Array, aug_state: PyTree[Any], args: Any, dW: Array
    ) -> tuple[Array, Array]:
        state = jnp.asarray(aug_state[0])
        return (
            jnp.asarray(state_diffusion(time, state, args, dW), dtype=state.dtype),
            zero_hazards,
        )

    return (
        TemporalStepContext(
            drift=augmented_drift,
            diffusion_apply=augmented_diffusion,
            brownian=brownian,
            path_sign=jnp.asarray(path_sign, dtype=jnp.float64),
        ),
        augmented_drift,
    )


def _batched_schedule_result(
    tape: HybridEventTape,
    prepared: PreparedHybridSchedule,
    sample_shape: tuple[int, ...],
    state_shape: tuple[int, ...],
    /,
) -> HybridScheduleResult:
    capacity = prepared.replay_policy.maximum_events
    ev_shape = sample_shape + (capacity,)
    st_shape = ev_shape + state_shape
    batched = HybridEventTape(
        tape.event_indices.reshape(ev_shape),
        tape.event_times.reshape(ev_shape),
        tape.states_before.reshape(st_shape),
        tape.states_after.reshape(st_shape),
        tape.guard_residuals.reshape(ev_shape),
        tape.transversality.reshape(ev_shape),
        tape.saltation_valid.reshape(ev_shape),
        tape.determinant_signs.reshape(ev_shape),
        tape.log_abs_determinants.reshape(ev_shape),
        tape.log_jacobian_valid.reshape(ev_shape),
        tape.active.reshape(ev_shape),
        tape.event_count.reshape(sample_shape),
        tape.terminal.reshape(sample_shape),
        tape.capacity_exceeded.reshape(sample_shape),
        tape.status.reshape(sample_shape),
        tape.policy_id,
        tape.schedule_id,
    )
    last_slot = jnp.maximum(batched.event_count[..., None] - 1, 0)
    terminal = (
        batched.active
        & (jnp.arange(capacity, dtype=jnp.int32) == last_slot)
        & batched.terminal[..., None]
    )
    return HybridScheduleResult(
        batched.event_times,
        batched.event_indices,
        batched.states_before,
        batched.states_after,
        batched.active,
        terminal,
        batched.event_count,
        batched.capacity_exceeded,
        batched,
        prepared.plan.plan_id,
    )


def _required_hybrid_action(scheduled: ScheduledHybridGuard, /) -> HybridEventPlan:
    action = scheduled.event
    if action is None:
        raise RuntimeError("Prepared hybrid guard is missing its event action.")
    return action


def _event_root_termination(
    event_rtol: float, event_atol: float, /
) -> NonlinearTermination:
    rtol_val, atol_val = float(event_rtol), float(event_atol)
    if (
        not isfinite(rtol_val)
        or not isfinite(atol_val)
        or rtol_val <= 0.0
        or atol_val <= 0.0
    ):
        raise ValueError("event_rtol and event_atol must be finite and positive.")
    return NonlinearTermination(
        absolute_residual=min(atol_val, 1e-12),
        relative_residual=min(rtol_val, 1e-12),
        absolute_step=min(atol_val, 1e-13),
        relative_step=min(rtol_val, 1e-13),
        maximum_steps=100,
    )


def _solve_scalar_event_root(
    residual_fn: Callable[[Array], Array],
    t_prev: Array,
    t_next: Array,
    can_solve: Array,
    termination: NonlinearTermination,
    problem_id: str,
    /,
) -> tuple[Array, Array, Any]:
    """Localize one scalar event root on ``[t_prev, t_next]`` using native TOMS748."""
    residual_cc = eqx.filter_closure_convert(residual_fn, t_next)
    residual_primal = jax.tree.map(
        lambda x: jax.lax.stop_gradient(x) if eqx.is_inexact_array(x) else x,
        residual_cc,
    )
    lo_s, hi_s = jax.lax.stop_gradient(t_prev), jax.lax.stop_gradient(t_next)
    valid_span = jnp.isfinite(lo_s) & jnp.isfinite(hi_s) & (hi_s > lo_s)
    solve_flag = can_solve & valid_span
    safe_lo = jnp.where(valid_span, lo_s, jnp.asarray(0.0, dtype=jnp.float64))
    safe_hi = jnp.where(valid_span, hi_s, jnp.asarray(1.0, dtype=jnp.float64))

    def run_root(_: None) -> tuple[Array, Array]:
        mid = jnp.asarray(0.5, dtype=jnp.float64) * (safe_lo + safe_hi)

        def safe_res(t_val: Array, _args: Any) -> Array:
            t_eval = jnp.where(solve_flag, t_val, safe_lo)
            return jnp.where(solve_flag, residual_primal(t_eval), t_val - mid)

        res = scalar_root(
            ScalarRootProblem(
                safe_res, bracket=(safe_lo, safe_hi), problem_id=problem_id
            ),
            method=TOMS748(),
            termination=termination,
        )
        stag_ok = (
            (res.status == jnp.int32(NonlinearStatus.RESIDUAL_STAGNATION))
            & res.bracket_valid
            & jnp.isfinite(res.root)
            & jnp.isfinite(res.value)
        )
        return jnp.clip(res.root.astype(jnp.float64), safe_lo, safe_hi), (
            res.successful | stag_ok
        )

    t_primal, root_ok = jax.lax.cond(
        solve_flag,
        run_root,
        lambda _: (hi_s, jnp.asarray(False, dtype=jnp.bool_)),
        None,
    )
    return t_primal, root_ok, residual_cc


def _attach_ift_event_time(
    residual_cc: Any,
    t_primal: Array,
    root_ok: Array,
    win_flag: Array,
    grazing_tolerance: float,
    /,
) -> Array:
    """Attach exact IFT ``dt*/dp = -(dg/dp) / (dg/dt)`` without ``0 * NaN`` poisoning."""
    graz_tol = jnp.asarray(grazing_tolerance, dtype=jnp.float64)

    def tangent_solve(linearized: Callable[[Any], Any], rhs: Any) -> Array:
        rhs_arr = jnp.asarray(rhs, dtype=jnp.float64)
        slope = jnp.asarray(linearized(jnp.ones_like(rhs_arr)), dtype=jnp.float64)
        valid = win_flag & root_ok & jnp.isfinite(slope) & (jnp.abs(slope) > graz_tol)
        safe_slope = jnp.where(
            win_flag,
            jnp.where(valid, slope, jnp.asarray(jnp.nan, dtype=jnp.float64)),
            jnp.ones_like(slope),
        )
        return jnp.where(win_flag, rhs_arr / safe_slope, jnp.zeros_like(slope))

    return jnp.asarray(
        custom_root(residual_cc, t_primal, lambda _f, x: x, tangent_solve, has_aux=False),
        dtype=jnp.float64,
    )


def _guard_crossed(g_prev: Array, g_next: Array, direction: int, /) -> Array:
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    finite = jnp.isfinite(g_prev) & jnp.isfinite(g_next)
    up = (g_prev < zero) & (g_next >= zero)
    down = (g_prev > zero) & (g_next <= zero)
    if direction > 0:
        return finite & up
    if direction < 0:
        return finite & down
    return finite & (up | down)


def _evaluate_guard_candidate(
    cfg: _HybridRunConfig,
    scheduled: ScheduledHybridGuard,
    interp: AbstractLocalInterpolation,
    carry: _HybridLoopState,
    state_next: Array,
    accepted: Array,
    min_sep: float,
    /,
) -> _GuardCandidate:
    event_plan = _required_hybrid_action(scheduled)
    guard_fn, args = scheduled.guard.guard, cfg.problem.differential.args
    g_prev = jnp.asarray(guard_fn(carry.t_prev, carry.state, args), dtype=jnp.float64)
    g_next = jnp.asarray(guard_fn(carry.t_next, state_next, args), dtype=jnp.float64)
    crossed = accepted & _guard_crossed(g_prev, g_next, scheduled.guard.direction)

    def residual(t_val: Array) -> Array:
        state_t, _ = interp.evaluate(t_val)
        return jnp.asarray(guard_fn(t_val, state_t, args), dtype=jnp.float64)

    t_primal, root_ok, residual_cc = _solve_scalar_event_root(
        residual,
        carry.t_prev,
        carry.t_next,
        crossed,
        cfg.termination,
        f"hybrid-guard:{scheduled.guard.guard_id}",
    )
    separated = (t_primal - carry.last_deterministic_time) >= jnp.asarray(
        min_sep, dtype=jnp.float64
    )
    return _GuardCandidate(
        scheduled.guard.priority,
        scheduled.guard.terminal,
        scheduled.guard.direction,
        event_plan.grazing_tolerance,
        g_prev,
        crossed,
        separated,
        root_ok,
        t_primal,
        residual_cc,
    )


def _arbitrate_guard_candidates(
    candidates: tuple[_GuardCandidate, ...], sim_tol: float, /
) -> tuple[Array, Array, Array]:
    """Select earliest eligible guard with priority tie-breaking within ``sim_tol``."""
    sim_tol_arr = jnp.asarray(sim_tol, dtype=jnp.float64)
    inf = jnp.asarray(jnp.inf, dtype=jnp.float64)
    eligibles = tuple(c.crossed & c.separated & c.root_ok for c in candidates)
    times = tuple(
        jnp.where(e, c.t_primal, inf) for c, e in zip(candidates, eligibles, strict=True)
    )
    min_time = times[0]
    for cand_time in times[1:]:
        min_time = jnp.minimum(min_time, cand_time)

    win_exists = jnp.asarray(False, dtype=jnp.bool_)
    win_idx = jnp.int32(0)
    win_time = inf
    win_prio = jnp.asarray(np.iinfo(np.int32).min, dtype=jnp.int32)
    for idx, (cand, elig, c_time) in enumerate(
        zip(candidates, eligibles, times, strict=True)
    ):
        in_win = elig & (c_time <= min_time + sim_tol_arr)
        choose = in_win & ((~win_exists) | (jnp.int32(cand.priority) > win_prio))
        win_exists = win_exists | in_win
        win_idx = jnp.where(choose, jnp.int32(idx), win_idx)
        win_time = jnp.where(choose, c_time, win_time)
        win_prio = jnp.where(choose, jnp.int32(cand.priority), win_prio)
    return win_exists, win_idx, win_time


def _failed_events_conflict_with_winner(
    jump_crossed: Array,
    jump_root_ok: Array,
    jump_res_cc: Any,
    candidates: tuple[_GuardCandidate, ...],
    jump_occ: Array,
    det_occ: Array,
    t_jump_p: Array,
    t_det_p: Array,
    t_next: Array,
    last_det_time: Array,
    min_sep: float,
    sim_tol: float,
    /,
) -> Array:
    """Report root failure only when no clean winner exists or a failure may precede it."""
    has_winner = jump_occ | det_occ
    t_next_s = jax.lax.stop_gradient(t_next)
    sim_tol_arr = jnp.asarray(sim_tol, dtype=jnp.float64)
    min_sep_arr = jnp.asarray(min_sep, dtype=jnp.float64)
    t_check = jax.lax.stop_gradient(
        jnp.where(jump_occ, t_jump_p, jnp.minimum(t_det_p + sim_tol_arr, t_next_s))
    )
    step_sep = (t_next_s - last_det_time) >= min_sep_arr
    win_sep = (t_check - last_det_time) >= min_sep_arr

    jump_failed = jump_crossed & (~jump_root_ok)
    jump_res_primal = jax.tree.map(
        lambda x: jax.lax.stop_gradient(x) if eqx.is_inexact_array(x) else x,
        jump_res_cc,
    )

    def _check_jump(_: None) -> Array:
        val = jnp.asarray(jump_res_primal(t_check), dtype=jnp.float64)
        return (~jnp.isfinite(val)) | (val <= jnp.asarray(0.0, dtype=jnp.float64))

    root_failed = jax.lax.cond(
        jump_failed & has_winner,
        _check_jump,
        lambda _: jump_failed & (~has_winner),
        None,
    )
    for cand in candidates:
        cand_failed = cand.crossed & (~cand.root_ok)
        cand_res_primal = jax.tree.map(
            lambda x: jax.lax.stop_gradient(x) if eqx.is_inexact_array(x) else x,
            cand.residual_cc,
        )

        def _check_cand(
            _: None,
            c: _GuardCandidate = cand,
            res_p: Any = cand_res_primal,
        ) -> Array:
            g_check = jnp.asarray(res_p(t_check), dtype=jnp.float64)
            could_precede = (~jnp.isfinite(g_check)) | _guard_crossed(
                c.g_prev, g_check, c.direction
            )
            return win_sep & could_precede

        cand_conflict = jax.lax.cond(
            cand_failed & has_winner,
            _check_cand,
            lambda _, cf=cand_failed, sep=cand.separated: cf & (sep | step_sep),
            None,
        )
        root_failed = root_failed | cand_conflict
    return root_failed


def _localize_step_events(
    cfg: _HybridRunConfig,
    interp: AbstractLocalInterpolation,
    carry: _HybridLoopState,
    state_next: Array,
    hazards_next: Array,
    active_ch: Array,
    next_thresholds: Array,
    accepted: Array,
    /,
) -> _StepEventOutcome:
    """Detect, localize once via TOMS748 + IFT, and arbitrate jumps vs guards."""
    inf = jnp.asarray(jnp.inf, dtype=jnp.float64)
    margin_next = jnp.where(active_ch, next_thresholds - hazards_next, inf)
    jump_crossed = accepted & jnp.any(active_ch & (margin_next <= 0.0))

    def jump_residual(t_val: Array) -> Array:
        _, h_t = interp.evaluate(t_val)
        return jnp.min(jnp.where(active_ch, next_thresholds - h_t, inf))

    t_jump_p, jump_root_ok, jump_res_cc = _solve_scalar_event_root(
        jump_residual,
        carry.t_prev,
        carry.t_next,
        jump_crossed,
        cfg.termination,
        "hybrid-jump-clock",
    )
    if cfg.prepared_schedule is None:
        det_exists = jnp.asarray(False, dtype=jnp.bool_)
        det_index, t_det_p = jnp.int32(0), inf
        candidates: tuple[_GuardCandidate, ...] = ()
        min_sep = 0.0
        sim_tol = 0.0
    else:
        plan = cfg.prepared_schedule.plan
        min_sep = plan.minimum_event_separation
        sim_tol = plan.simultaneous_tolerance
        candidates = tuple(
            _evaluate_guard_candidate(
                cfg, s, interp, carry, state_next, accepted, min_sep
            )
            for s in plan.events
        )
        det_exists, det_index, t_det_p = _arbitrate_guard_candidates(candidates, sim_tol)

    jump_occ = (jump_crossed & jump_root_ok) & ((~det_exists) | (t_jump_p <= t_det_p))
    det_occ = det_exists & (~jump_occ)
    root_failed = _failed_events_conflict_with_winner(
        jump_crossed,
        jump_root_ok,
        jump_res_cc,
        candidates,
        jump_occ,
        det_occ,
        t_jump_p,
        t_det_p,
        carry.t_next,
        carry.last_deterministic_time,
        min_sep,
        sim_tol,
    )
    t_jump_d = _attach_ift_event_time(
        jump_res_cc, t_jump_p, jump_root_ok, jump_occ, 1e-12
    )
    t_event = jnp.where(jump_occ, t_jump_d, carry.t_next)
    for idx, cand in enumerate(candidates):
        is_win = det_occ & (det_index == jnp.int32(idx))
        t_cand_d = _attach_ift_event_time(
            cand.residual_cc, cand.t_primal, cand.root_ok, is_win, cand.grazing_tolerance
        )
        t_event = jnp.where(is_win, t_cand_d, t_event)
    return _StepEventOutcome(
        jump_occ,
        det_occ,
        det_index,
        t_event,
        root_failed,
    )


def _saltation_determinant_evidence(
    event_plan: HybridEventPlan,
    t_event: Array,
    state_before: Array,
    normal: Array,
    jump_vec: Array,
    denominator: Array,
    saltation_ok: Array,
    args: Any,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Compute optional dense saltation LU determinant evidence at ``(t_event, state_before)``."""
    real_dtype = jnp.empty((), dtype=state_before.dtype).real.dtype
    nan_r = jnp.asarray(jnp.nan, dtype=real_dtype)
    if not event_plan.dense_diagnostics:
        return saltation_ok, nan_r, nan_r, jnp.asarray(False, dtype=jnp.bool_)
    if state_before.size > event_plan.max_dense_dimension:
        raise ValueError(
            "Explicit-ODE dense event diagnostics exceed max_dense_dimension."
        )
    reset_jac = jax.jacfwd(
        lambda y: jnp.asarray(
            event_plan.reset(t_event, y, args), dtype=state_before.dtype
        )
    )(state_before)
    safe_denom = jnp.where(saltation_ok, denominator, jnp.ones_like(denominator))
    saltation = (
        reset_jac + ein.contract("...i,...j->...ij", jump_vec, normal) / safe_denom
    )
    salt_ok = saltation_ok & jnp.all(jnp.isfinite(saltation))
    if saltation.ndim != 2 or saltation.shape[0] != saltation.shape[1]:
        return salt_ok, nan_r, nan_r, jnp.asarray(False, dtype=jnp.bool_)
    safe_mat = jnp.where(
        salt_ok, saltation, jnp.eye(saltation.shape[0], dtype=saltation.dtype)
    )
    fac = factorize(
        DenseLinearOperator(
            safe_mat, operator_id=f"{event_plan.plan_id}:saltation-matrix"
        ),
        FactorizationPolicy("lu"),
    )
    det_sign = jnp.where(salt_ok, fac.determinant_sign(), nan_r).astype(real_dtype)
    log_abs = jnp.where(salt_ok, fac.log_abs_determinant(), nan_r).astype(real_dtype)
    return salt_ok, det_sign, log_abs, salt_ok & jnp.isfinite(log_abs) & (det_sign != 0)


def _evaluate_one_guard_action(
    scheduled: ScheduledHybridGuard, t_event: Array, state_before: Array, args: Any, /
) -> _DetActionOutcome:
    """Apply reset and compute saltation evidence directly at localized ``t_event``."""
    event_plan = _required_hybrid_action(scheduled)
    real_dtype = jnp.empty((), dtype=state_before.dtype).real.dtype
    t_cast = t_event.astype(real_dtype)
    reset_state, normal, _, jump_vec, denom, _ = _event_differentials(
        event_plan, t_cast, state_before, args
    )
    reset_state = jnp.asarray(reset_state, dtype=state_before.dtype)
    residual = jnp.abs(
        jnp.asarray(scheduled.guard.guard(t_event, state_before, args), dtype=real_dtype)
    )
    grazing = jnp.abs(denom) <= jnp.asarray(
        event_plan.grazing_tolerance, dtype=real_dtype
    )
    eps = jnp.asarray(jnp.finfo(real_dtype).eps, dtype=real_dtype)
    one_r = jnp.asarray(1.0, dtype=real_dtype)
    ulp_floor = (
        jnp.asarray(4.0, dtype=real_dtype)
        * eps
        * (
            jnp.maximum(jnp.abs(t_cast), one_r) * jnp.abs(denom)
            + jnp.sum(jnp.abs(normal) * jnp.maximum(jnp.abs(state_before), one_r))
        )
    )
    eff_tol = jnp.maximum(
        jnp.asarray(event_plan.event_tolerance, dtype=real_dtype),
        jnp.where(jnp.isfinite(ulp_floor), ulp_floor, jnp.asarray(0.0, dtype=real_dtype)),
    )
    reset_ok = (
        jnp.all(jnp.isfinite(reset_state))
        & jnp.isfinite(residual)
        & (residual <= eff_tol)
        & (reset_state.shape == state_before.shape)
    )
    salt_ok = (
        reset_ok
        & (~grazing)
        & (~_simultaneous_event(event_plan, t_cast, state_before, args))
        & jnp.isfinite(denom)
        & jnp.all(jnp.isfinite(jump_vec))
    )
    salt_ok, det_sign, log_abs, log_valid = _saltation_determinant_evidence(
        event_plan, t_cast, state_before, normal, jump_vec, denom, salt_ok, args
    )
    return _DetActionOutcome(
        reset_state,
        residual,
        denom.astype(real_dtype),
        salt_ok,
        det_sign,
        log_abs,
        log_valid,
        reset_ok,
        jnp.asarray(scheduled.guard.terminal, dtype=jnp.bool_),
    )


def _evaluate_det_action(
    prepared_schedule: PreparedHybridSchedule | None,
    det_index: Array,
    t_event: Array,
    state_before: Array,
    args: Any,
    det_occurred: Array,
    /,
) -> _DetActionOutcome:
    real_dtype = jnp.empty((), dtype=state_before.dtype).real.dtype
    z_r, f_b = jnp.asarray(0.0, dtype=real_dtype), jnp.asarray(False, dtype=jnp.bool_)
    dummy = _DetActionOutcome(
        state_before,
        z_r,
        z_r,
        f_b,
        jnp.asarray(1.0, dtype=real_dtype),
        z_r,
        f_b,
        jnp.asarray(True, dtype=jnp.bool_),
        f_b,
    )
    if prepared_schedule is None:
        return dummy
    branches = tuple(
        (lambda _op, s=s: _evaluate_one_guard_action(s, t_event, state_before, args))
        for s in prepared_schedule.plan.events
    )
    return jax.lax.cond(
        det_occurred,
        lambda _: jax.lax.switch(det_index, branches, operand=None),
        lambda _: dummy,
        None,
    )


def _write_det_tape_slot(
    tape: _DetTapeArrays | None,
    det_count: Array,
    det_index: Array,
    t_event: Array,
    state_before: Array,
    action: _DetActionOutcome,
    write_flag: Array,
    /,
) -> _DetTapeArrays | None:
    if tape is None:
        return None
    slot = jnp.minimum(det_count, jnp.int32(max(tape.active.shape[0] - 1, 0)))
    r_dtype = tape.event_times.dtype
    return _DetTapeArrays(
        write_once(tape.event_indices, slot, det_index, write_flag),
        write_once(tape.event_times, slot, t_event.astype(r_dtype), write_flag),
        write_once(tape.states_before, slot, state_before, write_flag),
        write_once(tape.states_after, slot, action.reset_state, write_flag),
        write_once(tape.guard_residuals, slot, action.guard_residual, write_flag),
        write_once(tape.transversality, slot, action.transversality, write_flag),
        write_once(tape.saltation_valid, slot, action.saltation_valid, write_flag),
        write_once(tape.determinant_signs, slot, action.determinant_sign, write_flag),
        write_once(
            tape.log_abs_determinants, slot, action.log_abs_determinant, write_flag
        ),
        write_once(tape.log_jacobian_valid, slot, action.log_jacobian_valid, write_flag),
        write_once(tape.active, slot, jnp.asarray(True, dtype=jnp.bool_), write_flag),
    )


def _write_saves_while_loop(
    interp: AbstractLocalInterpolation,
    t_seg_end: Array,
    end_state: Array,
    can_write: Array,
    include_end: Array,
    save_times: Array,
    save_index: Array,
    save_states: Array,
    /,
) -> tuple[Array, Array]:
    """Write all pending ``save_times`` up to ``t_seg_end`` in O(1) amortized work."""
    num_saves = save_times.shape[0]
    last_slot = jnp.int32(num_saves - 1)
    limit = jnp.int32(num_saves)

    def should_continue(s_idx: Array) -> Array:
        in_bounds = s_idx < limit
        safe_idx = jnp.minimum(s_idx, last_slot)
        t_q = save_times[safe_idx]
        in_range = jnp.where(include_end, t_q <= t_seg_end, t_q < t_seg_end)
        return can_write & in_bounds & in_range

    def cond_fn(carry: tuple[Array, Array]) -> Array:
        return unvmap_any(should_continue(carry[0]))

    def body_fn(carry: tuple[Array, Array]) -> tuple[Array, Array]:
        s_idx, states_buf = carry
        do_write = should_continue(s_idx)
        safe_idx = jnp.minimum(s_idx, last_slot)
        t_q = save_times[safe_idx]
        t_safe = jnp.where(do_write, t_q, interp.t0)
        interp_state, _ = interp.evaluate(t_safe)
        y_q = jnp.where(
            t_q == t_seg_end,
            end_state,
            jnp.asarray(interp_state, dtype=end_state.dtype),
        )
        next_buf = write_once(states_buf, safe_idx, y_q, do_write)
        return s_idx + do_write.astype(jnp.int32), next_buf

    return jax.lax.while_loop(cond_fn, body_fn, (save_index, save_states))


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _write_hybrid_saves_vjp(
    interp_static: Any,
    interp_inexact: Any,
    interp_other: Any,
    t_seg_end: Array,
    end_state: Array,
    can_write: Array,
    include_end: Array,
    save_times: Array,
    save_index: Array,
    save_states: Array,
) -> tuple[Array, Array]:
    interp = eqx.combine(interp_inexact, interp_other, interp_static)
    return _write_saves_while_loop(
        interp,
        t_seg_end,
        end_state,
        can_write,
        include_end,
        save_times,
        save_index,
        save_states,
    )


def _write_hybrid_saves_vjp_fwd(
    interp_static: Any,
    interp_inexact_p: Any,
    interp_other_p: Any,
    t_seg_end_p: Any,
    end_state_p: Any,
    can_write_p: Any,
    include_end_p: Any,
    save_times_p: Any,
    save_index_p: Any,
    save_states_p: Any,
) -> tuple[tuple[Array, Array], tuple[Any, ...]]:
    interp_inexact = jax.tree.map(lambda p: p.value, interp_inexact_p)
    interp_other = jax.tree.map(lambda p: p.value, interp_other_p)
    t_seg_end = t_seg_end_p.value
    end_state = end_state_p.value
    can_write = can_write_p.value
    include_end = include_end_p.value
    save_times = save_times_p.value
    save_index = save_index_p.value
    save_states = save_states_p.value

    interp = eqx.combine(interp_inexact, interp_other, interp_static)
    next_idx, next_states = _write_saves_while_loop(
        interp,
        t_seg_end,
        end_state,
        can_write,
        include_end,
        save_times,
        save_index,
        save_states,
    )
    meta = _SaveVjpMeta(
        interp_pert=tuple(
            bool(p.perturbed) for p in jax.tree_util.tree_leaves(interp_inexact_p)
        ),
        end_state_pert=bool(end_state_p.perturbed),
        save_times_pert=bool(save_times_p.perturbed),
        save_states_pert=bool(save_states_p.perturbed),
    )
    residuals = (
        interp_inexact,
        interp_other,
        t_seg_end,
        end_state,
        save_times,
        save_index,
        next_idx,
        meta,
    )
    return (next_idx, next_states), residuals


def _accumulate_save_cotangents(
    interp_static: Any,
    interp_inexact: Any,
    interp_other: Any,
    t_seg_end: Array,
    end_state: Array,
    save_times: Array,
    s_start: Array,
    s_end: Array,
    ct_ys: Array,
    save_times_pert: bool,
    /,
) -> tuple[Any, Array, Array | None]:
    """Reverse-mode O(1)-amortized accumulation over written slots ``[s_start, s_end)``."""
    num_saves = save_times.shape[0]
    last_slot = jnp.int32(num_saves - 1)
    has_any = s_start < s_end

    def _batched_zero(leaf: Array) -> Array:
        z = jnp.zeros_like(leaf)
        return jnp.where(has_any, z, z)

    init_interp = jax.tree.map(_batched_zero, interp_inexact)
    init_end = _batched_zero(end_state)
    init_ts: Array | None = _batched_zero(save_times) if save_times_pert else None

    def cond_fn(carry: tuple[Array, Any, Array, Array | None]) -> Array:
        return unvmap_any(carry[0] < s_end)

    def body_fn(
        carry: tuple[Array, Any, Array, Array | None],
    ) -> tuple[Array, Any, Array, Array | None]:
        slot, acc_interp, acc_end, acc_ts = carry
        active_slot = slot < s_end
        safe_slot = jnp.minimum(slot, last_slot)
        t_q = save_times[safe_slot]
        ct_slot = jax.lax.dynamic_index_in_dim(ct_ys, safe_slot, axis=0, keepdims=False)
        masked_ct = jnp.where(active_slot, ct_slot, jnp.zeros_like(ct_slot))

        def eval_slot(i_inexact: Any, e_state: Array, t_val: Array) -> Array:
            local_interp = eqx.combine(i_inexact, interp_other, interp_static)
            t_safe = jnp.where(active_slot, t_val, local_interp.t0)
            interp_state, _ = local_interp.evaluate(t_safe)
            return jnp.where(
                t_val == t_seg_end,
                e_state,
                jnp.asarray(interp_state, dtype=e_state.dtype),
            )

        if save_times_pert:
            _, slot_vjp = jax.vjp(eval_slot, interp_inexact, end_state, t_q)
            d_interp, d_end, d_tq = slot_vjp(masked_ct)
            if acc_ts is None:
                raise RuntimeError("Internal invariant failed: acc_ts is None.")
            zero_t = jnp.asarray(0.0, dtype=save_times.dtype)
            next_ts: Array | None = acc_ts.at[safe_slot].add(
                jnp.where(active_slot, d_tq, zero_t)
            )
        else:
            _, slot_vjp = jax.vjp(
                lambda i_inexact, e_state: eval_slot(i_inexact, e_state, t_q),
                interp_inexact,
                end_state,
            )
            d_interp, d_end = slot_vjp(masked_ct)
            next_ts = None

        next_interp = jax.tree.map(
            lambda acc, d: jnp.where(active_slot, acc + d, acc),
            acc_interp,
            d_interp,
        )
        next_end = jnp.where(active_slot, acc_end + d_end, acc_end)
        return slot + active_slot.astype(jnp.int32), next_interp, next_end, next_ts

    _, final_interp, final_end, final_ts = jax.lax.while_loop(
        cond_fn, body_fn, (s_start, init_interp, init_end, init_ts)
    )
    return final_interp, final_end, final_ts


def _write_hybrid_saves_vjp_bwd(
    interp_static: Any,
    residuals: tuple[Any, ...],
    ct_out: tuple[Any, Any],
) -> tuple[Any, ...]:
    (
        interp_inexact,
        interp_other,
        t_seg_end,
        end_state,
        save_times,
        s_start,
        s_end,
        meta,
    ) = residuals
    _, ct_ys = ct_out
    if isinstance(ct_ys, jax.custom_derivatives.SymbolicZero):
        return (None, None, None, None, None, None, None, None, None)

    any_interp_pert = any(meta.interp_pert)
    ct_states_in = ct_ys if meta.save_states_pert else None
    if not any_interp_pert and not meta.end_state_pert and not meta.save_times_pert:
        return (None, None, None, None, None, None, None, None, ct_states_in)

    final_interp, final_end, final_ts = _accumulate_save_cotangents(
        interp_static,
        interp_inexact,
        interp_other,
        t_seg_end,
        end_state,
        save_times,
        s_start,
        s_end,
        ct_ys,
        meta.save_times_pert,
    )
    ct_interp: Any = None
    if any_interp_pert:
        interp_leaves, interp_def = jax.tree_util.tree_flatten(final_interp)
        ct_interp = jax.tree_util.tree_unflatten(
            interp_def,
            [
                leaf if pert else None
                for leaf, pert in zip(interp_leaves, meta.interp_pert, strict=True)
            ],
        )
    return (
        ct_interp,
        None,
        None,
        final_end if meta.end_state_pert else None,
        None,
        None,
        final_ts if meta.save_times_pert else None,
        None,
        ct_states_in,
    )


_write_hybrid_saves_vjp.defvjp(
    _write_hybrid_saves_vjp_fwd,
    _write_hybrid_saves_vjp_bwd,
    symbolic_zeros=True,
)


def _write_hybrid_saves_up_to(
    interp: AbstractLocalInterpolation,
    t_seg_end: Array,
    end_state: Array,
    can_write: Array,
    include_end: Array,
    save_times: Array,
    save_index: Array,
    save_states: Array,
    use_custom_vjp: bool,
    /,
) -> tuple[Array, Array]:
    """Write all pending ``save_times`` up to ``t_seg_end`` using ``write_once``."""
    if not use_custom_vjp:
        return _write_saves_while_loop(
            interp,
            t_seg_end,
            end_state,
            can_write,
            include_end,
            save_times,
            save_index,
            save_states,
        )
    interp_inexact, interp_rest = eqx.partition(interp, eqx.is_inexact_array)
    interp_other, interp_static = eqx.partition(interp_rest, eqx.is_array)
    return _write_hybrid_saves_vjp(
        interp_static,
        interp_inexact,
        interp_other,
        t_seg_end,
        end_state,
        can_write,
        include_end,
        save_times,
        save_index,
        save_states,
    )


def _write_jump_buffers(
    buffers: _HybridLoopBuffers,
    jump_index: Array,
    max_events: int,
    t_event: Array,
    channel: Array,
    mark: Array,
    state_before: Array,
    state_after: Array,
    write_flag: Array,
    /,
) -> _HybridLoopBuffers:
    slot = jnp.minimum(jump_index, jnp.int32(max_events - 1))
    return _HybridLoopBuffers(
        buffers.save_states,
        write_once(buffers.event_times, slot, t_event, write_flag),
        write_once(buffers.event_channels, slot, channel, write_flag),
        write_once(buffers.event_marks, slot, mark, write_flag),
        write_once(
            buffers.event_valid, slot, jnp.asarray(True, dtype=jnp.bool_), write_flag
        ),
        write_once(buffers.pre_states, slot, state_before, write_flag),
        write_once(buffers.post_states, slot, state_after, write_flag),
        buffers.det_tape,
    )


def _hybrid_step_status(
    adv: _StepAdvance, ev: _StepEventOutcome, commit: _EventCommit, /
) -> Array:
    """Resolve canonical ``TemporalStatus`` for one continuous hybrid step."""
    cap_hit = commit.jump_cap_exceeded | adv.exhausted_step | commit.det_cap_exceeded
    return jnp.where(
        adv.hard_fail,
        adv.fail_status,
        jnp.where(
            adv.trunc_failed,
            adv.trunc_status,
            jnp.where(
                ev.root_failed,
                temporal_status_array(TemporalStatus.EVENT_ROOT_FAILED),
                jnp.where(
                    cap_hit,
                    temporal_status_array(TemporalStatus.EVENT_CAPACITY_EXCEEDED),
                    jnp.where(
                        commit.det_reset_failed,
                        temporal_status_array(TemporalStatus.NONFINITE_STATE),
                        jnp.where(
                            commit.det_terminal_now,
                            temporal_status_array(TemporalStatus.EVENT_OCCURRED),
                            temporal_status_array(TemporalStatus.SUCCESS),
                        ),
                    ),
                ),
            ),
        ),
    )


def _init_hybrid_state_and_buffers(
    cfg: _HybridRunConfig,
    augmented_drift: Callable[[Array, PyTree[Any], Any], tuple[Array, Array]],
    initial_state: Array,
    dt0: Array | None,
    /,
) -> tuple[_HybridLoopState, _HybridLoopBuffers]:
    jumps, args = cfg.problem.jumps, cfg.problem.differential.args
    t0, t1 = cfg.save_times[0], cfg.t1_clock
    hazards0 = jnp.zeros((jumps.num_channels,), dtype=jnp.float64)
    aug0 = (initial_state, hazards0)
    decision_dtype = jnp.dtype(jnp.float64)
    s_state = cfg.solver.init(cfg.ctx, t0, t1, aug0, args)
    if dt0 is None and cfg.controller.is_adaptive:
        prop = cfg.controller.init(
            t0,
            t1,
            aug0,
            None,
            rhs=augmented_drift,
            f0=augmented_drift(t0, aug0, args),
            args=args,
            order=cfg.solver.capabilities.order or 1,
            decision_dtype=decision_dtype,
        )
    else:
        prop = cfg.controller.init(t0, t1, aug0, dt0, decision_dtype=decision_dtype)

    save_states = (
        jnp.full(
            (cfg.save_times.shape[0],) + jumps.state_shape,
            jnp.nan,
            dtype=initial_state.dtype,
        )
        .at[0]
        .set(initial_state)
    )
    ev_arrays = _empty_event_arrays(
        cfg.max_events, jumps.state_shape, jumps.mark_shape, initial_state.dtype
    )
    if cfg.prepared_schedule is None:
        det_tape: _DetTapeArrays | None = None
    else:
        empty_tape = empty_hybrid_event_tape(
            cfg.prepared_schedule.replay_policy,
            initial_state,
            schedule_id=cfg.prepared_schedule.schedule_id,
        )
        det_tape = _DetTapeArrays(
            empty_tape.event_indices,
            empty_tape.event_times,
            empty_tape.states_before,
            empty_tape.states_after,
            empty_tape.guard_residuals,
            empty_tape.transversality,
            empty_tape.saltation_valid,
            empty_tape.determinant_signs,
            empty_tape.log_abs_determinants,
            empty_tape.log_jacobian_valid,
            empty_tape.active,
        )
    zero_i, false_b = jnp.int32(0), jnp.asarray(False, dtype=jnp.bool_)
    state = _HybridLoopState(
        t0,
        jnp.asarray(prop.t1, dtype=jnp.float64),
        initial_state,
        hazards0,
        s_state,
        prop.controller_state,
        false_b,
        jnp.zeros((jumps.num_channels,), dtype=jnp.int32),
        zero_i,
        jnp.asarray(JUMP_SUCCESS, dtype=jnp.int32),
        temporal_status_array(TemporalStatus.SUCCESS),
        jnp.asarray(True, dtype=jnp.bool_),
        t0 >= t1,
        jnp.asarray(jnp.inf, dtype=jnp.float64),
        initial_state,
        jnp.asarray(-jnp.inf, dtype=jnp.float64),
        jnp.int32(1),
        zero_i,
        false_b,
        false_b,
        zero_i,
    )
    return state, _HybridLoopBuffers(save_states, *ev_arrays, det_tape)


def _apply_immediate_jump_step(
    cfg: _HybridRunConfig,
    carry: _HybridLoopState,
    buffers: _HybridLoopBuffers,
    active: Array,
    margin_prev: Array,
    mark_keys: Array,
    /,
) -> tuple[_HybridLoopState, _HybridLoopBuffers]:
    """Commit a zero-delay multi-channel jump tie at ``carry.t_prev``."""
    jumps, args = cfg.problem.jumps, cfg.problem.differential.args
    channel = jnp.argmin(margin_prev).astype(jnp.int32)
    safe_idx = jnp.minimum(carry.counts[channel], jnp.int32(cfg.per_channel - 1))
    mark = jnp.asarray(
        jumps.sample_mark(
            mark_keys[channel, safe_idx], carry.t_prev, carry.state, channel, args
        ),
        dtype=carry.state.dtype,
    )
    jumped = jnp.asarray(
        jumps.jump(carry.state, channel, mark, args), dtype=carry.state.dtype
    )
    has_room = carry.jump_index < jnp.int32(cfg.max_events)
    next_buffers = _write_jump_buffers(
        buffers,
        carry.jump_index,
        cfg.max_events,
        carry.t_prev,
        channel,
        mark,
        carry.state,
        jumped,
        active & has_room,
    )
    next_t_prev, next_t_next, next_cstate = _retarget_after_event(
        cfg.controller,
        carry.t_prev,
        carry.t_prev,
        carry.t_next,
        carry.t_prev,
        carry.t_next,
        cfg.t1_clock,
        carry.controller_state,
        has_room,
    )
    next_state = _HybridLoopState(
        next_t_prev,
        next_t_next,
        jnp.where(has_room, jumped, carry.state),
        carry.hazards,
        carry.solver_state,
        next_cstate,
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.where(has_room, carry.counts.at[channel].add(jnp.int32(1)), carry.counts),
        carry.jump_index + has_room.astype(jnp.int32),
        jnp.where(
            has_room, carry.jump_status, jnp.asarray(JUMP_MAX_EVENTS, dtype=jnp.int32)
        ),
        jnp.where(
            has_room,
            carry.temporal_status,
            temporal_status_array(TemporalStatus.EVENT_CAPACITY_EXCEEDED),
        ),
        carry.numerical_ok & has_room,
        carry.done | (~has_room),
        carry.terminal_time,
        carry.terminal_state,
        carry.last_deterministic_time,
        carry.save_index,
        carry.det_event_count,
        carry.det_terminal,
        carry.det_capacity_exceeded,
        carry.det_status,
    )
    return next_state, next_buffers


def _stochastic_truncated_step(
    cfg: _HybridRunConfig,
    carry: _HybridLoopState,
    ev: _StepEventOutcome,
    outcome_dense: Any,
    outcome_sstate: Any,
    interp_state: Array,
    interp_hazards: Array,
    /,
) -> tuple[Array, Array, AbstractLocalInterpolation, Any, Array, Array]:
    """Take one O(1) truncated SDE step on ``[t_prev, t_event]`` for exact Brownian additivity."""
    needs_trunc = (
        (ev.jump_occurred | ev.det_occurred)
        & (~ev.root_failed)
        & (ev.t_event > carry.t_prev)
        & (ev.t_event < carry.t_next)
    )
    safe_t_ev = jnp.where(needs_trunc, ev.t_event, carry.t_next)

    def run_trunc(_: None) -> tuple[Array, Array, Any, Any, Array]:
        tr = cfg.solver.step(
            cfg.ctx,
            carry.t_prev,
            safe_t_ev,
            (carry.state, carry.hazards),
            cfg.problem.differential.args,
            carry.solver_state,
            carry.made_jump,
            right_at_start=jnp.asarray(True, dtype=jnp.bool_),
            right_at_end=jnp.asarray(False, dtype=jnp.bool_),
            dense=True,
        )
        return (
            jnp.asarray(tr.y1[0], dtype=carry.state.dtype),
            jnp.asarray(tr.y1[1], dtype=jnp.float64),
            tr.dense_info,
            tr.solver_state,
            tr.status,
        )

    state_b, hazards_b, seg_dense, seg_sstate, trunc_status = jax.lax.cond(
        needs_trunc,
        run_trunc,
        lambda _: (
            interp_state,
            interp_hazards,
            outcome_dense,
            outcome_sstate,
            temporal_status_array(TemporalStatus.SUCCESS),
        ),
        None,
    )
    interp_seg = cfg.solver.interpolation_cls.from_local_data(
        carry.t_prev, jnp.where(needs_trunc, safe_t_ev, carry.t_next), seg_dense
    )
    return (
        state_b,
        hazards_b,
        interp_seg,
        seg_sstate,
        trunc_status,
        needs_trunc & (trunc_status != jnp.int32(TemporalStatus.SUCCESS)),
    )


def _resolve_event_commit(
    cfg: _HybridRunConfig,
    carry: _HybridLoopState,
    ev: _StepEventOutcome,
    state_before: Array,
    interp_hazards: Array,
    active_ch: Array,
    next_thresholds: Array,
    mark_keys: Array,
    valid_event_step: Array,
    /,
) -> _EventCommit:
    """Evaluate lazy stochastic jump or deterministic guard reset for one step."""
    jumps, args = cfg.problem.jumps, cfg.problem.differential.args
    jump_fire = valid_event_step & ev.jump_occurred
    det_fire = valid_event_step & ev.det_occurred
    inf = jnp.asarray(jnp.inf, dtype=jnp.float64)
    channel = jnp.argmin(
        jnp.where(active_ch, next_thresholds - interp_hazards, inf)
    ).astype(jnp.int32)

    def eval_jump(_: None) -> tuple[Array, Array]:
        safe_idx = jnp.minimum(carry.counts[channel], jnp.int32(cfg.per_channel - 1))
        mark_val = jnp.asarray(
            jumps.sample_mark(
                mark_keys[channel, safe_idx], ev.t_event, state_before, channel, args
            ),
            dtype=carry.state.dtype,
        )
        return mark_val, jnp.asarray(
            jumps.jump(state_before, channel, mark_val, args), dtype=carry.state.dtype
        )

    zero_mark = jnp.zeros(jumps.mark_shape, dtype=carry.state.dtype)
    jump_mark, jumped_state = jax.lax.cond(
        jump_fire, eval_jump, lambda _: (zero_mark, state_before), None
    )
    jump_has_room = carry.jump_index < jnp.int32(cfg.max_events)
    jump_committed = jump_fire & jump_has_room
    det_action = _evaluate_det_action(
        cfg.prepared_schedule, ev.det_index, ev.t_event, state_before, args, det_fire
    )
    det_cap = (
        0
        if cfg.prepared_schedule is None
        else cfg.prepared_schedule.replay_policy.maximum_events
    )
    det_has_room = carry.det_event_count < jnp.int32(det_cap)
    det_committed = det_fire & det_action.reset_ok & det_has_room
    state_after = jnp.where(
        jump_committed,
        jumped_state,
        jnp.where(det_committed, det_action.reset_state, state_before),
    )
    return _EventCommit(
        channel,
        jump_mark,
        jumped_state,
        jump_committed,
        jump_fire & (~jump_has_room),
        det_action,
        det_committed,
        det_fire & (~det_has_room),
        det_fire & (~det_action.reset_ok),
        det_committed & det_action.is_terminal,
        state_after,
    )


def _write_step_buffers(
    cfg: _HybridRunConfig,
    carry: _HybridLoopState,
    buffers: _HybridLoopBuffers,
    active: Array,
    adv: _StepAdvance,
    ev: _StepEventOutcome,
    commit: _EventCommit,
    /,
) -> tuple[Array, _HybridLoopBuffers]:
    """Commit write-once saves, deterministic guard tape, and jump event buffers."""
    any_event = ev.jump_occurred | ev.det_occurred
    det_failed = commit.det_cap_exceeded | commit.det_reset_failed
    can_write = (
        active & adv.valid_event_step & (~commit.jump_cap_exceeded) & (~det_failed)
    )
    next_save_idx, next_save_states = _write_hybrid_saves_up_to(
        adv.interp_seg,
        adv.t_seg_end,
        jnp.where(any_event, commit.state_after, adv.state_next),
        can_write,
        (~any_event) | commit.det_terminal_now | (adv.t_seg_end >= cfg.t1_clock),
        cfg.save_times,
        carry.save_index,
        buffers.save_states,
        cfg.use_custom_vjp_saves,
    )
    next_det_tape = _write_det_tape_slot(
        buffers.det_tape,
        carry.det_event_count,
        ev.det_index,
        ev.t_event,
        adv.state_b,
        commit.det_action,
        active & commit.det_committed,
    )
    next_buffers = _write_jump_buffers(
        _HybridLoopBuffers(
            next_save_states,
            buffers.event_times,
            buffers.event_channels,
            buffers.event_marks,
            buffers.event_valid,
            buffers.pre_states,
            buffers.post_states,
            next_det_tape,
        ),
        carry.jump_index,
        cfg.max_events,
        ev.t_event,
        commit.channel,
        commit.jump_mark,
        adv.state_b,
        commit.jumped_state,
        active & commit.jump_committed,
    )
    return next_save_idx, next_buffers


def _commit_continuous_step(
    cfg: _HybridRunConfig,
    carry: _HybridLoopState,
    buffers: _HybridLoopBuffers,
    active: Array,
    adv: _StepAdvance,
    ev: _StepEventOutcome,
    commit: _EventCommit,
    /,
) -> tuple[_HybridLoopState, _HybridLoopBuffers]:
    """Write saves/tapes, retarget step clock, and build the next loop carry."""
    any_event = ev.jump_occurred | ev.det_occurred
    det_failed = commit.det_cap_exceeded | commit.det_reset_failed
    next_save_idx, next_buffers = _write_step_buffers(
        cfg, carry, buffers, active, adv, ev, commit
    )
    next_t_prev, next_t_next, next_cstate = _retarget_after_event(
        cfg.controller,
        ev.t_event,
        carry.t_prev,
        carry.t_next,
        jnp.where(adv.accepted, adv.adapt_t0_next, carry.t_prev),
        adv.adapt_t1_next,
        cfg.t1_clock,
        adv.adapt_cstate,
        (commit.jump_committed | commit.det_committed) & (~commit.det_terminal_now),
    )
    next_t_prev = jnp.where(commit.det_terminal_now, ev.t_event, next_t_prev)
    step_status = _hybrid_step_status(adv, ev, commit)
    next_jump_status = jnp.where(
        adv.exhausted_step | commit.jump_cap_exceeded,
        jnp.asarray(JUMP_MAX_EVENTS, dtype=jnp.int32),
        jnp.where(
            adv.hard_fail | adv.trunc_failed | ev.root_failed,
            jnp.asarray(JUMP_SOLVER_FAILURE, dtype=jnp.int32),
            carry.jump_status,
        ),
    )
    det_fail_code = (
        jnp.int32(-1)
        if cfg.prepared_schedule is None
        else jnp.int32(cfg.prepared_schedule.replay_policy.failure)
    )
    reached_end = (
        adv.valid_event_step
        & (~commit.jump_cap_exceeded)
        & (~det_failed)
        & (~commit.det_terminal_now)
        & (cfg.t1_clock - next_t_prev <= 0.0)
    )
    next_state = _HybridLoopState(
        next_t_prev,
        next_t_next,
        jnp.where(adv.valid_event_step, commit.state_after, carry.state),
        jnp.where(adv.valid_event_step, adv.hazards_b, carry.hazards),
        tree_where(adv.accepted, adv.seg_sstate, carry.solver_state),
        next_cstate,
        jnp.where(adv.accepted, adv.adapt_made_jump | any_event, carry.made_jump),
        jnp.where(
            commit.jump_committed,
            carry.counts.at[commit.channel].add(jnp.int32(1)),
            carry.counts,
        ),
        carry.jump_index + commit.jump_committed.astype(jnp.int32),
        next_jump_status,
        step_status,
        carry.numerical_ok
        & (~adv.hard_fail)
        & (~adv.trunc_failed)
        & (~ev.root_failed)
        & (~det_failed),
        adv.hard_fail
        | adv.trunc_failed
        | ev.root_failed
        | adv.exhausted_step
        | commit.jump_cap_exceeded
        | det_failed
        | commit.det_terminal_now
        | reached_end,
        jnp.where(commit.det_terminal_now, ev.t_event, carry.terminal_time),
        jnp.where(
            commit.det_terminal_now, commit.det_action.reset_state, carry.terminal_state
        ),
        jnp.where(commit.det_committed, ev.t_event, carry.last_deterministic_time),
        next_save_idx,
        carry.det_event_count + commit.det_committed.astype(jnp.int32),
        carry.det_terminal | commit.det_terminal_now,
        carry.det_capacity_exceeded | commit.det_cap_exceeded,
        jnp.where(det_failed, det_fail_code, carry.det_status),
    )
    return next_state, next_buffers


def _advance_continuous_step(
    cfg: _HybridRunConfig,
    carry: _HybridLoopState,
    buffers: _HybridLoopBuffers,
    active: Array,
    active_ch: Array,
    next_thresholds: Array,
    mark_keys: Array,
    /,
) -> tuple[_HybridLoopState, _HybridLoopBuffers]:
    """Advance one continuous step with single-pass localization, reset, and saving."""
    differential = cfg.problem.differential
    error_order = (
        cfg.solver.capabilities.embedded_order or cfg.solver.capabilities.order or 1
    )
    outcome = cfg.solver.step(
        cfg.ctx,
        carry.t_prev,
        carry.t_next,
        (carry.state, carry.hazards),
        differential.args,
        carry.solver_state,
        carry.made_jump,
        right_at_start=jnp.asarray(True, dtype=jnp.bool_),
        right_at_end=jnp.asarray(False, dtype=jnp.bool_),
        dense=True,
    )
    step_failed = outcome.status != jnp.int32(TemporalStatus.SUCCESS)
    adapt = cfg.controller.adapt_step_size(
        carry.t_prev,
        carry.t_next,
        (carry.state, carry.hazards),
        outcome.y1,
        outcome.y_error,
        carry.controller_state,
        error_order=error_order,
        t_final=cfg.t1_clock,
        made_jump=carry.made_jump,
        nonlinear_failed=step_failed,
        decision_dtype=jnp.dtype(jnp.float64),
    )
    hard_fail = (
        adapt.status != jnp.int32(TemporalStatus.SUCCESS)
        if cfg.controller.is_adaptive
        else (step_failed | (adapt.status != jnp.int32(TemporalStatus.SUCCESS)))
    )
    fail_status = (
        adapt.status
        if cfg.controller.is_adaptive
        else jnp.where(step_failed, outcome.status, adapt.status)
    )
    accepted = adapt.keep_step & (~hard_fail)
    state_next, hazards_next = outcome.y1
    exhausted_step = accepted & jnp.any((~active_ch) & (hazards_next > carry.hazards))
    step_ok = accepted & (~exhausted_step)
    interp = cfg.solver.interpolation_cls.from_local_data(
        carry.t_prev, carry.t_next, outcome.dense_info
    )
    ev = _localize_step_events(
        cfg, interp, carry, state_next, hazards_next, active_ch, next_thresholds, step_ok
    )
    any_event = ev.jump_occurred | ev.det_occurred
    t_seg_end = jnp.where(any_event, ev.t_event, carry.t_next)
    raw_state, raw_hazards = interp.evaluate(t_seg_end)
    interp_state = jnp.asarray(raw_state, dtype=carry.state.dtype)
    interp_hazards = jnp.asarray(raw_hazards, dtype=jnp.float64)
    if differential.stochastic:
        state_b, hazards_b, interp_seg, seg_sstate, trunc_status, trunc_failed = (
            _stochastic_truncated_step(
                cfg,
                carry,
                ev,
                outcome.dense_info,
                outcome.solver_state,
                interp_state,
                interp_hazards,
            )
        )
    else:
        state_b = jnp.where(any_event, interp_state, state_next)
        hazards_b = jnp.where(any_event, interp_hazards, hazards_next)
        interp_seg, seg_sstate = interp, outcome.solver_state
        trunc_status = temporal_status_array(TemporalStatus.SUCCESS)
        trunc_failed = jnp.asarray(False, dtype=jnp.bool_)

    valid_event_step = step_ok & (~ev.root_failed) & (~trunc_failed)
    adv = _StepAdvance(
        accepted,
        hard_fail,
        fail_status,
        exhausted_step,
        trunc_failed,
        trunc_status,
        valid_event_step,
        t_seg_end,
        state_next,
        state_b,
        hazards_b,
        interp_seg,
        seg_sstate,
        jnp.asarray(adapt.t0_next, dtype=jnp.float64),
        jnp.asarray(adapt.t1_next, dtype=jnp.float64),
        adapt.controller_state,
        adapt.made_jump,
    )
    commit = _resolve_event_commit(
        cfg,
        carry,
        ev,
        state_b,
        interp_hazards,
        active_ch,
        next_thresholds,
        mark_keys,
        valid_event_step,
    )
    return _commit_continuous_step(cfg, carry, buffers, active, adv, ev, commit)


def _finalize_hybrid_path(
    cfg: _HybridRunConfig,
    final_state: _HybridLoopState,
    final_buffers: _HybridLoopBuffers,
    /,
) -> _HybridPathResult:
    """Resolve max-steps, terminal freeze, and final deterministic tape scalars."""
    hit_max = (
        (~final_state.done)
        & (final_state.jump_status == jnp.int32(JUMP_SUCCESS))
        & (final_state.temporal_status == jnp.int32(TemporalStatus.SUCCESS))
        & final_state.numerical_ok
    )
    final_temp = jnp.where(
        hit_max,
        temporal_status_array(TemporalStatus.MAX_STEPS_REACHED),
        final_state.temporal_status,
    )
    final_jump = jnp.where(
        hit_max,
        jnp.asarray(JUMP_SOLVER_FAILURE, dtype=jnp.int32),
        final_state.jump_status,
    )
    final_ok = final_state.numerical_ok & (~hit_max)
    terminal = jnp.isfinite(final_state.terminal_time)
    ev_tol = (
        0.0
        if cfg.prepared_schedule is None
        else cfg.prepared_schedule.replay_policy.event_tolerance
    )
    saved_valid = (
        final_ok
        & (final_jump == jnp.int32(JUMP_SUCCESS))
        & (cfg.save_times <= final_state.terminal_time + ev_tol)
    )
    saved_states = final_buffers.save_states
    if cfg.prepared_schedule is not None:
        after_term = terminal & (cfg.save_times >= final_state.terminal_time - ev_tol)
        freeze_shape = (cfg.save_times.shape[0],) + (1,) * len(
            cfg.problem.jumps.state_shape
        )
        saved_states = jnp.where(
            after_term.reshape(freeze_shape), final_state.terminal_state, saved_states
        )
    if cfg.prepared_schedule is None or final_buffers.det_tape is None:
        det_tape: HybridEventTape | None = None
    else:
        raw_tape = final_buffers.det_tape
        det_tape = HybridEventTape(
            raw_tape.event_indices,
            raw_tape.event_times,
            raw_tape.states_before,
            raw_tape.states_after,
            raw_tape.guard_residuals,
            raw_tape.transversality,
            raw_tape.saltation_valid,
            raw_tape.determinant_signs,
            raw_tape.log_abs_determinants,
            raw_tape.log_jacobian_valid,
            raw_tape.active,
            final_state.det_event_count,
            final_state.det_terminal,
            final_state.det_capacity_exceeded,
            final_state.det_status,
            cfg.prepared_schedule.replay_policy.policy_id,
            cfg.prepared_schedule.schedule_id,
        )
    return (
        saved_states,
        saved_valid,
        final_jump,
        final_temp,
        terminal,
        final_ok,
        final_buffers.event_times,
        final_buffers.event_channels,
        final_buffers.event_marks,
        final_buffers.event_valid,
        final_buffers.pre_states,
        final_buffers.post_states,
        det_tape,
    )


def _hybrid_one(
    spec: _HybridSolveSpec,
    initial_state: Array,
    thresholds: Array,
    mark_keys: Array,
    path_key: Array | None,
    path_sign: Array | None,
    /,
) -> _HybridPathResult:
    """Single-pass native hybrid ODE/SDE + jump + scheduled-guard path integrator."""
    jumps = spec.problem.jumps
    per_channel = thresholds.shape[-1]
    ctx, augmented_drift = _build_augmented_context(
        spec.problem, spec.wiener, path_key, path_sign, initial_state
    )
    cfg = _HybridRunConfig(
        spec.problem,
        spec.prepared_schedule,
        spec.solver,
        spec.controller,
        ctx,
        spec.termination,
        spec.save_times,
        spec.save_times[-1],
        per_channel,
        spec.max_events,
        not isinstance(spec.adjoint, ForwardModeAdjoint),
    )
    init_state, init_buffers = _init_hybrid_state_and_buffers(
        cfg, augmented_drift, initial_state, spec.dt0
    )

    def cond_fn(carry: _HybridLoopState) -> Array:
        return (
            (~carry.done)
            & (carry.jump_status == jnp.int32(JUMP_SUCCESS))
            & (carry.temporal_status == jnp.int32(TemporalStatus.SUCCESS))
            & carry.numerical_ok
        )

    def step_fn(
        carry: _HybridLoopState, buffers: _HybridLoopBuffers, active: Array
    ) -> tuple[_HybridLoopState, _HybridLoopBuffers]:
        rates_prev = jnp.asarray(
            jumps.intensities(carry.t_prev, carry.state, spec.problem.differential.args),
            dtype=jnp.float64,
        )
        valid_rates = jnp.all(jnp.isfinite(rates_prev) & (rates_prev >= 0.0))
        ch_exhausted = jnp.any((carry.counts >= per_channel) & (rates_prev > 0.0))
        pre_ok = valid_rates & (~ch_exhausted)
        active_ch = carry.counts < per_channel
        safe_counts = jnp.minimum(carry.counts, per_channel - 1)
        next_thr = thresholds[jnp.arange(jumps.num_channels), safe_counts]
        margin_prev = jnp.where(
            active_ch, next_thr - carry.hazards, jnp.asarray(jnp.inf, dtype=jnp.float64)
        )
        immediate = pre_ok & jnp.any(active_ch & (margin_prev <= 0.0))

        def reject_step(_: None) -> tuple[_HybridLoopState, _HybridLoopBuffers]:
            rej_jump = jnp.where(
                valid_rates,
                jnp.asarray(JUMP_MAX_EVENTS, dtype=jnp.int32),
                jnp.asarray(JUMP_INVALID_INTENSITY, dtype=jnp.int32),
            )
            rej_temp = jnp.where(
                valid_rates,
                temporal_status_array(TemporalStatus.EVENT_CAPACITY_EXCEEDED),
                temporal_status_array(TemporalStatus.NONFINITE_STATE),
            )
            return (
                eqx.tree_at(
                    lambda s: (s.jump_status, s.temporal_status, s.done),
                    carry,
                    (rej_jump, rej_temp, jnp.asarray(True, dtype=jnp.bool_)),
                ),
                buffers,
            )

        def valid_step(_: None) -> tuple[_HybridLoopState, _HybridLoopBuffers]:
            return jax.lax.cond(
                immediate,
                lambda _: _apply_immediate_jump_step(
                    cfg, carry, buffers, active, margin_prev, mark_keys
                ),
                lambda _: _advance_continuous_step(
                    cfg, carry, buffers, active, active_ch, next_thr, mark_keys
                ),
                None,
            )

        return jax.lax.cond(pre_ok, valid_step, reject_step, None)

    if isinstance(spec.adjoint, ForwardModeAdjoint):
        final_state, final_buffers = run_forward_mode_loop(
            cond_fn, step_fn, init_state, init_buffers, max_steps=spec.max_steps
        )
    elif isinstance(spec.adjoint, OnlineBinomialAdjoint):
        final_state, final_buffers = run_online_binomial_loop(
            cond_fn,
            step_fn,
            init_state,
            init_buffers,
            max_steps=spec.max_steps,
            checkpoints=spec.adjoint.checkpoints,
            budget_strategy=spec.adjoint.budget_strategy,
        )
    else:
        raise ValueError(
            "Hybrid jump-differential solving supports OnlineBinomialAdjoint and "
            f"ForwardModeAdjoint; got {type(spec.adjoint).__name__}."
        )
    return _finalize_hybrid_path(cfg, final_state, final_buffers)


@eqx.filter_jit
def _hybrid_paths(
    spec: _HybridSolveSpec,
    initial_states: Array,
    thresholds: Array,
    mark_keys: Array,
    path_keys: Array | None,
    path_signs: Array | None,
    /,
) -> _HybridPathResult:
    if path_keys is None or path_signs is None:
        return jax.vmap(lambda x, t, m: _hybrid_one(spec, x, t, m, None, None))(
            initial_states, thresholds, mark_keys
        )
    return jax.vmap(lambda x, t, m, k, s: _hybrid_one(spec, x, t, m, k, s))(
        initial_states, thresholds, mark_keys, path_keys, path_signs
    )


def _resolve_hybrid_solver(
    differential: DifferentialProblem,
    wiener: WienerRealization | None,
    solver: AbstractTemporalSolver | None,
    /,
) -> AbstractTemporalSolver:
    if solver is None:
        if not differential.stochastic:
            return Tsit5()
        return Euler() if differential.interpretation == "ito" else EulerHeun()
    if not isinstance(solver, AbstractTemporalSolver):
        raise TypeError(
            "solver must be an AbstractTemporalSolver or None; "
            f"got {type(solver).__name__}."
        )
    if differential.stochastic and wiener is not None:
        _validate_stochastic_solver(differential, solver, wiener)
    return solver


def _resolve_hybrid_controller(
    differential: DifferentialProblem,
    solver: AbstractTemporalSolver,
    controller: AbstractDifferentialStepController | None,
    wiener: WienerRealization | None,
    dt0: ArrayLike | None,
    rtol: float,
    atol: float,
    /,
) -> tuple[AbstractDifferentialStepController, Array | None]:
    explicit_ctrl = (
        ConstantStepSize()
        if (differential.stochastic and controller is None)
        else controller
    )
    resolved = _resolve_controller(solver, explicit_ctrl, rtol=rtol, atol=atol)
    if differential.stochastic and dt0 is None and not _is_step_to_controller(resolved):
        raise ValueError(
            "Stochastic hybrid integration requires dt0 unless every step is "
            "declared with StepTo."
        )
    resolved_dt0 = None if dt0 is None else jnp.asarray(dt0, dtype=jnp.float64)
    if differential.stochastic and wiener is not None and resolved_dt0 is not None:
        resolved_dt0 = eqx.error_if(
            resolved_dt0,
            jnp.abs(resolved_dt0) <= wiener.tolerance,
            "Wiener tolerance must be smaller than dt0.",
        )
    return resolved, resolved_dt0


def _resolve_hybrid_adjoint(
    adjoint: AbstractTemporalAdjoint | None, /
) -> AbstractTemporalAdjoint:
    if adjoint is None:
        return OnlineBinomialAdjoint()
    if not isinstance(adjoint, AbstractTemporalAdjoint):
        raise TypeError(
            "adjoint must be an AbstractTemporalAdjoint or None; "
            f"got {type(adjoint).__name__}."
        )
    if not isinstance(adjoint, (OnlineBinomialAdjoint, ForwardModeAdjoint)):
        raise ValueError(
            "Hybrid jump-differential solving supports OnlineBinomialAdjoint and "
            f"ForwardModeAdjoint; got {type(adjoint).__name__}."
        )
    return adjoint


def _validate_hybrid_initials(
    differential: DifferentialProblem,
    sample_shape: tuple[int, ...],
    state_shape: tuple[int, ...],
    initial_states: ArrayLike | None,
    /,
) -> Array:
    expected_shape = sample_shape + state_shape
    if initial_states is None:
        return jnp.broadcast_to(differential.initial_state, expected_shape)
    ensemble = jnp.asarray(initial_states)
    if tuple(ensemble.shape) != expected_shape:
        raise ValueError(
            f"initial_states must have shape {expected_shape}; got {ensemble.shape}."
        )
    if ensemble.dtype != differential.initial_state.dtype:
        raise TypeError(
            "initial_states dtype must match DifferentialProblem.initial_state."
        )
    return eqx.error_if(
        ensemble,
        jnp.any(~jnp.isfinite(ensemble)),
        "initial_states must be finite.",
    )


def _validate_hybrid_wiener(
    differential: DifferentialProblem,
    poisson: PoissonClockRealization,
    wiener: WienerRealization | None,
    /,
) -> WienerRealization | None:
    if not differential.stochastic:
        if wiener is not None:
            raise ValueError("Deterministic hybrid problems do not accept Wiener noise.")
        return None
    if not isinstance(wiener, WienerRealization):
        raise ValueError("Stochastic hybrid problems require a Wiener realization.")
    if wiener.sample_shape != poisson.sample_shape:
        raise ValueError("Wiener and Poisson sample shapes must match.")
    if wiener.support != poisson.support:
        raise ValueError("Wiener and Poisson supports must match.")
    if wiener.noise_shape != differential.noise_shape:
        raise ValueError("Wiener and differential noise shapes must match.")
    return wiener


def _validate_hybrid_inputs(
    problem: JumpDifferentialProblem,
    poisson_realization: PoissonClockRealization,
    hybrid_schedule: HybridSchedulePlan | None,
    max_steps: int,
    save_times: ArrayLike,
    /,
) -> Array:
    if not isinstance(problem, JumpDifferentialProblem):
        raise TypeError("problem must be a JumpDifferentialProblem.")
    if not isinstance(poisson_realization, PoissonClockRealization):
        raise TypeError("poisson_realization must be a PoissonClockRealization.")
    if hybrid_schedule is not None and not isinstance(
        hybrid_schedule, HybridSchedulePlan
    ):
        raise TypeError("hybrid_schedule must be a HybridSchedulePlan or None.")
    differential, jumps = problem.differential, problem.jumps
    if (
        differential.state_geometry is not None
        and not differential.state_geometry.trivial
    ):
        raise ValueError(
            "Hybrid jump integration does not support nontrivial state_geometry."
        )
    if poisson_realization.process_id != jumps.process_id:
        raise ValueError("Jump process and Poisson realization process_id values differ.")
    if poisson_realization.num_channels != jumps.num_channels:
        raise ValueError("Jump process and realization channel counts differ.")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer.")
    times = _query_times(save_times, t0=differential.t0, t1=differential.t1)
    return eqx.error_if(
        times,
        ~(
            jnp.isclose(times[0], differential.t0)
            & jnp.isclose(times[-1], differential.t1)
        ),
        "Hybrid save_times must include both problem endpoints.",
    )


def solve_jump_differential(
    problem: JumpDifferentialProblem,
    poisson_realization: PoissonClockRealization,
    /,
    *,
    save_times: ArrayLike,
    initial_states: ArrayLike | None = None,
    hybrid_schedule: HybridSchedulePlan | None = None,
    wiener_realization: WienerRealization | None = None,
    solver: AbstractTemporalSolver | None = None,
    stepsize_controller: AbstractDifferentialStepController | None = None,
    adjoint: AbstractTemporalAdjoint | None = None,
    dt0: ArrayLike | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    event_rtol: float = 1e-7,
    event_atol: float = 1e-9,
    max_steps: int = 4096,
    max_events: int | None = None,
) -> JumpDifferentialSolution:
    """Integrate ODE/SDE dynamics with jump and scheduled guard events in one native pass."""
    times = _validate_hybrid_inputs(
        problem, poisson_realization, hybrid_schedule, max_steps, save_times
    )
    differential, jumps = problem.differential, problem.jumps
    sample_shape, state_shape = poisson_realization.sample_shape, jumps.state_shape
    ensemble_initials = _validate_hybrid_initials(
        differential, sample_shape, state_shape, initial_states
    )
    prepared_schedule = (
        None
        if hybrid_schedule is None
        else prepare_hybrid_schedule(hybrid_schedule, differential.initial_state)
    )
    capacity = _event_capacity(poisson_realization, max_events)
    termination = _event_root_termination(event_rtol, event_atol)
    wiener = _validate_hybrid_wiener(
        differential, poisson_realization, wiener_realization
    )
    selected_solver = _resolve_hybrid_solver(differential, wiener, solver)
    selected_controller, resolved_dt0 = _resolve_hybrid_controller(
        differential, selected_solver, stepsize_controller, wiener, dt0, rtol, atol
    )
    selected_adjoint = _resolve_hybrid_adjoint(adjoint)

    path_count = poisson_realization.num_paths
    flat_initials = ensemble_initials.reshape((path_count,) + state_shape)
    thresholds = poisson_realization.thresholds.reshape(
        (path_count, jumps.num_channels, poisson_realization.max_events_per_channel)
    )
    mark_keys = poisson_realization.mark_keys.reshape(
        (path_count, jumps.num_channels, poisson_realization.max_events_per_channel)
        + tuple(poisson_realization.root_key.shape)
    )
    path_keys = (
        None
        if wiener is None
        else wiener.path_keys.reshape((path_count,) + tuple(wiener.root_key.shape))
    )
    path_signs = None if wiener is None else wiener.path_signs.reshape((path_count,))
    spec = _HybridSolveSpec(
        problem,
        wiener,
        prepared_schedule,
        times,
        selected_solver,
        selected_controller,
        selected_adjoint,
        resolved_dt0,
        termination,
        max_steps,
        capacity,
    )
    arrays = _hybrid_paths(
        spec, flat_initials, thresholds, mark_keys, path_keys, path_signs
    )
    realization: StochasticRealization = (
        poisson_realization
        if wiener is None
        else CompositeStochasticRealization(
            {"wiener": wiener, "jump": poisson_realization}
        )
    )
    return _publish_jump_differential(
        arrays,
        problem,
        times,
        sample_shape,
        capacity,
        realization,
        prepared_schedule,
        type(selected_solver).__name__,
        event_rtol,
        event_atol,
    )


def _publish_jump_differential(
    arrays: _HybridPathResult,
    problem: JumpDifferentialProblem,
    times: Array,
    sample_shape: tuple[int, ...],
    capacity: int,
    realization: StochasticRealization,
    prepared_schedule: PreparedHybridSchedule | None,
    solver_name: str,
    event_rtol: float,
    event_atol: float,
    /,
) -> JumpDifferentialSolution:
    """Restore sample axes and certify the stochastic and scheduled event tapes."""
    jumps = problem.jumps
    state_shape = jumps.state_shape
    (
        states,
        path_valid,
        status,
        temporal_status,
        terminal,
        schedule_numerical,
        event_times,
        channels,
        marks,
        valid,
        before,
        after,
        deterministic_tape,
    ) = arrays
    events = JumpEventBatch(
        event_times.reshape(sample_shape + (capacity,)),
        channels.reshape(sample_shape + (capacity,)),
        marks.reshape(sample_shape + (capacity,) + jumps.mark_shape),
        valid.reshape(sample_shape + (capacity,)),
        status.reshape(sample_shape),
        mark_shape=jumps.mark_shape,
        state_shape=state_shape,
        pre_states=before.reshape(sample_shape + (capacity,) + state_shape),
        post_states=after.reshape(sample_shape + (capacity,) + state_shape),
    )
    if prepared_schedule is None:
        deterministic_events = None
    else:
        if deterministic_tape is None:
            raise RuntimeError(
                "Internal invariant failed: deterministic_tape is not None."
            )
        deterministic_events = _batched_schedule_result(
            deterministic_tape, prepared_schedule, sample_shape, state_shape
        )
    numerical_successful = events.successful & schedule_numerical.reshape(sample_shape)
    solution_valid = (
        path_valid.reshape(sample_shape + times.shape) & numerical_successful[..., None]
    )
    metadata = {
        "process_id": problem.process_id,
        "jump_process_id": jumps.process_id,
        "event_rtol": float(event_rtol),
        "event_atol": float(event_atol),
        "max_events": capacity,
    }
    if prepared_schedule is not None:
        metadata["hybrid_schedule_id"] = prepared_schedule.schedule_id
    return JumpDifferentialSolution(
        times,
        states.reshape(sample_shape + times.shape + state_shape),
        solution_valid,
        events,
        realization,
        state_shape=state_shape,
        solver_name=solver_name,
        deterministic_events=deterministic_events,
        terminal=terminal.reshape(sample_shape),
        numerical_successful=numerical_successful,
        temporal_status=temporal_status.reshape(sample_shape),
        metadata=metadata,
    )


__all__ = [
    "finite_state_generator",
    "FiniteStateGenerator",
    "GeneratorBoundaryPolicy",
    "JumpAlgorithm",
    "JumpDifferentialProblem",
    "JumpDifferentialSolution",
    "JumpSolution",
    "solve_direct_ssa",
    "solve_jump_differential",
    "solve_next_reaction",
]
