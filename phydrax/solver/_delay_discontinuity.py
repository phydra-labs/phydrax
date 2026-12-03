#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native discontinuity schedules and interpolant root localization for delay solvers."""

from __future__ import annotations

from itertools import product
from math import comb, isfinite
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from phydrax._strict import StrictModule
from phydrax._trainable import NonTrainableState

from .._fingerprint import canonical_fingerprint
from .._validation import (
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
)
from ..nonlinear import (
    AbstractScalarRootMethod,
    NonlinearStatus,
    NonlinearTermination,
    scalar_root,
    ScalarRootProblem,
    TOMS748,
)
from ._delay import StateDependentDelay
from ._temporal_interpolation import AbstractLocalInterpolation


def _require_array_state(value: Any, /) -> Array:
    if not isinstance(value, Array):
        raise TypeError(
            "Delay discontinuity localization requires an Array-valued local interpolant; "
            f"got {type(value).__name__}."
        )
    return value


def _compact_sorted_knots(
    times: Array, generations: Array, depth: int, /
) -> tuple[Array, Array]:
    """Deduplicate identical sorted knots while keeping minimum smoothing generation."""
    order = jnp.argsort(times)
    ordered_times = times[order]
    ordered_generations = generations[order].astype(jnp.int32)
    if ordered_times.size == 0:
        return ordered_times, ordered_generations

    def reduce_generation(
        carry: tuple[Array, Array], item: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array], Array]:
        previous_time, minimum_generation = carry
        item_time, item_generation = item
        same_root = item_time == previous_time
        next_min = jnp.where(
            same_root,
            jnp.minimum(minimum_generation, item_generation),
            item_generation,
        )
        return (item_time, next_min), next_min

    _, grouped_generations = jax.lax.scan(
        reduce_generation,
        (ordered_times[0], ordered_generations[0]),
        (ordered_times, ordered_generations),
    )
    last_in_group = jnp.concatenate(
        (ordered_times[:-1] != ordered_times[1:], jnp.asarray([True], dtype=jnp.bool_))
    )
    keep = last_in_group & jnp.isfinite(ordered_times)
    compact_times = jnp.where(
        keep, ordered_times, jnp.asarray(jnp.inf, dtype=ordered_times.dtype)
    )
    compact_generations = jnp.where(
        keep, grouped_generations, jnp.asarray(depth, dtype=jnp.int32)
    )
    compact_order = jnp.argsort(compact_times)
    return compact_times[compact_order], compact_generations[compact_order]


def constant_discontinuity_schedule(
    delays: ArrayLike,
    initial_discontinuities: ArrayLike,
    /,
    *,
    depth: int,
    max_discontinuities: int,
) -> tuple[Array, Array]:
    """Return the ordered additive constant-delay schedule and its generations."""
    resolved_depth = nonnegative_integer(depth, "depth")
    max_knots = positive_integer(max_discontinuities, "max_discontinuities")
    lag_values = jnp.asarray(delays)
    sources = jnp.asarray(initial_discontinuities)
    if lag_values.ndim != 1 or sources.ndim != 1:
        raise ValueError("delays and initial_discontinuities must be rank-1 arrays.")
    dtype = jnp.result_type(lag_values, sources, jnp.float64)
    lag_values = lag_values.astype(dtype)
    sources = sources.astype(dtype)
    num_delays = lag_values.size
    num_sources = sources.size
    combinations = comb(resolved_depth + num_delays, num_delays)
    candidate_count = num_sources * combinations
    if candidate_count > max_knots:
        raise ValueError(
            "Delay discontinuity schedule exceeds max_discontinuities; "
            f"requires {candidate_count}, limit is {max_knots}."
        )
    if num_sources == 0:
        return (
            jnp.empty((0,), dtype=dtype),
            jnp.empty((0,), dtype=jnp.int32),
        )
    multi_indices = tuple(
        values
        for values in product(range(resolved_depth + 1), repeat=num_delays)
        if sum(values) <= resolved_depth
    )
    index_matrix = jnp.asarray(multi_indices, dtype=dtype)
    offsets = index_matrix @ lag_values
    candidates = sources[:, None] + offsets[None, :]
    generations = jnp.broadcast_to(
        jnp.sum(jnp.asarray(multi_indices, dtype=jnp.int32), axis=1)[None, :],
        candidates.shape,
    )
    flat_candidates = candidates.reshape((-1,))
    flat_generations = generations.reshape((-1,))
    order = jnp.argsort(flat_candidates)
    return flat_candidates[order], flat_generations[order]


def neutral_discontinuity_times(
    delays: ArrayLike,
    initial_discontinuities: ArrayLike,
    horizon: ArrayLike,
    /,
    *,
    max_discontinuities: int,
) -> Array:
    """Generate the ordered additive closure before a finite solve horizon.

    The output has static capacity ``max_discontinuities`` and is padded with
    ``inf``, keeping the schedule transformable under ``jit`` and ``vmap`` when
    delay values or the horizon are traced.
    """
    max_knots = positive_integer(max_discontinuities, "max_discontinuities")
    raw_delays = jnp.asarray(delays)
    raw_sources = jnp.asarray(initial_discontinuities)
    raw_horizon = jnp.asarray(horizon)
    if raw_delays.ndim != 1 or raw_sources.ndim != 1:
        raise ValueError("delays and initial_discontinuities must be rank-1 arrays.")
    if raw_horizon.ndim != 0:
        raise ValueError("horizon must be a scalar.")
    dtype = jnp.result_type(raw_delays, raw_sources, raw_horizon, jnp.float64)
    lag_values = raw_delays.astype(dtype)
    sources = raw_sources.astype(dtype)
    limit = raw_horizon.astype(dtype)
    if lag_values.size > 0:
        lag_values = eqx.error_if(
            lag_values,
            jnp.any(
                (~jnp.isfinite(lag_values))
                | (lag_values <= jnp.asarray(0.0, dtype=dtype))
            ),
            "Neutral discontinuity delays must be finite and positive.",
        )
    schedule = jnp.full((max_knots,), jnp.inf, dtype=dtype)
    epsilon = jnp.asarray(64.0, dtype=dtype) * jnp.finfo(dtype).eps
    inf_val = jnp.asarray(jnp.inf, dtype=dtype)

    def next_after(previous: Array, known: Array) -> Array:
        tolerance = epsilon * jnp.maximum(
            jnp.asarray(1.0, dtype=dtype), jnp.abs(previous)
        )
        threshold = jnp.where(jnp.isneginf(previous), previous, previous + tolerance)
        if sources.size == 0:
            source_candidate = inf_val
        else:
            source_candidate = jnp.min(jnp.where(sources > threshold, sources, inf_val))
        if lag_values.size == 0:
            descendant_candidate = inf_val
        else:
            target = threshold - lag_values
            indices = jax.vmap(
                lambda value: jnp.searchsorted(known, value, side="right")
            )(target).astype(jnp.int32)
            safe = jnp.minimum(indices, jnp.int32(max_knots - 1))
            descendants = known[safe] + lag_values
            descendants = jnp.where(indices < jnp.int32(max_knots), descendants, inf_val)
            descendant_candidate = jnp.min(descendants)
        return jnp.minimum(source_candidate, descendant_candidate)

    def append(index: Array, known: Array) -> Array:
        previous = jnp.where(
            index == jnp.int32(0), jnp.asarray(-jnp.inf, dtype=dtype), known[index - 1]
        )
        candidate = next_after(previous, known)
        candidate = jnp.where(candidate < limit, candidate, inf_val)
        return known.at[index].set(candidate)

    schedule = jax.lax.fori_loop(0, max_knots, append, schedule)
    next_candidate = next_after(schedule[-1], schedule)
    return eqx.error_if(
        schedule,
        next_candidate < limit,
        "Neutral discontinuity schedule exceeds max_discontinuities before t1.",
    )


@final
class DiscontinuitySchedule(StrictModule, NonTrainableState):
    """Immutable ordered discontinuity knot schedule for deterministic delay steps."""

    times: Array
    generations: Array
    count: Array
    horizon: Array
    capacity: int = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)

    def __init__(
        self,
        times: ArrayLike,
        generations: ArrayLike,
        horizon: ArrayLike,
        /,
        *,
        kind: str = "custom",
    ) -> None:
        raw_times = jnp.asarray(times)
        raw_gens = jnp.asarray(generations, dtype=jnp.int32)
        raw_horizon = jnp.asarray(horizon)
        if raw_times.ndim != 1 or raw_gens.shape != raw_times.shape:
            raise ValueError(
                "DiscontinuitySchedule times and generations must be aligned 1D arrays."
            )
        if raw_horizon.ndim != 0:
            raise ValueError("DiscontinuitySchedule horizon must be scalar.")
        clock_dtype = jnp.result_type(raw_times, raw_horizon, jnp.float64)
        times_arr = raw_times.astype(clock_dtype)
        horizon_arr = raw_horizon.astype(clock_dtype)
        order = jnp.argsort(times_arr)
        ordered_times = times_arr[order]
        ordered_gens = raw_gens[order]
        finite_count = jnp.sum(jnp.isfinite(ordered_times), dtype=jnp.int32)
        capacity = ordered_times.shape[0]
        self.times = ordered_times
        self.generations = ordered_gens
        self.count = finite_count
        self.horizon = horizon_arr
        self.capacity = capacity
        self.schedule_id = canonical_fingerprint(
            {
                "kind": f"delay-discontinuity-schedule:{kind}",
                "capacity": capacity,
                "clock_dtype": str(clock_dtype),
            }
        )

    @classmethod
    def from_constant_delays(
        cls,
        delays: ArrayLike,
        initial_discontinuities: ArrayLike,
        horizon: ArrayLike,
        /,
        *,
        depth: int,
        max_discontinuities: int,
    ) -> DiscontinuitySchedule:
        """Build a finite-depth additive schedule for retarded constant delays."""
        times, generations = constant_discontinuity_schedule(
            delays,
            initial_discontinuities,
            depth=depth,
            max_discontinuities=max_discontinuities,
        )
        horizon_arr = jnp.asarray(horizon, dtype=times.dtype)
        active = jnp.isfinite(times) & (times < horizon_arr)
        filtered_times = jnp.where(active, times, jnp.asarray(jnp.inf, dtype=times.dtype))
        compact_times, compact_gens = _compact_sorted_knots(
            filtered_times, generations, depth
        )
        return cls(compact_times, compact_gens, horizon_arr, kind="constant")

    @classmethod
    def from_neutral_delays(
        cls,
        delays: ArrayLike,
        initial_discontinuities: ArrayLike,
        horizon: ArrayLike,
        /,
        *,
        max_discontinuities: int,
    ) -> DiscontinuitySchedule:
        """Build the full additive horizon closure for neutral constant delays."""
        times = neutral_discontinuity_times(
            delays,
            initial_discontinuities,
            horizon,
            max_discontinuities=max_discontinuities,
        )
        generations = jnp.zeros(times.shape, dtype=jnp.int32)
        return cls(times, generations, horizon, kind="neutral")

    def next_after(
        self,
        time: ArrayLike,
        /,
        *,
        tolerance: ArrayLike | None = None,
    ) -> Array:
        """Return the earliest finite knot strictly after ``time + tolerance``."""
        clock_dtype = self.times.dtype
        query = jnp.asarray(time, dtype=clock_dtype)
        if self.capacity == 0:
            return jnp.asarray(jnp.inf, dtype=clock_dtype)
        tol = (
            jnp.asarray(64.0, dtype=clock_dtype)
            * jnp.finfo(clock_dtype).eps
            * jnp.maximum(jnp.asarray(1.0, dtype=clock_dtype), jnp.abs(query))
            if tolerance is None
            else jnp.asarray(tolerance, dtype=clock_dtype)
        )
        pending = (
            jnp.isfinite(self.times)
            & (self.times > query + tol)
            & (self.times < self.horizon)
        )
        return jnp.min(
            jnp.where(pending, self.times, jnp.asarray(jnp.inf, dtype=clock_dtype))
        )

    def cap_step_end(
        self,
        start: ArrayLike,
        proposed_end: ArrayLike,
        /,
        *,
        tolerance: ArrayLike | None = None,
    ) -> Array:
        """Cap a proposed step endpoint at the next scheduled discontinuity."""
        next_knot = self.next_after(start, tolerance=tolerance)
        return jnp.minimum(jnp.asarray(proposed_end, dtype=self.times.dtype), next_knot)


@final
class DynamicDiscontinuityState(StrictModule, NonTrainableState):
    """Pure-JAX finite-capacity ordered knot queue for state-dependent delays."""

    times: Array
    generations: Array
    landed: Array
    processed: Array
    count: Array
    root_times: Array
    num_roots: Array
    num_restarts: Array
    capacity: int = eqx.field(static=True)


def _resolve_isolation_step(
    delays: tuple[StateDependentDelay, ...], clock_dtype: jnp.dtype, /
) -> Array:
    isolation_steps = []
    for delay in delays:
        if not delay.monotone_argument:
            if delay.root_isolation_step is None:
                raise ValueError(
                    "Nonmonotone delayed arguments require root_isolation_step."
                )
            isolation_steps.append(delay.root_isolation_step.astype(clock_dtype))
    if not isolation_steps:
        return jnp.asarray(jnp.inf, dtype=clock_dtype)
    return jnp.min(jnp.stack(isolation_steps))


@final
class StateDependentDiscontinuityTracker(StrictModule):
    """Certified monotone and sign-isolated nonmonotone discontinuity tracker."""

    delays: tuple[StateDependentDelay, ...]
    constant_delays: Array
    initial_times: Array
    initial_generations: Array
    horizon: Array
    root_rtol: Array
    root_atol: Array
    maximum_isolation_step: Array
    depth: int = eqx.field(static=True)
    capacity: int = eqx.field(static=True)
    initial_count: int = eqx.field(static=True)
    max_root_iterations: int = eqx.field(static=True)
    root_rtol_value: float = eqx.field(static=True)
    root_atol_value: float = eqx.field(static=True)

    def __init__(
        self,
        delays: tuple[StateDependentDelay, ...],
        constant_delays: ArrayLike,
        initial_times: ArrayLike,
        initial_generations: ArrayLike,
        horizon: ArrayLike,
        /,
        *,
        depth: int,
        capacity: int,
        root_rtol: float = 1e-12,
        root_atol: float = 1e-12,
        max_root_iterations: int = 64,
    ) -> None:
        delay_tuple = tuple(delays)
        if not delay_tuple or any(
            not isinstance(item, StateDependentDelay) for item in delay_tuple
        ):
            raise TypeError(
                "A state-dependent tracker requires a non-empty tuple of StateDependentDelay terms."
            )
        resolved_depth = positive_integer(depth, "depth")
        resolved_capacity = positive_integer(capacity, "capacity")
        resolved_iters = positive_integer(max_root_iterations, "max_root_iterations")
        rtol_f = float(root_rtol)
        if rtol_f < 0.0 or not isfinite(rtol_f):
            raise ValueError("root_rtol must be finite and nonnegative.")
        atol_f = positive_finite_float(root_atol, "root_atol")

        init_times = jnp.asarray(initial_times)
        init_gens = jnp.asarray(initial_generations, dtype=jnp.int32)
        const_lags = jnp.asarray(constant_delays)
        if init_times.ndim != 1 or init_gens.shape != init_times.shape:
            raise ValueError("Initial discontinuity times and generations must align.")
        if const_lags.ndim != 1:
            raise ValueError("constant_delays must be a rank-1 array.")
        initial_count = init_times.size
        if initial_count > resolved_capacity:
            raise ValueError(
                "Initial discontinuity schedule exceeds the static root capacity."
            )
        clock_dtype = jnp.result_type(
            init_times, const_lags, jnp.asarray(horizon), jnp.float64
        )
        init_times = init_times.astype(clock_dtype)
        ordered_times, ordered_gens = _compact_sorted_knots(
            init_times, init_gens, resolved_depth
        )
        padding = resolved_capacity - initial_count
        self.delays = delay_tuple
        self.constant_delays = const_lags.astype(clock_dtype)
        self.initial_times = jnp.pad(
            ordered_times,
            (0, padding),
            constant_values=jnp.asarray(jnp.inf, dtype=clock_dtype),
        )
        self.initial_generations = jnp.pad(
            ordered_gens, (0, padding), constant_values=jnp.int32(resolved_depth)
        )
        self.horizon = jnp.asarray(horizon, dtype=clock_dtype)
        self.root_rtol = jnp.asarray(rtol_f, dtype=clock_dtype)
        self.root_atol = jnp.asarray(atol_f, dtype=clock_dtype)
        self.depth = resolved_depth
        self.capacity = resolved_capacity
        self.initial_count = initial_count
        self.max_root_iterations = resolved_iters
        self.root_rtol_value = rtol_f
        self.root_atol_value = atol_f
        self.maximum_isolation_step = _resolve_isolation_step(delay_tuple, clock_dtype)

    def _monotone_mask(self) -> Array:
        return jnp.asarray(
            tuple(delay.monotone_argument for delay in self.delays), dtype=jnp.bool_
        )[None, :]

    def _time_tolerance(self, time: Array, /) -> Array:
        return self.root_atol + self.root_rtol * jnp.abs(time)

    def initial_state(
        self,
        time: ArrayLike,
        value: ArrayLike,
        args: Any = None,
        /,
    ) -> DynamicDiscontinuityState:
        clock_time = jnp.asarray(time, dtype=self.initial_times.dtype)
        state_val = jnp.asarray(value)
        tolerance = self._time_tolerance(clock_time)
        finite_count = jnp.sum(jnp.isfinite(self.initial_times), dtype=jnp.int32)
        active = jnp.arange(self.capacity, dtype=jnp.int32) < finite_count
        landed = active & (self.initial_times <= clock_time + tolerance)
        state = DynamicDiscontinuityState(
            times=self.initial_times,
            generations=self.initial_generations,
            landed=landed,
            processed=jnp.zeros((self.capacity, len(self.delays)), dtype=jnp.bool_),
            count=finite_count,
            root_times=jnp.full((self.capacity,), jnp.inf, dtype=clock_time.dtype),
            num_roots=jnp.asarray(0, dtype=jnp.int32),
            num_restarts=jnp.asarray(0, dtype=jnp.int32),
            capacity=self.capacity,
        )
        for index in range(self.initial_count):
            source_time = self.initial_times[index]
            source_gen = self.initial_generations[index]
            state = jax.lax.cond(
                landed[index] & jnp.isfinite(source_time),
                lambda current, s_t=source_time, s_g=source_gen: (
                    self._append_constant_children(current, s_t, s_g)
                ),
                lambda current: current,
                state,
            )
        _, roots, root_active = self._evaluate_predicates(
            state, clock_time, state_val, args
        )
        already_propagated = (
            root_active
            & self._monotone_mask()
            & (roots >= -self._time_tolerance(clock_time))
        )
        return eqx.tree_at(
            lambda item: item.processed,
            state,
            state.processed | already_propagated,
        )

    def _evaluate_predicates(
        self,
        state: DynamicDiscontinuityState,
        time: Array,
        value: Array,
        args: Any,
        /,
    ) -> tuple[Array, Array, Array]:
        delayed_args = jnp.stack(
            tuple(
                time - delay.value(time, value, args).astype(time.dtype)
                for delay in self.delays
            )
        )
        predicates = delayed_args[None, :] - state.times[:, None]
        active_sources = jnp.arange(self.capacity, dtype=jnp.int32) < state.count
        active = (
            active_sources[:, None]
            & (state.generations[:, None] < jnp.int32(self.depth))
            & (~state.processed | ~self._monotone_mask())
        )
        return delayed_args, predicates, active

    def next_pending(
        self,
        state: DynamicDiscontinuityState,
        start: ArrayLike,
        /,
    ) -> Array:
        """Return the earliest pending discontinuity knot strictly after ``start``."""
        start_arr = jnp.asarray(start, dtype=state.times.dtype)
        active = jnp.arange(self.capacity, dtype=jnp.int32) < state.count
        tolerance = self._time_tolerance(start_arr)
        pending = active & (~state.landed) & (state.times > start_arr + tolerance)
        return jnp.min(
            jnp.where(pending, state.times, jnp.asarray(jnp.inf, dtype=state.times.dtype))
        )

    def cap_next(
        self,
        state: DynamicDiscontinuityState,
        start: ArrayLike,
        proposed_end: ArrayLike,
        /,
    ) -> Array:
        """Cap a proposed step endpoint by pending knots and isolation step."""
        start_arr = jnp.asarray(start, dtype=state.times.dtype)
        proposed_arr = jnp.asarray(proposed_end, dtype=state.times.dtype)
        pending = jax.lax.stop_gradient(self.next_pending(state, start_arr))
        isolation_end = jax.lax.stop_gradient(start_arr + self.maximum_isolation_step)
        return jax.lax.stop_gradient(
            jnp.minimum(jnp.minimum(proposed_arr, pending), isolation_end)
        )

    def _sort(self, state: DynamicDiscontinuityState, /) -> DynamicDiscontinuityState:
        order = jnp.argsort(state.times)
        return eqx.tree_at(
            lambda item: (
                item.times,
                item.generations,
                item.landed,
                item.processed,
            ),
            state,
            (
                state.times[order],
                state.generations[order],
                state.landed[order],
                state.processed[order],
            ),
        )

    def _insert_source(
        self,
        state: DynamicDiscontinuityState,
        time: Array,
        generation: Array,
        landed: Array,
        /,
        *,
        check_capacity: Array | None = None,
    ) -> tuple[DynamicDiscontinuityState, Array]:
        indices = jnp.arange(self.capacity, dtype=jnp.int32)
        active = indices < state.count
        tolerance = self._time_tolerance(time)
        matches = active & (jnp.abs(state.times - time) <= tolerance)
        exists = jnp.any(matches)
        existing_index = jnp.argmax(matches).astype(jnp.int32)
        enforce = (
            jnp.asarray(True, dtype=jnp.bool_)
            if check_capacity is None
            else check_capacity
        )
        checked_time = eqx.error_if(
            time,
            enforce & (~exists) & (state.count >= jnp.int32(self.capacity)),
            "Dynamic delay discontinuity roots exceed max_discontinuities.",
        )
        insert_index = jnp.minimum(state.count, jnp.int32(self.capacity - 1))
        index = jnp.where(exists, existing_index, insert_index)
        new_generation = jnp.where(
            exists, jnp.minimum(state.generations[index], generation), generation
        )
        new_landed = jnp.where(exists, state.landed[index] | landed, landed)
        times = state.times.at[index].set(
            jnp.where(exists, state.times[index], checked_time)
        )
        generations = state.generations.at[index].set(new_generation)
        landed_values = state.landed.at[index].set(new_landed)
        processed = state.processed.at[index].set(
            jnp.where(
                exists,
                state.processed[index],
                jnp.zeros((len(self.delays),), dtype=jnp.bool_),
            )
        )
        count = state.count + (~exists).astype(jnp.int32)
        updated = eqx.tree_at(
            lambda item: (
                item.times,
                item.generations,
                item.landed,
                item.processed,
                item.count,
            ),
            state,
            (times, generations, landed_values, processed, count),
        )
        return self._sort(updated), ~exists

    def _append_constant_children(
        self,
        state: DynamicDiscontinuityState,
        time: Array,
        generation: Array,
        /,
        *,
        check_capacity: Array | None = None,
    ) -> DynamicDiscontinuityState:
        child_generation = generation + jnp.int32(1)
        enforce = (
            jnp.asarray(True, dtype=jnp.bool_)
            if check_capacity is None
            else check_capacity
        )
        for idx in range(self.constant_delays.shape[0]):
            child_time = time + self.constant_delays[idx]
            should_add = (
                enforce
                & (child_generation <= jnp.int32(self.depth))
                & jnp.isfinite(child_time)
                & (child_time < self.horizon)
            )

            def add_child(
                current: DynamicDiscontinuityState,
                ct: Array = child_time,
                flag: Array = should_add,
            ) -> DynamicDiscontinuityState:
                return self._insert_source(
                    current,
                    ct,
                    child_generation,
                    jnp.asarray(False, dtype=jnp.bool_),
                    check_capacity=flag,
                )[0]

            state = jax.lax.cond(
                should_add,
                add_child,
                lambda current: current,
                state,
            )
        return state

    def mark_pending_landed(
        self,
        state: DynamicDiscontinuityState,
        time: ArrayLike,
        /,
    ) -> tuple[DynamicDiscontinuityState, Array]:
        """Mark pending knots reached at ``time`` as landed and propagate constant children."""
        clock_time = jnp.asarray(time, dtype=state.times.dtype)
        active = jnp.arange(self.capacity, dtype=jnp.int32) < state.count
        tolerance = self._time_tolerance(clock_time)
        matches = (
            active & (~state.landed) & (jnp.abs(state.times - clock_time) <= tolerance)
        )
        landed_any = jnp.any(matches)
        generation = jnp.min(
            jnp.where(
                matches, state.generations, jnp.asarray(self.depth, dtype=jnp.int32)
            )
        )
        state = eqx.tree_at(lambda item: item.landed, state, state.landed | matches)
        state = jax.lax.cond(
            landed_any,
            lambda current: self._append_constant_children(
                current, clock_time, generation
            ),
            lambda current: current,
            state,
        )
        return state, landed_any

    def _crossings(
        self,
        low_values: Array,
        high_values: Array,
        active: Array,
        /,
    ) -> Array:
        zero = jnp.asarray(0.0, dtype=low_values.dtype)
        forward = (low_values < zero) & (high_values >= zero)
        reverse = (low_values > zero) & (high_values <= zero)
        return active & jnp.where(self._monotone_mask(), forward, forward | reverse)

    def insert_root(
        self,
        state: DynamicDiscontinuityState,
        root_time: Array,
        generation: Array,
        triggered_mask: Array,
        /,
        *,
        check_capacity: Array | None = None,
    ) -> DynamicDiscontinuityState:
        """Record a localized root ``t*`` and propagate its constant-lag children."""
        enforce = (
            jnp.asarray(True, dtype=jnp.bool_)
            if check_capacity is None
            else check_capacity
        )
        processed = state.processed | (triggered_mask & self._monotone_mask())
        checked_time = eqx.error_if(
            root_time,
            enforce & (state.num_roots >= jnp.int32(self.capacity)),
            "Dynamic delay discontinuity roots exceed max_discontinuities.",
        )
        safe_slot = jnp.minimum(state.num_roots, jnp.int32(self.capacity - 1))
        root_times = state.root_times.at[safe_slot].set(checked_time)
        state = eqx.tree_at(
            lambda item: (
                item.processed,
                item.root_times,
                item.num_roots,
                item.num_restarts,
            ),
            state,
            (
                processed,
                root_times,
                state.num_roots + jnp.int32(1),
                state.num_restarts + jnp.int32(1),
            ),
        )
        state, _ = self._insert_source(
            state,
            checked_time,
            generation,
            jnp.asarray(True, dtype=jnp.bool_),
            check_capacity=enforce,
        )
        return self._append_constant_children(
            state, checked_time, generation, check_capacity=enforce
        )

    def localize(
        self,
        state: DynamicDiscontinuityState,
        local_interp: AbstractLocalInterpolation,
        args: Any = None,
        /,
        *,
        method: AbstractScalarRootMethod | None = None,
        termination: NonlinearTermination | None = None,
        minimum_separation: ArrayLike | None = None,
    ) -> tuple[Array, Array, DynamicDiscontinuityState]:
        """Localize the earliest state-dependent crossing directly on ``local_interp``."""
        return localize_state_dependent_discontinuity(
            self,
            state,
            local_interp,
            args,
            method=method,
            termination=termination,
            minimum_separation=minimum_separation,
        )


def _default_discontinuity_termination(
    tracker: StateDependentDiscontinuityTracker, /
) -> NonlinearTermination:
    res_atol = min(1e-12, tracker.root_atol_value)
    res_rtol = min(1e-12, tracker.root_rtol_value)
    step_atol = min(1e-13, tracker.root_atol_value)
    step_rtol = min(1e-13, tracker.root_rtol_value)
    return NonlinearTermination(
        absolute_residual=res_atol,
        relative_residual=res_rtol,
        absolute_step=step_atol,
        relative_step=step_rtol,
        maximum_steps=max(tracker.max_root_iterations, 64),
    )


def _localize_one_delay(
    delay: StateDependentDelay,
    cross_col: Array,
    arg_left: Array,
    arg_right: Array,
    knot_times: Array,
    t0: Array,
    t_left: Array,
    t1: Array,
    local_interp: AbstractLocalInterpolation,
    args: Any,
    method: AbstractScalarRootMethod,
    termination: NonlinearTermination,
    /,
) -> tuple[Array, Array, Array]:
    """Localize the earliest crossing knot for one state-dependent delay on ``[t_left, t1]``."""
    clock_dtype = knot_times.dtype
    capacity = knot_times.shape[0]
    has_crossing = jnp.any(cross_col)
    first_idx = jnp.argmax(cross_col).astype(jnp.int32)
    last_idx = jnp.int32(capacity - 1) - jnp.argmax(cross_col[::-1]).astype(jnp.int32)
    knot_idx = jnp.where(arg_left <= arg_right, first_idx, last_idx)
    xi_raw = knot_times[knot_idx]
    xi_safe = jnp.where(jnp.isfinite(xi_raw), xi_raw, t0)

    safe_lo = jnp.where(has_crossing, t_left, t0)
    fallback_hi = jnp.where(t1 > t0, t1, t0 + jnp.asarray(1.0, dtype=clock_dtype))
    safe_hi = jnp.where(has_crossing, t1, fallback_hi)

    def residual(t_val: Array, _unused: Any) -> Array:
        t_q = jnp.clip(t_val.astype(clock_dtype), t0, t1)
        y_q = _require_array_state(local_interp.evaluate(t_q, left=True))
        real_val = (t_q - delay.value(t_q, y_q, args).astype(clock_dtype)) - xi_safe
        dummy_val = t_val.astype(clock_dtype) - jnp.asarray(0.5, dtype=clock_dtype) * (
            safe_lo + safe_hi
        )
        return jnp.where(has_crossing, real_val, dummy_val)

    def run_root(_: None) -> tuple[Array, Array]:
        problem = ScalarRootProblem(
            residual,
            bracket=(safe_lo, safe_hi),
            problem_id=f"delay-discontinuity:{delay.name}",
        )
        res = scalar_root(problem, method=method, termination=termination)
        ok = res.successful | (
            (res.status == jnp.int32(NonlinearStatus.RESIDUAL_STAGNATION))
            & res.bracket_valid
        )
        root_val = eqx.error_if(
            res.root.astype(clock_dtype),
            has_crossing & (~ok),
            "State-dependent discontinuity root localization failed to converge.",
        )
        return root_val, jnp.asarray(True, dtype=jnp.bool_)

    def skip_root(_: None) -> tuple[Array, Array]:
        return jnp.asarray(jnp.inf, dtype=clock_dtype), jnp.asarray(
            False, dtype=jnp.bool_
        )

    root_time, crossed = jax.lax.cond(has_crossing, run_root, skip_root, None)
    return crossed, root_time, knot_idx


def _simultaneous_trigger_mask(
    crossings: Array,
    knot_times: Array,
    candidate_crossed: Array,
    candidate_times: Array,
    candidate_knots: Array,
    winner_delay: Array,
    earliest_time: Array,
    tolerance: Array,
    /,
) -> Array:
    """Identify all ``(knot, delay)`` pairs crossing simultaneously at ``earliest_time``."""
    capacity, num_delays = crossings.shape
    row_indices = jnp.arange(capacity, dtype=jnp.int32)
    columns = []
    for j in range(num_delays):
        delay_wins = candidate_crossed[j] & (
            (winner_delay == jnp.int32(j))
            | (jnp.abs(candidate_times[j] - earliest_time) <= tolerance)
        )
        target_xi = knot_times[candidate_knots[j]]
        same_knot = (row_indices == candidate_knots[j]) | (
            jnp.isfinite(knot_times) & (jnp.abs(knot_times - target_xi) <= tolerance)
        )
        columns.append(delay_wins & crossings[:, j] & same_knot)
    return jnp.stack(columns, axis=1)


def _validate_localization_inputs(
    tracker: StateDependentDiscontinuityTracker,
    state: DynamicDiscontinuityState,
    local_interp: AbstractLocalInterpolation,
    method: AbstractScalarRootMethod | None,
    termination: NonlinearTermination | None,
    /,
) -> tuple[AbstractScalarRootMethod, NonlinearTermination]:
    if not isinstance(tracker, StateDependentDiscontinuityTracker):
        raise TypeError("tracker must be a StateDependentDiscontinuityTracker.")
    if not isinstance(state, DynamicDiscontinuityState):
        raise TypeError("state must be a DynamicDiscontinuityState.")
    if not isinstance(local_interp, AbstractLocalInterpolation):
        raise TypeError("local_interp must be an AbstractLocalInterpolation.")
    resolved_method = TOMS748() if method is None else method
    if not isinstance(resolved_method, AbstractScalarRootMethod):
        raise TypeError("method must be an AbstractScalarRootMethod or None.")
    resolved_term = (
        _default_discontinuity_termination(tracker)
        if termination is None
        else termination
    )
    if not isinstance(resolved_term, NonlinearTermination):
        raise TypeError("termination must be a NonlinearTermination or None.")
    return resolved_method, resolved_term


def localize_state_dependent_discontinuity(
    tracker: StateDependentDiscontinuityTracker,
    state: DynamicDiscontinuityState,
    local_interp: AbstractLocalInterpolation,
    args: Any = None,
    /,
    *,
    method: AbstractScalarRootMethod | None = None,
    termination: NonlinearTermination | None = None,
    minimum_separation: ArrayLike | None = None,
) -> tuple[Array, Array, DynamicDiscontinuityState]:
    """Localize the earliest state-dependent discontinuity on ``local_interp``."""
    resolved_method, resolved_term = _validate_localization_inputs(
        tracker, state, local_interp, method, termination
    )

    clock_dtype = state.times.dtype
    t0 = local_interp.t0.astype(clock_dtype)
    t1 = local_interp.t1.astype(clock_dtype)
    sep = (
        tracker._time_tolerance(t0)
        if minimum_separation is None
        else jnp.asarray(minimum_separation, dtype=clock_dtype)
    )
    sep = eqx.error_if(
        sep,
        (~jnp.isfinite(sep)) | (sep < jnp.asarray(0.0, dtype=clock_dtype)),
        "minimum_separation must be finite and nonnegative.",
    )
    t_sep = t0 + sep
    has_span = t1 > t_sep
    t_left = jnp.where(has_span, t_sep, t0)

    y_left = _require_array_state(local_interp.evaluate(t_left, left=False))
    y_right = _require_array_state(local_interp.evaluate(t1, left=True))
    args_left, g_left, active_left = tracker._evaluate_predicates(
        state, t_left, y_left, args
    )
    args_right, g_right, active_right = tracker._evaluate_predicates(
        state, t1, y_right, args
    )
    crossings = tracker._crossings(g_left, g_right, active_left & active_right & has_span)

    crossed_list: list[Array] = []
    time_list: list[Array] = []
    knot_list: list[Array] = []
    for j, delay in enumerate(tracker.delays):
        crossed_j, root_j, knot_j = _localize_one_delay(
            delay,
            crossings[:, j],
            args_left[j],
            args_right[j],
            state.times,
            t0,
            t_left,
            t1,
            local_interp,
            args,
            resolved_method,
            resolved_term,
        )
        crossed_list.append(crossed_j)
        time_list.append(root_j)
        knot_list.append(knot_j)

    candidate_crossed = jnp.stack(crossed_list)
    candidate_times = jnp.stack(time_list)
    candidate_knots = jnp.stack(knot_list)
    effective_times = jnp.where(
        candidate_crossed,
        candidate_times,
        jnp.asarray(jnp.inf, dtype=clock_dtype),
    )
    crossed_any = jnp.any(candidate_crossed)
    winner_delay = jnp.argmin(effective_times).astype(jnp.int32)
    earliest_time = effective_times[winner_delay]
    root_time = jnp.where(crossed_any, earliest_time, t1)

    triggered = _simultaneous_trigger_mask(
        crossings,
        state.times,
        candidate_crossed,
        candidate_times,
        candidate_knots,
        winner_delay,
        earliest_time,
        tracker._time_tolerance(root_time),
    )
    parent_gens = jnp.broadcast_to(state.generations[:, None], triggered.shape)
    child_generation = jnp.min(
        jnp.where(triggered, parent_gens, jnp.asarray(tracker.depth, dtype=jnp.int32))
    ) + jnp.int32(1)
    next_state = jax.lax.cond(
        crossed_any,
        lambda current: tracker.insert_root(
            current,
            root_time,
            child_generation,
            triggered,
            check_capacity=crossed_any,
        ),
        lambda current: current,
        state,
    )
    return crossed_any, root_time, next_state


__all__ = [
    "DiscontinuitySchedule",
    "DynamicDiscontinuityState",
    "StateDependentDiscontinuityTracker",
    "constant_discontinuity_schedule",
    "localize_state_dependent_discontinuity",
    "neutral_discontinuity_times",
]
