#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Device-side segmented rolling-history delay execution (JIT/vmap/grad compatible)."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax._strict import StrictModule
from phydrax._validation import positive_integer
from phydrax.linalg import AbstractRealCoordinateMap
from phydrax.stochastic import WienerRealization

from ._delay import DelayDifferentialProblem, NeutralDelayProblem
from ._delay_adjoint import (
    CheckpointedDelayAdjoint,
    delay_adjoint_route,
    delay_differentiation_evidence,
    DelayAdjointPolicy,
    SegmentedDelayAdjoint,
)
from ._delay_capabilities import BacksolveDelayAdjoint
from ._delay_discontinuity import DynamicDiscontinuityState
from ._delay_history import (
    _validated_dense_delay_query,
    DelayHistoryView,
    DenseDelayHistory,
    RollingDelayHistory,
    StochasticDelayInterpolationContext,
    StochasticDelayInterpolationMode,
)
from ._delay_plan import DelayExecutionPlan, fixed_delay_history_capacity
from ._delay_solver import (
    _build_discontinuity_stats,
    _build_dynamic_tracker,
    _build_rolling_stats,
    _config_history_cls,
    _config_history_spec,
    _CoordinateDelayInterpolation,
    _delay_solver_provenance,
    _delay_step_body,
    _DelayCorePrep,
    _DelayLoopBuffers,
    _DelayLoopConfig,
    _DelayLoopState,
    _distributed_metadata,
    _functional_metadata,
    _initialize_delay_loop,
    _normalize_delay_event,
    _prepare_delay_core,
    _prepare_discontinuity_data,
    _prepare_single_path_stochastic,
    _resolve_delay_controller,
    _resolve_history_capacity,
    _SaveWriterMode,
    _schedule_from_knots,
    _throw_if_failed,
    _valid_values,
    _validate_stochastic_realization,
)
from ._differential_solve import NativeEventInput
from ._geometric import AbstractGeometricSolver
from ._memory import MemoryEquationSolution
from ._save_schedule import validate_save_times
from ._segmented_execution import (
    FixedCapacitySegmentEvidence,
    FixedCapacitySegmentPolicy,
    FixedCapacitySegmentStep,
    run_fixed_capacity_segments,
)
from ._state_packing import ComplexStatePolicy
from ._temporal_adjoint import (
    OnlineBinomialAdjoint,
    run_forward_mode_loop,
    run_online_binomial_loop,
)
from ._temporal_controllers import AbstractDifferentialStepController
from ._temporal_solvers import AbstractTemporalSolver
from ._temporal_status import is_temporal_okay, temporal_status_array, TemporalStatus


class SegmentedDelayResult(IntEnum):
    """Terminal status codes for native segmented delay solves (aligned with ``TemporalStatus``)."""

    successful = int(TemporalStatus.SUCCESS)
    event_occurred = int(TemporalStatus.EVENT_OCCURRED)
    segment_limit_reached = int(TemporalStatus.SEGMENT_LIMIT_REACHED)
    event_capacity_exhausted = int(TemporalStatus.EVENT_CAPACITY_EXCEEDED)
    history_capacity_exhausted = int(TemporalStatus.HISTORY_OVERFLOW)
    solver_failure = int(TemporalStatus.NONFINITE_STATE)


@final
class DelaySegmentArchive(StrictModule):
    """Device-side dense archive covering one segmented delay execution."""

    history: DelayHistoryView
    start_time: Array
    end_time: Array

    def _validate_queries(self, query_times: ArrayLike, left: bool, /) -> Array:
        return _validated_dense_delay_query(
            query_times,
            left,
            self.start_time,
            self.end_time,
            message="Dense query times lie outside the archived delay interval.",
        )

    @eqx.filter_jit
    def evaluate(self, query_times: ArrayLike, /, *, left: bool = True) -> Array:
        return self.history.values(self._validate_queries(query_times, left), left=left)

    @eqx.filter_jit
    def derivative(self, query_times: ArrayLike, /, *, left: bool = True) -> Array:
        return self.history.derivatives(
            self._validate_queries(query_times, left), left=left
        )


@final
class DelaySegmentContinuation(StrictModule):
    """Device-resident resumable carry for segmented rolling-history delay solves."""

    time: Array
    t_next: Array
    state: Array
    transformed_state: Array | None
    solver_state: Any
    controller_state: Any
    history: RollingDelayHistory
    made_jump: Array
    realization: WienerRealization | None
    stats: dict[str, Array]
    event_state: Any
    last_event_time: Array
    num_events: Array
    discontinuity_tracker: DynamicDiscontinuityState | None
    target_discontinuity: Array
    resumable: Array
    problem_id: str = eqx.field(static=True)
    coordinate_id: str | None = eqx.field(static=True)
    solver_name: str = eqx.field(static=True)
    controller_mode: str = eqx.field(static=True)

    @property
    def active_history(self) -> RollingDelayHistory:
        """Live circular history window carried across segment boundaries."""
        return self.history


def _resolve_segment_bounds(
    segment_policy: FixedCapacitySegmentPolicy | None,
    adjoint: DelayAdjointPolicy,
    max_segments: int | None,
    max_steps_per_segment: int,
    /,
) -> tuple[int | None, int, FixedCapacitySegmentPolicy | None]:
    steps_per_seg = positive_integer(max_steps_per_segment, "max_steps_per_segment")
    resolved_segments = (
        None if max_segments is None else positive_integer(max_segments, "max_segments")
    )
    if segment_policy is not None:
        if not isinstance(segment_policy, FixedCapacitySegmentPolicy):
            raise TypeError("segment_policy must be FixedCapacitySegmentPolicy or None.")
        if (
            resolved_segments is not None
            and resolved_segments != segment_policy.maximum_segments
        ):
            raise ValueError("max_segments must match segment_policy.maximum_segments.")
        resolved_segments = segment_policy.maximum_segments
        steps_per_seg = segment_policy.maximum_steps_per_segment
    if isinstance(adjoint, SegmentedDelayAdjoint) and adjoint.max_segments is not None:
        if resolved_segments is None:
            resolved_segments = adjoint.max_segments
        elif resolved_segments != adjoint.max_segments:
            raise ValueError(
                "max_segments must match SegmentedDelayAdjoint.max_segments."
            )
    return resolved_segments, steps_per_seg, segment_policy


def _run_inner_segment(
    config: _DelayLoopConfig,
    state: _DelayLoopState,
    buffers: _DelayLoopBuffers,
    adjoint: DelayAdjointPolicy,
    max_steps_per_segment: int,
    /,
    *,
    event_limit: Array | None = None,
) -> FixedCapacitySegmentStep[tuple[_DelayLoopState, _DelayLoopBuffers]]:
    def cond_fun(st: _DelayLoopState) -> Array:
        return ~st.done

    route = delay_adjoint_route(adjoint)
    writer: _SaveWriterMode = (
        "custom_vjp" if route in ("segmented", "online-binomial") else "while"
    )

    def step_fun(
        st: _DelayLoopState, buf: _DelayLoopBuffers, active: Array
    ) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
        ns, nb, _, _, _, _ = _delay_step_body(
            config, st, buf, active, save_writer=writer, event_limit=event_limit
        )
        return ns, nb

    if route == "segmented" and isinstance(adjoint, SegmentedDelayAdjoint):
        next_s, next_b = adjoint.run_segment_loop(
            cond_fun, step_fun, state, buffers, max_steps=max_steps_per_segment
        )
    elif route == "online-binomial" and isinstance(
        adjoint, (CheckpointedDelayAdjoint, OnlineBinomialAdjoint)
    ):
        next_s, next_b = run_online_binomial_loop(
            cond_fun,
            step_fun,
            state,
            buffers,
            max_steps=max_steps_per_segment,
            checkpoints=adjoint.checkpoints,
            budget_strategy=adjoint.budget_strategy,
        )
    else:
        next_s, next_b = run_forward_mode_loop(
            cond_fun, step_fun, state, buffers, max_steps=max_steps_per_segment
        )
    return FixedCapacitySegmentStep(
        (next_s, next_b),
        state.t_prev,
        next_s.t_prev,
        next_s.num_steps - state.num_steps,
        next_s.num_events - state.num_events,
        next_s.done,
        next_s.status,
    )


def _run_checkpointed_segment_scan(
    policy: FixedCapacitySegmentPolicy,
    adjoint: SegmentedDelayAdjoint,
    init_carry: tuple[_DelayLoopState, _DelayLoopBuffers],
    config: _DelayLoopConfig,
    event_limit: Array | None,
    /,
) -> tuple[tuple[_DelayLoopState, _DelayLoopBuffers], FixedCapacitySegmentEvidence]:
    n = policy.maximum_segments
    clock_dtype = init_carry[0].t_prev.dtype
    dyn_init, static_carry = eqx.partition(init_carry, eqx.is_array)
    init_scan = (
        dyn_init,
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.int32(0),
        jnp.int32(0),
        jnp.int32(0),
        jnp.zeros((n,), dtype=clock_dtype),
        jnp.zeros((n,), dtype=clock_dtype),
        jnp.zeros((n,), dtype=jnp.int32),
        jnp.zeros((n,), dtype=jnp.int32),
        jnp.zeros((n,), dtype=jnp.bool_),
        jnp.asarray(False, dtype=jnp.bool_),
    )

    def scan_body(
        loop_state: tuple[Any, ...], idx: Array
    ) -> tuple[tuple[Any, ...], None]:
        (
            dyn_carry,
            terminal,
            status,
            count,
            total_events,
            starts,
            ends,
            steps,
            events,
            active,
            failed,
        ) = loop_state

        def _advance(_: None) -> tuple[Any, ...]:
            full_carry = eqx.combine(dyn_carry, static_carry)
            step = _run_inner_segment(
                config,
                full_carry[0],
                full_carry[1],
                adjoint,
                policy.maximum_steps_per_segment,
                event_limit=event_limit,
            )
            next_dyn, _ = eqx.partition(step.carry, eqx.is_array)
            next_ev = total_events + step.event_count
            valid = (
                (step.step_count >= jnp.int32(0))
                & (step.step_count <= jnp.int32(policy.maximum_steps_per_segment))
                & (step.event_count >= jnp.int32(0))
                & (next_ev <= jnp.int32(policy.maximum_events))
                & jnp.isfinite(step.segment_start)
                & jnp.isfinite(step.segment_end)
                & (step.segment_end >= step.segment_start)
            )
            return (
                next_dyn,
                step.terminal & valid,
                jnp.where(valid, step.status, jnp.int32(policy.failure)),
                count + jnp.int32(1),
                jnp.where(valid, next_ev, total_events),
                starts.at[idx].set(step.segment_start.astype(clock_dtype)),
                ends.at[idx].set(step.segment_end.astype(clock_dtype)),
                steps.at[idx].set(step.step_count),
                events.at[idx].set(step.event_count),
                active.at[idx].set(True),
                failed | (~valid),
            )

        out = jax.lax.cond(terminal | failed, lambda _: loop_state, _advance, None)
        return out, None

    final_scan, _ = adjoint.run_segment_scan(
        scan_body, init_scan, jnp.arange(n, dtype=jnp.int32), length=n
    )
    (
        final_dyn,
        terminal,
        status,
        count,
        _,
        starts,
        ends,
        steps,
        events,
        active,
        failed,
    ) = final_scan
    cap_exceeded = failed | (~terminal)
    evidence = FixedCapacitySegmentEvidence(
        segment_starts=starts,
        segment_ends=ends,
        step_counts=steps,
        event_counts=events,
        active=active,
        segment_count=count,
        terminal_status=jnp.where(cap_exceeded, jnp.int32(policy.failure), status),
        capacity_exceeded=cap_exceeded,
        policy_id=policy.policy_id,
    )
    return eqx.combine(final_dyn, static_carry), evidence


def _restore_continuation_state(
    continuation: DelaySegmentContinuation,
    init_state: _DelayLoopState,
    init_buffers: _DelayLoopBuffers,
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    solver: AbstractTemporalSolver,
    controller_mode: str,
    coordinate_id: str | None,
    save_ts: Array,
    /,
) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
    if continuation.problem_id != problem.problem_id:
        raise ValueError(
            "DelaySegmentContinuation problem_id does not match the problem."
        )
    if continuation.coordinate_id != coordinate_id:
        raise ValueError("DelaySegmentContinuation coordinate_id does not match.")
    if continuation.solver_name != type(solver).__name__:
        raise ValueError("DelaySegmentContinuation solver_name does not match.")
    if continuation.controller_mode != controller_mode:
        raise ValueError("DelaySegmentContinuation controller_mode does not match.")
    if not isinstance(continuation.resumable, jax_core.Tracer) and not bool(
        continuation.resumable
    ):
        raise ValueError("DelaySegmentContinuation is terminal and cannot be resumed.")
    checked_time = eqx.error_if(
        continuation.time,
        ~continuation.resumable,
        "DelaySegmentContinuation is terminal and cannot be resumed.",
    )
    at_start = save_ts[0] == checked_time
    init_save_ts = jnp.full((save_ts.shape[0],), jnp.nan, dtype=save_ts.dtype)
    init_save_ys = jnp.full(
        (save_ts.shape[0],) + continuation.state.shape,
        jnp.nan,
        dtype=continuation.state.dtype,
    )
    init_save_ts = jnp.where(at_start, init_save_ts.at[0].set(checked_time), init_save_ts)
    init_save_ys = jnp.where(
        at_start, init_save_ys.at[0].set(continuation.state), init_save_ys
    )
    resumed_state = _DelayLoopState(
        t_prev=checked_time,
        t_next=continuation.t_next,
        y=continuation.state,
        z=continuation.transformed_state,
        exp_moments=init_state.exp_moments,
        solver_state=continuation.solver_state,
        controller_state=continuation.controller_state,
        history=continuation.history,
        dynamic_discontinuities=continuation.discontinuity_tracker,
        target_discontinuity=continuation.target_discontinuity,
        made_jump=continuation.made_jump,
        status=temporal_status_array(TemporalStatus.SUCCESS),
        done=(checked_time >= problem.t1),
        num_steps=continuation.stats["num_steps"],
        num_accepted=continuation.stats["num_accepted_steps"],
        num_rejected=continuation.stats["num_rejected_steps"],
        num_nl=init_state.num_nl,
        num_lin=init_state.num_lin,
        num_events=continuation.num_events,
        save_index=jnp.where(at_start, jnp.int32(1), jnp.int32(0)),
        last_event_time=continuation.last_event_time,
        event_mask=continuation.event_state,
        event_terminal=jnp.asarray(False, dtype=jnp.bool_),
        event_cap_exceeded=jnp.asarray(False, dtype=jnp.bool_),
        jump_index=jnp.int32(0),
        trunc_valid=jnp.asarray(True, dtype=jnp.bool_),
        history_violation=jnp.asarray(False, dtype=jnp.bool_),
    )
    resumed_buffers = eqx.tree_at(
        lambda b: (b.save_ts_out, b.save_ys), init_buffers, (init_save_ts, init_save_ys)
    )
    return resumed_state, resumed_buffers


def _classify_segmented_status(state: _DelayLoopState, /) -> Array:
    st = state.status
    failure = jnp.where(
        st == jnp.int32(TemporalStatus.EVENT_CAPACITY_EXCEEDED),
        jnp.int32(SegmentedDelayResult.event_capacity_exhausted),
        jnp.int32(SegmentedDelayResult.solver_failure),
    )
    return jnp.where(
        st == jnp.int32(TemporalStatus.HISTORY_OVERFLOW),
        jnp.int32(SegmentedDelayResult.history_capacity_exhausted),
        jnp.where(
            st == jnp.int32(TemporalStatus.EVENT_OCCURRED),
            jnp.int32(SegmentedDelayResult.event_occurred),
            jnp.where(
                (~state.done) & is_temporal_okay(st),
                jnp.int32(SegmentedDelayResult.segment_limit_reached),
                jnp.where(
                    state.done & (st == jnp.int32(TemporalStatus.SUCCESS)),
                    jnp.int32(SegmentedDelayResult.successful),
                    failure,
                ),
            ),
        ),
    )


def _execute_segments(
    config: _DelayLoopConfig,
    init_state: _DelayLoopState,
    init_buffers: _DelayLoopBuffers,
    adjoint: DelayAdjointPolicy,
    resolved_segments: int | None,
    steps_per_seg: int,
    segment_policy: FixedCapacitySegmentPolicy | None,
    max_events: int,
    prior_segments: Array,
    /,
) -> tuple[
    _DelayLoopState, _DelayLoopBuffers, Array, FixedCapacitySegmentEvidence | None
]:
    dyn_init, static_carry = eqx.partition((init_state, init_buffers), eqx.is_array)
    if resolved_segments is not None:
        policy = (
            segment_policy
            if segment_policy is not None
            else FixedCapacitySegmentPolicy(
                resolved_segments,
                steps_per_seg,
                max_events,
                failure=int(TemporalStatus.SEGMENT_LIMIT_REACHED),
            )
        )
        # The loop counts lifetime events; the segment policy budgets this run.
        event_limit = (
            init_state.num_events + jnp.int32(policy.maximum_events)
            if segment_policy is not None and config.event is not None
            else None
        )
        if isinstance(adjoint, SegmentedDelayAdjoint):
            (final_s, final_b), seg_ev = _run_checkpointed_segment_scan(
                policy, adjoint, (init_state, init_buffers), config, event_limit
            )
        else:

            def _step_dyn(dyn_c: Any, _idx: Array) -> FixedCapacitySegmentStep[Any]:
                full_c = eqx.combine(dyn_c, static_carry)
                step = _run_inner_segment(
                    config,
                    full_c[0],
                    full_c[1],
                    adjoint,
                    steps_per_seg,
                    event_limit=event_limit,
                )
                next_dyn, _ = eqx.partition(step.carry, eqx.is_array)
                return FixedCapacitySegmentStep(
                    next_dyn,
                    step.segment_start,
                    step.segment_end,
                    step.step_count,
                    step.event_count,
                    step.terminal,
                    step.status,
                )

            final_dyn, seg_ev = run_fixed_capacity_segments(policy, dyn_init, _step_dyn)
            final_s, final_b = eqx.combine(final_dyn, static_carry)
        if event_limit is not None:
            exhausted = final_s.event_cap_exceeded & (final_s.num_events >= event_limit)
            seg_ev = eqx.tree_at(
                lambda ev: (ev.capacity_exceeded, ev.terminal_status),
                seg_ev,
                (
                    seg_ev.capacity_exceeded | exhausted,
                    jnp.where(
                        exhausted, jnp.int32(policy.failure), seg_ev.terminal_status
                    ),
                ),
            )
        return final_s, final_b, prior_segments + seg_ev.segment_count, seg_ev

    def _outer_cond(outer_state: tuple[_DelayLoopState, Array]) -> Array:
        return ~outer_state[0].done

    def _outer_step(
        outer_state: tuple[_DelayLoopState, Array],
        buf: _DelayLoopBuffers,
        active: Array,
    ) -> tuple[tuple[_DelayLoopState, Array], _DelayLoopBuffers]:
        st, seg_cnt = outer_state
        step = _run_inner_segment(config, st, buf, adjoint, steps_per_seg)
        next_s, next_b = step.carry
        return (next_s, seg_cnt + active.astype(jnp.int32)), next_b

    route = delay_adjoint_route(adjoint)
    if route == "forward":
        (final_s, total_segs), final_b = run_forward_mode_loop(
            _outer_cond,
            _outer_step,
            (init_state, prior_segments),
            init_buffers,
            max_steps=None,
        )
        return final_s, final_b, total_segs, None
    if route in ("online-binomial", "segmented"):
        outer_ckpts = (
            adjoint.checkpoints
            if isinstance(
                adjoint,
                (CheckpointedDelayAdjoint, OnlineBinomialAdjoint, SegmentedDelayAdjoint),
            )
            and adjoint.checkpoints is not None
            else 16
        )
        (final_s, total_segs), final_b = run_online_binomial_loop(
            _outer_cond,
            _outer_step,
            (init_state, prior_segments),
            init_buffers,
            max_steps=None,
            checkpoints=outer_ckpts,
        )
        return final_s, final_b, total_segs, None
    raise ValueError(
        f"Unbounded segmented delay execution (max_segments=None) does not support "
        f"adjoint route {route!r}; provide a finite max_segments or use "
        "CheckpointedDelayAdjoint / SegmentedDelayAdjoint / ForwardModeAdjoint."
    )


def _resume_wiener_realization(
    carried: WienerRealization | None,
    supplied: WienerRealization | None,
    /,
) -> WienerRealization | None:
    """Use the original path, checking path identity without materializing a host ID."""
    if supplied is None or supplied is carried:
        return carried
    if not isinstance(supplied, WienerRealization):
        raise TypeError("realization must be a WienerRealization.")
    message = "Supplied WienerRealization does not match the continuation's realization."
    if (
        carried is None
        or carried.law_id != supplied.law_id
        or carried.root_key.dtype != supplied.root_key.dtype
    ):
        raise ValueError(message)
    mismatch = ~(
        jnp.array_equal(
            jax.random.key_data(carried.root_key), jax.random.key_data(supplied.root_key)
        )
        & jnp.array_equal(carried.path_indices, supplied.path_indices)
        & jnp.array_equal(carried.path_signs, supplied.path_signs)
    )
    if isinstance(mismatch, jax_core.Tracer):
        # Keep the runtime check on data consumed by the resumed step context.
        checked_sign = eqx.error_if(carried.path_signs, mismatch, message)
        return eqx.tree_at(lambda r: r.path_signs, carried, checked_sign)
    if bool(mismatch):
        raise ValueError(message)
    return carried


def _validate_segmented_realization(
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    realization: WienerRealization | None,
    solver: AbstractTemporalSolver,
    dt_init: Array | None,
    /,
) -> WienerRealization | None:
    if not problem.stochastic:
        if realization is not None:
            raise ValueError(
                "Deterministic segmented delay solves do not accept a WienerRealization."
            )
        return None
    if not isinstance(problem, DelayDifferentialProblem):
        raise ValueError("Stochastic neutral delay terms are not supported.")
    valid_real = _validate_stochastic_realization(problem, realization, solver, dt_init)
    if valid_real.sample_shape:
        raise ValueError(
            "Segmented stochastic delay execution requires a single-path realization."
        )
    return valid_real


def _attach_dense_archive(
    init_buffers: _DelayLoopBuffers,
    config: _DelayLoopConfig,
    start_time: Array,
    y0_packed: Array,
    interp_ctx: StochasticDelayInterpolationContext | None,
    resolved_segments: int | None,
    steps_per_seg: int,
    /,
) -> _DelayLoopBuffers:
    archive_cap = (
        resolved_segments * steps_per_seg
        if resolved_segments is not None
        else max(4096, 16 * steps_per_seg)
    )
    archive_buf = DenseDelayHistory.allocate(
        time=start_time,
        dense_info_structure=_config_history_spec(
            config.problem,
            config.evaluator,
            config.solver,
            y0_packed,
            config.packed_args,
            config.stochastic_mode,
            config.neutral_high_order,
        ),
        capacity=archive_cap,
        interpolation_cls=_config_history_cls(
            config.problem,
            config.solver,
            config.stochastic_mode,
            config.neutral_high_order,
        ),
        interpolation_context=interp_ctx,
    )
    return eqx.tree_at(
        lambda b: b.dense_archive, init_buffers, archive_buf, is_leaf=lambda x: x is None
    )


def _build_segmented_archive(
    config: _DelayLoopConfig,
    final_s: _DelayLoopState,
    final_b: _DelayLoopBuffers,
    archive_start_time: Array,
    dense: bool,
    /,
) -> Any:
    if not dense or final_b.dense_archive is None:
        return None
    evaluator = config.evaluator
    view = DelayHistoryView(
        initial_history=evaluator.initial_history,
        initial_derivative=evaluator.initial_derivative,
        args=config.packed_args,
        initial_time=config.problem.t0,
        computed_history=final_b.dense_archive,
        state_shape=evaluator.backend_shape,
        geometry=None,
        derivative_shape=evaluator.backend_tangent_shape,
    )
    interp: Any = DelaySegmentArchive(
        history=view, start_time=archive_start_time, end_time=final_s.t_prev
    )
    if evaluator.state_adapter.active:
        interp = _CoordinateDelayInterpolation(
            interp, evaluator.state_adapter, config.problem.tangent_shape
        )
    return interp


def _segmented_solution_stats(
    config: _DelayLoopConfig,
    plan: DelayExecutionPlan,
    cont_stats: dict[str, Array],
    roll_stats: dict[str, Any],
    disc_stats: dict[str, Any],
    *,
    steps_per_seg: int,
    extension: str | None,
    seg_evidence: FixedCapacitySegmentEvidence | None,
) -> dict[str, Any]:
    problem = config.problem
    neutral_imp = isinstance(problem, NeutralDelayProblem) and (
        problem.implicit_recovery or problem.has_state_dependent_delays
    )
    recovery_mode = (
        "implicit-root"
        if neutral_imp
        else ("explicit" if isinstance(problem, NeutralDelayProblem) else None)
    )
    stats: dict[str, Any] = {
        **cont_stats,
        "num_delays": problem.num_delays,
        **roll_stats,
        **disc_stats,
        "maximum_delay": plan.maximum_delay,
        "minimum_delay": problem.minimum_delay,
        "stage_time_extent": plan.stage_time_extent,
        "maximum_causal_step": config.maximum_step,
        "controller_mode": config.controller_mode,
        "functional_tracking": (
            "declared-lag-translations"
            if plan.has_functional_delays
            else "not-applicable"
        ),
        "max_steps_per_segment": steps_per_seg,
        "continuous_extension": extension,
        "neutral_recovery_mode": recovery_mode,
        "neutral_recovery_solver": (
            type(problem.recovery_solver).__name__ if neutral_imp else None
        ),
        "stage_abscissae": (
            config.solver.stage_abscissae
            if isinstance(config.solver, AbstractGeometricSolver)
            else None
        ),
    }
    if seg_evidence is not None:
        stats["segment_evidence"] = seg_evidence
    return stats


def _segmented_solution_metadata(
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    plan: DelayExecutionPlan,
    final_s: _DelayLoopState,
    *,
    tracking_mode: str,
    root_times: Array,
    resumable: Array,
    diff_evidence: Any,
) -> dict[str, Any]:
    if isinstance(problem, NeutralDelayProblem):
        delay_mode = "segmented-transformed-neutral"
    elif plan.has_functional_delays:
        delay_mode = "segmented-functional-retarded"
    else:
        delay_mode = "segmented-rolling-retarded"
    return {
        "problem_id": problem.problem_id,
        "backend": "backend:native",
        "state_dependent_tracking": tracking_mode,
        "dynamic_discontinuity_root_times": root_times,
        "delay_mode": delay_mode,
        "native_result": final_s.status,
        "delay_term_types": plan.delay_types,
        "distributed_delay_quadrature": _distributed_metadata(problem),
        "functional_delay_contracts": _functional_metadata(problem),
        "continuation_resumable": resumable,
        "interpretation": problem.interpretation if problem.stochastic else None,
        "driver_family": "wiener" if problem.stochastic else "deterministic",
        "noise_id": problem.noise_id if problem.stochastic else None,
        "differentiation_evidence": diff_evidence,
    }


def _build_segmented_continuation(
    config: _DelayLoopConfig,
    final_s: _DelayLoopState,
    history: RollingDelayHistory,
    realization: WienerRealization | None,
    cont_stats: dict[str, Array],
    resumable: Array,
    coord_id: str | None,
    /,
) -> DelaySegmentContinuation:
    return DelaySegmentContinuation(
        time=final_s.t_prev,
        t_next=final_s.t_next,
        state=final_s.y,
        transformed_state=final_s.z,
        solver_state=final_s.solver_state,
        controller_state=final_s.controller_state,
        history=history,
        made_jump=final_s.made_jump,
        realization=realization,
        stats=cont_stats,
        event_state=final_s.event_mask,
        last_event_time=final_s.last_event_time,
        num_events=final_s.num_events,
        discontinuity_tracker=final_s.dynamic_discontinuities,
        target_discontinuity=final_s.target_discontinuity,
        resumable=resumable,
        problem_id=config.problem.problem_id,
        coordinate_id=coord_id,
        solver_name=type(config.solver).__name__,
        controller_mode=config.controller_mode,
    )


def _assemble_segmented_solution(
    setup: _SegmentedExecutionSetup,
    plan: DelayExecutionPlan,
    final_s: _DelayLoopState,
    final_b: _DelayLoopBuffers,
    adjoint: DelayAdjointPolicy,
    *,
    steps_per_seg: int,
    num_segments: Array,
    seg_evidence: FixedCapacitySegmentEvidence | None,
    dense: bool,
    throw: bool,
) -> MemoryEquationSolution:
    config = setup.config
    problem, evaluator = config.problem, config.evaluator
    if not isinstance(final_s.history, RollingDelayHistory):
        raise RuntimeError("Segmented delay solve requires RollingDelayHistory.")
    seg_result = _classify_segmented_status(final_s)
    archive_overflow = (
        (final_b.dense_archive is not None)
        & (seg_result == jnp.int32(SegmentedDelayResult.history_capacity_exhausted))
        & (~final_s.history.overflowed)
    )
    states = jnp.asarray(evaluator.state_adapter.unpack_values(final_b.save_ys, 1))
    states = eqx.error_if(
        states,
        jax.lax.stop_gradient(final_s.history_violation),
        "A delayed history query or jump transition violated solver invariants during segmented integration.",
    )
    if throw:
        allowed = (
            (seg_result == jnp.int32(SegmentedDelayResult.successful))
            | (seg_result == jnp.int32(SegmentedDelayResult.event_occurred))
            | (seg_result == jnp.int32(SegmentedDelayResult.segment_limit_reached))
        )
        states = eqx.error_if(
            states,
            jax.lax.stop_gradient(final_s.history.overflowed),
            "Segmented delay active history exhausted history_capacity before its lag window could be pruned.",
        )
        states = eqx.error_if(
            states,
            jax.lax.stop_gradient(archive_overflow),
            "Segmented delay dense archive exhausted its capacity.",
        )
        states = eqx.error_if(
            states,
            seg_result == jnp.int32(SegmentedDelayResult.event_capacity_exhausted),
            "Segmented delay event capacity exceeded.",
        )
        states = _throw_if_failed(
            states,
            jax.lax.stop_gradient(jnp.where(allowed, jnp.int32(0), final_s.status)),
        )
    interp = _build_segmented_archive(config, final_s, final_b, setup.start_bound, dense)
    resumable = seg_result == jnp.int32(SegmentedDelayResult.segment_limit_reached)
    cont_stats = {
        "num_steps": final_s.num_steps,
        "num_accepted_steps": final_s.num_accepted,
        "num_rejected_steps": final_s.num_rejected,
        "num_segments": num_segments,
    }
    cont_out = _build_segmented_continuation(
        config,
        final_s,
        final_s.history,
        setup.valid_real,
        cont_stats,
        resumable,
        setup.coord_id,
    )
    roll_stats, _ = _build_rolling_stats(
        final_s.history, final_s.status, "rolling", setup.cap
    )
    if final_b.dense_archive is not None:
        roll_stats["dense_archive_capacity_exhausted"] = archive_overflow
    disc_stats, _, root_times = _build_discontinuity_stats(
        final_s.dynamic_discontinuities,
        setup.discontinuities,
        np.dtype(problem.t0.dtype),
        setup.depth,
        setup.tracking_mode,
    )
    solver_id, resolved_method = _delay_solver_provenance(
        config.solver, problem, config.dynamic_tracker, bool(plan.state_dependent_delays)
    )
    diff_evidence = delay_differentiation_evidence(
        adjoint,
        adaptive=(config.controller_mode == "adaptive"),
        has_event=config.event is not None,
        event_aware=config.event is not None,
        stochastic=problem.stochastic,
        maximum_steps=steps_per_seg,
        neutral=problem.neutral,
        state_dependent=bool(plan.state_dependent_delays),
    )
    return MemoryEquationSolution(
        times=config.save_ts,
        states=states,
        valid=_valid_values(config.save_ts, states, sample_ndim=0),
        interpolation=interp,
        backend_result=seg_result,
        stats=_segmented_solution_stats(
            config,
            plan,
            cont_stats,
            roll_stats,
            disc_stats,
            steps_per_seg=steps_per_seg,
            extension=setup.extension,
            seg_evidence=seg_evidence,
        ),
        event_mask=final_s.event_mask,
        realization=setup.valid_real,
        state_shape=problem.state_shape,
        solver_name=type(config.solver).__name__,
        solver_id=solver_id,
        resolved_method=resolved_method,
        metadata=_segmented_solution_metadata(
            problem,
            plan,
            final_s,
            tracking_mode=setup.tracking_mode,
            root_times=root_times,
            resumable=resumable,
            diff_evidence=diff_evidence,
        ),
        continuation=cont_out,
    )


@final
class _SegmentedSchedulePlan(StrictModule):
    controller: AbstractDifferentialStepController
    ctrl_mode: str = eqx.field(static=True)
    dt_init: Array | None
    valid_real: WienerRealization | None
    start_bound: Array
    save_ts: Array
    controller_knots: Array
    discontinuities: Array
    depth: int | None = eqx.field(static=True)
    dynamic_tracker: Any
    tracking_mode: str = eqx.field(static=True)
    cap: int = eqx.field(static=True)


@final
class _SegmentedExecutionSetup(StrictModule):
    config: _DelayLoopConfig
    init_state: _DelayLoopState
    init_buffers: _DelayLoopBuffers
    valid_real: WienerRealization | None
    cap: int = eqx.field(static=True)
    discontinuities: Array
    depth: int | None = eqx.field(static=True)
    tracking_mode: str = eqx.field(static=True)
    extension: str | None = eqx.field(static=True)
    coord_id: str | None = eqx.field(static=True)
    start_bound: Array
    prior_segs: Array
    max_events: int = eqx.field(static=True)


def _prepare_segmented_schedule(
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    prep: _DelayCorePrep,
    *,
    save_times: ArrayLike,
    stepsize_controller: AbstractDifferentialStepController | None,
    dt0: ArrayLike | None,
    rtol: float,
    atol: float,
    history_capacity: int | None,
    history_margin: int,
    resolved_segments: int | None,
    steps_per_seg: int,
    validated_policy: FixedCapacitySegmentPolicy | None,
    continuation: DelaySegmentContinuation | None,
    realization: WienerRealization | None,
    initial_discontinuities: ArrayLike | Sequence[float] | None,
    discontinuity_depth: int | None,
    max_discontinuities: int,
    root_rtol: float,
    root_atol: float,
    max_root_iterations: int,
) -> _SegmentedSchedulePlan:
    controller, ctrl_mode, dt_init = _resolve_delay_controller(
        prep.solver,
        stepsize_controller,
        rtol=rtol,
        atol=atol,
        dt0=dt0,
        maximum_step=prep.maximum_step,
        stochastic=problem.stochastic,
    )
    if continuation is not None:
        realization = _resume_wiener_realization(continuation.realization, realization)
    valid_real = _validate_segmented_realization(
        problem, realization, prep.solver, dt_init
    )
    start_bound = problem.t0 if continuation is None else continuation.time
    save_ts = validate_save_times(start_bound, problem.t1, save_times)
    (
        _declared,
        controller_knots,
        discontinuities,
        schedule_lags,
        tracker_times,
        tracker_gens,
        depth,
        tracker_depth,
    ) = _prepare_discontinuity_data(
        problem,
        prep.solver,
        prep.plan.constant_lags,
        initial_discontinuities,
        1 if problem.stochastic and discontinuity_depth is None else discontinuity_depth,
        max_discontinuities,
    )
    dynamic_tracker, tracking_mode = (
        (
            None,
            "first-order-pathwise-untracked"
            if problem.has_state_dependent_delays
            else "not-applicable",
        )
        if problem.stochastic
        else _build_dynamic_tracker(
            prep.plan,
            schedule_lags,
            tracker_times,
            tracker_gens,
            problem.t1,
            tracker_depth,
            max_discontinuities,
            root_rtol,
            root_atol,
            max_root_iterations,
        )
    )
    eff_cap = (
        validated_policy.maximum_segments * validated_policy.maximum_steps_per_segment
        if history_capacity is None
        and ctrl_mode == "adaptive"
        and validated_policy is not None
        else history_capacity
    )
    total_step_budget = (
        None if resolved_segments is None else resolved_segments * steps_per_seg
    )
    cap = _resolve_history_capacity(
        "rolling",
        ctrl_mode,
        total_step_budget,
        eff_cap,
        history_margin,
        prep.plan.maximum_delay,
        dt_init,
        controller_knots,
        problem.t0,
        step_budget=total_step_budget,
    )
    return _SegmentedSchedulePlan(
        controller=controller,
        ctrl_mode=ctrl_mode,
        dt_init=dt_init,
        valid_real=valid_real,
        start_bound=start_bound,
        save_ts=save_ts,
        controller_knots=controller_knots,
        discontinuities=discontinuities,
        depth=depth,
        dynamic_tracker=dynamic_tracker,
        tracking_mode=tracking_mode,
        cap=cap,
    )


def _build_segmented_setup(
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    prep: _DelayCorePrep,
    sched: _SegmentedSchedulePlan,
    *,
    event: NativeEventInput,
    dense: bool,
    resolved_segments: int | None,
    steps_per_seg: int,
    continuation: DelaySegmentContinuation | None,
) -> _SegmentedExecutionSetup:
    normalized_event = _normalize_delay_event(event)
    brownian, path_sign = None, None
    stoch_mode: StochasticDelayInterpolationMode | None = None
    interp_ctx: StochasticDelayInterpolationContext | None = None
    extension: str | None = None
    if sched.valid_real is not None and isinstance(problem, DelayDifferentialProblem):
        brownian, path_sign, stoch_mode, interp_ctx, extension = (
            _prepare_single_path_stochastic(
                problem, prep.evaluator, prep.solver, sched.valid_real, prep.packed_args
            )
        )
    config = _DelayLoopConfig(
        problem=problem,
        evaluator=prep.evaluator,
        solver=prep.solver,
        controller=sched.controller,
        controller_mode=sched.ctrl_mode,
        dt_fixed=sched.dt_init,
        t0=problem.t0,
        t1=problem.t1,
        save_ts=sched.save_ts,
        packed_args=prep.packed_args,
        maximum_step=prep.maximum_step,
        discontinuity_schedule=_schedule_from_knots(sched.controller_knots, problem.t1),
        dynamic_tracker=sched.dynamic_tracker,
        event=normalized_event,
        brownian=brownian,
        path_sign=path_sign,
        stochastic_mode=stoch_mode,
        neutral_high_order=isinstance(problem, NeutralDelayProblem)
        and (prep.solver.capabilities.order or 1) > 1,
        lift_exponential=False,
        decision_dtype=np.dtype(problem.t0.dtype),
    )
    init_state, init_buffers = _initialize_delay_loop(
        config,
        y0_packed=prep.y0_packed,
        z0_packed=prep.z0_packed,
        exp_moments=(),
        history_mode="rolling",
        history_capacity=sched.cap,
        maximum_lag=prep.plan.maximum_delay,
        interpolation_context=interp_ctx,
    )
    if dense:
        init_buffers = _attach_dense_archive(
            init_buffers,
            config,
            sched.start_bound,
            prep.y0_packed,
            interp_ctx,
            resolved_segments,
            steps_per_seg,
        )
    coord_id = (
        None
        if prep.state_adapter.evidence is None
        else prep.state_adapter.evidence.evidence_id
    )
    prior_segs = jnp.int32(0)
    if continuation is not None:
        init_state, init_buffers = _restore_continuation_state(
            continuation,
            init_state,
            init_buffers,
            problem,
            prep.solver,
            sched.ctrl_mode,
            coord_id,
            sched.save_ts,
        )
        prior_segs = continuation.stats["num_segments"]
    max_events = 0 if normalized_event is None else normalized_event.maximum_events
    return _SegmentedExecutionSetup(
        config=config,
        init_state=init_state,
        init_buffers=init_buffers,
        valid_real=sched.valid_real,
        cap=sched.cap,
        discontinuities=sched.discontinuities,
        depth=sched.depth,
        tracking_mode=sched.tracking_mode,
        extension=extension,
        coord_id=coord_id,
        start_bound=sched.start_bound,
        prior_segs=prior_segs,
        max_events=max_events,
    )


def solve_delay_segmented(
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    /,
    *,
    save_times: ArrayLike,
    solver: AbstractTemporalSolver | None = None,
    stepsize_controller: AbstractDifferentialStepController | None = None,
    adjoint: DelayAdjointPolicy | None = None,
    dt0: ArrayLike | None = None,
    event: NativeEventInput = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    dense: bool = False,
    history_capacity: int | None = None,
    history_margin: int = 2,
    max_steps_per_segment: int = 256,
    max_segments: int | None = None,
    segment_policy: FixedCapacitySegmentPolicy | None = None,
    continuation: DelaySegmentContinuation | None = None,
    realization: WienerRealization | None = None,
    initial_discontinuities: ArrayLike | Sequence[float] | None = None,
    discontinuity_depth: int | None = None,
    max_discontinuities: int = 8192,
    root_rtol: float = 1e-10,
    root_atol: float = 1e-12,
    max_root_iterations: int = 64,
    throw: bool = False,
    complex_state_policy: ComplexStatePolicy | None = None,
    state_coordinates: AbstractRealCoordinateMap | None = None,
) -> MemoryEquationSolution:
    """Solve a bounded-lag delay equation in device-resident rolling-history segments.

    If the dense archive fills, integration stops at the last archived time
    with ``HISTORY_OVERFLOW``. Set ``throw=True`` to raise instead.
    """
    prep = _prepare_delay_core(
        problem,
        execution="segmented",
        history_mode="rolling",
        solver=solver,
        adjoint=adjoint,
        max_steps=max_steps_per_segment,
        history_capacity=history_capacity,
        history_margin=history_margin,
        max_discontinuities=max_discontinuities,
        rtol=rtol,
        atol=atol,
        root_rtol=root_rtol,
        root_atol=root_atol,
        max_root_iterations=max_root_iterations,
        dense=dense,
        throw=throw,
        complex_state_policy=complex_state_policy,
        state_coordinates=state_coordinates,
    )
    if isinstance(prep.adjoint, BacksolveDelayAdjoint):
        raise ValueError(
            "BacksolveDelayAdjoint is not supported for segmented delay solves; "
            "use SegmentedDelayAdjoint or CheckpointedDelayAdjoint."
        )
    if delay_adjoint_route(prep.adjoint) == "frozen-replay":
        raise ValueError(
            "FrozenScheduleReplayAdjoint is not supported for segmented delay solves; "
            "use SegmentedDelayAdjoint or CheckpointedDelayAdjoint."
        )
    if continuation is not None and not isinstance(
        continuation, DelaySegmentContinuation
    ):
        raise TypeError("continuation must be a DelaySegmentContinuation or None.")
    resolved_segments, steps_per_seg, validated_policy = _resolve_segment_bounds(
        segment_policy, prep.adjoint, max_segments, max_steps_per_segment
    )
    sched = _prepare_segmented_schedule(
        problem,
        prep,
        save_times=save_times,
        stepsize_controller=stepsize_controller,
        dt0=dt0,
        rtol=rtol,
        atol=atol,
        history_capacity=history_capacity,
        history_margin=history_margin,
        resolved_segments=resolved_segments,
        steps_per_seg=steps_per_seg,
        validated_policy=validated_policy,
        continuation=continuation,
        realization=realization,
        initial_discontinuities=initial_discontinuities,
        discontinuity_depth=discontinuity_depth,
        max_discontinuities=max_discontinuities,
        root_rtol=root_rtol,
        root_atol=root_atol,
        max_root_iterations=max_root_iterations,
    )
    setup = _build_segmented_setup(
        problem,
        prep,
        sched,
        event=event,
        dense=dense,
        resolved_segments=resolved_segments,
        steps_per_seg=steps_per_seg,
        continuation=continuation,
    )
    final_s, final_b, num_segments, seg_ev = _execute_segments(
        setup.config,
        setup.init_state,
        setup.init_buffers,
        prep.adjoint,
        resolved_segments,
        steps_per_seg,
        validated_policy,
        setup.max_events,
        setup.prior_segs,
    )
    return _assemble_segmented_solution(
        setup,
        prep.plan,
        final_s,
        final_b,
        prep.adjoint,
        steps_per_seg=steps_per_seg,
        num_segments=num_segments,
        seg_evidence=seg_ev,
        dense=dense,
        throw=throw,
    )


__all__ = [
    "DelaySegmentArchive",
    "DelaySegmentContinuation",
    "SegmentedDelayResult",
    "fixed_delay_history_capacity",
    "solve_delay_segmented",
]
