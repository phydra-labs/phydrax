#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Device-side native jump-delay solver with exact repeated jump knots (JIT/vmap)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax._strict import StrictModule
from phydrax._validation import nonnegative_integer
from phydrax.stochastic import JUMP_SUCCESS, JumpEventBatch, WienerRealization
from phydrax.typing import checked

from ._delay import DelayDifferentialProblem, DelayValues, DerivativeDelay
from ._delay_adjoint import DelayAdjointPolicy
from ._delay_capabilities import BacksolveDelayAdjoint
from ._delay_discontinuity import (
    constant_discontinuity_schedule,
    StateDependentDiscontinuityTracker,
)
from ._delay_history import (
    StochasticDelayInterpolationContext,
    StochasticDelayInterpolationMode,
)
from ._delay_plan import DelayExecutionPlan
from ._delay_solver import (
    _build_dense_interpolation,
    _build_dynamic_tracker,
    _DelayCorePrep,
    _DelayLoopBuffers,
    _DelayLoopConfig,
    _DelayLoopState,
    _initialize_delay_loop,
    _JumpScheduleSpec,
    _prepare_delay_core,
    _prepare_single_path_stochastic,
    _resolve_delay_controller,
    _run_delay_loop,
    _schedule_from_knots,
    _throw_if_failed,
    _valid_values,
    _validate_stochastic_realization,
)
from ._memory import MemoryEquationSolution
from ._save_schedule import validate_save_times
from ._temporal_controllers import AbstractDifferentialStepController
from ._temporal_solvers import AbstractTemporalSolver


type DelayJumpMap = Callable[[Array, Array, DelayValues, Array, Array, Any], ArrayLike]


@final
class JumpDelayProblem(StrictModule):
    """Retarded delay equation with prescribed finite-activity state jumps.

    The jump map receives ``(time, pre_state, memory, channel, mark, args)``.
    Continuous dynamics and optional Wiener terms are inherited from
    ``delay_problem``. Event times are supplied separately as a
    :class:`JumpEventBatch` and are interpreted as an exogenous, right-continuous
    schedule integrated natively on device with zero-ULP repeated jump knots.
    """

    delay_problem: DelayDifferentialProblem
    jump: DelayJumpMap
    mark_shape: tuple[int, ...] = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        delay_problem: DelayDifferentialProblem,
        jump: DelayJumpMap,
        /,
        *,
        mark_shape: Sequence[int] = (),
        problem_id: str = "jump-delay-problem",
    ) -> None:
        if any(isinstance(term, DerivativeDelay) for term in delay_problem.delay_terms):
            raise ValueError(
                "Jump-delay execution does not support derivative-valued delay terms."
            )
        shape = tuple(mark_shape)
        if any(size <= 0 for size in shape):
            raise ValueError("mark_shape dimensions must be positive.")
        identifier = str(problem_id)
        if not identifier:
            raise ValueError("problem_id must be non-empty.")
        self.delay_problem = delay_problem
        self.jump = jump
        self.mark_shape = shape
        self.problem_id = identifier

    @property
    def t0(self) -> Array:
        return self.delay_problem.t0

    @property
    def t1(self) -> Array:
        return self.delay_problem.t1

    @property
    def state_shape(self) -> tuple[int, ...]:
        return self.delay_problem.state_shape

    @property
    def stochastic(self) -> bool:
        return self.delay_problem.stochastic

    @property
    def noise_shape(self) -> tuple[int, ...]:
        return self.delay_problem.noise_shape

    @property
    def noise_id(self) -> str | None:
        return self.delay_problem.noise_id


@final
class JumpDelayBackendResult(StrictModule):
    """Native temporal terminal status plus resolved pre/post jump states."""

    continuous_results: tuple[Any, ...]
    events: JumpEventBatch


def _validated_device_schedule(
    problem: JumpDelayProblem, events: JumpEventBatch, /
) -> tuple[Array, Array, Array, Array, Array]:
    """Validate a ``JumpEventBatch`` purely on device with zero host sync."""
    if not isinstance(events, JumpEventBatch):
        raise TypeError("events must be a JumpEventBatch.")
    if events.batch_shape:
        raise ValueError("Jump-delay execution currently requires one event stream.")
    if events.mark_shape != problem.mark_shape:
        raise ValueError("Jump event mark_shape does not match the problem.")
    base = problem.delay_problem
    clock_dtype = base.t0.dtype
    cap = events.times.shape[0]
    valid = jnp.asarray(events.valid, dtype=jnp.bool_)
    count = jnp.sum(valid, dtype=jnp.int32)
    expected_prefix = jnp.arange(cap, dtype=jnp.int32) < count
    times = jnp.asarray(events.times, dtype=clock_dtype)
    channels = jnp.asarray(events.channels, dtype=jnp.int32)
    marks = jnp.asarray(events.marks)

    times = eqx.error_if(
        times,
        jnp.asarray(events.status, dtype=jnp.int32) != jnp.int32(JUMP_SUCCESS),
        "Jump-delay execution requires a successful event schedule.",
    )
    times = eqx.error_if(
        times,
        jnp.any(valid != expected_prefix),
        "Jump event validity must form one leading prefix.",
    )
    bad_finite = jnp.any(valid & (~jnp.isfinite(times)))
    bad_bounds = jnp.any(valid & ((times <= base.t0) | (times >= base.t1)))
    if cap > 1:
        pair_valid = valid[:-1] & valid[1:]
        bad_order = jnp.any(pair_valid & (times[1:] <= times[:-1]))
    else:
        bad_order = jnp.asarray(False, dtype=jnp.bool_)
    times = eqx.error_if(
        times,
        bad_finite | bad_bounds | bad_order,
        "Valid jump times must be finite, strictly increasing, and lie inside the open solve interval.",
    )
    channels = eqx.error_if(
        channels,
        jnp.any(valid & (channels < jnp.int32(0))),
        "Valid jump channels must be nonnegative.",
    )
    safe_times = jnp.where(valid, times, jnp.asarray(jnp.inf, dtype=clock_dtype))
    return safe_times, channels, marks, valid, count


def _build_jump_discontinuities(
    base: DelayDifferentialProblem,
    plan: DelayExecutionPlan,
    solver: AbstractTemporalSolver,
    safe_times: Array,
    initial_discontinuities: ArrayLike | Sequence[float] | None,
    discontinuity_depth: int | None,
    max_discontinuities: int,
    root_rtol: float,
    root_atol: float,
    max_root_iterations: int,
    /,
) -> tuple[Array, StateDependentDiscontinuityTracker | None]:
    clock_dtype = base.t0.dtype
    declared = (
        base.t0.reshape((1,))
        if initial_discontinuities is None
        else jnp.asarray(initial_discontinuities, dtype=clock_dtype)
    )
    if declared.ndim != 1:
        raise ValueError("initial_discontinuities must be a rank-1 array or None.")
    lags = (
        jnp.stack(plan.constant_lags)
        if plan.constant_lags
        else jnp.empty((0,), dtype=clock_dtype)
    )
    if discontinuity_depth is not None:
        depth = nonnegative_integer(discontinuity_depth, "discontinuity_depth")
    elif base.stochastic:
        depth = 1
    else:
        order = solver.capabilities.order
        depth = 1 if order is None else max(1, order)
    discs, gens = constant_discontinuity_schedule(
        lags,
        jnp.concatenate((declared, safe_times)),
        depth=depth,
        max_discontinuities=max_discontinuities,
    )
    knots = jnp.sort(
        jnp.where(
            jnp.isfinite(discs) & (discs > base.t0) & (discs < base.t1),
            discs,
            jnp.asarray(jnp.inf, dtype=clock_dtype),
        )
    )
    tracker = (
        None
        if base.stochastic
        else _build_dynamic_tracker(
            plan,
            lags,
            discs,
            gens,
            base.t1,
            depth,
            max_discontinuities,
            root_rtol,
            root_atol,
            max_root_iterations,
        )[0]
    )
    return knots, tracker


def _build_jump_loop_config(
    problem: JumpDelayProblem,
    prep: _DelayCorePrep,
    events: JumpEventBatch,
    requested_times: Array,
    realization: WienerRealization | None,
    stepsize_controller: AbstractDifferentialStepController | None,
    dt0: ArrayLike | None,
    rtol: float,
    atol: float,
    initial_discontinuities: ArrayLike | Sequence[float] | None,
    discontinuity_depth: int | None,
    max_discontinuities: int,
    root_rtol: float,
    root_atol: float,
    max_root_iterations: int,
    /,
) -> tuple[
    _DelayLoopConfig,
    WienerRealization | None,
    StochasticDelayInterpolationContext | None,
    Array,
]:
    base = problem.delay_problem
    safe_times, channels, marks, valid_mask, event_count = _validated_device_schedule(
        problem, events
    )
    controller, ctrl_mode, dt_init = _resolve_delay_controller(
        prep.solver,
        stepsize_controller,
        rtol=rtol,
        atol=atol,
        dt0=dt0,
        maximum_step=prep.maximum_step,
        stochastic=base.stochastic,
    )
    valid_real: WienerRealization | None = None
    if base.stochastic:
        valid_real = _validate_stochastic_realization(
            base, realization, prep.solver, dt_init
        )
    elif realization is not None:
        raise ValueError(
            "Deterministic jump-delay problems do not accept a WienerRealization."
        )
    knots, dynamic_tracker = _build_jump_discontinuities(
        base,
        prep.plan,
        prep.solver,
        safe_times,
        initial_discontinuities,
        discontinuity_depth,
        max_discontinuities,
        root_rtol,
        root_atol,
        max_root_iterations,
    )
    brownian, path_sign = None, None
    stoch_mode: StochasticDelayInterpolationMode | None = None
    interp_ctx: StochasticDelayInterpolationContext | None = None
    if valid_real is not None:
        brownian, path_sign, stoch_mode, interp_ctx, _ = _prepare_single_path_stochastic(
            base, prep.evaluator, prep.solver, valid_real, prep.packed_args
        )
    config = _DelayLoopConfig(
        problem=base,
        evaluator=prep.evaluator,
        solver=prep.solver,
        controller=controller,
        controller_mode=ctrl_mode,
        dt_fixed=dt_init,
        t0=base.t0,
        t1=base.t1,
        save_ts=requested_times,
        packed_args=prep.packed_args,
        maximum_step=prep.maximum_step,
        discontinuity_schedule=_schedule_from_knots(knots, base.t1),
        dynamic_tracker=dynamic_tracker,
        event=None,
        brownian=brownian,
        path_sign=path_sign,
        stochastic_mode=stoch_mode,
        neutral_high_order=False,
        lift_exponential=False,
        decision_dtype=np.dtype(base.t0.dtype),
        jump_spec=_JumpScheduleSpec(
            times=safe_times,
            channels=channels,
            marks=marks,
            valid=valid_mask,
            count=event_count,
            jump_map=problem.jump,
        ),
    )
    return config, valid_real, interp_ctx, event_count


def _assemble_jump_delay_solution(
    problem: JumpDelayProblem,
    prep: _DelayCorePrep,
    events: JumpEventBatch,
    requested_times: Array,
    final_s: _DelayLoopState,
    final_b: _DelayLoopBuffers,
    valid_real: WienerRealization | None,
    event_count: Array,
    dense: bool,
    /,
) -> MemoryEquationSolution:
    base = problem.delay_problem
    states = _throw_if_failed(
        jnp.asarray(prep.state_adapter.unpack_values(final_b.save_ys, 1)), final_s.status
    )
    interp = (
        _build_dense_interpolation(
            prep.evaluator, final_s.history, prep.packed_args, final_s.t_prev, ()
        )
        if dense
        else None
    )
    resolved_events = JumpEventBatch(
        events.times,
        events.channels,
        events.marks,
        events.valid,
        events.status,
        mark_shape=events.mark_shape,
        state_shape=base.state_shape,
        pre_states=final_b.jump_pre_states,
        post_states=final_b.jump_post_states,
    )
    selected_name = type(prep.solver).__name__
    driver_family = (
        "wiener-plus-finite-activity-jump" if base.stochastic else "finite-activity-jump"
    )
    return MemoryEquationSolution(
        times=requested_times,
        states=states,
        valid=_valid_values(requested_times, states, sample_ndim=0),
        interpolation=interp,
        backend_result=JumpDelayBackendResult(
            continuous_results=(final_s.status,), events=resolved_events
        ),
        stats={
            "num_steps": final_s.num_steps,
            "num_accepted_steps": final_s.num_accepted,
            "num_rejected_steps": final_s.num_rejected,
            "num_jumps": event_count,
            "num_continuous_intervals": event_count + jnp.int32(1),
        },
        event_mask=events.valid,
        realization=valid_real,
        state_shape=base.state_shape,
        solver_name=f"{selected_name}JumpDelay",
        solver_id=f"{prep.solver.solver_id}:jump-delay",
        resolved_method=f"{selected_name}:exact-jump-time-method-of-steps",
        metadata={
            "problem_id": problem.problem_id,
            "delay_problem_id": base.problem_id,
            "backend": "backend:native",
            "equation_kind": "jump-delay",
            "driver_family": driver_family,
            "jump_side_convention": "right-continuous",
            "jump_times": events.times,
            "jump_channels": events.channels,
            "state_geometry_id": base.state_geometry_id,
        },
    )


def solve_jump_delay(
    problem: JumpDelayProblem,
    events: JumpEventBatch,
    /,
    *,
    save_times: ArrayLike,
    realization: WienerRealization | None = None,
    solver: AbstractTemporalSolver | None = None,
    stepsize_controller: AbstractDifferentialStepController | None = None,
    adjoint: DelayAdjointPolicy | None = None,
    dt0: ArrayLike | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    dense: bool = False,
    max_steps: int = 4096,
    initial_discontinuities: ArrayLike | Sequence[float] | None = None,
    discontinuity_depth: int | None = None,
    max_discontinuities: int = 8192,
    root_rtol: float = 1e-10,
    root_atol: float = 1e-12,
    max_root_iterations: int = 64,
) -> MemoryEquationSolution:
    """Integrate a jump-delay equation natively on device (``jax.jit`` & ``jax.vmap`` safe)."""
    if not isinstance(problem, JumpDelayProblem):
        raise TypeError("problem must be a JumpDelayProblem.")
    base = problem.delay_problem
    prep = _prepare_delay_core(
        base,
        execution="whole",
        history_mode="full",
        solver=solver,
        adjoint=adjoint,
        max_steps=max_steps,
        history_capacity=None,
        history_margin=2,
        max_discontinuities=max_discontinuities,
        rtol=rtol,
        atol=atol,
        root_rtol=root_rtol,
        root_atol=root_atol,
        max_root_iterations=max_root_iterations,
        dense=dense,
        throw=True,
        complex_state_policy=None,
        state_coordinates=None,
    )
    if isinstance(prep.adjoint, BacksolveDelayAdjoint):
        raise ValueError(
            "BacksolveDelayAdjoint is not supported for jump-delay solves; "
            "use CheckpointedDelayAdjoint or FrozenScheduleReplayAdjoint."
        )
    if realization is not None and realization.sample_shape:
        raise ValueError("Jump-delay Wiener realizations must contain one path.")
    requested_times = validate_save_times(base.t0, base.t1, save_times)
    config, valid_real, interp_ctx, event_count = _build_jump_loop_config(
        problem,
        prep,
        events,
        requested_times,
        realization,
        stepsize_controller,
        dt0,
        rtol,
        atol,
        initial_discontinuities,
        discontinuity_depth,
        max_discontinuities,
        root_rtol,
        root_atol,
        max_root_iterations,
    )
    init_state, init_buffers = _initialize_delay_loop(
        config,
        y0_packed=prep.y0_packed,
        z0_packed=None,
        exp_moments=(),
        history_mode="full",
        history_capacity=max_steps + events.max_events,
        maximum_lag=None,
        interpolation_context=interp_ctx,
    )
    final_s, final_b = _run_delay_loop(
        config, init_state, init_buffers, prep.adjoint, max_steps
    )
    return _assemble_jump_delay_solution(
        problem,
        prep,
        events,
        requested_times,
        final_s,
        final_b,
        valid_real,
        event_count,
        dense,
    )


__all__ = [
    "DelayJumpMap",
    "JumpDelayBackendResult",
    "JumpDelayProblem",
    "solve_jump_delay",
]
