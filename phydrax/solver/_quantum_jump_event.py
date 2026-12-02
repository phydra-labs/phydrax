#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._geometry_precision import GeometryPrecisionPolicy
from .._sampling import derive_key, SampleAddress
from .._strict import StrictModule
from ..nonlinear import (
    Bisection,
    Brent,
    NonlinearTermination,
    NonlinearWork,
    scalar_root,
    ScalarRootProblem,
    TOMS748,
)
from ..typing import checked
from ._quantum_jump import QuantumJumpProblem
from ._quantum_trajectory_contract import QuantumTrajectoryPlan, QuantumTrajectoryStatus


class QuantumJumpEventTable(StrictModule):
    times: Array
    channels: Array
    root_residuals: Array
    thresholds: Array
    active: Array

    def __init__(
        self,
        times: ArrayLike,
        channels: ArrayLike,
        root_residuals: ArrayLike,
        thresholds: ArrayLike,
        active: ArrayLike,
        /,
    ) -> None:
        self.times = jnp.asarray(times)
        self.channels = jnp.asarray(channels, dtype=jnp.int32)
        self.root_residuals = jnp.asarray(root_residuals)
        self.thresholds = jnp.asarray(thresholds)
        self.active = jnp.asarray(active, dtype=jnp.bool_)


class EventDrivenQuantumJumpResult(StrictModule):
    states: Array
    times: Array
    events: QuantumJumpEventTable
    norm_residual: Array
    valid: Array
    saturated: Array
    successful: Array
    status: Array
    work: NonlinearWork
    problem_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        states: ArrayLike,
        times: ArrayLike,
        events: QuantumJumpEventTable,
        /,
        *,
        problem_id: str,
        work: NonlinearWork,
        status: int | Array = int(QuantumTrajectoryStatus.SUCCESS),
        saturated: bool | Array = False,
        successful: bool | Array = True,
    ) -> None:
        self.states = jnp.asarray(states)
        self.times = jnp.asarray(times)
        self.events = events
        self.status = jnp.asarray(status, dtype=jnp.int32)
        self.work = work
        self.saturated = jnp.asarray(saturated, dtype=jnp.bool_)
        self.successful = jnp.asarray(successful, dtype=jnp.bool_) & (
            self.status == int(QuantumTrajectoryStatus.SUCCESS)
        )
        self.norm_residual = jnp.max(jnp.abs(jnp.linalg.norm(self.states, axis=-1) - 1.0))
        self.valid = (
            jnp.all(jnp.isfinite(self.states))
            & (self.norm_residual <= 1e-6)
            & jnp.all(jnp.where(events.active, events.root_residuals <= 1e-5, True))
            & ~self.saturated
            & self.successful
        )
        self.problem_id = str(problem_id)


def _effective_rhs(problem: QuantumJumpProblem, state: Array, /) -> Array:
    result = -1j * problem.hamiltonian(state)
    for operator in problem.collapse_operators:
        result = result - 0.5 * operator.adjoint(operator(state))
    return result


def _rk4(problem: QuantumJumpProblem, state: Array, step: Array, /) -> Array:
    first = _effective_rhs(problem, state)
    second = _effective_rhs(problem, state + 0.5 * step * first)
    third = _effective_rhs(problem, state + 0.5 * step * second)
    fourth = _effective_rhs(problem, state + step * third)
    return state + step * (first + 2 * second + 2 * third + fourth) / 6.0


class _EventRun(NamedTuple):
    state: Array
    step_index: Array
    elapsed: Array
    segments: Array
    threshold: Array
    ordinal: Array
    events: QuantumJumpEventTable
    states: Array
    times: Array
    status: Array
    work: NonlinearWork


def _refuse(run: _EventRun, status: QuantumTrajectoryStatus) -> _EventRun:
    return run._replace(status=jnp.asarray(int(status), dtype=jnp.int32))


def _commit_state(
    run: _EventRun,
    state: Array,
    elapsed: Array,
    step: Array,
    precision: GeometryPrecisionPolicy,
) -> _EventRun:
    def complete() -> _EventRun:
        index = run.step_index + 1
        return run._replace(
            state=state,
            elapsed=jnp.zeros_like(step),
            step_index=index,
            states=run.states.at[index].set(state / precision.norm(state)),
            times=run.times.at[index].set(index * step),
        )

    return jax.lax.cond(
        elapsed >= step, complete, lambda: run._replace(state=state, elapsed=elapsed)
    )


def _refine_event(
    problem: QuantumJumpProblem,
    key: Array,
    step: Array,
    run: _EventRun,
    plan: QuantumTrajectoryPlan,
    threshold_address: SampleAddress,
    channel_address: SampleAddress,
) -> _EventRun:
    def survival(duration: Array, args: None) -> Array:
        state = _rk4(problem, run.state, duration)
        return jnp.real(jnp.vdot(state, state)) - run.threshold

    root = scalar_root(
        ScalarRootProblem(
            survival,
            bracket=(jnp.zeros_like(step), step - run.elapsed),
            validity=lambda duration, value, args: jnp.isfinite(value),
            problem_id=f"{problem.problem_id}:survival-root",
        ),
        method={"toms748": TOMS748(), "brent": Brent(), "bisection": Bisection()}[
            plan.root_method
        ],
        termination=NonlinearTermination(
            absolute_residual=plan.root_tolerance,
            relative_residual=0.0,
            maximum_steps=plan.root_iterations,
        ),
    )
    diagnostics = root.nonlinear_result.diagnostics
    work = run.work + NonlinearWork(
        residual_evaluations=diagnostics.residual_evaluations,
        validity_evaluations=diagnostics.residual_evaluations,
        jvp_evaluations=diagnostics.jvp_evaluations,
    )
    run = run._replace(work=work)
    duration = root.nonlinear_result.state

    def collapse() -> _EventRun:
        if not problem.collapse_operators:
            return _refuse(run, QuantumTrajectoryStatus.INVALID_RATES)
        event_state = _rk4(problem, run.state, duration)
        norm = problem.geometry_precision.norm(event_state)
        normalized = event_state / jnp.where(norm > 0.0, norm, 1.0)
        candidates = jnp.stack([op(normalized) for op in problem.collapse_operators])
        rates = jnp.real(ein.contract("ki,ki->k", jnp.conj(candidates), candidates))
        total = jnp.sum(rates)
        channel = jax.random.categorical(
            derive_key(key, channel_address, run.ordinal),
            jnp.where(
                rates > 0.0, jnp.log(rates / jnp.where(total > 0.0, total, 1.0)), -jnp.inf
            ),
        ).astype(jnp.int32)
        selected = candidates[channel]
        scale = problem.geometry_precision.norm(selected)
        status = jnp.select(
            [
                ~jnp.isfinite(norm) | (norm <= 0.0),
                ~jnp.all(jnp.isfinite(rates) & (rates >= 0.0))
                | ~jnp.isfinite(total)
                | (total <= 0.0),
                ~jnp.isfinite(scale) | (scale <= 0.0),
            ],
            [
                int(QuantumTrajectoryStatus.INVALID_SURVIVAL),
                int(QuantumTrajectoryStatus.INVALID_RATES),
                int(QuantumTrajectoryStatus.ZERO_JUMP_STATE),
            ],
            default=int(QuantumTrajectoryStatus.SUCCESS),
        ).astype(jnp.int32)

        def commit() -> _EventRun:
            i = run.ordinal
            elapsed = jnp.minimum(run.elapsed + duration, step)
            event = run.events
            table = QuantumJumpEventTable(
                event.times.at[i].set(run.step_index * step + elapsed),
                event.channels.at[i].set(channel),
                event.root_residuals.at[i].set(
                    jnp.abs(jnp.real(jnp.vdot(event_state, event_state)) - run.threshold)
                ),
                event.thresholds.at[i].set(run.threshold),
                event.active.at[i].set(True),
            )
            advanced = run._replace(
                events=table,
                ordinal=i + 1,
                threshold=jax.random.uniform(derive_key(key, threshold_address, i + 1)),
            )
            return _commit_state(
                advanced, selected / scale, elapsed, step, problem.geometry_precision
            )

        return jax.lax.cond(status == 0, commit, lambda: run._replace(status=status))

    failure = jnp.select(
        [~plan.work_budget.permits(work), ~root.bracket_valid, ~root.successful],
        [
            int(QuantumTrajectoryStatus.TRUNCATION_BUDGET_EXCEEDED),
            int(QuantumTrajectoryStatus.ROOT_BRACKET_INVALID),
            int(QuantumTrajectoryStatus.ROOT_NOT_CONVERGED),
        ],
        default=0,
    ).astype(jnp.int32)
    return jax.lax.cond(failure == 0, collapse, lambda: run._replace(status=failure))


@eqx.filter_jit
def _run_events(
    problem: QuantumJumpProblem,
    key: Array,
    step: Array,
    count: int,
    plan: QuantumTrajectoryPlan,
) -> tuple[_EventRun, Array]:
    threshold_address = SampleAddress(
        "quantum-trajectory",
        "jump-threshold",
        target=problem.problem_id,
        role="threshold",
    )
    channel_address = SampleAddress(
        "quantum-trajectory", "jump-channel", target=problem.problem_id, role="channel"
    )
    threshold = jax.random.uniform(derive_key(key, threshold_address, 0))
    capacity = min(count, plan.maximum_segments) + 1
    state = problem.initial_state
    if count:
        state = state.astype(eqx.filter_eval_shape(_rk4, problem, state, step).dtype)
    zero = jnp.zeros((), jnp.int32)
    empty = jnp.zeros(plan.maximum_events, step.dtype)
    initial = _EventRun(
        state,
        zero,
        jnp.zeros_like(step),
        zero,
        threshold,
        zero,
        QuantumJumpEventTable(
            empty,
            jnp.full(plan.maximum_events, -1, jnp.int32),
            empty,
            empty,
            jnp.zeros(plan.maximum_events, jnp.bool_),
        ),
        jnp.zeros((capacity, state.size), state.dtype).at[0].set(state),
        jnp.zeros(capacity, step.dtype),
        zero,
        NonlinearWork.zero(),
    )
    maximum_root_work = NonlinearWork(
        residual_evaluations=plan.root_iterations + 3,
        validity_evaluations=plan.root_iterations + 3,
    )

    def segment(run: _EventRun) -> _EventRun:
        run = run._replace(segments=run.segments + 1)
        candidate = _rk4(problem, run.state, step - run.elapsed)
        start = jnp.real(jnp.vdot(run.state, run.state))
        end = jnp.real(jnp.vdot(candidate, candidate))
        crossing = (start >= run.threshold) & (end <= run.threshold)
        failure = jnp.select(
            [
                ~jnp.isfinite(start)
                | (start <= 0.0)
                | ~jnp.isfinite(end)
                | (end < 0.0)
                | ((end == 0.0) & ~crossing),
                crossing & (run.ordinal >= plan.maximum_events),
                crossing & ~plan.work_budget.permits(run.work + maximum_root_work),
            ],
            [
                int(QuantumTrajectoryStatus.INVALID_SURVIVAL),
                int(QuantumTrajectoryStatus.EVENT_CAPACITY_EXHAUSTED),
                int(QuantumTrajectoryStatus.TRUNCATION_BUDGET_EXCEEDED),
            ],
            default=0,
        ).astype(jnp.int32)

        def advance() -> _EventRun:
            return jax.lax.cond(
                crossing,
                lambda: _refine_event(
                    problem, key, step, run, plan, threshold_address, channel_address
                ),
                lambda: _commit_state(
                    run, candidate, step, step, problem.geometry_precision
                ),
            )

        return jax.lax.cond(failure == 0, advance, lambda: run._replace(status=failure))

    run = (
        jax.lax.while_loop(
            lambda r: (
                (r.step_index < count)
                & (r.segments < plan.maximum_segments)
                & (r.status == 0)
            ),
            segment,
            initial,
        )
        if count
        else initial
    )
    run = jax.lax.cond(
        (run.step_index < count) & (run.status == 0),
        lambda: _refuse(run, QuantumTrajectoryStatus.TRUNCATION_BUDGET_EXCEEDED),
        lambda: run,
    )
    partial = run.elapsed > 0.0

    def save_partial() -> _EventRun:
        i = run.step_index + 1
        return run._replace(
            states=run.states.at[i].set(
                run.state / problem.geometry_precision.norm(run.state)
            ),
            times=run.times.at[i].set(run.step_index * step + run.elapsed),
        )

    return jax.lax.cond(
        partial, save_partial, lambda: run
    ), run.step_index + 1 + partial.astype(jnp.int32)


def solve_event_driven_quantum_jump(
    problem: QuantumJumpProblem,
    key: Array,
    /,
    *,
    step_size: ArrayLike,
    steps: int,
    maximum_events: int = 128,
    bisection_iterations: int = 24,
    trajectory_plan: QuantumTrajectoryPlan | None = None,
) -> EventDrivenQuantumJumpResult:
    """Bracket survival events and refine with the shared scalar-root substrate."""
    if not isinstance(problem, QuantumJumpProblem):
        raise TypeError("problem must be a QuantumJumpProblem.")
    step = jnp.asarray(step_size, dtype=jnp.float64).reshape(())
    count = int(steps)
    if count < 0 or not bool(jnp.isfinite(step) & (step > 0.0)):
        raise ValueError("steps and step_size must be nonnegative/positive and finite.")
    plan = (
        QuantumTrajectoryPlan(
            maximum_events=int(maximum_events),
            root_iterations=int(bisection_iterations),
        )
        if trajectory_plan is None
        else trajectory_plan
    )
    if not isinstance(plan, QuantumTrajectoryPlan):
        raise TypeError("trajectory_plan must be QuantumTrajectoryPlan or None.")
    run, reached = _run_events(problem, key, step, count, plan)
    length = int(jax.device_get(reached))
    saturated = (run.status == int(QuantumTrajectoryStatus.EVENT_CAPACITY_EXHAUSTED)) | (
        run.status == int(QuantumTrajectoryStatus.TRUNCATION_BUDGET_EXCEEDED)
    )
    return EventDrivenQuantumJumpResult(
        run.states[:length],
        run.times[:length],
        run.events,
        problem_id=problem.problem_id,
        saturated=saturated,
        successful=run.status == 0,
        status=run.status,
        work=run.work,
    )


__all__ = [
    "EventDrivenQuantumJumpResult",
    "QuantumJumpEventTable",
    "solve_event_driven_quantum_jump",
]
