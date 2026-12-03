#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx
from phydrax.solver._delay_history import RollingDelayHistory
from phydrax.solver._temporal_interpolation import LocalLinearInterpolation


def _problem(
    *,
    t1: Any = 2.0,
    delay: Any = 0.5,
    rate: Any = 0.2,
    problem_id: Any = "segmented-test",
) -> Any:
    def history(time: Any, args: Any) -> Any:
        del args
        return jnp.exp(rate * time) * jnp.ones((1,))

    def drift(time: Any, state: Any, memory: Any, args: Any) -> Any:
        del time, state, args
        return rate * jnp.exp(rate * delay) * memory["past"]

    return phx.solver.DelayDifferentialProblem(
        drift,
        history,
        (phx.solver.ConstantDelay("past", delay),),
        t0=0.0,
        t1=t1,
        problem_id=problem_id,
    )


def _fixed_segmented(problem: Any, times: Any, **kwargs: Any) -> Any:
    return phx.solver.solve_delay_segmented(
        problem,
        save_times=times,
        solver=phx.solver.Tsit5(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.05,
        max_steps_per_segment=7,
        **kwargs,
    )


def test_segmented_contracts() -> None:
    problem = _problem(t1=3.0)
    times = jnp.linspace(0.0, 3.0, 31)
    one_shot = phx.solver.solve_delay(
        problem,
        save_times=times,
        solver=phx.solver.Tsit5(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.05,
        max_steps=512,
    )
    segmented = _fixed_segmented(problem, times)

    assert segmented.backend_result == phx.solver.SegmentedDelayResult.successful
    assert segmented.backend_result == phx.solver.TemporalStatus.SUCCESS
    assert jnp.array_equal(segmented.valid, one_shot.valid)
    assert jnp.allclose(segmented.states, one_shot.states, rtol=2e-12, atol=2e-12)
    assert int(segmented.stats["num_segments"]) > 1
    assert segmented.stats["controller_mode"] == "fixed"
    assert segmented.metadata["backend"] == "backend:native"

    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: jnp.ones_like(state),
        lambda time, args: jnp.zeros((1,)),
        (phx.solver.ConstantDelay("past", 0.5),),
        t0=0.0,
        t1=1.0,
    )
    event = phx.solver.DifferentialEvent(
        phx.solver.DifferentialEventCondition(lambda t, y, args: y[0] - 0.3)
    )
    solution = _fixed_segmented(
        problem,
        jnp.asarray([0.0, 0.2, 0.4, 0.8]),
        event=event,
        dense=True,
    )

    assert solution.backend_result == phx.solver.SegmentedDelayResult.event_occurred
    assert solution.backend_result == phx.solver.TemporalStatus.EVENT_OCCURRED
    assert jnp.array_equal(solution.valid, jnp.asarray([True, True, False, False]))
    assert solution.continuation is not None
    assert jnp.allclose(solution.continuation.time, 0.3, atol=2e-10)
    active = solution.continuation.active_history
    visible_ends = active.logical_ends[jnp.isfinite(active.logical_ends)]
    assert jnp.max(visible_ends) <= solution.continuation.time
    assert jnp.max(active.ends) <= solution.continuation.time
    assert not bool(solution.continuation.resumable)
    assert solution.interpolation is not None
    assert jnp.allclose(
        solution.evaluate(jnp.asarray([0.1, 0.3]))[:, 0], jnp.asarray([0.1, 0.3])
    )
    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError), match="outside the archived"
    ):
        solution.evaluate(jnp.asarray(0.31))
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="outside retained"):
        active.evaluate(jnp.asarray(0.31))
    with pytest.raises(ValueError, match="terminal and cannot be resumed"):
        _fixed_segmented(
            problem,
            jnp.asarray([solution.continuation.time, problem.t1]),
            continuation=solution.continuation,
        )

    state_dependent = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: memory["past"],
        lambda time, args: jnp.ones((1,)),
        (
            phx.solver.StateDependentDelay(
                "past",
                lambda time, state, args: jnp.asarray(0.2),
                minimum_delay=0.1,
            ),
        ),
        t0=0.0,
        t1=0.5,
    )
    with pytest.raises(ValueError, match="finite maximum"):
        phx.solver.solve_delay_segmented(
            state_dependent,
            save_times=jnp.asarray([0.5]),
            history_capacity=16,
        )

    with pytest.raises(ValueError, match="explicit history_capacity"):
        phx.solver.solve_delay_segmented(
            _problem(t1=0.5),
            save_times=jnp.asarray([0.5]),
            solver=phx.solver.Tsit5(),
        )

    bounded_state_dependent = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: memory["past"],
        lambda time, args: jnp.ones((1,)),
        (
            phx.solver.StateDependentDelay(
                "past",
                lambda time, state, args: jnp.asarray(0.2),
                minimum_delay=0.1,
                maximum_delay=0.3,
            ),
        ),
        t0=0.0,
        t1=0.8,
    )
    times = jnp.linspace(0.0, 0.8, 9)
    whole = phx.solver.solve_delay(
        bounded_state_dependent,
        save_times=times,
        max_steps=4096,
    )
    segmented = phx.solver.solve_delay_segmented(
        bounded_state_dependent,
        save_times=times,
        history_capacity=64,
        max_steps_per_segment=6,
    )
    assert jnp.allclose(segmented.states, whole.states, rtol=1e-7, atol=1e-8)
    assert segmented.stats["state_dependent_tracking"] == "high-order-dynamic-roots"
    assert int(segmented.stats["num_dynamic_discontinuity_roots"]) > 0
    assert int(segmented.stats["num_segments"]) > 1

    point = phx.solver.ConstantDelay("point", 0.2)
    neutral = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: memory["derivative"],
        lambda time, args: jnp.ones((1,)),
        (phx.solver.DerivativeDelay("derivative", point),),
        t0=0.0,
        t1=0.5,
        history_derivative=lambda time, args: jnp.zeros((1,)),
    )
    neutral_segmented = phx.solver.solve_delay_segmented(
        neutral,
        save_times=jnp.linspace(0.0, 0.5, 6),
        solver=phx.solver.Tsit5(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.05,
        max_steps_per_segment=3,
    )
    assert jnp.allclose(neutral_segmented.states, 1.0)
    assert int(neutral_segmented.stats["num_segments"]) > 1

    term = phx.solver.DistributedDelay(
        "spread",
        lambda time, lag, state, args: jnp.asarray(5.0),
        (0.2, 0.4),
        quadrature=phx.integration.GaussLegendreRule(4),
    )
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: memory["spread"],
        lambda time, args: jnp.ones((1,)),
        (term,),
        t0=0.0,
        t1=0.8,
    )
    times = jnp.linspace(0.0, 0.8, 9)
    whole = phx.solver.solve_delay(
        problem,
        save_times=times,
        rtol=1e-9,
        atol=1e-11,
        max_steps=2048,
    )
    segmented = phx.solver.solve_delay_segmented(
        problem,
        save_times=times,
        rtol=1e-9,
        atol=1e-11,
        history_capacity=64,
        max_steps_per_segment=8,
    )

    assert jnp.allclose(segmented.states, whole.states, rtol=1e-8, atol=1e-9)
    assert int(segmented.stats["num_segments"]) > 1


def test_active_history_bytes_plateau_with_horizon() -> None:
    short = _fixed_segmented(_problem(t1=2.0), jnp.asarray([2.0]))
    long = _fixed_segmented(_problem(t1=8.0), jnp.asarray([8.0]))

    assert short.stats["history_capacity"] == long.stats["history_capacity"]
    assert short.stats["active_history_bytes"] == long.stats["active_history_bytes"]
    assert long.continuation is not None
    assert int(long.continuation.active_history.size) <= int(
        long.stats["history_capacity"]
    )
    assert int(long.stats["num_segments"]) > int(short.stats["num_segments"])


def test_rolling_history_wrap_preserves_logical_lookup_order() -> None:
    structure = (
        jax.ShapeDtypeStruct((1,), jnp.float64),
        jax.ShapeDtypeStruct((1,), jnp.float64),
    )
    history = RollingDelayHistory.allocate(
        time=jnp.asarray(0.0),
        dense_info_structure=structure,
        capacity=3,
        interpolation_cls=LocalLinearInterpolation,
        maximum_lag=jnp.asarray(1.0),
    )
    for start in (0.0, 0.4, 0.8, 1.2):
        history = history.append(
            jnp.asarray(start),
            jnp.asarray(start + 0.4),
            (jnp.asarray([start]), jnp.asarray([start + 0.4])),
        )

    assert int(history.start) != 0
    assert jnp.allclose(history.logical_starts, jnp.asarray([0.4, 0.8, 1.2]))
    assert jnp.allclose(
        history.values(jnp.asarray([0.5, 1.0, 1.5]))[:, 0],
        jnp.asarray([0.5, 1.0, 1.5]),
    )


def test_rejected_candidate_history_is_functionally_isolated() -> None:
    structure = (
        jax.ShapeDtypeStruct((1,), jnp.float64),
        jax.ShapeDtypeStruct((1,), jnp.float64),
    )
    accepted = RollingDelayHistory.allocate(
        time=jnp.asarray(0.0),
        dense_info_structure=structure,
        capacity=4,
        interpolation_cls=LocalLinearInterpolation,
        maximum_lag=jnp.asarray(1.0),
    ).append(
        jnp.asarray(0.0),
        jnp.asarray(0.25),
        (jnp.asarray([0.0]), jnp.asarray([0.25])),
    )
    candidate = accepted.append(
        jnp.asarray(0.25),
        jnp.asarray(0.5),
        (jnp.asarray([0.25]), jnp.asarray([10.0])),
    )

    assert int(accepted.size) == 1
    assert jnp.allclose(accepted.evaluate(jnp.asarray(0.25)), jnp.asarray([0.25]))
    assert int(candidate.size) == 2
    assert jnp.allclose(candidate.evaluate(jnp.asarray(0.5)), jnp.asarray([10.0]))


def test_rejected_candidates_never_enter_rolling_history() -> None:
    solution = phx.solver.solve_delay_segmented(
        _problem(t1=0.5, delay=1.0),
        save_times=jnp.asarray([0.5]),
        solver=phx.solver.Kvaerno5(),
        dt0=0.5,
        rtol=1e-10,
        atol=1e-12,
        history_capacity=64,
        max_steps_per_segment=128,
    )
    assert solution.continuation is not None
    active = solution.continuation.active_history

    assert int(solution.stats["num_rejected_steps"]) > 0
    assert int(active.size) == int(solution.stats["num_accepted_steps"])
    starts = active.logical_starts[: int(active.size)]
    assert jnp.all(jnp.diff(starts) > 0.0)


@pytest.mark.filterwarnings("error:invalid value encountered in cast:RuntimeWarning")
def test_scalar_stochastic_segments_replay_one_realization() -> None:
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: 0.3 * memory["past"],
        lambda time, args: jnp.ones((1,)),
        (phx.solver.ConstantDelay("past", 0.2),),
        t0=0.0,
        t1=0.8,
        wiener_terms=(
            phx.solver.DelayWienerTerm(
                "noise",
                lambda time, state, memory, args: 0.4 * jnp.ones(state.shape + (1,)),
                (1,),
                structure="additive",
                basis_id="segmented-path",
            ),
        ),
    )
    realization = phx.stochastic.WienerRealization(
        jr.key(41),
        problem.noise_shape,
        support=(0.0, 0.8),
        tolerance=1e-4,
        noise_id=problem.noise_id,
    )
    times = jnp.linspace(0.0, 0.8, 9)
    one_shot = phx.solver.solve_delay(
        problem,
        save_times=times,
        realization=realization,
        solver=phx.solver.Euler(),
        dt0=0.05,
        max_steps=128,
    )
    uninterrupted_rolling = phx.solver.solve_delay_segmented(
        problem,
        save_times=times,
        realization=realization,
        solver=phx.solver.Euler(),
        dt0=0.05,
        max_steps_per_segment=128,
    )
    segmented = phx.solver.solve_delay_segmented(
        problem,
        save_times=times,
        realization=realization,
        solver=phx.solver.Euler(),
        dt0=0.05,
        max_steps_per_segment=3,
    )

    assert segmented.realization is realization
    assert segmented.continuation is not None
    assert segmented.continuation.realization is realization
    assert int(segmented.stats["num_segments"]) > 1
    assert jnp.array_equal(segmented.states, uninterrupted_rolling.states)
    assert jnp.allclose(segmented.states, one_shot.states, rtol=1e-7, atol=1e-9)

    partial = phx.solver.solve_delay_segmented(
        problem,
        save_times=times,
        realization=realization,
        solver=phx.solver.Euler(),
        dt0=0.05,
        max_steps_per_segment=3,
        max_segments=1,
    )
    assert partial.continuation is not None
    resumed = phx.solver.solve_delay_segmented(
        problem,
        save_times=times[2:],
        continuation=partial.continuation,
        solver=phx.solver.Euler(),
        dt0=0.05,
        max_steps_per_segment=3,
    )
    assert resumed.realization is realization
    assert jnp.array_equal(resumed.states, segmented.states[2:])

    other_realization = phx.stochastic.WienerRealization(
        jr.key(42),
        problem.noise_shape,
        support=(0.0, 0.8),
        tolerance=1e-4,
        noise_id=problem.noise_id,
    )
    with pytest.raises(ValueError, match="does not match the continuation"):
        phx.solver.solve_delay_segmented(
            problem,
            save_times=times[2:],
            continuation=partial.continuation,
            realization=other_realization,
            solver=phx.solver.Euler(),
            dt0=0.05,
            max_steps_per_segment=3,
        )


def test_continuation_restart_matches_uninterrupted_segments() -> None:
    problem = _problem(t1=2.0, problem_id="restartable")
    full = _fixed_segmented(problem, jnp.asarray([2.0]))
    partial = _fixed_segmented(
        problem,
        jnp.asarray([0.0]),
        max_segments=1,
    )
    assert partial.continuation is not None
    restart_times = jnp.asarray([partial.continuation.time, problem.t1])
    restarted = _fixed_segmented(
        problem,
        restart_times,
        continuation=partial.continuation,
    )

    assert partial.backend_result == phx.solver.SegmentedDelayResult.segment_limit_reached
    assert partial.backend_result == phx.solver.TemporalStatus.SEGMENT_LIMIT_REACHED
    assert bool(partial.continuation.resumable)
    assert jnp.allclose(restarted.states[-1], full.states[-1], rtol=2e-12, atol=2e-12)
    assert int(restarted.stats["num_segments"]) == int(full.stats["num_segments"])


def test_adaptive_history_overflow_is_an_explicit_result() -> None:
    problem = _problem(t1=1.0)
    solution = phx.solver.solve_delay_segmented(
        problem,
        save_times=jnp.asarray([1.0]),
        solver=phx.solver.Tsit5(),
        history_capacity=1,
        max_steps_per_segment=16,
    )

    assert (
        solution.backend_result
        == phx.solver.SegmentedDelayResult.history_capacity_exhausted
    )
    assert solution.backend_result == phx.solver.TemporalStatus.HISTORY_OVERFLOW
    assert solution.continuation is not None
    assert bool(solution.continuation.active_history.overflowed)
    with pytest.raises(eqx.EquinoxRuntimeError, match="exhausted history_capacity"):
        phx.solver.solve_delay_segmented(
            problem,
            save_times=jnp.asarray([1.0]),
            solver=phx.solver.Tsit5(),
            history_capacity=1,
            max_steps_per_segment=16,
            throw=True,
        )


@pytest.mark.parametrize("throw", [False, True], ids=["status", "throw"])
def test_segmented_dense_archive_overflow_preserves_the_archived_prefix(
    throw: bool,
) -> None:
    problem = _problem(t1=4097.0, delay=2.0, rate=0.0)
    times = jnp.asarray([4096.0, 4097.0], dtype=jnp.float64)

    def solve() -> phx.solver.MemoryEquationSolution:
        return phx.solver.solve_delay_segmented(
            problem,
            save_times=times,
            solver=phx.solver.Euler(),
            stepsize_controller=phx.solver.ConstantStepSize(),
            adjoint=phx.solver.ForwardModeAdjoint(),
            dt0=1.0,
            dense=True,
            max_steps_per_segment=1,
            discontinuity_depth=0,
            max_discontinuities=8,
            throw=throw,
        )

    if throw:
        with pytest.raises(eqx.EquinoxRuntimeError, match="dense archive exhausted"):
            solve()
        return

    solution = solve()
    assert solution.backend_result == phx.solver.TemporalStatus.HISTORY_OVERFLOW
    assert bool(solution.stats["dense_archive_capacity_exhausted"])
    assert jnp.array_equal(solution.valid, jnp.asarray([True, False], dtype=jnp.bool_))
    assert solution.interpolation is not None
    assert solution.interpolation.end_time == 4096.0
    assert jnp.array_equal(solution.evaluate(times[:1]), jnp.ones((1, 1)))


def test_solve_delay_segmented_is_fully_jittable_and_vectorizable() -> None:
    def terminal(rate: jax.Array) -> jax.Array:
        problem = _problem(t1=1.5, delay=0.5, rate=rate)
        solution = phx.solver.solve_delay_segmented(
            problem,
            save_times=jnp.asarray([1.5]),
            solver=phx.solver.Tsit5(),
            stepsize_controller=phx.solver.ConstantStepSize(),
            dt0=0.05,
            max_steps_per_segment=6,
            segment_policy=phx.solver.FixedCapacitySegmentPolicy(8, 6),
        )
        return solution.states[0, 0]

    rates = jnp.asarray([0.1, 0.2, 0.35])
    compiled_single = jax.jit(terminal)(jnp.asarray(0.2))
    assert jnp.allclose(compiled_single, jnp.exp(0.2 * 1.5), rtol=1e-7, atol=1e-8)

    batched = jax.jit(jax.vmap(terminal))(rates)
    assert jnp.allclose(batched, jnp.exp(rates * 1.5), rtol=1e-7, atol=1e-8)

    # Also verify open-horizon (no segment_policy) works directly under jit + vmap.
    def open_horizon_terminal(rate: jax.Array) -> jax.Array:
        problem = _problem(t1=1.0, delay=0.5, rate=rate)
        return phx.solver.solve_delay_segmented(
            problem,
            save_times=jnp.asarray([1.0]),
            solver=phx.solver.Tsit5(),
            history_capacity=32,
            max_steps_per_segment=8,
        ).states[0, 0]

    batched_open = jax.jit(jax.vmap(open_horizon_terminal))(rates)
    assert jnp.allclose(batched_open, jnp.exp(rates * 1.0), rtol=1e-6, atol=1e-7)


def test_segmented_continuation_dense_archive_bounds_and_boundary_snapping() -> None:
    problem = _problem(t1=2.0, problem_id="restartable-dense")
    partial = _fixed_segmented(problem, jnp.asarray([0.0]), max_segments=1)
    assert partial.continuation is not None
    cont_time = partial.continuation.time
    assert float(cont_time) > 0.2

    restarted = _fixed_segmented(
        problem,
        jnp.asarray([cont_time, problem.t1], dtype=jnp.float64),
        continuation=partial.continuation,
        dense=True,
    )
    assert restarted.interpolation is not None
    assert jnp.isclose(restarted.interpolation.start_time, cont_time, atol=1e-14)
    assert jnp.isclose(restarted.interpolation.end_time, problem.t1, atol=1e-14)

    query = jnp.asarray([float(cont_time), 1.0, 2.0], dtype=jnp.float64)
    assert jnp.allclose(
        restarted.evaluate(query)[:, 0],
        jnp.exp(0.2 * query),
        rtol=1e-8,
        atol=1e-9,
    )

    eps = float(jnp.finfo(jnp.float64).eps)
    snapped = jnp.asarray(
        [float(cont_time) - 4.0 * eps, float(problem.t1) + 4.0 * eps],
        dtype=jnp.float64,
    )
    assert jnp.allclose(
        restarted.evaluate(snapped)[:, 0],
        jnp.exp(0.2 * jnp.asarray([float(cont_time), float(problem.t1)])),
        rtol=1e-8,
        atol=1e-9,
    )

    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError), match="outside the archived"
    ):
        restarted.evaluate(jnp.asarray(0.0, dtype=jnp.float64))


def test_segmented_delay_grad_supports_unbounded_default_max_segments() -> None:
    def seg_loss(
        rate: jax.Array,
        adjoint: Any = None,
        history_capacity: int | None = None,
    ) -> jax.Array:
        problem = _problem(t1=1.2, delay=0.5, rate=rate)
        solution = phx.solver.solve_delay_segmented(
            problem,
            save_times=jnp.asarray([0.6, 1.2], dtype=jnp.float64),
            solver=phx.solver.Euler(),
            stepsize_controller=phx.solver.ConstantStepSize(),
            dt0=0.05,
            history_capacity=history_capacity,
            max_steps_per_segment=5,
            adjoint=adjoint,
        )
        return jnp.dot(solution.states[:, 0], jnp.asarray([0.4, 1.0], dtype=jnp.float64))

    def whole_loss(rate: jax.Array) -> jax.Array:
        problem = _problem(t1=1.2, delay=0.5, rate=rate)
        solution = phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.6, 1.2], dtype=jnp.float64),
            solver=phx.solver.Euler(),
            stepsize_controller=phx.solver.ConstantStepSize(),
            dt0=0.05,
            max_steps=64,
        )
        return jnp.dot(solution.states[:, 0], jnp.asarray([0.4, 1.0], dtype=jnp.float64))

    rate = jnp.asarray(0.25, dtype=jnp.float64)
    ref_grad = jax.grad(whole_loss)(rate)
    eager_default_grad = jax.grad(lambda r: seg_loss(r, adjoint=None))(rate)
    jit_default_grad = jax.jit(
        jax.grad(lambda r: seg_loss(r, adjoint=None, history_capacity=32))
    )(rate)
    jit_explicit_grad = jax.jit(
        jax.grad(
            lambda r: seg_loss(
                r,
                adjoint=phx.solver.SegmentedDelayAdjoint(checkpoints=3),
                history_capacity=32,
            )
        )
    )(rate)
    assert jnp.allclose(eager_default_grad, ref_grad, rtol=1e-10, atol=1e-10)
    assert jnp.allclose(jit_default_grad, ref_grad, rtol=1e-10, atol=1e-10)
    assert jnp.allclose(jit_explicit_grad, ref_grad, rtol=1e-10, atol=1e-10)

    # Under jit with traced lag and unbounded segments, missing history_capacity fails closed.
    with pytest.raises(ValueError, match="explicit history_capacity"):
        jax.jit(lambda r: seg_loss(r, adjoint=None, history_capacity=None))(rate)


@pytest.mark.parametrize(
    "adjoint",
    [phx.solver.CheckpointedDelayAdjoint(), phx.solver.SegmentedDelayAdjoint()],
    ids=["online", "segmented"],
)
def test_segment_policy_event_capacity_is_transactional(adjoint: Any) -> None:
    problem = phx.solver.DelayDifferentialProblem(
        lambda t, y, memory, args: jnp.ones_like(y),
        lambda t, args: jnp.zeros((1,), dtype=jnp.float64),
        (phx.solver.ConstantDelay("past", 0.5),),
        t0=0.0,
        t1=0.75,
    )
    event = phx.solver.DifferentialEvent(
        phx.solver.DifferentialEventCondition(
            lambda t, y, args: t - 0.5,
            reset=lambda t, y, args: y + 10.0,
        )
    )
    policy = phx.solver.FixedCapacitySegmentPolicy(2, 1)

    def solve(*, throw: bool) -> Any:
        return phx.solver.solve_delay_segmented(
            problem,
            save_times=jnp.asarray([0.25, 0.5, 0.75]),
            solver=phx.solver.Euler(),
            stepsize_controller=phx.solver.ConstantStepSize(),
            dt0=0.25,
            event=event,
            adjoint=adjoint,
            segment_policy=policy,
            dense=True,
            throw=throw,
        )

    solution = solve(throw=False)
    assert solution.backend_result == phx.solver.TemporalStatus.EVENT_CAPACITY_EXCEEDED
    assert jnp.array_equal(solution.valid, jnp.asarray([True, False, False]))
    assert not bool(solution.event_mask)
    assert solution.continuation is not None
    assert not bool(solution.continuation.resumable)
    assert solution.continuation.time == 0.25
    assert jnp.array_equal(solution.continuation.state, jnp.asarray([0.25]))
    assert solution.interpolation.end_time == 0.25
    segment_evidence = solution.stats["segment_evidence"]
    assert bool(segment_evidence.capacity_exceeded)
    assert segment_evidence.terminal_status == policy.failure
    assert not jnp.any(segment_evidence.event_counts)
    with pytest.raises(eqx.EquinoxRuntimeError, match="event capacity exceeded"):
        solve(throw=True)


def test_bounded_segmented_delay_rejects_frozen_replay() -> None:
    with pytest.raises(ValueError, match="FrozenScheduleReplayAdjoint is not supported"):
        _fixed_segmented(
            _problem(t1=0.5),
            jnp.asarray([0.5]),
            adjoint=phx.solver.FrozenScheduleReplayAdjoint(),
            max_segments=2,
        )
