#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import phydrax as phx


def _piecewise_problem(*, scale: Any = 1.0, t1: Any = 2.0) -> Any:
    return phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: args * memory["lag"],
        lambda time, args: jnp.ones((1,)),
        (phx.solver.ConstantDelay("lag", 1.0),),
        t0=0.0,
        t1=t1,
        args=scale,
    )


def _piecewise_exact(times: Any, scale: Any = 1.0) -> Any:
    first = 1.0 + scale * times
    shifted = times - 1.0
    second = 1.0 + scale * times + 0.5 * scale**2 * shifted**2
    return jnp.where(times <= 1.0, first, second)


def test_fixed_delay_solvers_execute_through_unified_api() -> None:
    for solver in [phx.solver.Euler(), phx.solver.Heun(), phx.solver.Tsit5()]:
        times = jnp.linspace(0.0, 2.0, 41)
        solution = phx.solver.solve_delay(
            _piecewise_problem(),
            save_times=times,
            solver=solver,
            stepsize_controller=phx.solver.ConstantStepSize(),
            dt0=0.025,
            dense=True,
        )

        tolerance = 2e-2 if isinstance(solver, phx.solver.Euler) else 2e-6
        assert jnp.allclose(
            solution.states[:, 0], _piecewise_exact(times), atol=tolerance
        )
        assert int(solution.stats["num_rejected_steps"]) == 0
        assert float(solution.stats["maximum_causal_step"]) == 1.0
        assert jnp.allclose(
            solution.evaluate(jnp.asarray([0.35, 1.25, 1.9]))[:, 0],
            _piecewise_exact(jnp.asarray([0.35, 1.25, 1.9])),
            atol=tolerance,
        )


@pytest.mark.parametrize(
    "segmented", [pytest.param(False, id="whole"), pytest.param(True, id="segmented")]
)
def test_delay_rejects_steady_state_event(segmented: bool) -> None:
    event = phx.solver.DifferentialEvent(
        (
            phx.solver.DifferentialEventCondition(lambda t, y, args: t - 0.125),
            {"steady": phx.solver.SteadyStateCondition()},
        )
    )
    solve = phx.solver.solve_delay_segmented if segmented else phx.solver.solve_delay

    with pytest.raises(ValueError, match="SteadyStateCondition.*history-bound"):
        solve(
            _piecewise_problem(scale=0.0, t1=0.25),
            save_times=jnp.asarray([0.25]),
            solver=phx.solver.Euler(),
            dt0=0.125,
            event=event,
            max_discontinuities=8,
        )


def test_fixed_controller_shortens_a_step_at_propagated_discontinuity() -> None:
    solution = phx.solver.solve_delay(
        _piecewise_problem(),
        save_times=jnp.asarray([0.0, 1.0, 2.0]),
        solver=phx.solver.Euler(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.3,
    )

    assert int(solution.stats["num_tracked_discontinuities"]) >= 2
    assert int(solution.stats["num_accepted_steps"]) == 8
    assert jnp.allclose(solution.states[:, 0], jnp.asarray([1.0, 2.0, 3.36]))


def test_fixed_implicit_delay_solver_uses_explicit_nonlinear_tolerances() -> None:
    delay = 0.2
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: (
            -50.0 * state + 49.0 * jnp.exp(-delay) * memory["lag"]
        ),
        lambda time, args: jnp.exp(-time).reshape((1,)),
        (phx.solver.ConstantDelay("lag", delay),),
        t0=0.0,
        t1=0.5,
    )
    solver = phx.solver.ImplicitEuler(rtol=1e-10, atol=1e-10)
    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.5]),
        solver=solver,
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.005,
        max_steps=128,
    )
    assert jnp.isclose(solution.states[0, 0], jnp.exp(-0.5), atol=2e-3)
    assert solution.stats["controller_mode"] == "fixed"


def test_fixed_history_capacity_counts_only_step_splitting_breakpoints() -> None:
    aligned = phx.solver.fixed_delay_history_capacity(
        1.0,
        0.05,
        breakpoints=jnp.asarray([1.0, 2.0, 3.0]),
        initial_time=0.0,
    )
    split = phx.solver.fixed_delay_history_capacity(
        1.0,
        0.2,
        breakpoints=jnp.asarray([0.35, 0.7]),
        initial_time=0.0,
    )

    assert aligned == 22
    assert split == 9


def test_fixed_delay_solver_rejects_missing_or_noncausal_step_size() -> None:
    common: dict[str, Any] = {
        "save_times": jnp.asarray([1.0]),
        "solver": phx.solver.Euler(),
        "stepsize_controller": phx.solver.ConstantStepSize(),
    }
    boundary = phx.solver.solve_delay(
        _piecewise_problem(t1=1.0),
        dt0=1.0,
        **common,
    )
    assert jnp.isclose(boundary.states[0, 0], 2.0)
    with pytest.raises(ValueError, match="require dt0"):
        phx.solver.solve_delay(_piecewise_problem(), **common)
    with pytest.raises(Exception, match="causal delay step bound"):
        phx.solver.solve_delay(_piecewise_problem(), dt0=1.1, **common)


def test_fixed_delay_solver_rejects_unconstrained_fixed_controller() -> None:
    with pytest.raises(ValueError, match="ConstantStepSize"):
        phx.solver.solve_delay(
            _piecewise_problem(),
            save_times=jnp.asarray([2.0]),
            solver=phx.solver.Euler(),
            stepsize_controller=phx.solver.StepTo(ts=jnp.asarray([0.0, 1.0, 2.0])),
        )


def test_rolling_whole_solve_matches_full_history_with_bounded_storage() -> None:
    problem = _piecewise_problem(t1=4.0)
    times = jnp.linspace(0.0, 4.0, 41)
    common: dict[str, Any] = {
        "save_times": times,
        "solver": phx.solver.Tsit5(),
        "stepsize_controller": phx.solver.ConstantStepSize(),
        "dt0": 0.05,
        "dense": True,
    }
    full = phx.solver.solve_delay(problem, max_steps=128, **common)
    rolling = phx.solver.solve_delay(
        problem,
        history_mode="rolling",
        max_steps=None,
        **common,
    )

    assert jnp.allclose(rolling.states, full.states, rtol=1e-10, atol=1e-10)
    assert rolling.stats["history_mode"] == "rolling"
    assert rolling.stats["history_capacity"] == 22
    assert int(rolling.stats["history_max_occupancy"]) <= 22
    assert int(rolling.stats["num_history_evictions"]) > 0
    assert not bool(rolling.stats["history_capacity_exhausted"])
    assert float(rolling.stats["retained_history_interval"][0]) > 0.0
    assert jnp.allclose(
        rolling.evaluate(jnp.asarray([3.25, 3.75])),
        full.evaluate(jnp.asarray([3.25, 3.75])),
        rtol=1e-10,
        atol=1e-10,
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="available solved interval"):
        rolling.evaluate(jnp.asarray([0.5]))


def test_rolling_and_full_history_overflow_emit_explicit_history_overflow_status() -> (
    None
):
    problem = _piecewise_problem(t1=2.0)
    with pytest.raises(ValueError, match="explicit history_capacity"):
        phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([2.0]),
            history_mode="rolling",
            max_steps=None,
        )

    rolling_overflow = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([2.0]),
        history_mode="rolling",
        history_capacity=1,
        max_steps=None,
    )
    assert bool(rolling_overflow.stats["history_capacity_exhausted"])
    assert rolling_overflow.backend_result == phx.solver.TemporalStatus.HISTORY_OVERFLOW
    with pytest.raises(eqx.EquinoxRuntimeError, match="exhausted history_capacity"):
        phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([2.0]),
            history_mode="rolling",
            history_capacity=1,
            max_steps=None,
            throw=True,
        )

    full_overflow = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([2.0]),
        solver=phx.solver.Euler(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.25,
        history_mode="full",
        history_capacity=2,
        max_steps=16,
    )
    assert bool(full_overflow.stats["history_capacity_exhausted"])
    assert full_overflow.backend_result == phx.solver.TemporalStatus.HISTORY_OVERFLOW


def test_fixed_delay_solver_converges_at_euler_order() -> None:
    def terminal(step: Any) -> Any:
        solution = phx.solver.solve_delay(
            _piecewise_problem(),
            save_times=jnp.asarray([2.0]),
            solver=phx.solver.Euler(),
            stepsize_controller=phx.solver.ConstantStepSize(),
            dt0=step,
        )
        return solution.states[0, 0]

    errors = jnp.asarray(
        [abs(float(terminal(step)) - 3.5) for step in (0.2, 0.1, 0.05, 0.025)]
    )
    orders = jnp.log2(errors[:-1] / errors[1:])
    assert jnp.all(orders > 0.85)


def test_fixed_delay_solver_is_jittable_vectorizable_and_differentiable() -> None:
    def terminal(scale: Any) -> Any:
        solution = phx.solver.solve_delay(
            _piecewise_problem(scale=scale),
            save_times=jnp.asarray([2.0]),
            solver=phx.solver.Heun(),
            stepsize_controller=phx.solver.ConstantStepSize(),
            dt0=0.05,
        )
        return solution.states[0, 0]

    scales = jnp.asarray([0.5, 1.0, 1.5])
    observed = jax.jit(jax.vmap(terminal))(scales)
    expected = _piecewise_exact(jnp.full_like(scales, 2.0), scales)
    assert jnp.allclose(observed, expected, atol=1e-6)
    assert jnp.isclose(jax.grad(terminal)(1.0), 3.0, atol=1e-5)


def test_event_capacity_exceeded_does_not_commit_rejected_event() -> None:
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: jnp.ones_like(state),
        lambda time, args: jnp.zeros((1,), dtype=jnp.float64),
        (phx.solver.ConstantDelay("lag", 0.5),),
        t0=0.0,
        t1=1.0,
    )
    # Crosses zero at t = 0.15, 0.45, 0.75. With maximum_events=1, the first event
    # commits at t = 0.15 (+10.0 reset) and the second at t = 0.45 must fail closed
    # without committing the rejected event step or advancing saves past 0.45.
    event = phx.solver.DifferentialEvent(
        phx.solver.DifferentialEventCondition(
            lambda t, y, args: jnp.sin(jnp.pi * (t - 0.15) / 0.3),
            terminal=False,
            reset=lambda t, y, args: y + jnp.asarray([10.0], dtype=jnp.float64),
        ),
        maximum_events=1,
    )
    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.0, 0.2, 0.5, 1.0], dtype=jnp.float64),
        solver=phx.solver.Euler(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.05,
        event=event,
        dense=True,
        max_steps=64,
    )

    assert solution.backend_result == phx.solver.TemporalStatus.EVENT_CAPACITY_EXCEEDED
    assert bool(solution.event_mask)
    assert jnp.array_equal(
        solution.valid, jnp.asarray([True, True, False, False], dtype=jnp.bool_)
    )
    assert jnp.allclose(solution.states[1, 0], 10.2, atol=1e-10)
    assert solution.interpolation is not None
    assert float(solution.interpolation.final_time) < 0.45


def test_rolling_history_retains_lookback_after_an_interior_event() -> None:
    event = phx.solver.DifferentialEventCondition(
        lambda time, state, args: time - 0.8125, terminal=False
    )

    def terminal(rate: jax.Array) -> jax.Array:
        problem = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: args * memory["lag"],
            lambda time, args: jnp.ones((1,), dtype=jnp.float64),
            (phx.solver.ConstantDelay("lag", 0.625),),
            t0=0.0,
            t1=1.0,
            args=rate,
        )
        solution = phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([1.0], dtype=jnp.float64),
            solver=phx.solver.Euler(),
            stepsize_controller=phx.solver.ConstantStepSize(),
            adjoint=phx.solver.FrozenScheduleReplayAdjoint(),
            dt0=0.25,
            history_mode="rolling",
            history_capacity=5,
            event=event,
            discontinuity_depth=0,
            max_steps=8,
            throw=True,
        )
        return solution.states[0, 0]

    value, gradient = jax.value_and_grad(terminal)(jnp.asarray(1.0, dtype=jnp.float64))
    assert jnp.isclose(value, 2.04296875, rtol=0.0, atol=1e-10)
    assert jnp.isclose(gradient, 1.0859375, rtol=0.0, atol=1e-10)
