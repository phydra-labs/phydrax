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


def _events(times: Any, marks: Any, *, capacity: Any = 3) -> Any:
    count = len(times)
    padded_times = jnp.full((capacity,), jnp.nan).at[:count].set(jnp.asarray(times))
    channels = jnp.full((capacity,), -1, dtype=jnp.int32).at[:count].set(0)
    padded_marks = jnp.zeros((capacity, 1)).at[:count, 0].set(jnp.asarray(marks))
    valid = jnp.zeros((capacity,), dtype=jnp.bool_).at[:count].set(True)
    return phx.stochastic.JumpEventBatch(
        padded_times,
        channels,
        padded_marks,
        valid,
        jnp.asarray(0, dtype=jnp.int32),
        mark_shape=(1,),
    )


def test_jump_delay_contracts() -> None:
    base = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: jnp.zeros_like(state),
        lambda time, args: jnp.ones((1,)),
        (phx.solver.ConstantDelay("lag", 0.2),),
        t0=0.0,
        t1=1.0,
    )
    problem = phx.solver.JumpDelayProblem(
        base,
        lambda time, state, memory, channel, mark, args: state + mark + memory["lag"],
        mark_shape=(1,),
    )
    solution = phx.solver.solve_jump_delay(
        problem,
        _events([0.3, 0.6], [2.0, -1.0]),
        save_times=jnp.asarray([0.0, 0.3, 0.4, 0.6, 1.0]),
        solver=phx.solver.Euler(),
        dt0=0.05,
        dense=True,
        max_steps=32,
    )

    assert jnp.array_equal(solution.states[:, 0], jnp.asarray([1.0, 4.0, 4.0, 7.0, 7.0]))
    assert jnp.array_equal(
        solution.evaluate(jnp.asarray([0.3, 0.6]), left=True)[:, 0],
        jnp.asarray([1.0, 4.0]),
    )
    assert jnp.array_equal(
        solution.evaluate(jnp.asarray([0.3, 0.6]), left=False)[:, 0],
        jnp.asarray([4.0, 7.0]),
    )
    resolved = solution.backend_result.events
    assert jnp.array_equal(resolved.pre_states[:, 0], jnp.asarray([1.0, 4.0, 0.0]))
    assert jnp.array_equal(resolved.post_states[:, 0], jnp.asarray([4.0, 7.0, 0.0]))
    assert int(solution.stats["num_jumps"]) == 2
    assert solution.metadata["backend"] == "backend:native"
    assert solution.metadata["jump_side_convention"] == "right-continuous"

    base = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: memory["lag"],
        lambda time, args: jnp.ones((1,)),
        (phx.solver.ConstantDelay("lag", 0.5),),
        t0=0.0,
        t1=0.2,
    )
    problem = phx.solver.JumpDelayProblem(
        base,
        lambda time, state, memory, channel, mark, args: state + mark,
        mark_shape=(1,),
    )
    solution = phx.solver.solve_jump_delay(
        problem,
        _events([], []),
        save_times=jnp.asarray([0.0, 0.2]),
        solver=phx.solver.Euler(),
        dt0=0.05,
        max_steps=16,
    )

    assert jnp.allclose(solution.states[:, 0], jnp.asarray([1.0, 1.2]))
    assert int(solution.stats["num_jumps"]) == 0

    base = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: jnp.zeros_like(state),
        lambda time, args: jnp.ones((1,)),
        (phx.solver.ConstantDelay("lag", 0.2),),
        t0=0.0,
        t1=1.0,
    )
    problem = phx.solver.JumpDelayProblem(
        base,
        lambda time, state, memory, channel, mark, args: state,
        mark_shape=(1,),
    )

    for schedule in (_events([0.0], [1.0]), _events([0.7, 0.4], [1.0, 1.0])):
        with pytest.raises(
            (ValueError, eqx.EquinoxRuntimeError), match="strictly increasing"
        ):
            phx.solver.solve_jump_delay(
                problem,
                schedule,
                save_times=jnp.asarray([1.0]),
                solver=phx.solver.Euler(),
                dt0=0.05,
            )

    noise = phx.solver.DelayWienerTerm(
        "driver",
        lambda time, state, memory, args: 0.2 * jnp.ones(state.shape + (1,)),
        (1,),
        structure="additive",
        basis_id="jump-delay-wiener",
    )
    base = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: jnp.zeros_like(state),
        lambda time, args: jnp.ones((1,)),
        (phx.solver.ConstantDelay("lag", 0.2),),
        t0=0.0,
        t1=1.0,
        wiener_terms=(noise,),
    )
    problem = phx.solver.JumpDelayProblem(
        base,
        lambda time, state, memory, channel, mark, args: state + mark,
        mark_shape=(1,),
    )
    realization = phx.stochastic.WienerRealization(
        jr.key(43),
        (1,),
        support=(0.0, 1.0),
        tolerance=1e-5,
        noise_id=base.noise_id,
    )
    times = jnp.asarray([0.0, 0.3, 0.6, 1.0])
    solution = phx.solver.solve_jump_delay(
        problem,
        _events([0.3, 0.6], [0.5, -0.2]),
        save_times=times,
        realization=realization,
        solver=phx.solver.Euler(),
        dt0=0.05,
        max_steps=32,
    )
    increments = realization.increments(
        jnp.zeros(times.shape), times, dtype=solution.states.dtype
    )[..., 0]
    cumulative_jumps = jnp.asarray([0.0, 0.5, 0.3, 0.3])
    expected = 1.0 + 0.2 * increments + cumulative_jumps

    assert jnp.allclose(solution.states[:, 0], expected, rtol=0.0, atol=5e-9)
    assert solution.realization is realization
    assert solution.metadata["driver_family"] == "wiener-plus-finite-activity-jump"


def test_jump_delay_supports_jit_and_vmap_across_event_schedules() -> None:
    base = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: jnp.zeros_like(state),
        lambda time, args: jnp.ones((1,)),
        (phx.solver.ConstantDelay("lag", 0.2),),
        t0=0.0,
        t1=1.0,
    )
    problem = phx.solver.JumpDelayProblem(
        base,
        lambda time, state, memory, channel, mark, args: state + mark + memory["lag"],
        mark_shape=(1,),
    )

    def run_for_marks(m1: jax.Array, m2: jax.Array) -> jax.Array:
        events = phx.stochastic.JumpEventBatch(
            jnp.asarray([0.3, 0.6, jnp.nan]),
            jnp.asarray([0, 0, -1], dtype=jnp.int32),
            jnp.stack((m1, m2, jnp.asarray(0.0)))[:, None],
            jnp.asarray([True, True, False], dtype=jnp.bool_),
            jnp.asarray(0, dtype=jnp.int32),
            mark_shape=(1,),
        )
        return phx.solver.solve_jump_delay(
            problem,
            events,
            save_times=jnp.asarray([0.0, 0.3, 0.6, 1.0]),
            solver=phx.solver.Euler(),
            dt0=0.05,
            max_steps=32,
        ).states[:, 0]

    compiled = jax.jit(run_for_marks)(jnp.asarray(2.0), jnp.asarray(-1.0))
    assert jnp.allclose(compiled, jnp.asarray([1.0, 4.0, 7.0, 7.0]))

    m1s = jnp.asarray([1.0, 2.0, 3.0])
    m2s = jnp.asarray([0.5, -1.0, 0.0])
    batched = jax.jit(jax.vmap(run_for_marks))(m1s, m2s)
    # y(0.3+) = 1 + m1 + 1 = 2 + m1; y(0.6+) = (2 + m1) + m2 + (2 + m1) = 4 + 2*m1 + m2
    expected = jnp.stack(
        (jnp.ones_like(m1s), 2.0 + m1s, 4.0 + 2.0 * m1s + m2s, 4.0 + 2.0 * m1s + m2s),
        axis=-1,
    )
    assert jnp.allclose(batched, expected)


def test_jump_delay_frozen_replay_adjoint_matches_checkpointed_and_fd() -> None:
    def loss_fn(params: jax.Array, adjoint: Any) -> jax.Array:
        drift_rate, m1, m2 = params
        base = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: args * memory["lag"],
            lambda time, args: jnp.ones((1,), dtype=jnp.float64),
            (phx.solver.ConstantDelay("lag", 0.2),),
            t0=0.0,
            t1=1.0,
            args=drift_rate,
        )
        problem = phx.solver.JumpDelayProblem(
            base,
            lambda time, state, memory, channel, mark, args: (
                state + mark + 0.5 * memory["lag"]
            ),
            mark_shape=(1,),
        )
        events = phx.stochastic.JumpEventBatch(
            jnp.asarray([0.3, 0.6, jnp.nan], dtype=jnp.float64),
            jnp.asarray([0, 0, -1], dtype=jnp.int32),
            jnp.stack((m1, m2, jnp.asarray(0.0, dtype=jnp.float64)))[:, None],
            jnp.asarray([True, True, False], dtype=jnp.bool_),
            jnp.asarray(0, dtype=jnp.int32),
            mark_shape=(1,),
        )
        sol = phx.solver.solve_jump_delay(
            problem,
            events,
            save_times=jnp.asarray([0.2, 0.5, 1.0], dtype=jnp.float64),
            solver=phx.solver.Tsit5(),
            adjoint=adjoint,
            rtol=1e-9,
            atol=1e-11,
            max_steps=128,
        )
        return jnp.dot(sol.states[:, 0], jnp.asarray([0.25, 0.5, 1.0], dtype=jnp.float64))

    params = jnp.asarray([0.4, 1.5, -0.75], dtype=jnp.float64)
    val_cp, grad_cp = jax.value_and_grad(
        lambda p: loss_fn(p, phx.solver.CheckpointedDelayAdjoint(checkpoints=4))
    )(params)
    val_rep, grad_rep = jax.value_and_grad(
        lambda p: loss_fn(p, phx.solver.FrozenScheduleReplayAdjoint())
    )(params)

    eps = 1e-6
    fd_grad = jnp.asarray(
        [
            (
                loss_fn(
                    params.at[i].add(eps),
                    phx.solver.CheckpointedDelayAdjoint(checkpoints=4),
                )
                - loss_fn(
                    params.at[i].add(-eps),
                    phx.solver.CheckpointedDelayAdjoint(checkpoints=4),
                )
            )
            / (2.0 * eps)
            for i in range(3)
        ],
        dtype=jnp.float64,
    )

    assert jnp.allclose(val_rep, val_cp, rtol=1e-9, atol=1e-9)
    assert jnp.allclose(grad_rep, grad_cp, rtol=1e-7, atol=1e-8)
    assert jnp.allclose(grad_rep, fd_grad, rtol=1e-4, atol=1e-5)


def test_prescribed_jump_waits_for_exact_time_in_forward_and_replay() -> None:
    step_time = 0.25
    gap = 2.0**-50
    jump_time = step_time + gap
    times = jnp.asarray([step_time, jump_time], dtype=jnp.float64)
    events = _events([jump_time], [1.0])

    # The short step contributes to the jump state only if replay starts it
    # at the same clock time as the forward solve.
    def loss(rate: jax.Array) -> tuple[jax.Array, jax.Array]:
        base = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: jnp.where(
                time == step_time,
                jnp.full_like(state, args / gap),
                jnp.zeros_like(state),
            ),
            lambda time, args: jnp.zeros((1,), dtype=jnp.float64),
            (phx.solver.ConstantDelay("lag", 0.5),),
            t0=0.0,
            t1=0.5,
            args=rate,
        )
        problem = phx.solver.JumpDelayProblem(
            base,
            lambda time, state, memory, channel, mark, args: state + mark,
            mark_shape=(1,),
        )
        solution = phx.solver.solve_jump_delay(
            problem,
            events,
            save_times=times,
            solver=phx.solver.Euler(),
            stepsize_controller=phx.solver.ConstantStepSize(),
            adjoint=phx.solver.FrozenScheduleReplayAdjoint(),
            dt0=step_time,
            discontinuity_depth=0,
            max_steps=8,
        )
        return solution.states[1, 0], solution.states[0, 0]

    (post_jump, before_jump), gradient = jax.value_and_grad(loss, has_aux=True)(
        jnp.asarray(1.0, dtype=jnp.float64)
    )
    assert before_jump == 0.0
    assert post_jump == 2.0
    assert gradient == 1.0
