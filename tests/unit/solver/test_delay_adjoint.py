#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx


def _constant_history_terminal(parameters: Any, adjoint: Any) -> Any:
    scale, rate = parameters
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: args * memory["lag"],
        lambda time, args: scale * jnp.ones((1,)),
        (phx.solver.ConstantDelay("lag", 0.8),),
        t0=0.0,
        t1=0.5,
        args=rate,
    )
    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.1, 0.3, 0.5]),
        adjoint=adjoint,
        max_steps=128,
    )
    return jnp.dot(solution.states[:, 0], jnp.asarray([0.2, -0.5, 1.3]))


def test_checkpointed_delay_adjoint_matches_frozen_replay_discrete_gradient() -> None:
    parameters = jnp.asarray([1.2, 0.4])
    checkpointed = jax.grad(
        lambda value: _constant_history_terminal(
            value,
            phx.solver.CheckpointedDelayAdjoint(checkpoints=2),
        )
    )(parameters)
    replay = jax.grad(
        lambda value: _constant_history_terminal(
            value, phx.solver.FrozenScheduleReplayAdjoint()
        )
    )(parameters)

    assert jnp.allclose(checkpointed, replay, rtol=1e-8, atol=1e-9)
    expected_scale = 0.2 * 1.04 - 0.5 * 1.12 + 1.3 * 1.2
    expected_rate = 1.2 * (0.2 * 0.1 - 0.5 * 0.3 + 1.3 * 0.5)
    assert jnp.allclose(
        checkpointed,
        jnp.asarray([expected_scale, expected_rate]),
        rtol=2e-7,
        atol=2e-8,
    )


def test_backsolve_delay_adjoint_through_solve_delay_matches_analytical_gradient() -> (
    None
):
    def loss_fn(parameters: jax.Array, adjoint: Any) -> jax.Array:
        scale, rate = parameters
        problem = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: -0.2 * state + args[1] * memory["lag"],
            lambda time, args: args[0] * jnp.ones((1,)),
            (phx.solver.ConstantDelay("lag", 0.3),),
            t0=0.0,
            t1=0.6,
            args=(scale, rate),
        )
        solution = phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.3, 0.6]),
            adjoint=adjoint,
            rtol=1e-9,
            atol=1e-11,
            max_steps=256,
        )
        return jnp.dot(solution.states[:, 0], jnp.asarray([0.4, 1.0]))

    params = jnp.asarray([1.1, 0.5])
    reference = jax.grad(
        lambda p: loss_fn(p, phx.solver.CheckpointedDelayAdjoint(checkpoints=4))
    )(params)
    backsolve = jax.grad(lambda p: loss_fn(p, phx.solver.BacksolveDelayAdjoint(64, 8)))(
        params
    )

    assert jnp.all(jnp.isfinite(backsolve))
    assert jnp.allclose(backsolve, reference, rtol=2e-2, atol=2e-2)


def test_checkpoint_count_does_not_change_delay_gradient() -> None:
    parameters = jnp.asarray([0.9, -0.2])
    gradients = tuple(
        jax.grad(
            lambda value: _constant_history_terminal(
                value,
                phx.solver.CheckpointedDelayAdjoint(checkpoints=count),
            )
        )(parameters)
        for count in (1, 2, 4)
    )
    assert all(jnp.allclose(gradients[0], gradient) for gradient in gradients[1:])


def test_checkpointed_delay_adjoint_differentiates_trainable_delay() -> None:
    terminal_time = 0.25

    def terminal(lag: Any) -> Any:
        problem = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: memory["lag"],
            lambda time, args: jnp.asarray([time]),
            (phx.solver.ConstantDelay("lag", lag),),
            t0=0.0,
            t1=terminal_time,
        )
        return phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([terminal_time]),
            adjoint=phx.solver.CheckpointedDelayAdjoint(checkpoints=2),
            dt0=0.02,
            max_steps=128,
        ).states[0, 0]

    lag = jnp.asarray(0.5)
    assert jnp.isclose(terminal(lag), 0.5 * terminal_time**2 - lag * terminal_time)
    assert jnp.isclose(jax.grad(terminal)(lag), -terminal_time, atol=2e-9)


def test_checkpointed_delay_adjoint_is_jittable() -> None:
    operation = jax.jit(
        jax.value_and_grad(
            lambda parameters: _constant_history_terminal(
                parameters,
                phx.solver.CheckpointedDelayAdjoint(checkpoints=2),
            )
        )
    )
    value, gradient = operation(jnp.asarray([1.0, 0.3]))
    assert jnp.isfinite(value)
    assert jnp.all(jnp.isfinite(gradient))


def test_checkpointed_delay_adjoint_supports_bounded_rolling_history() -> None:
    def terminal(parameters: Any, history_mode: Any) -> Any:
        scale, rate = parameters
        problem = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: args * memory["lag"],
            lambda time, args: scale * jnp.ones((1,)),
            (phx.solver.ConstantDelay("lag", 0.2),),
            t0=0.0,
            t1=0.5,
            args=rate,
        )
        return phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.1, 0.3, 0.5]),
            solver=phx.solver.Euler(),
            adjoint=phx.solver.CheckpointedDelayAdjoint(checkpoints=2),
            dt0=0.05,
            history_mode=history_mode,
            history_capacity=8 if history_mode == "rolling" else None,
            max_steps=32,
        ).states[:, 0] @ jnp.asarray([0.2, -0.5, 1.3])

    parameters = jnp.asarray([1.2, 0.4])
    rolling = jax.grad(lambda value: terminal(value, "rolling"))(parameters)
    full = jax.grad(lambda value: terminal(value, "full"))(parameters)

    assert jnp.array_equal(rolling, full)


def test_segmented_delay_adjoint_matches_whole_discrete_gradient_and_jits() -> None:
    def terminal(parameters: Any) -> Any:
        scale, rate = parameters
        problem = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: args * memory["lag"],
            lambda time, args: scale * jnp.ones((1,)),
            (phx.solver.ConstantDelay("lag", 0.2),),
            t0=0.0,
            t1=0.5,
            args=rate,
        )
        solution = phx.solver.solve_delay_segmented(
            problem,
            save_times=jnp.asarray([0.1, 0.3, 0.5]),
            solver=phx.solver.Euler(),
            adjoint=phx.solver.SegmentedDelayAdjoint(checkpoints=2, max_segments=4),
            dt0=0.05,
            max_steps_per_segment=3,
        )
        return solution.states[:, 0] @ jnp.asarray([0.2, -0.5, 1.3])

    parameters = jnp.asarray([1.2, 0.4])
    value, gradient = jax.jit(jax.value_and_grad(terminal))(parameters)

    assert jnp.isclose(value, 1.45872)
    assert jnp.allclose(gradient, jnp.asarray([1.2156, 0.6696]))


@pytest.mark.parametrize("max_segments", [0, -1, True, 1.5])
def test_segmented_delay_adjoint_rejects_invalid_segment_bound(max_segments: Any) -> None:
    with pytest.raises((TypeError, ValueError), match="positive|integer"):
        phx.solver.SegmentedDelayAdjoint(max_segments=max_segments)


@pytest.mark.parametrize("checkpoints", [0, -1, True, 1.5])
def test_checkpointed_delay_adjoint_rejects_invalid_checkpoint_count(
    checkpoints: Any,
) -> None:
    with pytest.raises((TypeError, ValueError), match="positive|integer"):
        phx.solver.CheckpointedDelayAdjoint(checkpoints)


def test_frozen_replay_adjoint_matches_checkpointed_and_fd_with_non_terminal_events() -> (
    None
):
    def loss_fn(parameters: jax.Array, adjoint: Any) -> jax.Array:
        scale, rate, jump = parameters
        problem = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: args[0] * memory["lag"],
            lambda time, args: scale * jnp.ones((1,), dtype=jnp.float64),
            (phx.solver.ConstantDelay("lag", 0.8),),
            t0=0.0,
            t1=0.6,
            args=(rate, jump),
        )
        event = phx.solver.DifferentialEvent(
            phx.solver.DifferentialEventCondition(
                lambda t, y, args: y[0] - 1.25,
                terminal=False,
                reset=lambda t, y, args: y + args[1],
            ),
            maximum_events=2,
        )
        solution = phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.1, 0.4, 0.6], dtype=jnp.float64),
            solver=phx.solver.Tsit5(),
            adjoint=adjoint,
            event=event,
            rtol=1e-9,
            atol=1e-11,
            max_steps=128,
        )
        return jnp.dot(
            solution.states[:, 0], jnp.asarray([0.3, 0.7, 1.1], dtype=jnp.float64)
        )

    params = jnp.asarray([1.0, 1.0, 0.5], dtype=jnp.float64)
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
    assert jnp.allclose(grad_rep, grad_cp, rtol=1e-6, atol=1e-7)
    assert jnp.allclose(grad_rep, fd_grad, rtol=1e-4, atol=1e-5)


def test_backsolve_delay_adjoint_supports_vmap_and_traced_endpoints() -> None:
    lag_term = phx.solver.ConstantDelay("lag", 0.3)

    def loss_fn(parameters: jax.Array, adjoint: Any) -> jax.Array:
        scale, rate = parameters
        problem = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: -0.2 * state + args[1] * memory["lag"],
            lambda time, args: args[0] * jnp.ones((1,), dtype=jnp.float64),
            (lag_term,),
            t0=0.0,
            t1=0.6,
            args=(scale, rate),
        )
        solution = phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.3, 0.6], dtype=jnp.float64),
            adjoint=adjoint,
            rtol=1e-9,
            atol=1e-11,
            max_steps=256,
        )
        return jnp.dot(solution.states[:, 0], jnp.asarray([0.4, 1.0], dtype=jnp.float64))

    batch_params = jnp.asarray([[1.1, 0.5], [0.8, -0.3], [1.4, 0.2]], dtype=jnp.float64)
    vmap_grads = jax.vmap(
        jax.grad(lambda p: loss_fn(p, phx.solver.BacksolveDelayAdjoint(64, 8)))
    )(batch_params)
    jit_vmap_grads = jax.jit(
        jax.vmap(jax.grad(lambda p: loss_fn(p, phx.solver.BacksolveDelayAdjoint(64, 8))))
    )(batch_params)
    ref_grads = jax.vmap(
        jax.grad(lambda p: loss_fn(p, phx.solver.CheckpointedDelayAdjoint(checkpoints=4)))
    )(batch_params)
    assert jnp.all(jnp.isfinite(vmap_grads))
    assert jnp.allclose(vmap_grads, jit_vmap_grads, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(jit_vmap_grads, ref_grads, rtol=2e-2, atol=2e-2)

    # Traced t0 / t1 under jax.jit
    horizon_lag = phx.solver.ConstantDelay("lag", 0.25)

    def traced_horizon_loss(rate: jax.Array, t0: jax.Array, t1: jax.Array) -> jax.Array:
        problem = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: -0.15 * state + args * memory["lag"],
            lambda time, args: jnp.ones((1,), dtype=jnp.float64),
            (horizon_lag,),
            t0=t0,
            t1=t1,
            args=rate,
        )
        sol = phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([t1], dtype=jnp.float64),
            adjoint=phx.solver.BacksolveDelayAdjoint(64, 8),
            rtol=1e-9,
            atol=1e-11,
            max_steps=256,
        )
        return sol.states[0, 0]

    g_traced = jax.jit(jax.grad(traced_horizon_loss, argnums=0))(
        jnp.asarray(0.4, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.5, dtype=jnp.float64),
    )
    g_ref = jax.grad(
        lambda r: phx.solver.solve_delay(
            phx.solver.DelayDifferentialProblem(
                lambda time, state, memory, args: -0.15 * state + args * memory["lag"],
                lambda time, args: jnp.ones((1,), dtype=jnp.float64),
                (phx.solver.ConstantDelay("lag", 0.25),),
                t0=0.0,
                t1=0.5,
                args=r,
            ),
            save_times=jnp.asarray([0.5], dtype=jnp.float64),
            adjoint=phx.solver.CheckpointedDelayAdjoint(checkpoints=4),
            rtol=1e-9,
            atol=1e-11,
            max_steps=256,
        ).states[0, 0]
    )(jnp.asarray(0.4, dtype=jnp.float64))
    assert jnp.isfinite(g_traced)
    assert jnp.allclose(g_traced, g_ref, rtol=2e-2, atol=2e-2)

    # Traced ConstantDelay lag raises explicit ValueError (not ConcretizationTypeError)
    @jax.jit
    def traced_delay_run(lag: jax.Array) -> jax.Array:
        problem = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: 0.3 * memory["lag"],
            lambda time, args: jnp.ones((1,), dtype=jnp.float64),
            (phx.solver.ConstantDelay("lag", lag),),
            t0=0.0,
            t1=0.5,
        )
        return phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.5], dtype=jnp.float64),
            adjoint=phx.solver.BacksolveDelayAdjoint(32, 4),
            max_steps=64,
        ).states[0, 0]

    with pytest.raises(ValueError, match="concrete"):
        traced_delay_run(jnp.asarray(0.25, dtype=jnp.float64))


def test_backsolve_delay_adjoint_rejects_stochastic_segmented_and_jump_solvers() -> None:
    backsolve = phx.solver.BacksolveDelayAdjoint(32, 4)
    det_problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: 0.2 * memory["lag"],
        lambda time, args: jnp.ones((1,), dtype=jnp.float64),
        (phx.solver.ConstantDelay("lag", 0.25),),
        t0=0.0,
        t1=0.5,
    )
    stoch_problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: 0.2 * memory["lag"],
        lambda time, args: jnp.ones((1,), dtype=jnp.float64),
        (phx.solver.ConstantDelay("lag", 0.25),),
        t0=0.0,
        t1=0.5,
        wiener_terms=(
            phx.solver.DelayWienerTerm(
                "driver",
                lambda time, state, memory, args: 0.1 * jnp.ones((1, 1)),
                (1,),
                structure="additive",
                basis_id="backsolve-reject",
            ),
        ),
    )
    realization = phx.stochastic.WienerRealization(
        jr.key(1),
        (1,),
        support=(0.0, 0.5),
        tolerance=1e-4,
        noise_id=stoch_problem.noise_id,
    )

    with pytest.raises(ValueError, match="BacksolveDelayAdjoint"):
        phx.solver.solve_delay(
            stoch_problem,
            save_times=jnp.asarray([0.5], dtype=jnp.float64),
            realization=realization,
            dt0=0.1,
            adjoint=backsolve,
        )

    with pytest.raises(ValueError, match="BacksolveDelayAdjoint"):
        phx.solver.solve_delay_segmented(
            det_problem,
            save_times=jnp.asarray([0.5], dtype=jnp.float64),
            solver=phx.solver.Euler(),
            dt0=0.1,
            max_steps_per_segment=4,
            adjoint=backsolve,
        )

    jump_problem = phx.solver.JumpDelayProblem(
        det_problem,
        lambda time, state, memory, channel, mark, args: state + mark,
        mark_shape=(1,),
    )
    events = phx.stochastic.JumpEventBatch(
        jnp.asarray([0.25], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([[0.5]], dtype=jnp.float64),
        jnp.asarray([True], dtype=jnp.bool_),
        jnp.asarray(0, dtype=jnp.int32),
        mark_shape=(1,),
    )
    with pytest.raises(ValueError, match="BacksolveDelayAdjoint"):
        phx.solver.solve_jump_delay(
            jump_problem,
            events,
            save_times=jnp.asarray([0.5], dtype=jnp.float64),
            solver=phx.solver.Euler(),
            dt0=0.1,
            adjoint=backsolve,
        )
