#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from typing import assert_never, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import DTypeLike

from phydrax.solver import (
    AbstractDifferentialStepController,
    ClipStepSizeController,
    ConstantStepSize,
    DifferentialProblem,
    Heun,
    PIDController,
    solve_differential,
    StepTo,
    TemporalPrecisionPolicy,
    TemporalStatus,
)
from phydrax.solver._temporal_controllers import DynamicBreakpointController


@pytest.mark.strict_jax
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("kind", ["constant", "step_to", "pid", "clip", "dynamic"])
def test_controller_clips_in_clock_precision(
    kind: Literal["constant", "step_to", "pid", "clip", "dynamic"], backward: bool
) -> None:
    lo, hi = 1.0, 1.0 + 2**-26
    step, jump = lo + 2**-28, hi - 2**-28
    start, end = (hi, lo) if backward else (lo, hi)
    controller: AbstractDifferentialStepController
    match kind:
        case "constant":
            controller = ConstantStepSize(step_ts=(step,), jump_ts=(jump,))
        case "step_to":
            controller = StepTo(ts=(lo, step, hi), jump_ts=(jump,))
        case "pid":
            controller = PIDController(0.0, 1.0, step_ts=(step,), jump_ts=(jump,))
        case "clip":
            controller = ClipStepSizeController(
                PIDController(0.0, 1.0), step_ts=(step,), jump_ts=(jump,)
            )
        case "dynamic":
            controller = DynamicBreakpointController(
                PIDController(0.0, 1.0),
                step_ts=jnp.asarray([step], dtype=jnp.float64),
                jump_ts=jnp.asarray([jump], dtype=jnp.float64),
            )
        case _:
            assert_never(kind)

    t0 = jnp.asarray(start, dtype=jnp.float64)
    t_final = jnp.asarray(end, dtype=jnp.float64)
    state = jnp.ones((1,), dtype=jnp.float32)
    error = jnp.zeros_like(state)
    proposal = controller.init(
        t0, t_final, state, math.copysign(2**-25, end - start), decision_dtype=jnp.float32
    )
    next_t, hit_jump, controller_state = (
        proposal.t1,
        proposal.hit_jump,
        proposal.controller_state,
    )
    targets = (jump, step, end) if backward else (step, jump, end)
    for target in targets:
        assert next_t.dtype == jnp.float64
        assert float(next_t) == target
        assert bool(hit_jump) == (target == jump)
        adapted = controller.adapt_step_size(
            t0,
            next_t,
            state,
            state,
            error,
            controller_state,
            error_order=1,
            t_final=t_final,
        )
        assert bool(adapted.keep_step)
        assert bool(adapted.made_jump) == (target == jump)
        assert adapted.t0_next.dtype == jnp.float64
        assert float(adapted.t0_next) == target
        assert adapted.error_ratio.dtype == jnp.float32
        t0 = adapted.t0_next
        next_t, hit_jump, controller_state = (
            adapted.t1_next,
            adapted.hit_jump,
            adapted.controller_state,
        )


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("clock_dtype", "decision_dtype", "accepted"),
    [(jnp.float64, jnp.float32, True), (jnp.float32, jnp.float64, False)],
)
def test_pid_rounds_error_and_factor_in_decision_precision(
    clock_dtype: DTypeLike, decision_dtype: DTypeLike, accepted: bool
) -> None:
    t0 = jnp.asarray(0.0, dtype=clock_dtype)
    t_final = jnp.asarray(1.0, dtype=clock_dtype)
    state = jnp.ones((1,), dtype=jnp.float64)
    exact_error = 1.0 + 2**-26
    error = jnp.full_like(state, exact_error)
    controller = PIDController(0.0, 1.0)
    proposal = controller.init(t0, t_final, state, 0.25, decision_dtype=decision_dtype)
    result = controller.adapt_step_size(
        t0,
        proposal.t1,
        state,
        state,
        error,
        proposal.controller_state,
        error_order=1,
        t_final=t_final,
    )

    assert bool(result.keep_step) == accepted
    assert result.error_ratio.dtype == jnp.dtype(decision_dtype)
    assert float(result.error_ratio) == (1.0 if accepted else exact_error)
    assert result.t1_next.dtype == jnp.dtype(clock_dtype)
    if accepted:
        assert float(result.t1_next) == 0.25 + 0.25 * float(np.float32(0.9))
    else:
        assert float(result.t1_next) == float(np.float32(0.25 * 0.9 / exact_error))


@pytest.mark.strict_jax
def test_pid_probes_time_dependent_rhs_in_clock_precision() -> None:
    start = jnp.asarray(1.0, dtype=jnp.float64)
    end = jnp.asarray(1.0 + 2**-26, dtype=jnp.float64)
    state = jnp.ones((1,), dtype=jnp.float32)

    def rhs(time: Array, y: Array, _args: None) -> Array:
        slope = jnp.asarray(2**56, dtype=time.dtype)
        value = slope * (time - start.astype(time.dtype))
        return jnp.full_like(y, value.astype(y.dtype))

    controller = PIDController(0.0, 1.0)
    proposal = controller.init(
        start,
        end,
        state,
        None,
        rhs=rhs,
        f0=rhs(start, state, None),
        order=1,
        decision_dtype=jnp.float32,
    )
    # The probe at end gives a derivative change of 2**30 over h0=2**-26.
    # Thus h1 = sqrt(0.01 / 2**56); a rounded probe instead lands on end.
    assert float(proposal.t1) == pytest.approx(1.0 + 0.1 * 2**-28, rel=0, abs=3e-16)


@pytest.mark.parametrize("dt0", [0.0, math.nan, math.inf])
def test_pid_rejects_invalid_explicit_initial_step_under_jit(dt0: float) -> None:
    controller = PIDController(1e-3, 1e-6, dtmin=0.01, dtmax=0.5)
    state = jnp.ones((1,), dtype=jnp.float32)

    @eqx.filter_jit
    def propose(step: Array) -> Array:
        return controller.init(0.0, 1.0, state, step).t1

    with pytest.raises(
        eqx.EquinoxRuntimeError, match="PIDController dt0 must be finite and nonzero"
    ):
        propose(jnp.asarray(dt0, dtype=jnp.float64)).block_until_ready()


@pytest.mark.strict_jax
def test_native_pid_advances_a_short_float64_interval_with_float32_decisions() -> None:
    start, span = 1.0, 2**-26
    saves = np.asarray([start, start + span / 2, start + span], dtype=np.float64)
    problem = DifferentialProblem(
        lambda _time, state, _args: jnp.ones_like(state),
        jnp.zeros((1,), dtype=jnp.float32),
        t0=start,
        t1=start + span,
    )
    solution = solve_differential(
        problem,
        save_times=saves,
        solver=Heun(),
        stepsize_controller=PIDController(1e-3, 1e-6),
        dt0=span / 2,
        max_steps=4,
        precision=TemporalPrecisionPolicy(
            coefficient_dtype="float64", decision_dtype="float32"
        ),
    )

    assert int(solution.backend_result) == int(TemporalStatus.SUCCESS)
    assert solution.times.dtype == jnp.float64
    assert solution.states.dtype == jnp.float32
    np.testing.assert_array_equal(solution.times, saves)
    np.testing.assert_array_equal(solution.states[:, 0], saves - start)


@pytest.mark.strict_jax
def test_outer_jump_resets_both_pid_errors_through_nested_controllers() -> None:
    pid = PIDController(0.0, 1.0, pcoeff=1.0, icoeff=0.0, dcoeff=1.0, safety=1.0)
    controller = ClipStepSizeController(
        DynamicBreakpointController(ClipStepSizeController(pid)), jump_ts=(1.0,)
    )
    state = jnp.ones((1,), dtype=jnp.float64)
    error = jnp.full_like(state, 0.5)
    proposal = controller.init(0.0, 8.0, state, 0.25)
    before_jump = controller.adapt_step_size(
        0.0,
        proposal.t1,
        state,
        state,
        error,
        proposal.controller_state,
        error_order=1,
        t_final=8.0,
    )
    assert not bool(before_jump.made_jump)
    assert bool(before_jump.hit_jump)
    assert float(before_jump.t1_next) == 1.0

    on_jump = controller.adapt_step_size(
        before_jump.t0_next,
        before_jump.t1_next,
        state,
        state,
        error,
        before_jump.controller_state,
        error_order=1,
        t_final=8.0,
    )
    assert bool(on_jump.made_jump)
    after_jump = controller.adapt_step_size(
        on_jump.t0_next,
        on_jump.t1_next,
        state,
        state,
        error,
        on_jump.controller_state,
        error_order=1,
        t_final=8.0,
        made_jump=on_jump.made_jump,
    )

    # The PID factor is e^-2 * prev_error^3 / prev_prev_error. Both memories
    # were 0.5 at the jump and must be reset to 1.0, giving a factor of four.
    actual_dt = float(on_jump.t1_next - on_jump.t0_next)
    assert not bool(after_jump.made_jump)
    assert float(after_jump.t1_next) == pytest.approx(
        float(on_jump.t1_next) + 4.0 * actual_dt, rel=1e-14
    )
