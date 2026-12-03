#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for Wave 2 native delay foundation modules."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from jax import Array

import phydrax as phx
from phydrax._differentiation import DerivativeRoute
from phydrax._numerics._checkpointed_scan import (
    AdaptiveReplayPreparationPolicy,
    prepare_replay_schedule,
)
from phydrax._numerics._online_checkpoint import write_once
from phydrax.metrix import SpecialOrthogonalStateGeometry
from phydrax.nonlinear import (
    AbstractNonlinearMethod,
    Bisection,
    Brent,
    Chord,
    implicit_root_result,
    NewtonKrylov,
    NewtonTrustRegion,
    NonlinearSystemProblem,
    NonlinearTermination,
    TOMS748,
)
from phydrax.solver._delay import (
    ConstantDelay,
    DistributedDelay,
    FunctionalDelay,
    NeutralDelayProblem,
    StateDependentDelay,
)
from phydrax.solver._delay_adjoint import (
    CheckpointedDelayAdjoint,
    delay_adjoint_route,
    delay_differentiation_evidence,
    resolve_delay_adjoint,
    SegmentedDelayAdjoint,
)
from phydrax.solver._delay_capabilities import (
    AcceptedStochasticDelayInterpolation,
    BacksolveDelayAdjoint,
)
from phydrax.solver._delay_discontinuity import (
    constant_discontinuity_schedule,
    DiscontinuitySchedule,
    DynamicDiscontinuityState,
    localize_state_dependent_discontinuity,
    neutral_discontinuity_times,
    StateDependentDiscontinuityTracker,
)
from phydrax.solver._delay_history import (
    DelayDenseInterpolation,
    DelayHistoryView,
    DenseDelayHistory,
    EmptyDelayHistory,
    interpolation_derivative_supported,
    RollingDelayHistory,
    StochasticDelayInterpolationContext,
    StochasticDelayLocalData,
    StochasticDelayLocalInterpolation,
)
from phydrax.solver._temporal_adjoint import (
    AbstractTemporalAdjoint,
    BacksolveAdjoint,
    ForwardModeAdjoint,
    FrozenScheduleReplayAdjoint,
    ImplicitAdjoint,
    OnlineBinomialAdjoint,
)
from phydrax.solver._temporal_interpolation import (
    LocalLinearInterpolation,
    PolynomialRKInterpolation,
    ThirdOrderHermiteInterpolation,
)
from phydrax.stochastic._brownian_tree import VirtualBrownianTree


# ---------------------------------------------------------------------------
# 1. NeutralDelayProblem: native recovery solver & unlocked non-constant delays
# ---------------------------------------------------------------------------


def test_neutral_delay_problem_uses_native_nonlinear_recovery_and_fingerprint() -> None:
    def neutral_fn(time: Array, memory: Any, args: Any) -> Array:
        del time, args
        return 0.25 * memory["lag"]

    def endpoint_fn(time: Array, state: Array, memory: Any, args: Any) -> Array:
        del time, memory, args
        return 0.1 * jnp.sin(state)

    def differential(time: Array, state: Array, memory: Any, args: Any) -> Array:
        del time, args
        return -state + memory["lag"]

    def history(time: Array, args: Any) -> Array:
        del args
        return jnp.asarray([jnp.exp(0.2 * time), jnp.cos(time)], dtype=jnp.float64)

    default_problem = NeutralDelayProblem(
        neutral_fn,
        differential,
        history,
        (ConstantDelay("lag", 0.5),),
        endpoint_neutral=endpoint_fn,
        t0=0.0,
        t1=1.0,
    )
    assert isinstance(default_problem.recovery_solver, AbstractNonlinearMethod)
    assert isinstance(default_problem.recovery_solver, NewtonKrylov)
    assert default_problem.recovery_solver.capabilities.jit
    assert isinstance(default_problem.recovery_termination, NonlinearTermination)
    assert default_problem.recovery_termination.relative_residual == 1e-8
    assert default_problem.recovery_termination.absolute_residual == 1e-10
    assert default_problem.recovery_termination.maximum_steps == 64
    assert default_problem.implicit_recovery

    duplicate = NeutralDelayProblem(
        neutral_fn,
        differential,
        history,
        (ConstantDelay("lag", 0.5),),
        endpoint_neutral=endpoint_fn,
        t0=0.0,
        t1=1.0,
    )
    assert duplicate.problem_id == default_problem.problem_id

    alt_solver_problem = NeutralDelayProblem(
        neutral_fn,
        differential,
        history,
        (ConstantDelay("lag", 0.5),),
        endpoint_neutral=endpoint_fn,
        recovery_solver=NewtonTrustRegion(),
        t0=0.0,
        t1=1.0,
    )
    alt_term_problem = NeutralDelayProblem(
        neutral_fn,
        differential,
        history,
        (ConstantDelay("lag", 0.5),),
        endpoint_neutral=endpoint_fn,
        recovery_termination=NonlinearTermination(
            relative_residual=1e-10,
            absolute_residual=1e-12,
            maximum_steps=32,
        ),
        t0=0.0,
        t1=1.0,
    )
    assert alt_solver_problem.problem_id != default_problem.problem_id
    assert alt_term_problem.problem_id != default_problem.problem_id
    assert alt_solver_problem.problem_id != alt_term_problem.problem_id

    def recover_state(target_transformed: Array) -> Array:
        prob = NonlinearSystemProblem(
            lambda y, rhs: y - 0.1 * jnp.sin(y) - rhs,
            problem_id="neutral-endpoint-recovery",
        )
        res = implicit_root_result(
            prob,
            target_transformed,
            method=default_problem.recovery_solver,
            termination=default_problem.recovery_termination,
            args=target_transformed,
        )
        return res.state

    recovered = jax.jit(recover_state)(default_problem.transformed_initial_state)
    batched = jax.jit(jax.vmap(recover_state))(
        jnp.stack(
            (
                default_problem.transformed_initial_state,
                default_problem.transformed_initial_state + 0.5,
            )
        )
    )
    grad_val = jax.jit(jax.grad(lambda z: jnp.sum(recover_state(z))))(
        default_problem.transformed_initial_state
    )
    assert jnp.allclose(
        recovered - 0.1 * jnp.sin(recovered),
        default_problem.transformed_initial_state,
        atol=1e-10,
    )
    assert batched.shape == (2, 2)
    assert jnp.allclose(grad_val, 1.0 / (1.0 - 0.1 * jnp.cos(recovered)), rtol=1e-6)


def test_neutral_delay_problem_unlocks_state_dependent_distributed_and_functional() -> (
    None
):
    def history(time: Array, args: Any) -> Array:
        del args
        return jnp.asarray([1.0 + time], dtype=jnp.float64)

    sd_bounded = StateDependentDelay(
        "sd_lag",
        lambda t, y, _a: 0.25 + 0.05 * jnp.tanh(y[0]),
        minimum_delay=0.1,
        maximum_delay=0.5,
    )
    sd_unbounded = StateDependentDelay(
        "sd_unbounded",
        lambda t, y, _a: 0.2 + 0.1 * y[0] * y[0],
        minimum_delay=0.1,
    )
    dist = DistributedDelay(
        "dist_lag",
        lambda t, lag, y, _a: jnp.asarray(1.0, dtype=jnp.float64),
        (0.1, 0.5),
    )
    func = FunctionalDelay(
        "func_lag",
        lambda t, y, win, _a: 0.5 * (win.value(0.2) + win.value(0.4)),
        (0.1, 0.6),
    )

    combined = NeutralDelayProblem(
        lambda t, mem, _a: (
            0.2 * mem["sd_lag"] + 0.3 * mem["dist_lag"] + 0.1 * mem["func_lag"]
        ),
        lambda t, y, mem, _a: -y + mem["sd_lag"] + mem["dist_lag"],
        history,
        (sd_bounded, dist, func),
        t0=0.0,
        t1=1.0,
    )
    assert combined.has_state_dependent_delays
    assert combined.has_distributed_delays
    assert combined.has_functional_delays
    assert combined.maximum_delay is not None
    assert jnp.isclose(combined.maximum_delay, 0.6)

    # Exact initial values at t0 = 0, y(0) = 1:
    # sd_lag(0, 1) = 0.25 + 0.05*tanh(1) -> y(-sd_lag) = 1 - sd_lag
    # dist_lag: int_{0.1}^{0.5} (1 - s) ds = [s - s^2/2]_{0.1}^{0.5} = 0.375 - 0.095 = 0.28
    # func_lag: 0.5 * ((1 - 0.2) + (1 - 0.4)) = 0.7
    expected_sd = 1.0 - (0.25 + 0.05 * jnp.tanh(1.0))
    expected_dist = 0.28
    expected_func = 0.7
    expected_transformed = 1.0 - (
        0.2 * expected_sd + 0.3 * expected_dist + 0.1 * expected_func
    )
    assert jnp.allclose(
        combined.transformed_initial_state,
        jnp.asarray([expected_transformed], dtype=jnp.float64),
        atol=1e-12,
    )

    unbounded_problem = NeutralDelayProblem(
        lambda t, mem, _a: 0.1 * mem["sd_unbounded"],
        lambda t, y, mem, _a: -y + mem["sd_unbounded"],
        history,
        (sd_unbounded,),
        t0=0.0,
        t1=1.0,
    )
    assert unbounded_problem.has_state_dependent_delays
    assert not unbounded_problem.has_distributed_delays
    assert unbounded_problem.maximum_delay is None


def test_neutral_delay_problem_validation_and_pytree_transforms() -> None:
    def hist(t: Array, a: Any) -> Array:
        return a * jnp.ones((1,), dtype=jnp.float64)

    with pytest.raises(ValueError, match="DerivativeDelay"):
        NeutralDelayProblem(
            lambda t, mem, a: mem["d"],
            lambda t, y, mem, a: y,
            hist,
            (phx.solver.DerivativeDelay("d", ConstantDelay("c", 0.2)),),
            history_derivative=lambda t, a: jnp.zeros((1,), dtype=jnp.float64),
            t0=0.0,
            t1=1.0,
            args=1.0,
        )

    with pytest.raises(ValueError, match="JIT execution"):
        NeutralDelayProblem(
            lambda t, mem, a: 0.1 * mem["c"],
            lambda t, y, mem, a: y,
            hist,
            (ConstantDelay("c", 0.2),),
            recovery_solver=Chord(),
            t0=0.0,
            t1=1.0,
            args=1.0,
        )

    with pytest.raises(TypeError, match="AbstractNonlinearMethod"):
        NeutralDelayProblem(
            lambda t, mem, a: 0.1 * mem["c"],
            lambda t, y, mem, a: y,
            hist,
            (ConstantDelay("c", 0.2),),
            recovery_solver="not-a-solver",  # ty: ignore[invalid-argument-type]
            t0=0.0,
            t1=1.0,
            args=1.0,
        )

    with pytest.raises(TypeError, match="NonlinearTermination"):
        NeutralDelayProblem(
            lambda t, mem, a: 0.1 * mem["c"],
            lambda t, y, mem, a: y,
            hist,
            (ConstantDelay("c", 0.2),),
            recovery_termination="bad",  # ty: ignore[invalid-argument-type]
            t0=0.0,
            t1=1.0,
            args=1.0,
        )

    def build_transformed(scale: Array) -> Array:
        problem = NeutralDelayProblem(
            lambda t, mem, a: 0.25 * mem["sd"],
            lambda t, y, mem, a: -y,
            lambda t, a: a * (1.0 + t) * jnp.ones((1,), dtype=jnp.float64),
            (
                StateDependentDelay(
                    "sd", lambda t, y, a: 0.2 + 0.0 * y[0], minimum_delay=0.1
                ),
            ),
            t0=0.0,
            t1=1.0,
            args=scale,
        )
        return problem.transformed_initial_state[0]

    vals = jax.jit(jax.vmap(build_transformed))(
        jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64)
    )
    assert jnp.allclose(vals, jnp.asarray([0.8, 1.6, 2.4], dtype=jnp.float64))
    assert jnp.isclose(jax.grad(build_transformed)(jnp.float64(2.0)), 0.8)


# ---------------------------------------------------------------------------
# 2. Native Delay History & Path-Consistent SDDE Interpolation
# ---------------------------------------------------------------------------


def test_dense_history_supports_native_linear_hermite_and_polynomial_rk() -> None:
    # Cubic polynomial y(t) = t^3 - 2*t^2 + 3*t + 1 on [0, 1] and [1, 2]
    def poly(t: Array) -> Array:
        return jnp.asarray([t**3 - 2.0 * t**2 + 3.0 * t + 1.0], dtype=jnp.float64)

    def dpoly(t: Array) -> Array:
        return jnp.asarray([3.0 * t**2 - 4.0 * t + 3.0], dtype=jnp.float64)

    seg0 = ThirdOrderHermiteInterpolation(
        0.0,
        1.0,
        poly(jnp.float64(0.0)),
        poly(jnp.float64(1.0)),
        dpoly(jnp.float64(0.0)),
        dpoly(jnp.float64(1.0)),
    )
    seg1 = ThirdOrderHermiteInterpolation(
        1.0,
        2.0,
        poly(jnp.float64(1.0)),
        poly(jnp.float64(2.0)),
        dpoly(jnp.float64(1.0)),
        dpoly(jnp.float64(2.0)),
    )
    hermite_hist = DenseDelayHistory.allocate(
        time=0.0,
        dense_info_structure=seg0.to_local_data(),
        capacity=4,
        interpolation_cls=ThirdOrderHermiteInterpolation,
    )
    hermite_hist = hermite_hist.append_interpolation(seg0).append_interpolation(seg1)
    qs = jnp.asarray([0.0, 0.35, 1.0, 1.65, 2.0], dtype=jnp.float64)
    assert jnp.allclose(hermite_hist.values(qs), jax.vmap(poly)(qs), atol=1e-13)
    assert jnp.allclose(hermite_hist.derivatives(qs), jax.vmap(dpoly)(qs), atol=1e-13)

    # Degree-4 PolynomialRKInterpolation on [0, 1]: y(theta) = 1 + 2*theta - theta^2 + 0.5*theta^3 + 0.25*theta^4
    coeffs = jnp.asarray([[1.0], [2.0], [-1.0], [0.5], [0.25]], dtype=jnp.float64)
    rk_seg = PolynomialRKInterpolation(0.0, 1.0, coeffs)
    rk_hist = DenseDelayHistory.allocate(
        time=0.0,
        dense_info_structure=rk_seg.to_local_data(),
        capacity=2,
        interpolation_cls=PolynomialRKInterpolation,
    ).append_interpolation(rk_seg)
    t_test = jnp.asarray(0.4, dtype=jnp.float64)
    expected_y = 1.0 + 2.0 * t_test - t_test**2 + 0.5 * t_test**3 + 0.25 * t_test**4
    expected_dy = 2.0 - 2.0 * t_test + 1.5 * t_test**2 + t_test**3
    assert jnp.allclose(rk_hist.evaluate(t_test), jnp.asarray([expected_y]), atol=1e-14)
    assert jnp.allclose(
        rk_hist.derivative(t_test), jnp.asarray([expected_dy]), atol=1e-14
    )

    assert interpolation_derivative_supported(LocalLinearInterpolation)
    assert interpolation_derivative_supported(ThirdOrderHermiteInterpolation)
    assert interpolation_derivative_supported(PolynomialRKInterpolation)
    assert not interpolation_derivative_supported(StochasticDelayLocalInterpolation)


def test_exact_repeated_jump_knots_have_zero_ulp_gap() -> None:
    template = (
        jax.ShapeDtypeStruct((1,), jnp.float64),
        jax.ShapeDtypeStruct((1,), jnp.float64),
    )
    # Explicit repeated zero-width jump knot at t = 0.5: [0, 0.5] (0->1), [0.5, 0.5] (5->5), [0.5, 1.0] (5->7)
    dense = DenseDelayHistory.allocate(
        time=0.0,
        dense_info_structure=template,
        capacity=4,
        interpolation_cls=LocalLinearInterpolation,
    )
    rolling = RollingDelayHistory.allocate(
        time=0.0,
        dense_info_structure=template,
        capacity=4,
        interpolation_cls=LocalLinearInterpolation,
        maximum_lag=2.0,
    )
    segments = (
        (0.0, 0.5, (jnp.asarray([0.0]), jnp.asarray([1.0]))),
        (0.5, 0.5, (jnp.asarray([5.0]), jnp.asarray([5.0]))),
        (0.5, 1.0, (jnp.asarray([5.0]), jnp.asarray([7.0]))),
    )
    for t0, t1, payload in segments:
        dense = dense.append(t0, t1, payload)
        rolling = rolling.append(t0, t1, payload)

    knot = jnp.asarray(0.5, dtype=jnp.float64)
    for hist in (dense, rolling):
        assert jnp.allclose(hist.evaluate(knot, left=True), jnp.asarray([1.0]), atol=0.0)
        assert jnp.allclose(hist.evaluate(knot, left=False), jnp.asarray([5.0]), atol=0.0)
        # Slopes are 2.0 on [0, 0.5] and 4.0 on [0.5, 1.0]
        assert jnp.allclose(
            hist.derivative(knot, left=True), jnp.asarray([2.0]), atol=1e-14
        )
        assert jnp.allclose(
            hist.derivative(knot, left=False), jnp.asarray([4.0]), atol=1e-14
        )

    # Terminal repeated jump knot [0.0, 0.5] -> [0.5, 0.5] with no following step yet
    term_dense = DenseDelayHistory.allocate(
        time=0.0,
        dense_info_structure=template,
        capacity=2,
        interpolation_cls=LocalLinearInterpolation,
    )
    term_dense = term_dense.append(0.0, 0.5, (jnp.asarray([0.0]), jnp.asarray([1.0])))
    term_dense = term_dense.append(0.5, 0.5, (jnp.asarray([5.0]), jnp.asarray([5.0])))
    assert jnp.allclose(
        term_dense.evaluate(knot, left=True), jnp.asarray([1.0]), atol=0.0
    )
    assert jnp.allclose(
        term_dense.evaluate(knot, left=False), jnp.asarray([5.0]), atol=0.0
    )


def test_rolling_history_eviction_overflow_and_visible_end() -> None:
    template = (
        jax.ShapeDtypeStruct((1,), jnp.float64),
        jax.ShapeDtypeStruct((1,), jnp.float64),
    )
    rolling = RollingDelayHistory.allocate(
        time=0.0,
        dense_info_structure=template,
        capacity=3,
        interpolation_cls=LocalLinearInterpolation,
        maximum_lag=1.0,
    )
    for start in (0.0, 0.4, 0.8, 1.2, 1.6):
        end = start + 0.4
        rolling = rolling.append(start, end, (jnp.asarray([start]), jnp.asarray([end])))
    assert int(rolling.start) != 0
    assert int(rolling.num_evictions) == 2
    assert int(rolling.max_size) == 3
    assert not bool(rolling.overflowed)
    assert rolling.allocated_bytes > 0
    lo, hi = rolling.retained_interval
    assert jnp.isclose(lo, 0.8)
    assert jnp.isclose(hi, 2.0)
    assert jnp.allclose(
        rolling.values(jnp.asarray([0.9, 1.4, 1.9], dtype=jnp.float64))[:, 0],
        jnp.asarray([0.9, 1.4, 1.9], dtype=jnp.float64),
    )

    truncated = rolling.append(
        2.0,
        2.4,
        (jnp.asarray([2.0]), jnp.asarray([2.4])),
        committed_end=2.25,
    )
    assert jnp.isclose(truncated.retained_interval[1], 2.25)
    assert jnp.allclose(
        truncated.evaluate(jnp.asarray(2.25, dtype=jnp.float64)),
        jnp.asarray([2.25], dtype=jnp.float64),
    )

    # Overflow when lag prevents eviction
    overflow_hist = RollingDelayHistory.allocate(
        time=0.0,
        dense_info_structure=template,
        capacity=2,
        interpolation_cls=LocalLinearInterpolation,
        maximum_lag=5.0,
    )
    overflow_hist = overflow_hist.append(
        0.0, 0.5, (jnp.asarray([0.0]), jnp.asarray([0.5]))
    )
    overflow_hist = overflow_hist.append(
        0.5, 1.0, (jnp.asarray([0.5]), jnp.asarray([1.0]))
    )
    overflow_hist = overflow_hist.append(
        1.0, 1.5, (jnp.asarray([1.0]), jnp.asarray([1.5]))
    )
    assert bool(overflow_hist.overflowed)
    assert jnp.isclose(overflow_hist.overflow_time, 1.5)
    assert jnp.isclose(overflow_hist.visible_end, 1.0)
    assert int(overflow_hist.size) == 2

    # Composite view + dense interpolation across prehistory and computed segments
    empty = EmptyDelayHistory(jnp.asarray([0.0]), jnp.asarray([1.0]))
    assert jnp.allclose(empty.evaluate(jnp.float64(0.0)), jnp.asarray([0.0]))
    assert jnp.allclose(empty.derivative(jnp.float64(0.0)), jnp.asarray([1.0]))

    view = DelayHistoryView(
        initial_history=lambda t, _a: jnp.asarray([t], dtype=jnp.float64),
        initial_derivative=lambda t, _a: jnp.asarray([1.0], dtype=jnp.float64),
        args=None,
        initial_time=jnp.asarray(0.8, dtype=jnp.float64),
        computed_history=rolling,
        state_shape=(1,),
        geometry=None,
    )
    dense_view = DelayDenseInterpolation(
        history=view,
        final_time=jnp.asarray(2.0, dtype=jnp.float64),
        lower_time=jnp.asarray(0.0, dtype=jnp.float64),
    )
    assert dense_view.computed_history is rolling
    assert jnp.allclose(
        dense_view.evaluate(jnp.asarray([0.2, 0.8, 1.5], dtype=jnp.float64))[:, 0],
        jnp.asarray([0.2, 0.8, 1.5], dtype=jnp.float64),
    )


@pytest.mark.strict_jax
def test_stochastic_delay_local_interpolation_modes_and_native_brownian() -> None:
    key = jr.key(42)
    brownian = VirtualBrownianTree(
        t0=0.0, t1=1.0, tol=1e-4, shape=(2,), key=key, dtype=jnp.float64
    )
    # Native typed PRNGKey preserved with zero uint32->float32 bitcasting
    assert jax.dtypes.issubdtype(brownian.root_key.dtype, jax.dtypes.prng_key)

    t0 = jnp.float64(0.0)
    t1 = jnp.float64(0.5)
    y0 = jnp.asarray([1.0, -0.5], dtype=jnp.float64)
    drift = jnp.asarray([0.3, -0.2], dtype=jnp.float64)
    diffusion_at_t0 = jnp.asarray([[0.4, 0.1], [-0.2, 0.3]], dtype=jnp.float64)
    dw_full = brownian.evaluate_increment(t0, t1)
    y1_euler = y0 + (t1 - t0) * drift + diffusion_at_t0 @ dw_full

    # 1. Path-consistent Euler inside DenseDelayHistory + jit/vmap
    euler_ctx = StochasticDelayInterpolationContext(brownian=brownian, mode="euler")
    step_data = StochasticDelayLocalData(
        y0=y0, y1=y1_euler, drift=drift, diffusion_at_t0=diffusion_at_t0
    )
    sdde_hist = DenseDelayHistory.allocate(
        time=0.0,
        dense_info_structure=step_data,
        capacity=2,
        interpolation_cls=StochasticDelayLocalInterpolation,
        interpolation_context=euler_ctx,
    ).append(t0, t1, step_data)

    t_mid = jnp.float64(0.25)
    dw_mid = brownian.evaluate_increment(t0, t_mid)
    expected_mid = y0 + (t_mid - t0) * drift + diffusion_at_t0 @ dw_mid
    observed_mid = jax.jit(lambda q: sdde_hist.evaluate(q))(t_mid)
    assert jnp.allclose(observed_mid, expected_mid, atol=1e-14)
    assert jnp.allclose(sdde_hist.evaluate(t0), y0, atol=1e-14)
    assert jnp.allclose(sdde_hist.evaluate(t1), y1_euler, atol=1e-14)

    batch_vals = jax.jit(jax.vmap(lambda q: sdde_hist.evaluate(q)))(
        jnp.asarray([0.0, 0.25, 0.5], dtype=jnp.float64)
    )
    assert batch_vals.shape == (3, 2)
    assert jnp.allclose(batch_vals[1], expected_mid, atol=1e-14)

    with pytest.raises(NotImplementedError, match="not pathwise differentiable"):
        sdde_hist.derivative(t_mid)

    # 2. Path-consistent Stratonovich Euler-Heun with state-dependent diffusion_fn
    def diff_fn(t: Array, state: Array, aux: Any) -> Array:
        del t, aux
        return jnp.asarray(
            [[0.4 + 0.1 * state[0], 0.1], [-0.2, 0.3 + 0.1 * state[1]]],
            dtype=jnp.float64,
        )

    g0 = diff_fn(t0, y0, None)
    first_full = g0 @ dw_full
    y1_heun = (
        y0
        + (t1 - t0) * drift
        + 0.5 * (first_full + diff_fn(t0, y0 + first_full, None) @ dw_full)
    )
    heun_interp = StochasticDelayLocalInterpolation(
        t0,
        t1,
        y0,
        y1_heun,
        drift,
        g0,
        brownian=brownian,
        diffusion_fn=diff_fn,
        mode="euler_heun",
    )
    first_mid = g0 @ dw_mid
    expected_heun_mid = (
        y0
        + (t_mid - t0) * drift
        + 0.5 * (first_mid + diff_fn(t0, y0 + first_mid, None) @ dw_mid)
    )
    assert jnp.allclose(heun_interp.evaluate(t_mid), expected_heun_mid, atol=1e-14)
    assert jnp.allclose(
        heun_interp.evaluate(t0, t_mid), expected_heun_mid - y0, atol=1e-14
    )

    # 3. Brownian-bridge interpolation hits exact endpoints and adds exact bridge fluctuation
    y1_alt = y0 + jnp.asarray([0.5, -0.3], dtype=jnp.float64)
    bridge_interp = StochasticDelayLocalInterpolation(
        t0,
        t1,
        y0,
        y1_alt,
        drift,
        diffusion_at_t0,
        brownian=brownian,
        mode="bridge",
    )
    theta = (t_mid - t0) / (t1 - t0)
    expected_bridge = (
        y0 + theta * (y1_alt - y0) + diffusion_at_t0 @ (dw_mid - theta * dw_full)
    )
    assert jnp.allclose(bridge_interp.evaluate(t0), y0, atol=1e-14)
    assert jnp.allclose(bridge_interp.evaluate(t1), y1_alt, atol=1e-14)
    assert jnp.allclose(bridge_interp.evaluate(t_mid), expected_bridge, atol=1e-14)

    # 4. Midpoint interpolation interoperating with AcceptedStochasticDelayInterpolation
    accepted = AcceptedStochasticDelayInterpolation(
        start_time=t0,
        end_time=t1,
        start_state=y0,
        end_state=y1_alt,
        midpoint_state=y0 + jnp.asarray([0.1, 0.2], dtype=jnp.float64),
        interpolation_id="stochastic-delay:ito-euler:two-half",
    )
    mid_interp = StochasticDelayLocalInterpolation.from_accepted(accepted)
    for q in (0.0, 0.1, 0.25, 0.37, 0.5):
        q_arr = jnp.asarray(q, dtype=jnp.float64)
        assert jnp.allclose(
            mid_interp.evaluate(q_arr), accepted.evaluate(q_arr), atol=1e-14
        )
    assert jnp.allclose(
        mid_interp.derivative(t_mid, left=True),
        2.0 * (accepted.midpoint_state - y0) / (t1 - t0),
        atol=1e-14,
    )
    assert jnp.allclose(
        mid_interp.derivative(t_mid, left=False),
        2.0 * (y1_alt - accepted.midpoint_state) / (t1 - t0),
        atol=1e-14,
    )

    # 5. Intrinsic manifold SRKMK stays strictly on SO(2)
    so2 = SpecialOrthogonalStateGeometry(2)
    brownian_1d = VirtualBrownianTree(
        t0=0.0, t1=1.0, tol=1e-4, shape=(1,), key=jr.key(99), dtype=jnp.float64
    )
    r0 = jnp.eye(2, dtype=jnp.float64)
    skew = jnp.asarray([[0.0, -1.0], [1.0, 0.0]], dtype=jnp.float64)
    drift_so2 = 0.2 * skew
    diff_so2 = (0.3 * skew)[..., None]
    dw_so2 = brownian_1d.evaluate_increment(t0, t1)
    omega_full = (t1 - t0) * 0.2 + 0.3 * dw_so2[0]
    r1 = jnp.asarray(
        [
            [jnp.cos(omega_full), -jnp.sin(omega_full)],
            [jnp.sin(omega_full), jnp.cos(omega_full)],
        ],
        dtype=jnp.float64,
    )
    srkmk_interp = StochasticDelayLocalInterpolation(
        t0,
        t1,
        r0,
        r1,
        drift_so2,
        diff_so2,
        brownian=brownian_1d,
        geometry=so2,
        mode="srkmk",
    )
    r_mid = srkmk_interp.evaluate(t_mid)
    assert bool(so2.contains(r_mid))
    assert jnp.allclose(r_mid.T @ r_mid, jnp.eye(2, dtype=jnp.float64), atol=1e-12)
    assert jnp.allclose(srkmk_interp.evaluate(t0), r0, atol=1e-14)
    assert jnp.allclose(srkmk_interp.evaluate(t1), r1, atol=1e-14)


# ---------------------------------------------------------------------------
# 3. Native Discontinuity Schedule & State-Dependent Localizer
# ---------------------------------------------------------------------------


def test_discontinuity_schedule_constant_and_neutral_closures() -> None:
    times, gens = constant_discontinuity_schedule(
        jnp.asarray([0.3, 0.5], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        depth=2,
        max_discontinuities=16,
    )
    assert jnp.allclose(times, jnp.asarray([0.0, 0.3, 0.5, 0.6, 0.8, 1.0]))
    assert jnp.array_equal(gens, jnp.asarray([0, 1, 1, 2, 2, 2], dtype=jnp.int32))

    neutral_ts = neutral_discontinuity_times(
        jnp.asarray([0.3, 0.5], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        1.0,
        max_discontinuities=10,
    )
    finite = neutral_ts[jnp.isfinite(neutral_ts)]
    assert jnp.allclose(finite, jnp.asarray([0.0, 0.3, 0.5, 0.6, 0.8, 0.9]))

    sched = DiscontinuitySchedule.from_constant_delays(
        jnp.asarray([0.3, 0.5], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        1.0,
        depth=2,
        max_discontinuities=16,
    )
    assert jnp.isclose(sched.next_after(0.0), 0.3)
    assert jnp.isclose(sched.next_after(0.3), 0.5)
    assert jnp.isclose(sched.cap_step_end(0.0, 0.4), 0.3)
    assert jnp.isclose(sched.cap_step_end(0.0, 0.2), 0.2)

    neutral_sched = DiscontinuitySchedule.from_neutral_delays(
        jnp.asarray([0.3], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        1.0,
        max_discontinuities=8,
    )
    assert jnp.isclose(neutral_sched.next_after(0.6), 0.9)


def test_localize_state_dependent_discontinuity_precision_earliest_children_jit_vmap() -> (
    None
):
    # Polynomial interpolant on [0.2, 1.2]: y(t) = 0.2 * (t - 0.2)^2 + 0.1 * (t - 0.2)
    # With theta = t - 0.2, coeffs = [0.0, 0.1, 0.2]
    coeffs = jnp.asarray([[0.0], [0.1], [0.2]], dtype=jnp.float64)
    local_interp = PolynomialRKInterpolation(0.2, 1.2, coeffs)

    # Lag tau(t, y) = 0.4 + 0.25 * y[0]; crossing xi = 0.0 solves:
    # t - (0.4 + 0.25 * (0.2*(t-0.2)^2 + 0.1*(t-0.2))) = 0
    # Let u = t - 0.2 -> (u + 0.2) - 0.4 - 0.05*u^2 - 0.025*u = 0
    # -> -0.05*u^2 + 0.975*u - 0.2 = 0 -> u* = (0.975 - sqrt(0.975^2 - 0.04)) / 0.1
    u_exact = (0.975 - jnp.sqrt(0.975**2 - 0.04)) / 0.1
    t_exact = 0.2 + u_exact

    delay = StateDependentDelay(
        "nl_lag",
        lambda t, y, _a: 0.4 + 0.25 * y[0],
        minimum_delay=0.2,
        maximum_delay=1.0,
    )
    tracker = StateDependentDiscontinuityTracker(
        (delay,),
        jnp.asarray([0.35], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
        2.0,
        depth=3,
        capacity=16,
    )
    init_state = tracker.initial_state(0.0, jnp.asarray([0.0], dtype=jnp.float64), None)

    for method in (TOMS748(), Brent(), Bisection()):
        crossed, root_time, next_state = localize_state_dependent_discontinuity(
            tracker, init_state, local_interp, None, method=method
        )
        assert bool(crossed)
        assert isinstance(next_state, DynamicDiscontinuityState)
        assert jnp.abs(root_time - t_exact) < 1e-11
        assert int(next_state.num_roots) == 1
        assert int(next_state.num_restarts) == 1
        assert jnp.abs(next_state.root_times[0] - t_exact) < 1e-11
        # Constant-lag child t* + 0.35 was inserted into sorted knot queue!
        finite_knots = next_state.times[: int(next_state.count)]
        assert jnp.any(jnp.abs(finite_knots - (t_exact + 0.35)) < 1e-11)
        assert jnp.all(jnp.diff(finite_knots) >= 0.0)

    # Multiple competing crossings across two state-dependent delays -> picks earliest!
    delay_late = StateDependentDelay(
        "late", lambda t, y, _a: 0.8 + 0.0 * y[0], minimum_delay=0.5, maximum_delay=1.0
    )
    delay_early = StateDependentDelay(
        "early", lambda t, y, _a: 0.45 + 0.0 * y[0], minimum_delay=0.2, maximum_delay=1.0
    )
    multi_tracker = StateDependentDiscontinuityTracker(
        (delay_late, delay_early),
        jnp.asarray([0.5], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
        2.0,
        depth=3,
        capacity=16,
    )
    multi_state = multi_tracker.initial_state(
        0.0, jnp.asarray([0.0], dtype=jnp.float64), None
    )
    step_lin = LocalLinearInterpolation(
        0.2,
        1.0,
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
    )
    crossed1, t_first, state1 = localize_state_dependent_discontinuity(
        multi_tracker, multi_state, step_lin
    )
    assert bool(crossed1)
    assert jnp.abs(t_first - 0.45) < 1e-12
    # Delay 1 ("early") processed, delay 0 ("late") still unprocessed -> second call on [0.45, 1.0] finds 0.8!
    step_rem = LocalLinearInterpolation(
        t_first,
        1.0,
        jnp.asarray([0.25], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
    )
    crossed2, t_second, state2 = localize_state_dependent_discontinuity(
        multi_tracker, state1, step_rem
    )
    assert bool(crossed2)
    assert jnp.abs(t_second - 0.8) < 1e-12
    assert int(state2.num_roots) == 2

    # Minimum separation suppresses re-trigger at t0 on a non-monotone delay
    nonmono = StateDependentDelay(
        "nonmono",
        lambda t, y, _a: 0.5 + 0.3 * jnp.sin(t),
        minimum_delay=0.1,
        maximum_delay=1.0,
        monotone_argument=False,
        root_isolation_step=0.2,
    )
    nm_tracker = StateDependentDiscontinuityTracker(
        (nonmono,),
        jnp.asarray([], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
        2.0,
        depth=2,
        capacity=8,
    )
    nm_state = nm_tracker.initial_state(0.0, jnp.asarray([0.0], dtype=jnp.float64), None)
    # Near exact root t* where t - 0.5 - 0.3*sin(t) = 0 (t* ~ 0.7145)
    t_near = jnp.asarray(0.7145, dtype=jnp.float64)
    small_step = LocalLinearInterpolation(
        t_near,
        t_near + 1e-13,
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
    )
    crossed_sep, _, _ = localize_state_dependent_discontinuity(
        nm_tracker, nm_state, small_step, minimum_separation=1e-10
    )
    assert not bool(crossed_sep)

    # Full jax.jit + jax.vmap over mixed crossing and non-crossing batch!
    def batched_localize(lag_shift: Array) -> tuple[Array, Array, Array]:
        batch_delay = StateDependentDelay(
            "shifted",
            lambda t, y, a: a + 0.0 * y[0],
            minimum_delay=0.1,
            maximum_delay=2.0,
        )
        b_tracker = StateDependentDiscontinuityTracker(
            (batch_delay,),
            jnp.asarray([0.25], dtype=jnp.float64),
            jnp.asarray([0.0], dtype=jnp.float64),
            jnp.asarray([0], dtype=jnp.int32),
            3.0,
            depth=3,
            capacity=12,
        )
        b_state = b_tracker.initial_state(
            0.0, jnp.asarray([0.0], dtype=jnp.float64), lag_shift
        )
        b_interp = LocalLinearInterpolation(
            0.2,
            1.0,
            jnp.asarray([0.0], dtype=jnp.float64),
            jnp.asarray([1.0], dtype=jnp.float64),
        )
        c, rt, ns = localize_state_dependent_discontinuity(
            b_tracker, b_state, b_interp, lag_shift
        )
        return c, rt, ns.num_roots

    shifts = jnp.asarray([0.4, 1.5, 0.75], dtype=jnp.float64)
    c_batch, rt_batch, nr_batch = jax.jit(jax.vmap(batched_localize))(shifts)
    assert jnp.array_equal(c_batch, jnp.asarray([True, False, True], dtype=jnp.bool_))
    assert jnp.allclose(
        rt_batch, jnp.asarray([0.4, 1.0, 0.75], dtype=jnp.float64), atol=1e-12
    )
    assert jnp.array_equal(nr_batch, jnp.asarray([1, 0, 1], dtype=jnp.int32))


# ---------------------------------------------------------------------------
# 4. Native Delay Adjoints, Evidence & DerivativeContract
# ---------------------------------------------------------------------------


def test_checkpointed_and_segmented_delay_adjoints_evidence_and_gradients() -> None:
    ckpt = CheckpointedDelayAdjoint(checkpoints=4, budget_strategy="sqrt")
    assert isinstance(ckpt, AbstractTemporalAdjoint)
    assert ckpt.checkpoints == 4
    assert ckpt.budget_strategy == "sqrt"
    assert ckpt.resolve_checkpoints(None) == 4
    assert ckpt.resolve_checkpoints(100) == 4

    ev_unbounded = ckpt.differentiation_evidence(
        adaptive=True, has_event=False, maximum_steps=None
    )
    assert ev_unbounded.form == "discretize-then-optimize"
    assert ev_unbounded.checkpointing == "online-binomial"
    assert ev_unbounded.checkpoint_count == 4
    assert ev_unbounded.verified
    assert ev_unbounded.derivative_contract.route is DerivativeRoute.UNROLLED

    auto_ckpt = CheckpointedDelayAdjoint()
    assert not auto_ckpt.differentiation_evidence(
        adaptive=False, has_event=False, maximum_steps=None
    ).verified
    ev_bounded = auto_ckpt.differentiation_evidence(
        adaptive=False, has_event=False, maximum_steps=16
    )
    assert ev_bounded.verified
    assert ev_bounded.checkpoint_count == auto_ckpt.resolve_checkpoints(16)
    assert ev_bounded.checkpoint_count is not None and ev_bounded.checkpoint_count >= 4

    # Exact reverse-mode gradient through CheckpointedDelayAdjoint.run_loop (bounded & unbounded!)
    def evolve_loop(rate: Array, *, max_steps: int | None) -> Array:
        def cond(state: tuple[Array, Array]) -> Array:
            step, _ = state
            return step < jnp.int32(6)

        def body(
            state: tuple[Array, Array], buffers: Array, active: Array
        ) -> tuple[tuple[Array, Array], Array]:
            step, y = state
            y_next = y * (1.0 + 0.1 * rate)
            return (
                (step + jnp.int32(1), y_next),
                write_once(buffers, step, y_next, active),
            )

        (_, y_final), _ = ckpt.run_loop(
            cond,
            body,
            (jnp.int32(0), jnp.asarray(1.5, dtype=jnp.float64)),
            jnp.zeros((8,), dtype=jnp.float64),
            max_steps=max_steps,
        )
        return y_final

    r0 = jnp.float64(0.8)
    expected_grad = 1.5 * 6.0 * 0.1 * (1.0 + 0.1 * r0) ** 5
    g_bounded = jax.jit(jax.grad(lambda r: evolve_loop(r, max_steps=8)))(r0)
    g_unbounded = jax.jit(jax.grad(lambda r: evolve_loop(r, max_steps=None)))(r0)
    assert jnp.allclose(g_bounded, expected_grad, atol=1e-12)
    assert jnp.allclose(g_unbounded, expected_grad, atol=1e-12)

    # SegmentedDelayAdjoint evidence, routes, and device-side scan gradient
    seg = SegmentedDelayAdjoint(checkpoints=3, segment_replay="block", max_segments=4)
    assert isinstance(seg, AbstractTemporalAdjoint)
    assert seg.checkpoints == 3
    assert seg.segment_replay == "block"
    assert seg.max_segments == 4
    ev_seg = seg.differentiation_evidence(
        adaptive=True, has_event=False, maximum_steps=16
    )
    assert ev_seg.form == "discretize-then-optimize"
    assert ev_seg.checkpointing == "chunked-replay"
    assert ev_seg.verified
    assert ev_seg.derivative_contract.route is DerivativeRoute.UNROLLED

    schedule = prepare_replay_schedule(4, 8, AdaptiveReplayPreparationPolicy(64, 64))
    seg_sched = SegmentedDelayAdjoint(
        checkpoints=2, segment_replay="scheduled", max_segments=4, schedule=schedule
    )
    assert seg_sched.differentiation_evidence(
        adaptive=False, has_event=False, maximum_steps=4
    ).verified

    def segmented_objective(rate: Array) -> Array:
        def seg_body(carry: Array, seg_scale: Array) -> tuple[Array, Array]:
            next_y = carry * (1.0 + seg_scale * rate)
            return next_y, next_y

        final_y, _ = seg.run_segment_scan(
            seg_body,
            jnp.asarray(2.0, dtype=jnp.float64),
            jnp.asarray([0.1, 0.2, 0.15, 0.05], dtype=jnp.float64),
            length=4,
        )
        return final_y

    scales = jnp.asarray([0.1, 0.2, 0.15, 0.05], dtype=jnp.float64)
    expected_seg_grad = jax.grad(lambda r: 2.0 * jnp.prod(1.0 + scales * r))(r0)
    assert jnp.allclose(
        jax.jit(jax.grad(segmented_objective))(r0), expected_seg_grad, atol=1e-12
    )


def test_backsolve_delay_adjoint_dispatch_and_evidence() -> None:
    backsolve = BacksolveDelayAdjoint(32, 4)
    assert resolve_delay_adjoint(None) == CheckpointedDelayAdjoint()
    assert resolve_delay_adjoint(backsolve) is backsolve
    assert delay_adjoint_route(CheckpointedDelayAdjoint()) == "online-binomial"
    assert delay_adjoint_route(OnlineBinomialAdjoint()) == "online-binomial"
    assert delay_adjoint_route(SegmentedDelayAdjoint()) == "segmented"
    assert delay_adjoint_route(backsolve) == "backsolve-delay"
    assert delay_adjoint_route(FrozenScheduleReplayAdjoint()) == "frozen-replay"
    assert delay_adjoint_route(ForwardModeAdjoint()) == "forward"
    assert delay_adjoint_route(BacksolveAdjoint()) == "backsolve"
    assert delay_adjoint_route(ImplicitAdjoint()) == "implicit"

    ev_ok = delay_differentiation_evidence(
        backsolve, adaptive=False, has_event=False, stochastic=False
    )
    assert ev_ok.form == "optimize-then-discretize"
    assert ev_ok.orientations == ("reverse",)
    assert ev_ok.checkpointing == "bounded-rematerialization"
    assert ev_ok.checkpoint_count == 4
    assert ev_ok.implementation_id == backsolve.adjoint_id
    assert ev_ok.verified
    assert ev_ok.derivative_contract.route is DerivativeRoute.EXTERNAL_ADJOINT
    assert "continuous-adjoint-approximation" in ev_ok.derivative_contract.conditions

    ev_event = delay_differentiation_evidence(backsolve, adaptive=False, has_event=True)
    assert ev_event.event_semantics == "unsupported"
    assert not ev_event.verified
    assert ev_event.derivative_contract.route is DerivativeRoute.STOPPED

    assert not delay_differentiation_evidence(
        backsolve, adaptive=False, neutral=True
    ).verified
    assert not delay_differentiation_evidence(
        backsolve, adaptive=False, state_dependent=True
    ).verified
    assert not delay_differentiation_evidence(
        backsolve, adaptive=False, stochastic=True
    ).verified

    with pytest.raises(TypeError, match="AbstractTemporalAdjoint"):
        resolve_delay_adjoint("invalid")  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError, match="integer"):
        CheckpointedDelayAdjoint(True)
    with pytest.raises(ValueError, match="positive"):
        CheckpointedDelayAdjoint(0)
    with pytest.raises(ValueError, match="positive"):
        SegmentedDelayAdjoint(checkpoints=-1)


def test_delay_history_view_vmap_empty_and_mixed_prehistory() -> None:
    template = (
        jax.ShapeDtypeStruct((1,), jnp.float64),
        jax.ShapeDtypeStruct((1,), jnp.float64),
    )

    def init_hist(time: Array, args: Any) -> Array:
        del args
        return jnp.asarray([time * time], dtype=jnp.float64)

    def init_deriv(time: Array, args: Any) -> Array:
        del args
        return jnp.asarray([2.0 * time], dtype=jnp.float64)

    empty_dense = DenseDelayHistory.allocate(
        time=0.0,
        dense_info_structure=template,
        capacity=4,
        interpolation_cls=LocalLinearInterpolation,
    )
    empty_rolling = RollingDelayHistory.allocate(
        time=0.0,
        dense_info_structure=template,
        capacity=3,
        interpolation_cls=LocalLinearInterpolation,
        maximum_lag=1.0,
    )
    pre_queries = jnp.asarray([-0.6, -0.25, 0.0], dtype=jnp.float64)
    for computed in (empty_dense, empty_rolling):
        view = DelayHistoryView(
            initial_history=init_hist,
            initial_derivative=init_deriv,
            args=None,
            initial_time=jnp.asarray(0.0, dtype=jnp.float64),
            computed_history=computed,
            state_shape=(1,),
            geometry=None,
        )
        vals = jax.jit(jax.vmap(view.value))(pre_queries)
        derivs = jax.jit(jax.vmap(view.derivative))(pre_queries)
        assert jnp.allclose(vals[:, 0], pre_queries * pre_queries, atol=1e-14)
        assert jnp.allclose(derivs[:, 0], 2.0 * pre_queries, atol=1e-14)
        assert jnp.allclose(view.values(pre_queries)[:, 0], pre_queries * pre_queries)
        assert jnp.allclose(view.derivatives(pre_queries)[:, 0], 2.0 * pre_queries)

    pop_dense = empty_dense.append(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.5, dtype=jnp.float64),
        (
            jnp.asarray([0.0], dtype=jnp.float64),
            jnp.asarray([0.5], dtype=jnp.float64),
        ),
    )
    dense_view = DelayHistoryView(
        initial_history=init_hist,
        initial_derivative=init_deriv,
        args=None,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
        computed_history=pop_dense,
        state_shape=(1,),
        geometry=None,
    )
    mixed_q = jnp.asarray([-0.4, 0.0, 0.25, 0.5], dtype=jnp.float64)
    expected_vals = jnp.asarray([0.16, 0.0, 0.25, 0.5], dtype=jnp.float64)
    expected_derivs = jnp.asarray([-0.8, 0.0, 1.0, 1.0], dtype=jnp.float64)
    assert jnp.allclose(
        jax.jit(jax.vmap(dense_view.value))(mixed_q)[:, 0],
        expected_vals,
        atol=1e-14,
    )
    assert jnp.allclose(
        jax.jit(jax.vmap(dense_view.derivative))(mixed_q)[:, 0],
        expected_derivs,
        atol=1e-14,
    )

    wrapped = empty_rolling
    for start in (0.0, 0.4, 0.8, 1.2):
        s_arr = jnp.asarray(start, dtype=jnp.float64)
        e_arr = jnp.asarray(start + 0.4, dtype=jnp.float64)
        wrapped = wrapped.append(
            s_arr,
            e_arr,
            (
                jnp.asarray([start], dtype=jnp.float64),
                jnp.asarray([start + 0.4], dtype=jnp.float64),
            ),
        )
    rolling_view = DelayHistoryView(
        initial_history=init_hist,
        initial_derivative=init_deriv,
        args=None,
        initial_time=jnp.asarray(0.4, dtype=jnp.float64),
        computed_history=wrapped,
        state_shape=(1,),
        geometry=None,
    )
    roll_q = jnp.asarray([0.1, 0.4, 0.9, 1.5], dtype=jnp.float64)
    assert jnp.allclose(
        jax.jit(jax.vmap(rolling_view.value))(roll_q)[:, 0],
        jnp.asarray([0.01, 0.16, 0.9, 1.5], dtype=jnp.float64),
        atol=1e-14,
    )
    assert jnp.allclose(
        jax.jit(jax.vmap(rolling_view.derivative))(roll_q)[:, 0],
        jnp.asarray([0.2, 0.8, 1.0, 1.0], dtype=jnp.float64),
        atol=1e-14,
    )


def test_delay_dense_interpolation_boundary_snapping_tolerance() -> None:
    template = (
        jax.ShapeDtypeStruct((1,), jnp.float64),
        jax.ShapeDtypeStruct((1,), jnp.float64),
    )
    hist = DenseDelayHistory.allocate(
        time=0.0,
        dense_info_structure=template,
        capacity=2,
        interpolation_cls=LocalLinearInterpolation,
    ).append(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
        (
            jnp.asarray([2.0], dtype=jnp.float64),
            jnp.asarray([5.0], dtype=jnp.float64),
        ),
    )
    view = DelayHistoryView(
        initial_history=lambda t, _a: jnp.asarray([2.0 + 3.0 * t], dtype=jnp.float64),
        initial_derivative=lambda t, _a: jnp.asarray([3.0], dtype=jnp.float64),
        args=None,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
        computed_history=hist,
        state_shape=(1,),
        geometry=None,
    )
    dense = DelayDenseInterpolation(
        history=view,
        final_time=jnp.asarray(1.0, dtype=jnp.float64),
        lower_time=jnp.asarray(0.0, dtype=jnp.float64),
    )
    eps = float(jnp.finfo(jnp.float64).eps)
    snapped_q = jnp.asarray([-10.0 * eps, -eps, 1.0 + eps, 1.0 + 10.0 * eps])
    vals = dense.evaluate(snapped_q)[:, 0]
    derivs = dense.derivative(snapped_q)[:, 0]
    assert jnp.allclose(vals, jnp.asarray([2.0, 2.0, 5.0, 5.0]), atol=1e-14)
    assert jnp.allclose(derivs, jnp.asarray([3.0, 3.0, 3.0, 3.0]), atol=1e-14)

    with pytest.raises(eqx.EquinoxRuntimeError, match="available solved interval"):
        dense.evaluate(jnp.asarray([1.0 + 1e-6], dtype=jnp.float64))
    with pytest.raises(eqx.EquinoxRuntimeError, match="available solved interval"):
        dense.evaluate(jnp.asarray([-1e-6], dtype=jnp.float64))
