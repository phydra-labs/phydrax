#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit and convergence tests for native temporal solvers and unified event engine."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

from phydrax._strict import StrictModule
from phydrax._temporal_precision import TemporalPrecisionPolicy
from phydrax.linalg import ArraySpace, FunctionLinearOperator
from phydrax.metrix import EuclideanStateGeometry
from phydrax.solver import ComplexStatePolicy, DifferentialProblem, solve_differential
from phydrax.solver._differential import (
    WienerCoefficientRepresentation,
    WienerTerm,
)
from phydrax.solver._geometric import CommutatorFreeSolver, RKMK
from phydrax.solver._hybrid_event import HybridEventPlan, HybridGuardPlan
from phydrax.solver._ssp_runge_kutta import SSPRK33, SSPRK54
from phydrax.solver._stage_solver import ImplicitStagePolicy
from phydrax.solver._temporal_adjoint import ForwardModeAdjoint
from phydrax.solver._temporal_controllers import ConstantStepSize, PIDController
from phydrax.solver._temporal_events import (
    detect_and_resolve_events,
    DifferentialEvent,
    DifferentialEventCondition,
    rollback_saves_and_dense,
    SteadyStateCondition,
)
from phydrax.solver._temporal_interpolation import (
    LocalLinearInterpolation,
    NativeDenseInterpolation,
    PolynomialRKInterpolation,
    ThirdOrderHermiteInterpolation,
)
from phydrax.solver._temporal_solvers import (
    AbstractTemporalSolver,
    Bosh3,
    build_wiener_diffusion_apply,
    Dopri5,
    Dopri8,
    Euler,
    EulerHeun,
    evaluate_vector_field,
    ExplicitMidpoint,
    Heun,
    ImplicitEuler,
    ItoMilstein,
    KenCarp3,
    KenCarp4,
    KenCarp5,
    Kvaerno3,
    Kvaerno4,
    Kvaerno5,
    LeapfrogMidpoint,
    Ralston,
    ReversibleHeun,
    SemiImplicitEuler,
    ShARK,
    Sil3,
    SRA1,
    StratonovichMilstein,
    TemporalStepContext,
    Tsit5,
)
from phydrax.solver._temporal_status import TemporalStatus
from phydrax.stochastic import LevyAreaKind, VirtualBrownianTree, WienerRealization


# ---------------------------------------------------------------------------
# Nonlinear Analytical Reference ODE:
#   r' = -r^3, theta' = 1 + r^2  =>  r(t) = (1 + 2t)^(-1/2),
#   theta(t) = t + 0.5 * ln(1 + 2t), starting at (x0, y0) = (1, 0).
# ---------------------------------------------------------------------------


def _nonlinear_polar_rhs(t: Array, y: Array, args: Any) -> Array:
    del t, args
    x0, x1 = y[0], y[1]
    r2 = x0 * x0 + x1 * x1
    dx0 = -r2 * x0 - (jnp.float64(1.0) + r2) * x1
    dx1 = -r2 * x1 + (jnp.float64(1.0) + r2) * x0
    return jnp.stack((dx0, dx1))


def _nonlinear_polar_exact(t: float) -> np.ndarray:
    r = (1.0 + 2.0 * t) ** (-0.5)
    theta = t + 0.5 * math.log(1.0 + 2.0 * t)
    return np.array([r * math.cos(theta), r * math.sin(theta)], dtype=np.float64)


def _nonlinear_polar_implicit_part(t: Array, y: Array, args: Any) -> Array:
    del t, args
    x0, x1 = y[0], y[1]
    return jnp.stack((jnp.float64(-0.5) * x0 - x1, x0 - jnp.float64(0.5) * x1))


def _nonlinear_polar_explicit_part(t: Array, y: Array, args: Any) -> Array:
    return _nonlinear_polar_rhs(t, y, args) - _nonlinear_polar_implicit_part(t, y, args)


def _integrate_fixed_grid(
    solver: AbstractTemporalSolver,
    ctx: TemporalStepContext,
    y0: Any,
    t0: float,
    t1: float,
    num_steps: int,
    args: Any = None,
    *,
    dense: bool = True,
) -> tuple[Any, Array]:
    ts = jnp.linspace(t0, t1, num_steps + 1, dtype=jnp.float64)
    init_state = solver.init(ctx, ts[0], ts[-1], y0, args)

    def body(
        carry: tuple[Any, Any, Array], idx: Array
    ) -> tuple[tuple[Any, Any, Array], None]:
        y_curr, s_state, status_acc = carry
        out = solver.step(
            ctx,
            ts[idx],
            ts[idx + 1],
            y_curr,
            args,
            s_state,
            jnp.asarray(False, dtype=jnp.bool_),
            dense=dense,
        )
        ok = status_acc == jnp.int32(TemporalStatus.SUCCESS)
        next_status = jnp.where(ok, out.status, status_acc)
        return (out.y1, out.solver_state, next_status), None

    (y_final, _, status_final), _ = jax.lax.scan(
        body,
        (y0, init_state, jnp.int32(TemporalStatus.SUCCESS)),
        jnp.arange(num_steps, dtype=jnp.int32),
    )
    return y_final, status_final


def _measured_order(err_coarse: float, err_fine: float, ratio: float = 2.0) -> float:
    return math.log(err_coarse / err_fine) / math.log(ratio)


# ---------------------------------------------------------------------------
# 1. Convergence Order Matrix Across ALL Explicit, Implicit, and IMEX Solvers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("solver", "expected_order", "n_coarse", "n_fine"),
    [
        pytest.param(Euler(), 1, 64, 128, id="Euler-1"),
        pytest.param(Heun(), 2, 32, 64, id="Heun-2"),
        pytest.param(ExplicitMidpoint(), 2, 32, 64, id="ExplicitMidpoint-2"),
        pytest.param(Ralston(), 2, 32, 64, id="Ralston-2"),
        pytest.param(ReversibleHeun(), 2, 32, 64, id="ReversibleHeun-2"),
        pytest.param(Bosh3(), 3, 16, 32, id="Bosh3-3"),
        pytest.param(Tsit5(), 5, 8, 16, id="Tsit5-5"),
        pytest.param(Dopri5(), 5, 8, 16, id="Dopri5-5"),
        pytest.param(Dopri8(), 8, 2, 4, id="Dopri8-8"),
        pytest.param(LeapfrogMidpoint(), 2, 128, 256, id="LeapfrogMidpoint-2"),
        pytest.param(
            ImplicitEuler(rtol=1e-12, atol=1e-13), 1, 32, 64, id="ImplicitEuler-1"
        ),
        pytest.param(Kvaerno3(rtol=1e-12, atol=1e-13), 3, 16, 32, id="Kvaerno3-3"),
        pytest.param(Kvaerno4(rtol=1e-12, atol=1e-13), 4, 64, 128, id="Kvaerno4-4"),
        pytest.param(Kvaerno5(rtol=1e-12, atol=1e-13), 5, 16, 32, id="Kvaerno5-5"),
    ],
)
def test_single_rhs_solver_convergence_orders(
    solver: AbstractTemporalSolver,
    expected_order: int,
    n_coarse: int,
    n_fine: int,
) -> None:
    """Every explicit, multistep, and SDIRK/ESDIRK solver achieves its nominal order."""
    ctx = TemporalStepContext(drift=_nonlinear_polar_rhs)
    y0 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    y_ref = _nonlinear_polar_exact(1.0)

    y_c, st_c = _integrate_fixed_grid(solver, ctx, y0, 0.0, 1.0, n_coarse)
    y_f, st_f = _integrate_fixed_grid(solver, ctx, y0, 0.0, 1.0, n_fine)
    assert int(st_c) == int(TemporalStatus.SUCCESS)
    assert int(st_f) == int(TemporalStatus.SUCCESS)

    err_c = float(np.linalg.norm(np.asarray(y_c) - y_ref))
    err_f = float(np.linalg.norm(np.asarray(y_f) - y_ref))
    order = _measured_order(err_c, err_f, ratio=n_fine / n_coarse)
    assert order >= expected_order - 0.15, (
        f"{solver.solver_id} measured order {order:.3f} < {expected_order} "
        f"(err_c={err_c:.3e}, err_f={err_f:.3e})"
    )


@pytest.mark.parametrize(
    ("solver", "expected_order", "n_coarse", "n_fine"),
    [
        pytest.param(KenCarp3(rtol=1e-12, atol=1e-13), 3, 16, 32, id="KenCarp3-3"),
        pytest.param(KenCarp4(rtol=1e-12, atol=1e-13), 4, 8, 16, id="KenCarp4-4"),
        pytest.param(KenCarp5(rtol=1e-12, atol=1e-13), 5, 6, 12, id="KenCarp5-5"),
        pytest.param(Sil3(rtol=1e-12, atol=1e-13), 2, 16, 32, id="Sil3-2"),
    ],
)
def test_imex_solver_convergence_orders(
    solver: AbstractTemporalSolver,
    expected_order: int,
    n_coarse: int,
    n_fine: int,
) -> None:
    """Every IMEX ARK solver achieves its nominal order on a non-commuting split ODE."""
    ctx = TemporalStepContext(
        drift=_nonlinear_polar_explicit_part,
        implicit_rhs=_nonlinear_polar_implicit_part,
    )
    y0 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    y_ref = _nonlinear_polar_exact(1.0)

    y_c, st_c = _integrate_fixed_grid(solver, ctx, y0, 0.0, 1.0, n_coarse)
    y_f, st_f = _integrate_fixed_grid(solver, ctx, y0, 0.0, 1.0, n_fine)
    assert int(st_c) == int(TemporalStatus.SUCCESS)
    assert int(st_f) == int(TemporalStatus.SUCCESS)

    err_c = float(np.linalg.norm(np.asarray(y_c) - y_ref))
    err_f = float(np.linalg.norm(np.asarray(y_f) - y_ref))
    order = _measured_order(err_c, err_f, ratio=n_fine / n_coarse)
    assert order >= expected_order - 0.15, (
        f"{solver.solver_id} measured order {order:.3f} < {expected_order} "
        f"(err_c={err_c:.3e}, err_f={err_f:.3e})"
    )


# ---------------------------------------------------------------------------
# 2. Partitioned / Symplectic, Reversibility, FSAL, Side-Aware, Dense Info
# ---------------------------------------------------------------------------


class _HarmonicHamiltonian(StrictModule):
    """Minimal SeparableHamiltonianProtocol for H(q, p) = 0.5 * (q^2 + p^2)."""

    potential_gradient: Callable[[Array, Array, Any], Array]
    kinetic_gradient: Callable[[Array, Array, Any], Array]

    def __init__(self) -> None:
        self.potential_gradient = lambda t, q, args: q
        self.kinetic_gradient = lambda t, p, args: p

    def split(self, state: Array, /) -> tuple[Array, Array]:
        return state[..., :1], state[..., 1:]


def test_semi_implicit_euler_order_and_symplectic_energy_bound() -> None:
    """SemiImplicitEuler achieves order 1 and preserves bounded Hamiltonian energy."""
    solver = SemiImplicitEuler()
    ctx_tuple = TemporalStepContext(
        drift=lambda t, qp, args: (qp[1], -qp[0]),
    )
    y0_tuple = (jnp.array([1.0], dtype=jnp.float64), jnp.array([0.0], dtype=jnp.float64))
    y_c, st_c = _integrate_fixed_grid(solver, ctx_tuple, y0_tuple, 0.0, 1.0, 64)
    y_f, st_f = _integrate_fixed_grid(solver, ctx_tuple, y0_tuple, 0.0, 1.0, 128)
    assert int(st_c) == int(TemporalStatus.SUCCESS)
    assert int(st_f) == int(TemporalStatus.SUCCESS)
    q_ref, p_ref = math.cos(1.0), -math.sin(1.0)
    err_c = math.hypot(float(y_c[0][0]) - q_ref, float(y_c[1][0]) - p_ref)
    err_f = math.hypot(float(y_f[0][0]) - q_ref, float(y_f[1][0]) - p_ref)
    assert _measured_order(err_c, err_f) >= 0.95

    # Long-horizon symplectic energy bound with SeparableHamiltonianProtocol.
    ctx_ham = TemporalStepContext(hamiltonian=_HarmonicHamiltonian())
    y0_vec = jnp.array([1.0, 0.0], dtype=jnp.float64)
    y_long, st_long = _integrate_fixed_grid(solver, ctx_ham, y0_vec, 0.0, 20.0, 2000)
    assert int(st_long) == int(TemporalStatus.SUCCESS)
    energy_0 = 0.5
    energy_end = 0.5 * float(jnp.sum(y_long * y_long))
    assert abs(energy_end - energy_0) < 0.01


def test_reversible_heun_and_leapfrog_exact_reversibility() -> None:
    """ReversibleHeun and LeapfrogMidpoint invert steps to machine precision."""
    ctx = TemporalStepContext(drift=_nonlinear_polar_rhs)
    y0 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    t0, t1, t2 = jnp.float64(0.0), jnp.float64(0.1), jnp.float64(0.2)
    no_jump = jnp.asarray(False, dtype=jnp.bool_)

    # ReversibleHeun forward 2 steps then exact reverse 2 steps.
    rev = ReversibleHeun()
    st0 = rev.init(ctx, t0, t2, y0, None)
    out1 = rev.step(ctx, t0, t1, y0, None, st0, no_jump)
    out2 = rev.step(ctx, t1, t2, out1.y1, None, out1.solver_state, no_jump)
    back1 = rev.step(ctx, t2, t1, out2.y1, None, out2.solver_state, no_jump)
    back0 = rev.step(ctx, t1, t0, back1.y1, None, back1.solver_state, no_jump)
    np.testing.assert_allclose(np.asarray(back0.y1), np.asarray(y0), atol=1e-14)

    # LeapfrogMidpoint exact step reversal from (y1, y2) back to y0.
    lf = LeapfrogMidpoint()
    lf_st0 = lf.init(ctx, t0, t2, y0, None)
    lf_1 = lf.step(ctx, t0, t1, y0, None, lf_st0, no_jump)
    lf_2 = lf.step(ctx, t1, t2, lf_1.y1, None, lf_1.solver_state, no_jump)
    # Reverse from y1 with y_prev=y2 and dt=-0.1 recovers y0 = y2 - 2h f(t1, y1).
    rev_state = type(lf_2.solver_state)(
        y_prev=lf_2.y1,
        dt_prev=jnp.float64(-0.1),
        initialized=jnp.asarray(True, dtype=jnp.bool_),
    )
    lf_back = lf.step(ctx, t1, t0, lf_1.y1, None, rev_state, no_jump)
    np.testing.assert_allclose(np.asarray(lf_back.y1), np.asarray(y0), atol=1e-14)


def test_side_aware_vector_field_exact_discontinuity_limits() -> None:
    """SideAwareVectorField honors right=False at t_jump- and right=True at t_jump+."""

    class _PiecewiseDrift(StrictModule):
        t_jump: Array

        def evaluate_sided(
            self, t: Array, y: Array, args: Any, /, *, right: Array
        ) -> Array:
            del y, args
            after = (t > self.t_jump) | ((t == self.t_jump) & right)
            return jnp.where(
                after,
                jnp.array([3.0], dtype=jnp.float64),
                jnp.array([1.0], dtype=jnp.float64),
            )

    vf = _PiecewiseDrift(t_jump=jnp.float64(0.5))
    y0 = jnp.array([0.0], dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(evaluate_vector_field(vf, jnp.float64(0.5), y0, None, right=False)),
        [1.0],
    )
    np.testing.assert_allclose(
        np.asarray(evaluate_vector_field(vf, jnp.float64(0.5), y0, None, right=True)),
        [3.0],
    )

    ctx = TemporalStepContext(drift=vf)
    solver = Tsit5()
    st0 = solver.init(ctx, jnp.float64(0.0), jnp.float64(1.0), y0, None)
    step1 = solver.step(
        ctx,
        jnp.float64(0.0),
        jnp.float64(0.5),
        y0,
        None,
        st0,
        jnp.asarray(False, dtype=jnp.bool_),
        right_at_start=jnp.asarray(True, dtype=jnp.bool_),
        right_at_end=jnp.asarray(False, dtype=jnp.bool_),
    )
    step2 = solver.step(
        ctx,
        jnp.float64(0.5),
        jnp.float64(1.0),
        step1.y1,
        None,
        step1.solver_state,
        jnp.asarray(True, dtype=jnp.bool_),
        right_at_start=jnp.asarray(True, dtype=jnp.bool_),
        right_at_end=jnp.asarray(True, dtype=jnp.bool_),
    )
    # Exact integral: 0.5 * 1.0 + 0.5 * 3.0 = 2.0 with zero ULP gap!
    np.testing.assert_allclose(np.asarray(step1.y1), [0.5], atol=1e-14)
    np.testing.assert_allclose(np.asarray(step2.y1), [2.0], atol=1e-14)


@pytest.mark.parametrize(
    ("solver", "start", "end"),
    [
        pytest.param(SSPRK33(), 0.0, 1.0, id="ssprk33-endpoint-side"),
        pytest.param(SSPRK33(), -1.0, -(2.0**-54), id="ssprk33-exact-time"),
        pytest.param(Heun(), -1.0, -(2.0**-54), id="heun-exact-time"),
        pytest.param(ImplicitEuler(), -1.0, -(2.0**-54), id="implicit-euler-exact-time"),
        pytest.param(
            RKMK(EuclideanStateGeometry()), -1.0, -(2.0**-54), id="rkmk-exact-time"
        ),
        pytest.param(
            CommutatorFreeSolver(EuclideanStateGeometry()),
            -1.0,
            -(2.0**-54),
            id="commutator-free-exact-time",
        ),
    ],
)
def test_terminal_stages_use_exact_left_limit(
    solver: AbstractTemporalSolver, start: float, end: float
) -> None:
    class JumpField:
        def evaluate_sided(
            self, t: Array, y: Array, args: None, /, *, right: Array
        ) -> Array:
            del args
            after = (t > end) | ((t == end) & right)
            return jnp.full_like(y, jnp.where(after, 3.0, 1.0))

    ctx = TemporalStepContext(drift=JumpField())
    t0, t1 = jnp.float64(start), jnp.float64(end)
    y0 = jnp.asarray([0.0], dtype=jnp.float64)
    out = solver.step(
        ctx,
        t0,
        t1,
        y0,
        None,
        solver.init(ctx, t0, t1, y0, None),
        jnp.asarray(False),
        right_at_end=jnp.asarray(False),
    )
    assert int(out.status) == int(TemporalStatus.SUCCESS)
    np.testing.assert_allclose(out.y1, [end - start], rtol=1e-14)


@pytest.mark.strict_jax
@pytest.mark.parametrize("solver", [Euler(), Heun()], ids=["euler", "heun"])
def test_explicit_rk_preserves_stage_precision_before_cancellation(
    solver: AbstractTemporalSolver,
) -> None:
    def drift(t: Array, y: Array, args: None) -> Array:
        del t, args
        return jnp.full_like(y, -1.0 + 2.0**-30)

    ctx = TemporalStepContext(
        drift=drift, precision=TemporalPrecisionPolicy(stage_dtype="float64")
    )
    t0, t1 = jnp.float32(0.0), jnp.float32(1.0)
    y0 = jnp.asarray([1.0], dtype=jnp.float32)
    out = solver.step(ctx, t0, t1, y0, None, None, jnp.asarray(False))
    assert out.y1.dtype == jnp.float32
    np.testing.assert_array_equal(out.y1, np.asarray([2.0**-30], dtype=np.float32))


@pytest.mark.strict_jax
def test_rk_dense_output_retains_wide_series_and_endpoint_gradients() -> None:
    def drift(t: Array, y: Array, value: Array) -> Array:
        del t
        return jnp.full_like(y, value - 1.0)

    t0, t1 = jnp.float32(0.0), jnp.float32(1.0)
    interior = jnp.float32(1.0 - 2.0**-24)
    precision = TemporalPrecisionPolicy(stage_dtype="float64")
    y0 = jnp.asarray([1.0], dtype=jnp.float32)
    solver = Heun()

    def solve(value: Array, query: Array) -> Array:
        problem = DifferentialProblem(drift, y0, t0=t0, t1=t1, args=value)
        result = solve_differential(
            problem,
            save_times=jnp.asarray([t1]),
            solver=solver,
            stepsize_controller=ConstantStepSize(),
            adjoint=ForwardModeAdjoint(),
            dt0=t1,
            dense=True,
            max_steps=2,
            precision=precision,
        )
        return jnp.asarray(result.evaluate(query))

    delta = jnp.float64(2.0**-30)
    expected_interior = np.float32(2.0**-24 + (1.0 - 2.0**-24) * 2.0**-30)
    np.testing.assert_array_equal(solve(delta, interior), [expected_interior])
    endpoint, parameter_dot = jax.jvp(
        lambda value: solve(value, t1), (delta,), (jnp.float64(1.0),)
    )
    assert endpoint.dtype == jnp.float32
    np.testing.assert_array_equal(endpoint, [np.float32(2.0**-30)])
    np.testing.assert_array_equal(parameter_dot, [np.float32(1.0)])
    _, clock_dot = jax.jvp(lambda t: solve(delta, t), (t1,), (jnp.float32(1.0),))
    np.testing.assert_array_equal(clock_dot, [np.float32(-1.0)])


def test_dopri8_dense_flag_and_dense_info_spec_all_solvers() -> None:
    """dense_info_spec matches actual dense_info layout; Dopri8 dense=True hits 7th order."""
    y0 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    t0, t1 = jnp.float64(0.0), jnp.float64(0.25)
    no_jump = jnp.asarray(False, dtype=jnp.bool_)
    ctx_ode = TemporalStepContext(drift=_nonlinear_polar_rhs)
    ctx_imex = TemporalStepContext(
        drift=_nonlinear_polar_explicit_part,
        implicit_rhs=_nonlinear_polar_implicit_part,
    )

    for solver in (
        Euler(),
        Heun(),
        ExplicitMidpoint(),
        Ralston(),
        Bosh3(),
        Tsit5(),
        Dopri5(),
        Dopri8(),
        ReversibleHeun(),
        ImplicitEuler(),
        Kvaerno3(),
        Kvaerno4(),
        Kvaerno5(),
        LeapfrogMidpoint(),
    ):
        st = solver.init(ctx_ode, t0, t1, y0, None)
        out = solver.step(ctx_ode, t0, t1, y0, None, st, no_jump)
        spec = solver.dense_info_spec(y0)
        assert jax.tree.structure(spec) == jax.tree.structure(out.dense_info)
        for s_leaf, d_leaf in zip(
            jax.tree.leaves(spec), jax.tree.leaves(out.dense_info), strict=True
        ):
            assert s_leaf.shape == d_leaf.shape
            assert s_leaf.dtype == d_leaf.dtype
        interp = solver.interpolation_cls.from_local_data(t0, t1, out.dense_info)
        np.testing.assert_allclose(
            np.asarray(interp.evaluate(t0)), np.asarray(y0), atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(interp.evaluate(t1)), np.asarray(out.y1), atol=1e-12
        )

    for imex_solver in (KenCarp3(), KenCarp4(), KenCarp5(), Sil3()):
        st = imex_solver.init(ctx_imex, t0, t1, y0, None)
        out = imex_solver.step(ctx_imex, t0, t1, y0, None, st, no_jump)
        spec = imex_solver.dense_info_spec(y0)
        assert jax.tree.structure(spec) == jax.tree.structure(out.dense_info)
        interp = imex_solver.interpolation_cls.from_local_data(t0, t1, out.dense_info)
        np.testing.assert_allclose(
            np.asarray(interp.evaluate(t1)), np.asarray(out.y1), atol=1e-11
        )

    # Dopri8 dense=True vs dense=False: exact same y1, while dense=True hits 7th-order interpolation.
    d8 = Dopri8()
    st_d8 = d8.init(ctx_ode, t0, t1, y0, None)
    out_dense = d8.step(ctx_ode, t0, t1, y0, None, st_d8, no_jump, dense=True)
    out_nodense = d8.step(ctx_ode, t0, t1, y0, None, st_d8, no_jump, dense=False)
    np.testing.assert_allclose(
        np.asarray(out_dense.y1), np.asarray(out_nodense.y1), atol=1e-15
    )
    d8_mid_errs: list[float] = []
    for h_step in (0.25, 0.125, 0.0625):
        th = jnp.float64(h_step)
        st_h = d8.init(ctx_ode, t0, th, y0, None)
        out_h = d8.step(ctx_ode, t0, th, y0, None, st_h, no_jump, dense=True)
        interp_h = PolynomialRKInterpolation.from_local_data(t0, th, out_h.dense_info)
        y_mid_ref = _nonlinear_polar_exact(0.5 * h_step)
        d8_mid_errs.append(
            float(
                np.linalg.norm(
                    np.asarray(interp_h.evaluate(jnp.float64(0.5 * h_step))) - y_mid_ref
                )
            )
        )
    # 7th-order dense polynomial has O(h^8) local error at the step midpoint.
    assert _measured_order(d8_mid_errs[1], d8_mid_errs[2]) >= 7.3
    assert d8_mid_errs[2] < 1e-10


@pytest.mark.strict_jax
def test_fsal_and_precision_policy_mixed_accumulation() -> None:
    """Tsit5 honors 8-placement TemporalPrecisionPolicy and preserves float32 state."""
    policy = TemporalPrecisionPolicy(
        state_dtype="float32",
        stage_dtype="float32",
        accumulation_dtype="float64",
    )
    ctx = TemporalStepContext(
        drift=lambda t, y, args: -jnp.float32(0.5) * y,
        precision=policy,
    )
    y0 = jnp.array([1.0, 2.0], dtype=jnp.float32)
    solver = Tsit5()
    st = solver.init(ctx, jnp.float32(0.0), jnp.float32(1.0), y0, None)
    out = solver.step(
        ctx,
        jnp.float32(0.0),
        jnp.float32(0.1),
        y0,
        None,
        st,
        jnp.asarray(False, dtype=jnp.bool_),
    )
    assert out.y1.dtype == jnp.float32
    assert out.y_error is not None and out.y_error.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(out.y1), np.asarray(y0) * math.exp(-0.05), rtol=1e-6
    )


# ---------------------------------------------------------------------------
# 3. Stiff Robertson, Stiff Van der Pol (mu=100), Stiff IMEX, Complex, PyTree, vmap
# ---------------------------------------------------------------------------


def _run_adaptive_loop(
    solver: AbstractTemporalSolver,
    controller: PIDController,
    ctx: TemporalStepContext,
    t0: float,
    t1: float,
    y0: Any,
    dt0: float,
    max_steps: int = 2000,
) -> tuple[Any, Array, Array]:
    t0_arr = jnp.float64(t0)
    t1_arr = jnp.float64(t1)
    prop = controller.init(t0_arr, t1_arr, y0, jnp.float64(dt0))
    s_init = solver.init(ctx, t0_arr, t1_arr, y0, None)
    err_order = solver.capabilities.embedded_order or solver.capabilities.order or 1

    type Carry = tuple[Array, Array, Any, Any, Any, Array, Array, Array]
    init_carry: Carry = (
        t0_arr,
        prop.t1,
        y0,
        s_init,
        prop.controller_state,
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.int32(0),
        jnp.int32(TemporalStatus.SUCCESS),
    )

    def cond_fn(c: Carry) -> Array:
        t_c, _, _, _, _, _, steps, status = c
        return (
            (t_c < t1_arr)
            & (steps < jnp.int32(max_steps))
            & (status == jnp.int32(TemporalStatus.SUCCESS))
        )

    def body_fn(c: Carry) -> Carry:
        t_c, t_n, y_c, s_st, c_st, jump, steps, _ = c
        out = solver.step(ctx, t_c, t_n, y_c, None, s_st, jump)
        nl_fail = out.status != jnp.int32(TemporalStatus.SUCCESS)
        adapt = controller.adapt_step_size(
            t_c,
            t_n,
            y_c,
            out.y1,
            out.y_error,
            c_st,
            error_order=err_order,
            t_final=t1_arr,
            made_jump=jump,
            nonlinear_failed=nl_fail,
        )
        y_next = jax.tree.map(
            lambda new, old: jnp.where(adapt.keep_step, new, old), out.y1, y_c
        )
        s_next = jax.tree.map(
            lambda new, old: jnp.where(adapt.keep_step, new, old),
            out.solver_state,
            s_st,
        )
        return (
            adapt.t0_next,
            adapt.t1_next,
            y_next,
            s_next,
            adapt.controller_state,
            adapt.made_jump,
            steps + jnp.int32(1),
            adapt.status,
        )

    _, _, y_end, _, _, _, total_steps, status_end = jax.lax.while_loop(
        cond_fn, body_fn, init_carry
    )
    return y_end, total_steps, status_end


def test_kvaerno5_stiff_robertson_and_van_der_pol() -> None:
    """Kvaerno5 + PIDController solves stiff Robertson and Van der Pol (mu=100) stably."""

    def robertson_rhs(t: Array, y: Array, args: Any) -> Array:
        del t, args
        y1, y2, y3 = y[0], y[1], y[2]
        dy1 = -0.04 * y1 + 1.0e4 * y2 * y3
        dy2 = 0.04 * y1 - 1.0e4 * y2 * y3 - 3.0e7 * y2 * y2
        dy3 = 3.0e7 * y2 * y2
        return jnp.stack((dy1, dy2, dy3))

    solver = Kvaerno5(ImplicitStagePolicy(rtol=1e-7, atol=1e-10, max_newton_steps=12))
    ctrl = PIDController(rtol=1e-6, atol=1e-9, pcoeff=0.2, icoeff=0.4)
    ctx_rob = TemporalStepContext(drift=robertson_rhs)
    y0_rob = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
    y_rob, steps_rob, st_rob = _run_adaptive_loop(
        solver, ctrl, ctx_rob, 0.0, 40.0, y0_rob, dt0=1e-5, max_steps=1500
    )
    assert int(st_rob) == int(TemporalStatus.SUCCESS)
    assert int(steps_rob) < 800
    # Mass conservation y1 + y2 + y3 = 1 and Hairer-Wanner reference at t = 40.
    assert abs(float(jnp.sum(y_rob)) - 1.0) < 1e-8
    np.testing.assert_allclose(
        np.asarray(y_rob),
        np.array([0.71582707, 9.185535e-6, 0.28416374]),
        rtol=2e-3,
        atol=1e-7,
    )

    # Stiff Van der Pol oscillator (mu = 100) on [0, 5].
    def vdp_rhs(t: Array, y: Array, args: Any) -> Array:
        del t, args
        x, v = y[0], y[1]
        return jnp.stack((v, 100.0 * ((1.0 - x * x) * v - x)))

    ctx_vdp = TemporalStepContext(drift=vdp_rhs)
    y0_vdp = jnp.array([2.0, 0.0], dtype=jnp.float64)
    y_vdp, steps_vdp, st_vdp = _run_adaptive_loop(
        solver,
        PIDController(rtol=1e-6, atol=1e-8, pcoeff=0.2, icoeff=0.4),
        ctx_vdp,
        0.0,
        5.0,
        y0_vdp,
        dt0=1e-4,
        max_steps=1500,
    )
    assert int(st_vdp) == int(TemporalStatus.SUCCESS)
    assert int(steps_vdp) < 1000
    assert bool(jnp.all(jnp.isfinite(y_vdp)))
    assert abs(float(y_vdp[0])) < 2.2


@pytest.mark.strict_jax
def test_kencarp4_stiff_split_complex_pytree_and_vmap() -> None:
    """KenCarp4, Kvaerno5, and Tsit5 handle stiff split, complex128, nested PyTrees, and vmap."""
    # Stiff linear decay + mild nonlinear forcing: y' = -50*y + 0.1*sin(y).
    lam = jnp.float64(-50.0)
    ctx_stiff = TemporalStepContext(
        drift=lambda t, y, args: jnp.float64(0.1) * jnp.sin(y),
        implicit_rhs=lambda t, y, args: lam * y,
    )
    y0 = jnp.array([1.0], dtype=jnp.float64)
    y_kc, st_kc = _integrate_fixed_grid(
        KenCarp4(rtol=1e-10, atol=1e-12), ctx_stiff, y0, 0.0, 1.0, 20
    )
    assert int(st_kc) == int(TemporalStatus.SUCCESS)
    # Fixed point of -50*y + 0.1*sin(y) = 0 is y = 0; decayed cleanly without instability.
    assert abs(float(y_kc[0])) < 1e-10

    # Complex128 Schrodinger phase evolution: y' = (-0.5 - 2i) y.
    omega = jnp.complex128(-0.5 - 2.0j)
    ctx_cplx = TemporalStepContext(drift=lambda t, y, args: omega * y)
    y0_c = jnp.array([1.0 + 0.5j], dtype=jnp.complex128)
    exact_c = y0_c * jnp.exp(omega * jnp.complex128(1.0))
    for solver in (Tsit5(), Kvaerno5(rtol=1e-11, atol=1e-12)):
        y_c, st_c = _integrate_fixed_grid(solver, ctx_cplx, y0_c, 0.0, 1.0, 16)
        assert int(st_c) == int(TemporalStatus.SUCCESS)
        assert y_c.dtype == jnp.complex128
        np.testing.assert_allclose(np.asarray(y_c), np.asarray(exact_c), atol=1e-6)

    # Nested PyTree state for Tsit5 and Kvaerno4.
    def tree_rhs(t: Array, state: dict[str, Array], args: Any) -> dict[str, Array]:
        del t, args
        return {"q": state["p"], "p": -state["q"]}

    y0_tree = {
        "q": jnp.array([1.0], dtype=jnp.float64),
        "p": jnp.array([0.0], dtype=jnp.float64),
    }
    ctx_tree = TemporalStepContext(drift=tree_rhs)
    for solver in (Tsit5(), Kvaerno4(rtol=1e-11, atol=1e-12)):
        y_t, st_t = _integrate_fixed_grid(solver, ctx_tree, y0_tree, 0.0, 1.0, 16)
        assert int(st_t) == int(TemporalStatus.SUCCESS)
        np.testing.assert_allclose(np.asarray(y_t["q"]), [math.cos(1.0)], atol=1e-6)
        np.testing.assert_allclose(np.asarray(y_t["p"]), [-math.sin(1.0)], atol=1e-6)

    # jax.vmap over a batch of decay rates with Kvaerno5 and KenCarp4.
    rates = jnp.array([-1.0, -5.0, -25.0], dtype=jnp.float64)

    def solve_one_rate(rate: Array) -> Array:
        ctx_r = TemporalStepContext(
            drift=lambda t, y, a: jnp.zeros_like(y),
            implicit_rhs=lambda t, y, a: a * y,
        )
        y_out, _ = _integrate_fixed_grid(
            KenCarp4(rtol=1e-10, atol=1e-12),
            ctx_r,
            jnp.array([1.0], dtype=jnp.float64),
            0.0,
            0.5,
            64,
            args=rate,
        )
        return y_out[0]

    batched = jax.jit(jax.vmap(solve_one_rate))(rates)
    np.testing.assert_allclose(
        np.asarray(batched), np.exp(np.asarray(rates) * 0.5), rtol=2e-5
    )


def test_implicit_stage_early_abort_and_fsal_reuse_invalidation() -> None:
    """Implicit stage failure aborts early with NONLINEAR_SOLVE_FAILED; FSAL honors made_jump."""
    # Steep cubic ODE with huge step and max_newton_steps=1 forces Newton failure on stage 1.
    ctx_hard = TemporalStepContext(drift=lambda t, y, a: -1000.0 * (y**3))
    y0 = jnp.array([2.0], dtype=jnp.float64)
    tight_solver = Kvaerno5(
        ImplicitStagePolicy(rtol=1e-14, atol=1e-15, max_newton_steps=1, kappa=1e-4)
    )
    st0 = tight_solver.init(ctx_hard, jnp.float64(0.0), jnp.float64(5.0), y0, None)
    out = tight_solver.step(
        ctx_hard,
        jnp.float64(0.0),
        jnp.float64(5.0),
        y0,
        None,
        st0,
        jnp.asarray(False, dtype=jnp.bool_),
    )
    assert int(out.status) == int(TemporalStatus.NONLINEAR_SOLVE_FAILED)
    # Early abort stops right after stage 1 fails (1 Newton iteration, not 6 stages * 1).
    assert int(out.nonlinear_iterations) == 1

    # Verify FSAL state updates and invalidates cleanly on made_jump=True.
    tsit = Tsit5()
    ctx_lin = TemporalStepContext(drift=lambda t, y, a: -y)
    t_st0 = tsit.init(ctx_lin, jnp.float64(0.0), jnp.float64(1.0), y0, None)
    assert not bool(t_st0.fsal_valid)
    t_out1 = tsit.step(
        ctx_lin,
        jnp.float64(0.0),
        jnp.float64(0.1),
        y0,
        None,
        t_st0,
        jnp.asarray(False, dtype=jnp.bool_),
    )
    assert bool(t_out1.solver_state.fsal_valid)
    # Corrupt cached fsal_f and verify made_jump=True ignores it and recomputes exact step!
    corrupted = type(t_out1.solver_state)(
        fsal_f=jnp.array([9999.0], dtype=jnp.float64),
        fsal_valid=jnp.asarray(True, dtype=jnp.bool_),
    )
    t_out2 = tsit.step(
        ctx_lin,
        jnp.float64(0.1),
        jnp.float64(0.2),
        t_out1.y1,
        None,
        corrupted,
        jnp.asarray(True, dtype=jnp.bool_),
    )
    np.testing.assert_allclose(
        np.asarray(t_out2.y1), np.asarray(y0) * math.exp(-0.2), atol=1e-10
    )


@pytest.mark.parametrize("solver", [Kvaerno3(), Sil3()], ids=["kvaerno3", "sil3"])
def test_zero_width_implicit_step_does_not_pollute_fsal(
    solver: AbstractTemporalSolver,
) -> None:
    def unit_drift(t: Array, y: Array, args: None) -> Array:
        del t, args
        return jnp.ones_like(y)

    ctx = TemporalStepContext(drift=unit_drift)
    t0, t1 = jnp.float64(0.0), jnp.float64(1.0)
    y0 = jnp.asarray([0.0], dtype=jnp.float64)
    no_jump = jnp.asarray(False)
    state = solver.init(ctx, t0, t1, y0, None)
    zero = solver.step(ctx, t0, t0, y0, None, state, no_jump)
    assert int(zero.status) == int(TemporalStatus.SUCCESS)
    out = solver.step(ctx, t0, t1, zero.y1, None, zero.solver_state, no_jump)
    assert int(out.status) == int(TemporalStatus.SUCCESS)
    np.testing.assert_allclose(out.y1, [1.0], rtol=1e-14)


# ---------------------------------------------------------------------------
# 4. Stochastic RK Strong Convergence Orders (Native VirtualBrownianTree!)
# ---------------------------------------------------------------------------


def _run_sde_batch(
    solver: AbstractTemporalSolver,
    drift: Callable[[Array, Any, Any], Any],
    diffusion_apply: Callable[[Array, Any, Any, Array], Any],
    y0: Array,
    keys: Array,
    num_steps: int,
    *,
    levy_area: LevyAreaKind = "brownian",
    noise_shape: tuple[int, ...] = (1,),
) -> tuple[Array, Array]:
    def solve_path(key: Array) -> tuple[Array, Array]:
        tree = VirtualBrownianTree(
            t0=0.0,
            t1=1.0,
            tol=2.0**-12,
            shape=noise_shape,
            key=key,
            levy_area=levy_area,
        )
        ctx = TemporalStepContext(
            drift=drift,
            diffusion_apply=diffusion_apply,
            brownian=tree,
        )
        y_end, status = _integrate_fixed_grid(solver, ctx, y0, 0.0, 1.0, num_steps)
        w_total = tree.evaluate(0.0, 1.0).W
        return y_end, w_total

    return jax.jit(jax.vmap(solve_path))(keys)


def test_ito_sde_strong_orders_euler_and_milstein_with_wiener_terms() -> None:
    """Euler hits strong 0.5 and ItoMilstein hits strong 1.0 across dense/diagonal/operator WienerTerms."""
    mu = jnp.float64(0.25)
    sigma = jnp.float64(0.4)
    y0 = jnp.array([1.0], dtype=jnp.float64)
    keys = jr.split(jr.key(101), 48)

    def drift(t: Array, y: Array, args: Any) -> Array:
        del t, args
        return mu * y

    def diff(t: Array, y: Array, args: Any, dW: Array) -> Array:
        del t, args
        return sigma * y * dW

    # Euler (strong 0.5) on 1D GBM (Itô) with enough paths for low MC variance.
    euler_keys = jr.split(jr.key(101), 256)
    y_e_c, w_tot = _run_sde_batch(Euler(), drift, diff, y0, euler_keys, 16)
    y_e_f, _ = _run_sde_batch(Euler(), drift, diff, y0, euler_keys, 64)
    y_exact = jnp.exp((mu - 0.5 * sigma * sigma) * 1.0 + sigma * w_tot)
    err_e_c = float(jnp.sqrt(jnp.mean((y_e_c - y_exact) ** 2)))
    err_e_f = float(jnp.sqrt(jnp.mean((y_e_f - y_exact) ** 2)))
    assert _measured_order(err_e_c, err_e_f, ratio=4.0) >= 0.44

    # ItoMilstein (strong 1.0) using combined dense + diagonal + AbstractLinearOperator WienerTerms!
    s1, s2, s3 = jnp.float64(0.2), jnp.float64(0.15), jnp.float64(0.18)
    vec_space = ArraySpace((2,), dtype=jnp.float64)
    scalar_space = ArraySpace((1,), dtype=jnp.float64)
    terms = (
        WienerTerm(
            "dense_w",
            lambda t, y, a: (s1 * y)[:, None],
            (1,),
            structure="commutative",
            representation="dense",
        ),
        WienerTerm(
            "diag_w",
            lambda t, y, a: s2 * y,
            (2,),
            structure="commutative",
            representation="diagonal",
        ),
        WienerTerm(
            "op_w",
            lambda t, y, a: FunctionLinearOperator(
                lambda v: s3 * y * v[0],
                source=scalar_space,
                target=vec_space,
                closure_convert=False,
            ),
            (1,),
            structure="commutative",
            representation="operator",
        ),
    )
    combined_apply = build_wiener_diffusion_apply(terms)
    y0_2d = jnp.array([1.0, 1.5], dtype=jnp.float64)
    y_m_c, w4 = _run_sde_batch(
        ItoMilstein(), drift, combined_apply, y0_2d, keys, 8, noise_shape=(4,)
    )
    y_m_f, _ = _run_sde_batch(
        ItoMilstein(), drift, combined_apply, y0_2d, keys, 32, noise_shape=(4,)
    )
    # Exact commutative Itô solution: each component i driven by s1*W0 + s2*W_{1+i} + s3*W3.
    quad_var = s1 * s1 + s2 * s2 + s3 * s3
    exponent = jnp.stack(
        (
            (mu - 0.5 * quad_var) + s1 * w4[:, 0] + s2 * w4[:, 1] + s3 * w4[:, 3],
            (mu - 0.5 * quad_var) + s1 * w4[:, 0] + s2 * w4[:, 2] + s3 * w4[:, 3],
        ),
        axis=-1,
    )
    y_exact_2d = y0_2d[None, :] * jnp.exp(exponent)
    err_m_c = float(jnp.sqrt(jnp.mean((y_m_c - y_exact_2d) ** 2)))
    err_m_f = float(jnp.sqrt(jnp.mean((y_m_f - y_exact_2d) ** 2)))
    assert _measured_order(err_m_c, err_m_f, ratio=4.0) >= 0.90


@pytest.mark.parametrize(
    ("solver", "min_order"),
    [
        pytest.param(Heun(), 0.5, id="Heun-strat"),
        pytest.param(ExplicitMidpoint(), 0.5, id="ExplicitMidpoint-strat"),
        pytest.param(Ralston(), 0.5, id="Ralston-strat"),
        pytest.param(ReversibleHeun(), 0.5, id="ReversibleHeun-strat"),
        pytest.param(EulerHeun(), 0.5, id="EulerHeun-strat"),
        pytest.param(StratonovichMilstein(), 0.9, id="StratonovichMilstein-1.0"),
    ],
)
def test_stratonovich_sde_strong_orders(
    solver: AbstractTemporalSolver, min_order: float
) -> None:
    """Stratonovich solvers converge to the Stratonovich solution with expected strong order."""
    mu = jnp.float64(0.2)
    sigma = jnp.float64(0.45)
    y0 = jnp.array([1.0], dtype=jnp.float64)
    keys = jr.split(jr.key(202), 32)

    def drift(t: Array, y: Array, args: Any) -> Array:
        del t, args
        return mu * y

    def diff(t: Array, y: Array, args: Any, dW: Array) -> Array:
        del t, args
        return sigma * y * dW

    y_c, w_tot = _run_sde_batch(solver, drift, diff, y0, keys, 8)
    y_f, _ = _run_sde_batch(solver, drift, diff, y0, keys, 32)
    # Exact Stratonovich GBM has NO -0.5*sigma^2 correction.
    y_exact = jnp.exp(mu * 1.0 + sigma * w_tot)
    err_c = float(jnp.sqrt(jnp.mean((y_c - y_exact) ** 2)))
    err_f = float(jnp.sqrt(jnp.mean((y_f - y_exact) ** 2)))
    assert _measured_order(err_c, err_f, ratio=4.0) >= min_order


@pytest.mark.parametrize(
    "solver",
    [
        pytest.param(SRA1(), id="SRA1-1.5"),
        pytest.param(ShARK(), id="ShARK-1.5"),
    ],
)
def test_additive_sde_strong15_orders_with_space_time_levy_area(
    solver: AbstractTemporalSolver,
) -> None:
    """SRA1 and ShARK achieve strong order 1.5 using native SpaceTimeLevyArea (W, H)."""
    y0 = jnp.array([0.5], dtype=jnp.float64)
    keys = jr.split(jr.key(303), 32)

    def drift(t: Array, y: Array, args: Any) -> Array:
        del t, args
        return jnp.sin(y) - 0.5 * y

    def diff(t: Array, y: Array, args: Any, dW: Array) -> Array:
        del y, args
        return (0.4 + 0.2 * t) * dW

    y_ref, _ = _run_sde_batch(solver, drift, diff, y0, keys, 256, levy_area="space_time")
    y_c, _ = _run_sde_batch(solver, drift, diff, y0, keys, 8, levy_area="space_time")
    y_f, _ = _run_sde_batch(solver, drift, diff, y0, keys, 32, levy_area="space_time")
    err_c = float(jnp.sqrt(jnp.mean((y_c - y_ref) ** 2)))
    err_f = float(jnp.sqrt(jnp.mean((y_f - y_ref) ** 2)))
    order = _measured_order(err_c, err_f, ratio=4.0)
    assert order >= 1.35, f"{solver.solver_id} strong order {order:.3f} < 1.35"


def test_antithetic_path_sign_coupling() -> None:
    """path_sign=-1 negates Brownian increments exactly for antithetic variance reduction."""
    tree = VirtualBrownianTree(
        t0=0.0, t1=1.0, tol=2.0**-10, shape=(1,), key=jr.key(77), levy_area="space_time"
    )
    y0 = jnp.array([0.0], dtype=jnp.float64)
    diff = lambda t, y, a, dW: dW
    ctx_pos = TemporalStepContext(
        diffusion_apply=diff, brownian=tree, path_sign=jnp.float64(1.0)
    )
    ctx_neg = TemporalStepContext(
        diffusion_apply=diff, brownian=tree, path_sign=jnp.float64(-1.0)
    )
    out_p = ShARK().step(
        ctx_pos,
        jnp.float64(0.0),
        jnp.float64(1.0),
        y0,
        None,
        None,
        jnp.asarray(False, dtype=jnp.bool_),
    )
    out_n = ShARK().step(
        ctx_neg,
        jnp.float64(0.0),
        jnp.float64(1.0),
        y0,
        None,
        None,
        jnp.asarray(False, dtype=jnp.bool_),
    )
    np.testing.assert_allclose(np.asarray(out_p.y1 + out_n.y1), [0.0], atol=1e-15)


# ---------------------------------------------------------------------------
# 5. Unified Native Event Engine & Rollback Tests
# ---------------------------------------------------------------------------


def test_event_directional_crossings_and_pytree_mask() -> None:
    """DifferentialEvent honors direction=-1/0/+1 and preserves PyTree event_mask."""
    t0, t1 = jnp.float64(0.0), jnp.float64(1.0)
    y0 = jnp.array([-0.3], dtype=jnp.float64)
    y1 = jnp.array([0.7], dtype=jnp.float64)
    interp = LocalLinearInterpolation(t0, t1, y0, y1)

    # Upward crossing y(t) = -0.3 + t crosses 0 at t* = 0.3.
    cond_up = DifferentialEventCondition(lambda t, y, a: y[0], direction=1)
    cond_down = DifferentialEventCondition(lambda t, y, a: y[0], direction=-1)
    event = DifferentialEvent({"down": cond_down, "up": cond_up})
    res = detect_and_resolve_events(event, interp, t0, t1, y0, y1, None)

    assert bool(res.triggered)
    assert bool(res.terminal)
    assert not bool(res.root_failed)
    assert not bool(res.grazing)
    assert not bool(res.simultaneous)
    assert int(res.winning_index) == 1
    assert set(res.event_mask.keys()) == {"down", "up"}
    assert not bool(res.event_mask["down"])
    assert bool(res.event_mask["up"])
    np.testing.assert_allclose(float(res.event_time), 0.3, atol=1e-12)
    np.testing.assert_allclose(np.asarray(res.pre_state), [0.0], atol=1e-12)


def test_event_earliest_time_and_priority_arbitration() -> None:
    """Earliest event wins; simultaneous ties break by highest priority then lowest index."""
    t0, t1 = jnp.float64(0.0), jnp.float64(1.0)
    y0 = jnp.array([0.0], dtype=jnp.float64)
    y1 = jnp.array([1.0], dtype=jnp.float64)
    interp = LocalLinearInterpolation(t0, t1, y0, y1)

    # Distinct crossing times: 0.6 vs 0.25 -> 0.25 must win even with lower priority.
    c_late_high = DifferentialEventCondition(
        lambda t, y, a: y[0] - 0.6, direction=1, priority=10
    )
    c_early_low = DifferentialEventCondition(
        lambda t, y, a: y[0] - 0.25, direction=1, priority=1
    )
    res_earliest = detect_and_resolve_events(
        DifferentialEvent([c_late_high, c_early_low]), interp, t0, t1, y0, y1, None
    )
    assert bool(res_earliest.triggered)
    assert int(res_earliest.winning_index) == 1
    assert not bool(res_earliest.simultaneous)
    np.testing.assert_allclose(float(res_earliest.event_time), 0.25, atol=1e-12)

    # Simultaneous within tolerance: highest priority wins and simultaneous=True.
    c_sim_low = DifferentialEventCondition(
        lambda t, y, a: y[0] - 0.5, direction=1, priority=1
    )
    c_sim_high = DifferentialEventCondition(
        lambda t, y, a: y[0] - (0.5 + 1e-12), direction=1, priority=5
    )
    res_sim = detect_and_resolve_events(
        DifferentialEvent([c_sim_low, c_sim_high], simultaneous_tolerance=1e-9),
        interp,
        t0,
        t1,
        y0,
        y1,
        None,
    )
    assert bool(res_sim.triggered)
    assert bool(res_sim.simultaneous)
    assert int(res_sim.winning_index) == 1


def test_event_nonterminal_reset_and_made_jump_suppression() -> None:
    """Non-terminal reset transforms state and made_jump suppresses immediate re-trigger."""
    t0, t1 = jnp.float64(0.0), jnp.float64(1.0)
    # Falling ball: y = [q, v] with q(t) = 0.4 - t, v(t) = -1.0; hits q=0 at t*=0.4.
    y0 = jnp.array([0.4, -1.0], dtype=jnp.float64)
    y1 = jnp.array([-0.6, -1.0], dtype=jnp.float64)
    interp = LocalLinearInterpolation(t0, t1, y0, y1)

    cond = DifferentialEventCondition(
        lambda t, y, a: y[0],
        direction=0,
        terminal=False,
        reset=lambda t, y, a: jnp.stack((y[0], -0.8 * y[1])),
    )
    event = DifferentialEvent(cond, minimum_event_separation=1e-12)
    res = detect_and_resolve_events(event, interp, t0, t1, y0, y1, None)
    assert bool(res.triggered)
    assert not bool(res.terminal)
    np.testing.assert_allclose(float(res.event_time), 0.4, atol=1e-12)
    np.testing.assert_allclose(np.asarray(res.post_state), [0.0, 0.8], atol=1e-12)

    # Next step starts right after reset with roundoff q = -1e-15 moving upward -> suppressed!
    y_after_0 = jnp.array([-1e-15, 0.8], dtype=jnp.float64)
    y_after_1 = jnp.array([0.4, 0.8], dtype=jnp.float64)
    interp_next = LocalLinearInterpolation(
        jnp.float64(0.4), jnp.float64(0.9), y_after_0, y_after_1
    )
    res_next = detect_and_resolve_events(
        event,
        interp_next,
        jnp.float64(0.4),
        jnp.float64(0.9),
        y_after_0,
        y_after_1,
        None,
        made_jump=True,
        last_event_time=res.event_time,
    )
    assert not bool(res_next.triggered)


def test_event_from_guard_plan_and_saltation_logdet() -> None:
    """from_guard_plan bridges HybridGuardPlan + HybridEventPlan and computes saltation_logdet."""
    guard_plan = HybridGuardPlan(
        lambda t, y, a: y[0],
        direction=-1,
        priority=2,
        terminal=False,
        guard_id="floor-bounce",
    )
    # 1D bouncing ball: q' = v, v' = -g; reset: q+ = q, v+ = -e * v with e = 0.8.
    restitution = 0.8
    g_acc = 9.81
    vf = lambda t, y, a: jnp.stack((y[1], jnp.float64(-g_acc)))
    reset = lambda t, y, a: jnp.stack((y[0], -restitution * y[1]))
    hybrid_plan = HybridEventPlan(
        guard_plan,
        reset,
        vf,
        vf,
        dense_diagnostics=True,
        plan_id="ball-bounce-plan",
    )
    cond = DifferentialEventCondition.from_guard_plan(guard_plan, hybrid_plan=hybrid_plan)
    assert cond.direction == -1
    assert cond.priority == 2
    assert not cond.terminal

    # Exact cubic Hermite trajectory of q(t) = 1.0 - 0.5*g*t^2 on [0, 0.6].
    t0, t1 = jnp.float64(0.0), jnp.float64(0.6)
    y0 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    y1 = jnp.array([1.0 - 0.5 * g_acc * 0.36, -g_acc * 0.6], dtype=jnp.float64)
    dt = t1 - t0
    k0 = dt * vf(t0, y0, None)
    k1 = dt * vf(t1, y1, None)
    interp = ThirdOrderHermiteInterpolation(t0, t1, y0, y1, k0, k1)
    res = detect_and_resolve_events(DifferentialEvent(cond), interp, t0, t1, y0, y1, None)
    t_exact = math.sqrt(2.0 / g_acc)
    assert bool(res.triggered)
    np.testing.assert_allclose(float(res.event_time), t_exact, atol=1e-11)
    # Analytical saltation determinant for elastic/inelastic floor bounce is det(S) = e^2!
    # Check: S = [[ -e, 0 ], [ -(1+e)g/v-, -e ]] -> det(S) = e^2 -> log|det(S)| = 2*ln(e).
    np.testing.assert_allclose(
        float(res.saltation_logdet), 2.0 * math.log(restitution), atol=1e-8
    )


def test_event_exact_ift_gradient_and_grazing_nan() -> None:
    """jax.grad matches analytical dt*/dp and returns NaN on grazing without clipping."""

    # Curve y(t) = t^2 - p on [0, 2]: root t*(p) = sqrt(p), dt*/dp = 1 / (2 * sqrt(p)).
    def event_time_for_param(param: Array) -> Array:
        t0, t1 = jnp.float64(0.0), jnp.float64(2.0)
        # Exact quadratic polynomial on [0, 2]: theta = t / 2 => y(theta) = 4 * theta^2.
        coeffs = jnp.array([[0.0], [0.0], [4.0]], dtype=jnp.float64)
        interp = PolynomialRKInterpolation(t0, t1, coeffs)
        y0 = interp.evaluate(t0)
        y1 = interp.evaluate(t1)
        # Include an inactive second guard to confirm zero 0 * NaN contamination.
        c_active = DifferentialEventCondition(lambda t, y, a: y[0] - a, direction=1)
        c_inactive = DifferentialEventCondition(
            lambda t, y, a: y[0] - jnp.float64(100.0), direction=1
        )
        event = DifferentialEvent((c_active, c_inactive))
        res = detect_and_resolve_events(event, interp, t0, t1, y0, y1, param)
        return res.event_time

    p0 = jnp.float64(1.44)
    t_val, grad_p = jax.value_and_grad(event_time_for_param)(p0)
    np.testing.assert_allclose(float(t_val), 1.2, atol=1e-12)
    np.testing.assert_allclose(float(grad_p), 1.0 / (2.0 * 1.2), atol=1e-11)

    # Also test parameter captured inside guard closure via jax.grad.
    def closure_event_time(threshold: Array) -> Array:
        t0, t1 = jnp.float64(0.0), jnp.float64(2.0)
        coeffs = jnp.array([[0.0], [0.0], [4.0]], dtype=jnp.float64)
        interp = PolynomialRKInterpolation(t0, t1, coeffs)
        ev = DifferentialEvent(
            DifferentialEventCondition(lambda t, y, a: y[0] - threshold, direction=1)
        )
        return detect_and_resolve_events(
            ev, interp, t0, t1, interp.evaluate(t0), interp.evaluate(t1), None
        ).event_time

    grad_closure = jax.grad(closure_event_time)(jnp.float64(0.81))
    np.testing.assert_allclose(float(grad_closure), 1.0 / (2.0 * 0.9), atol=1e-11)

    # Grazing crossing: g(t) = 1e-10 * (t - p) has |dg/dt| = 1e-10 <= grazing_tol=1e-8 -> NaN grad!
    def grazing_event_time(shift: Array) -> Array:
        t0, t1 = jnp.float64(0.0), jnp.float64(1.0)
        y0 = jnp.array([0.0], dtype=jnp.float64)
        y1 = jnp.array([1.0], dtype=jnp.float64)
        interp = LocalLinearInterpolation(t0, t1, y0, y1)
        ev = DifferentialEvent(
            DifferentialEventCondition(
                lambda t, y, a: jnp.float64(1e-10) * (y[0] - shift), direction=1
            ),
            grazing_tolerance=1e-8,
        )
        return detect_and_resolve_events(ev, interp, t0, t1, y0, y1, None).event_time

    t0, t1 = jnp.float64(0.0), jnp.float64(1.0)
    ev_graz = DifferentialEvent(
        DifferentialEventCondition(
            lambda t, y, a: jnp.float64(1e-10) * (y[0] - 0.5), direction=1
        ),
        grazing_tolerance=1e-8,
    )
    res_graz = detect_and_resolve_events(
        ev_graz,
        LocalLinearInterpolation(
            t0,
            t1,
            jnp.array([0.0], dtype=jnp.float64),
            jnp.array([1.0], dtype=jnp.float64),
        ),
        t0,
        t1,
        jnp.array([0.0], dtype=jnp.float64),
        jnp.array([1.0], dtype=jnp.float64),
        None,
    )
    assert bool(res_graz.triggered)
    assert bool(res_graz.grazing)
    grad_graz = jax.grad(grazing_event_time)(jnp.float64(0.5))
    assert bool(jnp.isnan(grad_graz))


def test_steady_state_condition_boolean_event() -> None:
    """SteadyStateCondition monitors ||f(t, y, args)|| <= 1 as a boolean terminal event."""
    vf = lambda t, y, a: -10.0 * y
    cond = SteadyStateCondition(rtol=1e-4, atol=1e-4, norm="rms")
    event = DifferentialEvent(cond)
    t0, t1 = jnp.float64(0.0), jnp.float64(1.0)
    y0 = jnp.array([1.0], dtype=jnp.float64)
    y1 = jnp.array([1e-6], dtype=jnp.float64)
    interp = LocalLinearInterpolation(t0, t1, y0, y1)

    res = detect_and_resolve_events(event, interp, t0, t1, y0, y1, None, vector_field=vf)
    assert bool(res.triggered)
    assert bool(res.terminal)
    np.testing.assert_allclose(float(res.event_time), 1.0, atol=1e-15)


def test_rollback_saves_and_dense_preserves_polynomial_domain() -> None:
    """rollback_saves_and_dense rewinds (t*, t_next] saves and truncates knot_ts only."""
    save_ts = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float64)
    ys = jnp.array([[1.0], [2.0], [3.0], [4.0], [0.0]], dtype=jnp.float64)
    knot_ts = jnp.array([0.0, 0.2, 0.8, 0.0], dtype=jnp.float64)
    step_t0 = jnp.array([0.0, 0.2, 0.0], dtype=jnp.float64)
    step_t1 = jnp.array([0.2, 0.8, 0.0], dtype=jnp.float64)

    rolled = rollback_saves_and_dense(
        event_time=jnp.float64(0.4),
        t_prev=jnp.float64(0.2),
        t_next=jnp.float64(0.8),
        triggered=True,
        save_ts=save_ts,
        save_ts_index=jnp.int32(4),
        ys=ys,
        knot_ts=knot_ts,
        step_t0=step_t0,
        step_t1=step_t1,
        dense_index=jnp.int32(2),
    )
    assert int(rolled.save_ts_index) == 2
    assert int(rolled.rewound_count) == 2
    assert rolled.ys is not None
    assert bool(jnp.all(jnp.isnan(rolled.ys[2:4])))
    assert float(rolled.ys[1, 0]) == 2.0
    assert rolled.knot_ts is not None
    assert rolled.step_t0 is not None and rolled.step_t1 is not None
    # knot_ts[2] truncated from 0.8 to 0.4 while step_t1[1] stays 0.8!
    np.testing.assert_allclose(float(rolled.knot_ts[2]), 0.4, atol=1e-15)
    np.testing.assert_allclose(float(rolled.step_t0[1]), 0.2, atol=1e-15)
    np.testing.assert_allclose(float(rolled.step_t1[1]), 0.8, atol=1e-15)

    # Verify NativeDenseInterpolation handles truncated event knot + post-reset segment!
    knots_full = rolled.knot_ts.at[3].set(1.0)
    t0_full = rolled.step_t0.at[2].set(0.4)
    t1_full = rolled.step_t1.at[2].set(1.0)
    # Segment 0: [0, 0.2] y=t; Segment 1 (poly on [0.2, 0.8]): y=t truncated at 0.4;
    # Segment 2 (post-reset on [0.4, 1.0]): y = 10 + (t - 0.4).
    y0_segs = jnp.array([[0.0], [0.2], [10.0]], dtype=jnp.float64)
    y1_segs = jnp.array([[0.2], [0.8], [10.6]], dtype=jnp.float64)
    dense = NativeDenseInterpolation(
        knots_full,
        t0_full,
        t1_full,
        (y0_segs, y1_segs),
        jnp.int32(3),
        LocalLinearInterpolation,
    )
    np.testing.assert_allclose(
        np.asarray(dense.evaluate(jnp.float64(0.4), left=True)), [0.4], atol=1e-14
    )
    np.testing.assert_allclose(
        np.asarray(dense.evaluate(jnp.float64(0.4), left=False)), [10.0], atol=1e-14
    )


def test_ssprk33_and_ssprk54_support_pytree_states_and_orders() -> None:
    """SSPRK33 and SSPRK54 integrate nested PyTree states at full theoretical order."""

    def rhs(t: Array, state: dict[str, Any], args: Any) -> dict[str, Any]:
        del t, args
        q = state["q"]
        p, z = state["pair"]
        return {"q": p, "pair": (-q, jnp.float64(-0.5) * z)}

    y0 = {
        "q": jnp.array([1.0], dtype=jnp.float64),
        "pair": (
            jnp.array([0.0], dtype=jnp.float64),
            jnp.array([2.0], dtype=jnp.float64),
        ),
    }
    exact_q = math.cos(1.0)
    exact_p = -math.sin(1.0)
    exact_z = 2.0 * math.exp(-0.5)
    ctx = TemporalStepContext(drift=rhs)

    for solver, expected_order in ((SSPRK33(), 3), (SSPRK54(), 4)):
        y_c, st_c = _integrate_fixed_grid(solver, ctx, y0, 0.0, 1.0, 8)
        y_f, st_f = _integrate_fixed_grid(solver, ctx, y0, 0.0, 1.0, 16)
        assert int(st_c) == int(TemporalStatus.SUCCESS)
        assert int(st_f) == int(TemporalStatus.SUCCESS)
        err_c = math.hypot(
            float(y_c["q"][0]) - exact_q,
            float(y_c["pair"][0][0]) - exact_p,
            float(y_c["pair"][1][0]) - exact_z,
        )
        err_f = math.hypot(
            float(y_f["q"][0]) - exact_q,
            float(y_f["pair"][0][0]) - exact_p,
            float(y_f["pair"][1][0]) - exact_z,
        )
        assert _measured_order(err_c, err_f) >= expected_order - 0.15


@pytest.mark.strict_jax
@pytest.mark.parametrize("representation", ["dense", "diagonal"])
@pytest.mark.parametrize("packed", [False, True], ids=["native", "packed"])
def test_additive_euler_preserves_fractional_noise_with_integral_coefficients(
    representation: WienerCoefficientRepresentation, packed: bool
) -> None:
    shape = (1, 1) if representation == "dense" else (1,)
    problem = DifferentialProblem(
        lambda t, y, a: jnp.zeros_like(y),
        jnp.zeros((1,), dtype=jnp.complex128 if packed else jnp.float64),
        t0=0.0,
        t1=1.0,
        wiener_terms=(
            WienerTerm(
                "unit-noise",
                lambda t, y, a: jnp.ones(shape, dtype=jnp.int32),
                (1,),
                structure="additive",
                representation=representation,
            ),
        ),
    )
    realization = WienerRealization(jr.key(3), (1,), support=(0.0, 1.0))
    result = solve_differential(
        problem,
        save_times=jnp.array([1.0], dtype=jnp.float64),
        realization=realization,
        dt0=1.0,
        complex_state_policy=ComplexStatePolicy("real_coordinates") if packed else None,
    )
    expected = realization.increments(0.0, 1.0)
    np.testing.assert_array_equal(np.asarray(result.terminal_state), np.asarray(expected))


@pytest.mark.strict_jax
def test_additive_euler_uses_operator_noise_source_dtype() -> None:
    source = ArraySpace((1,), dtype=jnp.float32)
    target = ArraySpace((1,), dtype=jnp.float64)
    op = FunctionLinearOperator(
        lambda dw: dw.astype(jnp.float64), source=source, target=target
    )
    problem = DifferentialProblem(
        lambda t, y, a: jnp.zeros_like(y),
        jnp.zeros((1,), dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
        wiener_terms=(
            WienerTerm(
                "operator-noise",
                lambda t, y, a: op,
                (1,),
                structure="additive",
                representation="operator",
            ),
        ),
    )
    realization = WienerRealization(jr.key(3), (1,), support=(0.0, 1.0))
    result = solve_differential(
        problem,
        save_times=jnp.array([1.0], dtype=jnp.float64),
        realization=realization,
        dt0=1.0,
    )
    expected = realization.increments(0.0, 1.0).astype(jnp.float32).astype(jnp.float64)
    np.testing.assert_array_equal(np.asarray(result.terminal_state), np.asarray(expected))


def test_wiener_diffusion_rejects_complex_contrib_on_real_state() -> None:
    """build_wiener_diffusion_apply fails closed with TypeError on real state + complex diffusion."""
    real_state = jnp.array([1.0, 2.0], dtype=jnp.float64)
    t0 = jnp.float64(0.0)
    d_w = jnp.array([0.3, -0.4], dtype=jnp.float64)

    dense_term = WienerTerm(
        "dense-complex",
        lambda t, y, a: jnp.array(
            [[1.0 + 0.5j, 0.0j], [0.0j, 1.0 - 0.5j]], dtype=jnp.complex128
        ),
        (2,),
    )
    diag_term = WienerTerm(
        "diag-complex",
        lambda t, y, a: jnp.array([1.0 + 0.25j, 0.5 - 0.75j], dtype=jnp.complex128),
        (2,),
        representation="diagonal",
    )
    real_space = ArraySpace((2,), dtype=jnp.float64)
    cplx_space = ArraySpace((2,), dtype=jnp.complex128)
    op_term = WienerTerm(
        "op-complex",
        lambda t, y, a: FunctionLinearOperator(
            lambda v: jnp.asarray(v, dtype=jnp.complex128) * jnp.complex128(1.0 + 1.0j),
            source=real_space,
            target=cplx_space,
            closure_convert=False,
        ),
        (2,),
        representation="operator",
    )

    for term in (dense_term, diag_term, op_term):
        apply_fn = build_wiener_diffusion_apply((term,))
        with pytest.raises(
            TypeError, match="Complex Wiener diffusion requires a complex-valued state"
        ):
            apply_fn(t0, real_state, None, d_w)


def test_dense_lu_ift_exact_for_non_holomorphic_complex_ode() -> None:
    """Implicit dense-lu IFT matches finite differences on non-holomorphic complex ODEs."""

    def rhs(t: Array, y: Array, p: Array) -> Array:
        del t
        return (
            -y
            - jnp.complex128(1.0j) * (jnp.abs(y) ** 2).astype(jnp.complex128) * y
            + p.astype(jnp.complex128) * jnp.conj(y)
        )

    y0 = jnp.array([0.8 + 0.3j, -0.4 + 0.6j], dtype=jnp.complex128)
    p0 = jnp.float64(0.35)

    def make_loss(policy: ImplicitStagePolicy) -> Callable[[Array], Array]:
        solver = ImplicitEuler(policy)

        def loss(p: Array) -> Array:
            ctx = TemporalStepContext(drift=rhs)
            y_end, _ = _integrate_fixed_grid(solver, ctx, y0, 0.0, 0.25, 4, args=p)
            return jnp.sum(jnp.real(y_end * jnp.conj(y_end)))

        return loss

    eps = jnp.float64(1e-6)
    ref_loss = make_loss(
        ImplicitStagePolicy(
            rtol=1e-12,
            atol=1e-13,
            derivative_route="dense-lu",
            complex_jacobian="real_split",
        )
    )
    fd_grad = float((ref_loss(p0 + eps) - ref_loss(p0 - eps)) / (2.0 * eps))

    policies = (
        ImplicitStagePolicy(
            rtol=1e-12,
            atol=1e-13,
            derivative_route="dense-lu",
            complex_jacobian="real_split",
        ),
        ImplicitStagePolicy(
            rtol=1e-12,
            atol=1e-13,
            derivative_route="dense-lu",
            complex_jacobian="holomorphic",
        ),
        ImplicitStagePolicy(
            rtol=1e-12, atol=1e-13, derivative_route="lu-preconditioned-gmres"
        ),
        ImplicitStagePolicy(rtol=1e-12, atol=1e-13, derivative_route="krylov"),
    )
    for policy in policies:
        grad_p = float(jax.grad(make_loss(policy))(p0))
        np.testing.assert_allclose(grad_p, fd_grad, rtol=1e-5, atol=1e-6)


def test_temporal_precision_policy_evidence_enforces_monotonic_widening() -> None:
    """evidence_for rejects implicit narrowing once None fields resolve against state dtype."""
    state_f64 = jnp.ones((2,), dtype=jnp.float64)
    time_f64 = jnp.float64(0.0)

    with pytest.raises(ValueError, match="narrower than stages"):
        TemporalPrecisionPolicy(
            stage_dtype=None, accumulation_dtype="float32"
        ).evidence_for(state_f64, time_f64)

    with pytest.raises(ValueError, match="narrower than accumulation"):
        TemporalPrecisionPolicy(
            accumulation_dtype=None, decision_dtype="float32"
        ).evidence_for(state_f64, time_f64)

    widened = TemporalPrecisionPolicy(
        state_dtype="float32",
        stage_dtype="float32",
        accumulation_dtype="float64",
        decision_dtype="float64",
    ).evidence_for(jnp.ones((2,), dtype=jnp.float32), jnp.float32(0.0))
    observed = dict(widened.observed)
    assert observed["compute"] == "float32"
    assert observed["accumulation"] == "float64"
    assert observed["certification"] == "float64"


def test_default_stage_policy_context_tolerance_propagation_and_explicit_override() -> (
    None
):
    """Unconfigured implicit solvers inherit context tolerances; explicit policies stay fixed."""

    def nonlinear_cubic(t: Array, y: Array, a: Any) -> Array:
        del t, a
        return jnp.float64(-2.0) * (y**3)

    y0 = jnp.array([1.0], dtype=jnp.float64)
    t0, t1 = jnp.float64(0.0), jnp.float64(0.3)
    false_flag = jnp.asarray(False, dtype=jnp.bool_)

    default_solver = Kvaerno5()
    explicit_solver = Kvaerno5(ImplicitStagePolicy(rtol=1e-1, atol=1e-1))

    ctx_loose = TemporalStepContext(
        drift=nonlinear_cubic, default_rtol=1e-1, default_atol=1e-1
    )
    ctx_tight = TemporalStepContext(
        drift=nonlinear_cubic, default_rtol=1e-12, default_atol=1e-13
    )
    ctx_none = TemporalStepContext(drift=nonlinear_cubic)

    st_d_loose = default_solver.init(ctx_loose, t0, t1, y0, None)
    st_d_tight = default_solver.init(ctx_tight, t0, t1, y0, None)
    out_d_loose = default_solver.step(ctx_loose, t0, t1, y0, None, st_d_loose, false_flag)
    out_d_tight = default_solver.step(ctx_tight, t0, t1, y0, None, st_d_tight, false_flag)
    assert int(out_d_loose.status) == int(TemporalStatus.SUCCESS)
    assert int(out_d_tight.status) == int(TemporalStatus.SUCCESS)
    assert int(out_d_tight.nonlinear_iterations) > int(out_d_loose.nonlinear_iterations)

    st_e_none = explicit_solver.init(ctx_none, t0, t1, y0, None)
    st_e_tight = explicit_solver.init(ctx_tight, t0, t1, y0, None)
    out_e_none = explicit_solver.step(ctx_none, t0, t1, y0, None, st_e_none, false_flag)
    out_e_tight = explicit_solver.step(
        ctx_tight, t0, t1, y0, None, st_e_tight, false_flag
    )
    assert int(out_e_none.status) == int(TemporalStatus.SUCCESS)
    assert int(out_e_tight.status) == int(TemporalStatus.SUCCESS)
    assert int(out_e_tight.nonlinear_iterations) == int(out_e_none.nonlinear_iterations)
    np.testing.assert_array_equal(np.asarray(out_e_tight.y1), np.asarray(out_e_none.y1))
