#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for unified native temporal adjoint policies and execution loops."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest
from jax import Array
from jax.extend import core as jax_core

from phydrax._differentiation import DerivativeRoute, GradientLevel
from phydrax._identity import execution_metadata_payload
from phydrax._numerics._checkpointed_scan import (
    AdaptiveReplayPreparationPolicy,
    CheckpointedScanMode,
    prepare_replay_schedule,
)
from phydrax._numerics._online_checkpoint import (
    CheckpointBudgetStrategy,
    resolve_checkpoint_count,
    write_once,
)
from phydrax._trainable import require_parameter_roles
from phydrax.linalg import (
    GMRES,
    LinearSolvePolicy,
    prepare_linearization,
    TolerancePolicy,
)
from phydrax.solver._temporal_adjoint import (
    AbstractTemporalAdjoint,
    AdaptiveStepOutcome,
    backsolve_augmented_rhs,
    BacksolveAdjoint,
    BacksolveSaveRecord,
    ForwardModeAdjoint,
    FrozenScheduleReplayAdjoint,
    FrozenStepSchedule,
    ImplicitAdjoint,
    OnlineBinomialAdjoint,
    run_backsolve_adjoint,
    run_forward_mode_loop,
    run_frozen_schedule_replay,
    run_implicit_steady_state,
    run_online_binomial_loop,
    SteadyStatePrimalResult,
)
from phydrax.solver._temporal_controllers import PIDController


_BANNED_PRIMITIVE_NAMES = frozenset(
    {
        "maybe_set",
        "nonbatchable",
        "vprim",
        "select_if_vmap",
        "nondifferentiable_backward",
    }
)


def _collect_primitive_names(jaxpr: jax_core.Jaxpr, /) -> set[str]:
    names: set[str] = set()
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for value in eqn.params.values():
            if isinstance(value, jax_core.ClosedJaxpr):
                names.update(_collect_primitive_names(value.jaxpr))
            elif isinstance(value, jax_core.Jaxpr):
                names.update(_collect_primitive_names(value))
            elif isinstance(value, tuple):
                for item in value:
                    if isinstance(item, jax_core.ClosedJaxpr):
                        names.update(_collect_primitive_names(item.jaxpr))
                    elif isinstance(item, jax_core.Jaxpr):
                        names.update(_collect_primitive_names(item))
    return names


def _rk4_step(
    rhs: Any,
    t: Array,
    y: Any,
    dt: Array,
    args: Any,
    /,
) -> Any:
    half = jnp.asarray(0.5, dtype=dt.dtype)
    sixth = jnp.asarray(1.0 / 6.0, dtype=dt.dtype)
    two = jnp.asarray(2.0, dtype=dt.dtype)
    k1 = rhs(t, y, args)
    k2 = rhs(
        t + half * dt,
        jax.tree.map(lambda s, k: s + (half * dt).astype(s.dtype) * k, y, k1),
        args,
    )
    k3 = rhs(
        t + half * dt,
        jax.tree.map(lambda s, k: s + (half * dt).astype(s.dtype) * k, y, k2),
        args,
    )
    k4 = rhs(
        t + dt,
        jax.tree.map(lambda s, k: s + dt.astype(s.dtype) * k, y, k3),
        args,
    )
    return jax.tree.map(
        lambda s, a, b, c, d: (
            s
            + (sixth * dt).astype(s.dtype)
            * (a + two.astype(s.dtype) * b + two.astype(s.dtype) * c + d)
        ),
        y,
        k1,
        k2,
        k3,
        k4,
    )


def _heun_embedded_step(
    rhs: Any,
    t: Array,
    y: Any,
    dt: Array,
    args: Any,
    /,
) -> tuple[Any, Any]:
    """Second-order Heun step with embedded first-order Euler error estimate."""
    half = jnp.asarray(0.5, dtype=dt.dtype)
    k1 = rhs(t, y, args)
    y_euler = jax.tree.map(lambda s, k: s + dt.astype(s.real.dtype) * k, y, k1)
    k2 = rhs(t + dt, y_euler, args)
    y_heun = jax.tree.map(
        lambda s, a, b: s + (half * dt).astype(s.real.dtype) * (a + b),
        y,
        k1,
        k2,
    )
    err = jax.tree.map(jnp.subtract, y_heun, y_euler)
    return y_heun, err


def _decay_rhs(_t: Array, y: Array, a: Array) -> Array:
    return -a * y


def _logistic_rhs(_t: Array, y: Array, params: tuple[Array, Array]) -> Array:
    rate, cap = params
    return rate * y * (jnp.asarray(1.0, dtype=y.dtype) - y / cap)


def _logistic_exact(t: Array, y0: Array, rate: Array, cap: Array) -> Array:
    return (cap * y0) / (y0 + (cap - y0) * jnp.exp(-rate * t))


def _complex_osc_rhs(_t: Array, z: Array, params: tuple[Array, Array]) -> Array:
    omega, gamma = params
    return (
        jnp.asarray(1j, dtype=z.dtype) * omega.astype(z.dtype) - gamma.astype(z.dtype)
    ) * z


def _harmonic_rhs(_t: Array, state: dict[str, Array], omega: Array) -> dict[str, Array]:
    return {"q": state["p"], "p": -(omega * omega) * state["q"]}


def _adaptive_heun_solve(
    rhs: Any,
    t0: Array,
    t1: Array,
    y0: Any,
    args: Any,
    *,
    dt0: Array,
    tol: float,
    max_steps: int | None,
    replay_mode: CheckpointedScanMode = "block",
    block_size: int | None = None,
    schedule: Any = None,
    return_schedule: bool = False,
) -> Any:
    """Adaptive Heun solver with genuine trial rejections wired to frozen replay."""
    dtype = t0.dtype
    tol_arr = jnp.asarray(tol, dtype=dtype)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    eps_t = jnp.asarray(1e-12, dtype=dtype)

    # Carry: (t, y, dt, attempts)
    init_carry = (t0, y0, dt0, zero_i)

    def _cond(carry: tuple[Array, Any, Array, Array]) -> Array:
        return carry[0] < (t1 - eps_t)

    def _adaptive_step(
        carry: tuple[Array, Any, Array, Array], active: Array
    ) -> AdaptiveStepOutcome:
        del active
        t_cur, y_cur, dt_cur, attempts = carry
        dt_step = jnp.minimum(dt_cur, t1 - t_cur)
        t_next = t_cur + dt_step
        y_cand, err = _heun_embedded_step(rhs, t_cur, y_cur, dt_step, args)
        err_leaves = jax.tree.leaves(err)
        err_norm = jnp.sqrt(
            sum(jnp.sum(jnp.abs(leaf) ** 2) for leaf in err_leaves)
            / jnp.asarray(sum(leaf.size for leaf in err_leaves), dtype=dtype)
        ).astype(dtype)
        accepted = err_norm <= tol_arr
        safe_err = jnp.maximum(err_norm, jnp.asarray(1e-15, dtype=dtype))
        factor = jnp.clip(
            jnp.asarray(0.9, dtype=dtype) * jnp.sqrt(tol_arr / safe_err),
            jnp.asarray(0.25, dtype=dtype),
            jnp.asarray(2.0, dtype=dtype),
        )
        next_dt = jnp.where(
            accepted,
            dt_step * factor,
            jnp.asarray(0.5, dtype=dtype) * dt_step,
        )
        next_t = jnp.where(accepted, t_next, t_cur)
        next_y = jax.tree.map(
            lambda yc, yprev: jnp.where(accepted, yc, yprev), y_cand, y_cur
        )
        return AdaptiveStepOutcome(
            carry=(next_t, next_y, next_dt, attempts + one_i),
            t0=t_cur,
            t1=t_next,
            accepted=accepted,
            made_jump=jnp.asarray(False, dtype=jnp.bool_),
        )

    def _replay_step(
        y_cur: Any, t_start: Array, t_end: Array, active: Array, made_jump: Array
    ) -> Any:
        del active, made_jump
        y_next, _ = _heun_embedded_step(rhs, t_start, y_cur, t_end - t_start, args)
        return y_next

    return run_frozen_schedule_replay(
        _cond,
        _adaptive_step,
        init_carry,
        _replay_step,
        y0,
        max_steps=max_steps,
        replay_mode=replay_mode,
        block_size=block_size,
        schedule=schedule,
        extract_primal_output=lambda c: c[1],
        return_schedule=return_schedule,
    )


# ---------------------------------------------------------------------------
# 1. Policy Contracts, Evidence, Identities, Roles & Validation
# ---------------------------------------------------------------------------


def test_all_five_adjoint_policies_evidence_contracts_and_roles() -> None:
    sched = prepare_replay_schedule(
        12,
        16,
        AdaptiveReplayPreparationPolicy(64, 100),
    )
    linear_pol = LinearSolvePolicy(
        GMRES(), tolerance=TolerancePolicy(relative=1e-12, absolute=1e-12)
    )
    policies: tuple[AbstractTemporalAdjoint, ...] = (
        OnlineBinomialAdjoint(checkpoints=4, budget_strategy="sqrt"),
        FrozenScheduleReplayAdjoint(replay_mode="block", block_size=3),
        ForwardModeAdjoint(),
        BacksolveAdjoint(
            stepsize_controller=PIDController(rtol=1e-5, atol=1e-7),
            dt0=jnp.asarray(0.05, dtype=jnp.float64),
            max_steps=100,
        ),
        ImplicitAdjoint(linear_policy=linear_pol),
    )
    for policy in policies:
        assert isinstance(policy, AbstractTemporalAdjoint)
        assert isinstance(policy.adjoint_id, str) and len(policy.adjoint_id) == 64
        require_parameter_roles(policy, context="temporal-adjoint")

    # Distinct configurations produce distinct deterministic fingerprints.
    assert OnlineBinomialAdjoint(checkpoints=4).adjoint_id == (
        OnlineBinomialAdjoint(checkpoints=4).adjoint_id
    )
    assert OnlineBinomialAdjoint(checkpoints=4).adjoint_id != (
        OnlineBinomialAdjoint(checkpoints=5).adjoint_id
    )
    assert OnlineBinomialAdjoint(budget_strategy="sqrt").adjoint_id != (
        OnlineBinomialAdjoint(budget_strategy="log2").adjoint_id
    )
    assert FrozenScheduleReplayAdjoint(replay_mode="block").adjoint_id != (
        FrozenScheduleReplayAdjoint(replay_mode="full").adjoint_id
    )
    assert FrozenScheduleReplayAdjoint(
        replay_mode="scheduled", schedule=sched
    ).adjoint_id != (FrozenScheduleReplayAdjoint(replay_mode="step").adjoint_id)
    assert BacksolveAdjoint(dt0=0.05).adjoint_id != BacksolveAdjoint(dt0=0.1).adjoint_id
    assert (
        ImplicitAdjoint().adjoint_id
        != ImplicitAdjoint(linear_policy=linear_pol).adjoint_id
    )

    # OnlineBinomialAdjoint evidence: bounded, explicit unbounded, and unset unbounded.
    ev_ob_bounded = OnlineBinomialAdjoint().differentiation_evidence(
        adaptive=True, has_event=False, maximum_steps=50
    )
    assert ev_ob_bounded.form == "discretize-then-optimize"
    assert ev_ob_bounded.orientations == ("reverse",)
    assert ev_ob_bounded.checkpointing == "online-binomial"
    assert ev_ob_bounded.checkpoint_count == resolve_checkpoint_count(50, None)
    assert ev_ob_bounded.verified is True
    assert ev_ob_bounded.derivative_contract.route is DerivativeRoute.UNROLLED

    ev_ob_unbounded_explicit = OnlineBinomialAdjoint(
        checkpoints=3
    ).differentiation_evidence(adaptive=True, has_event=False, maximum_steps=None)
    assert ev_ob_unbounded_explicit.checkpoint_count == 3
    assert ev_ob_unbounded_explicit.verified is True

    ev_ob_unset = OnlineBinomialAdjoint().differentiation_evidence(
        adaptive=True, has_event=False, maximum_steps=None
    )
    assert ev_ob_unset.checkpointing == "online-binomial"
    assert ev_ob_unset.orientations == ("reverse",)
    assert ev_ob_unset.checkpoint_count is None
    assert ev_ob_unset.verified is False
    assert (
        "derivative-classification-unverified"
        in ev_ob_unset.derivative_contract.conditions
    )

    # FrozenScheduleReplayAdjoint evidence across all 4 replay modes and event semantics.
    ev_fs_block = FrozenScheduleReplayAdjoint(
        replay_mode="block"
    ).differentiation_evidence(
        adaptive=True, has_event=True, event_aware=True, maximum_steps=16
    )
    assert ev_fs_block.form == "discretize-then-optimize"
    assert ev_fs_block.orientations == ("forward", "reverse")
    assert ev_fs_block.checkpointing == "chunked-replay"
    assert ev_fs_block.checkpoint_count == 4
    assert ev_fs_block.event_semantics == "implicit-event-replay"
    assert ev_fs_block.verified is True

    ev_fs_unaware = FrozenScheduleReplayAdjoint(
        replay_mode="full"
    ).differentiation_evidence(
        adaptive=False, has_event=True, event_aware=False, maximum_steps=16
    )
    assert ev_fs_unaware.checkpointing == "full-replay"
    assert ev_fs_unaware.checkpoint_count is None
    assert ev_fs_unaware.event_semantics == "backend-branchwise-unqualified"
    assert ev_fs_unaware.verified is True

    ev_fs_step = FrozenScheduleReplayAdjoint(replay_mode="step").differentiation_evidence(
        adaptive=False, has_event=False, maximum_steps=16
    )
    assert ev_fs_step.checkpointing == "bounded-rematerialization"
    assert ev_fs_step.checkpoint_count == 16

    ev_fs_sched = FrozenScheduleReplayAdjoint(
        replay_mode="scheduled", schedule=sched
    ).differentiation_evidence(adaptive=False, has_event=False, maximum_steps=12)
    assert ev_fs_sched.checkpointing == "bounded-rematerialization"
    assert ev_fs_sched.checkpoint_count == sched.checkpoint_slots
    assert ev_fs_sched.verified is True

    ev_fs_unbounded = FrozenScheduleReplayAdjoint().differentiation_evidence(
        adaptive=True, has_event=False, maximum_steps=None
    )
    assert ev_fs_unbounded.verified is False

    # ForwardModeAdjoint evidence.
    ev_fwd = ForwardModeAdjoint().differentiation_evidence(
        adaptive=True, has_event=False, stochastic=True, maximum_steps=None
    )
    assert ev_fwd.form == "discretize-then-optimize"
    assert ev_fwd.orientations == ("forward",)
    assert ev_fwd.checkpointing == "none"
    assert ev_fwd.stochastic_semantics == "fixed-realization-pathwise"
    assert ev_fwd.verified is True

    # BacksolveAdjoint evidence: deterministic clean vs event/stochastic refused.
    ev_bs_ok = BacksolveAdjoint().differentiation_evidence(
        adaptive=True, has_event=False, stochastic=False, maximum_steps=None
    )
    assert ev_bs_ok.form == "optimize-then-discretize"
    assert ev_bs_ok.orientations == ("reverse",)
    assert ev_bs_ok.checkpointing == "none"
    assert ev_bs_ok.event_semantics == "none"
    assert ev_bs_ok.verified is True
    assert ev_bs_ok.derivative_contract.route is DerivativeRoute.EXTERNAL_ADJOINT

    ev_bs_event = BacksolveAdjoint().differentiation_evidence(
        adaptive=True, has_event=True, event_aware=True, maximum_steps=None
    )
    assert ev_bs_event.event_semantics == "unsupported"
    assert ev_bs_event.verified is False
    assert ev_bs_event.derivative_contract.route is DerivativeRoute.STOPPED

    ev_bs_stoch = BacksolveAdjoint().differentiation_evidence(
        adaptive=True, has_event=False, stochastic=True, maximum_steps=None
    )
    assert ev_bs_stoch.verified is False

    # ImplicitAdjoint evidence.
    ev_imp = ImplicitAdjoint().differentiation_evidence(
        adaptive=False, has_event=False, stochastic=False, maximum_steps=None
    )
    assert ev_imp.form == "implicit-solution-map"
    assert ev_imp.orientations == ("forward", "reverse")
    assert ev_imp.checkpointing == "none"
    assert ev_imp.verified is True
    assert ev_imp.derivative_contract.route is DerivativeRoute.IMPLICIT
    assert "steady-state-reached" in ev_imp.derivative_contract.conditions
    assert ev_imp.derivative_contract.surfaces
    assert all(
        entry.level is GradientLevel.SMOOTH
        for entry in ev_imp.derivative_contract.surfaces
    )


def test_adjoint_policy_constructor_validation() -> None:
    sched = prepare_replay_schedule(8, 16, AdaptiveReplayPreparationPolicy(64, 100))
    with pytest.raises(ValueError, match="checkpoints"):
        OnlineBinomialAdjoint(checkpoints=0)
    with pytest.raises(TypeError, match="checkpoints"):
        OnlineBinomialAdjoint(checkpoints=True)
    with pytest.raises(ValueError, match="budget_strategy"):
        OnlineBinomialAdjoint(
            budget_strategy="invalid"  # ty: ignore[invalid-argument-type]
        )

    with pytest.raises(ValueError, match="Block replay"):
        FrozenScheduleReplayAdjoint(replay_mode="block", schedule=sched)
    with pytest.raises(ValueError, match="Scheduled replay"):
        FrozenScheduleReplayAdjoint(replay_mode="scheduled", block_size=2, schedule=sched)
    with pytest.raises(TypeError, match="PreparedReplaySchedule"):
        FrozenScheduleReplayAdjoint(replay_mode="scheduled", schedule=None)
    with pytest.raises(ValueError, match="Full/step replay"):
        FrozenScheduleReplayAdjoint(replay_mode="full", block_size=2)
    with pytest.raises(ValueError, match="Full/step replay"):
        FrozenScheduleReplayAdjoint(replay_mode="step", schedule=sched)

    with pytest.raises(ValueError, match="dt0"):
        BacksolveAdjoint(dt0=0.0)
    with pytest.raises(ValueError, match="dt0"):
        BacksolveAdjoint(dt0=float("nan"))
    with pytest.raises(TypeError, match="dt0"):
        BacksolveAdjoint(dt0=jnp.asarray(1.0 + 1.0j, dtype=jnp.complex128))
    with pytest.raises(ValueError, match="max_steps"):
        BacksolveAdjoint(max_steps=0)

    with pytest.raises(TypeError, match="linear_policy"):
        ImplicitAdjoint(linear_policy=object())  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError, match="adaptive"):
        ForwardModeAdjoint().differentiation_evidence(
            adaptive=1,  # ty: ignore[invalid-argument-type]
            has_event=False,
        )


# ---------------------------------------------------------------------------
# 2. OnlineBinomialAdjoint End-to-End ODE Tests
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("max_steps", "checkpoints", "strategy"),
    [
        (40, None, "sqrt"),
        (40, None, "log2"),
        (40, 4, "sqrt"),
        (None, 3, "sqrt"),
    ],
    ids=("bounded-sqrt", "bounded-log2", "bounded-c4", "unbounded-c3"),
)
def test_online_binomial_adjoint_decay_logistic_and_complex_ode(
    max_steps: int | None,
    checkpoints: int | None,
    strategy: CheckpointBudgetStrategy,
) -> None:
    n_steps = 32
    t_end = jnp.asarray(1.2, dtype=jnp.float64)
    dt = t_end / jnp.asarray(n_steps, dtype=jnp.float64)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    target = jnp.asarray(n_steps, dtype=jnp.int32)

    # Linear decay y' = -a * y with write-once trajectory buffer.
    def _decay_loss(y0: Array, a: Array) -> Array:
        buf0 = jnp.zeros((n_steps, y0.shape[0]), dtype=y0.dtype)

        def _step(
            state: tuple[Array, Array], buf: Array, active: Array
        ) -> tuple[tuple[Array, Array], Array]:
            idx, y = state
            t_cur = idx.astype(jnp.float64) * dt
            y_next = _rk4_step(_decay_rhs, t_cur, y, dt, a)
            return (idx + one_i, y_next), write_once(buf, idx, y_next, active)

        (_, yf), buf_out = run_online_binomial_loop(
            lambda st: st[0] < target,
            _step,
            (zero_i, y0),
            buf0,
            max_steps=max_steps,
            checkpoints=checkpoints,
            budget_strategy=strategy,
        )
        return jnp.sum(yf * yf) + jnp.asarray(0.1, dtype=y0.dtype) * jnp.sum(
            buf_out[n_steps // 2]
        )

    y0 = jnp.asarray([1.3, -0.8, 0.5], dtype=jnp.float64)
    a0 = jnp.asarray(0.7, dtype=jnp.float64)
    val_ad, (g_y0, g_a) = jax.value_and_grad(_decay_loss, argnums=(0, 1))(y0, a0)

    def _decay_analytic(y_in: Array, a_in: Array) -> Array:
        yf = y_in * jnp.exp(-a_in * t_end)
        t_mid = jnp.asarray(n_steps // 2 + 1, dtype=jnp.float64) * dt
        ym = y_in * jnp.exp(-a_in * t_mid)
        return jnp.sum(yf * yf) + jnp.asarray(0.1, dtype=y_in.dtype) * jnp.sum(ym)

    val_ref, (ref_gy0, ref_ga) = jax.value_and_grad(_decay_analytic, argnums=(0, 1))(
        y0, a0
    )
    assert jnp.allclose(val_ad, val_ref, rtol=1e-7, atol=1e-7)
    assert jnp.allclose(g_y0, ref_gy0, rtol=1e-7, atol=1e-7)
    assert jnp.allclose(g_a, ref_ga, rtol=1e-7, atol=1e-7)

    # Central finite difference check on parameter `a`.
    eps = jnp.asarray(1e-6, dtype=jnp.float64)
    fd_a = (_decay_loss(y0, a0 + eps) - _decay_loss(y0, a0 - eps)) / (
        jnp.asarray(2.0, dtype=jnp.float64) * eps
    )
    assert jnp.allclose(g_a, fd_a, rtol=1e-7, atol=1e-7)

    # Nonlinear logistic ODE y' = r * y * (1 - y / K).
    def _logistic_final(y_in: Array, rate: Array, cap: Array) -> Array:
        def _step(
            state: tuple[Array, Array], buf: None, active: Array
        ) -> tuple[tuple[Array, Array], None]:
            del active
            idx, y = state
            t_cur = idx.astype(jnp.float64) * dt
            return (idx + one_i, _rk4_step(_logistic_rhs, t_cur, y, dt, (rate, cap))), buf

        (_, yf), _ = run_online_binomial_loop(
            lambda st: st[0] < target,
            _step,
            (zero_i, y_in),
            None,
            max_steps=max_steps,
            checkpoints=checkpoints,
            budget_strategy=strategy,
        )
        return jnp.sum(yf * yf)

    yl0 = jnp.asarray([0.4, 0.9], dtype=jnp.float64)
    r0 = jnp.asarray(1.1, dtype=jnp.float64)
    k0 = jnp.asarray(2.5, dtype=jnp.float64)
    got_l = jax.grad(_logistic_final, argnums=(0, 1, 2))(yl0, r0, k0)
    ref_l = jax.grad(
        lambda y_in, r_in, k_in: jnp.sum(_logistic_exact(t_end, y_in, r_in, k_in) ** 2),
        argnums=(0, 1, 2),
    )(yl0, r0, k0)
    for got_g, ref_g in zip(got_l, ref_l, strict=True):
        assert jnp.allclose(got_g, ref_g, rtol=1e-6, atol=1e-6)

    # Complex ODE z' = (i * w - gamma) * z.
    def _complex_loss(z_in: Array, omega: Array, gamma: Array) -> Array:
        def _step(
            state: tuple[Array, Array], buf: None, active: Array
        ) -> tuple[tuple[Array, Array], None]:
            del active
            idx, z = state
            t_cur = idx.astype(jnp.float64) * dt
            return (
                idx + one_i,
                _rk4_step(_complex_osc_rhs, t_cur, z, dt, (omega, gamma)),
            ), buf

        (_, zf), _ = run_online_binomial_loop(
            lambda st: st[0] < target,
            _step,
            (zero_i, z_in),
            None,
            max_steps=max_steps,
            checkpoints=checkpoints,
            budget_strategy=strategy,
        )
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.real(
            jnp.vdot(zf, zf)
        ) + jnp.real(jnp.sum(zf))

    z0 = jnp.asarray([1.0 + 0.5j, -0.3 + 0.7j], dtype=jnp.complex128)
    w0 = jnp.asarray(1.4, dtype=jnp.float64)
    gam0 = jnp.asarray(0.25, dtype=jnp.float64)
    got_c = jax.grad(_complex_loss, argnums=(0, 1, 2))(z0, w0, gam0)

    def _complex_exact(z_in: Array, omega: Array, gamma: Array) -> Array:
        zf = z_in * jnp.exp(
            (
                jnp.asarray(1j, dtype=z_in.dtype) * omega.astype(z_in.dtype)
                - gamma.astype(z_in.dtype)
            )
            * t_end.astype(z_in.dtype)
        )
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.real(
            jnp.vdot(zf, zf)
        ) + jnp.real(jnp.sum(zf))

    ref_c = jax.grad(_complex_exact, argnums=(0, 1, 2))(z0, w0, gam0)
    for got_g, ref_g in zip(got_c, ref_c, strict=True):
        assert jnp.allclose(got_g, ref_g, rtol=1e-6, atol=1e-6)


def test_online_binomial_heterogeneous_vmap_hvp_and_unset_unbounded() -> None:
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    dt = jnp.asarray(0.05, dtype=jnp.float64)

    # Heterogeneous vmap with max_steps=None, checkpoints=3.
    lane_steps = jnp.asarray([0, 4, 15, 30], dtype=jnp.int32)
    by0 = jnp.asarray(
        [[1.0, 0.5], [0.4, -0.6], [1.2, 0.8], [-0.3, 0.9]], dtype=jnp.float64
    )
    ba = jnp.asarray([0.5, 0.8, 0.3, 1.1], dtype=jnp.float64)

    def _lane_loss(y0: Array, a: Array, n_i: Array) -> Array:
        def _step(
            state: tuple[Array, Array], buf: None, active: Array
        ) -> tuple[tuple[Array, Array], None]:
            del active
            idx, y = state
            return (
                idx + one_i,
                _rk4_step(_decay_rhs, idx.astype(jnp.float64) * dt, y, dt, a),
            ), buf

        (_, yf), _ = run_online_binomial_loop(
            lambda st: st[0] < n_i,
            _step,
            (zero_i, y0),
            None,
            max_steps=None,
            checkpoints=3,
        )
        return jnp.sum(yf * yf)

    got_grads = jax.grad(
        lambda y_b, a_b: jnp.sum(jax.vmap(_lane_loss)(y_b, a_b, lane_steps)),
        argnums=(0, 1),
    )(by0, ba)

    def _lane_analytic(y0: Array, a: Array, n_i: Array) -> Array:
        yf = y0 * jnp.exp(-a * n_i.astype(jnp.float64) * dt)
        return jnp.sum(yf * yf)

    ref_grads = jax.grad(
        lambda y_b, a_b: jnp.sum(jax.vmap(_lane_analytic)(y_b, a_b, lane_steps)),
        argnums=(0, 1),
    )(by0, ba)
    assert jnp.allclose(got_grads[0], ref_grads[0], rtol=1e-7, atol=1e-7)
    assert jnp.allclose(got_grads[1], ref_grads[1], rtol=1e-7, atol=1e-7)

    # HVP via jvp(grad) on unbounded max_steps=None, checkpoints=3.
    target = jnp.asarray(20, dtype=jnp.int32)
    y_h = jnp.asarray([0.7, 0.4], dtype=jnp.float64)
    r_h = jnp.asarray(0.9, dtype=jnp.float64)
    k_h = jnp.asarray(2.0, dtype=jnp.float64)
    ty_h = jnp.asarray([0.3, -0.5], dtype=jnp.float64)
    tr_h = jnp.asarray(0.4, dtype=jnp.float64)

    def _ode_loss(y_in: Array, r_in: Array) -> Array:
        def _step(
            state: tuple[Array, Array], buf: None, active: Array
        ) -> tuple[tuple[Array, Array], None]:
            del active
            idx, y = state
            return (
                idx + one_i,
                _rk4_step(
                    _logistic_rhs, idx.astype(jnp.float64) * dt, y, dt, (r_in, k_h)
                ),
            ), buf

        (_, yf), _ = run_online_binomial_loop(
            lambda st: st[0] < target,
            _step,
            (zero_i, y_in),
            None,
            max_steps=None,
            checkpoints=3,
        )
        return jnp.sum(yf * yf)

    def _scan_loss(y_in: Array, r_in: Array) -> Array:
        yf, _ = jax.lax.scan(
            lambda y, i: (
                _rk4_step(_logistic_rhs, i.astype(jnp.float64) * dt, y, dt, (r_in, k_h)),
                None,
            ),
            y_in,
            jnp.arange(20, dtype=jnp.int32),
        )
        return jnp.sum(yf * yf)

    grad_got, hvp_got = jax.jvp(
        jax.grad(_ode_loss, argnums=(0, 1)), (y_h, r_h), (ty_h, tr_h)
    )
    grad_ref, hvp_ref = jax.jvp(
        jax.grad(_scan_loss, argnums=(0, 1)), (y_h, r_h), (ty_h, tr_h)
    )
    assert jnp.allclose(grad_got[0], grad_ref[0], rtol=1e-12, atol=1e-12)
    assert jnp.allclose(grad_got[1], grad_ref[1], rtol=1e-12, atol=1e-12)
    assert jnp.allclose(hvp_got[0], hvp_ref[0], rtol=1e-12, atol=1e-12)
    assert jnp.allclose(hvp_got[1], hvp_ref[1], rtol=1e-12, atol=1e-12)

    # Unbounded checkpoints=None, max_steps=None: primal + jvp succeed, grad fails closed.
    def _unset_unbounded(y_in: Array, r_in: Array) -> Array:
        def _step(
            state: tuple[Array, Array], buf: None, active: Array
        ) -> tuple[tuple[Array, Array], None]:
            del active
            idx, y = state
            return (
                idx + one_i,
                _rk4_step(
                    _logistic_rhs, idx.astype(jnp.float64) * dt, y, dt, (r_in, k_h)
                ),
            ), buf

        (_, yf), _ = run_online_binomial_loop(
            lambda st: st[0] < target,
            _step,
            (zero_i, y_in),
            None,
            max_steps=None,
            checkpoints=None,
        )
        return jnp.sum(yf * yf)

    p_got, t_got = jax.jvp(_unset_unbounded, (y_h, r_h), (ty_h, tr_h))
    p_ref, t_ref = jax.jvp(_scan_loss, (y_h, r_h), (ty_h, tr_h))
    assert jnp.allclose(p_got, p_ref, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(t_got, t_ref, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="Reverse-mode differentiation"):
        jax.grad(_unset_unbounded)(y_h, r_h)


# ---------------------------------------------------------------------------
# 3. FrozenScheduleReplayAdjoint End-to-End Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("replay_mode", "block_size"),
    [
        ("full", None),
        ("step", None),
        ("block", None),
        ("block", 5),
        ("scheduled", None),
    ],
    ids=("full", "step", "block-auto", "block-5", "scheduled"),
)
def test_frozen_schedule_replay_all_modes_jvp_grad_hvp_and_linearization(
    replay_mode: CheckpointedScanMode,
    block_size: int | None,
) -> None:
    max_steps = 40
    sched = (
        prepare_replay_schedule(max_steps, 16, AdaptiveReplayPreparationPolicy(128, 200))
        if replay_mode == "scheduled"
        else None
    )
    t0 = jnp.asarray(0.0, dtype=jnp.float64)
    t1 = jnp.asarray(1.0, dtype=jnp.float64)
    # Intentionally large initial dt0=0.8 so the adaptive solver MUST reject initial trials!
    dt0 = jnp.asarray(0.8, dtype=jnp.float64)
    y0 = jnp.asarray([0.4, 0.8], dtype=jnp.float64)
    params = (jnp.asarray(1.2, dtype=jnp.float64), jnp.asarray(2.2, dtype=jnp.float64))

    def _solve(y_in: Array, p_in: tuple[Array, Array]) -> Array:
        return _adaptive_heun_solve(
            _logistic_rhs,
            t0,
            t1,
            y_in,
            p_in,
            dt0=dt0,
            tol=1e-3,
            max_steps=max_steps,
            replay_mode=replay_mode,
            block_size=block_size,
            schedule=sched,
        )

    # Extract frozen schedule once to build an independent exact fixed-grid reference.
    primal_y, frozen = _adaptive_heun_solve(
        _logistic_rhs,
        t0,
        t1,
        y0,
        params,
        dt0=dt0,
        tol=1e-3,
        max_steps=max_steps,
        replay_mode=replay_mode,
        block_size=block_size,
        schedule=sched,
        return_schedule=True,
    )
    assert int(frozen.num_accepted) > 2
    assert int(frozen.num_accepted) < max_steps

    def _ref_scan(y_in: Array, p_in: tuple[Array, Array]) -> Array:
        def _body(y_c: Array, slot: tuple[Array, Array, Array]) -> tuple[Array, None]:
            ts_k, te_k, act_k = slot
            y_n, _ = _heun_embedded_step(_logistic_rhs, ts_k, y_c, te_k - ts_k, p_in)
            return jnp.where(act_k, y_n, y_c), None

        yf, _ = jax.lax.scan(
            _body,
            y_in,
            (frozen.accepted_t0, frozen.accepted_t1, frozen.accepted_active),
        )
        return yf

    assert jnp.allclose(primal_y, _ref_scan(y0, params), rtol=1e-13, atol=1e-13)

    # Forward JVP.
    ty = jnp.asarray([0.3, -0.4], dtype=jnp.float64)
    tp = (jnp.asarray(0.5, dtype=jnp.float64), jnp.asarray(-0.2, dtype=jnp.float64))
    p_got, t_got = jax.jvp(_solve, (y0, params), (ty, tp))
    p_ref, t_ref = jax.jvp(_ref_scan, (y0, params), (ty, tp))
    assert jnp.allclose(p_got, p_ref, rtol=1e-13, atol=1e-13)
    assert jnp.allclose(t_got, t_ref, rtol=1e-13, atol=1e-13)

    # Reverse grad.
    g_got = jax.grad(lambda y_i, p_i: jnp.sum(_solve(y_i, p_i) ** 2), argnums=(0, 1))(
        y0, params
    )
    g_ref = jax.grad(lambda y_i, p_i: jnp.sum(_ref_scan(y_i, p_i) ** 2), argnums=(0, 1))(
        y0, params
    )
    assert jnp.allclose(g_got[0], g_ref[0], rtol=1e-12, atol=1e-12)
    assert jnp.allclose(g_got[1][0], g_ref[1][0], rtol=1e-12, atol=1e-12)
    assert jnp.allclose(g_got[1][1], g_ref[1][1], rtol=1e-12, atol=1e-12)

    # Higher-order AD: jvp(grad) and jacfwd(jacrev).
    _, hvp_got = jax.jvp(
        jax.grad(lambda y_i, p_i: jnp.sum(_solve(y_i, p_i) ** 2), argnums=(0, 1)),
        (y0, params),
        (ty, tp),
    )
    _, hvp_ref = jax.jvp(
        jax.grad(lambda y_i, p_i: jnp.sum(_ref_scan(y_i, p_i) ** 2), argnums=(0, 1)),
        (y0, params),
        (ty, tp),
    )
    assert jnp.allclose(hvp_got[0], hvp_ref[0], rtol=1e-11, atol=1e-11)
    assert jnp.allclose(hvp_got[1][0], hvp_ref[1][0], rtol=1e-11, atol=1e-11)
    assert jnp.allclose(hvp_got[1][1], hvp_ref[1][1], rtol=1e-11, atol=1e-11)

    hess_got = jax.jacfwd(jax.jacrev(lambda y_i: jnp.sum(_solve(y_i, params) ** 2)))(y0)
    hess_ref = jax.jacfwd(jax.jacrev(lambda y_i: jnp.sum(_ref_scan(y_i, params) ** 2)))(
        y0
    )
    assert jnp.allclose(hess_got, hess_ref, rtol=1e-11, atol=1e-11)

    # prepare_linearization adjoint consistency: <Jv, w> == <v, J^T w>.
    lin = prepare_linearization(lambda y_i: _solve(y_i, params), y0)
    w = jnp.asarray([-0.6, 1.4], dtype=jnp.float64)
    lhs = jnp.vdot(lin.jvp(ty), w)
    rhs = jnp.vdot(ty, lin.vjp(w))
    assert jnp.allclose(lhs, rhs, rtol=1e-13, atol=1e-13)
    assert jnp.allclose(
        lin.jvp(ty),
        jax.jvp(lambda y_i: _solve(y_i, params), (y0,), (ty,))[1],
        rtol=1e-13,
        atol=1e-13,
    )


def test_frozen_schedule_replay_primal_once_vmap_fixed_shortcircuit_and_refusals() -> (
    None
):
    max_steps = 40
    t0 = jnp.asarray(1.0, dtype=jnp.float64)
    t1 = jnp.asarray(2.0, dtype=jnp.float64)
    dt0 = jnp.asarray(0.7, dtype=jnp.float64)

    # Non-zero time domain [1, 2] with y' = a * y / t (singular at t=0!) under heterogeneous vmap!
    def _singular_origin_rhs(t: Array, y: Array, a: Array) -> Array:
        return a * y / t

    by0 = jnp.asarray([[1.0, 0.5], [2.0, -1.0], [0.5, 1.5]], dtype=jnp.float64)
    ba = jnp.asarray([0.4, 1.6, 0.9], dtype=jnp.float64)

    def _solve_lane(y_in: Array, a_in: Array) -> Array:
        return _adaptive_heun_solve(
            _singular_origin_rhs,
            t0,
            t1,
            y_in,
            a_in,
            dt0=dt0,
            tol=1e-3,
            max_steps=max_steps,
            replay_mode="block",
        )

    # Verify primal-only jaxpr has a while loop and ZERO scan/remat primitives (1x primal, 0x replay!).
    primal_jaxpr = jax.make_jaxpr(_solve_lane)(by0[0], ba[0])
    primal_prims = _collect_primitive_names(primal_jaxpr.jaxpr)
    assert "while" in primal_prims
    assert "scan" not in primal_prims
    assert "remat2" not in primal_prims

    # Verify runtime 1x primal / 0x replay execution and that AD replay skips rejected trials!
    counts = {"adapt": 0, "replay": 0}

    def _inc_adapt() -> None:
        counts["adapt"] += 1

    def _inc_replay() -> None:
        counts["replay"] += 1

    def _counted_solve(y_in: Array, a_in: Array) -> tuple[Array, FrozenStepSchedule]:
        zero_i = jnp.asarray(0, dtype=jnp.int32)
        one_i = jnp.asarray(1, dtype=jnp.int32)
        tol_arr = jnp.asarray(1e-3, dtype=jnp.float64)

        def _cond(carry: tuple[Array, Array, Array, Array]) -> Array:
            return carry[0] < (t1 - jnp.asarray(1e-12, dtype=jnp.float64))

        def _adapt(
            carry: tuple[Array, Array, Array, Array], active: Array
        ) -> AdaptiveStepOutcome:
            del active
            jax.debug.callback(_inc_adapt)
            tc, yc, dtc, att = carry
            dts = jnp.minimum(dtc, t1 - tc)
            ycand, err = _heun_embedded_step(_singular_origin_rhs, tc, yc, dts, a_in)
            err_n = jnp.sqrt(jnp.mean(err * err))
            acc = err_n <= tol_arr
            ndt = jnp.where(
                acc,
                dts * jnp.asarray(1.2, dtype=jnp.float64),
                dts * jnp.asarray(0.5, dtype=jnp.float64),
            )
            return AdaptiveStepOutcome(
                carry=(
                    jnp.where(acc, tc + dts, tc),
                    jnp.where(acc, ycand, yc),
                    ndt,
                    att + one_i,
                ),
                t0=tc,
                t1=tc + dts,
                accepted=acc,
                made_jump=jnp.asarray(False, dtype=jnp.bool_),
            )

        def _replay(yc: Array, ts: Array, te: Array, active: Array, mj: Array) -> Array:
            del active, mj
            jax.debug.callback(_inc_replay)
            yn, _ = _heun_embedded_step(_singular_origin_rhs, ts, yc, te - ts, a_in)
            return yn

        return run_frozen_schedule_replay(
            _cond,
            _adapt,
            (t0, y_in, dt0, zero_i),
            _replay,
            y_in,
            max_steps=max_steps,
            replay_mode="block",
            extract_primal_output=lambda c: c[1],
            return_schedule=True,
        )

    _, sched_counted = _counted_solve(by0[0], ba[0])
    jax.effects_barrier()
    primal_attempts = counts["adapt"]
    assert primal_attempts > int(sched_counted.num_accepted)
    assert counts["replay"] == 0

    counts["adapt"] = 0
    counts["replay"] = 0
    _ = jax.jvp(
        lambda y_i, a_i: _counted_solve(y_i, a_i)[0],
        (by0[0], ba[0]),
        (jnp.ones_like(by0[0]), jnp.asarray(1.0, dtype=jnp.float64)),
    )
    jax.effects_barrier()
    assert counts["adapt"] == primal_attempts
    assert counts["replay"] == int(sched_counted.num_accepted)
    assert counts["replay"] < primal_attempts

    # Heterogeneous vmap(grad) on [1, 2] stays finite and matches exact y(2) = y0 * 2^a.
    vg_y, vg_a = jax.vmap(
        jax.grad(lambda y_i, a_i: jnp.sum(_solve_lane(y_i, a_i) ** 2), argnums=(0, 1))
    )(by0, ba)
    assert bool(jnp.all(jnp.isfinite(vg_y))) and bool(jnp.all(jnp.isfinite(vg_a)))
    ref_vg_y, ref_vg_a = jax.vmap(
        jax.grad(
            lambda y_i, a_i: jnp.sum(
                (y_i * (jnp.asarray(2.0, dtype=jnp.float64) ** a_i)) ** 2
            ),
            argnums=(0, 1),
        )
    )(by0, ba)
    assert jnp.allclose(vg_y, ref_vg_y, rtol=1e-2, atol=1e-2)
    assert jnp.allclose(vg_a, ref_vg_a, rtol=1e-2, atol=1e-2)

    # Complex ODE with FrozenScheduleReplayAdjoint.
    z0 = jnp.asarray([1.0 + 0.3j, -0.5 + 0.8j], dtype=jnp.complex128)
    w0 = jnp.asarray(1.2, dtype=jnp.float64)
    gam0 = jnp.asarray(0.2, dtype=jnp.float64)
    z_out = _adaptive_heun_solve(
        _complex_osc_rhs,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.8, dtype=jnp.float64),
        z0,
        (w0, gam0),
        dt0=jnp.asarray(0.4, dtype=jnp.float64),
        tol=1e-4,
        max_steps=160,
    )
    z_exact = z0 * jnp.exp(
        (jnp.asarray(1j, dtype=jnp.complex128) * w0 - gam0)
        * jnp.asarray(0.8, dtype=jnp.float64)
    )
    assert jnp.allclose(z_out, z_exact, rtol=1e-3, atol=1e-3)

    # Fixed-step short-circuit (adaptive=False) runs a single checkpointed_scan (no while!).
    n_fixed = 16
    ts_grid = jnp.linspace(0.0, 1.0, n_fixed + 1, dtype=jnp.float64)
    fixed_sched = FrozenStepSchedule(
        accepted_t0=ts_grid[:-1],
        accepted_t1=ts_grid[1:],
        accepted_active=jnp.ones((n_fixed,), dtype=jnp.bool_),
        made_jump=jnp.zeros((n_fixed,), dtype=jnp.bool_),
        num_accepted=jnp.asarray(n_fixed, dtype=jnp.int32),
    )

    def _fixed_solve(y_in: Array, a_in: Array) -> Array:
        return run_frozen_schedule_replay(
            None,
            None,
            None,
            lambda y_c, ts, te, _act, _mj: _rk4_step(_decay_rhs, ts, y_c, te - ts, a_in),
            y_in,
            max_steps=n_fixed,
            replay_mode="block",
            block_size=4,
            adaptive=False,
            fixed_schedule=fixed_sched,
        )

    fixed_prims = _collect_primitive_names(
        jax.make_jaxpr(_fixed_solve)(by0[0], ba[0]).jaxpr
    )
    assert "while" not in fixed_prims
    assert "scan" in fixed_prims
    gf_y, gf_a = jax.grad(
        lambda y_i, a_i: jnp.sum(_fixed_solve(y_i, a_i) ** 2), argnums=(0, 1)
    )(by0[0], ba[0])
    ref_fy, ref_fa = jax.grad(
        lambda y_i, a_i: jnp.sum((y_i * jnp.exp(-a_i)) ** 2), argnums=(0, 1)
    )(by0[0], ba[0])
    assert jnp.allclose(gf_y, ref_fy, rtol=1e-7, atol=1e-7)
    assert jnp.allclose(gf_a, ref_fa, rtol=1e-7, atol=1e-7)

    # Zero-step adaptive replay (t0 == t1, num_accepted == 0): exact identity gradient.
    y_zero_t, sched_zero = _adaptive_heun_solve(
        _decay_rhs,
        t0,
        t0,
        by0[0],
        ba[0],
        dt0=dt0,
        tol=1e-3,
        max_steps=8,
        return_schedule=True,
    )
    assert int(sched_zero.num_accepted) == 0
    assert jnp.allclose(y_zero_t, by0[0])
    gz_y, gz_a = jax.grad(
        lambda y_i, a_i: jnp.sum(
            _adaptive_heun_solve(
                _decay_rhs,
                t0,
                t0,
                y_i,
                a_i,
                dt0=dt0,
                tol=1e-3,
                max_steps=8,
            )
            ** 2
        ),
        argnums=(0, 1),
    )(by0[0], ba[0])
    assert jnp.allclose(gz_y, jnp.asarray(2.0, dtype=jnp.float64) * by0[0])
    assert float(gz_a) == 0.0

    # Refusal when max_steps=None or missing fixed_schedule when adaptive=False.
    with pytest.raises(ValueError, match="bounded max_steps"):
        _adaptive_heun_solve(
            _decay_rhs,
            t0,
            t1,
            by0[0],
            ba[0],
            dt0=dt0,
            tol=1e-3,
            max_steps=None,
        )
    with pytest.raises(ValueError, match="fixed_schedule"):
        run_frozen_schedule_replay(
            None,
            None,
            None,
            lambda y_c, ts, te, _act, _mj: y_c,
            by0[0],
            max_steps=8,
            adaptive=False,
            fixed_schedule=None,
        )


# ---------------------------------------------------------------------------
# 4. ForwardModeAdjoint End-to-End Tests
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize("max_steps", [30, None], ids=("bounded", "unbounded"))
def test_forward_mode_adjoint_jvp_bounded_unbounded_complex_and_vmap(
    max_steps: int | None,
) -> None:
    n_steps = 24
    t_end = jnp.asarray(1.0, dtype=jnp.float64)
    dt = t_end / jnp.asarray(n_steps, dtype=jnp.float64)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    target = jnp.asarray(n_steps, dtype=jnp.int32)

    # Linear decay + write-once buffer.
    def _solve_decay(y0: Array, a: Array) -> tuple[Array, Array]:
        buf0 = jnp.zeros((n_steps, y0.shape[0]), dtype=y0.dtype)

        def _step(
            state: tuple[Array, Array], buf: Array, active: Array
        ) -> tuple[tuple[Array, Array], Array]:
            idx, y = state
            yn = _rk4_step(_decay_rhs, idx.astype(jnp.float64) * dt, y, dt, a)
            return (idx + one_i, yn), write_once(buf, idx, yn, active)

        (_, yf), bf = run_forward_mode_loop(
            lambda st: st[0] < target,
            _step,
            (zero_i, y0),
            buf0,
            max_steps=max_steps,
        )
        return yf, bf[-1]

    y0 = jnp.asarray([1.1, -0.7], dtype=jnp.float64)
    a0 = jnp.asarray(0.8, dtype=jnp.float64)
    ty = jnp.asarray([0.2, 0.5], dtype=jnp.float64)
    ta = jnp.asarray(-0.3, dtype=jnp.float64)

    (yf_p, bf_p), (yf_t, bf_t) = jax.jvp(_solve_decay, (y0, a0), (ty, ta))
    ref_p, ref_t = jax.jvp(
        lambda y_i, a_i: y_i * jnp.exp(-a_i * t_end), (y0, a0), (ty, ta)
    )
    assert jnp.allclose(yf_p, ref_p, rtol=1e-7, atol=1e-7)
    assert jnp.allclose(bf_p, ref_p, rtol=1e-7, atol=1e-7)
    assert jnp.allclose(yf_t, ref_t, rtol=1e-7, atol=1e-7)
    assert jnp.allclose(bf_t, ref_t, rtol=1e-7, atol=1e-7)

    # Complex ODE y' = (i * w - gamma) * y.
    def _solve_cplx(z0: Array, omega: Array, gamma: Array) -> Array:
        def _step(
            state: tuple[Array, Array], buf: None, active: Array
        ) -> tuple[tuple[Array, Array], None]:
            del active
            idx, z = state
            return (
                idx + one_i,
                _rk4_step(
                    _complex_osc_rhs, idx.astype(jnp.float64) * dt, z, dt, (omega, gamma)
                ),
            ), buf

        (_, zf), _ = run_forward_mode_loop(
            lambda st: st[0] < target,
            _step,
            (zero_i, z0),
            None,
            max_steps=max_steps,
        )
        return zf

    z0 = jnp.asarray([0.8 + 0.4j], dtype=jnp.complex128)
    tz0 = jnp.asarray([0.1 - 0.2j], dtype=jnp.complex128)
    w0 = jnp.asarray(1.5, dtype=jnp.float64)
    gam0 = jnp.asarray(0.3, dtype=jnp.float64)
    zp, zt = jax.jvp(
        _solve_cplx,
        (z0, w0, gam0),
        (tz0, jnp.asarray(0.4, dtype=jnp.float64), jnp.asarray(0.1, dtype=jnp.float64)),
    )
    rzp, rzt = jax.jvp(
        lambda z_i, w_i, g_i: (
            z_i
            * jnp.exp(
                (
                    jnp.asarray(1j, dtype=z_i.dtype) * w_i.astype(z_i.dtype)
                    - g_i.astype(z_i.dtype)
                )
                * t_end.astype(z_i.dtype)
            )
        ),
        (z0, w0, gam0),
        (tz0, jnp.asarray(0.4, dtype=jnp.float64), jnp.asarray(0.1, dtype=jnp.float64)),
    )
    assert jnp.allclose(zp, rzp, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(zt, rzt, rtol=1e-6, atol=1e-6)

    # Heterogeneous vmap under JVP.
    ns = jnp.asarray([0, 3, 12, 24], dtype=jnp.int32)
    by0 = jnp.asarray(
        [[1.0, 0.2], [0.5, -0.4], [-0.8, 0.6], [1.2, 0.9]], dtype=jnp.float64
    )
    bty = jnp.asarray(
        [[0.1, -0.2], [0.3, 0.1], [-0.2, 0.4], [0.5, -0.3]], dtype=jnp.float64
    )
    ba = jnp.asarray([0.6, 0.9, 0.4, 1.1], dtype=jnp.float64)
    bta = jnp.asarray([0.2, -0.1, 0.3, -0.2], dtype=jnp.float64)

    def _vmapped(yb: Array, ab: Array) -> Array:
        def _lane(y_i: Array, a_i: Array, n_i: Array) -> Array:
            def _step(
                state: tuple[Array, Array], buf: None, active: Array
            ) -> tuple[tuple[Array, Array], None]:
                del active
                idx, y = state
                return (
                    idx + one_i,
                    _rk4_step(_decay_rhs, idx.astype(jnp.float64) * dt, y, dt, a_i),
                ), buf

            (_, yf), _ = run_forward_mode_loop(
                lambda st: st[0] < n_i,
                _step,
                (zero_i, y_i),
                None,
                max_steps=max_steps,
            )
            return yf

        return jax.vmap(_lane)(yb, ab, ns)

    vp, vt = jax.jvp(_vmapped, (by0, ba), (bty, bta))
    rvp, rvt = jax.jvp(
        lambda yb, ab: (
            yb * jnp.exp(-ab[:, None] * (ns.astype(jnp.float64) * dt)[:, None])
        ),
        (by0, ba),
        (bty, bta),
    )
    assert jnp.allclose(vp, rvp, rtol=1e-7, atol=1e-7)
    assert jnp.allclose(vt, rvt, rtol=1e-7, atol=1e-7)

    # Reverse AD fails closed on forward-mode while loop.
    with pytest.raises(ValueError, match="Reverse-mode differentiation"):
        jax.grad(lambda y_i, a_i: jnp.sum(_solve_decay(y_i, a_i)[0] ** 2))(y0, a0)


# ---------------------------------------------------------------------------
# 5. BacksolveAdjoint Multi-SubSaveAt Reverse Scan Tests
# ---------------------------------------------------------------------------


def _rk4_segment(
    rhs: Any,
    t_start: Array,
    t_end: Array,
    y_start: Any,
    args: Any,
    *,
    substeps: int = 32,
) -> Any:
    dt = (t_end - t_start) / jnp.asarray(substeps, dtype=t_start.dtype)

    def _body(y_c: Any, idx: Array) -> tuple[Any, None]:
        t_c = t_start + idx.astype(t_start.dtype) * dt
        return _rk4_step(rhs, t_c, y_c, dt, args), None

    yf, _ = jax.lax.scan(_body, y_start, jnp.arange(substeps, dtype=jnp.int32))
    return yf


def _unbounded_rk4_primal_to_knots(
    rhs: Any,
    t0: Array,
    t1: Array,
    y0: Any,
    args: Any,
    req_ts: Array,
    *,
    step_size: float = 0.025,
) -> dict[str, tuple[Array, Any]]:
    """Integrate using an unbounded while_loop (max_steps=None) and save requested + terminal."""
    dtype = t0.dtype
    direction = jnp.where(
        t1 >= t0, jnp.asarray(1.0, dtype=dtype), jnp.asarray(-1.0, dtype=dtype)
    )
    h_max = jnp.asarray(step_size, dtype=dtype)

    def _integrate_between(t_a: Array, t_b: Array, y_a: Any) -> Any:
        def _cond(carry: tuple[Array, Any]) -> Array:
            return direction * (t_b - carry[0]) > jnp.asarray(1e-13, dtype=dtype)

        def _body(carry: tuple[Array, Any]) -> tuple[Array, Any]:
            tc, yc = carry
            rem = direction * (t_b - tc)
            dt = direction * jnp.minimum(h_max, rem)
            return tc + dt, _rk4_step(rhs, tc, yc, dt, args)

        _, yb = jax.lax.while_loop(_cond, _body, (t_a, y_a))
        return yb

    def _save_scan(
        carry: tuple[Array, Any], target_t: Array
    ) -> tuple[tuple[Array, Any], Any]:
        tc, yc = carry
        yn = _integrate_between(tc, target_t, yc)
        return (target_t, yn), yn

    (t_last, y_last), ys_req = jax.lax.scan(_save_scan, (t0, y0), req_ts)
    y_term = _integrate_between(t_last, t1, y_last)
    return {
        "requested": (req_ts, ys_req),
        "terminal": (jnp.reshape(t1, (1,)), jax.tree.map(lambda a: a[None, ...], y_term)),
    }


def test_backsolve_multi_subsaveat_coincident_and_interior_knots() -> None:
    t0 = jnp.asarray(0.0, dtype=jnp.float64)
    t1 = jnp.asarray(1.0, dtype=jnp.float64)
    # Coincident requested[-1] == terminal[0] == t1!
    req_coincident = jnp.asarray([0.25, 0.5, 1.0], dtype=jnp.float64)
    # Strictly interior non-overlapping knots!
    req_interior = jnp.asarray([0.2, 0.65, 0.85], dtype=jnp.float64)
    aug_decay = backsolve_augmented_rhs(_decay_rhs)

    def _rev_decay(
        t_hi: Array,
        t_lo: Array,
        aug_state: tuple[Array, Array, Array],
        args: Array,
    ) -> tuple[Array, Array, Array]:
        return _rk4_segment(aug_decay, t_hi, t_lo, aug_state, args, substeps=24)

    y0 = jnp.asarray([1.4, -0.9], dtype=jnp.float64)
    a0 = jnp.asarray(0.75, dtype=jnp.float64)
    w_req = jnp.asarray([1.0, -0.5, 2.0], dtype=jnp.float64)

    for req_ts in (req_coincident, req_interior):

        def _solve_fn(
            ts0: Array, ts1: Array, y_i: Array, a_i: Array, r_ts: Array = req_ts
        ) -> dict[str, tuple[Array, Array]]:
            return _unbounded_rk4_primal_to_knots(_decay_rhs, ts0, ts1, y_i, a_i, r_ts)

        def _loss(y_i: Array, a_i: Array) -> Array:
            saved = run_backsolve_adjoint(
                _solve_fn, _rev_decay, t0, t1, y_i, a_i, rhs=_decay_rhs
            )
            _, ys_req = saved["requested"]
            _, ys_term = saved["terminal"]
            return jnp.sum(w_req[:, None] * (ys_req**2)) + jnp.asarray(
                1.5, dtype=jnp.float64
            ) * jnp.sum(ys_term[0] ** 2)

        def _analytic(y_i: Array, a_i: Array, r_ts: Array = req_ts) -> Array:
            ys_req = y_i[None, :] * jnp.exp(-a_i * r_ts[:, None])
            y_term = y_i * jnp.exp(-a_i * t1)
            return jnp.sum(w_req[:, None] * (ys_req**2)) + jnp.asarray(
                1.5, dtype=jnp.float64
            ) * jnp.sum(y_term**2)

        got_val, (got_gy, got_ga) = jax.value_and_grad(_loss, argnums=(0, 1))(y0, a0)
        ref_val, (ref_gy, ref_ga) = jax.value_and_grad(_analytic, argnums=(0, 1))(y0, a0)
        assert jnp.allclose(got_val, ref_val, rtol=1e-7, atol=1e-7)
        assert jnp.allclose(got_gy, ref_gy, rtol=1e-7, atol=1e-7)
        assert jnp.allclose(got_ga, ref_ga, rtol=1e-7, atol=1e-7)


def test_backsolve_masked_knots_and_backward_time() -> None:
    # 1. Invalid NaN & valid=False masked knots + BacksolveSaveRecord + unsorted multi-records.
    t0 = jnp.asarray(0.0, dtype=jnp.float64)
    t1 = jnp.asarray(1.0, dtype=jnp.float64)
    y0 = jnp.asarray([1.2, -0.6], dtype=jnp.float64)
    r0 = jnp.asarray(0.9, dtype=jnp.float64)
    k0 = jnp.asarray(2.4, dtype=jnp.float64)
    aug_log = backsolve_augmented_rhs(_logistic_rhs)

    def _rev_log(
        t_hi: Array,
        t_lo: Array,
        aug_state: tuple[Array, Array, tuple[Array, Array]],
        args: tuple[Array, Array],
    ) -> tuple[Array, Array, tuple[Array, Array]]:
        return _rk4_segment(aug_log, t_hi, t_lo, aug_state, args, substeps=24)

    def _primal_masked(
        ts0: Array, ts1: Array, y_i: Array, p_i: tuple[Array, Array]
    ) -> dict[str, Any]:
        t_a = jnp.asarray(0.3, dtype=jnp.float64)
        t_b = jnp.asarray(0.7, dtype=jnp.float64)
        y_a = _rk4_segment(_logistic_rhs, ts0, t_a, y_i, p_i, substeps=24)
        y_b = _rk4_segment(_logistic_rhs, t_a, t_b, y_a, p_i, substeps=24)
        y_1 = _rk4_segment(_logistic_rhs, t_b, ts1, y_b, p_i, substeps=24)
        nan_t = jnp.asarray(jnp.nan, dtype=jnp.float64)
        nan_y = jnp.full_like(y_i, jnp.nan)
        rec_a = BacksolveSaveRecord(
            ts=jnp.asarray([0.7, nan_t], dtype=jnp.float64),
            ys=jnp.stack((y_b, nan_y), axis=0),
            valid=jnp.asarray([True, False], dtype=jnp.bool_),
        )
        rec_b = (
            jnp.asarray([0.3, 0.9], dtype=jnp.float64),
            jnp.stack((y_a, nan_y), axis=0),
            jnp.asarray([True, False], dtype=jnp.bool_),
        )
        rec_term = (ts1, y_1)  # 0D scalar save time!
        return {"a": rec_a, "b": rec_b, "term": rec_term}

    def _masked_loss(y_i: Array, p_i: tuple[Array, Array]) -> Array:
        out = run_backsolve_adjoint(_primal_masked, _rev_log, t0, t1, y_i, p_i)
        return (
            jnp.sum(out["a"].ys[0] ** 2)
            + jnp.asarray(0.5, dtype=jnp.float64) * jnp.sum(out["b"][1][0] ** 2)
            + jnp.asarray(2.0, dtype=jnp.float64) * jnp.sum(out["term"][1] ** 2)
        )

    def _masked_exact(y_i: Array, p_i: tuple[Array, Array]) -> Array:
        ra, ka = p_i
        ya = _logistic_exact(jnp.asarray(0.3, dtype=jnp.float64), y_i, ra, ka)
        yb = _logistic_exact(jnp.asarray(0.7, dtype=jnp.float64), y_i, ra, ka)
        y1 = _logistic_exact(jnp.asarray(1.0, dtype=jnp.float64), y_i, ra, ka)
        return (
            jnp.sum(yb**2)
            + jnp.asarray(0.5, dtype=jnp.float64) * jnp.sum(ya**2)
            + jnp.asarray(2.0, dtype=jnp.float64) * jnp.sum(y1**2)
        )

    gm = jax.grad(_masked_loss, argnums=(0, 1))(y0, (r0, k0))
    rm = jax.grad(_masked_exact, argnums=(0, 1))(y0, (r0, k0))
    assert jnp.allclose(gm[0], rm[0], rtol=1e-6, atol=1e-6)
    assert jnp.allclose(gm[1][0], rm[1][0], rtol=1e-6, atol=1e-6)
    assert jnp.allclose(gm[1][1], rm[1][1], rtol=1e-6, atol=1e-6)

    # 2. Backward-in-time primal integration (t0=1.0 -> t1=0.0).
    tb0 = jnp.asarray(1.0, dtype=jnp.float64)
    tb1 = jnp.asarray(0.0, dtype=jnp.float64)
    aug_decay = backsolve_augmented_rhs(_decay_rhs)

    def _rev_decay(
        t_hi: Array,
        t_lo: Array,
        aug_state: tuple[Array, Array, Array],
        args: Array,
    ) -> tuple[Array, Array, Array]:
        return _rk4_segment(aug_decay, t_hi, t_lo, aug_state, args, substeps=24)

    def _bwd_time_loss(y_i: Array, a_i: Array) -> Array:
        saved = run_backsolve_adjoint(
            lambda s0, s1, yi, ai: _unbounded_rk4_primal_to_knots(
                _decay_rhs, s0, s1, yi, ai, jnp.asarray([0.6, 0.2], dtype=jnp.float64)
            ),
            _rev_decay,
            tb0,
            tb1,
            y_i,
            a_i,
        )
        return jnp.sum(saved["requested"][1] ** 2) + jnp.sum(saved["terminal"][1] ** 2)

    def _bwd_time_exact(y_i: Array, a_i: Array) -> Array:
        ts_e = jnp.asarray([0.6, 0.2, 0.0], dtype=jnp.float64)
        ys_e = y_i[None, :] * jnp.exp(-a_i * (ts_e - tb0)[:, None])
        return jnp.sum(ys_e**2)

    a0 = jnp.asarray(0.6, dtype=jnp.float64)
    gb_y, gb_a = jax.grad(_bwd_time_loss, argnums=(0, 1))(y0, a0)
    rb_y, rb_a = jax.grad(_bwd_time_exact, argnums=(0, 1))(y0, a0)
    assert jnp.allclose(gb_y, rb_y, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(gb_a, rb_a, rtol=1e-6, atol=1e-6)


@pytest.mark.strict_jax
def test_backsolve_pytree_complex_endpoints_mixed_args_refusals_and_vmap() -> None:
    t0 = jnp.asarray(0.0, dtype=jnp.float64)
    t1 = jnp.asarray(1.0, dtype=jnp.float64)
    y0 = jnp.asarray([1.2, -0.6], dtype=jnp.float64)
    a0 = jnp.asarray(0.6, dtype=jnp.float64)
    aug_decay = backsolve_augmented_rhs(_decay_rhs)

    def _rev_decay(
        t_hi: Array,
        t_lo: Array,
        aug_state: tuple[Array, Array, Array],
        args: Array,
    ) -> tuple[Array, Array, Array]:
        return _rk4_segment(aug_decay, t_hi, t_lo, aug_state, args, substeps=24)

    # PyTree state (harmonic oscillator) + complex ODE + vmap(grad).
    aug_harm = backsolve_augmented_rhs(_harmonic_rhs)

    def _rev_harm(
        t_hi: Array,
        t_lo: Array,
        aug_state: tuple[dict[str, Array], dict[str, Array], Array],
        args: Array,
    ) -> tuple[dict[str, Array], dict[str, Array], Array]:
        return _rk4_segment(aug_harm, t_hi, t_lo, aug_state, args, substeps=24)

    q0 = jnp.asarray([1.0, -0.5], dtype=jnp.float64)
    p0 = jnp.asarray([0.3, 0.8], dtype=jnp.float64)
    w0 = jnp.asarray(1.3, dtype=jnp.float64)

    def _harm_loss(st0: dict[str, Array], w: Array) -> Array:
        saved = run_backsolve_adjoint(
            lambda s0, s1, yi, ai: (
                s1,
                _rk4_segment(_harmonic_rhs, s0, s1, yi, ai, substeps=32),
            ),
            _rev_harm,
            t0,
            t1,
            st0,
            w,
        )
        qf = saved[1]["q"]
        pf = saved[1]["p"]
        return jnp.sum(qf * qf) + jnp.asarray(0.5, dtype=jnp.float64) * jnp.sum(pf * pf)

    def _harm_exact(st0: dict[str, Array], w: Array) -> Array:
        c = jnp.cos(w * t1)
        s = jnp.sin(w * t1)
        qf = st0["q"] * c + (st0["p"] / w) * s
        pf = -st0["q"] * w * s + st0["p"] * c
        return jnp.sum(qf * qf) + jnp.asarray(0.5, dtype=jnp.float64) * jnp.sum(pf * pf)

    gh_s, gh_w = jax.grad(_harm_loss, argnums=(0, 1))({"q": q0, "p": p0}, w0)
    rh_s, rh_w = jax.grad(_harm_exact, argnums=(0, 1))({"q": q0, "p": p0}, w0)
    assert jnp.allclose(gh_s["q"], rh_s["q"], rtol=1e-6, atol=1e-6)
    assert jnp.allclose(gh_s["p"], rh_s["p"], rtol=1e-6, atol=1e-6)
    assert jnp.allclose(gh_w, rh_w, rtol=1e-6, atol=1e-6)

    # Complex ODE backsolve.
    aug_cplx = backsolve_augmented_rhs(_complex_osc_rhs)

    def _rev_cplx(
        t_hi: Array,
        t_lo: Array,
        aug_state: tuple[Array, Array, tuple[Array, Array]],
        args: tuple[Array, Array],
    ) -> tuple[Array, Array, tuple[Array, Array]]:
        return _rk4_segment(aug_cplx, t_hi, t_lo, aug_state, args, substeps=32)

    z0 = jnp.asarray([1.0 + 0.5j, -0.4 + 0.6j], dtype=jnp.complex128)
    gam0 = jnp.asarray(0.3, dtype=jnp.float64)

    def _cplx_loss(z_i: Array, params_i: tuple[Array, Array]) -> Array:
        saved = run_backsolve_adjoint(
            lambda s0, s1, yi, ai: (
                s1,
                _rk4_segment(_complex_osc_rhs, s0, s1, yi, ai, substeps=32),
            ),
            _rev_cplx,
            t0,
            t1,
            z_i,
            params_i,
        )
        zf = saved[1]
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.real(
            jnp.vdot(zf, zf)
        ) + jnp.real(jnp.sum(zf))

    def _cplx_exact(z_i: Array, params_i: tuple[Array, Array]) -> Array:
        zf = z_i * jnp.exp(
            (
                jnp.asarray(1j, dtype=z_i.dtype) * params_i[0].astype(z_i.dtype)
                - params_i[1].astype(z_i.dtype)
            )
            * t1.astype(z_i.dtype)
        )
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.real(
            jnp.vdot(zf, zf)
        ) + jnp.real(jnp.sum(zf))

    gc_z, gc_p = jax.grad(_cplx_loss, argnums=(0, 1))(z0, (w0, gam0))
    rc_z, rc_p = jax.grad(_cplx_exact, argnums=(0, 1))(z0, (w0, gam0))
    assert jnp.allclose(gc_z, rc_z, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(gc_p[0], rc_p[0], rtol=1e-6, atol=1e-6)
    assert jnp.allclose(gc_p[1], rc_p[1], rtol=1e-6, atol=1e-6)

    # Endpoint time derivatives (t0, t1) with rhs provided + refusal without rhs.
    def _endpoint_loss(ts0: Array, ts1: Array) -> Array:
        saved = run_backsolve_adjoint(
            lambda s0, s1, yi, ai: (
                s1,
                _rk4_segment(_decay_rhs, s0, s1, yi, ai, substeps=32),
            ),
            _rev_decay,
            ts0,
            ts1,
            y0,
            a0,
            rhs=_decay_rhs,
        )
        return jnp.sum(saved[1] ** 2)

    gt0, gt1 = jax.grad(_endpoint_loss, argnums=(0, 1))(
        jnp.asarray(0.1, dtype=jnp.float64), jnp.asarray(0.9, dtype=jnp.float64)
    )
    rt0, rt1 = jax.grad(
        lambda s0, s1: jnp.sum((y0 * jnp.exp(-a0 * (s1 - s0))) ** 2), argnums=(0, 1)
    )(jnp.asarray(0.1, dtype=jnp.float64), jnp.asarray(0.9, dtype=jnp.float64))
    assert jnp.allclose(gt0, rt0, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(gt1, rt1, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="requires passing rhs"):
        jax.grad(
            lambda ts1: jnp.sum(
                run_backsolve_adjoint(
                    lambda s0, s1, yi, ai: (
                        s1,
                        _rk4_segment(_decay_rhs, s0, s1, yi, ai, substeps=8),
                    ),
                    _rev_decay,
                    t0,
                    ts1,
                    y0,
                    a0,
                )[1]
                ** 2
            )
        )(t1)

    # Closed-over differentiated parameter refusal.
    with pytest.raises(ValueError, match="passed via args"):
        jax.grad(
            lambda closed_a: jnp.sum(
                run_backsolve_adjoint(
                    lambda s0, s1, yi, _ai: (
                        s1,
                        _rk4_segment(_decay_rhs, s0, s1, yi, closed_a, substeps=8),
                    ),
                    _rev_decay,
                    t0,
                    t1,
                    y0,
                    a0,
                )[1]
                ** 2
            )
        )(a0)

    # Unused output (all SymbolicZero cotangents) & mixed int32/float64 args.
    def _mixed_rhs(_t: Array, y: Array, args: tuple[Array, Array]) -> Array:
        a_val, scale_int = args
        return -a_val * scale_int.astype(y.dtype) * y

    aug_mixed = backsolve_augmented_rhs(_mixed_rhs)

    def _rev_mixed(
        t_hi: Array,
        t_lo: Array,
        aug_state: tuple[Array, Array, tuple[Array, None]],
        args: tuple[Array, Array],
    ) -> tuple[Array, Array, tuple[Array, None]]:
        return _rk4_segment(aug_mixed, t_hi, t_lo, aug_state, args, substeps=16)

    scale_i = jnp.asarray(2, dtype=jnp.int32)
    gm_y, gm_a = jax.grad(
        lambda y_i, a_i: jnp.sum(
            run_backsolve_adjoint(
                lambda s0, s1, yi, ai: (
                    s1,
                    _rk4_segment(_mixed_rhs, s0, s1, yi, ai, substeps=16),
                ),
                _rev_mixed,
                t0,
                t1,
                y_i,
                (a_i, scale_i),
            )[1]
            ** 2
        ),
        argnums=(0, 1),
    )(y0, a0)
    rm_y, rm_a = jax.grad(
        lambda y_i, a_i: jnp.sum(
            (y_i * jnp.exp(-jnp.asarray(2.0, dtype=jnp.float64) * a_i * t1)) ** 2
        ),
        argnums=(0, 1),
    )(y0, a0)
    assert jnp.allclose(gm_y, rm_y, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(gm_a, rm_a, rtol=1e-6, atol=1e-6)

    g_unused_bs = jax.grad(
        lambda y_i: (
            run_backsolve_adjoint(
                lambda s0, s1, yi, ai: (
                    s1,
                    _rk4_segment(_decay_rhs, s0, s1, yi, ai, substeps=8),
                ),
                _rev_decay,
                t0,
                t1,
                y_i,
                a0,
            ),
            jnp.asarray(0.0, dtype=jnp.float64),
        )[1]
    )(y0)
    assert jnp.allclose(g_unused_bs, jnp.zeros_like(y0))

    # vmap(grad) over batch of initial states and decay rates.
    by = jnp.stack((y0, -0.5 * y0))
    ba = jnp.asarray([0.5, 1.1], dtype=jnp.float64)
    gv_y, gv_a = jax.vmap(
        jax.grad(
            lambda y_i, a_i: jnp.sum(
                run_backsolve_adjoint(
                    lambda s0, s1, yi, ai: (
                        s1,
                        _rk4_segment(_decay_rhs, s0, s1, yi, ai, substeps=24),
                    ),
                    _rev_decay,
                    t0,
                    t1,
                    y_i,
                    a_i,
                )[1]
                ** 2
            ),
            argnums=(0, 1),
        )
    )(by, ba)
    rv_y, rv_a = jax.vmap(
        jax.grad(
            lambda y_i, a_i: jnp.sum((y_i * jnp.exp(-a_i * t1)) ** 2), argnums=(0, 1)
        )
    )(by, ba)
    assert jnp.allclose(gv_y, rv_y, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(gv_a, rv_a, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. ImplicitAdjoint Steady-State IFT Tests
# ---------------------------------------------------------------------------


def _linear_steady_system(p: Array) -> tuple[Array, Array]:
    a_mat = jnp.asarray(
        [
            [2.4 + p[0], 0.35 * p[1], -0.2],
            [-0.25, 1.9 + 0.5 * p[0], 0.3],
            [0.15 * p[1], -0.2, 2.2 + p[1]],
        ],
        dtype=jnp.float64,
    )
    b_vec = jnp.asarray(
        [1.1 + 0.6 * p[1], -0.5 + 0.8 * p[0], 0.7 - 0.3 * p[0] * p[1]],
        dtype=jnp.float64,
    )
    return a_mat, b_vec


def test_implicit_adjoint_steady_state_unbounded_jvp_grad_and_vmap() -> None:
    def _rhs(_t: Array, y: Array, p: Array) -> Array:
        a_mat, b_vec = _linear_steady_system(p)
        return -(a_mat @ y) + b_vec

    # Unbounded while_loop (max_steps=None!) integrating to equilibrium ||rhs|| < 1e-13.
    def _integrate_to_equilibrium(y0: Array, p: Array) -> SteadyStatePrimalResult:
        dt = jnp.asarray(0.25, dtype=jnp.float64)
        tol = jnp.asarray(1e-13, dtype=jnp.float64)
        zero_t = jnp.asarray(0.0, dtype=jnp.float64)
        zero_i = jnp.asarray(0, dtype=jnp.int32)
        one_i = jnp.asarray(1, dtype=jnp.int32)

        def _cond(carry: tuple[Array, Array, Array]) -> Array:
            tc, yc, _ = carry
            return jnp.max(jnp.abs(_rhs(tc, yc, p))) > tol

        def _body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            tc, yc, steps = carry
            yn = _rk4_step(_rhs, tc, yc, dt, p)
            return tc + dt, yn, steps + one_i

        t_star, y_star, n_steps = jax.lax.while_loop(_cond, _body, (zero_t, y0, zero_i))
        return SteadyStatePrimalResult(
            y_star=y_star,
            t_star=t_star,
            aux={"steps": n_steps, "label": "equilibrium"},
        )

    y0 = jnp.zeros((3,), dtype=jnp.float64)
    p0 = jnp.asarray([0.4, 0.7], dtype=jnp.float64)
    dp = jnp.asarray([1.0, -0.6], dtype=jnp.float64)

    def _solve_implicit(p: Array) -> Array:
        res = run_implicit_steady_state(_rhs, _integrate_to_equilibrium, y0, p)
        assert isinstance(res, SteadyStatePrimalResult)
        assert res.aux["label"] == "equilibrium"
        return res.y_star

    def _exact_equilibrium(p: Array) -> Array:
        a_mat, b_vec = _linear_steady_system(p)
        return jnp.linalg.solve(a_mat, b_vec)

    # Forward JVP matching d/dp (A(p)^{-1} b(p)) to < 1e-10.
    y_got, dy_got = jax.jvp(_solve_implicit, (p0,), (dp,))
    y_ref, dy_ref = jax.jvp(_exact_equilibrium, (p0,), (dp,))
    assert jnp.allclose(y_got, y_ref, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(dy_got, dy_ref, rtol=1e-11, atol=1e-11)

    # Reverse grad matching d/dp (A(p)^{-1} b(p)) to < 1e-10.
    weights = jnp.asarray([1.3, -0.8, 0.6], dtype=jnp.float64)
    g_got = jax.grad(lambda p: jnp.sum(weights * _solve_implicit(p)))(p0)
    g_ref = jax.grad(lambda p: jnp.sum(weights * _exact_equilibrium(p)))(p0)
    assert jnp.allclose(g_got, g_ref, rtol=1e-11, atol=1e-11)

    # Explicit GMRES policy + tuple (y_star, t_star) + (y_star, t_star, aux) forms + vmap(grad).
    gmres_pol = LinearSolvePolicy(
        GMRES(), tolerance=TolerancePolicy(relative=1e-13, absolute=1e-13)
    )

    def _solve_pair(p: Array) -> Array:
        y_s, _t_s = run_implicit_steady_state(
            _rhs,
            lambda yi, pi: (
                (res := _integrate_to_equilibrium(yi, pi)).y_star,
                res.t_star,
            ),
            y0,
            p,
            linear_policy=gmres_pol,
        )
        return y_s

    bp = jnp.stack((p0, jnp.asarray([0.9, -0.2], dtype=jnp.float64)))
    vg_got = jax.vmap(jax.grad(lambda p: jnp.sum(_solve_pair(p) ** 2)))(bp)
    vg_ref = jax.vmap(jax.grad(lambda p: jnp.sum(_exact_equilibrium(p) ** 2)))(bp)
    assert jnp.allclose(vg_got, vg_ref, rtol=1e-10, atol=1e-10)

    # Zero-tangent edge case (unused parameter yields exact zero without NaN).
    g_unused = jax.grad(lambda _unused: jnp.sum(_solve_pair(p0) ** 2))(
        jnp.asarray(3.0, dtype=jnp.float64)
    )
    assert float(g_unused) == 0.0


@pytest.mark.strict_jax
def test_implicit_adjoint_pytree_and_complex_steady_state() -> None:
    # PyTree state with GMRES policy and triple (y_star, t_star, aux) return.
    def _pytree_rhs(_t: Array, y: dict[str, Array], p: Array) -> dict[str, Array]:
        return {
            "u": -(jnp.asarray(2.0, dtype=jnp.float64) + p[0]) * y["u"] + p[1],
            "v": -jnp.asarray(3.0, dtype=jnp.float64) * y["v"] + y["u"] + p[0],
        }

    def _pytree_primal(
        y0: dict[str, Array], p: Array
    ) -> tuple[dict[str, Array], Array, Array]:
        u_s = p[1] / (jnp.asarray(2.0, dtype=jnp.float64) + p[0])
        v_s = (u_s + p[0]) / jnp.asarray(3.0, dtype=jnp.float64)
        return (
            {
                "u": jnp.broadcast_to(u_s, y0["u"].shape),
                "v": jnp.broadcast_to(v_s, y0["v"].shape),
            },
            jnp.asarray(15.0, dtype=jnp.float64),
            jnp.asarray(42, dtype=jnp.int32),
        )

    y0_pt = {
        "u": jnp.zeros((2,), dtype=jnp.float64),
        "v": jnp.zeros((2,), dtype=jnp.float64),
    }
    p0 = jnp.asarray([0.5, 1.8], dtype=jnp.float64)
    gmres_pol = LinearSolvePolicy(
        GMRES(), tolerance=TolerancePolicy(relative=1e-13, absolute=1e-13)
    )

    def _pt_loss(p: Array) -> Array:
        y_s, _t_s, steps_aux = run_implicit_steady_state(
            _pytree_rhs, _pytree_primal, y0_pt, p, linear_policy=gmres_pol
        )
        assert steps_aux.dtype == jnp.int32
        return jnp.sum(y_s["u"] ** 2) + jnp.asarray(2.0, dtype=jnp.float64) * jnp.sum(
            y_s["v"] ** 2
        )

    def _pt_exact(p: Array) -> Array:
        u_s = p[1] / (jnp.asarray(2.0, dtype=jnp.float64) + p[0])
        v_s = (u_s + p[0]) / jnp.asarray(3.0, dtype=jnp.float64)
        return jnp.asarray(2.0, dtype=jnp.float64) * (u_s**2) + jnp.asarray(
            4.0, dtype=jnp.float64
        ) * (v_s**2)

    assert jnp.allclose(
        jax.grad(_pt_loss)(p0), jax.grad(_pt_exact)(p0), rtol=1e-11, atol=1e-11
    )

    # Nonlinear equilibrium ODE y' = -y^3 - a * y + b integrated with max_steps=None.
    def _nl_rhs(_t: Array, y: Array, params: tuple[Array, Array]) -> Array:
        a_v, b_v = params
        return -(y**3) - a_v * y + b_v

    def _nl_primal(y0_nl: Array, params: tuple[Array, Array]) -> tuple[Array, Array]:
        dt_nl = jnp.asarray(0.05, dtype=jnp.float64)
        tol_nl = jnp.asarray(1e-13, dtype=jnp.float64)
        zero_t = jnp.asarray(0.0, dtype=jnp.float64)
        t_s, y_s = jax.lax.while_loop(
            lambda c: jnp.max(jnp.abs(_nl_rhs(c[0], c[1], params))) > tol_nl,
            lambda c: (c[0] + dt_nl, _rk4_step(_nl_rhs, c[0], c[1], dt_nl, params)),
            (zero_t, y0_nl),
        )
        return y_s, t_s

    nl_a = jnp.asarray(1.5, dtype=jnp.float64)
    nl_b = jnp.asarray([2.0, -1.2], dtype=jnp.float64)
    nl_y0 = jnp.zeros((2,), dtype=jnp.float64)
    y_nl, _ = run_implicit_steady_state(_nl_rhs, _nl_primal, nl_y0, (nl_a, nl_b))
    # Analytical implicit derivatives: dy/da = -y / (3 y^2 + a), dy/db = 1 / (3 y^2 + a).
    denom = jnp.asarray(3.0, dtype=jnp.float64) * (y_nl**2) + nl_a
    g_nl_a, g_nl_b = jax.grad(
        lambda a_v, b_v: jnp.sum(
            run_implicit_steady_state(_nl_rhs, _nl_primal, nl_y0, (a_v, b_v))[0]
        ),
        argnums=(0, 1),
    )(nl_a, nl_b)
    assert jnp.allclose(g_nl_a, jnp.sum(-y_nl / denom), rtol=1e-11, atol=1e-11)
    assert jnp.allclose(
        g_nl_b, jnp.asarray(1.0, dtype=jnp.float64) / denom, rtol=1e-11, atol=1e-11
    )

    # Complex steady-state ODE y' = -(A(w) * y) + b(w).
    def _cplx_sys(w: Array) -> tuple[Array, Array]:
        wc = w.astype(jnp.complex128)
        a_m = jnp.stack(
            (
                jnp.stack(
                    (
                        jnp.asarray(2.2, dtype=jnp.complex128)
                        + jnp.asarray(1j, dtype=jnp.complex128) * wc,
                        jnp.asarray(0.3, dtype=jnp.complex128),
                    )
                ),
                jnp.stack(
                    (
                        jnp.asarray(-0.2j, dtype=jnp.complex128),
                        jnp.asarray(1.8, dtype=jnp.complex128)
                        + jnp.asarray(0.6j, dtype=jnp.complex128) * wc,
                    )
                ),
            )
        )
        b_v = jnp.stack(
            (
                jnp.asarray(1.0 + 0.4j, dtype=jnp.complex128),
                jnp.asarray(-0.5, dtype=jnp.complex128)
                + jnp.asarray(0.3j, dtype=jnp.complex128) * wc,
            )
        )
        return a_m, b_v

    def _cplx_rhs(_t: Array, y: Array, w: Array) -> Array:
        a_m, b_v = _cplx_sys(w)
        return -(a_m @ y) + b_v

    def _cplx_primal(y0: Array, w: Array) -> tuple[Array, Array]:
        del y0
        a_m, b_v = _cplx_sys(w)
        return jnp.linalg.solve(a_m, b_v), jnp.asarray(12.0, dtype=jnp.float64)

    w0 = jnp.asarray(0.7, dtype=jnp.float64)
    zc0 = jnp.zeros((2,), dtype=jnp.complex128)
    _solve_c = lambda w: run_implicit_steady_state(_cplx_rhs, _cplx_primal, zc0, w)[0]
    _exact_c = lambda w: jnp.linalg.solve(*_cplx_sys(w))

    _, dy_c = jax.jvp(_solve_c, (w0,), (jnp.asarray(1.0, dtype=jnp.float64),))
    _, rdy_c = jax.jvp(_exact_c, (w0,), (jnp.asarray(1.0, dtype=jnp.float64),))
    assert jnp.allclose(dy_c, rdy_c, rtol=1e-12, atol=1e-12)

    gc = jax.grad(lambda w: jnp.real(jnp.vdot(_solve_c(w), _solve_c(w))))(w0)
    rc = jax.grad(lambda w: jnp.real(jnp.vdot(_exact_c(w), _exact_c(w))))(w0)
    assert jnp.allclose(gc, rc, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 7. Compiler Admission Across ALL 5 Adjoints
# ---------------------------------------------------------------------------


def test_compiler_admission_all_five_adjoints() -> None:
    y0 = jnp.asarray([1.1, -0.6], dtype=jnp.float64)
    a0 = jnp.asarray(0.7, dtype=jnp.float64)
    t0 = jnp.asarray(0.0, dtype=jnp.float64)
    t1 = jnp.asarray(0.5, dtype=jnp.float64)
    dt = jnp.asarray(0.05, dtype=jnp.float64)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    target = jnp.asarray(10, dtype=jnp.int32)

    # 1. OnlineBinomialAdjoint (unbounded checkpoints=3).
    def _ob(y_i: Array, a_i: Array) -> Array:
        (_, yf), _ = run_online_binomial_loop(
            lambda st: st[0] < target,
            lambda st, buf, _act: (
                (
                    st[0] + one_i,
                    _rk4_step(_decay_rhs, st[0].astype(jnp.float64) * dt, st[1], dt, a_i),
                ),
                buf,
            ),
            (zero_i, y_i),
            None,
            max_steps=None,
            checkpoints=3,
        )
        return jnp.sum(yf * yf)

    # 2. FrozenScheduleReplayAdjoint.
    def _fs(y_i: Array, a_i: Array) -> Array:
        yf = _adaptive_heun_solve(
            _decay_rhs,
            t0,
            t1,
            y_i,
            a_i,
            dt0=jnp.asarray(0.25, dtype=jnp.float64),
            tol=1e-3,
            max_steps=24,
            replay_mode="block",
        )
        return jnp.sum(yf * yf)

    # 3. ForwardModeAdjoint.
    def _fwd(y_i: Array, a_i: Array) -> Array:
        (_, yf), _ = run_forward_mode_loop(
            lambda st: st[0] < target,
            lambda st, buf, _act: (
                (
                    st[0] + one_i,
                    _rk4_step(_decay_rhs, st[0].astype(jnp.float64) * dt, st[1], dt, a_i),
                ),
                buf,
            ),
            (zero_i, y_i),
            None,
            max_steps=None,
        )
        return jnp.sum(yf * yf)

    # 4. BacksolveAdjoint.
    aug_decay = backsolve_augmented_rhs(_decay_rhs)

    def _bs(y_i: Array, a_i: Array) -> Array:
        saved = run_backsolve_adjoint(
            lambda s0, s1, yi, ai: (
                s1,
                _rk4_segment(_decay_rhs, s0, s1, yi, ai, substeps=8),
            ),
            lambda th, tl, aug, ai: _rk4_segment(aug_decay, th, tl, aug, ai, substeps=8),
            t0,
            t1,
            y_i,
            a_i,
        )
        return jnp.sum(saved[1] ** 2)

    # 5. ImplicitAdjoint.
    def _imp_rhs(_t: Array, y_v: Array, a_v: Array) -> Array:
        return -a_v * y_v + jnp.asarray([1.0, -0.5], dtype=jnp.float64)

    def _imp(y_i: Array, a_i: Array) -> Array:
        y_s, _ = run_implicit_steady_state(
            _imp_rhs,
            lambda _yi, ai: (
                jnp.asarray([1.0, -0.5], dtype=jnp.float64) / ai,
                jnp.asarray(10.0, dtype=jnp.float64),
            ),
            y_i,
            a_i,
        )
        return jnp.sum(y_s * y_s)

    by0 = jnp.stack((y0, -0.5 * y0))
    ba0 = jnp.asarray([0.7, 1.1], dtype=jnp.float64)
    cases: tuple[tuple[str, Any, tuple[Any, ...]], ...] = (
        ("online-binomial-primal", _ob, (y0, a0)),
        ("online-binomial-grad", jax.grad(_ob, argnums=(0, 1)), (y0, a0)),
        (
            "online-binomial-vmap-grad",
            jax.vmap(jax.grad(_ob, argnums=(0, 1))),
            (by0, ba0),
        ),
        ("frozen-replay-primal", _fs, (y0, a0)),
        ("frozen-replay-grad", jax.grad(_fs, argnums=(0, 1)), (y0, a0)),
        (
            "frozen-replay-jvp",
            lambda y_i, a_i: jax.jvp(_fs, (y_i, a_i), (y_i, a_i)),
            (y0, a0),
        ),
        ("frozen-replay-vmap-grad", jax.vmap(jax.grad(_fs, argnums=(0, 1))), (by0, ba0)),
        ("forward-mode-primal", _fwd, (y0, a0)),
        (
            "forward-mode-jvp",
            lambda y_i, a_i: jax.jvp(_fwd, (y_i, a_i), (y_i, a_i)),
            (y0, a0),
        ),
        ("backsolve-primal", _bs, (y0, a0)),
        ("backsolve-grad", jax.grad(_bs, argnums=(0, 1)), (y0, a0)),
        ("backsolve-vmap-grad", jax.vmap(jax.grad(_bs, argnums=(0, 1))), (by0, ba0)),
        ("implicit-primal", _imp, (y0, a0)),
        ("implicit-grad", jax.grad(_imp, argnums=(0, 1)), (y0, a0)),
        (
            "implicit-jvp",
            lambda y_i, a_i: jax.jvp(_imp, (y_i, a_i), (y_i, a_i)),
            (y0, a0),
        ),
        ("implicit-vmap-grad", jax.vmap(jax.grad(_imp, argnums=(0, 1))), (by0, ba0)),
    )
    for label, fn, sample_args in cases:
        closed = jax.make_jaxpr(fn)(*sample_args)
        primitives = _collect_primitive_names(closed.jaxpr)
        assert not (primitives & _BANNED_PRIMITIVE_NAMES), label
        payload = execution_metadata_payload(closed)
        assert payload["kind"] == "compiler-program", label
        assert payload == execution_metadata_payload(jax.make_jaxpr(fn)(*sample_args)), (
            label
        )


@pytest.mark.strict_jax
def test_backsolve_complex_conjugation_sign_save_t0_and_raw_float_args() -> None:
    aug_cplx = backsolve_augmented_rhs(_complex_osc_rhs)

    def _rev_cplx(
        t_hi: Array,
        t_lo: Array,
        aug_state: tuple[Array, Array, tuple[Array, Array]],
        args: tuple[Array, Array],
    ) -> tuple[Array, Array, tuple[Array, Array]]:
        return _rk4_segment(aug_cplx, t_hi, t_lo, aug_state, args, substeps=32)

    def _loss_with_t0_save(
        ts0: Array, ts1: Array, z0: Array, params: tuple[Array, Array]
    ) -> Array:
        def _fwd(
            s0: Array, s1: Array, yi: Array, ai: tuple[Array, Array]
        ) -> tuple[Array, Array]:
            zf = _rk4_segment(_complex_osc_rhs, s0, s1, yi, ai, substeps=32)
            return jnp.stack((s0, s1)), jnp.stack((yi, zf))

        saved_ts, saved_ys = run_backsolve_adjoint(
            _fwd, _rev_cplx, ts0, ts1, z0, params, rhs=_complex_osc_rhs
        )
        z_start, z_end = saved_ys[0], saved_ys[1]
        return (
            jnp.asarray(0.3, dtype=jnp.float64) * jnp.real(jnp.sum(z_end))
            + jnp.asarray(0.7, dtype=jnp.float64) * jnp.imag(jnp.sum(z_end))
            + jnp.asarray(0.2, dtype=jnp.float64) * jnp.real(jnp.sum(z_start))
            - jnp.asarray(0.5, dtype=jnp.float64) * jnp.imag(jnp.sum(z_start))
            + jnp.asarray(0.4, dtype=jnp.float64) * saved_ts[0]
        )

    def _exact_with_t0_save(
        ts0: Array, ts1: Array, z0: Array, params: tuple[Array, Array]
    ) -> Array:
        dt_c = (ts1 - ts0).astype(z0.dtype)
        z_end = z0 * jnp.exp(
            (
                jnp.asarray(1j, dtype=z0.dtype) * params[0].astype(z0.dtype)
                - params[1].astype(z0.dtype)
            )
            * dt_c
        )
        return (
            jnp.asarray(0.3, dtype=jnp.float64) * jnp.real(jnp.sum(z_end))
            + jnp.asarray(0.7, dtype=jnp.float64) * jnp.imag(jnp.sum(z_end))
            + jnp.asarray(0.2, dtype=jnp.float64) * jnp.real(jnp.sum(z0))
            - jnp.asarray(0.5, dtype=jnp.float64) * jnp.imag(jnp.sum(z0))
            + jnp.asarray(0.4, dtype=jnp.float64) * ts0
        )

    t0_v = jnp.asarray(0.2, dtype=jnp.float64)
    t1_v = jnp.asarray(1.1, dtype=jnp.float64)
    z0_v = jnp.asarray([1.1 - 0.4j, -0.3 + 0.8j], dtype=jnp.complex128)
    params_v = (
        jnp.asarray(1.4, dtype=jnp.float64),
        jnp.asarray(0.25, dtype=jnp.float64),
    )
    got_t0, got_t1, got_z0, got_p = jax.grad(_loss_with_t0_save, argnums=(0, 1, 2, 3))(
        t0_v, t1_v, z0_v, params_v
    )
    ref_t0, ref_t1, ref_z0, ref_p = jax.grad(_exact_with_t0_save, argnums=(0, 1, 2, 3))(
        t0_v, t1_v, z0_v, params_v
    )
    assert jnp.allclose(got_t0, ref_t0, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(got_t1, ref_t1, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(got_z0, ref_z0, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(got_p[0], ref_p[0], rtol=1e-6, atol=1e-6)
    assert jnp.allclose(got_p[1], ref_p[1], rtol=1e-6, atol=1e-6)

    # Raw Python float argument passed directly into jax.grad -> BacksolveAdjoint.
    aug_decay = backsolve_augmented_rhs(_decay_rhs)

    def _raw_float_loss(rate: Any) -> Array:
        saved = run_backsolve_adjoint(
            lambda s0, s1, yi, ai: (
                s1,
                _rk4_segment(_decay_rhs, s0, s1, yi, ai, substeps=24),
            ),
            lambda th, tl, aug, ai: _rk4_segment(aug_decay, th, tl, aug, ai, substeps=24),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray([1.0], dtype=jnp.float64),
            rate,
        )
        return jnp.sum(saved[1])

    grad_raw = jax.grad(_raw_float_loss)(0.5)
    assert jnp.allclose(
        grad_raw, -jnp.exp(jnp.asarray(-0.5, dtype=jnp.float64)), rtol=1e-6
    )


@pytest.mark.strict_jax
def test_implicit_adjoint_coupled_pytree_independent_component_and_mixed_dtypes() -> None:
    # Coupled PyTree where leaf "v" has NO direct dependence on parameter p.
    def _coupled_rhs(_t: Array, y: dict[str, Array], p: Array) -> dict[str, Array]:
        return {
            "u": -jnp.asarray(2.0, dtype=jnp.float64) * y["u"] + p,
            "v": -jnp.asarray(3.0, dtype=jnp.float64) * y["v"] + y["u"],
        }

    def _coupled_primal(y0: dict[str, Array], p: Array) -> tuple[dict[str, Array], Array]:
        u_star = p / jnp.asarray(2.0, dtype=jnp.float64)
        v_star = u_star / jnp.asarray(3.0, dtype=jnp.float64)
        return (
            {
                "u": jnp.broadcast_to(u_star, y0["u"].shape),
                "v": jnp.broadcast_to(v_star, y0["v"].shape),
            },
            jnp.asarray(10.0, dtype=jnp.float64),
        )

    y0 = {
        "u": jnp.zeros((1,), dtype=jnp.float64),
        "v": jnp.zeros((1,), dtype=jnp.float64),
    }
    p0 = jnp.asarray(1.2, dtype=jnp.float64)

    def _solve_coupled(p: Array) -> dict[str, Array]:
        return run_implicit_steady_state(_coupled_rhs, _coupled_primal, y0, p)[0]

    g_v = jax.grad(lambda p: jnp.sum(_solve_coupled(p)["v"]))(p0)
    _, t_out = jax.jvp(_solve_coupled, (p0,), (jnp.asarray(1.0, dtype=jnp.float64),))
    assert jnp.allclose(g_v, jnp.asarray(1.0 / 6.0, dtype=jnp.float64), rtol=1e-11)
    assert jnp.allclose(t_out["u"], jnp.asarray([0.5], dtype=jnp.float64), rtol=1e-11)
    assert jnp.allclose(
        t_out["v"], jnp.asarray([1.0 / 6.0], dtype=jnp.float64), rtol=1e-11
    )

    # Mixed real + complex coupled PyTree where complex leaf depends only on real leaf.
    c_coeff = jnp.asarray(1.0 + 1.0j, dtype=jnp.complex128)

    def _mixed_rhs(_t: Array, y: dict[str, Array], p: Array) -> dict[str, Array]:
        return {
            "r": -jnp.asarray(2.0, dtype=jnp.float64) * y["r"] + p,
            "z": -c_coeff * y["z"] + y["r"].astype(jnp.complex128),
        }

    def _mixed_primal(y0_m: dict[str, Array], p: Array) -> tuple[dict[str, Array], Array]:
        r_star = jnp.broadcast_to(
            p / jnp.asarray(2.0, dtype=jnp.float64), y0_m["r"].shape
        )
        z_star = r_star.astype(jnp.complex128) / c_coeff
        return {"r": r_star, "z": z_star}, jnp.asarray(10.0, dtype=jnp.float64)

    y0_m = {
        "r": jnp.zeros((1,), dtype=jnp.float64),
        "z": jnp.zeros((1,), dtype=jnp.complex128),
    }

    def _solve_mixed(p: Array) -> dict[str, Array]:
        return run_implicit_steady_state(_mixed_rhs, _mixed_primal, y0_m, p)[0]

    # z* = (p / 2) / (1 + i) = p * (1 - i) / 4 => d(Re(z*) + 2*Im(z*))/dp = (1 - 2) / 4 = -0.25
    g_mixed = jax.grad(
        lambda p: (
            jnp.real(jnp.sum(_solve_mixed(p)["z"]))
            + jnp.asarray(2.0, dtype=jnp.float64)
            * jnp.imag(jnp.sum(_solve_mixed(p)["z"]))
        )
    )(p0)
    _, t_mixed = jax.jvp(_solve_mixed, (p0,), (jnp.asarray(1.0, dtype=jnp.float64),))
    assert jnp.allclose(g_mixed, jnp.asarray(-0.25, dtype=jnp.float64), rtol=1e-11)
    assert jnp.allclose(
        t_mixed["z"], jnp.asarray([0.25 - 0.25j], dtype=jnp.complex128), rtol=1e-11
    )
