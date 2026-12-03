#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unified native temporal event detection, TOMS748 root localization, and rollback."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import parse, PyTree

from .._custom_root import custom_root
from .._fingerprint import canonical_fingerprint
from .._numerics._online_checkpoint import unvmap_any
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._tree_math import tree_where, validate_inexact_tree
from .._validation import (
    canonical_identifier,
    finite_real_scalar,
    integer,
    positive_finite_float,
    positive_integer,
)
from ..nonlinear import (
    AbstractScalarRootMethod,
    NonlinearTermination,
    scalar_root,
    ScalarRootProblem,
    TOMS748,
)
from ._hybrid_event import (
    _saltation_at_root,
    _simultaneous_event,
    HybridEventPlan,
    HybridGuardPlan,
)
from ._temporal_controllers import max_norm, StepNormKind, wrms_norm
from ._temporal_interpolation import AbstractLocalInterpolation


EventDirection: TypeAlias = Literal[-1, 0, 1]


def _parse_event_direction(value: object, /) -> EventDirection:
    if isinstance(value, bool):
        raise TypeError("direction must be -1, 0, or 1, not bool.")
    return parse(value, EventDirection, "direction")


def _stop_gradient_inexact[T](tree: T, /) -> T:
    return jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


def _scalar_clock_f64(value: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if jnp.iscomplexobj(arr) or arr.dtype == jnp.bool_:
        raise TypeError(f"{name} must be a real scalar.")
    if arr.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")
    return arr.astype(jnp.float64)


def _default_event_root_termination() -> NonlinearTermination:
    return NonlinearTermination(
        absolute_residual=1e-12,
        relative_residual=1e-12,
        absolute_step=1e-12,
        relative_step=1e-12,
        maximum_steps=100,
    )


def _callable_identity(fn: Callable[..., Any], /) -> str:
    cls = type(fn)
    return f"{cls.__module__}.{cls.__qualname__}"


@final
class DifferentialEventCondition(StrictModule, NonTrainableState):
    """Single continuous or boolean event guard with arbitration and reset metadata."""

    guard: Callable[[Array, PyTree[Any], Any], Array]
    direction: EventDirection = eqx.field(static=True)
    priority: int = eqx.field(static=True)
    terminal: bool = eqx.field(static=True)
    reset: Callable[[Array, PyTree[Any], Any], PyTree[Any]] | None
    hybrid_plan: HybridEventPlan | None
    condition_id: str = eqx.field(static=True)

    def __init__(
        self,
        guard: Callable[[Array, PyTree[Any], Any], Array],
        /,
        *,
        direction: EventDirection = 0,
        priority: int = 0,
        terminal: bool = True,
        reset: Callable[[Array, PyTree[Any], Any], PyTree[Any]] | None = None,
        hybrid_plan: HybridEventPlan | None = None,
        condition_id: str | None = None,
    ) -> None:
        if not callable(guard):
            raise TypeError("DifferentialEventCondition guard must be callable.")
        dir_val = _parse_event_direction(direction)
        prio_val = integer(priority, "priority")
        if not isinstance(terminal, bool):
            raise TypeError("terminal must be a bool.")
        if reset is not None and not callable(reset):
            raise TypeError("reset must be callable or None.")
        if hybrid_plan is not None and not isinstance(hybrid_plan, HybridEventPlan):
            raise TypeError("hybrid_plan must be a HybridEventPlan or None.")
        effective_reset = (
            hybrid_plan.reset if (reset is None and hybrid_plan is not None) else reset
        )
        if condition_id is None:
            resolved_id = canonical_fingerprint(
                {
                    "kind": "differential-event-condition",
                    "guard": _callable_identity(guard),
                    "direction": dir_val,
                    "priority": prio_val,
                    "terminal": terminal,
                    "has_reset": effective_reset is not None,
                    "hybrid_plan": None if hybrid_plan is None else hybrid_plan.plan_id,
                }
            )
        else:
            resolved_id = canonical_identifier(condition_id, "condition_id")

        self.guard = guard
        self.direction = dir_val
        self.priority = prio_val
        self.terminal = terminal
        self.reset = effective_reset
        self.hybrid_plan = hybrid_plan
        self.condition_id = resolved_id

    @classmethod
    def from_guard_plan(
        cls,
        plan: HybridGuardPlan,
        /,
        *,
        reset: Callable[[Array, PyTree[Any], Any], PyTree[Any]] | None = None,
        hybrid_plan: HybridEventPlan | None = None,
    ) -> DifferentialEventCondition:
        """Construct a ``DifferentialEventCondition`` from a ``HybridGuardPlan``."""
        if not isinstance(plan, HybridGuardPlan):
            raise TypeError("plan must be a HybridGuardPlan.")
        if hybrid_plan is not None:
            if not isinstance(hybrid_plan, HybridEventPlan):
                raise TypeError("hybrid_plan must be a HybridEventPlan or None.")
            if hybrid_plan.guard_plan.guard_id != plan.guard_id:
                raise ValueError(
                    "hybrid_plan.guard_plan must match the supplied HybridGuardPlan."
                )
        dir_val = _parse_event_direction(plan.direction)
        return cls(
            plan.guard,
            direction=dir_val,
            priority=plan.priority,
            terminal=plan.terminal,
            reset=reset,
            hybrid_plan=hybrid_plan,
            condition_id=plan.guard_id,
        )


@final
class SteadyStateCondition(StrictModule, NonTrainableState):
    """Boolean terminal event monitoring ``||f(t, y, args)||_{rtol, atol} <= 1``."""

    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    norm: StepNormKind = eqx.field(static=True)
    condition_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        norm: StepNormKind = "rms",
    ) -> None:
        rtol_val = positive_finite_float(rtol, "rtol")
        atol_val = positive_finite_float(atol, "atol")
        norm_val = parse(norm, StepNormKind, "norm")
        self.rtol = rtol_val
        self.atol = atol_val
        self.norm = norm_val
        self.condition_id = canonical_fingerprint(
            {
                "kind": "steady-state-condition",
                "rtol": rtol_val,
                "atol": atol_val,
                "norm": norm_val,
            }
        )

    def check(
        self,
        t: Array,
        y: PyTree[Any],
        args: Any,
        vector_field: Callable[[Array, PyTree[Any], Any], PyTree[Any]],
        /,
    ) -> Array:
        """Return scalar bool indicating whether ``||f(t, y, args)|| <= 1``."""
        if not callable(vector_field):
            raise TypeError("vector_field must be callable.")
        y_tree = validate_inexact_tree(y, name="y")
        dy_tree = validate_inexact_tree(vector_field(t, y_tree, args), name="dy")
        match self.norm:
            case "rms":
                mag = wrms_norm(dy_tree, y_tree, y_tree, self.rtol, self.atol)
            case "max":
                mag = max_norm(dy_tree, y_tree, y_tree, self.rtol, self.atol)
            case _:
                assert_never(self.norm)
        return jnp.isfinite(mag) & (mag <= jnp.asarray(1.0, dtype=mag.dtype))

    def to_event_condition(
        self,
        vector_field: Callable[[Array, PyTree[Any], Any], PyTree[Any]],
        /,
        *,
        priority: int = 0,
        terminal: bool = True,
    ) -> DifferentialEventCondition:
        """Bind ``vector_field`` into an explicit boolean ``DifferentialEventCondition``."""
        if not callable(vector_field):
            raise TypeError("vector_field must be callable.")

        def guard(t: Array, y: PyTree[Any], args: Any) -> Array:
            return self.check(t, y, args, vector_field)

        return DifferentialEventCondition(
            guard,
            direction=1,
            priority=priority,
            terminal=terminal,
            condition_id=self.condition_id,
        )


type EventConditionLeaf = DifferentialEventCondition | SteadyStateCondition


def _is_condition_leaf(node: Any) -> bool:
    return isinstance(node, (DifferentialEventCondition, SteadyStateCondition))


@final
class DifferentialEvent(StrictModule, NonTrainableState):
    """Unified multi-condition event container with native scalar root localization."""

    conditions: PyTree[Any]
    condition_treedef: Any = eqx.field(static=True)
    root_method: AbstractScalarRootMethod
    root_termination: NonlinearTermination
    simultaneous_tolerance: float = eqx.field(static=True)
    grazing_tolerance: float = eqx.field(static=True)
    minimum_event_separation: float = eqx.field(static=True)
    maximum_events: int = eqx.field(static=True)
    event_id: str = eqx.field(static=True)

    def __init__(
        self,
        conditions: PyTree[Any],
        /,
        *,
        root_method: AbstractScalarRootMethod | None = None,
        root_termination: NonlinearTermination | None = None,
        simultaneous_tolerance: float = 1e-10,
        grazing_tolerance: float = 1e-8,
        minimum_event_separation: float = 1e-12,
        maximum_events: int = 1,
    ) -> None:
        leaves, treedef = jax.tree.flatten(conditions, is_leaf=_is_condition_leaf)
        if not leaves:
            raise ValueError("DifferentialEvent requires at least one event condition.")
        for leaf in leaves:
            if not isinstance(leaf, (DifferentialEventCondition, SteadyStateCondition)):
                raise TypeError(
                    "DifferentialEvent leaves must be DifferentialEventCondition or "
                    f"SteadyStateCondition; got {type(leaf).__name__}."
                )
        method = TOMS748() if root_method is None else root_method
        if not isinstance(method, AbstractScalarRootMethod):
            raise TypeError("root_method must be an AbstractScalarRootMethod or None.")
        termination = (
            _default_event_root_termination()
            if root_termination is None
            else root_termination
        )
        if not isinstance(termination, NonlinearTermination):
            raise TypeError("root_termination must be a NonlinearTermination or None.")
        sim_tol = positive_finite_float(simultaneous_tolerance, "simultaneous_tolerance")
        graz_tol = positive_finite_float(grazing_tolerance, "grazing_tolerance")
        min_sep = finite_real_scalar(minimum_event_separation, "minimum_event_separation")
        if min_sep < 0.0:
            raise ValueError("minimum_event_separation must be non-negative.")
        max_ev = positive_integer(maximum_events, "maximum_events")

        self.conditions = conditions
        self.condition_treedef = treedef
        self.root_method = method
        self.root_termination = termination
        self.simultaneous_tolerance = sim_tol
        self.grazing_tolerance = graz_tol
        self.minimum_event_separation = min_sep
        self.maximum_events = max_ev
        self.event_id = canonical_fingerprint(
            {
                "kind": "differential-event",
                "conditions": [leaf.condition_id for leaf in leaves],
                "root_method": method.method_id,
                "absolute_residual": termination.absolute_residual,
                "relative_residual": termination.relative_residual,
                "absolute_step": termination.absolute_step,
                "relative_step": termination.relative_step,
                "maximum_steps": termination.maximum_steps,
                "simultaneous_tolerance": sim_tol,
                "grazing_tolerance": graz_tol,
                "minimum_event_separation": min_sep,
                "maximum_events": max_ev,
            }
        )

    @property
    def flat_conditions(self) -> tuple[EventConditionLeaf, ...]:
        """Flattened conditions in deterministic PyTree leaf order."""
        leaves, _ = jax.tree.flatten(self.conditions, is_leaf=_is_condition_leaf)
        return tuple(leaves)


@final
class EventResolution(StrictModule):
    """Outcome of detecting, localizing, arbitrating, and resetting step events."""

    triggered: Array
    terminal: Array
    event_time: Array
    pre_state: PyTree[Array]
    post_state: PyTree[Array]
    winning_index: Array
    event_mask: PyTree[Array]
    root_failed: Array
    grazing: Array
    simultaneous: Array
    guard_residual: Array
    transversality: Array
    saltation_valid: Array
    determinant_sign: Array
    saltation_logdet: Array
    log_jacobian_valid: Array


@final
class EventRollbackOutcome(StrictModule):
    """Rolled-back save index and truncated dense knot buffers after an event."""

    save_ts_index: Array
    knot_ts: Array | None
    step_t0: Array | None
    step_t1: Array | None
    ys: PyTree[Array] | None
    rewound_count: Array


@final
class _CandidateEvaluation(StrictModule):
    is_continuous: bool = eqx.field(static=True)
    priority: int = eqx.field(static=True)
    terminal: bool = eqx.field(static=True)
    crossed: Array
    suppressed: Array
    root_ok: Array
    grazing: Array
    t_primal: Array
    guard_residual: Array
    residual_cc: Any | None


def _check_directional_crossing(
    g_prev: Array, g_next: Array, direction: EventDirection, /
) -> Array:
    zero = jnp.asarray(0.0, dtype=g_prev.dtype)
    finite = jnp.isfinite(g_prev) & jnp.isfinite(g_next)
    up = (g_prev < zero) & (g_next >= zero)
    down = (g_prev > zero) & (g_next <= zero)
    match direction:
        case 1:
            return finite & up
        case -1:
            return finite & down
        case 0:
            return finite & (up | down)
        case _:
            assert_never(direction)


def _check_boolean_trigger(
    g_prev: Array,
    g_next: Array,
    direction: EventDirection,
    made_jump: Array,
    /,
) -> Array:
    b_prev = jnp.asarray(g_prev, dtype=jnp.bool_)
    b_next = jnp.asarray(g_next, dtype=jnp.bool_)
    match direction:
        case -1:
            return b_prev & (~b_next)
        case 0 | 1:
            # Suppress immediate re-trigger at t_prev right after a jump/reset.
            return jnp.where(made_jump, (~b_prev) & b_next, b_next)
        case _:
            assert_never(direction)


def _is_separated(
    t_cand: Array,
    t_prev: Array,
    made_jump: Array,
    last_event_time: Array | None,
    min_separation: float,
    /,
) -> Array:
    sep = jnp.asarray(min_separation, dtype=jnp.float64)
    after_jump_ok = (~made_jump) | (jnp.abs(t_cand - t_prev) > sep)
    if last_event_time is None:
        return after_jump_ok
    return after_jump_ok & (jnp.abs(t_cand - last_event_time) >= sep)


def _evaluate_boolean_candidate(
    g_prev: Array,
    g_next: Array,
    direction: EventDirection,
    priority: int,
    terminal: bool,
    t_prev: Array,
    t_next: Array,
    made_jump: Array,
    last_event_time: Array | None,
    min_separation: float,
    /,
) -> _CandidateEvaluation:
    triggered = _check_boolean_trigger(g_prev, g_next, direction, made_jump)
    separated = _is_separated(t_next, t_prev, made_jump, last_event_time, min_separation)
    return _CandidateEvaluation(
        is_continuous=False,
        priority=priority,
        terminal=terminal,
        crossed=triggered,
        suppressed=triggered & (~separated),
        root_ok=triggered & separated,
        grazing=jnp.asarray(False, dtype=jnp.bool_),
        t_primal=jax.lax.stop_gradient(t_next),
        guard_residual=jnp.asarray(jnp.nan, dtype=jnp.float64),
        residual_cc=None,
    )


def _evaluate_continuous_candidate(
    cond: DifferentialEventCondition,
    event: DifferentialEvent,
    interp: AbstractLocalInterpolation,
    t_prev: Array,
    t_next: Array,
    y_prev: PyTree[Array],
    y_next: PyTree[Array],
    args: Any,
    made_jump: Array,
    last_event_time: Array | None,
    /,
) -> _CandidateEvaluation:
    g_prev = jnp.asarray(cond.guard(t_prev, y_prev, args))
    g_next = jnp.asarray(cond.guard(t_next, y_next, args))
    if g_prev.shape != () or g_next.shape != ():
        raise ValueError("Event guard must return a scalar.")
    if g_prev.dtype == jnp.bool_ or g_next.dtype == jnp.bool_:
        return _evaluate_boolean_candidate(
            g_prev,
            g_next,
            cond.direction,
            cond.priority,
            cond.terminal,
            t_prev,
            t_next,
            made_jump,
            last_event_time,
            event.minimum_event_separation,
        )
    if jnp.iscomplexobj(g_prev) or jnp.iscomplexobj(g_next):
        raise TypeError("Continuous event guard must return a real floating scalar.")

    crossed = _check_directional_crossing(g_prev, g_next, cond.direction)
    lower = jnp.minimum(t_prev, t_next)
    upper = jnp.maximum(t_prev, t_next)
    nonzero_span = upper > lower
    can_solve = crossed & nonzero_span

    def residual(t_val: Array) -> Array:
        return jnp.asarray(cond.guard(t_val, interp.evaluate(t_val), args)).astype(
            jnp.float64
        )

    residual_cc = eqx.filter_closure_convert(residual, t_next)
    residual_primal = _stop_gradient_inexact(residual_cc)
    lo_s = jax.lax.stop_gradient(lower)
    hi_s = jax.lax.stop_gradient(upper)
    safe_lo = jnp.where(can_solve, lo_s, jnp.asarray(0.0, dtype=jnp.float64))
    safe_hi = jnp.where(can_solve, hi_s, jnp.asarray(1.0, dtype=jnp.float64))

    def run_root(_: None) -> tuple[Array, Array]:
        problem = ScalarRootProblem(
            lambda t_val, _a: residual_primal(t_val),
            bracket=(safe_lo, safe_hi),
            problem_id=f"event-root:{cond.condition_id}",
        )
        res = scalar_root(
            problem,
            method=event.root_method,
            termination=event.root_termination,
        )
        return res.root.astype(jnp.float64), res.successful

    def skip_root(_: None) -> tuple[Array, Array]:
        return jax.lax.stop_gradient(t_next), jnp.asarray(False, dtype=jnp.bool_)

    def run_root_masked(_: None) -> tuple[Array, Array]:
        r_t, r_ok = run_root(None)
        s_t, s_ok = skip_root(None)
        return jnp.where(can_solve, r_t, s_t), jnp.where(can_solve, r_ok, s_ok)

    t_primal, root_ok = jax.lax.cond(
        unvmap_any(can_solve), run_root_masked, skip_root, None
    )
    separated = _is_separated(
        t_primal, t_prev, made_jump, last_event_time, event.minimum_event_separation
    )
    suppressed = crossed & (~separated)
    guard_value, slope = jax.jvp(residual_primal, (t_primal,), (jnp.ones_like(t_primal),))
    grazing = (
        can_solve
        & root_ok
        & (~suppressed)
        & (
            (~jnp.isfinite(slope))
            | (jnp.abs(slope) <= jnp.asarray(event.grazing_tolerance, dtype=jnp.float64))
        )
    )
    return _CandidateEvaluation(
        is_continuous=True,
        priority=cond.priority,
        terminal=cond.terminal,
        crossed=crossed,
        suppressed=suppressed,
        root_ok=root_ok,
        grazing=grazing,
        t_primal=t_primal,
        guard_residual=jnp.abs(guard_value),
        residual_cc=residual_cc,
    )


def _arbitrate_candidates(
    candidates: tuple[_CandidateEvaluation, ...],
    t_prev: Array,
    direction: Array,
    sim_tol: float,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Select earliest event with priority/index tie-breaking within ``sim_tol``."""
    sim_tol_arr = jnp.asarray(sim_tol, dtype=jnp.float64)
    inf = jnp.asarray(jnp.inf, dtype=jnp.float64)
    eligibles = tuple(c.crossed & (~c.suppressed) & c.root_ok for c in candidates)
    elapsed_list = tuple(
        jnp.where(elig, direction * (c.t_primal - t_prev), inf)
        for c, elig in zip(candidates, eligibles, strict=True)
    )

    min_elapsed = elapsed_list[0]
    for el in elapsed_list[1:]:
        min_elapsed = jnp.minimum(min_elapsed, el)

    winner_exists = jnp.asarray(False, dtype=jnp.bool_)
    winning_idx = jnp.int32(-1)
    winner_priority = jnp.asarray(np.iinfo(np.int32).min, dtype=jnp.int32)
    winner_terminal = jnp.asarray(False, dtype=jnp.bool_)
    winner_grazing = jnp.asarray(False, dtype=jnp.bool_)
    window_count = jnp.int32(0)
    any_root_failed = jnp.asarray(False, dtype=jnp.bool_)

    for idx, (cand, elig, el) in enumerate(
        zip(candidates, eligibles, elapsed_list, strict=True)
    ):
        any_root_failed = any_root_failed | (
            cand.crossed & (~cand.suppressed) & (~cand.root_ok)
        )
        in_window = elig & (el <= min_elapsed + sim_tol_arr)
        window_count = window_count + in_window.astype(jnp.int32)
        higher_prio = jnp.int32(cand.priority) > winner_priority
        choose = in_window & ((~winner_exists) | higher_prio)
        winner_exists = winner_exists | in_window
        winning_idx = jnp.where(choose, jnp.int32(idx), winning_idx)
        winner_priority = jnp.where(choose, jnp.int32(cand.priority), winner_priority)
        winner_terminal = jnp.where(
            choose, jnp.asarray(cand.terminal, dtype=jnp.bool_), winner_terminal
        )
        winner_grazing = jnp.where(choose, cand.grazing, winner_grazing)

    simultaneous = window_count > jnp.int32(1)
    return (
        winner_exists,
        winning_idx,
        winner_terminal,
        winner_grazing,
        simultaneous,
        any_root_failed,
    )


def _differentiated_event_time(
    candidates: tuple[_CandidateEvaluation, ...],
    triggered: Array,
    winning_idx: Array,
    t_next: Array,
    grazing_tolerance: float,
    /,
) -> Array:
    """Attach exact IFT ``dt*/dp = -(dg/dp)/(dg/dt)`` to the winning event root."""
    graz_tol = jnp.asarray(grazing_tolerance, dtype=jnp.float64)
    event_time = t_next

    for idx, cand in enumerate(candidates):
        is_winner = triggered & (winning_idx == jnp.int32(idx))
        if not cand.is_continuous or cand.residual_cc is None:
            event_time = jnp.where(is_winner, t_next, event_time)
            continue

        def _attach_one(
            res_fn: Any = cand.residual_cc,
            t_p: Array = cand.t_primal,
            r_ok: Array = cand.root_ok,
            win_flag: Array = is_winner,
        ) -> Array:
            def primal_solve(_f: Any, init: Any) -> Any:
                return init

            def tangent_solve(linearized: Callable[[Any], Any], rhs: Any) -> Array:
                rhs_arr = jnp.asarray(rhs, dtype=jnp.float64)
                slope = jnp.asarray(linearized(jnp.ones_like(rhs_arr)), dtype=jnp.float64)
                valid = (
                    win_flag & r_ok & jnp.isfinite(slope) & (jnp.abs(slope) > graz_tol)
                )
                # Inactive branches return 0 / 1 (finite 0) so reverse-mode never forms 0 * NaN.
                safe_slope = jnp.where(
                    win_flag,
                    jnp.where(valid, slope, jnp.asarray(jnp.nan, dtype=jnp.float64)),
                    jnp.ones_like(slope),
                )
                scale = jnp.where(win_flag, jnp.ones_like(slope), jnp.zeros_like(slope))
                return scale * (rhs_arr / safe_slope)

            return jnp.asarray(
                custom_root(res_fn, t_p, primal_solve, tangent_solve, has_aux=False),
                dtype=jnp.float64,
            )

        t_diff = _attach_one()
        event_time = jnp.where(is_winner, t_diff, event_time)

    return event_time


def _apply_event_reset(
    reset: Callable[[Array, PyTree[Any], Any], PyTree[Any]],
    is_winner: Array,
    time: Array,
    pre_state: PyTree[Array],
    post_state: PyTree[Array],
    args: Any,
    /,
) -> PyTree[Array]:
    def apply() -> PyTree[Array]:
        reset_state = validate_inexact_tree(
            reset(time, pre_state, args), name="post_state"
        )
        return tree_where(is_winner, reset_state, post_state)

    return jax.lax.cond(unvmap_any(is_winner), apply, lambda: post_state)


def _event_mask(
    event: DifferentialEvent, triggered: Array, winning_idx: Array, /
) -> PyTree[Array]:
    return jax.tree.unflatten(
        event.condition_treedef,
        [
            triggered & (winning_idx == jnp.int32(idx))
            for idx in range(len(event.flat_conditions))
        ],
    )


def _resolve_initial_events(
    event: DifferentialEvent,
    time: Array,
    state: PyTree[Array],
    args: Any,
    vector_field: Callable[[Array, PyTree[Any], Any], PyTree[Any]],
    /,
) -> EventResolution:
    """Check terminal predicates before any step; edge-only guards need a bracket."""
    guard_time = _scalar_clock_f64(time, "time")
    false = jnp.asarray(False, dtype=jnp.bool_)
    count = jnp.int32(0)
    winning_idx = jnp.int32(-1)
    winning_priority = jnp.int32(np.iinfo(np.int32).min)
    resets: list[tuple[int, Callable[[Array, PyTree[Any], Any], PyTree[Any]]]] = []
    for idx, cond in enumerate(event.flat_conditions):
        if isinstance(cond, SteadyStateCondition):
            active = cond.check(guard_time, state, args, vector_field)
            priority = 0
        else:
            if not cond.terminal or cond.direction == -1:
                continue
            value = jnp.asarray(cond.guard(guard_time, state, args))
            if value.shape != ():
                raise ValueError("Event guard must return a scalar.")
            if value.dtype != jnp.bool_:
                continue
            active = value
            priority = cond.priority
            if cond.reset is not None:
                resets.append((idx, cond.reset))
        priority_arr = jnp.int32(priority)
        choose = active & ((count == jnp.int32(0)) | (priority_arr > winning_priority))
        winning_idx = jnp.where(choose, jnp.int32(idx), winning_idx)
        winning_priority = jnp.where(choose, priority_arr, winning_priority)
        count = count + active.astype(jnp.int32)

    triggered = count > jnp.int32(0)
    post_state = state
    for idx, reset in resets:
        post_state = _apply_event_reset(
            reset, winning_idx == jnp.int32(idx), guard_time, state, post_state, args
        )
    unavailable = jnp.asarray(jnp.nan, dtype=jnp.float64)
    return EventResolution(
        triggered=triggered,
        terminal=triggered,
        event_time=time,
        pre_state=state,
        post_state=post_state,
        winning_index=winning_idx,
        event_mask=_event_mask(event, triggered, winning_idx),
        root_failed=false,
        grazing=false,
        simultaneous=count > jnp.int32(1),
        guard_residual=unavailable,
        transversality=unavailable,
        saltation_valid=false,
        determinant_sign=unavailable,
        saltation_logdet=unavailable,
        log_jacobian_valid=false,
    )


@final
class _EventTapeDiagnostics(StrictModule):
    guard_residual: Array
    transversality: Array
    saltation_valid: Array
    determinant_sign: Array
    saltation_logdet: Array
    log_jacobian_valid: Array


def _apply_winner_reset_and_saltation(
    flat_conditions: tuple[EventConditionLeaf, ...],
    candidates: tuple[_CandidateEvaluation, ...],
    triggered: Array,
    winning_idx: Array,
    event_time: Array,
    pre_state: PyTree[Array],
    args: Any,
    simultaneous: Array,
    /,
) -> tuple[PyTree[Array], _EventTapeDiagnostics, Array]:
    """Apply the winning reset and qualify only diagnostics for that root."""
    unavailable = jnp.asarray(jnp.nan, dtype=jnp.float64)
    false = jnp.asarray(False, dtype=jnp.bool_)
    guard_residual = unavailable
    physical = (unavailable, false, unavailable, unavailable, false)
    post_state = pre_state
    sim_out = simultaneous
    for idx, (cond, candidate) in enumerate(
        zip(flat_conditions, candidates, strict=True)
    ):
        if isinstance(cond, SteadyStateCondition):
            continue
        is_winner = triggered & (winning_idx == jnp.int32(idx))
        if cond.reset is not None:
            post_state = _apply_event_reset(
                cond.reset, is_winner, event_time, pre_state, post_state, args
            )
        if not candidate.is_continuous:
            continue
        guard_residual = jnp.where(is_winner, candidate.guard_residual, guard_residual)
        plan = cond.hybrid_plan
        if plan is None or not eqx.is_array(pre_state):
            continue
        sim_out = sim_out | (
            is_winner & _simultaneous_event(plan, event_time, pre_state, args)
        )
        # The declared physical fields qualify only the plan's own guard and reset.
        if (
            not plan.dense_diagnostics
            or cond.guard is not plan.guard_plan.guard
            or cond.reset is not plan.reset
            or pre_state.ndim != 1
            or jnp.iscomplexobj(pre_state)
        ):
            continue
        root_ok = (
            (~sim_out)
            & (~candidate.grazing)
            & (candidate.guard_residual <= plan.event_tolerance)
            & jnp.all(jnp.isfinite(pre_state))
            & jnp.all(jnp.isfinite(post_state))
        )

        def compute() -> tuple[Array, Array, Array, Array, Array]:
            salt = _saltation_at_root(
                plan, event_time, pre_state, jnp.asarray(post_state), args, root_ok
            )
            computed = (
                salt.transversality.astype(jnp.float64),
                salt.successful,
                jnp.where(salt.successful, salt.determinant_sign, unavailable).astype(
                    jnp.float64
                ),
                jnp.where(
                    salt.log_jacobian_valid, salt.log_abs_determinant, unavailable
                ).astype(jnp.float64),
                salt.log_jacobian_valid,
            )
            return jax.tree.map(
                lambda new, old: jnp.where(is_winner, new, old), computed, physical
            )

        physical = jax.lax.cond(unvmap_any(is_winner), compute, lambda: physical)

    return post_state, _EventTapeDiagnostics(guard_residual, *physical), sim_out


def detect_and_resolve_events(
    event: DifferentialEvent,
    interp: AbstractLocalInterpolation,
    t_prev: ArrayLike,
    t_next: ArrayLike,
    y_prev: PyTree[Any],
    y_next: PyTree[Any],
    args: Any,
    /,
    *,
    made_jump: ArrayLike = False,
    last_event_time: ArrayLike | None = None,
    vector_field: Callable[[Array, PyTree[Any], Any], PyTree[Any]] | None = None,
) -> EventResolution:
    """Detect, polish via TOMS748 + IFT, arbitrate, and reset step events."""
    if not isinstance(event, DifferentialEvent):
        raise TypeError("event must be a DifferentialEvent.")
    if not isinstance(interp, AbstractLocalInterpolation):
        raise TypeError("interp must be an AbstractLocalInterpolation.")
    t_prev_f64 = _scalar_clock_f64(t_prev, "t_prev")
    t_next_f64 = _scalar_clock_f64(t_next, "t_next")
    y_prev_tree = validate_inexact_tree(y_prev, name="y_prev")
    y_next_tree = validate_inexact_tree(y_next, name="y_next")
    jump_flag = jnp.asarray(made_jump, dtype=jnp.bool_)
    last_t = (
        None
        if last_event_time is None
        else _scalar_clock_f64(last_event_time, "last_event_time")
    )

    flat_conds = event.flat_conditions
    candidates: list[_CandidateEvaluation] = []
    for cond in flat_conds:
        if isinstance(cond, SteadyStateCondition):
            if vector_field is None:
                raise ValueError(
                    "SteadyStateCondition requires vector_field in detect_and_resolve_events."
                )
            candidates.append(
                _evaluate_boolean_candidate(
                    cond.check(t_prev_f64, y_prev_tree, args, vector_field),
                    cond.check(t_next_f64, y_next_tree, args, vector_field),
                    1,
                    0,
                    True,
                    t_prev_f64,
                    t_next_f64,
                    jump_flag,
                    last_t,
                    event.minimum_event_separation,
                )
            )
        else:
            candidates.append(
                _evaluate_continuous_candidate(
                    cond,
                    event,
                    interp,
                    t_prev_f64,
                    t_next_f64,
                    y_prev_tree,
                    y_next_tree,
                    args,
                    jump_flag,
                    last_t,
                )
            )

    direction = jnp.where(
        t_next_f64 >= t_prev_f64,
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(-1.0, dtype=jnp.float64),
    )
    cand_tuple = tuple(candidates)
    (
        triggered,
        winning_idx,
        terminal,
        grazing,
        simultaneous,
        root_failed,
    ) = _arbitrate_candidates(
        cand_tuple, t_prev_f64, direction, event.simultaneous_tolerance
    )
    event_time = _differentiated_event_time(
        cand_tuple, triggered, winning_idx, t_next_f64, event.grazing_tolerance
    )
    pre_state = tree_where(triggered, interp.evaluate(event_time), y_next_tree)
    post_state, diagnostics, simultaneous = _apply_winner_reset_and_saltation(
        flat_conds,
        cand_tuple,
        triggered,
        winning_idx,
        event_time,
        pre_state,
        args,
        simultaneous,
    )
    return EventResolution(
        triggered=triggered,
        terminal=terminal,
        event_time=event_time,
        pre_state=pre_state,
        post_state=post_state,
        winning_index=winning_idx,
        event_mask=_event_mask(event, triggered, winning_idx),
        root_failed=root_failed,
        grazing=grazing,
        simultaneous=simultaneous,
        guard_residual=diagnostics.guard_residual,
        transversality=diagnostics.transversality,
        saltation_valid=diagnostics.saltation_valid,
        determinant_sign=diagnostics.determinant_sign,
        saltation_logdet=diagnostics.saltation_logdet,
        log_jacobian_valid=diagnostics.log_jacobian_valid,
    )


def rollback_saves_and_dense(
    *,
    event_time: ArrayLike,
    t_prev: ArrayLike,
    t_next: ArrayLike,
    triggered: ArrayLike = True,
    save_ts: ArrayLike | None = None,
    save_ts_index: ArrayLike | None = None,
    ys: PyTree[Any] | None = None,
    knot_ts: ArrayLike | None = None,
    step_t0: ArrayLike | None = None,
    step_t1: ArrayLike | None = None,
    dense_index: ArrayLike | None = None,
) -> EventRollbackOutcome:
    """Rewind saved points in ``(t*, t_next]`` and truncate dense knot endpoint to ``t*``.

    Preserves the underlying polynomial domain ``(step_t0, step_t1)`` untouched so
    ``NativeDenseInterpolation`` evaluates the truncated event segment accurately.
    """
    t_star = _scalar_clock_f64(event_time, "event_time")
    t_prev_f64 = _scalar_clock_f64(t_prev, "t_prev")
    t_next_f64 = _scalar_clock_f64(t_next, "t_next")
    trig = jnp.asarray(triggered, dtype=jnp.bool_)
    direction = jnp.where(
        t_next_f64 >= t_prev_f64,
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(-1.0, dtype=jnp.float64),
    )

    out_save_index = (
        jnp.int32(0)
        if save_ts_index is None
        else jnp.asarray(save_ts_index, dtype=jnp.int32)
    )
    rewound = jnp.int32(0)
    out_ys: PyTree[Array] | None = (
        None if ys is None else validate_inexact_tree(ys, name="ys")
    )

    if save_ts is not None:
        ts_arr = jnp.asarray(save_ts)
        if ts_arr.ndim != 1:
            raise ValueError("save_ts must be a 1D array.")
        idx_grid = jnp.arange(ts_arr.shape[0], dtype=jnp.int32)
        signed_ts = direction * ts_arr.astype(jnp.float64)
        signed_star = direction * t_star
        keep_mask = (idx_grid < out_save_index) & (signed_ts <= signed_star)
        rolled_index = jnp.sum(keep_mask.astype(jnp.int32))
        new_save_index = jnp.where(trig, rolled_index, out_save_index)
        rewound = jnp.where(
            trig, jnp.maximum(out_save_index - rolled_index, jnp.int32(0)), jnp.int32(0)
        )
        if out_ys is not None:
            clear_mask = trig & (idx_grid >= new_save_index) & (idx_grid < out_save_index)

            def _clear_leaf(leaf: Array) -> Array:
                mask = clear_mask.reshape((ts_arr.shape[0],) + (1,) * (leaf.ndim - 1))
                nan_val = jnp.asarray(jnp.nan, dtype=leaf.dtype)
                return jnp.where(mask, nan_val, leaf)

            out_ys = jax.tree.map(_clear_leaf, out_ys)
        out_save_index = new_save_index

    out_knots: Array | None = None if knot_ts is None else jnp.asarray(knot_ts)
    out_t0: Array | None = None if step_t0 is None else jnp.asarray(step_t0)
    out_t1: Array | None = None if step_t1 is None else jnp.asarray(step_t1)
    if out_knots is not None:
        if dense_index is None:
            raise ValueError("dense_index is required when knot_ts is provided.")
        d_idx = jnp.asarray(dense_index, dtype=jnp.int32)
        valid_slot = (
            trig & (d_idx >= jnp.int32(1)) & (d_idx < jnp.int32(out_knots.shape[0]))
        )
        safe_slot = jnp.clip(d_idx, jnp.int32(0), jnp.int32(out_knots.shape[0] - 1))
        truncated_val = jnp.where(
            valid_slot, t_star.astype(out_knots.dtype), out_knots[safe_slot]
        )
        out_knots = out_knots.at[safe_slot].set(truncated_val)

    return EventRollbackOutcome(
        save_ts_index=out_save_index,
        knot_ts=out_knots,
        step_t0=out_t0,
        step_t1=out_t1,
        ys=out_ys,
        rewound_count=rewound,
    )


__all__ = [
    "DifferentialEvent",
    "DifferentialEventCondition",
    "EventDirection",
    "EventResolution",
    "EventRollbackOutcome",
    "SteadyStateCondition",
    "detect_and_resolve_events",
    "rollback_saves_and_dense",
]
