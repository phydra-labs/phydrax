#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unified native differentiation policies and execution loops for temporal solvers.

Provides five canonical, pure-JAX temporal adjoint policies with deterministic
identities, static differentiation evidence/contracts, and full compiler
admission:

* :class:`OnlineBinomialAdjoint` — bounded and unbounded two-phase online
  binomial checkpointing via :func:`run_online_binomial_loop`.
* :class:`FrozenScheduleReplayAdjoint` — one-pass adaptive primal recording
  paired with checkpointed accepted-step replay via
  :func:`run_frozen_schedule_replay` (forward, reverse, linearization, and
  higher-order AD; subsumes legacy direct replay).
* :class:`ForwardModeAdjoint` — normalized forward-mode differentiation through
  bounded or unbounded loops via :func:`run_forward_mode_loop`.
* :class:`BacksolveAdjoint` — continuous reverse-time augmented ODE adjoint
  with unified multi-``SubSaveAt`` reverse scanning via
  :func:`run_backsolve_adjoint` and :func:`backsolve_augmented_rhs`.
* :class:`ImplicitAdjoint` — steady-state implicit function theorem
  differentiation via :func:`run_implicit_steady_state`.
"""

from __future__ import annotations

import abc
import functools
import math
from collections.abc import Callable
from typing import Any, assert_never, final

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax.typing import parse, PyTree

from .._custom_root import custom_root
from .._fingerprint import canonical_fingerprint
from .._numerics._checkpointed_scan import (
    checkpointed_scan,
    CheckpointedScanMode,
    PreparedReplaySchedule,
)
from .._numerics._online_checkpoint import (
    CheckpointBudgetStrategy,
    online_checkpointed_buffered_loop,
    resolve_checkpoint_count,
    unvmap_any,
    write_once,
)
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._tree_math import tree_where, validate_inexact_tree
from .._validation import nonnegative_integer, positive_integer
from ..linalg import (
    AbstractVectorSpace,
    ArraySpace,
    FunctionLinearOperator,
    LinearSolvePolicy,
    LinearSystem,
    solve as linalg_solve,
)
from ._temporal_controllers import AbstractDifferentialStepController
from ._temporal_method import (
    configuration_id,
    TemporalCheckpointing,
    TemporalDecisionSemantics,
    TemporalDifferentiationEvidence,
    TemporalEventSemantics,
    TemporalStochasticSemantics,
)


_INT32_MAX: int = np.iinfo(np.int32).max


# ---------------------------------------------------------------------------
# Shared validation, tree, and evidence helpers
# ---------------------------------------------------------------------------


def _normalize_array_leaf(leaf: Any, /) -> Any:
    if isinstance(leaf, (float, complex, np.ndarray, np.generic, jax_core.Tracer)):
        return jnp.asarray(leaf)
    return leaf


def _normalize_tree(tree: Any, /) -> Any:
    return jax.tree.map(_normalize_array_leaf, tree)


def _stop_gradient_tree[T](tree: T, /) -> T:
    return jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_array(leaf) else leaf,
        tree,
    )


def _validate_bool_flag(value: object, name: str, /) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool.")
    return value


def _validate_optional_positive_bound(value: int | None, name: str, /) -> int | None:
    if value is None:
        return None
    bound = positive_integer(value, name)
    if bound > _INT32_MAX:
        raise ValueError(f"{name} must not exceed {_INT32_MAX}, got {bound}.")
    return bound


def _validate_optional_nonnegative_bound(value: int | None, name: str, /) -> int | None:
    if value is None:
        return None
    bound = nonnegative_integer(value, name)
    if bound > _INT32_MAX:
        raise ValueError(f"{name} must not exceed {_INT32_MAX}, got {bound}.")
    return bound


def _validate_scalar_bool(value: Any, label: str, /) -> Array:
    array = jnp.asarray(value)
    if array.ndim != 0 or array.dtype != jnp.dtype(jnp.bool_):
        raise ValueError(
            f"{label} must be a scalar boolean array, "
            f"got shape {array.shape} and dtype {array.dtype}."
        )
    return array


def _validate_real_scalar(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if jnp.iscomplexobj(array):
        raise TypeError(f"{name} must be real-valued.")
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(jnp.float64)
    return array


def _validate_dt0(dt0: ArrayLike | None, /) -> tuple[Array | None, Any]:
    if dt0 is None:
        return None, None
    arr = _validate_real_scalar(dt0, "dt0")
    if isinstance(arr, jax_core.Tracer):
        return arr, {"traced": True, "dtype": str(arr.dtype)}
    host_val = float(np.asarray(arr, dtype=np.float64))
    if not math.isfinite(host_val) or host_val == 0.0:
        raise ValueError("dt0 must be finite and nonzero.")
    return arr, {"value": host_val, "dtype": str(arr.dtype)}


def _validate_evidence_flags(
    adaptive: bool,
    has_event: bool,
    event_aware: bool,
    stochastic: bool,
    maximum_steps: int | None,
    /,
) -> tuple[
    TemporalDecisionSemantics,
    TemporalEventSemantics,
    TemporalStochasticSemantics,
    int | None,
]:
    adaptive_ = _validate_bool_flag(adaptive, "adaptive")
    has_event_ = _validate_bool_flag(has_event, "has_event")
    event_aware_ = _validate_bool_flag(event_aware, "event_aware")
    stochastic_ = _validate_bool_flag(stochastic, "stochastic")
    max_steps = _validate_optional_positive_bound(maximum_steps, "maximum_steps")
    decision: TemporalDecisionSemantics = (
        "frozen-adaptive-schedule" if adaptive_ else "fixed-grid"
    )
    event_sem: TemporalEventSemantics = (
        ("implicit-event-replay" if event_aware_ else "backend-branchwise-unqualified")
        if has_event_
        else "none"
    )
    stoch_sem: TemporalStochasticSemantics = (
        "fixed-realization-pathwise" if stochastic_ else "deterministic"
    )
    return decision, event_sem, stoch_sem, max_steps


def _require_matching_dynamic(expected: Any, actual: Any, label: str, /) -> None:
    expected_leaves, expected_def = jax.tree_util.tree_flatten(expected)
    actual_leaves, actual_def = jax.tree_util.tree_flatten(actual)
    if expected_def != actual_def or any(
        left.shape != right.shape or left.dtype != right.dtype
        for left, right in zip(expected_leaves, actual_leaves, strict=True)
    ):
        raise TypeError(
            f"Loop body must preserve the PyTree structure, shapes, and dtypes of {label}."
        )


def _require_matching_static(expected: Any, actual: Any, label: str, /) -> None:
    if expected != actual:
        raise TypeError(f"Loop body must preserve the static metadata of {label}.")


def _block_checkpoint_count(maximum_steps: int, block_size: int | None, /) -> int:
    raw = math.isqrt(maximum_steps) if block_size is None else block_size
    resolved = min(maximum_steps, max(1, raw))
    return (maximum_steps // resolved) + (maximum_steps % resolved)


def _real_inner_product(left: PyTree[Array], right: PyTree[Array], /) -> Array:
    left_leaves = jax.tree.leaves(left)
    right_leaves = jax.tree.leaves(right)
    if not left_leaves:
        return jnp.asarray(0.0, dtype=jnp.float64)
    real_dtypes = tuple(np.empty((), dtype=a.dtype).real.dtype for a in left_leaves)
    acc_dtype = jnp.result_type(*real_dtypes)
    total = jnp.asarray(0.0, dtype=acc_dtype)
    for l_leaf, r_leaf in zip(left_leaves, right_leaves, strict=True):
        if jnp.iscomplexobj(l_leaf) or jnp.iscomplexobj(r_leaf):
            # JAX VJP cotangents use the unconjugated pairing Re(ct * dz).
            term = jnp.sum(
                l_leaf.real.astype(acc_dtype) * r_leaf.real.astype(acc_dtype)
                - l_leaf.imag.astype(acc_dtype) * r_leaf.imag.astype(acc_dtype)
            )
        else:
            term = jnp.sum(l_leaf.astype(acc_dtype) * r_leaf.astype(acc_dtype))
        total = total + term
    return total


def _expand_leading_mask(mask: Array, target_ndim: int, /) -> Array:
    if target_ndim <= 1:
        return mask
    return jnp.reshape(mask, (mask.shape[0],) + (1,) * (target_ndim - 1))


# ---------------------------------------------------------------------------
# Public & private data containers
# ---------------------------------------------------------------------------


@final
class _StaticCarry(StrictModule):
    """Zero-leaf static PyTree carrier for trace-time metadata in VJP residuals."""

    value: Any = eqx.field(static=True)


@final
class AdaptiveStepOutcome(StrictModule):
    """One adaptive trial result: next carry and schedule-recording metadata."""

    carry: Any
    t0: Array
    t1: Array
    accepted: Array
    made_jump: Array


@final
class FrozenStepSchedule(StrictModule, NonTrainableState):
    """Stopped-gradient accepted-step schedule recorded during an adaptive primal solve."""

    accepted_t0: Array
    accepted_t1: Array
    accepted_active: Array
    made_jump: Array
    num_accepted: Array


@final
class BacksolveSaveRecord(StrictModule):
    """One SubSaveAt record of saved times, states, and optional validity mask."""

    ts: Array
    ys: PyTree[Array]
    valid: Array | None = None


@final
class _BacksolvePrimalOutput(StrictModule):
    """Differentiated save records alongside nondifferentiated primal evidence."""

    records: dict[str, BacksolveSaveRecord]
    aux: Any


@final
class SteadyStatePrimalResult(StrictModule):
    """Primal equilibrium output returned by a steady-state temporal solve."""

    y_star: PyTree[Array]
    t_star: Array
    aux: Any = None


# ---------------------------------------------------------------------------
# Adjoint policy hierarchy
# ---------------------------------------------------------------------------


class AbstractTemporalAdjoint(StrictModule, NonTrainableState):
    """Canonical base class for native temporal differentiation policies."""

    adjoint_id: eqx.AbstractVar[str]

    @abc.abstractmethod
    def differentiation_evidence(
        self,
        /,
        *,
        adaptive: bool,
        has_event: bool,
        event_aware: bool = False,
        stochastic: bool = False,
        maximum_steps: int | None = None,
    ) -> TemporalDifferentiationEvidence:
        """Return static differentiation evidence and contract for one solve."""
        raise NotImplementedError


@final
class OnlineBinomialAdjoint(AbstractTemporalAdjoint):
    """Two-phase online binomial checkpointing supporting bounded and unbounded loops."""

    checkpoints: int | None = eqx.field(static=True)
    budget_strategy: CheckpointBudgetStrategy = eqx.field(static=True)
    adjoint_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        checkpoints: int | None = None,
        budget_strategy: CheckpointBudgetStrategy = "sqrt",
    ) -> None:
        slots = _validate_optional_positive_bound(checkpoints, "checkpoints")
        strategy = parse(budget_strategy, CheckpointBudgetStrategy, "budget_strategy")
        self.checkpoints = slots
        self.budget_strategy = strategy
        self.adjoint_id = canonical_fingerprint(
            {
                "kind": "temporal-adjoint:online-binomial",
                "checkpoints": slots,
                "budget_strategy": strategy,
            }
        )

    def resolve_checkpoints(self, maximum_steps: int | None, /) -> int | None:
        """Resolve the checkpoint slot count for ``maximum_steps``."""
        return resolve_checkpoint_count(
            maximum_steps,
            self.checkpoints,
            budget_strategy=self.budget_strategy,
        )

    def differentiation_evidence(
        self,
        /,
        *,
        adaptive: bool,
        has_event: bool,
        event_aware: bool = False,
        stochastic: bool = False,
        maximum_steps: int | None = None,
    ) -> TemporalDifferentiationEvidence:
        decision, event_sem, stoch_sem, max_steps = _validate_evidence_flags(
            adaptive, has_event, event_aware, stochastic, maximum_steps
        )
        count = resolve_checkpoint_count(
            max_steps, self.checkpoints, budget_strategy=self.budget_strategy
        )
        return TemporalDifferentiationEvidence(
            form="discretize-then-optimize",
            orientations=("reverse",),
            checkpointing="online-binomial",
            checkpoint_count=count,
            decision_semantics=decision,
            event_semantics=event_sem,
            stochastic_semantics=stoch_sem,
            implementation_id=self.adjoint_id,
            verified=count is not None,
        )


def _validate_replay_options(
    replay_mode: CheckpointedScanMode,
    block_size: int | None,
    schedule: PreparedReplaySchedule | None,
    /,
) -> tuple[CheckpointedScanMode, int | None, PreparedReplaySchedule | None]:
    mode = parse(replay_mode, CheckpointedScanMode, "replay_mode")
    size = _validate_optional_positive_bound(block_size, "block_size")
    match mode:
        case "block":
            if schedule is not None:
                raise ValueError("Block replay does not accept a prepared schedule.")
        case "scheduled":
            if size is not None:
                raise ValueError("Scheduled replay does not accept block_size.")
            if not isinstance(schedule, PreparedReplaySchedule):
                raise TypeError("Scheduled replay requires a PreparedReplaySchedule.")
        case "full" | "step":
            if size is not None or schedule is not None:
                raise ValueError(
                    "Full/step replay accepts neither block_size nor schedule."
                )
        case unreachable:
            assert_never(unreachable)
    return mode, size, schedule


@final
class FrozenScheduleReplayAdjoint(AbstractTemporalAdjoint):
    """Frozen accepted-step replay adjoint supporting JVP, VJP, and higher-order AD."""

    replay_mode: CheckpointedScanMode = eqx.field(static=True)
    block_size: int | None = eqx.field(static=True)
    schedule: PreparedReplaySchedule | None
    adjoint_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        replay_mode: CheckpointedScanMode = "block",
        block_size: int | None = None,
        schedule: PreparedReplaySchedule | None = None,
    ) -> None:
        mode, size, validated_schedule = _validate_replay_options(
            replay_mode, block_size, schedule
        )
        self.replay_mode = mode
        self.block_size = size
        self.schedule = validated_schedule
        self.adjoint_id = canonical_fingerprint(
            {
                "kind": "temporal-adjoint:frozen-schedule-replay",
                "replay_mode": mode,
                "block_size": size,
                "schedule": (
                    None if validated_schedule is None else validated_schedule.schedule_id
                ),
            }
        )

    def resolve_block_size(self, maximum_steps: int, /) -> int | None:
        """Resolve the concrete block size for ``maximum_steps`` in block mode."""
        steps = positive_integer(maximum_steps, "maximum_steps")
        if self.replay_mode != "block":
            return None
        raw = math.isqrt(steps) if self.block_size is None else self.block_size
        return min(steps, max(1, raw))

    def differentiation_evidence(
        self,
        /,
        *,
        adaptive: bool,
        has_event: bool,
        event_aware: bool = False,
        stochastic: bool = False,
        maximum_steps: int | None = None,
    ) -> TemporalDifferentiationEvidence:
        decision, event_sem, stoch_sem, max_steps = _validate_evidence_flags(
            adaptive, has_event, event_aware, stochastic, maximum_steps
        )
        checkpointing: TemporalCheckpointing
        checkpoint_count: int | None
        verified: bool
        match self.replay_mode:
            case "full":
                checkpointing = "full-replay"
                checkpoint_count = None
                verified = max_steps is not None
            case "step":
                checkpointing = "bounded-rematerialization"
                checkpoint_count = max_steps
                verified = max_steps is not None
            case "block":
                checkpointing = "chunked-replay"
                checkpoint_count = (
                    None
                    if max_steps is None
                    else _block_checkpoint_count(max_steps, self.block_size)
                )
                verified = max_steps is not None
            case "scheduled":
                if self.schedule is None:
                    raise ValueError(
                        "Scheduled replay adjoint is missing its prepared schedule."
                    )
                checkpointing = "bounded-rematerialization"
                checkpoint_count = self.schedule.checkpoint_slots
                verified = max_steps is not None and max_steps == self.schedule.step_count
            case unreachable:
                assert_never(unreachable)
        return TemporalDifferentiationEvidence(
            form="discretize-then-optimize",
            orientations=("forward", "reverse"),
            checkpointing=checkpointing,
            checkpoint_count=checkpoint_count,
            decision_semantics=decision,
            event_semantics=event_sem,
            stochastic_semantics=stoch_sem,
            implementation_id=self.adjoint_id,
            verified=verified,
        )


@final
class ForwardModeAdjoint(AbstractTemporalAdjoint):
    """Forward-mode differentiation directly through bounded or unbounded loops."""

    adjoint_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.adjoint_id = canonical_fingerprint({"kind": "temporal-adjoint:forward-mode"})

    def differentiation_evidence(
        self,
        /,
        *,
        adaptive: bool,
        has_event: bool,
        event_aware: bool = False,
        stochastic: bool = False,
        maximum_steps: int | None = None,
    ) -> TemporalDifferentiationEvidence:
        decision, event_sem, stoch_sem, _ = _validate_evidence_flags(
            adaptive, has_event, event_aware, stochastic, maximum_steps
        )
        return TemporalDifferentiationEvidence(
            form="discretize-then-optimize",
            orientations=("forward",),
            checkpointing="none",
            checkpoint_count=None,
            decision_semantics=decision,
            event_semantics=event_sem,
            stochastic_semantics=stoch_sem,
            implementation_id=self.adjoint_id,
            verified=True,
        )


@final
class BacksolveAdjoint(AbstractTemporalAdjoint):
    """Continuous optimize-then-discretize reverse-time augmented ODE adjoint."""

    solver: Any | None
    stepsize_controller: Any | None
    dt0: Array | None
    max_steps: int | None = eqx.field(static=True)
    adjoint_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        solver: Any | None = None,
        stepsize_controller: Any | None = None,
        dt0: ArrayLike | None = None,
        max_steps: int | None = None,
    ) -> None:
        dt0_arr, dt0_payload = _validate_dt0(dt0)
        validated_max = _validate_optional_positive_bound(max_steps, "max_steps")
        controller_payload = (
            None
            if stepsize_controller is None
            else (
                stepsize_controller.controller_id
                if isinstance(stepsize_controller, AbstractDifferentialStepController)
                else configuration_id(stepsize_controller, prefix="controller")
            )
        )
        solver_payload = (
            None if solver is None else configuration_id(solver, prefix="solver")
        )
        self.solver = solver
        self.stepsize_controller = stepsize_controller
        self.dt0 = dt0_arr
        self.max_steps = validated_max
        self.adjoint_id = canonical_fingerprint(
            {
                "kind": "temporal-adjoint:backsolve",
                "solver": solver_payload,
                "stepsize_controller": controller_payload,
                "dt0": dt0_payload,
                "max_steps": validated_max,
            }
        )

    def differentiation_evidence(
        self,
        /,
        *,
        adaptive: bool,
        has_event: bool,
        event_aware: bool = False,
        stochastic: bool = False,
        maximum_steps: int | None = None,
    ) -> TemporalDifferentiationEvidence:
        decision, _, stoch_sem, _ = _validate_evidence_flags(
            adaptive, has_event, event_aware, stochastic, maximum_steps
        )
        return TemporalDifferentiationEvidence(
            form="optimize-then-discretize",
            orientations=("reverse",),
            checkpointing="none",
            checkpoint_count=None,
            decision_semantics=decision,
            event_semantics="unsupported" if has_event else "none",
            stochastic_semantics=stoch_sem,
            implementation_id=self.adjoint_id,
            verified=not has_event and not stochastic,
        )


@final
class ImplicitAdjoint(AbstractTemporalAdjoint):
    """Steady-state equilibrium differentiation via the implicit function theorem."""

    linear_policy: LinearSolvePolicy | None
    adjoint_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        linear_policy: LinearSolvePolicy | None = None,
    ) -> None:
        if linear_policy is not None and not isinstance(linear_policy, LinearSolvePolicy):
            raise TypeError("linear_policy must be a LinearSolvePolicy or None.")
        self.linear_policy = linear_policy
        self.adjoint_id = canonical_fingerprint(
            {
                "kind": "temporal-adjoint:implicit",
                "linear_policy": (
                    None
                    if linear_policy is None
                    else configuration_id(linear_policy, prefix="linear-policy")
                ),
            }
        )

    def differentiation_evidence(
        self,
        /,
        *,
        adaptive: bool,
        has_event: bool,
        event_aware: bool = False,
        stochastic: bool = False,
        maximum_steps: int | None = None,
    ) -> TemporalDifferentiationEvidence:
        decision, event_sem, stoch_sem, _ = _validate_evidence_flags(
            adaptive, has_event, event_aware, stochastic, maximum_steps
        )
        return TemporalDifferentiationEvidence(
            form="implicit-solution-map",
            orientations=("forward", "reverse"),
            checkpointing="none",
            checkpoint_count=None,
            decision_semantics=decision,
            event_semantics=event_sem,
            stochastic_semantics=stoch_sem,
            implementation_id=self.adjoint_id,
            verified=not stochastic,
        )


# ---------------------------------------------------------------------------
# 1. OnlineBinomialAdjoint execution helper
# ---------------------------------------------------------------------------


def run_online_binomial_loop(
    cond_fun: Callable[[Any], Any],
    step_fun: Callable[[Any, Any, Array], tuple[Any, Any]],
    init_state: Any,
    init_buffers: Any,
    /,
    *,
    max_steps: int | None = None,
    checkpoints: int | None = None,
    budget_strategy: CheckpointBudgetStrategy = "sqrt",
    checkpoint_cast: Callable[[Any], Any] | None = None,
    checkpoint_restore: Callable[[Any], Any] | None = None,
) -> tuple[Any, Any]:
    """Run a differentiable online-checkpointed buffered loop.

    Delegates directly to :func:`online_checkpointed_buffered_loop`, supporting
    both bounded ``max_steps`` and unbounded ``max_steps=None`` (with explicit
    ``checkpoints >= 1``). When both ``max_steps`` and ``checkpoints`` are
    ``None``, primal evaluation and forward-mode ``jax.jvp`` succeed while
    reverse-mode AD fails closed at trace time.
    """
    return online_checkpointed_buffered_loop(
        cond_fun,
        step_fun,
        init_state,
        init_buffers,
        max_steps=max_steps,
        checkpoints=checkpoints,
        budget_strategy=budget_strategy,
        checkpoint_cast=checkpoint_cast,
        checkpoint_restore=checkpoint_restore,
    )


# ---------------------------------------------------------------------------
# 2. FrozenScheduleReplayAdjoint execution helper
# ---------------------------------------------------------------------------


@final
class _FrozenReplayConfig(StrictModule, NonTrainableState):
    """Static compilation configuration for :func:`_frozen_replay_core`."""

    max_steps: int = eqx.field(static=True)
    clock_dtype: np.dtype[Any] = eqx.field(static=True)
    return_schedule: bool = eqx.field(static=True)
    init_adapt_static: Any = eqx.field(static=True)
    cond_static: Any = eqx.field(static=True)
    adaptive_static: Any = eqx.field(static=True)
    extract_p_static: Any = eqx.field(static=True)
    replay_scan_static: Any = eqx.field(static=True)


def _run_adaptive_primal_with_schedule(
    init_adapt_dyn: Any,
    cond_dyn: Any,
    adaptive_dyn: Any,
    extract_p_dyn: Any,
    config: _FrozenReplayConfig,
    /,
) -> tuple[Any, FrozenStepSchedule]:
    cond_fn = eqx.combine(cond_dyn, config.cond_static)
    adaptive_fn = eqx.combine(adaptive_dyn, config.adaptive_static)
    extract_p_fn = eqx.combine(extract_p_dyn, config.extract_p_static)
    max_steps = config.max_steps
    clock_dtype = config.clock_dtype
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    limit = jnp.asarray(max_steps, dtype=jnp.int32)

    init_t0_buf = jnp.zeros((max_steps,), dtype=clock_dtype)
    init_t1_buf = jnp.zeros((max_steps,), dtype=clock_dtype)
    init_active_buf = jnp.zeros((max_steps,), dtype=jnp.bool_)
    init_jump_buf = jnp.zeros((max_steps,), dtype=jnp.bool_)

    def _active(carry_dyn: Any) -> Array:
        return _validate_scalar_bool(
            cond_fn(eqx.combine(carry_dyn, config.init_adapt_static)),
            "cond_fun",
        )

    def _cond(
        state: tuple[Array, Array, Any, Array, Array, Array, Array],
    ) -> Array:
        attempt, _, carry_dyn, _, _, _, _ = state
        return (attempt < limit) & eqxi.unvmap_any(_active(carry_dyn))

    def _body(
        state: tuple[Array, Array, Any, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Any, Array, Array, Array, Array]:
        attempt, acc_count, carry_dyn, t0_buf, t1_buf, act_buf, jmp_buf = state
        active = _active(carry_dyn)
        carry_full = eqx.combine(carry_dyn, config.init_adapt_static)
        outcome = adaptive_fn(carry_full, active)
        cand_dyn, _ = eqx.partition(_normalize_tree(outcome.carry), eqx.is_array)
        next_carry_dyn = tree_where(active, cand_dyn, carry_dyn)
        step_accepted = active & _validate_scalar_bool(
            outcome.accepted, "outcome.accepted"
        )
        step_jump = _validate_scalar_bool(outcome.made_jump, "outcome.made_jump")
        step_t0 = jnp.asarray(outcome.t0, dtype=clock_dtype)
        step_t1 = jnp.asarray(outcome.t1, dtype=clock_dtype)
        # Write into slot acc_count only when accepted; guard index inside [0, max_steps - 1].
        write_idx = jnp.minimum(acc_count, jnp.asarray(max_steps - 1, dtype=jnp.int32))
        next_t0_buf = write_once(t0_buf, write_idx, step_t0, step_accepted)
        next_t1_buf = write_once(t1_buf, write_idx, step_t1, step_accepted)
        next_act_buf = write_once(
            act_buf,
            write_idx,
            jnp.asarray(True, dtype=jnp.bool_),
            step_accepted,
        )
        next_jmp_buf = write_once(jmp_buf, write_idx, step_jump, step_accepted)
        next_acc = acc_count + jnp.where(step_accepted, one_i, zero_i)
        return (
            attempt + one_i,
            next_acc,
            next_carry_dyn,
            next_t0_buf,
            next_t1_buf,
            next_act_buf,
            next_jmp_buf,
        )

    _, final_acc, final_carry_dyn, t0_buf, t1_buf, act_buf, jmp_buf = jax.lax.while_loop(
        _cond,
        _body,
        (
            zero_i,
            zero_i,
            init_adapt_dyn,
            init_t0_buf,
            init_t1_buf,
            init_active_buf,
            init_jump_buf,
        ),
    )
    final_carry = eqx.combine(final_carry_dyn, config.init_adapt_static)
    primal_out = _normalize_tree(extract_p_fn(final_carry))
    frozen = FrozenStepSchedule(
        accepted_t0=jax.lax.stop_gradient(t0_buf),
        accepted_t1=jax.lax.stop_gradient(t1_buf),
        accepted_active=jax.lax.stop_gradient(act_buf),
        made_jump=jax.lax.stop_gradient(jmp_buf),
        num_accepted=jax.lax.stop_gradient(final_acc),
    )
    return primal_out, frozen


def _execute_replay_scan(
    replay_fn: Callable[[Any, Array, Array, Array, Array], Any],
    init_replay_state: Any,
    frozen: FrozenStepSchedule,
    max_steps: int,
    replay_mode: CheckpointedScanMode,
    resolved_block_size: int | None,
    schedule: PreparedReplaySchedule | None,
    extract_replay_fn: Callable[..., Any],
    /,
    *,
    collect_step_outputs: bool = False,
) -> Any:
    init_norm = _normalize_tree(init_replay_state)
    init_dyn, init_static = eqx.partition(init_norm, eqx.is_array)
    t0_arr = jax.lax.stop_gradient(frozen.accepted_t0)
    t1_arr = jax.lax.stop_gradient(frozen.accepted_t1)
    act_arr = jax.lax.stop_gradient(frozen.accepted_active)
    jmp_arr = jax.lax.stop_gradient(frozen.made_jump)
    anchor_t = jnp.where(
        jax.lax.stop_gradient(frozen.num_accepted) > jnp.asarray(0, dtype=jnp.int32),
        t0_arr[0],
        jnp.asarray(0.0, dtype=t0_arr.dtype),
    )

    if not collect_step_outputs:

        def _scan_step(
            carry_dyn: Any,
            slot: tuple[Array, Array, Array, Array],
        ) -> tuple[Any, None]:
            t0_k, t1_k, active_k, jump_k = slot
            safe_t0 = jnp.where(active_k, t0_k, anchor_t)
            safe_t1 = jnp.where(active_k, t1_k, anchor_t)

            def _execute(cur_dyn: Any) -> Any:
                cur_full = eqx.combine(cur_dyn, init_static)
                cand_full = replay_fn(cur_full, safe_t0, safe_t1, active_k, jump_k)
                cand_dyn, _ = eqx.partition(_normalize_tree(cand_full), eqx.is_array)
                return tree_where(active_k, cand_dyn, cur_dyn)

            return (
                jax.lax.cond(
                    unvmap_any(active_k), _execute, lambda cur_dyn: cur_dyn, carry_dyn
                ),
                None,
            )

        final_dyn, _ = checkpointed_scan(
            _scan_step,
            init_dyn,
            (t0_arr, t1_arr, act_arr, jmp_arr),
            length=max_steps,
            mode=replay_mode,
            block_size=resolved_block_size,
            schedule=schedule,
        )
        return _normalize_tree(extract_replay_fn(eqx.combine(final_dyn, init_static)))

    t_struct = jax.ShapeDtypeStruct((), t0_arr.dtype)
    b_struct = jax.ShapeDtypeStruct((), jnp.bool_)
    _, step_out_shape = eqx.filter_eval_shape(
        replay_fn, init_norm, t_struct, t_struct, b_struct, b_struct
    )
    out_dyn_shape, out_static = eqx.partition(
        step_out_shape,
        lambda leaf: isinstance(leaf, jax.ShapeDtypeStruct) or eqx.is_array(leaf),
    )
    zero_out_dyn = jax.tree.map(
        lambda spec: jnp.zeros(spec.shape, dtype=spec.dtype), out_dyn_shape
    )

    def _scan_step_with_outputs(
        carry_dyn: Any,
        slot: tuple[Array, Array, Array, Array],
    ) -> tuple[Any, Any]:
        t0_k, t1_k, active_k, jump_k = slot
        safe_t0 = jnp.where(active_k, t0_k, anchor_t)
        safe_t1 = jnp.where(active_k, t1_k, anchor_t)

        def _execute(cur_dyn: Any) -> tuple[Any, Any]:
            cur_full = eqx.combine(cur_dyn, init_static)
            cand_full, out_full = replay_fn(cur_full, safe_t0, safe_t1, active_k, jump_k)
            cand_dyn, _ = eqx.partition(_normalize_tree(cand_full), eqx.is_array)
            out_dyn, _ = eqx.partition(_normalize_tree(out_full), eqx.is_array)
            return (
                tree_where(active_k, cand_dyn, cur_dyn),
                tree_where(active_k, out_dyn, zero_out_dyn),
            )

        return jax.lax.cond(
            unvmap_any(active_k),
            _execute,
            lambda cur_dyn: (cur_dyn, zero_out_dyn),
            carry_dyn,
        )

    final_dyn, stacked_out_dyn = checkpointed_scan(
        _scan_step_with_outputs,
        init_dyn,
        (t0_arr, t1_arr, act_arr, jmp_arr),
        length=max_steps,
        mode=replay_mode,
        block_size=resolved_block_size,
        schedule=schedule,
    )
    stacked_out = eqx.combine(stacked_out_dyn, out_static)
    return _normalize_tree(
        extract_replay_fn(eqx.combine(final_dyn, init_static), stacked_out)
    )


@eqx.filter_custom_jvp
def _frozen_replay_core(
    init_adapt_dyn: Any,
    init_replay_dyn: Any,
    cond_dyn: Any,
    adaptive_dyn: Any,
    extract_p_dyn: Any,
    replay_dyn: Any,
    extract_r_dyn: Any,
    replay_scan_dyn: Any,
    /,
    *,
    config: _FrozenReplayConfig,
) -> Any:
    del init_replay_dyn, replay_dyn, extract_r_dyn, replay_scan_dyn
    primal_out, frozen = _run_adaptive_primal_with_schedule(
        init_adapt_dyn, cond_dyn, adaptive_dyn, extract_p_dyn, config
    )
    return (primal_out, frozen) if config.return_schedule else primal_out


@eqx.filter_custom_jvp
def _merge_recorded(recorded: Any, replayed: Any, /) -> Any:
    del replayed
    return recorded


@_merge_recorded.def_jvp
def _merge_recorded_jvp(
    primals: tuple[Any, Any], tangents: tuple[Any, Any]
) -> tuple[Any, Any]:
    # Preserve the recorded values exactly, while keeping replay derivatives live
    # when an outer transform differentiates a function of the primal output.
    return _merge_recorded(*primals), tangents[1]


@_frozen_replay_core.def_jvp
def _frozen_replay_core_jvp(
    primals: tuple[Any, Any, Any, Any, Any, Any, Any, Any],
    tangents: tuple[Any, Any, Any, Any, Any, Any, Any, Any],
    *,
    config: _FrozenReplayConfig,
) -> tuple[Any, Any]:
    stopped = _stop_gradient_tree(primals)
    primal_out, frozen = _run_adaptive_primal_with_schedule(
        stopped[0], stopped[2], stopped[3], stopped[4], config
    )

    def _replay_only(
        _init_adapt_d: Any,
        init_replay_d: Any,
        _cond_d: Any,
        _adaptive_d: Any,
        _extract_p_d: Any,
        replay_d: Any,
        extract_r_d: Any,
        replay_scan_d: Any,
    ) -> Any:
        replay_scan_fn = eqx.combine(replay_scan_d, config.replay_scan_static)
        replayed_out = replay_scan_fn(
            init_replay_d,
            frozen.accepted_t0,
            frozen.accepted_t1,
            frozen.accepted_active,
            frozen.made_jump,
            frozen.num_accepted,
            replay_d,
            extract_r_d,
        )
        return (replayed_out, frozen) if config.return_schedule else replayed_out

    replayed, tangent = eqx.filter_jvp(_replay_only, primals, tangents)
    full_primal = (primal_out, frozen) if config.return_schedule else primal_out
    return _merge_recorded(full_primal, replayed), tangent


def _validate_fixed_schedule(
    fixed_schedule: FrozenStepSchedule | None, max_steps: int, /
) -> FrozenStepSchedule:
    if fixed_schedule is None:
        raise ValueError("Fixed-step replay (adaptive=False) requires fixed_schedule.")
    if not isinstance(fixed_schedule, FrozenStepSchedule):
        raise TypeError("fixed_schedule must be a FrozenStepSchedule.")
    expected = (max_steps,)
    for name, arr in (
        ("accepted_t0", fixed_schedule.accepted_t0),
        ("accepted_t1", fixed_schedule.accepted_t1),
        ("accepted_active", fixed_schedule.accepted_active),
        ("made_jump", fixed_schedule.made_jump),
    ):
        if arr.shape != expected:
            raise ValueError(
                f"fixed_schedule.{name} must have shape {expected}, got {arr.shape}."
            )
    if fixed_schedule.accepted_t0.dtype != fixed_schedule.accepted_t1.dtype:
        raise TypeError("fixed_schedule accepted_t0 and accepted_t1 dtypes must match.")
    return fixed_schedule


def _probe_adaptive_outcome(
    adaptive_step_fun: Callable[[Any, Array], AdaptiveStepOutcome],
    init_carry: Any,
    /,
) -> np.dtype[Any]:
    active_struct = jax.ShapeDtypeStruct((), jnp.bool_)
    outcome_shape = eqx.filter_eval_shape(adaptive_step_fun, init_carry, active_struct)
    if not isinstance(outcome_shape, AdaptiveStepOutcome):
        raise TypeError("adaptive_step_fun must return an AdaptiveStepOutcome.")
    t0_s = outcome_shape.t0
    t1_s = outcome_shape.t1
    if (
        t0_s.ndim != 0
        or t1_s.ndim != 0
        or not jnp.issubdtype(t0_s.dtype, jnp.floating)
        or t0_s.dtype != t1_s.dtype
    ):
        raise TypeError(
            "AdaptiveStepOutcome t0 and t1 must be scalar real floating arrays with matching dtype."
        )
    if (
        outcome_shape.accepted.ndim != 0
        or outcome_shape.accepted.dtype != jnp.dtype(jnp.bool_)
        or outcome_shape.made_jump.ndim != 0
        or outcome_shape.made_jump.dtype != jnp.dtype(jnp.bool_)
    ):
        raise TypeError(
            "AdaptiveStepOutcome accepted and made_jump must be scalar boolean arrays."
        )
    return np.dtype(t0_s.dtype)


def _prepare_replay_extract_cc(
    replay_step_fun: Callable[[Any, Array, Array, Array, Array], Any],
    extract_r_fn: Callable[..., Any],
    init_replay_norm: Any,
    t_struct: jax.ShapeDtypeStruct,
    active_struct: jax.ShapeDtypeStruct,
    steps: int,
    collect_step_outputs: bool,
    /,
) -> tuple[Any, Any]:
    if not collect_step_outputs:
        replay_out_shape = eqx.filter_eval_shape(extract_r_fn, init_replay_norm)
        extract_r_cc = eqx.filter_closure_convert(extract_r_fn, init_replay_norm)
        return replay_out_shape, extract_r_cc
    _, step_out_shape = eqx.filter_eval_shape(
        replay_step_fun,
        init_replay_norm,
        t_struct,
        t_struct,
        active_struct,
        active_struct,
    )
    stacked_out_struct = jax.tree.map(
        lambda leaf: (
            jax.ShapeDtypeStruct((steps,) + leaf.shape, leaf.dtype)
            if isinstance(leaf, jax.ShapeDtypeStruct) or eqx.is_array(leaf)
            else leaf
        ),
        step_out_shape,
    )
    replay_out_shape = eqx.filter_eval_shape(
        extract_r_fn, init_replay_norm, stacked_out_struct
    )
    extract_r_cc = eqx.filter_closure_convert(
        extract_r_fn, init_replay_norm, stacked_out_struct
    )
    return replay_out_shape, extract_r_cc


def _build_replay_scan_closure(
    init_replay_dyn: Any,
    init_replay_static: Any,
    replay_dyn: Any,
    replay_static: Any,
    extract_r_dyn: Any,
    extract_r_static: Any,
    steps: int,
    clock_dtype: np.dtype[Any],
    mode: CheckpointedScanMode,
    resolved_block: int | None,
    validated_schedule: PreparedReplaySchedule | None,
    collect_step_outputs: bool,
    /,
) -> tuple[Any, Any]:
    # Lower checkpointed_scan into a closed Jaxpr so the custom-JVP rule keeps
    # zero Python-global references to Literal type aliases (compiler-admitted).
    t_sched_struct = jax.ShapeDtypeStruct((steps,), clock_dtype)
    b_sched_struct = jax.ShapeDtypeStruct((steps,), jnp.bool_)
    n_sched_struct = jax.ShapeDtypeStruct((), jnp.int32)

    def _replay_scan_entry(
        init_r_d: Any,
        t0_buf: Array,
        t1_buf: Array,
        act_buf: Array,
        jmp_buf: Array,
        num_acc: Array,
        r_d: Any,
        ext_r_d: Any,
    ) -> Any:
        frozen_sched = FrozenStepSchedule(
            accepted_t0=t0_buf,
            accepted_t1=t1_buf,
            accepted_active=act_buf,
            made_jump=jmp_buf,
            num_accepted=num_acc,
        )
        return _execute_replay_scan(
            eqx.combine(r_d, replay_static),
            eqx.combine(init_r_d, init_replay_static),
            frozen_sched,
            steps,
            mode,
            resolved_block,
            validated_schedule,
            eqx.combine(ext_r_d, extract_r_static),
            collect_step_outputs=collect_step_outputs,
        )

    replay_scan_cc = eqx.filter_closure_convert(
        _replay_scan_entry,
        init_replay_dyn,
        t_sched_struct,
        t_sched_struct,
        b_sched_struct,
        b_sched_struct,
        n_sched_struct,
        replay_dyn,
        extract_r_dyn,
    )
    return eqx.partition(replay_scan_cc, eqx.is_array)


def _prepare_adaptive_replay_inputs(
    cond_fun: Callable[[Any], Any],
    adaptive_step_fun: Callable[[Any, Array], AdaptiveStepOutcome],
    init_adaptive_carry: Any,
    replay_step_fun: Callable[[Any, Array, Array, Array, Array], Any],
    init_replay_state: Any,
    extract_p_fn: Callable[[Any], Any],
    extract_r_fn: Callable[..., Any],
    steps: int,
    mode: CheckpointedScanMode,
    resolved_block: int | None,
    validated_schedule: PreparedReplaySchedule | None,
    return_sched_flag: bool,
    collect_step_outputs: bool = False,
    /,
) -> tuple[tuple[Any, Any, Any, Any, Any, Any, Any, Any], _FrozenReplayConfig]:
    init_adapt_norm = _normalize_tree(init_adaptive_carry)
    init_replay_norm = _normalize_tree(init_replay_state)
    clock_dtype = _probe_adaptive_outcome(adaptive_step_fun, init_adapt_norm)
    active_struct = jax.ShapeDtypeStruct((), jnp.bool_)
    t_struct = jax.ShapeDtypeStruct((), clock_dtype)

    primal_out_shape = eqx.filter_eval_shape(extract_p_fn, init_adapt_norm)
    replay_out_shape, extract_r_cc = _prepare_replay_extract_cc(
        replay_step_fun,
        extract_r_fn,
        init_replay_norm,
        t_struct,
        active_struct,
        steps,
        collect_step_outputs,
    )
    p_dyn_s, p_stat_s = eqx.partition(primal_out_shape, eqx.is_array)
    r_dyn_s, r_stat_s = eqx.partition(replay_out_shape, eqx.is_array)
    _require_matching_static(p_stat_s, r_stat_s, "replay output")
    _require_matching_dynamic(p_dyn_s, r_dyn_s, "replay output")

    cond_cc = eqx.filter_closure_convert(cond_fun, init_adapt_norm)
    adaptive_cc = eqx.filter_closure_convert(
        adaptive_step_fun, init_adapt_norm, active_struct
    )
    extract_p_cc = eqx.filter_closure_convert(extract_p_fn, init_adapt_norm)
    replay_cc = eqx.filter_closure_convert(
        replay_step_fun,
        init_replay_norm,
        t_struct,
        t_struct,
        active_struct,
        active_struct,
    )

    init_adapt_dyn, init_adapt_static = eqx.partition(init_adapt_norm, eqx.is_array)
    init_replay_dyn, init_replay_static = eqx.partition(init_replay_norm, eqx.is_array)
    cond_dyn, cond_static = eqx.partition(cond_cc, eqx.is_array)
    adaptive_dyn, adaptive_static = eqx.partition(adaptive_cc, eqx.is_array)
    extract_p_dyn, extract_p_static = eqx.partition(extract_p_cc, eqx.is_array)
    replay_dyn, replay_static = eqx.partition(replay_cc, eqx.is_array)
    extract_r_dyn, extract_r_static = eqx.partition(extract_r_cc, eqx.is_array)
    replay_scan_dyn, replay_scan_static = _build_replay_scan_closure(
        init_replay_dyn,
        init_replay_static,
        replay_dyn,
        replay_static,
        extract_r_dyn,
        extract_r_static,
        steps,
        clock_dtype,
        mode,
        resolved_block,
        validated_schedule,
        collect_step_outputs,
    )
    config = _FrozenReplayConfig(
        max_steps=steps,
        clock_dtype=clock_dtype,
        return_schedule=return_sched_flag,
        init_adapt_static=init_adapt_static,
        cond_static=cond_static,
        adaptive_static=adaptive_static,
        extract_p_static=extract_p_static,
        replay_scan_static=replay_scan_static,
    )
    dyn_args = (
        init_adapt_dyn,
        init_replay_dyn,
        cond_dyn,
        adaptive_dyn,
        extract_p_dyn,
        replay_dyn,
        extract_r_dyn,
        replay_scan_dyn,
    )
    return dyn_args, config


def run_frozen_schedule_replay(
    cond_fun: Callable[[Any], Any] | None,
    adaptive_step_fun: Callable[[Any, Array], AdaptiveStepOutcome] | None,
    init_adaptive_carry: Any,
    replay_step_fun: Callable[[Any, Array, Array, Array, Array], Any],
    init_replay_state: Any,
    /,
    *,
    max_steps: int | None,
    replay_mode: CheckpointedScanMode = "block",
    block_size: int | None = None,
    schedule: PreparedReplaySchedule | None = None,
    extract_primal_output: Callable[[Any], Any] | None = None,
    extract_replay_output: Callable[..., Any] | None = None,
    adaptive: bool = True,
    fixed_schedule: FrozenStepSchedule | None = None,
    return_schedule: bool = False,
    collect_step_outputs: bool = False,
) -> Any:
    """Run an adaptive solve once on primal and replay accepted steps on AD.

    Requires a bounded ``max_steps``. When ``adaptive=False``, short-circuits
    directly to a single :func:`checkpointed_scan` over ``fixed_schedule``.
    """
    if max_steps is None:
        raise ValueError(
            "FrozenScheduleReplayAdjoint requires a bounded max_steps (got None)."
        )
    steps = positive_integer(max_steps, "max_steps")
    if steps > _INT32_MAX:
        raise ValueError(f"max_steps must not exceed {_INT32_MAX}, got {steps}.")
    mode, validated_block, validated_schedule = _validate_replay_options(
        replay_mode, block_size, schedule
    )
    resolved_block: int | None = None
    if mode == "block":
        raw_block = math.isqrt(steps) if validated_block is None else validated_block
        resolved_block = min(steps, max(1, raw_block))
    elif mode == "scheduled" and (
        validated_schedule is None or validated_schedule.step_count != steps
    ):
        raise ValueError("Prepared replay schedule step_count must match max_steps.")
    if not callable(replay_step_fun):
        raise TypeError("replay_step_fun must be callable.")
    adaptive_flag = _validate_bool_flag(adaptive, "adaptive")
    return_sched_flag = _validate_bool_flag(return_schedule, "return_schedule")
    collect_flag = _validate_bool_flag(collect_step_outputs, "collect_step_outputs")
    extract_r_fn: Callable[..., Any] = (
        (lambda state: state) if extract_replay_output is None else extract_replay_output
    )
    if not callable(extract_r_fn):
        raise TypeError("extract_replay_output must be callable or None.")

    if not adaptive_flag:
        validated_fixed = _validate_fixed_schedule(fixed_schedule, steps)
        out = _execute_replay_scan(
            replay_step_fun,
            init_replay_state,
            validated_fixed,
            steps,
            mode,
            resolved_block,
            validated_schedule,
            extract_r_fn,
            collect_step_outputs=collect_flag,
        )
        return (out, validated_fixed) if return_sched_flag else out

    if fixed_schedule is not None:
        raise ValueError("fixed_schedule is only valid when adaptive=False.")
    if not callable(cond_fun):
        raise TypeError("cond_fun must be callable when adaptive=True.")
    if not callable(adaptive_step_fun):
        raise TypeError("adaptive_step_fun must be callable when adaptive=True.")
    extract_p_fn: Callable[[Any], Any] = (
        (lambda carry: carry) if extract_primal_output is None else extract_primal_output
    )
    if not callable(extract_p_fn):
        raise TypeError("extract_primal_output must be callable or None.")

    dyn_args, config = _prepare_adaptive_replay_inputs(
        cond_fun,
        adaptive_step_fun,
        init_adaptive_carry,
        replay_step_fun,
        init_replay_state,
        extract_p_fn,
        extract_r_fn,
        steps,
        mode,
        resolved_block,
        validated_schedule,
        return_sched_flag,
        collect_flag,
    )
    return _frozen_replay_core(*dyn_args, config=config)


# ---------------------------------------------------------------------------
# 3. ForwardModeAdjoint execution helper
# ---------------------------------------------------------------------------


def run_forward_mode_loop(
    cond_fun: Callable[[Any], Any],
    step_fun: Callable[[Any, Any, Array], tuple[Any, Any]],
    init_state: Any,
    init_buffers: Any,
    /,
    *,
    max_steps: int | None = None,
) -> tuple[Any, Any]:
    """Run a normalized ``jax.lax.while_loop`` directly compatible with ``jax.jvp``.

    Uses ``equinox.internal.unvmap_any`` and per-lane ``jnp.where`` state
    masking so heterogeneous ``jax.vmap`` batches advance cleanly under both
    primal evaluation and forward-mode differentiation, with bounded or
    unbounded ``max_steps``.
    """
    if not callable(cond_fun):
        raise TypeError("cond_fun must be callable.")
    if not callable(step_fun):
        raise TypeError("step_fun must be callable.")
    validated_max = _validate_optional_nonnegative_bound(max_steps, "max_steps")
    if validated_max == 0:
        return init_state, init_buffers

    state_dyn, state_static = eqx.partition(_normalize_tree(init_state), eqx.is_array)
    buffers_dyn, buffers_static = eqx.partition(
        _normalize_tree(init_buffers), eqx.is_array
    )

    def _active(cur_state_dyn: Any) -> Array:
        return _validate_scalar_bool(
            cond_fun(eqx.combine(cur_state_dyn, state_static)), "cond_fun"
        )

    def _advance(cur_state_dyn: Any, cur_buffers_dyn: Any) -> tuple[Any, Any]:
        active = _active(cur_state_dyn)
        cand_state, cand_buffers = step_fun(
            eqx.combine(cur_state_dyn, state_static),
            eqx.combine(cur_buffers_dyn, buffers_static),
            active,
        )
        cand_state_dyn, cand_state_static = eqx.partition(
            _normalize_tree(cand_state), eqx.is_array
        )
        cand_buffers_dyn, cand_buffers_static = eqx.partition(
            _normalize_tree(cand_buffers), eqx.is_array
        )
        _require_matching_static(state_static, cand_state_static, "state")
        _require_matching_static(buffers_static, cand_buffers_static, "buffers")
        _require_matching_dynamic(state_dyn, cand_state_dyn, "state")
        _require_matching_dynamic(buffers_dyn, cand_buffers_dyn, "buffers")
        next_state_dyn = tree_where(active, cand_state_dyn, cur_state_dyn)
        return next_state_dyn, cand_buffers_dyn

    if validated_max is None:
        final_s, final_b = jax.lax.while_loop(
            lambda carry: eqxi.unvmap_any(_active(carry[0])),
            lambda carry: _advance(carry[0], carry[1]),
            (state_dyn, buffers_dyn),
        )
    else:
        limit = jnp.asarray(validated_max, dtype=jnp.int32)
        one = jnp.asarray(1, dtype=jnp.int32)

        def _bounded_cond(carry: tuple[Array, Any, Any]) -> Array:
            step, cur_s, _ = carry
            return (step < limit) & eqxi.unvmap_any(_active(cur_s))

        def _bounded_body(carry: tuple[Array, Any, Any]) -> tuple[Array, Any, Any]:
            step, cur_s, cur_b = carry
            next_s, next_b = _advance(cur_s, cur_b)
            return step + one, next_s, next_b

        _, final_s, final_b = jax.lax.while_loop(
            _bounded_cond,
            _bounded_body,
            (jnp.asarray(0, dtype=jnp.int32), state_dyn, buffers_dyn),
        )
    return eqx.combine(final_s, state_static), eqx.combine(final_b, buffers_static)


# ---------------------------------------------------------------------------
# 4. BacksolveAdjoint execution helper & augmented ODE
# ---------------------------------------------------------------------------


def backsolve_augmented_rhs(
    rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    /,
) -> Callable[
    [Array, tuple[PyTree[Array], PyTree[Array], Any], Any],
    tuple[PyTree[Array], PyTree[Array], Any],
]:
    """Construct the continuous reverse-time augmented ODE vector field for ``rhs``.

    Returns ``(f(t, y, args), -vjp_y(f)(a_y), -vjp_args(f)(a_y))`` in the primal
    time coordinate ``t`` (integrated from ``t_hi`` back to ``t_lo``), handling
    real and complex PyTree states and arbitrary ``args`` containers.
    """
    if not callable(rhs):
        raise TypeError("rhs must be callable.")

    def _augmented_rhs(
        t: Array,
        aug_state: tuple[PyTree[Array], PyTree[Array], Any],
        args: Any,
    ) -> tuple[PyTree[Array], PyTree[Array], Any]:
        y, a_y, _a_args = aug_state
        args_inexact, args_rest = eqx.partition(args, eqx.is_inexact_array)

        def _eval(y_val: PyTree[Array], args_inex: Any) -> PyTree[Array]:
            return rhs(t, y_val, eqx.combine(args_inex, args_rest))

        f_val, vjp_fn = jax.vjp(_eval, y, args_inexact)
        vjp_y, vjp_args = vjp_fn(a_y)
        return (
            f_val,
            jax.tree.map(jnp.negative, vjp_y),
            jax.tree.map(jnp.negative, vjp_args),
        )

    return _augmented_rhs


def _is_save_record(
    node: Any,
    y0_treedef: jax.tree_util.PyTreeDef,
    y0_shapes: tuple[tuple[int, ...], ...],
    /,
) -> bool:
    if isinstance(node, BacksolveSaveRecord):
        return True
    if not isinstance(node, tuple) or len(node) not in (2, 3):
        return False
    ts_cand = node[0]
    if not eqx.is_array(ts_cand) or ts_cand.ndim not in (0, 1):
        return False
    ys_leaves, ys_def = jax.tree_util.tree_flatten(node[1])
    if ys_def != y0_treedef:
        return False
    prefix = ts_cand.shape
    if any(
        not eqx.is_array(leaf) or leaf.shape != prefix + ref_shape
        for leaf, ref_shape in zip(ys_leaves, y0_shapes, strict=True)
    ):
        return False
    if len(node) == 3:
        valid_cand = node[2]
        if (
            not eqx.is_array(valid_cand)
            or valid_cand.shape != prefix
            or valid_cand.dtype != jnp.dtype(jnp.bool_)
        ):
            return False
    return True


def _extract_raw_save_record(record: Any, /) -> tuple[str, Any, Any, Any | None]:
    if isinstance(record, BacksolveSaveRecord):
        return "record", record.ts, record.ys, record.valid
    if isinstance(record, tuple) and len(record) == 2:
        return "pair", record[0], record[1], None
    if isinstance(record, tuple) and len(record) == 3:
        return "triple", record[0], record[1], record[2]
    raise TypeError(
        "Saved outputs for BacksolveAdjoint must be a PyTree of "
        "BacksolveSaveRecord, (ts, ys), or (ts, ys, valid) records."
    )


def _validate_record_valid_mask(
    valid_raw: Any | None,
    ts_1d: Array,
    prefix: tuple[int, ...],
    is_scalar: bool,
    /,
) -> Array:
    if valid_raw is None:
        return jnp.isfinite(ts_1d)
    valid_arr = jnp.asarray(valid_raw, dtype=jnp.bool_)
    if valid_arr.shape != prefix:
        raise ValueError("Saved record valid mask shape must match ts.")
    return jnp.reshape(valid_arr, (1,)) if is_scalar else valid_arr


def _unpack_one_record(
    record: Any,
    y0_treedef: jax.tree_util.PyTreeDef,
    y0_shapes: tuple[tuple[int, ...], ...],
    t_dtype: np.dtype[Any],
    /,
) -> tuple[Array, PyTree[Array], Array, tuple[str, bool, int]]:
    kind, ts_raw, ys_raw, valid_raw = _extract_raw_save_record(record)
    ts_arr = jnp.asarray(ts_raw, dtype=t_dtype)
    if ts_arr.ndim not in (0, 1) or jnp.iscomplexobj(ts_arr):
        raise ValueError("Saved record times ts must be a real 0D or 1D array.")
    is_scalar = ts_arr.ndim == 0
    prefix = () if is_scalar else (ts_arr.shape[0],)
    ys_leaves, ys_def = jax.tree_util.tree_flatten(ys_raw)
    if ys_def != y0_treedef:
        raise ValueError("Saved record ys structure must match y0.")
    if any(
        not eqx.is_array(leaf) or leaf.shape != prefix + ref_shape
        for leaf, ref_shape in zip(ys_leaves, y0_shapes, strict=True)
    ):
        raise ValueError("Saved record ys leaf shapes must match ts + y0.")
    ts_1d = jnp.reshape(ts_arr, (1,)) if is_scalar else ts_arr
    ys_1d = (
        jax.tree.map(lambda a: jnp.expand_dims(a, axis=0), ys_raw)
        if is_scalar
        else ys_raw
    )
    valid_1d = _validate_record_valid_mask(valid_raw, ts_1d, prefix, is_scalar)
    return ts_1d, ys_1d, valid_1d, (kind, is_scalar, ts_1d.shape[0])


def _flatten_saved_outputs(
    saved_out: Any,
    y0: PyTree[Array],
    t_dtype: np.dtype[Any],
    /,
) -> tuple[Array, PyTree[Array], Array, Any]:
    y0_leaves, y0_def = jax.tree_util.tree_flatten(y0)
    y0_shapes = tuple(leaf.shape for leaf in y0_leaves)

    def _leaf_pred(node: Any) -> bool:
        return _is_save_record(node, y0_def, y0_shapes)

    records, rec_treedef = jax.tree_util.tree_flatten(saved_out, is_leaf=_leaf_pred)
    ts_parts: list[Array] = []
    ys_parts: list[PyTree[Array]] = []
    valid_parts: list[Array] = []
    rec_specs: list[tuple[str, bool, int]] = []
    for rec in records:
        ts_1d, ys_1d, valid_1d, spec = _unpack_one_record(rec, y0_def, y0_shapes, t_dtype)
        rec_specs.append(spec)
        if spec[2] > 0:
            ts_parts.append(ts_1d)
            ys_parts.append(ys_1d)
            valid_parts.append(valid_1d)
    if ts_parts:
        ts_all = jnp.concatenate(ts_parts, axis=0)
        ys_all = jax.tree.map(lambda *arrs: jnp.concatenate(arrs, axis=0), *ys_parts)
        valid_all = jnp.concatenate(valid_parts, axis=0)
    else:
        ts_all = jnp.zeros((0,), dtype=t_dtype)
        ys_all = jax.tree.map(
            lambda leaf: jnp.zeros((0,) + leaf.shape, dtype=leaf.dtype), y0
        )
        valid_all = jnp.zeros((0,), dtype=jnp.bool_)
    return ts_all, ys_all, valid_all, (rec_treedef, tuple(rec_specs))


def _extract_cotangent_records(
    ct_out: Any,
    rec_treedef: jax.tree_util.PyTreeDef,
    rec_specs: tuple[tuple[str, bool, int], ...],
    y0: PyTree[Array],
    t_dtype: np.dtype[Any],
    /,
) -> tuple[Array, PyTree[Array], bool]:
    sz = jax.custom_derivatives.SymbolicZero
    ct_records = rec_treedef.flatten_up_to(ct_out)
    grad_ts_parts: list[Array] = []
    grad_ys_parts: list[PyTree[Array]] = []
    any_active = False

    def _materialize_leaf(leaf: Any, ref: Array, count: int, is_scalar: bool) -> Array:
        nonlocal any_active
        if isinstance(leaf, sz):
            return jnp.zeros((count,) + ref.shape, dtype=ref.dtype)
        any_active = True
        arr = jnp.asarray(leaf, dtype=ref.dtype)
        return jnp.expand_dims(arr, axis=0) if is_scalar else arr

    for ct_rec, (kind, is_scalar, count) in zip(ct_records, rec_specs, strict=True):
        if count == 0:
            continue
        ct_ts = ct_rec.ts if kind == "record" else ct_rec[0]
        ct_ys = ct_rec.ys if kind == "record" else ct_rec[1]
        if isinstance(ct_ts, sz):
            g_ts = jnp.zeros((count,), dtype=t_dtype)
        else:
            any_active = True
            ts_arr = jnp.asarray(ct_ts, dtype=t_dtype)
            g_ts = jnp.reshape(ts_arr, (1,)) if is_scalar else ts_arr
        g_ys = jax.tree.map(
            lambda ct_l, ref_l, c=count, sc=is_scalar: _materialize_leaf(
                ct_l, ref_l, c, sc
            ),
            ct_ys,
            y0,
            is_leaf=lambda x: isinstance(x, sz),
        )
        grad_ts_parts.append(g_ts)
        grad_ys_parts.append(g_ys)

    if not grad_ts_parts:
        empty_ts = jnp.zeros((0,), dtype=t_dtype)
        empty_ys = jax.tree.map(
            lambda leaf: jnp.zeros((0,) + leaf.shape, dtype=leaf.dtype), y0
        )
        return empty_ts, empty_ys, False
    return (
        jnp.concatenate(grad_ts_parts, axis=0),
        jax.tree.map(lambda *arrs: jnp.concatenate(arrs, axis=0), *grad_ys_parts),
        any_active,
    )


def _restore_perturbed_tree(
    values: Any,
    pert_mask: tuple[bool, ...],
    treedef: jax.tree_util.PyTreeDef,
    /,
) -> Any:
    if treedef.num_leaves == 0:
        return None
    leaves = jax.tree_util.tree_leaves(values)
    restored = [
        val if keep else None for val, keep in zip(leaves, pert_mask, strict=True)
    ]
    return jax.tree_util.tree_unflatten(treedef, restored)


def _restore_args_cotangent(
    args_dyn: Any,
    final_a_args: Any,
    args_pert_mask: tuple[bool, ...],
    /,
) -> Any:
    dyn_leaves, dyn_def = jax.tree_util.tree_flatten(args_dyn)
    if dyn_def.num_leaves == 0:
        return None
    inexact_it = iter(jax.tree_util.tree_leaves(final_a_args))
    out_leaves: list[Any] = []
    for leaf, keep in zip(dyn_leaves, args_pert_mask, strict=True):
        if eqx.is_inexact_array(leaf):
            ct_val = next(inexact_it)
            out_leaves.append(ct_val if keep else None)
        else:
            out_leaves.append(None)
    return jax.tree_util.tree_unflatten(dyn_def, out_leaves)


def _compute_endpoint_time_cotangents(
    t0: Array,
    t1: Array,
    y0: PyTree[Array],
    args_full: Any,
    sorted_ts: Array,
    sorted_ys: PyTree[Array],
    sorted_grad_ys: PyTree[Array],
    sorted_grad_ts: Array,
    sorted_valid: Array,
    final_a_y: PyTree[Array],
    rhs_dyn: Any,
    rhs_static: Any,
    t0_perturbed: bool,
    t1_perturbed: bool,
    /,
) -> tuple[Array | None, Array | None]:
    if not t0_perturbed and not t1_perturbed:
        return None, None
    if rhs_static is None:
        raise ValueError(
            "Differentiating BacksolveAdjoint with respect to t0 or t1 requires passing rhs."
        )
    rhs_fn = eqx.combine(rhs_dyn, rhs_static)
    ct_t0: Array | None = None
    ct_t1: Array | None = None
    if t0_perturbed:
        if sorted_ts.shape[0] > 0:
            at_t0 = sorted_valid & (sorted_ts == t0)
            grad_at_t0 = jax.tree.map(
                lambda g: jnp.sum(
                    jnp.where(_expand_leading_mask(at_t0, g.ndim), g, jnp.zeros_like(g)),
                    axis=0,
                ),
                sorted_grad_ys,
            )
            a_y_t0_plus = jax.tree.map(jnp.subtract, final_a_y, grad_at_t0)
            direct_t0 = jnp.sum(
                jnp.where(at_t0, sorted_grad_ts, jnp.zeros_like(sorted_grad_ts))
            )
        else:
            a_y_t0_plus = final_a_y
            direct_t0 = jnp.asarray(0.0, dtype=t0.dtype)
        f0 = rhs_fn(t0, y0, args_full)
        ct_t0 = (jnp.negative(_real_inner_product(a_y_t0_plus, f0)) + direct_t0).astype(
            t0.dtype
        )
    if t1_perturbed:
        at_t1 = sorted_valid & (sorted_ts == t1)
        if sorted_ts.shape[0] > 0:
            y_at_t1 = jax.tree.map(lambda arr: arr[-1], sorted_ys)
            grad_at_t1 = jax.tree.map(
                lambda g: jnp.sum(
                    jnp.where(_expand_leading_mask(at_t1, g.ndim), g, jnp.zeros_like(g)),
                    axis=0,
                ),
                sorted_grad_ys,
            )
            f1 = rhs_fn(t1, y_at_t1, args_full)
            direct_t1 = jnp.sum(
                jnp.where(at_t1, sorted_grad_ts, jnp.zeros_like(sorted_grad_ts))
            )
            ct_t1 = (_real_inner_product(grad_at_t1, f1) + direct_t1).astype(t1.dtype)
        else:
            ct_t1 = jnp.asarray(0.0, dtype=t1.dtype)
    return ct_t0, ct_t1


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4))
def _backsolve_vjp(
    solve_static: Any,
    rev_static: Any,
    rhs_static: Any,
    y0_static: Any,
    args_static: Any,
    t0: Array,
    t1: Array,
    y0_dyn: Any,
    args_dyn: Any,
    solve_dyn: Any,
    rev_dyn: Any,
    rhs_dyn: Any,
) -> Any:
    del rev_static, rhs_static, rev_dyn, rhs_dyn
    solve_fn = eqx.combine(solve_dyn, solve_static)
    y0 = eqx.combine(y0_dyn, y0_static)
    args = eqx.combine(args_dyn, args_static)
    return solve_fn(t0, t1, y0, args)


def _backsolve_fwd(
    solve_static: Any,
    rev_static: Any,
    rhs_static: Any,
    y0_static: Any,
    args_static: Any,
    t0_p: Any,
    t1_p: Any,
    y0_p: Any,
    args_p: Any,
    solve_p: Any,
    rev_p: Any,
    rhs_p: Any,
) -> tuple[Any, tuple[Any, ...]]:
    del rev_static, rhs_static
    if any(
        bool(p.perturbed)
        for group in (solve_p, rev_p, rhs_p)
        for p in jax.tree_util.tree_leaves(group)
    ):
        raise ValueError(
            "BacksolveAdjoint requires differentiable parameters to be passed via "
            "args, not closed over in solve_primal, integrate_reverse, or rhs."
        )
    t0 = _normalize_array_leaf(t0_p.value)
    t1 = _normalize_array_leaf(t1_p.value)
    y0_dyn = jax.tree.map(lambda p: _normalize_array_leaf(p.value), y0_p)
    args_dyn = jax.tree.map(lambda p: _normalize_array_leaf(p.value), args_p)
    solve_dyn = jax.tree.map(lambda p: p.value, solve_p)
    rev_dyn = jax.tree.map(lambda p: p.value, rev_p)
    rhs_dyn = jax.tree.map(lambda p: p.value, rhs_p)

    solve_fn = eqx.combine(solve_dyn, solve_static)
    y0_full = eqx.combine(y0_dyn, y0_static)
    args_full = eqx.combine(args_dyn, args_static)
    saved_out = solve_fn(t0, t1, y0_full, args_full)

    t_dtype = np.dtype(jnp.result_type(t0.dtype, t1.dtype))
    records = (
        saved_out.records if isinstance(saved_out, _BacksolvePrimalOutput) else saved_out
    )
    ts_all, ys_all, valid_all, rec_info = _flatten_saved_outputs(
        records, y0_full, t_dtype
    )
    y0_pert = tuple(bool(p.perturbed) for p in jax.tree_util.tree_leaves(y0_p))
    args_pert = tuple(bool(p.perturbed) for p in jax.tree_util.tree_leaves(args_p))
    meta = _StaticCarry(
        (rec_info, y0_pert, args_pert, bool(t0_p.perturbed), bool(t1_p.perturbed))
    )
    residuals = (
        ts_all,
        ys_all,
        valid_all,
        t0,
        t1,
        y0_dyn,
        args_dyn,
        rev_dyn,
        rhs_dyn,
        meta,
    )
    return saved_out, residuals


def _prepare_sorted_backsolve_knots(
    t0_t: Array,
    direction: Array,
    ts_all: Array,
    ys_all: PyTree[Array],
    grad_ys_all: PyTree[Array],
    grad_ts_all: Array,
    valid_all: Array,
    y0_full: PyTree[Array],
    /,
) -> tuple[Array, Array, PyTree[Array], PyTree[Array], Array, Array]:
    effective_valid = valid_all & jnp.isfinite(ts_all)
    masked_ts = jnp.where(effective_valid, ts_all, t0_t)
    masked_ys = jax.tree.map(
        lambda y_arr, y0_l: jnp.where(
            _expand_leading_mask(effective_valid, y_arr.ndim),
            y_arr,
            jnp.broadcast_to(y0_l, y_arr.shape),
        ),
        ys_all,
        y0_full,
    )
    masked_grad_ys = jax.tree.map(
        lambda g_arr: jnp.where(
            _expand_leading_mask(effective_valid, g_arr.ndim),
            g_arr,
            jnp.zeros_like(g_arr),
        ),
        grad_ys_all,
    )
    masked_grad_ts = jnp.where(effective_valid, grad_ts_all, jnp.zeros_like(grad_ts_all))

    order = jnp.argsort(direction * masked_ts, stable=True)
    sorted_ts = masked_ts[order]
    sorted_ys = jax.tree.map(lambda a: a[order], masked_ys)
    sorted_grad_ys = jax.tree.map(lambda a: a[order], masked_grad_ys)
    sorted_grad_ts = masked_grad_ts[order]
    sorted_valid = effective_valid[order]
    prev_ts = jnp.concatenate((jnp.reshape(t0_t, (1,)), sorted_ts[:-1]), axis=0)
    return (
        sorted_ts,
        prev_ts,
        sorted_ys,
        sorted_grad_ys,
        sorted_grad_ts,
        sorted_valid,
    )


def _backsolve_bwd(
    solve_static: Any,
    rev_static: Any,
    rhs_static: Any,
    y0_static: Any,
    args_static: Any,
    residuals: tuple[Any, ...],
    ct_out: Any,
) -> tuple[Any, Any, Any, Any, None, None, None]:
    del solve_static
    (
        ts_all,
        ys_all,
        valid_all,
        t0,
        t1,
        y0_dyn,
        args_dyn,
        rev_dyn,
        rhs_dyn,
        meta,
    ) = residuals
    (rec_treedef, rec_specs), y0_pert, args_pert, t0_pert, t1_pert = meta.value
    y0_full = eqx.combine(y0_dyn, y0_static)
    t_dtype = ts_all.dtype

    records = ct_out.records if isinstance(ct_out, _BacksolvePrimalOutput) else ct_out
    grad_ts_all, grad_ys_all, any_active = _extract_cotangent_records(
        records, rec_treedef, rec_specs, y0_full, t_dtype
    )
    if not any_active or ts_all.shape[0] == 0:
        return (None, None, None, None, None, None, None)

    t0_t = t0.astype(t_dtype)
    t1_t = t1.astype(t_dtype)
    zero_t = jnp.asarray(0.0, dtype=t_dtype)
    direction = jnp.where(
        t1_t >= t0_t,
        jnp.asarray(1.0, dtype=t_dtype),
        jnp.asarray(-1.0, dtype=t_dtype),
    )
    (
        sorted_ts,
        prev_ts,
        sorted_ys,
        sorted_grad_ys,
        sorted_grad_ts,
        sorted_valid,
    ) = _prepare_sorted_backsolve_knots(
        t0_t, direction, ts_all, ys_all, grad_ys_all, grad_ts_all, valid_all, y0_full
    )

    args_inexact, _ = eqx.partition(args_dyn, eqx.is_inexact_array)
    args_full = eqx.combine(args_dyn, args_static)
    rev_fn = eqx.combine(rev_dyn, rev_static)
    init_carry = (
        y0_full,
        jax.tree.map(jnp.zeros_like, y0_full),
        jax.tree.map(jnp.zeros_like, args_inexact),
    )

    def _reverse_step(
        carry: tuple[PyTree[Array], PyTree[Array], Any],
        knot: tuple[Array, Array, PyTree[Array], PyTree[Array], Array],
    ) -> tuple[tuple[PyTree[Array], PyTree[Array], Any], None]:
        y_cur, a_y_cur, a_args_cur = carry
        t_hi, t_lo, y_knot, grad_y_knot, is_valid = knot
        a_y_acc = jax.tree.map(jnp.add, a_y_cur, grad_y_knot)
        seg = direction * (t_hi - t_lo)
        should_integrate = is_valid & (seg > zero_t)

        def _integrate(_: None) -> tuple[PyTree[Array], PyTree[Array], Any]:
            return rev_fn(t_hi, t_lo, (y_knot, a_y_acc, a_args_cur), args_full)

        def _skip(_: None) -> tuple[PyTree[Array], PyTree[Array], Any]:
            return y_cur, a_y_acc, a_args_cur

        def _integrate_masked(_: None) -> tuple[PyTree[Array], PyTree[Array], Any]:
            cand = _integrate(None)
            skip = _skip(None)
            cand_dyn, static = eqx.partition(cand, eqx.is_array)
            skip_dyn, _ = eqx.partition(skip, eqx.is_array)
            return eqx.combine(tree_where(should_integrate, cand_dyn, skip_dyn), static)

        return (
            jax.lax.cond(unvmap_any(should_integrate), _integrate_masked, _skip, None),
            None,
        )

    (_, final_a_y, final_a_args), _ = jax.lax.scan(
        _reverse_step,
        init_carry,
        (sorted_ts, prev_ts, sorted_ys, sorted_grad_ys, sorted_valid),
        reverse=True,
    )
    ct_t0, ct_t1 = _compute_endpoint_time_cotangents(
        t0_t,
        t1_t,
        y0_full,
        args_full,
        sorted_ts,
        sorted_ys,
        sorted_grad_ys,
        sorted_grad_ts,
        sorted_valid,
        final_a_y,
        rhs_dyn,
        rhs_static,
        t0_pert,
        t1_pert,
    )
    _, y0_dyn_def = jax.tree_util.tree_flatten(y0_dyn)
    ct_y0 = _restore_perturbed_tree(final_a_y, y0_pert, y0_dyn_def)
    ct_args = _restore_args_cotangent(args_dyn, final_a_args, args_pert)
    return (ct_t0, ct_t1, ct_y0, ct_args, None, None, None)


_backsolve_vjp.defvjp(_backsolve_fwd, _backsolve_bwd, symbolic_zeros=True)


def run_backsolve_adjoint(
    solve_primal: Callable[[Array, Array, PyTree[Array], Any], Any],
    integrate_reverse: Callable[
        [Array, Array, tuple[PyTree[Array], PyTree[Array], Any], Any],
        tuple[PyTree[Array], PyTree[Array], Any],
    ],
    t0: ArrayLike,
    t1: ArrayLike,
    y0: PyTree[Any],
    args: Any,
    /,
    *,
    rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]] | None = None,
) -> Any:
    """Run a primal ODE solve with continuous multi-``SubSaveAt`` reverse-time VJP.

    ``solve_primal(t0, t1, y0, args)`` returns an arbitrary PyTree of saved
    records (``BacksolveSaveRecord``, ``(ts, ys)``, or ``(ts, ys, valid)``).
    The backward pass flattens, masks, sorts, and scans all knots in reverse
    with checkpoint resets at every active segment and zero-length segment
    skipping for coincident knots.
    """
    if not callable(solve_primal):
        raise TypeError("solve_primal must be callable.")
    if not callable(integrate_reverse):
        raise TypeError("integrate_reverse must be callable.")
    if rhs is not None and not callable(rhs):
        raise TypeError("rhs must be callable or None.")

    t0_arr = _validate_real_scalar(t0, "t0")
    t1_arr = _validate_real_scalar(t1, "t1")
    t_dtype = jnp.result_type(t0_arr.dtype, t1_arr.dtype)
    t0_arr = t0_arr.astype(t_dtype)
    t1_arr = t1_arr.astype(t_dtype)
    y0_tree = validate_inexact_tree(y0, name="y0")
    args_norm = _normalize_tree(args)

    y0_dyn, y0_static = eqx.partition(y0_tree, eqx.is_array)
    args_dyn, args_static = eqx.partition(args_norm, eqx.is_array)
    args_inexact, _ = eqx.partition(args_dyn, eqx.is_inexact_array)

    solve_cc = eqx.filter_closure_convert(
        solve_primal, t0_arr, t1_arr, y0_tree, args_norm
    )
    aug_example = (y0_tree, y0_tree, args_inexact)
    rev_cc = eqx.filter_closure_convert(
        integrate_reverse, t1_arr, t0_arr, aug_example, args_norm
    )
    solve_dyn, solve_static = eqx.partition(solve_cc, eqx.is_array)
    rev_dyn, rev_static = eqx.partition(rev_cc, eqx.is_array)

    if rhs is None:
        rhs_dyn: Any = None
        rhs_static: Any = None
    else:
        rhs_cc = eqx.filter_closure_convert(rhs, t0_arr, y0_tree, args_norm)
        rhs_dyn, rhs_static = eqx.partition(rhs_cc, eqx.is_array)

    return _backsolve_vjp(
        solve_static,
        rev_static,
        rhs_static,
        y0_static,
        args_static,
        t0_arr,
        t1_arr,
        y0_dyn,
        args_dyn,
        solve_dyn,
        rev_dyn,
        rhs_dyn,
    )


# ---------------------------------------------------------------------------
# 5. ImplicitAdjoint execution helper
# ---------------------------------------------------------------------------


def _cumulative_splits(sizes: tuple[int, ...], /) -> list[int]:
    splits: list[int] = []
    acc = 0
    for sz in sizes[:-1]:
        acc += sz
        splits.append(acc)
    return splits


def _build_uniform_tree_packer(
    treedef: Any,
    shapes: tuple[tuple[int, ...], ...],
    sizes: tuple[int, ...],
    common_dtype: Any,
    /,
) -> tuple[Callable[[PyTree[Any]], Array], Callable[[Array], PyTree[Array]], ArraySpace]:
    total = sum(sizes)
    splits = _cumulative_splits(sizes)

    def _pack_uniform(tree: PyTree[Any]) -> Array:
        tree_leaves = jax.tree_util.tree_leaves(tree)
        if len(tree_leaves) == 1:
            return jnp.asarray(tree_leaves[0], dtype=common_dtype).reshape((total,))
        return jnp.concatenate(
            [
                jnp.asarray(leaf, dtype=common_dtype).reshape((sz,))
                for leaf, sz in zip(tree_leaves, sizes, strict=True)
            ],
            axis=0,
        )

    def _unpack_uniform(flat: Array) -> PyTree[Array]:
        if len(shapes) == 1:
            return jax.tree_util.tree_unflatten(treedef, [flat.reshape(shapes[0])])
        parts = jnp.split(flat, splits, axis=0)
        reshaped = [
            part.reshape(shape) for part, shape in zip(parts, shapes, strict=True)
        ]
        return jax.tree_util.tree_unflatten(treedef, reshaped)

    return _pack_uniform, _unpack_uniform, ArraySpace((total,), dtype=common_dtype)


def _build_real_split_tree_packer(
    treedef: Any,
    shapes: tuple[tuple[int, ...], ...],
    sizes: tuple[int, ...],
    dtypes: tuple[Any, ...],
    /,
) -> tuple[Callable[[PyTree[Any]], Array], Callable[[Array], PyTree[Array]], ArraySpace]:
    real_dtypes = tuple(np.empty((), dtype=dt).real.dtype for dt in dtypes)
    flat_dtype = np.result_type(*real_dtypes)
    is_cplx = tuple(np.issubdtype(dt, np.complexfloating) for dt in dtypes)
    real_sizes = tuple(2 * sz if c else sz for sz, c in zip(sizes, is_cplx, strict=True))
    total_real = sum(real_sizes)
    real_splits = _cumulative_splits(real_sizes)

    def _pack_mixed(tree: PyTree[Any]) -> Array:
        tree_leaves = jax.tree_util.tree_leaves(tree)
        chunks: list[Array] = []
        for leaf, sz, cplx in zip(tree_leaves, sizes, is_cplx, strict=True):
            arr = jnp.asarray(leaf)
            if cplx:
                chunks.append(jnp.real(arr).astype(flat_dtype).reshape((sz,)))
                chunks.append(jnp.imag(arr).astype(flat_dtype).reshape((sz,)))
            else:
                chunks.append(arr.astype(flat_dtype).reshape((sz,)))
        return jnp.concatenate(chunks, axis=0)

    def _unpack_mixed(flat: Array) -> PyTree[Array]:
        parts = jnp.split(flat, real_splits, axis=0) if real_splits else [flat]
        out: list[Array] = []
        for part, shape, sz, dt, r_dt, cplx in zip(
            parts, shapes, sizes, dtypes, real_dtypes, is_cplx, strict=True
        ):
            if cplx:
                re = part[:sz].astype(r_dt).reshape(shape)
                im = part[sz:].astype(r_dt).reshape(shape)
                out.append(jax.lax.complex(re, im))
            else:
                out.append(part.astype(dt).reshape(shape))
        return jax.tree_util.tree_unflatten(treedef, out)

    return _pack_mixed, _unpack_mixed, ArraySpace((total_real,), dtype=flat_dtype)


def _build_flat_tree_packer(
    template: PyTree[Array], /
) -> tuple[
    Callable[[PyTree[Any]], Array],
    Callable[[Array], PyTree[Array]],
    ArraySpace,
]:
    """Build invertible flat 1-D vector pack/unpack closures for ``custom_linear_solve``."""
    leaves, treedef = jax.tree_util.tree_flatten(template)
    shapes = tuple(leaf.shape for leaf in leaves)
    dtypes = tuple(leaf.dtype for leaf in leaves)
    sizes = tuple(leaf.size for leaf in leaves)
    if len(set(dtypes)) == 1:
        return _build_uniform_tree_packer(treedef, shapes, sizes, dtypes[0])
    return _build_real_split_tree_packer(treedef, shapes, sizes, dtypes)


def _solve_implicit_linear(
    action: Callable[[PyTree[Any]], PyTree[Any]],
    vec: PyTree[Any],
    space: AbstractVectorSpace,
    linear_policy: LinearSolvePolicy | None,
    /,
) -> PyTree[Array]:
    validated = space.validate(vec)
    leaves = jax.tree.leaves(validated)
    zero_rhs = jnp.asarray(True, dtype=jnp.bool_)
    for leaf in leaves:
        zero_rhs = zero_rhs & jnp.all(leaf == jnp.asarray(0.0, dtype=leaf.dtype))
    ones = jax.tree.map(jnp.ones_like, validated)
    safe_vec = tree_where(zero_rhs, ones, validated)
    operator = FunctionLinearOperator(
        action,
        source=space,
        target=space,
        closure_convert=False,
    )
    solved = linalg_solve(LinearSystem(operator), safe_vec, policy=linear_policy).value
    return tree_where(zero_rhs, space.zeros(), solved)


def _unpack_steady_state_result(
    raw: Any,
    y0_tree: PyTree[Array],
    /,
) -> tuple[PyTree[Array], Array, Any, str]:
    if isinstance(raw, SteadyStatePrimalResult):
        y_raw, t_raw, aux, kind = raw.y_star, raw.t_star, raw.aux, "result"
    elif isinstance(raw, tuple) and len(raw) == 2:
        y_raw, t_raw, aux, kind = raw[0], raw[1], None, "pair"
    elif isinstance(raw, tuple) and len(raw) == 3:
        y_raw, t_raw, aux, kind = raw[0], raw[1], raw[2], "triple"
    else:
        raise TypeError(
            "solve_primal must return SteadyStatePrimalResult, "
            "(y_star, t_star), or (y_star, t_star, aux)."
        )
    y_star = validate_inexact_tree(y_raw, name="y_star")
    _require_matching_dynamic(y0_tree, y_star, "steady-state y_star")
    t_star = _validate_real_scalar(t_raw, "t_star")
    return y_star, t_star, aux, kind


def run_implicit_steady_state(
    rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    solve_primal: Callable[[PyTree[Array], Any], Any],
    y0: PyTree[Any],
    args: Any,
    /,
    *,
    linear_policy: LinearSolvePolicy | None = None,
) -> Any:
    """Differentiate a steady-state temporal solve via the implicit function theorem.

    Evaluates ``solve_primal(y0, args)`` once on stopped-gradient inputs to find
    the equilibrium ``(y_star, t_star[, aux])`` (supporting unbounded
    ``max_steps=None``), then attaches exact forward (``jax.jvp``) and reverse
    (``jax.vjp``/``jax.grad``) implicit derivatives through
    ``rhs(stop_gradient(t_star), y, args) = 0`` solved via
    :func:`phydrax.linalg.solve`.
    """
    if not callable(rhs):
        raise TypeError("rhs must be callable.")
    if not callable(solve_primal):
        raise TypeError("solve_primal must be callable.")
    if linear_policy is not None and not isinstance(linear_policy, LinearSolvePolicy):
        raise TypeError("linear_policy must be a LinearSolvePolicy or None.")

    y0_tree = validate_inexact_tree(y0, name="y0")
    args_norm = _normalize_tree(args)
    y0_stopped = _stop_gradient_tree(y0_tree)
    args_stopped = _stop_gradient_tree(args_norm)

    primal_raw = solve_primal(y0_stopped, args_stopped)
    y_star, t_star, aux, return_kind = _unpack_steady_state_result(primal_raw, y0_tree)
    y_star_stopped = _stop_gradient_tree(y_star)
    t_star_stopped = jax.lax.stop_gradient(t_star)
    aux_stopped = _stop_gradient_tree(_normalize_tree(aux))
    aux_dyn, aux_static = eqx.partition(aux_stopped, eqx.is_array)
    pack_tree, unpack_tree, flat_space = _build_flat_tree_packer(y_star_stopped)

    def _residual(y_val: PyTree[Array]) -> PyTree[Array]:
        return rhs(t_star_stopped, y_val, args_norm)

    def _primal_fn(
        _residual_fn: Callable[[PyTree[Any]], PyTree[Any]],
        _guess: PyTree[Any],
    ) -> tuple[PyTree[Array], tuple[Array, Any]]:
        return y_star_stopped, (t_star_stopped, aux_dyn)

    def _solve_linear(
        action: Callable[[Array], Array],
        vec: Array,
    ) -> Array:
        return _solve_implicit_linear(action, vec, flat_space, linear_policy)

    def _tangent_solve(
        linearized: Callable[[PyTree[Any]], PyTree[Any]],
        right_hand_side: PyTree[Any],
    ) -> PyTree[Array]:
        # Pack PyTree RHS into one flat 1-D vector so partial-zero tangent leaves
        # in coupled systems never trip custom_linear_solve's transpose assertion.
        def _flat_linearized(flat_x: Array) -> Array:
            return pack_tree(linearized(unpack_tree(flat_x)))

        flat_sol = jax.lax.custom_linear_solve(
            _flat_linearized,
            pack_tree(right_hand_side),
            solve=_solve_linear,
            transpose_solve=_solve_linear,
        )
        return unpack_tree(flat_sol)

    y_diff, (t_out, aux_dyn_out) = custom_root(
        _residual,
        y0_stopped,
        _primal_fn,
        _tangent_solve,
        has_aux=True,
    )
    aux_out = eqx.combine(aux_dyn_out, aux_static)
    if return_kind == "result":
        return SteadyStatePrimalResult(y_star=y_diff, t_star=t_out, aux=aux_out)
    if return_kind == "pair":
        return y_diff, t_out
    return y_diff, t_out, aux_out


__all__ = [
    "AbstractTemporalAdjoint",
    "AdaptiveStepOutcome",
    "BacksolveAdjoint",
    "BacksolveSaveRecord",
    "ForwardModeAdjoint",
    "FrozenScheduleReplayAdjoint",
    "FrozenStepSchedule",
    "ImplicitAdjoint",
    "OnlineBinomialAdjoint",
    "SteadyStatePrimalResult",
    "backsolve_augmented_rhs",
    "run_backsolve_adjoint",
    "run_forward_mode_loop",
    "run_frozen_schedule_replay",
    "run_implicit_steady_state",
    "run_online_binomial_loop",
]
