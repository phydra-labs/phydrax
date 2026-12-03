#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native temporal adjoint policies and evidence dispatch for delay solvers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final, Literal, TypeAlias

import equinox as eqx
import numpy as np
from jax import Array

from .._fingerprint import canonical_fingerprint
from .._numerics._checkpointed_scan import (
    checkpointed_scan,
    CheckpointedScanMode,
    PreparedReplaySchedule,
)
from .._numerics._online_checkpoint import CheckpointBudgetStrategy
from .._validation import positive_integer
from ._delay_capabilities import BacksolveDelayAdjoint
from ._temporal_adjoint import (
    AbstractTemporalAdjoint,
    BacksolveAdjoint,
    ForwardModeAdjoint,
    FrozenScheduleReplayAdjoint,
    ImplicitAdjoint,
    OnlineBinomialAdjoint,
    run_online_binomial_loop,
)
from ._temporal_method import (
    TemporalDecisionSemantics,
    TemporalDifferentiationEvidence,
    TemporalEventSemantics,
    TemporalStochasticSemantics,
)


_INT32_MAX: int = np.iinfo(np.int32).max

DelayAdjointPolicy: TypeAlias = AbstractTemporalAdjoint | BacksolveDelayAdjoint
DelayAdjointRoute: TypeAlias = Literal[
    "online-binomial",
    "segmented",
    "frozen-replay",
    "forward",
    "backsolve-delay",
    "backsolve",
    "implicit",
]


def _validate_bool_flag(value: object, name: str, /) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool.")
    return value


def _validate_optional_positive_int32(value: int | None, name: str, /) -> int | None:
    if value is None:
        return None
    bound = positive_integer(value, name)
    if bound > _INT32_MAX:
        raise ValueError(f"{name} must not exceed {_INT32_MAX}, got {bound}.")
    return bound


@final
class CheckpointedDelayAdjoint(AbstractTemporalAdjoint):
    """Exact discrete online-binomial adjoint for native delay solves.

    Wraps :class:`OnlineBinomialAdjoint` so accepted delay-history buffers and
    numerical states are jointly checkpointed and rematerialized during reverse
    differentiation. Supports both bounded ``max_steps`` and unbounded
    ``max_steps=None`` when ``checkpoints >= 1`` is declared.
    """

    binomial: OnlineBinomialAdjoint
    adjoint_id: str = eqx.field(static=True)

    def __init__(
        self,
        checkpoints: int | None = None,
        budget_strategy: CheckpointBudgetStrategy = "sqrt",
    ) -> None:
        binomial = OnlineBinomialAdjoint(
            checkpoints=checkpoints,
            budget_strategy=budget_strategy,
        )
        self.binomial = binomial
        self.adjoint_id = canonical_fingerprint(
            {
                "kind": "delay-adjoint:checkpointed",
                "binomial": binomial.adjoint_id,
            }
        )

    @property
    def checkpoints(self) -> int | None:
        """Configured online checkpoint count, or ``None`` for automatic sizing."""
        return self.binomial.checkpoints

    @property
    def budget_strategy(self) -> CheckpointBudgetStrategy:
        """Automatic checkpoint sizing strategy when ``checkpoints is None``."""
        return self.binomial.budget_strategy

    def resolve_checkpoints(self, maximum_steps: int | None, /) -> int | None:
        """Resolve the online checkpoint slot count for ``maximum_steps``."""
        return self.binomial.resolve_checkpoints(maximum_steps)

    def run_loop(
        self,
        cond_fun: Callable[[Any], Any],
        step_fun: Callable[[Any, Any, Array], tuple[Any, Any]],
        init_state: Any,
        init_buffers: Any,
        /,
        *,
        max_steps: int | None = None,
    ) -> tuple[Any, Any]:
        """Execute a differentiable delay step loop with online binomial checkpointing."""
        return run_online_binomial_loop(
            cond_fun,
            step_fun,
            init_state,
            init_buffers,
            max_steps=max_steps,
            checkpoints=self.binomial.checkpoints,
            budget_strategy=self.binomial.budget_strategy,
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
        base = self.binomial.differentiation_evidence(
            adaptive=adaptive,
            has_event=has_event,
            event_aware=event_aware,
            stochastic=stochastic,
            maximum_steps=maximum_steps,
        )
        return TemporalDifferentiationEvidence(
            form=base.form,
            orientations=base.orientations,
            checkpointing=base.checkpointing,
            checkpoint_count=base.checkpoint_count,
            decision_semantics=base.decision_semantics,
            event_semantics=base.event_semantics,
            stochastic_semantics=base.stochastic_semantics,
            implementation_id=self.adjoint_id,
            verified=base.verified,
        )


@final
class SegmentedDelayAdjoint(AbstractTemporalAdjoint):
    """Device-side segmented delay differentiation policy.

    Combines intra-segment online binomial checkpointing
    (:class:`OnlineBinomialAdjoint`) with inter-segment rematerialized replay
    (:class:`FrozenScheduleReplayAdjoint` / :func:`checkpointed_scan`),
    enabling differentiable rolling-window delay solves across bounded segment
    counts under ``jax.jit``, ``jax.vmap``, and ``jax.grad``.
    """

    binomial: OnlineBinomialAdjoint
    replay: FrozenScheduleReplayAdjoint
    max_segments: int | None = eqx.field(static=True)
    adjoint_id: str = eqx.field(static=True)

    def __init__(
        self,
        checkpoints: int | None = None,
        segment_replay: CheckpointedScanMode = "block",
        *,
        max_segments: int | None = None,
        block_size: int | None = None,
        schedule: PreparedReplaySchedule | None = None,
        budget_strategy: CheckpointBudgetStrategy = "sqrt",
    ) -> None:
        binomial = OnlineBinomialAdjoint(
            checkpoints=checkpoints,
            budget_strategy=budget_strategy,
        )
        replay = FrozenScheduleReplayAdjoint(
            replay_mode=segment_replay,
            block_size=block_size,
            schedule=schedule,
        )
        segments = _validate_optional_positive_int32(max_segments, "max_segments")
        self.binomial = binomial
        self.replay = replay
        self.max_segments = segments
        self.adjoint_id = canonical_fingerprint(
            {
                "kind": "delay-adjoint:segmented",
                "binomial": binomial.adjoint_id,
                "replay": replay.adjoint_id,
                "max_segments": segments,
            }
        )

    @property
    def checkpoints(self) -> int | None:
        """Intra-segment online checkpoint slot count."""
        return self.binomial.checkpoints

    @property
    def budget_strategy(self) -> CheckpointBudgetStrategy:
        """Automatic intra-segment checkpoint sizing strategy."""
        return self.binomial.budget_strategy

    @property
    def segment_replay(self) -> CheckpointedScanMode:
        """Inter-segment rematerialization mode for ``checkpointed_scan``."""
        return self.replay.replay_mode

    @property
    def block_size(self) -> int | None:
        """Optional explicit block size for ``segment_replay='block'``."""
        return self.replay.block_size

    @property
    def schedule(self) -> PreparedReplaySchedule | None:
        """Optional prepared schedule for ``segment_replay='scheduled'``."""
        return self.replay.schedule

    def resolve_checkpoints(self, maximum_steps: int | None, /) -> int | None:
        """Resolve intra-segment checkpoint slots for ``maximum_steps``."""
        return self.binomial.resolve_checkpoints(maximum_steps)

    def resolve_block_size(self, num_segments: int, /) -> int | None:
        """Resolve the inter-segment block size for ``num_segments``."""
        return self.replay.resolve_block_size(num_segments)

    def run_segment_loop(
        self,
        cond_fun: Callable[[Any], Any],
        step_fun: Callable[[Any, Any, Array], tuple[Any, Any]],
        init_state: Any,
        init_buffers: Any,
        /,
        *,
        max_steps: int | None = None,
    ) -> tuple[Any, Any]:
        """Run one intra-segment step loop with online binomial checkpointing."""
        return run_online_binomial_loop(
            cond_fun,
            step_fun,
            init_state,
            init_buffers,
            max_steps=max_steps,
            checkpoints=self.binomial.checkpoints,
            budget_strategy=self.binomial.budget_strategy,
        )

    def run_segment_scan(
        self,
        body: Callable[[Any, Any], tuple[Any, Any]],
        initial: Any,
        xs: Any,
        /,
        *,
        length: int,
    ) -> tuple[Any, Any]:
        """Run the outer device-side segment scan with declared rematerialization."""
        resolved_length = positive_integer(length, "length")
        resolved_block = self.replay.resolve_block_size(resolved_length)
        return checkpointed_scan(
            body,
            initial,
            xs,
            length=resolved_length,
            mode=self.replay.replay_mode,
            block_size=resolved_block,
            schedule=self.replay.schedule,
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
        inner = self.binomial.differentiation_evidence(
            adaptive=adaptive,
            has_event=has_event,
            event_aware=event_aware,
            stochastic=stochastic,
            maximum_steps=maximum_steps,
        )
        outer_bound = (
            self.max_segments if self.max_segments is not None else maximum_steps
        )
        outer = self.replay.differentiation_evidence(
            adaptive=adaptive,
            has_event=has_event,
            event_aware=event_aware,
            stochastic=stochastic,
            maximum_steps=outer_bound,
        )
        checkpoint_count = (
            inner.checkpoint_count
            if inner.checkpoint_count is not None
            else outer.checkpoint_count
        )
        return TemporalDifferentiationEvidence(
            form="discretize-then-optimize",
            orientations=("reverse",),
            checkpointing=outer.checkpointing,
            checkpoint_count=checkpoint_count,
            decision_semantics=outer.decision_semantics,
            event_semantics=outer.event_semantics,
            stochastic_semantics=outer.stochastic_semantics,
            implementation_id=self.adjoint_id,
            verified=inner.verified and outer.verified,
        )


def resolve_delay_adjoint(adjoint: DelayAdjointPolicy | None, /) -> DelayAdjointPolicy:
    """Resolve and validate the differentiation policy for a native delay solve."""
    if adjoint is None:
        return CheckpointedDelayAdjoint()
    if isinstance(adjoint, (AbstractTemporalAdjoint, BacksolveDelayAdjoint)):
        return adjoint
    raise TypeError(
        "Delay adjoint must be an AbstractTemporalAdjoint, BacksolveDelayAdjoint, or None."
    )


def delay_adjoint_route(adjoint: DelayAdjointPolicy, /) -> DelayAdjointRoute:
    """Classify a validated delay adjoint into its canonical execution route."""
    if isinstance(adjoint, (CheckpointedDelayAdjoint, OnlineBinomialAdjoint)):
        return "online-binomial"
    if isinstance(adjoint, SegmentedDelayAdjoint):
        return "segmented"
    if isinstance(adjoint, BacksolveDelayAdjoint):
        return "backsolve-delay"
    if isinstance(adjoint, FrozenScheduleReplayAdjoint):
        return "frozen-replay"
    if isinstance(adjoint, ForwardModeAdjoint):
        return "forward"
    if isinstance(adjoint, BacksolveAdjoint):
        return "backsolve"
    if isinstance(adjoint, ImplicitAdjoint):
        return "implicit"
    raise TypeError(
        f"Unsupported delay adjoint type {type(adjoint).__name__}; expected a canonical "
        "native temporal adjoint or BacksolveDelayAdjoint."
    )


def delay_differentiation_evidence(
    adjoint: DelayAdjointPolicy,
    /,
    *,
    adaptive: bool,
    has_event: bool = False,
    event_aware: bool = False,
    stochastic: bool = False,
    maximum_steps: int | None = None,
    neutral: bool = False,
    state_dependent: bool = False,
) -> TemporalDifferentiationEvidence:
    """Emit canonical differentiation evidence for any supported delay adjoint policy."""
    adaptive_ = _validate_bool_flag(adaptive, "adaptive")
    has_event_ = _validate_bool_flag(has_event, "has_event")
    event_aware_ = _validate_bool_flag(event_aware, "event_aware")
    stochastic_ = _validate_bool_flag(stochastic, "stochastic")
    neutral_ = _validate_bool_flag(neutral, "neutral")
    state_dep_ = _validate_bool_flag(state_dependent, "state_dependent")
    max_steps = _validate_optional_positive_int32(maximum_steps, "maximum_steps")

    if isinstance(adjoint, AbstractTemporalAdjoint):
        return adjoint.differentiation_evidence(
            adaptive=adaptive_,
            has_event=has_event_,
            event_aware=event_aware_,
            stochastic=stochastic_,
            maximum_steps=max_steps,
        )
    if isinstance(adjoint, BacksolveDelayAdjoint):
        decision: TemporalDecisionSemantics = (
            "frozen-adaptive-schedule" if adaptive_ else "fixed-grid"
        )
        event_sem: TemporalEventSemantics = "unsupported" if has_event_ else "none"
        stoch_sem: TemporalStochasticSemantics = (
            "fixed-realization-pathwise" if stochastic_ else "deterministic"
        )
        return TemporalDifferentiationEvidence(
            form="optimize-then-discretize",
            orientations=("reverse",),
            checkpointing="bounded-rematerialization",
            checkpoint_count=adjoint.checkpoints,
            decision_semantics=decision,
            event_semantics=event_sem,
            stochastic_semantics=stoch_sem,
            implementation_id=adjoint.adjoint_id,
            verified=(
                not has_event_ and not stochastic_ and not neutral_ and not state_dep_
            ),
        )
    raise TypeError(
        "adjoint must be an AbstractTemporalAdjoint or BacksolveDelayAdjoint."
    )


__all__ = [
    "CheckpointedDelayAdjoint",
    "DelayAdjointPolicy",
    "DelayAdjointRoute",
    "SegmentedDelayAdjoint",
    "delay_adjoint_route",
    "delay_differentiation_evidence",
    "resolve_delay_adjoint",
]
