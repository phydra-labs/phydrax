#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from .._fingerprint import canonical_fingerprint
from .._frozendict import frozendict
from .._sampling._addressing import derive_key, SampleAddress
from .._strict import StrictModule
from .._trainable import partition_parameters, require_parameter_roles
from .._training import TrainingProgress
from ..domain import DomainFunction
from ..enforcement import EnforcementState
from ..optim._update_alignment import ConflictFreeUpdateStatistics
from ..sampling.collocation import CausalTimeSlabSchedule
from ._functional_gradient import ConflictFreeOptaxState
from ._functional_training import FunctionalTrainingPlan, FunctionalTrainingState


class FunctionalWindowAdapter(StrictModule):
    """Typed equation-specific bridge for one sequence of physical time windows."""

    __strict_abstract__ = True

    adapter_id: eqx.AbstractVar[str]

    @abc.abstractmethod
    def build_solver(
        self,
        previous_solver: Any,
        window_index: int,
        bounds: tuple[Array, Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
        /,
    ) -> Any:
        raise NotImplementedError

    @abc.abstractmethod
    def terminal_fields(
        self,
        solver: Any,
        window_index: int,
        bounds: tuple[Array, Array],
        /,
    ) -> Mapping[str, DomainFunction]:
        raise NotImplementedError

    @abc.abstractmethod
    def seam_metrics(
        self,
        previous_terminal: Mapping[str, DomainFunction],
        current_solver: Any,
        window_index: int,
        bounds: tuple[Array, Array],
        /,
    ) -> Mapping[str, Array]:
        raise NotImplementedError

    def build_window(
        self,
        previous_solver: Any,
        window_index: int,
        bounds: tuple[Array, Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
        /,
    ) -> tuple[Any, Any]:
        """Build the next window solver and optional stack-local window context."""
        return (
            self.build_solver(previous_solver, window_index, bounds, previous_terminal),
            None,
        )

    def seam_metrics_with_context(
        self,
        previous_terminal: Mapping[str, DomainFunction],
        current_solver: Any,
        window_index: int,
        bounds: tuple[Array, Array],
        window_context: Any,
        /,
    ) -> Mapping[str, Array]:
        """Compute seam metrics using optional stack-local context from `build_window`."""
        del window_context
        return self.seam_metrics(
            previous_terminal,
            current_solver,
            window_index,
            bounds,
        )


class FunctionalTimeWindowPlan(StrictModule):
    """Causal host orchestration over explicit physical time windows."""

    schedule: CausalTimeSlabSchedule
    adapter: FunctionalWindowAdapter
    optimizer: Callable[[int], Any] = eqx.field(static=True)
    training: Callable[[int], FunctionalTrainingPlan | None] = eqx.field(static=True)
    steps: tuple[int, ...] = eqx.field(static=True)
    transfer_optimizer_state: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        schedule: CausalTimeSlabSchedule,
        adapter: FunctionalWindowAdapter,
        optimizer: Callable[[int], Any],
        /,
        *,
        steps: int | Sequence[int],
        training: FunctionalTrainingPlan
        | Callable[[int], FunctionalTrainingPlan | None]
        | None = None,
        transfer_optimizer_state: bool = False,
        plan_id: str | None = None,
    ) -> None:
        if not isinstance(schedule, CausalTimeSlabSchedule):
            raise TypeError("schedule must be a CausalTimeSlabSchedule.")
        if not isinstance(adapter, FunctionalWindowAdapter):
            raise TypeError("adapter must implement FunctionalWindowAdapter.")
        if not callable(optimizer):
            raise TypeError("optimizer must be a callable window factory.")
        counts = (
            tuple(int(steps) for _ in range(schedule.slab_count))
            if isinstance(steps, int)
            else tuple(steps)
        )
        if len(counts) != schedule.slab_count or any(value < 1 for value in counts):
            raise ValueError("steps must provide one positive count per window.")
        if training is None:
            training_factory = lambda index: None
        elif isinstance(training, FunctionalTrainingPlan):
            training_factory = lambda index, value=training: value
        elif callable(training):
            training_factory = training
        else:
            raise TypeError("training must be a plan, callable, or None.")
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "functional-time-windows",
                    "schedule": schedule.schedule_id,
                    "adapter": adapter.adapter_id,
                    "steps": counts,
                    "transfer_optimizer_state": bool(transfer_optimizer_state),
                }
            )
            if plan_id is None
            else str(plan_id)
        )
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.schedule = schedule
        self.adapter = adapter
        self.optimizer = optimizer
        self.training = training_factory
        self.steps = counts
        self.transfer_optimizer_state = bool(transfer_optimizer_state)
        self.plan_id = identifier


class FunctionalTimeWindowResult(StrictModule):
    solvers: tuple[Any, ...]
    terminal_fields: tuple[frozendict[str, DomainFunction], ...]
    seam_metrics: tuple[frozendict[str, Array], ...]
    boundaries: Array
    successful: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        solvers: Sequence[Any],
        terminal_fields: Sequence[Mapping[str, DomainFunction]],
        seam_metrics: Sequence[Mapping[str, Array]],
        boundaries: Array,
        /,
        *,
        plan_id: str,
    ) -> None:
        solvers_ = tuple(solvers)
        terminals = tuple(frozendict(value) for value in terminal_fields)
        seams = tuple(frozendict(value) for value in seam_metrics)
        if not solvers_ or len(terminals) != len(solvers_):
            raise ValueError("Time-window solvers and terminal fields must align.")
        expected_seams = max(len(solvers_) - 1, 0)
        if len(seams) != expected_seams:
            raise ValueError("Time-window seam metrics have an invalid count.")
        finite = all(
            bool(jnp.all(jnp.isfinite(value)))
            for metrics in seams
            for value in metrics.values()
        )
        self.solvers = solvers_
        self.terminal_fields = terminals
        self.seam_metrics = seams
        self.boundaries = jnp.asarray(boundaries)
        self.successful = jnp.asarray(finite)
        self.plan_id = str(plan_id)

    def solver_at(self, time: Array, /) -> Any:
        value = jnp.asarray(time)
        if value.shape != ():
            raise ValueError("Window queries require one scalar physical time.")
        time_host = float(jax.device_get(value))
        boundaries = tuple(float(value) for value in jax.device_get(self.boundaries))
        if time_host < boundaries[0] or time_host > boundaries[-1]:
            raise ValueError("Window query lies outside the trained physical support.")
        index = min(
            sum(time_host >= boundary for boundary in boundaries[1:-1]),
            len(self.solvers) - 1,
        )
        return self.solvers[index]


def _congruent(left: Any, right: Any, /) -> bool:
    return jax.tree.structure(left) == jax.tree.structure(right) and all(
        (tuple(a.shape), a.dtype) == (tuple(b.shape), b.dtype)
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True)
        if eqx.is_array(a) and eqx.is_array(b)
    )


_WINDOW_ROOT_ADDRESS = SampleAddress("functional-windows", "window", role="root")


def _transfer_training_state(
    source: Any,
    target: Any,
    training: FunctionalTrainingPlan,
    index: int,
    /,
) -> tuple[Any, bool]:
    """Carry the source window's kernel state into the next window's solver.

    The next window trains the functions its adapter built (parameters and
    model state), resuming the source's update-rule state and target parameters;
    per-run alignment evidence and enforcement state restart for the new window.
    Its root key is
    the source key addressed by window index and its cursors restart, so every
    window draws distinct realizations. When the functions' PARAMETER or
    MODEL_STATE lanes are not congruent with the source's, the window starts a
    fresh run instead (`False`).
    """
    state = source.training_state
    if state is None:
        raise ValueError(
            "Optimizer-state transfer requires a source FunctionalTrainingPlan."
        )
    parameters, model_state, _ = partition_parameters(target.functions)
    kernel_state = state.kernel_state
    if not (
        _congruent(kernel_state.parameters, parameters)
        and _congruent(kernel_state.model_state, model_state)
    ):
        return target, False
    rule_state = kernel_state.rule_state
    if (
        isinstance(rule_state, ConflictFreeOptaxState)
        and rule_state.statistics is not None
    ):
        # Alignment evidence is per run: each window restarts its statistics.
        rule_state = ConflictFreeOptaxState(
            rule_state.optimizer_state,
            ConflictFreeUpdateStatistics.zeros(
                rule_state.statistics.correction_norm_sum.dtype
            ),
            jax.tree.map(jnp.zeros_like, rule_state.result),
        )
    zero = jnp.zeros((), dtype=jnp.int32)
    transferred_kernel_state = dataclasses.replace(
        kernel_state,
        parameters=parameters,
        model_state=model_state,
        pending_model_state=model_state,
        rule_state=rule_state,
        root_key=derive_key(kernel_state.root_key, _WINDOW_ROOT_ADDRESS, index),
        attempt_cursor=zero,
        accepted_cursor=zero,
        microstep=zero,
        consecutive_rejections=zero,
        finite_rejections=zero,
        nonfinite_rejections=zero,
        accepted_boundary=jnp.asarray(True),
    )
    enforcement_state = (
        EnforcementState(target.functions)
        if target.enforcement is not None and target.enforcement.realization_specs
        else None
    )
    transferred = FunctionalTrainingState(
        current_functions=target.functions,
        best_functions=target.functions,
        previous_functions=None,
        kernel_state=transferred_kernel_state,
        kernel_checkpoint_id=state.kernel_checkpoint_id,
        enforcement_state=enforcement_state,
        pseudo_inverse_steps=(),
        term_multipliers=(),
        previous_gradient=None,
        progress=TrainingProgress(),
        run_id=training.plan_id,
        gradient_accumulation=state.gradient_accumulation,
        training_seconds=state.training_seconds,
        resumed_from_step=0,
    )
    return (
        eqx.tree_at(
            lambda solver: solver.training_state,
            target,
            transferred,
            is_leaf=lambda value: value is None,
        ),
        True,
    )


def train_functional_time_windows(
    solver: Any,
    plan: FunctionalTimeWindowPlan,
    /,
) -> FunctionalTimeWindowResult:
    """Train ordered windows while propagating explicit terminal fields."""
    if not isinstance(plan, FunctionalTimeWindowPlan):
        raise TypeError("plan must be a FunctionalTimeWindowPlan.")
    current = solver
    previous_terminal = None
    trained = []
    terminals = []
    seams = []
    for index in range(plan.schedule.slab_count):
        bounds = plan.schedule.bounds(index)
        built, window_context = plan.adapter.build_window(
            current,
            index,
            bounds,
            previous_terminal,
        )
        training = plan.training(index)
        if training is not None and not isinstance(training, FunctionalTrainingPlan):
            raise TypeError("Window training factory returned an invalid plan.")
        if plan.transfer_optimizer_state and training is None:
            raise ValueError(
                "Optimizer-state transfer requires a FunctionalTrainingPlan for every window."
            )
        require_parameter_roles(
            built.functions,
            context=f"train_functional_time_windows (window {index})",
        )
        optimizer = plan.optimizer(index)
        transferred = False
        if plan.transfer_optimizer_state and index > 0 and training is not None:
            built, transferred = _transfer_training_state(
                current,
                built,
                training,
                index,
            )
        current = built.solve(
            num_iter=plan.steps[index],
            optim=optimizer,
            training=training,
            resume=transferred,
        )
        terminal = frozendict(plan.adapter.terminal_fields(current, index, bounds))
        if not terminal or any(
            not isinstance(value, DomainFunction) for value in terminal.values()
        ):
            raise TypeError("Window terminal fields must be named DomainFunction values.")
        if previous_terminal is not None:
            seams.append(
                frozendict(
                    plan.adapter.seam_metrics_with_context(
                        previous_terminal,
                        current,
                        index,
                        bounds,
                        window_context,
                    )
                )
            )
        trained.append(current)
        terminals.append(terminal)
        previous_terminal = terminal
    return FunctionalTimeWindowResult(
        trained,
        terminals,
        seams,
        plan.schedule.boundaries,
        plan_id=plan.plan_id,
    )


__all__ = [
    "FunctionalTimeWindowPlan",
    "FunctionalTimeWindowResult",
    "FunctionalWindowAdapter",
    "train_functional_time_windows",
]
