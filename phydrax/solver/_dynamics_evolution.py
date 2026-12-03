#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..dynamics import (
    AbstractDifferentiableEvolution,
    AbstractInputPolicy,
    ContinuousSystem,
    EVOLUTION_BACKEND_FAILED,
    EVOLUTION_NONFINITE,
    EVOLUTION_OUTSIDE_GEOMETRY,
    EVOLUTION_SUCCESS,
    EvolutionStep,
    EvolutionTangentStep,
)
from ..linalg import ArraySpace, prepare_linearization, PreparedLinearization
from ..typing import checked
from ._differential import DifferentialProblem, DifferentialSolution
from ._differential_solve import NativeEventInput, solve_differential
from ._geometric import AbstractGeometricSolver
from ._hybrid_event import HybridEventPlan, HybridGuardPlan
from ._temporal_adjoint import (
    AbstractTemporalAdjoint,
    BacksolveAdjoint,
    FrozenScheduleReplayAdjoint,
    OnlineBinomialAdjoint,
)
from ._temporal_controllers import (
    AbstractDifferentialStepController,
    ClipStepSizeController,
    ConstantStepSize,
    PIDController,
    StepTo,
)
from ._temporal_events import (
    DifferentialEvent,
    DifferentialEventCondition,
    SteadyStateCondition,
)
from ._temporal_method import (
    configuration_id,
    temporal_differentiation_evidence,
    TemporalDifferentiationEvidence,
)
from ._temporal_solvers import AbstractAdaptiveTemporalSolver, AbstractTemporalSolver
from ._temporal_status import TemporalStatus


_DEFAULT_UNBOUNDED_CHECKPOINTS = 64


def _identifier(value: str | None, default: str, owner: str, /) -> str:
    resolved = default if value is None else value
    if not isinstance(resolved, str) or not resolved:
        raise ValueError(f"{owner} must be a non-empty string or None.")
    return resolved


def _normalize_evolution_event(event: NativeEventInput, /) -> DifferentialEvent | None:
    if event is None or isinstance(event, DifferentialEvent):
        return event
    if isinstance(event, HybridGuardPlan):
        return DifferentialEvent(DifferentialEventCondition.from_guard_plan(event))
    if isinstance(event, (DifferentialEventCondition, SteadyStateCondition)):
        return DifferentialEvent(event)
    raise TypeError(
        "event must be DifferentialEvent, DifferentialEventCondition, "
        f"HybridGuardPlan, SteadyStateCondition, or None; got {type(event).__name__}."
    )


def _validate_input_policy(
    system: ContinuousSystem,
    input_policy: AbstractInputPolicy | None,
    /,
) -> None:
    if (system.input_layout is None) != (input_policy is None):
        raise ValueError(
            "ContinuousEvolution requires exactly one input policy for an "
            "input-driven system."
        )
    if input_policy is not None:
        system_input_layout = system.input_layout
        if system_input_layout is None:
            raise RuntimeError("Input-driven system is missing its input layout.")
        if input_policy.input_layout.layout_id != system_input_layout.layout_id:
            raise ValueError("Input policy and system input layouts must match exactly.")


def _validate_numerics(
    rtol: float,
    atol: float,
    max_steps: int | None,
    dt0: ArrayLike | None,
    /,
) -> tuple[float, float, int | None, Array | None]:
    relative_tolerance = float(rtol)
    absolute_tolerance = float(atol)
    if (
        not np.isfinite((relative_tolerance, absolute_tolerance)).all()
        or relative_tolerance <= 0.0
        or absolute_tolerance <= 0.0
    ):
        raise ValueError("rtol and atol must be finite and positive.")
    step_limit = None if max_steps is None else int(max_steps)
    if step_limit is not None and step_limit < 1:
        raise ValueError("max_steps must be positive or None.")
    initial_step = None if dt0 is None else jnp.asarray(dt0)
    if initial_step is not None and (
        initial_step.shape != () or not bool(jnp.isfinite(initial_step))
    ):
        raise ValueError("dt0 must be a finite scalar or None.")
    return relative_tolerance, absolute_tolerance, step_limit, initial_step


def _uses_physical_clock(
    controller: AbstractDifferentialStepController | None,
    event: DifferentialEvent | None,
    /,
) -> bool:
    if event is not None:
        return True
    if controller is None:
        return False
    if isinstance(controller, (StepTo, ClipStepSizeController)):
        return True
    if isinstance(controller, ConstantStepSize):
        return controller.step_ts is not None or controller.jump_ts is not None
    if isinstance(controller, PIDController):
        return (
            controller.step_ts is not None
            or controller.jump_ts is not None
            or controller.dtmin is not None
            or controller.dtmax is not None
        )
    return True


def _remap_clock_targets(
    targets: Array | None,
    source_time: Array,
    backward: Array,
    /,
) -> Array | None:
    if targets is None:
        return None
    t_arr = targets.astype(source_time.dtype)
    forward_s = t_arr - source_time
    backward_s = (source_time - t_arr)[::-1]
    return jnp.where(backward, backward_s, forward_s).astype(jnp.float64)


def _remap_physical_controller(
    controller: AbstractDifferentialStepController | None,
    source_time: Array,
    backward: Array,
    /,
) -> AbstractDifferentialStepController | None:
    if controller is None:
        return None
    if isinstance(controller, StepTo):
        return eqx.tree_at(
            lambda c: (c.ts, c.jump_ts),
            controller,
            (
                _remap_clock_targets(controller.ts, source_time, backward),
                _remap_clock_targets(controller.jump_ts, source_time, backward),
            ),
            is_leaf=lambda x: x is None,
        )
    if isinstance(controller, (ConstantStepSize, PIDController)):
        if controller.step_ts is None and controller.jump_ts is None:
            return controller
        return eqx.tree_at(
            lambda c: (c.step_ts, c.jump_ts),
            controller,
            (
                _remap_clock_targets(controller.step_ts, source_time, backward),
                _remap_clock_targets(controller.jump_ts, source_time, backward),
            ),
            is_leaf=lambda x: x is None,
        )
    if isinstance(controller, ClipStepSizeController):
        inner = _remap_physical_controller(controller.controller, source_time, backward)
        return eqx.tree_at(
            lambda c: (c.controller, c.step_ts, c.jump_ts),
            controller,
            (
                inner,
                _remap_clock_targets(controller.step_ts, source_time, backward),
                _remap_clock_targets(controller.jump_ts, source_time, backward),
            ),
            is_leaf=lambda x: x is None,
        )
    return controller


def _wrap_physical_callback(
    fn: Callable[[Array, Any, Any], Any],
    /,
    *,
    scale_by_direction: bool = False,
) -> Callable[[Array, Any, tuple[Any, Array, Array]], Any]:
    def wrapped(
        elapsed: Array,
        state: Any,
        packed_args: tuple[Any, Array, Array],
    ) -> Any:
        user_args, source_time, direction = packed_args
        physical_time = source_time + direction * elapsed.astype(source_time.dtype)
        value = fn(physical_time, state, user_args)
        if scale_by_direction:
            return direction.astype(jnp.asarray(value).dtype) * value
        return value

    return wrapped


def _remap_hybrid_event_plan(plan: HybridEventPlan, /) -> HybridEventPlan:
    guard_plan = HybridGuardPlan(
        _wrap_physical_callback(plan.guard_plan.guard),
        direction=plan.guard_plan.direction,
        priority=plan.guard_plan.priority,
        terminal=plan.guard_plan.terminal,
        guard_id=plan.guard_plan.guard_id,
    )
    return HybridEventPlan(
        guard_plan,
        _wrap_physical_callback(plan.reset),
        _wrap_physical_callback(plan.vector_field_before, scale_by_direction=True),
        _wrap_physical_callback(plan.vector_field_after, scale_by_direction=True),
        competing_guards=tuple(
            _wrap_physical_callback(comp) for comp in plan.competing_guards
        ),
        grazing_tolerance=plan.grazing_tolerance,
        event_tolerance=plan.event_tolerance,
        bisection_iterations=plan.bisection_iterations,
        dense_diagnostics=plan.dense_diagnostics,
        max_dense_dimension=plan.max_dense_dimension,
        plan_id=plan.plan_id,
    )


def _remap_event_condition(
    condition: DifferentialEventCondition | SteadyStateCondition,
    /,
) -> DifferentialEventCondition | SteadyStateCondition:
    if isinstance(condition, SteadyStateCondition):
        return condition
    mapped_reset = (
        None if condition.reset is None else _wrap_physical_callback(condition.reset)
    )
    mapped_hybrid = (
        None
        if condition.hybrid_plan is None
        else _remap_hybrid_event_plan(condition.hybrid_plan)
    )
    return DifferentialEventCondition(
        _wrap_physical_callback(condition.guard),
        direction=condition.direction,
        priority=condition.priority,
        terminal=condition.terminal,
        reset=mapped_reset,
        hybrid_plan=mapped_hybrid,
        condition_id=condition.condition_id,
    )


def _remap_physical_event(event: DifferentialEvent | None, /) -> DifferentialEvent | None:
    if event is None:
        return None
    mapped_conditions = jax.tree.map(
        _remap_event_condition,
        event.conditions,
        is_leaf=lambda node: isinstance(
            node, (DifferentialEventCondition, SteadyStateCondition)
        ),
    )
    return DifferentialEvent(
        mapped_conditions,
        root_method=event.root_method,
        root_termination=event.root_termination,
        simultaneous_tolerance=event.simultaneous_tolerance,
        grazing_tolerance=event.grazing_tolerance,
        minimum_event_separation=event.minimum_event_separation,
        maximum_events=event.maximum_events,
    )


def _resolve_time_dtype(source: Array, target: Array, state: Array, /) -> np.dtype[Any]:
    source_floating = jnp.issubdtype(source.dtype, jnp.floating)
    target_floating = jnp.issubdtype(target.dtype, jnp.floating)
    if source_floating and target_floating:
        return np.dtype(jnp.result_type(source.dtype, target.dtype))
    if source_floating:
        return np.dtype(source.dtype)
    if target_floating:
        return np.dtype(target.dtype)
    if jnp.issubdtype(state.dtype, jnp.inexact):
        return np.dtype(jnp.finfo(state.dtype).dtype)
    return np.dtype(jnp.float64)


def _rescaled_initial_step(dt0: Array | None, span: Array, /) -> Array | None:
    if dt0 is None:
        return None
    abs_span = jnp.abs(span)
    zero = jnp.asarray(0.0, dtype=abs_span.dtype)
    one = jnp.asarray(1.0, dtype=abs_span.dtype)
    nonzero = abs_span > zero
    safe_span = jnp.where(nonzero, abs_span, one)
    dt0_mag = jnp.abs(dt0.astype(abs_span.dtype))
    return jax.lax.stop_gradient(jnp.where(nonzero, dt0_mag / safe_span, one))


def _resolve_evolution_adjoint(
    adjoint: AbstractTemporalAdjoint | None,
    /,
    *,
    adaptive: bool,
    has_event: bool,
    max_steps: int | None,
) -> tuple[AbstractTemporalAdjoint, TemporalDifferentiationEvidence]:
    if adjoint is None:
        selected: AbstractTemporalAdjoint = (
            FrozenScheduleReplayAdjoint()
            if max_steps is not None
            else OnlineBinomialAdjoint(checkpoints=_DEFAULT_UNBOUNDED_CHECKPOINTS)
        )
    else:
        selected = adjoint
    if isinstance(selected, FrozenScheduleReplayAdjoint) and max_steps is None:
        raise ValueError(
            "FrozenScheduleReplayAdjoint requires a bounded max_steps (got None)."
        )
    if isinstance(selected, BacksolveAdjoint) and has_event:
        raise ValueError("BacksolveAdjoint does not support event termination or resets.")
    evidence = temporal_differentiation_evidence(
        selected,
        adaptive=adaptive,
        has_event=has_event,
        event_aware=has_event,
        stochastic=False,
        maximum_steps=max_steps,
    )
    return selected, evidence


@final
class ContinuousEvolution(AbstractDifferentiableEvolution):
    """Deterministic continuous-system evolution through the native temporal solver."""

    system: ContinuousSystem
    input_policy: AbstractInputPolicy | None
    solver: AbstractTemporalSolver | None
    stepsize_controller: AbstractDifferentialStepController | None
    adjoint: AbstractTemporalAdjoint
    differentiation: TemporalDifferentiationEvidence
    dt0: Array | None
    event: DifferentialEvent | None
    evolution_id: str = eqx.field(static=True)
    method_id: str = eqx.field(static=True)
    backend_id: str = eqx.field(static=True)
    discretization_id: str = eqx.field(static=True)
    approximation_id: str = eqx.field(static=True)
    tangent_method_id: str = eqx.field(static=True)
    eventful: bool = eqx.field(static=True)
    stochastic: bool = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    max_steps: int | None = eqx.field(static=True)

    @checked
    def __init__(
        self,
        system: ContinuousSystem,
        /,
        *,
        input_policy: AbstractInputPolicy | None = None,
        solver: AbstractTemporalSolver | None = None,
        stepsize_controller: AbstractDifferentialStepController | None = None,
        adjoint: AbstractTemporalAdjoint | None = None,
        dt0: ArrayLike | None = None,
        event: NativeEventInput = None,
        rtol: float = 1.0e-6,
        atol: float = 1.0e-8,
        max_steps: int | None = 4096,
        evolution_id: str | None = None,
    ) -> None:
        _validate_input_policy(system, input_policy)
        relative_tolerance, absolute_tolerance, step_limit, initial_step = (
            _validate_numerics(rtol, atol, max_steps, dt0)
        )
        normalized_event = _normalize_evolution_event(event)
        adaptive = (
            stepsize_controller.is_adaptive
            if stepsize_controller is not None
            else (
                solver is None
                or (
                    isinstance(solver, AbstractAdaptiveTemporalSolver)
                    and not isinstance(solver, AbstractGeometricSolver)
                )
            )
        )
        selected_adjoint, evidence = _resolve_evolution_adjoint(
            adjoint,
            adaptive=adaptive,
            has_event=normalized_event is not None,
            max_steps=step_limit,
        )
        self.system = system
        self.input_policy = input_policy
        self.solver = solver
        self.stepsize_controller = stepsize_controller
        self.adjoint = selected_adjoint
        self.differentiation = evidence
        self.dt0 = initial_step
        self.event = normalized_event
        self.eventful = normalized_event is not None
        self.stochastic = False
        self.evolution_id = _identifier(
            evolution_id,
            f"{system.system_id}:continuous-evolution",
            "ContinuousEvolution evolution_id",
        )
        self.method_id = configuration_id(
            (
                None if solver is None else solver.solver_id,
                None
                if stepsize_controller is None
                else stepsize_controller.controller_id,
                selected_adjoint.adjoint_id,
                None if dt0 is None else repr(dt0),
                None if normalized_event is None else normalized_event.event_id,
                relative_tolerance,
                absolute_tolerance,
                step_limit,
            ),
            prefix="continuous-evolution",
        )
        self.backend_id = "backend:native"
        self.discretization_id = "native-selected-step-sequence"
        self.approximation_id = "numerical-differential-flow"
        self.tangent_method_id = "jax-jvp:numerical-differential-flow"
        self.rtol = relative_tolerance
        self.atol = absolute_tolerance
        self.max_steps = step_limit

    def _vector_field(self, time: Array, state: Array, args: Any, /) -> Array:
        inputs = (
            None
            if self.input_policy is None
            else self.input_policy.evaluate(time, state, args)
        )
        return self.system.evaluate(time, state, args, inputs=inputs)

    def _physical_clock_vector_field(
        self,
        elapsed: Array,
        state: Array,
        packed_args: tuple[Any, Array, Array],
        /,
    ) -> Array:
        user_args, source_time, direction = packed_args
        physical_time = source_time + direction * elapsed.astype(source_time.dtype)
        rate = self._vector_field(physical_time, state, user_args)
        return direction.astype(rate.dtype) * rate

    def _rescaled_vector_field(
        self,
        unit_time: Array,
        state: Array,
        packed_args: tuple[Any, Array, Array],
        /,
    ) -> Array:
        user_args, source, target = packed_args
        span = target - source
        physical_time = source + unit_time.astype(span.dtype) * span
        rate = self._vector_field(physical_time, state, user_args)
        return span.astype(rate.dtype) * rate

    def _validate_segment(
        self,
        state: ArrayLike,
        source_coordinate: ArrayLike,
        target_coordinate: ArrayLike,
        /,
    ) -> tuple[Array, Array, Array]:
        state_array = jnp.asarray(state)
        if state_array.shape != self.state_layout.shape:
            raise ValueError(
                f"state must have shape {self.state_layout.shape}; "
                f"got {state_array.shape}."
            )
        source = jnp.asarray(source_coordinate)
        target = jnp.asarray(target_coordinate)
        if source.shape != () or target.shape != ():
            raise ValueError("Evolution segment coordinates must be scalar.")
        return state_array, source, target

    def _solve(
        self,
        state: Array,
        source: Array,
        target: Array,
        args: Any,
        /,
    ) -> DifferentialSolution:
        time_dtype = _resolve_time_dtype(source, target, state)
        source_time = source.astype(time_dtype)
        target_time = target.astype(time_dtype)
        if _uses_physical_clock(self.stepsize_controller, self.event):
            backward = target_time < source_time
            span = jnp.abs(target_time - source_time)
            one = jnp.asarray(1.0, dtype=time_dtype)
            direction = jnp.where(backward, -one, one)
            problem = DifferentialProblem(
                self._physical_clock_vector_field,
                state,
                t0=jnp.asarray(0.0, dtype=time_dtype),
                t1=span,
                args=(args, source_time, direction),
                state_geometry=self.state_layout.geometry,
            )
            save_times = jnp.asarray([span], dtype=time_dtype)
            dt0 = self.dt0
            controller = _remap_physical_controller(
                self.stepsize_controller, source_time, backward
            )
            event = _remap_physical_event(self.event)
        else:
            # Reparameterize [source, target] onto fixed unit interval [0, 1] so
            # endpoint derivatives d(final_state)/d(source) and d/d(target) flow
            # cleanly through frozen-schedule replay without schedule stop_gradient.
            span = target_time - source_time
            problem = DifferentialProblem(
                self._rescaled_vector_field,
                state,
                t0=jnp.asarray(0.0, dtype=time_dtype),
                t1=jnp.asarray(1.0, dtype=time_dtype),
                args=(args, source_time, target_time),
                state_geometry=self.state_layout.geometry,
            )
            save_times = jnp.asarray([1.0], dtype=time_dtype)
            dt0 = _rescaled_initial_step(self.dt0, span)
            controller = self.stepsize_controller
            event = self.event
        return solve_differential(
            problem,
            save_times=save_times,
            solver=self.solver,
            stepsize_controller=controller,
            adjoint=self.adjoint,
            dt0=dt0,
            event=event,
            rtol=self.rtol,
            atol=self.atol,
            dense=False,
            max_steps=self.max_steps,
            throw=False,
        )

    def _solve_data(
        self,
        state: Array,
        source: Array,
        target: Array,
        args: Any,
        /,
    ) -> tuple[Array, Array]:
        solution = self._solve(state, source, target, args)
        backend_status = jnp.asarray(solution.backend_result, dtype=jnp.int32)
        return solution.states[-1], backend_status

    def _step(
        self,
        final_state: Array,
        backend_status: Array,
        source: Array,
        target: Array,
        /,
    ) -> EvolutionStep:
        finite = jnp.all(jnp.isfinite(final_state))
        membership = jnp.asarray(
            self.state_layout.geometry.contains(final_state), dtype=jnp.bool_
        )
        if membership.shape != ():
            raise ValueError("State geometry contains() must return one scalar boolean.")
        backend_valid = backend_status == jnp.int32(TemporalStatus.SUCCESS)
        valid = backend_valid & finite & membership
        status = jnp.where(
            ~backend_valid,
            EVOLUTION_BACKEND_FAILED,
            jnp.where(
                ~finite,
                EVOLUTION_NONFINITE,
                jnp.where(
                    ~membership,
                    EVOLUTION_OUTSIDE_GEOMETRY,
                    EVOLUTION_SUCCESS,
                ),
            ),
        ).astype(jnp.int32)
        return EvolutionStep(
            source_coordinate=source,
            target_coordinate=target,
            final_state=final_state,
            valid=valid,
            status=status,
            backend_status=backend_status,
            system_id=self.system.system_id,
            evolution_id=self.evolution_id,
            method_id=self.method_id,
            backend_id=self.backend_id,
            discretization_id=self.discretization_id,
            approximation_id=self.approximation_id,
        )

    def advance(
        self,
        state: ArrayLike,
        source_coordinate: ArrayLike,
        target_coordinate: ArrayLike,
        args: Any = None,
        /,
    ) -> EvolutionStep:
        state_array, source, target = self._validate_segment(
            state, source_coordinate, target_coordinate
        )
        final_state, backend_status = self._solve_data(state_array, source, target, args)
        return self._step(final_state, backend_status, source, target)

    def tangent_action(
        self,
        state: ArrayLike,
        tangent: ArrayLike,
        source_coordinate: ArrayLike,
        target_coordinate: ArrayLike,
        args: Any = None,
        /,
    ) -> EvolutionTangentStep:
        state_array, source, target = self._validate_segment(
            state, source_coordinate, target_coordinate
        )
        vector = jnp.asarray(tangent)
        if vector.shape != self.state_layout.shape:
            raise ValueError(
                f"tangent must have shape {self.state_layout.shape}; got {vector.shape}."
            )
        if "forward" not in self.differentiation.orientations:
            raise ValueError(
                "ContinuousEvolution.tangent_action requires an adjoint supporting "
                "forward-mode differentiation."
            )

        geometry = self.state_layout.geometry
        if geometry.trivial:
            (final_state, backend_status), (propagated, _) = jax.jvp(
                lambda point: self._solve_data(point, source, target, args),
                (state_array,),
                (vector,),
            )
        else:
            final_state, backend_status = self._solve_data(
                state_array, source, target, args
            )
            zero = jnp.zeros_like(state_array)

            def local_flow(local: Array) -> Array:
                perturbed = geometry.retract(state_array, local)
                endpoint, _ = self._solve_data(perturbed, source, target, args)
                return geometry.inverse_retract(final_state, endpoint)

            _, propagated = jax.jvp(local_flow, (zero,), (vector,))
        primal = self._step(final_state, backend_status, source, target)
        tangent_finite = jnp.all(jnp.isfinite(propagated))
        valid = primal.valid & tangent_finite
        status = jnp.where(
            ~primal.valid,
            primal.status,
            jnp.where(tangent_finite, EVOLUTION_SUCCESS, EVOLUTION_NONFINITE),
        ).astype(jnp.int32)
        return EvolutionTangentStep(
            primal=primal,
            tangent=propagated,
            valid=valid,
            status=status,
            tangent_method_id=self.tangent_method_id,
        )

    def state_linearization(
        self,
        state: ArrayLike,
        source_coordinate: ArrayLike,
        target_coordinate: ArrayLike,
        args: Any = None,
        /,
    ) -> PreparedLinearization:
        state_array, source, target = self._validate_segment(
            state, source_coordinate, target_coordinate
        )
        if not {"forward", "reverse"}.issubset(self.differentiation.orientations):
            raise ValueError(
                "ContinuousEvolution.state_linearization requires an adjoint "
                "supporting forward- and reverse-mode differentiation."
            )
        space = ArraySpace(self.state_layout.shape, dtype=state_array.dtype)
        geometry = self.state_layout.geometry
        if geometry.trivial:
            point = state_array

            def endpoint(current_state: Array) -> Array:
                return self._solve_data(current_state, source, target, args)[0]

        else:
            point = jnp.zeros_like(state_array)
            base, _ = self._solve_data(state_array, source, target, args)

            def endpoint(local: Array) -> Array:
                perturbed = geometry.retract(state_array, local)
                final_state, _ = self._solve_data(perturbed, source, target, args)
                return geometry.inverse_retract(base, final_state)

        return prepare_linearization(
            endpoint,
            point,
            source=space,
            target=space,
            linearization_id=(
                f"{self.evolution_id}:state-linearization:{self.state_layout.layout_id}"
            ),
        )

    def argument_linearization(
        self,
        state: ArrayLike,
        source_coordinate: ArrayLike,
        target_coordinate: ArrayLike,
        args: Any,
        /,
    ) -> PreparedLinearization:
        state_array, source, target = self._validate_segment(
            state, source_coordinate, target_coordinate
        )
        if not {"forward", "reverse"}.issubset(self.differentiation.orientations):
            raise ValueError(
                "ContinuousEvolution.argument_linearization requires an adjoint "
                "supporting forward- and reverse-mode differentiation."
            )
        leaves = jax.tree.leaves(args)
        if not leaves or any(not eqx.is_inexact_array(leaf) for leaf in leaves):
            raise TypeError(
                "Evolution argument linearization requires a nonempty PyTree of inexact arrays."
            )
        return prepare_linearization(
            lambda current_args: self._solve_data(
                state_array, source, target, current_args
            )[0],
            args,
            target=ArraySpace(self.state_layout.shape, dtype=state_array.dtype),
            linearization_id=(
                f"{self.evolution_id}:argument-linearization:{self.state_layout.layout_id}"
            ),
        )


__all__ = ["ContinuousEvolution"]
