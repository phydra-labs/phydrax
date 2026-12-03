#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import prod
from typing import Any, final, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._probability import _event_axes, _leading_shape
from .._strict import StrictModule
from .._trainable import fixed_field
from ..typing import checked, parse, PRNGKey
from ._jump import AbstractJumpProcess
from ._process import AbstractPathwiseTransition
from ._state_space import (
    AbstractTransitionKernel,
    StateSpaceStepContext,
    TransitionSample,
)
from ._state_space_input import (
    AbstractStateSpaceInput,
    InputEvaluation,
    SampledStateSpaceInput,
)


if TYPE_CHECKING:
    from ..solver._differential import (
        DifferentialInterpretation,
        DifferentialVectorField,
        WienerCoefficient,
    )
    from ..solver._temporal_controllers import AbstractDifferentialStepController
    from ..solver.coupling import PreparedCoupledTransition


JumpTransitionAlgorithm: TypeAlias = Literal["next_reaction", "direct_ssa"]


def _shape(value: Sequence[int], /, *, owner: str) -> tuple[int, ...]:
    shape = tuple(value)
    if any(size <= 0 for size in shape):
        raise ValueError(f"{owner} dimensions must be positive.")
    return shape


def _name(value: str, /, *, owner: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{owner} must be a non-empty string.")
    return value


def _interval(t0: ArrayLike, t1: ArrayLike, /) -> tuple[Array, Array]:
    start = jnp.asarray(t0, dtype=jnp.float64)
    end = jnp.asarray(t1, dtype=jnp.float64)
    if start.shape != () or end.shape != ():
        raise ValueError("Transition solver times must be scalar.")
    end = eqx.error_if(
        end,
        ~(jnp.isfinite(start) & jnp.isfinite(end) & (end > start)),
        "Transition solver times require finite t1 > t0.",
    )
    return start, end


def _array_interval(t0: ArrayLike, t1: ArrayLike, /) -> tuple[Array, Array]:
    start = jnp.asarray(t0, dtype=jnp.float64)
    end = jnp.asarray(t1, dtype=jnp.float64)
    if start.shape != () or end.shape != ():
        raise ValueError("Transition solver times must be scalar.")
    end = eqx.error_if(
        end,
        ~(jnp.isfinite(start) & jnp.isfinite(end) & (end > start)),
        "Transition solver times require finite t1 > t0.",
    )
    return start, end


@final
class _SidedZeroOrderHoldInput(AbstractStateSpaceInput):
    """Exact one-sided view of a zero-order-hold sampled input signal."""

    signal: SampledStateSpaceInput
    right: Array

    def __init__(self, signal: SampledStateSpaceInput, right: Array, /) -> None:
        self.signal = signal
        self.right = jnp.asarray(right, dtype=jnp.bool_)
        self.input_shape = signal.input_shape
        self.case_shape = signal.case_shape
        self.input_id = signal.input_id

    def evaluate(
        self,
        time: ArrayLike,
        case_index: ArrayLike,
        /,
    ) -> InputEvaluation:
        case_count = prod(self.case_shape) if self.case_shape else 1
        case_idx = jnp.asarray(case_index, dtype=jnp.int32).reshape(())
        case_idx = eqx.error_if(
            case_idx,
            (case_idx < 0) | (case_idx >= case_count),
            "State-space input physical case index is out of bounds.",
        )
        safe_case = jnp.clip(case_idx, 0, max(case_count - 1, 0))
        num_knots = self.signal.num_knots
        times_row = self.signal.times.reshape((case_count, num_knots))[safe_case]
        valid_row = self.signal.knot_valid.reshape((case_count, num_knots))[safe_case]
        values_row = self.signal.values.reshape(
            (case_count, num_knots) + self.input_shape
        )[safe_case]
        dtype = jnp.result_type(times_row.dtype, jnp.asarray(time).dtype)
        query = jnp.asarray(time, dtype=dtype).reshape(())
        times_cast = times_row.astype(dtype)
        length = jnp.sum(valid_row, dtype=jnp.int32)
        safe_times = jnp.where(valid_row, times_cast, jnp.asarray(jnp.inf, dtype=dtype))
        first = times_cast[0]
        last = times_cast[jnp.maximum(length - jnp.int32(1), jnp.int32(0))]
        support = (query >= first) & (query <= last)
        clamped = jnp.clip(query, first, last)
        max_idx = jnp.maximum(length - jnp.int32(1), jnp.int32(0))
        idx_right = jnp.clip(
            jnp.searchsorted(safe_times, clamped, side="right").astype(jnp.int32)
            - jnp.int32(1),
            jnp.int32(0),
            max_idx,
        )
        idx_left = jnp.clip(
            jnp.searchsorted(safe_times, clamped, side="left").astype(jnp.int32)
            - jnp.int32(1),
            jnp.int32(0),
            max_idx,
        )
        selected = jnp.where(self.right, idx_right, idx_left)
        return InputEvaluation(value=values_row[selected], valid=support)

    def breakpoints(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        case_index: ArrayLike,
        /,
    ) -> tuple[Array, Array]:
        return self.signal.breakpoints(t0, t1, case_index)


def _sided_step_context(args: Any, right: Array, /) -> Any:
    """Attach an exact one-sided view when ``args`` carries a ZOH sampled input."""
    if (
        isinstance(args, StateSpaceStepContext)
        and isinstance(args.input_signal, SampledStateSpaceInput)
        and args.input_signal.interpolation == "zero-order-hold"
    ):
        sided_input = _SidedZeroOrderHoldInput(args.input_signal, right)
        return eqx.tree_at(lambda ctx: ctx.input_signal, args, sided_input)
    return args


@final
class _NormalizedDrift(StrictModule):
    function: DifferentialVectorField
    start: Array
    duration: Array

    def __call__(self, time: Array, state: Array, args: Any) -> Array:
        physical_time = self.start + self.duration * time
        return self.duration * jnp.asarray(self.function(physical_time, state, args))

    def evaluate_sided(
        self, time: Array, state: Array, args: Any, /, *, right: Array
    ) -> Array:
        physical_time = self.start + self.duration * time
        sided_args = _sided_step_context(args, right)
        return self.duration * jnp.asarray(
            self.function(physical_time, state, sided_args)
        )


@final
class _NormalizedWienerCoefficient(StrictModule):
    coefficient: WienerCoefficient
    start: Array
    duration: Array

    def __call__(self, time: Array, state: Array, args: Any) -> Any:
        physical_time = self.start + self.duration * time
        return jnp.sqrt(self.duration) * self.coefficient(physical_time, state, args)


@final
class _NormalizedJumpProcess(AbstractJumpProcess):
    process: AbstractJumpProcess
    start: Array
    duration: Array
    state_shape: tuple[int, ...] = eqx.field(static=True)
    num_channels: int = eqx.field(static=True)
    mark_shape: tuple[int, ...] = eqx.field(static=True)
    process_id: str = eqx.field(static=True)

    def __init__(
        self,
        process: AbstractJumpProcess,
        start: Array,
        duration: Array,
        /,
    ) -> None:
        self.process = process
        self.start = start
        self.duration = duration
        self.state_shape = process.state_shape
        self.num_channels = process.num_channels
        self.mark_shape = process.mark_shape
        self.process_id = process.process_id

    def _physical_time(self, time: ArrayLike, /) -> Array:
        return self.start + self.duration * jnp.asarray(time)

    def intensities(
        self, time: ArrayLike, state: ArrayLike, args: Any = None, /
    ) -> Array:
        return self.duration * self.process.intensities(
            self._physical_time(time),
            state,
            args,
        )

    def jump(
        self,
        state: ArrayLike,
        channel: ArrayLike,
        mark: ArrayLike,
        args: Any = None,
        /,
    ) -> Array:
        return self.process.jump(state, channel, mark, args)

    def sample_mark(
        self,
        key: PRNGKey,
        time: ArrayLike,
        state: ArrayLike,
        channel: ArrayLike,
        args: Any = None,
        /,
    ) -> Array:
        return self.process.sample_mark(
            key,
            self._physical_time(time),
            state,
            channel,
            args,
        )


def _normalized_wiener_terms(
    terms: tuple[Any, ...],
    start: Array,
    duration: Array,
    /,
) -> tuple[Any, ...]:
    from ..solver import WienerTerm

    return tuple(
        WienerTerm(
            term.name,
            _NormalizedWienerCoefficient(term.coefficient, start, duration),
            term.noise_shape,
            structure=term.structure,
            basis_id=term.basis_id,
            representation=term.representation,
        )
        for term in terms
    )


def _transition_sample(
    values: Array,
    valid: Array,
    status: Array,
    /,
    *,
    process_id: str,
    approximation_id: str,
) -> TransitionSample:
    return TransitionSample(
        values=jnp.asarray(values),
        valid=jnp.asarray(valid, dtype=jnp.bool_),
        status=jnp.asarray(status, dtype=jnp.int32),
        process_id=process_id,
        approximation_id=approximation_id,
    )


def _make_dynamic_breakpoint_controller(
    controller: AbstractDifferentialStepController,
    *,
    step_ts: Array | None = None,
    jump_ts: Array | None = None,
) -> AbstractDifferentialStepController:
    from ..solver._temporal_controllers import DynamicBreakpointController

    return DynamicBreakpointController(controller, step_ts=step_ts, jump_ts=jump_ts)


def _is_step_to_controller(controller: Any, /) -> bool:
    from ..solver._temporal_controllers import ClipStepSizeController, StepTo

    if isinstance(controller, StepTo):
        return True
    if isinstance(controller, ClipStepSizeController):
        return _is_step_to_controller(controller.controller)
    return False


def _input_controller(
    context: StateSpaceStepContext,
    controller: Any,
    solver: Any,
    dt0: Array | None,
    start: Array,
    end: Array,
    /,
    *,
    stochastic: bool,
    rtol: float,
    atol: float,
) -> tuple[Any, Array | None]:
    """Map physical input breakpoints onto one normalized solver interval."""
    from ..solver._temporal_controllers import ConstantStepSize, PIDController
    from ..solver._temporal_solvers import AbstractAdaptiveTemporalSolver

    duration = end - start
    normalized_dt0 = None if dt0 is None else dt0 / duration
    resolved = controller
    if _is_step_to_controller(resolved):
        raise ValueError(
            "Dynamic solver transitions do not support StepTo; use an adaptive "
            "or constant-step controller."
        )
    if context.input_signal is None or context.input_breakpoints.shape[0] == 0:
        return resolved, normalized_dt0

    if resolved is None:
        is_adaptive_default = not stochastic and (
            solver is None or isinstance(solver, AbstractAdaptiveTemporalSolver)
        )
        if is_adaptive_default:
            with jax.ensure_compile_time_eval():
                resolved = PIDController(rtol=rtol, atol=atol)
        else:
            resolved = ConstantStepSize()
    breakpoints = (context.input_breakpoints - start) / duration
    breakpoint_mask = context.input_breakpoint_valid
    safe_breakpoints = jnp.sort(
        jnp.where(
            breakpoint_mask,
            breakpoints,
            jnp.asarray(jnp.inf, dtype=breakpoints.dtype),
        )
    )
    safe_breakpoints = jax.lax.stop_gradient(safe_breakpoints)
    signal = context.input_signal
    discontinuous = (
        isinstance(signal, SampledStateSpaceInput)
        and signal.interpolation == "zero-order-hold"
    )
    return (
        _make_dynamic_breakpoint_controller(
            resolved,
            jump_ts=safe_breakpoints if discontinuous else None,
            step_ts=None if discontinuous else safe_breakpoints,
        ),
        normalized_dt0,
    )


@final
class DifferentialTransitionKernel(AbstractTransitionKernel):
    """One-interval ODE/SDE transition evaluated by the canonical differential solver."""

    drift: DifferentialVectorField
    wiener_terms: tuple[Any, ...]
    solver: Any
    stepsize_controller: Any
    adjoint: Any
    dt0: Array | None = fixed_field()
    state_shape: tuple[int, ...] = eqx.field(static=True)
    process_id: str = eqx.field(static=True)
    approximation_id: str = eqx.field(static=True)
    has_log_density: bool = eqx.field(static=True)
    interpretation: DifferentialInterpretation = eqx.field(static=True)
    wiener_tolerance: float = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)

    def __init__(
        self,
        drift: DifferentialVectorField,
        /,
        *,
        state_shape: Sequence[int],
        process_id: str,
        wiener_terms: Sequence[Any] = (),
        interpretation: DifferentialInterpretation = "ito",
        solver: Any = None,
        stepsize_controller: Any = None,
        adjoint: Any = None,
        dt0: ArrayLike | None = None,
        wiener_tolerance: float = 1e-3,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        max_steps: int = 4096,
        approximation_id: str = "differential-transition",
    ) -> None:
        from ..solver import WienerTerm
        from ..solver._differential import DifferentialInterpretation

        if not callable(drift):
            raise TypeError("drift must be callable.")
        terms = tuple(wiener_terms)
        if any(not isinstance(term, WienerTerm) for term in terms):
            raise TypeError("wiener_terms must contain only WienerTerm objects.")
        interpretation = parse(
            interpretation, DifferentialInterpretation, "interpretation"
        )
        tolerance = float(wiener_tolerance)
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("wiener_tolerance must be finite and positive.")
        if terms and dt0 is None:
            raise ValueError("Stochastic differential transitions require explicit dt0.")
        resolved_dt0 = None if dt0 is None else jnp.asarray(dt0, dtype=jnp.float64)
        if resolved_dt0 is not None and (
            resolved_dt0.shape != () or not bool(jnp.isfinite(resolved_dt0))
        ):
            raise ValueError("dt0 must be a finite scalar or None.")
        if terms and resolved_dt0 is not None and abs(float(resolved_dt0)) <= tolerance:
            raise ValueError("wiener_tolerance must be smaller than abs(dt0).")
        if int(max_steps) < 1:
            raise ValueError("max_steps must be positive.")
        self.drift = drift
        self.wiener_terms = terms
        self.solver = solver
        self.stepsize_controller = stepsize_controller
        self.adjoint = adjoint
        self.dt0 = resolved_dt0
        self.state_shape = _shape(state_shape, owner="state_shape")
        self.process_id = _name(process_id, owner="process_id")
        self.approximation_id = _name(approximation_id, owner="approximation_id")
        self.has_log_density = False
        self.interpretation = interpretation
        self.wiener_tolerance = tolerance
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_steps = int(max_steps)

    def sample(
        self,
        key: PRNGKey,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> TransitionSample:
        from ..solver import DifferentialProblem
        from ..solver._differential_solve import solve_differential
        from ..solver._temporal_status import TemporalStatus
        from ._wiener import WienerRealization

        state_array = jnp.asarray(state)
        if state_array.shape != self.state_shape:
            raise ValueError(
                f"state must have shape {self.state_shape}; got {state_array.shape}."
            )
        start, end = _interval(t0, t1)
        duration = end - start
        normalized_start = jnp.zeros_like(start)
        normalized_end = jnp.ones_like(end)
        controller, dt0 = _input_controller(
            context,
            self.stepsize_controller,
            self.solver,
            self.dt0,
            start,
            end,
            stochastic=bool(self.wiener_terms),
            rtol=self.rtol,
            atol=self.atol,
        )
        problem = DifferentialProblem(
            _NormalizedDrift(self.drift, start, duration),
            state_array,
            t0=normalized_start,
            t1=normalized_end,
            args=context,
            wiener_terms=_normalized_wiener_terms(
                self.wiener_terms,
                start,
                duration,
            ),
            interpretation=self.interpretation,
            problem_id=f"{self.process_id}:normalized-transition",
        )
        realization = (
            WienerRealization(
                key,
                problem.noise_shape,
                support=(0.0, 1.0),
                tolerance=self.wiener_tolerance,
                noise_id=problem.noise_id,
                label=f"{self.process_id}:transition",
                coupling_id=f"{self.process_id}:normalized-transition",
            )
            if problem.stochastic
            else None
        )
        solution = solve_differential(
            problem,
            save_times=jnp.asarray([normalized_end]),
            realization=realization,
            solver=self.solver,
            stepsize_controller=controller,
            adjoint=self.adjoint,
            dt0=dt0,
            rtol=self.rtol,
            atol=self.atol,
            max_steps=self.max_steps,
            throw=False,
        )
        values = solution.states[-1]
        valid = (
            context.input_valid
            & solution.backend_successful
            & solution.valid[-1]
            & jnp.all(jnp.isfinite(values))
        )
        status = jnp.where(
            valid,
            jnp.int32(TemporalStatus.SUCCESS),
            jnp.where(
                solution.backend_successful,
                jnp.int32(1),
                jnp.asarray(solution.backend_result, dtype=jnp.int32),
            ),
        )
        return _transition_sample(
            values,
            valid,
            status,
            process_id=self.process_id,
            approximation_id=self.approximation_id,
        )

    def log_prob(
        self,
        next_state: ArrayLike,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> Array:
        del next_state, state, t0, t1, context
        raise ValueError("Differential solver transitions do not provide a density.")


@final
class JumpTransitionKernel(AbstractTransitionKernel):
    """One-interval finite-activity pure-jump transition."""

    process: Any
    state_shape: tuple[int, ...] = eqx.field(static=True)
    process_id: str = eqx.field(static=True)
    approximation_id: str = eqx.field(static=True)
    has_log_density: bool = eqx.field(static=True)
    algorithm: JumpTransitionAlgorithm = eqx.field(static=True)
    max_events_per_channel: int = eqx.field(static=True)
    max_events: int | None = eqx.field(static=True)

    def __init__(
        self,
        process: Any,
        /,
        *,
        max_events_per_channel: int,
        algorithm: JumpTransitionAlgorithm = "next_reaction",
        max_events: int | None = None,
        approximation_id: str | None = None,
    ) -> None:
        from ._jump import AbstractJumpProcess

        if not isinstance(process, AbstractJumpProcess):
            raise TypeError("process must implement AbstractJumpProcess.")
        capacity = int(max_events_per_channel)
        if capacity < 1:
            raise ValueError("max_events_per_channel must be positive.")
        algorithm = parse(algorithm, JumpTransitionAlgorithm, "algorithm")
        total_capacity = None if max_events is None else int(max_events)
        if total_capacity is not None and total_capacity < 1:
            raise ValueError("max_events must be positive or None.")
        self.process = process
        self.state_shape = process.state_shape
        self.process_id = process.process_id
        self.approximation_id = _name(
            approximation_id or f"{algorithm}-transition",
            owner="approximation_id",
        )
        self.has_log_density = False
        self.algorithm = algorithm
        self.max_events_per_channel = capacity
        self.max_events = total_capacity

    def sample(
        self,
        key: PRNGKey,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> TransitionSample:
        from ..solver import solve_direct_ssa, solve_next_reaction
        from ._jump import PoissonClockRealization

        state_array = jnp.asarray(state)
        if state_array.shape != self.state_shape:
            raise ValueError(
                f"state must have shape {self.state_shape}; got {state_array.shape}."
            )
        start, end = _interval(t0, t1)
        duration = end - start
        normalized_start = jnp.zeros_like(start)
        normalized_end = jnp.ones_like(end)
        process = _NormalizedJumpProcess(self.process, start, duration)
        realization = PoissonClockRealization(
            key,
            process.num_channels,
            support=(0.0, 1.0),
            max_events_per_channel=self.max_events_per_channel,
            process_id=self.process_id,
            label=f"{self.process_id}:transition",
            coupling_id=f"{self.process_id}:normalized-transition",
            _realization_id=f"{self.process_id}:normalized-transition",
        )
        solve = (
            solve_next_reaction if self.algorithm == "next_reaction" else solve_direct_ssa
        )
        solution = solve(
            process,
            realization,
            state_array,
            t0=normalized_start,
            t1=normalized_end,
            save_times=jnp.asarray([normalized_end]),
            args=context,
            max_events=self.max_events,
        )
        values = solution.states[-1]
        valid = (
            context.input_valid
            & solution.valid[-1]
            & solution.successful
            & jnp.all(jnp.isfinite(values))
        )
        return _transition_sample(
            values,
            valid,
            solution.events.status,
            process_id=self.process_id,
            approximation_id=self.approximation_id,
        )

    def log_prob(
        self,
        next_state: ArrayLike,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> Array:
        del next_state, state, t0, t1, context
        raise ValueError("Jump solver transitions do not provide a density.")


@final
class JumpDifferentialTransitionKernel(AbstractTransitionKernel):
    """One-interval ODE/SDE plus finite-activity jump transition."""

    drift: DifferentialVectorField
    jump_process: Any
    wiener_terms: tuple[Any, ...]
    solver: Any
    stepsize_controller: Any
    dt0: Array | None = fixed_field()
    state_shape: tuple[int, ...] = eqx.field(static=True)
    process_id: str = eqx.field(static=True)
    approximation_id: str = eqx.field(static=True)
    has_log_density: bool = eqx.field(static=True)
    interpretation: DifferentialInterpretation = eqx.field(static=True)
    max_events_per_channel: int = eqx.field(static=True)
    max_events: int | None = eqx.field(static=True)
    wiener_tolerance: float = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    event_rtol: float = eqx.field(static=True)
    event_atol: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)

    def __init__(
        self,
        drift: DifferentialVectorField,
        jump_process: Any,
        /,
        *,
        state_shape: Sequence[int],
        max_events_per_channel: int,
        process_id: str | None = None,
        wiener_terms: Sequence[Any] = (),
        interpretation: DifferentialInterpretation = "ito",
        solver: Any = None,
        stepsize_controller: Any = None,
        dt0: ArrayLike | None = None,
        max_events: int | None = None,
        wiener_tolerance: float = 1e-3,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        event_rtol: float = 1e-7,
        event_atol: float = 1e-9,
        max_steps: int = 4096,
        approximation_id: str = "jump-differential-transition",
    ) -> None:
        from ..solver import WienerTerm
        from ..solver._differential import DifferentialInterpretation
        from ._jump import AbstractJumpProcess

        if not callable(drift):
            raise TypeError("drift must be callable.")
        if not isinstance(jump_process, AbstractJumpProcess):
            raise TypeError("jump_process must implement AbstractJumpProcess.")
        shape = _shape(state_shape, owner="state_shape")
        if shape != jump_process.state_shape:
            raise ValueError("state_shape must match the jump process state_shape.")
        terms = tuple(wiener_terms)
        if any(not isinstance(term, WienerTerm) for term in terms):
            raise TypeError("wiener_terms must contain only WienerTerm objects.")
        interpretation = parse(
            interpretation, DifferentialInterpretation, "interpretation"
        )
        capacity = int(max_events_per_channel)
        if capacity < 1:
            raise ValueError("max_events_per_channel must be positive.")
        total_capacity = None if max_events is None else int(max_events)
        if total_capacity is not None and total_capacity < 1:
            raise ValueError("max_events must be positive or None.")
        tolerance = float(wiener_tolerance)
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("wiener_tolerance must be finite and positive.")
        resolved_dt0 = None if dt0 is None else jnp.asarray(dt0, dtype=jnp.float64)
        if resolved_dt0 is not None and (
            resolved_dt0.shape != () or not bool(jnp.isfinite(resolved_dt0))
        ):
            raise ValueError("dt0 must be a finite scalar or None.")
        if terms and resolved_dt0 is None:
            raise ValueError("Stochastic hybrid transitions require explicit dt0.")
        if terms and resolved_dt0 is not None and abs(float(resolved_dt0)) <= tolerance:
            raise ValueError("wiener_tolerance must be smaller than abs(dt0).")
        self.drift = drift
        self.jump_process = jump_process
        self.wiener_terms = terms
        self.solver = solver
        self.stepsize_controller = stepsize_controller
        self.dt0 = resolved_dt0
        self.state_shape = shape
        self.process_id = _name(
            jump_process.process_id if process_id is None else process_id,
            owner="process_id",
        )
        self.approximation_id = _name(approximation_id, owner="approximation_id")
        self.has_log_density = False
        self.interpretation = interpretation
        self.max_events_per_channel = capacity
        self.max_events = total_capacity
        self.wiener_tolerance = tolerance
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.event_rtol = float(event_rtol)
        self.event_atol = float(event_atol)
        self.max_steps = int(max_steps)

    def sample(
        self,
        key: PRNGKey,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> TransitionSample:
        from ..solver import (
            DifferentialProblem,
            JumpDifferentialProblem,
            solve_jump_differential,
        )
        from ._jump import PoissonClockRealization
        from ._wiener import WienerRealization

        state_array = jnp.asarray(state)
        if state_array.shape != self.state_shape:
            raise ValueError(
                f"state must have shape {self.state_shape}; got {state_array.shape}."
            )
        start, end = _interval(t0, t1)
        duration = end - start
        normalized_start = jnp.zeros_like(start)
        normalized_end = jnp.ones_like(end)
        controller, dt0 = _input_controller(
            context,
            self.stepsize_controller,
            self.solver,
            self.dt0,
            start,
            end,
            stochastic=bool(self.wiener_terms),
            rtol=self.rtol,
            atol=self.atol,
        )
        differential = DifferentialProblem(
            _NormalizedDrift(self.drift, start, duration),
            state_array,
            t0=normalized_start,
            t1=normalized_end,
            args=context,
            wiener_terms=_normalized_wiener_terms(
                self.wiener_terms,
                start,
                duration,
            ),
            interpretation=self.interpretation,
            problem_id=f"{self.process_id}:normalized-transition",
        )
        jump_process = _NormalizedJumpProcess(self.jump_process, start, duration)
        problem = JumpDifferentialProblem(
            differential,
            jump_process,
            process_id=self.process_id,
        )
        poisson_key, wiener_key = jr.split(key)
        poisson = PoissonClockRealization(
            poisson_key,
            jump_process.num_channels,
            support=(0.0, 1.0),
            max_events_per_channel=self.max_events_per_channel,
            process_id=jump_process.process_id,
            label=f"{self.process_id}:jump-transition",
            coupling_id=f"{self.process_id}:normalized-jump-transition",
            _realization_id=f"{self.process_id}:normalized-jump-transition",
        )
        wiener = (
            WienerRealization(
                wiener_key,
                differential.noise_shape,
                support=(0.0, 1.0),
                tolerance=self.wiener_tolerance,
                noise_id=differential.noise_id,
                label=f"{self.process_id}:wiener-transition",
                coupling_id=f"{self.process_id}:normalized-wiener-transition",
            )
            if differential.stochastic
            else None
        )
        solution = solve_jump_differential(
            problem,
            poisson,
            save_times=jnp.asarray([normalized_start, normalized_end]),
            wiener_realization=wiener,
            solver=self.solver,
            stepsize_controller=controller,
            dt0=dt0,
            rtol=self.rtol,
            atol=self.atol,
            event_rtol=self.event_rtol,
            event_atol=self.event_atol,
            max_steps=self.max_steps,
            max_events=self.max_events,
        )
        values = solution.states[-1]
        valid = (
            context.input_valid
            & solution.valid[-1]
            & solution.events.successful
            & jnp.all(jnp.isfinite(values))
        )
        return _transition_sample(
            values,
            valid,
            solution.events.status,
            process_id=self.process_id,
            approximation_id=self.approximation_id,
        )

    def log_prob(
        self,
        next_state: ArrayLike,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> Array:
        del next_state, state, t0, t1, context
        raise ValueError("Hybrid solver transitions do not provide a density.")


@final
class FiniteStateTransitionKernel(AbstractTransitionKernel):
    """Exact matrix-exponential transition law for a closed finite-state generator."""

    generator: Any
    state_shape: tuple[int, ...] = eqx.field(static=True)
    process_id: str = eqx.field(static=True)
    approximation_id: str = eqx.field(static=True)
    has_log_density: bool = eqx.field(static=True)

    def __init__(
        self,
        generator: Any,
        /,
        *,
        approximation_id: str = "exact-finite-state-transition",
    ) -> None:
        from ..solver import FiniteStateGenerator

        if not isinstance(generator, FiniteStateGenerator):
            raise TypeError("generator must be a FiniteStateGenerator.")
        if generator.boundary_policy == "leak":
            raise ValueError(
                "FiniteStateTransitionKernel requires a closed or suppressed generator."
            )
        self.generator = generator
        self.state_shape = tuple(generator.states.shape[1:])
        self.process_id = generator.process_id
        self.approximation_id = _name(approximation_id, owner="approximation_id")
        self.has_log_density = True

    def _indices(self, state: ArrayLike, /) -> tuple[Array, Array, tuple[int, ...]]:
        values = jnp.asarray(state)
        batch_shape = _leading_shape(
            values.shape,
            self.state_shape,
            owner="finite-state transition state",
        )
        flat = values.reshape((-1,) + self.state_shape)
        state_axes = tuple(range(2, 2 + len(self.state_shape)))
        matches = jnp.all(
            flat[:, None, ...] == self.generator.states[None, ...],
            axis=state_axes,
        )
        valid = jnp.any(matches, axis=-1)
        indices = jnp.argmax(matches, axis=-1)
        return indices, valid, batch_shape

    def sample(
        self,
        key: PRNGKey,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> TransitionSample:
        del context
        start, end = _array_interval(t0, t1)
        values = jnp.asarray(state)
        indices, valid, batch_shape = self._indices(values)
        matrix = self.generator.transition_matrix(end - start)
        probabilities = matrix[indices]
        matrix_valid = (
            jnp.all(jnp.isfinite(matrix))
            & jnp.all(matrix >= 0.0)
            & jnp.all(jnp.abs(jnp.sum(matrix, axis=-1) - 1.0) <= 1e-5)
        )
        logits = jnp.where(
            probabilities > 0.0,
            jnp.log(probabilities),
            -jnp.inf,
        )
        draws = jr.categorical(key, logits, axis=-1)
        next_values = self.generator.states[draws].reshape(batch_shape + self.state_shape)
        valid_shape = batch_shape
        valid_values = valid.reshape(valid_shape) & matrix_valid
        output = jnp.where(
            valid_values[..., *([None] * len(self.state_shape))],
            next_values,
            values,
        )
        return _transition_sample(
            output,
            valid_values,
            jnp.where(valid_values, 0, 1),
            process_id=self.process_id,
            approximation_id=self.approximation_id,
        )

    def log_prob(
        self,
        next_state: ArrayLike,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> Array:
        del context
        start, end = _array_interval(t0, t1)
        current, current_valid, batch_shape = self._indices(state)
        following, following_valid, next_batch_shape = self._indices(next_state)
        if batch_shape != next_batch_shape:
            raise ValueError("state and next_state batch shapes must match.")
        matrix = self.generator.transition_matrix(end - start)
        probabilities = matrix[current, following]
        valid = current_valid & following_valid & (probabilities > 0.0)
        return jnp.where(
            valid.reshape(batch_shape),
            jnp.log(probabilities.reshape(batch_shape)),
            -jnp.inf,
        )


@final
class PathwiseTransitionKernel(AbstractTransitionKernel):
    """Adapter from an explicit-driver pathwise law to a sampled Markov kernel."""

    law: AbstractPathwiseTransition
    driver_sampler: Callable[[Array, Array, Array, StateSpaceStepContext], Array]
    state_shape: tuple[int, ...] = eqx.field(static=True)
    process_id: str = eqx.field(static=True)
    approximation_id: str = eqx.field(static=True)
    has_log_density: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        law: AbstractPathwiseTransition,
        driver_sampler: Callable[[Array, Array, Array, StateSpaceStepContext], Array],
        /,
        *,
        approximation_id: str = "sampled-pathwise-transition",
    ) -> None:
        if not callable(driver_sampler):
            raise TypeError("driver_sampler must be callable.")
        self.law = law
        self.driver_sampler = driver_sampler
        self.state_shape = law.state_shape
        self.process_id = law.process_id
        self.approximation_id = _name(approximation_id, owner="approximation_id")
        self.has_log_density = False

    def sample(
        self,
        key: PRNGKey,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> TransitionSample:
        state_array = jnp.asarray(state)
        batch_shape = _leading_shape(
            state_array.shape,
            self.state_shape,
            owner="pathwise transition state",
        )
        driver = jnp.asarray(
            self.driver_sampler(key, jnp.asarray(t0), jnp.asarray(t1), context)
        )
        driver_batch_shape = _leading_shape(
            driver.shape,
            self.law.driver_shape,
            owner="pathwise transition driver",
        )
        if driver_batch_shape != batch_shape:
            raise ValueError(
                "driver_sampler batch shape must match the transition state batch shape."
            )
        values = jnp.asarray(
            self.law.pathwise_transition(
                state_array,
                t0=t0,
                t1=t1,
                driver_increment=driver,
            )
        )
        value_batch_shape = _leading_shape(
            values.shape,
            self.state_shape,
            owner="pathwise transition result",
        )
        if value_batch_shape != batch_shape:
            raise ValueError("pathwise_transition must preserve the state batch shape.")
        finite = jnp.isfinite(values)
        axes = _event_axes(values.ndim, self.state_shape)
        valid = finite if not axes else jnp.all(finite, axis=axes)
        return _transition_sample(
            values,
            valid,
            jnp.where(valid, 0, 1),
            process_id=self.process_id,
            approximation_id=self.approximation_id,
        )

    def log_prob(
        self,
        next_state: ArrayLike,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> Array:
        del next_state, state, t0, t1, context
        raise ValueError("Sampled pathwise transitions do not provide a density.")


@final
class CoupledTransitionKernel(AbstractTransitionKernel):
    """Accepted coupled transient step with declared additive Gaussian process noise.

    ``x' = f(x) + L w`` with ``w ~ N(0, I_r)``, where ``f`` is one accepted
    step of an autonomous `phydrax.solver.coupling.PreparedCoupledTransition`
    between the step's physical times (every refresh parameter value is read
    from ``context.args``) and ``L`` is the declared ``(n, r)`` process-noise
    factor. The normalized density ``N(x'; f(x), L Lᵀ)`` exists only for a
    nonsingular covariance: a deterministic simulator (no factor) or a
    rank-deficient factor has none and ``has_log_density`` is false. The key
    supplied by the consumer is the only randomness, so its semantic
    case/step/member addressing is preserved. A failed step is an invalid
    sample carrying the step status, never a repaired draw; its density is NaN.
    """

    transition: Any
    noise_factor: Array | None = fixed_field()
    noise_cholesky: Array | None = fixed_field()
    state_shape: tuple[int, ...] = eqx.field(static=True)
    process_id: str = eqx.field(static=True)
    approximation_id: str = eqx.field(static=True)
    has_log_density: bool = eqx.field(static=True)

    def __init__(
        self,
        transition: PreparedCoupledTransition,
        /,
        *,
        noise_factor: ArrayLike | None = None,
    ) -> None:
        from ..solver.coupling import PreparedCoupledTransition

        if not isinstance(transition, PreparedCoupledTransition):
            raise TypeError("transition must be a PreparedCoupledTransition.")
        if transition.control is not None:
            raise ValueError(
                "CoupledTransitionKernel requires an autonomous coupled transition; "
                "known forcing values are refresh parameters in context.args."
            )
        size = transition.state_size
        factor = None
        cholesky = None
        if noise_factor is not None:
            # Host admission boundary: the declared noise is fixed structure.
            host = np.asarray(noise_factor, dtype=np.float64)
            if host.ndim != 2 or host.shape[0] != size or host.shape[1] < 1:
                raise ValueError(f"noise_factor must have shape ({size}, r).")
            if not np.all(np.isfinite(host)):
                raise ValueError("noise_factor must be finite.")
            factor = jnp.asarray(host)
            if np.linalg.matrix_rank(host) == size:
                # The Cholesky factor of L Lᵀ is Rᵀ from the QR of Lᵀ (sign-
                # normalized): forming L Lᵀ squares the condition number and
                # loses the log-determinant for ill-conditioned full-rank L.
                # A full SVD rank bounds every |R_ii| below by σ_min(L) > 0.
                upper = np.linalg.qr(host.T, mode="r")
                upper = np.sign(np.diag(upper))[:, None] * upper
                cholesky = jnp.asarray(upper.T)
        self.transition = transition
        self.noise_factor = factor
        self.noise_cholesky = cholesky
        self.state_shape = (size,)
        self.process_id = transition.transition_id
        self.approximation_id = (
            "coupled-transient-step"
            if factor is None
            else "coupled-transient-step-additive-gaussian"
        )
        self.has_log_density = cholesky is not None

    def _steps(
        self,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> tuple[Array, Array, Array, tuple[int, ...]]:
        values = jnp.asarray(state, dtype=jnp.float64)
        batch_shape = _leading_shape(
            values.shape, self.state_shape, owner="coupled transition state"
        )
        transition = self.transition
        parameters = transition.parameter_values(None, context.args)
        steps = jax.vmap(lambda member: transition.step(t0, t1, member, parameters))(
            values.reshape((-1,) + self.state_shape)
        )
        return (
            steps.accepted.reshape(values.shape),
            steps.successful.reshape(batch_shape),
            steps.status.reshape(batch_shape),
            batch_shape,
        )

    def sample(
        self,
        key: PRNGKey,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> TransitionSample:
        mean, successful, status, batch_shape = self._steps(state, t0, t1, context)
        values = mean
        if self.noise_factor is not None:
            draws = jr.normal(key, batch_shape + (self.noise_factor.shape[1],))
            values = mean + draws @ self.noise_factor.T
        return _transition_sample(
            jnp.where(successful[..., None], values, jnp.nan),
            successful,
            status,
            process_id=self.process_id,
            approximation_id=self.approximation_id,
        )

    def log_prob(
        self,
        next_state: ArrayLike,
        state: ArrayLike,
        t0: ArrayLike,
        t1: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> Array:
        cholesky = self.noise_cholesky
        if cholesky is None:
            raise ValueError(
                "This coupled transition has no normalized density: a deterministic "
                "simulator or a singular process-noise covariance is not a "
                "log-density model."
            )
        mean, successful, _, _ = self._steps(state, t0, t1, context)
        residual = jnp.asarray(next_state, dtype=jnp.float64) - mean
        whitened = jax.scipy.linalg.solve_triangular(
            cholesky, residual.reshape((-1, self.state_shape[0])).T, lower=True
        ).T.reshape(residual.shape)
        size = self.state_shape[0]
        value = (
            -0.5 * jnp.sum(whitened**2, axis=-1)
            - jnp.sum(jnp.log(jnp.diag(cholesky)))
            - 0.5 * size * jnp.log(2.0 * jnp.pi)
        )
        return jnp.where(successful, value, jnp.nan)


__all__ = [
    "CoupledTransitionKernel",
    "DifferentialTransitionKernel",
    "FiniteStateTransitionKernel",
    "JumpDifferentialTransitionKernel",
    "JumpTransitionAlgorithm",
    "JumpTransitionKernel",
    "PathwiseTransitionKernel",
]
