#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unified native temporal solver engine for retarded, neutral, and stochastic DDEs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax._strict import StrictModule
from phydrax._tree_math import tree_allfinite, tree_where
from phydrax._validation import nonnegative_integer, positive_integer
from phydrax.linalg import AbstractRealCoordinateMap
from phydrax.metrix import AbstractStateGeometry
from phydrax.nonlinear import implicit_root_result, NonlinearSystemProblem
from phydrax.stochastic import WienerRealization
from phydrax.stochastic._brownian_tree import VirtualBrownianTree
from phydrax.typing import PyTree

from .._numerics._online_checkpoint import resolve_checkpoint_count, write_once
from ._delay import (
    _distributed_delay_value,
    _invalid_geometry_tangent,
    ConstantDelay,
    DelayDifferentialProblem,
    DelayHistory,
    DelayHistoryDerivative,
    DelayHistoryWindow,
    DelayTerm,
    DelayValues,
    DelayWienerTerm,
    DerivativeDelay,
    DistributedDelay,
    FunctionalDelay,
    NeutralDelayProblem,
)
from ._delay_adjoint import (
    CheckpointedDelayAdjoint,
    delay_adjoint_route,
    delay_differentiation_evidence,
    DelayAdjointPolicy,
    resolve_delay_adjoint,
    SegmentedDelayAdjoint,
)
from ._delay_capabilities import (
    AdaptiveStochasticDelayPolicy,
    backsolve_delay_adjoint,
    BacksolveDelayAdjoint,
    CertifiedTruncatedFunctionalDelay,
    DelayPrimalTape,
    evaluate_certified_truncated_delay,
    ExponentialConvolutionDelay,
    InfiniteMemoryEvidence,
    StochasticDelayControllerEvidence,
)
from ._delay_discontinuity import (
    constant_discontinuity_schedule,
    DiscontinuitySchedule,
    DynamicDiscontinuityState,
    localize_state_dependent_discontinuity,
    neutral_discontinuity_times,
    StateDependentDiscontinuityTracker,
)
from ._delay_history import (
    _ComputedDelayHistory,
    _validated_dense_delay_query,
    DelayDenseInterpolation,
    DelayHistoryView,
    DenseDelayHistory,
    EmptyDelayHistory,
    RollingDelayHistory,
    StochasticDelayInterpolationContext,
    StochasticDelayInterpolationMode,
    StochasticDelayLocalData,
    StochasticDelayLocalInterpolation,
)
from ._delay_plan import (
    compile_delay_execution_plan,
    DelayExecutionMode,
    DelayExecutionPlan,
    DelayHistoryMode,
    fixed_delay_history_capacity,
    resolve_delay_solver,
)
from ._differential_solve import _normalize_event, NativeEventInput
from ._geometric import (
    _physical_tangent,
    AbstractGeometricSolver,
    GeometricDensePayload,
    GeometricLocalInterpolation,
    SRKMK,
)
from ._memory import MemoryEquationSolution
from ._save_schedule import validate_save_times
from ._state_packing import (
    _PreparedStateAdapter,
    ComplexStatePolicy,
    prepare_state_adapter,
)
from ._temporal_adjoint import (
    AdaptiveStepOutcome,
    ForwardModeAdjoint,
    FrozenScheduleReplayAdjoint,
    OnlineBinomialAdjoint,
    run_forward_mode_loop,
    run_frozen_schedule_replay,
    run_online_binomial_loop,
)
from ._temporal_controllers import (
    AbstractAdaptiveDifferentialStepController,
    AbstractDifferentialStepController,
    ClipStepSizeController,
    ConstantStepSize,
    PIDController,
    StepTo,
)
from ._temporal_events import (
    detect_and_resolve_events,
    DifferentialEvent,
    SteadyStateCondition,
)
from ._temporal_interpolation import (
    _PolynomialRKStepData,
    AbstractLocalInterpolation,
    LocalLinearInterpolation,
    PolynomialRKInterpolation,
    ThirdOrderHermiteInterpolation,
)
from ._temporal_solvers import (
    AbstractAdaptiveTemporalSolver,
    AbstractTemporalSolver,
    Euler,
    EulerHeun,
    TemporalStepContext,
)
from ._temporal_status import is_temporal_okay, temporal_status_array, TemporalStatus


type _DelayProblem = DelayDifferentialProblem | NeutralDelayProblem
type _DelayHistoryBuffer = DenseDelayHistory | RollingDelayHistory
type _DelayControllerInput = (
    AbstractDifferentialStepController | AdaptiveStochasticDelayPolicy | None
)
type _SaveWriterMode = Literal["while", "custom_vjp", "masked"]

# Exact inverse of the degree-4 Vandermonde matrix at theta = (0, 1/4, 1/2, 3/4, 1).
_NEUTRAL_POLY_NODES: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
_NEUTRAL_POLY_VINV: np.ndarray = np.linalg.inv(
    np.vander(np.asarray(_NEUTRAL_POLY_NODES, dtype=np.float64), increasing=True)
)


# ---------------------------------------------------------------------------
# Coordinate packing adapters & dense interpolation views
# ---------------------------------------------------------------------------


def _unpack_tangent_values(
    adapter: _PreparedStateAdapter,
    value: ArrayLike,
    sample_rank: int,
    tangent_shape: tuple[int, ...],
    /,
) -> Array:
    if not adapter.active:
        return jnp.asarray(value).astype(jnp.dtype(adapter.public_dtype))
    if tuple(tangent_shape) != adapter.state_shape:
        raise ValueError(
            "Real-coordinate tangent unpacking requires equal point and tangent shapes."
        )
    return jnp.asarray(adapter.unpack_values(value, sample_rank))


@final
class _CoordinateDelayHistory(StrictModule):
    history: DelayHistory
    adapter: _PreparedStateAdapter

    def __call__(self, time: Array, args: Any) -> Array:
        pub_args = self.adapter.unpack_args(args)
        return jnp.asarray(
            self.adapter.pack_state(self.history(time, pub_args), owner="Delay history")
        )


@final
class _CoordinateDelayDerivative(StrictModule):
    derivative: DelayHistoryDerivative
    adapter: _PreparedStateAdapter
    tangent_shape: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, time: Array, args: Any) -> Array:
        pub_args = self.adapter.unpack_args(args)
        return jnp.asarray(
            self.adapter.pack_tangent(
                self.derivative(time, pub_args),
                self.tangent_shape,
                owner="Delay history derivative",
            )
        )


@final
class _PublicHistoryView(StrictModule):
    """Unpacking history proxy passed directly into ``DelayHistoryWindow``."""

    history: DelayHistoryView
    adapter: _PreparedStateAdapter
    tangent_shape: tuple[int, ...] = eqx.field(static=True)

    def value(self, time: Array, /, *, left: bool = False) -> Array:
        return jnp.asarray(self.adapter.unpack_state(self.history.value(time, left=left)))

    def values(self, times: ArrayLike, /, *, left: bool = False) -> Array:
        return jnp.asarray(
            self.adapter.unpack_values(
                self.history.values(times, left=left), jnp.asarray(times).ndim
            )
        )

    def derivative(self, time: Array, /, *, left: bool = False) -> Array:
        return jnp.asarray(
            self.adapter.unpack_tangent(
                self.history.derivative(time, left=left), self.tangent_shape
            )
        )

    def derivatives(self, times: ArrayLike, /, *, left: bool = False) -> Array:
        return _unpack_tangent_values(
            self.adapter,
            self.history.derivatives(times, left=left),
            jnp.asarray(times).ndim,
            self.tangent_shape,
        )


@final
class _CoordinateDelayInterpolation(StrictModule):
    interpolation: Any
    adapter: _PreparedStateAdapter
    tangent_shape: tuple[int, ...] = eqx.field(static=True)

    @property
    def history(self) -> Any:
        return self.interpolation.history

    @property
    def computed_history(self) -> Any:
        return self.interpolation.computed_history

    @property
    def final_time(self) -> Any:
        return self.interpolation.final_time

    @property
    def lower_time(self) -> Any:
        return self.interpolation.lower_time

    def evaluate(self, query_times: ArrayLike, /, *, left: bool = True) -> Array:
        query = jnp.asarray(query_times)
        values = self.interpolation.evaluate(query, left=left)
        if not self.adapter.active:
            return jnp.asarray(values)
        return jnp.asarray(self.adapter.unpack_values(values, query.ndim))

    def derivative(self, query_times: ArrayLike, /, *, left: bool = True) -> Array:
        query = jnp.asarray(query_times)
        derivs = self.interpolation.derivative(query, left=left)
        if not self.adapter.active:
            return jnp.asarray(derivs)
        return _unpack_tangent_values(
            self.adapter, derivs, query.ndim, self.tangent_shape
        )


@final
class _VectorizedDelayDenseInterpolation(StrictModule):
    """Batched dense evaluation for vectorized stochastic delay realizations."""

    histories: _DelayHistoryBuffer
    initial_history: DelayHistory
    initial_derivative: DelayHistoryDerivative | None
    args: Any
    initial_time: Array
    final_times: Array
    lower_times: Array | None
    state_shape: tuple[int, ...] = eqx.field(static=True)
    derivative_shape: tuple[int, ...] = eqx.field(static=True)
    sample_shape: tuple[int, ...] = eqx.field(static=True)

    def _validate_queries(self, query_times: ArrayLike, left: bool, /) -> Array:
        lower = (
            self.initial_time if self.lower_times is None else jnp.max(self.lower_times)
        )
        upper = jnp.min(self.final_times)
        return _validated_dense_delay_query(
            query_times,
            left,
            lower,
            upper,
            message="Dense delay query times must lie within every solution interval.",
        )

    @eqx.filter_jit
    def evaluate(self, query_times: ArrayLike, /, *, left: bool = True) -> Array:
        query = self._validate_queries(query_times, left)
        flat_query = query.reshape((-1,))

        def eval_one(history: _DelayHistoryBuffer) -> Array:
            view = DelayHistoryView(
                initial_history=self.initial_history,
                initial_derivative=self.initial_derivative,
                args=self.args,
                initial_time=self.initial_time,
                computed_history=history,
                state_shape=self.state_shape,
                geometry=None,
                derivative_shape=self.derivative_shape,
            )
            return view.values(flat_query, left=left)

        values = jax.vmap(eval_one)(self.histories)
        return values.reshape(self.sample_shape + query.shape + self.state_shape)


def _build_dense_interpolation(
    evaluator: _DelayEvaluator,
    computed_history: _DelayHistoryBuffer,
    packed_args: Any,
    final_time: Array,
    sample_shape: tuple[int, ...],
    /,
) -> Any:
    rolling = (
        computed_history if isinstance(computed_history, RollingDelayHistory) else None
    )
    if sample_shape:
        lower_ts = None if rolling is None else rolling.retained_interval[0]
        interp: Any = _VectorizedDelayDenseInterpolation(
            histories=computed_history,
            initial_history=evaluator.initial_history,
            initial_derivative=evaluator.initial_derivative,
            args=packed_args,
            initial_time=evaluator.initial_time,
            final_times=final_time,
            lower_times=lower_ts,
            state_shape=evaluator.backend_shape,
            derivative_shape=evaluator.backend_tangent_shape,
            sample_shape=sample_shape,
        )
    else:
        view = DelayHistoryView(
            initial_history=evaluator.initial_history,
            initial_derivative=evaluator.initial_derivative,
            args=packed_args,
            initial_time=evaluator.initial_time,
            computed_history=computed_history,
            state_shape=evaluator.backend_shape,
            geometry=None,
            derivative_shape=evaluator.backend_tangent_shape,
        )
        interp = DelayDenseInterpolation(
            history=view,
            final_time=final_time,
            lower_time=None if rolling is None else rolling.retained_interval[0],
        )
    if evaluator.state_adapter.active or isinstance(interp, DelayDenseInterpolation):
        return _CoordinateDelayInterpolation(
            interp, evaluator.state_adapter, evaluator.tangent_shape
        )
    return interp


# ---------------------------------------------------------------------------
# Validation & configuration helpers
# ---------------------------------------------------------------------------


@final
class _DelayValidation(StrictModule):
    predicates: Array
    messages: tuple[str, ...] = eqx.field(static=True)

    def apply(self, value: Array, /) -> Array:
        result = value
        for index, message in enumerate(self.messages):
            result = eqx.error_if(result, self.predicates[index], message)
        return result


def _validate_positive_tolerances(
    rtol: float,
    atol: float,
    root_rtol: float,
    root_atol: float,
    max_root_iterations: int,
    /,
) -> None:
    for value, name in (
        (rtol, "rtol"),
        (atol, "atol"),
        (root_rtol, "root_rtol"),
        (root_atol, "root_atol"),
    ):
        scalar = float(value)
        if not isfinite(scalar) or scalar <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    positive_integer(max_root_iterations, "max_root_iterations")


def _validate_memory_extensions(
    problem: _DelayProblem,
    exponential_delays: Sequence[ExponentialConvolutionDelay],
    certified_truncated_delays: Sequence[CertifiedTruncatedFunctionalDelay],
    /,
) -> tuple[
    tuple[ExponentialConvolutionDelay, ...],
    tuple[CertifiedTruncatedFunctionalDelay, ...],
    bool,
    Array,
]:
    exp_terms = tuple(exponential_delays)
    trunc_terms = tuple(certified_truncated_delays)
    if any(not isinstance(t, ExponentialConvolutionDelay) for t in exp_terms):
        raise TypeError(
            "exponential_delays must contain ExponentialConvolutionDelay instances."
        )
    if any(not isinstance(t, CertifiedTruncatedFunctionalDelay) for t in trunc_terms):
        raise TypeError(
            "certified_truncated_delays must contain CertifiedTruncatedFunctionalDelay instances."
        )
    names = (*(t.name for t in exp_terms), *(t.name for t in trunc_terms))
    if len(set(names)) != len(names):
        raise ValueError("Memory extension names must be unique.")
    seen = set(names)
    covered = all(
        term.name in seen
        for term in problem.delay_terms
        if isinstance(term, FunctionalDelay) and term.infinite_memory
    )
    finite_lags = [
        jnp.asarray(term.maximum_delay, dtype=problem.t0.dtype)
        for term in problem.delay_terms
        if term.name not in seen
        and term.maximum_delay is not None
        and not (isinstance(term, FunctionalDelay) and term.infinite_memory)
    ] + [jnp.asarray(t.retained_window, dtype=problem.t0.dtype) for t in trunc_terms]
    effective_max_lag = (
        jnp.max(jnp.stack(finite_lags)) if finite_lags else problem.minimum_delay
    )
    return (
        exp_terms,
        trunc_terms,
        covered and bool(exp_terms or trunc_terms),
        effective_max_lag,
    )


def _validate_delay_controls(
    problem: Any,
    /,
    *,
    dense: bool,
    history_mode: DelayHistoryMode,
    max_steps: int | None,
    history_capacity: int | None,
    history_margin: int,
    max_discontinuities: int,
    rtol: float,
    atol: float,
    root_rtol: float,
    root_atol: float,
    max_root_iterations: int,
    throw: bool,
    complex_state_policy: ComplexStatePolicy | None,
    state_coordinates: AbstractRealCoordinateMap | None,
) -> _PreparedStateAdapter:
    if not isinstance(problem, (DelayDifferentialProblem, NeutralDelayProblem)):
        raise TypeError(
            "solve_delay requires a DelayDifferentialProblem or NeutralDelayProblem."
        )
    if not isinstance(dense, bool) or not isinstance(throw, bool):
        raise TypeError("dense and throw must be booleans.")
    if max_steps is not None:
        positive_integer(max_steps, "max_steps")
    elif history_mode == "full":
        raise ValueError("Full delay history requires a finite max_steps.")
    if history_capacity is not None:
        positive_integer(history_capacity, "history_capacity")
    positive_integer(history_margin, "history_margin")
    positive_integer(max_discontinuities, "max_discontinuities")
    _validate_positive_tolerances(rtol, atol, root_rtol, root_atol, max_root_iterations)
    return prepare_state_adapter(
        problem.initial_state,
        complex_state_policy,
        state_coordinates,
        problem.state_geometry,
        default_complex_strategy="native",
    )


def _prepare_discontinuity_data(
    problem: _DelayProblem,
    solver: AbstractTemporalSolver,
    constant_lags: tuple[Array, ...],
    initial_discontinuities: ArrayLike | Sequence[float] | None,
    discontinuity_depth: int | None,
    max_discontinuities: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, int | None, int]:
    """Build declared sources, static knot schedule, and tracker seeds."""
    neutral = problem.neutral
    if neutral and discontinuity_depth is not None:
        raise ValueError(
            "Neutral delay solves propagate discontinuities through the full horizon; "
            "discontinuity_depth must be None."
        )
    if neutral:
        depth: int | None = None
    elif discontinuity_depth is not None:
        depth = nonnegative_integer(discontinuity_depth, "discontinuity_depth")
    else:
        order = solver.capabilities.order
        depth = 1 if order is None else max(1, order)

    if initial_discontinuities is None:
        declared = (
            jnp.empty((0,), dtype=problem.t0.dtype)
            if neutral
            else problem.t0.reshape((1,))
        )
    else:
        declared = jnp.asarray(initial_discontinuities, dtype=problem.t0.dtype)
        if declared.ndim != 1:
            raise ValueError("initial_discontinuities must be a rank-1 array or None.")
        declared = eqx.error_if(
            declared,
            ~jnp.all(jnp.isfinite(declared)),
            "initial_discontinuities must be finite.",
        )
    if neutral:
        compat = jnp.where(
            problem.initial_derivative_compatible,
            jnp.asarray(jnp.inf, dtype=problem.t0.dtype),
            problem.t0,
        ).reshape((1,))
        sources = jnp.concatenate((declared, compat))
    else:
        sources = declared
    lags = (
        jnp.stack(constant_lags)
        if constant_lags
        else jnp.empty((0,), dtype=problem.t0.dtype)
    )
    if depth is None:
        discs = neutral_discontinuity_times(
            lags, sources, problem.t1, max_discontinuities=max_discontinuities
        )
        t_times, t_gens, t_depth = (
            sources,
            jnp.zeros(sources.shape, dtype=jnp.int32),
            max_discontinuities,
        )
    else:
        discs, gens = constant_discontinuity_schedule(
            lags, sources, depth=depth, max_discontinuities=max_discontinuities
        )
        t_times, t_gens, t_depth = discs, gens, depth
    knots = jnp.sort(
        jnp.where(
            jnp.isfinite(discs) & (discs > problem.t0) & (discs < problem.t1),
            discs,
            jnp.asarray(jnp.inf, dtype=problem.t0.dtype),
        )
    )
    return declared, knots, discs, lags, t_times, t_gens, depth, t_depth


def _schedule_from_knots(knots: Array, horizon: Array, /) -> DiscontinuitySchedule:
    return DiscontinuitySchedule(
        knots, jnp.zeros(knots.shape, dtype=jnp.int32), horizon, kind="constant"
    )


def _validate_delay_adjoint(
    adjoint: DelayAdjointPolicy | None, *, max_steps: int | None
) -> DelayAdjointPolicy:
    resolved = resolve_delay_adjoint(adjoint)
    route = delay_adjoint_route(resolved)
    if route == "backsolve":
        raise ValueError(
            "BacksolveAdjoint is not supported for delay equations; use BacksolveDelayAdjoint."
        )
    if route == "implicit":
        raise ValueError("ImplicitAdjoint is not supported for delay equations.")
    if route == "frozen-replay" and max_steps is None:
        raise ValueError(
            "FrozenScheduleReplayAdjoint requires a bounded max_steps (got None)."
        )
    return resolved


def _select_base_delay_controller(
    solver: AbstractTemporalSolver,
    stepsize_controller: _DelayControllerInput,
    rtol: float,
    atol: float,
    stochastic: bool,
    /,
) -> AbstractDifferentialStepController:
    if stepsize_controller is not None:
        if isinstance(stepsize_controller, AbstractDifferentialStepController):
            return stepsize_controller
        raise TypeError(
            "stepsize_controller must be an AbstractDifferentialStepController, "
            "AdaptiveStochasticDelayPolicy, or None."
        )
    if (
        stochastic
        or isinstance(solver, AbstractGeometricSolver)
        or not isinstance(solver, AbstractAdaptiveTemporalSolver)
    ):
        return ConstantStepSize()
    with jax.ensure_compile_time_eval():
        return PIDController(rtol=float(rtol), atol=float(atol))


def _validate_fixed_delay_dt0(dt0: ArrayLike | None, maximum_step: Array, /) -> Array:
    if dt0 is None:
        raise ValueError("Fixed delay solves require dt0.")
    dt_fixed = jnp.asarray(dt0, dtype=jnp.float64)
    if dt_fixed.ndim != 0:
        raise ValueError("dt0 must be a scalar.")
    dt_fixed = eqx.error_if(
        dt_fixed,
        (~jnp.isfinite(dt_fixed)) | (dt_fixed <= jnp.asarray(0.0, dtype=jnp.float64)),
        "dt0 must be finite and positive.",
    )
    return eqx.error_if(
        dt_fixed,
        dt_fixed > maximum_step.astype(jnp.float64),
        "Fixed delay dt0 exceeds the causal delay step bound.",
    )


def _resolve_delay_controller(
    solver: AbstractTemporalSolver,
    stepsize_controller: _DelayControllerInput,
    /,
    *,
    rtol: float,
    atol: float,
    dt0: ArrayLike | None,
    maximum_step: Array,
    stochastic: bool,
) -> tuple[AbstractDifferentialStepController, str, Array | None]:
    base = _select_base_delay_controller(
        solver, stepsize_controller, rtol, atol, stochastic
    )
    if isinstance(solver, AbstractGeometricSolver):
        if dt0 is None:
            raise ValueError("Geometric delay solvers require an explicit fixed dt0.")
        if not isinstance(base, ConstantStepSize):
            raise ValueError("Geometric delay solvers require ConstantStepSize.")
    if isinstance(base, AbstractAdaptiveDifferentialStepController):
        if stochastic:
            raise ValueError(
                "Adaptive stochastic delay solves require AdaptiveStochasticDelayPolicy."
            )
        if not isinstance(solver, AbstractAdaptiveTemporalSolver):
            raise ValueError(
                f"{type(solver).__name__} does not provide an embedded error estimate "
                "required by an adaptive step-size controller."
            )
        return (
            base,
            "adaptive",
            None if dt0 is None else jnp.asarray(dt0, dtype=jnp.float64),
        )
    if isinstance(base, (StepTo, ClipStepSizeController)) or not isinstance(
        base, ConstantStepSize
    ):
        raise ValueError("Fixed delay solves require ConstantStepSize.")
    return base, "fixed", _validate_fixed_delay_dt0(dt0, maximum_step)


def _is_traced_value(value: Any, /) -> bool:
    return any(isinstance(leaf, jax_core.Tracer) for leaf in jax.tree.leaves(value))


def _filter_cond(
    pred: Array,
    true_fn: Callable[[Any], Any],
    false_fn: Callable[[Any], Any],
    operand: Any,
    /,
) -> Any:
    """``jax.lax.cond`` preserving non-array static leaves (e.g. Python callables)."""
    dyn_in, static_in = eqx.partition(operand, eqx.is_array)
    static_holder: list[Any] = []

    def _run_true(dyn: Any) -> Any:
        out = true_fn(eqx.combine(dyn, static_in))
        dyn_out, static_out = eqx.partition(out, eqx.is_array)
        if not static_holder:
            static_holder.append(static_out)
        return dyn_out

    def _run_false(dyn: Any) -> Any:
        out = false_fn(eqx.combine(dyn, static_in))
        dyn_out, static_out = eqx.partition(out, eqx.is_array)
        if not static_holder:
            static_holder.append(static_out)
        return dyn_out

    dyn_res = jax.lax.cond(pred, _run_true, _run_false, dyn_in)
    return eqx.combine(dyn_res, static_holder[0])


def _stop_grad_arrays(tree: Any, /) -> Any:
    return jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_array(leaf) else leaf,
        tree,
    )


def _resolve_fixed_rolling_capacity(
    max_steps: int | None,
    history_capacity: int | None,
    history_margin: int,
    maximum_lag: Array | None,
    dt0: ArrayLike | None,
    discontinuities: Array,
    initial_time: Array,
    extra_slots: int,
    step_budget: int | None,
    /,
) -> int:
    if maximum_lag is None or dt0 is None:
        raise ValueError(
            "Fixed rolling delay solves require a finite maximum delay and dt0."
        )
    is_traced = any(
        _is_traced_value(v) for v in (maximum_lag, dt0, discontinuities, initial_time)
    )
    if is_traced:
        if history_capacity is not None:
            return history_capacity + extra_slots
        budget = max_steps if step_budget is None else step_budget
        if budget is not None:
            return budget + history_margin + extra_slots
        raise ValueError(
            "Rolling delay solves with traced lag or step require explicit "
            "history_capacity or a finite step budget."
        )
    required = fixed_delay_history_capacity(
        maximum_lag,
        dt0,
        margin=history_margin,
        breakpoints=discontinuities,
        initial_time=initial_time,
    )
    if history_capacity is not None and history_capacity < required:
        raise ValueError(
            f"history_capacity is below the exact fixed-step lag-window bound ({required})."
        )
    return (required if history_capacity is None else history_capacity) + extra_slots


def _resolve_history_capacity(
    history_mode: DelayHistoryMode,
    controller_mode: str,
    max_steps: int | None,
    history_capacity: int | None,
    history_margin: int,
    maximum_lag: Array | None,
    dt0: ArrayLike | None,
    discontinuities: Array,
    initial_time: Array,
    extra_slots: int = 0,
    /,
    *,
    step_budget: int | None = None,
) -> int:
    if history_mode == "full":
        if max_steps is None:
            raise ValueError("Full delay history requires a finite max_steps.")
        return (max_steps if history_capacity is None else history_capacity) + extra_slots
    if controller_mode == "adaptive":
        if history_capacity is None:
            raise ValueError(
                "Adaptive rolling delay solves require an explicit history_capacity."
            )
        return history_capacity + extra_slots
    return _resolve_fixed_rolling_capacity(
        max_steps,
        history_capacity,
        history_margin,
        maximum_lag,
        dt0,
        discontinuities,
        initial_time,
        extra_slots,
        step_budget,
    )


def _validate_stochastic_realization(
    problem: DelayDifferentialProblem,
    realization: WienerRealization | None,
    solver: AbstractTemporalSolver,
    dt0: ArrayLike | None,
    /,
) -> WienerRealization:
    if realization is None:
        raise ValueError("Stochastic delay problems require a WienerRealization.")
    if not isinstance(realization, WienerRealization):
        raise TypeError("realization must be a WienerRealization.")
    if realization.noise_shape != problem.noise_shape:
        raise ValueError(
            "WienerRealization noise_shape does not match the delay problem."
        )
    if realization.noise_id != problem.noise_id:
        raise ValueError("WienerRealization noise_id does not match the delay problem.")
    if not _is_traced_value(problem.t0) and not _is_traced_value(problem.t1):
        if realization.support[0] > float(problem.t0) or realization.support[1] < float(
            problem.t1
        ):
            raise ValueError(
                "WienerRealization support must cover the delay solve interval."
            )
    if not isinstance(solver, (Euler, EulerHeun, SRKMK)):
        raise ValueError(
            f"{type(solver).__name__} has no certified stochastic delay history "
            "interpolation; use Euler, EulerHeun, or SRKMK."
        )
    if problem.interpretation == "ito" and not solver.ito:
        raise ValueError(
            f"{type(solver).__name__} does not support Itô stochastic delay equations."
        )
    if problem.interpretation == "stratonovich" and not solver.stratonovich:
        raise ValueError(
            f"{type(solver).__name__} does not support Stratonovich stochastic delay equations."
        )
    if dt0 is not None:
        dt_val = jnp.asarray(dt0, dtype=jnp.float64)
        _ = eqx.error_if(
            dt_val,
            jnp.asarray(realization.tolerance, dtype=jnp.float64) >= dt_val,
            "WienerRealization tolerance must be strictly smaller than dt0.",
        )
    return realization


# ---------------------------------------------------------------------------
# Unified Delay Term Evaluator & Vector Fields
# ---------------------------------------------------------------------------


def _check_geometry_point(
    geometry: AbstractStateGeometry,
    point: Array,
    message: str,
    predicates: list[Array],
    messages: list[str],
    /,
) -> None:
    membership = jnp.asarray(geometry.contains(point), dtype=jnp.bool_)
    if membership.shape != ():
        raise ValueError("State geometry contains() must return a scalar boolean.")
    predicates.append(~membership)
    messages.append(message)


def _check_geometry_batch(
    geometry: AbstractStateGeometry,
    points: Array,
    predicates: list[Array],
    messages: list[str],
    /,
) -> None:
    membership = jax.vmap(lambda c: jnp.asarray(geometry.contains(c), dtype=jnp.bool_))(
        points
    )
    if membership.shape != (points.shape[0],):
        raise ValueError("State geometry contains() must return a scalar boolean.")
    predicates.append(~jnp.all(membership))
    messages.append("A delayed history value lies outside state_geometry.")


@final
class _DelayEvaluator(StrictModule):
    """Canonical evaluation of all declared delay terms and memory extensions."""

    delay_terms: tuple[DelayTerm, ...]
    initial_history: DelayHistory
    initial_derivative: DelayHistoryDerivative | None
    initial_time: Array
    horizon_end: Array
    state_shape: tuple[int, ...] = eqx.field(static=True)
    tangent_shape: tuple[int, ...] = eqx.field(static=True)
    backend_shape: tuple[int, ...] = eqx.field(static=True)
    backend_tangent_shape: tuple[int, ...] = eqx.field(static=True)
    geometry: AbstractStateGeometry | None
    state_adapter: _PreparedStateAdapter
    exponential_delays: tuple[ExponentialConvolutionDelay, ...] = ()
    certified_truncated_delays: tuple[CertifiedTruncatedFunctionalDelay, ...] = ()

    def _history_view(
        self, computed_history: _ComputedDelayHistory, packed_args: Any, /
    ) -> DelayHistoryView:
        return DelayHistoryView(
            initial_history=self.initial_history,
            initial_derivative=self.initial_derivative,
            args=packed_args,
            initial_time=self.initial_time,
            computed_history=computed_history,
            state_shape=self.backend_shape,
            geometry=None,
            derivative_shape=self.backend_tangent_shape,
            checked=False,
        )

    def _eval_derivative_term(
        self,
        term: DerivativeDelay,
        time: Array,
        public_state: Array,
        public_args: Any,
        history: DelayHistoryView,
        left: bool,
        predicates: list[Array],
        messages: list[str],
        /,
    ) -> tuple[Array, Array, Array]:
        point = term.delay
        lag = (
            point.delay
            if isinstance(point, ConstantDelay)
            else point.value(time, public_state, public_args)
        )
        raw_delayed, val_ok = history._value_with_validity(time - lag, left=left)
        raw_deriv, deriv_ok = history._derivative_with_validity(time - lag, left=left)
        delayed_state = jnp.asarray(self.state_adapter.unpack_state(raw_delayed))
        value = jnp.asarray(
            self.state_adapter.unpack_tangent(raw_deriv, self.tangent_shape)
        )
        if self.geometry is not None and not self.geometry.trivial:
            predicates.append(
                _invalid_geometry_tangent(
                    self.geometry, delayed_state, value, self.tangent_shape
                )
            )
            messages.append(
                f"DerivativeDelay {term.name!r} queried a history derivative "
                "that is not tangent at the delayed state."
            )
        if term.transport is not None:
            value = jnp.asarray(
                term.transport(delayed_state, public_state, value, public_args)
            )
        elif self.geometry is not None and not self.geometry.trivial:
            value = jnp.asarray(
                self.geometry.transport_tangent(delayed_state, public_state, value)
            )
        return value, delayed_state[None, ...], val_ok & deriv_ok

    def _eval_single_term(
        self,
        term: DelayTerm,
        time: Array,
        public_state: Array,
        public_args: Any,
        history: DelayHistoryView,
        left: bool,
        predicates: list[Array],
        messages: list[str],
        /,
    ) -> tuple[Array, Array | None, Array]:
        true_b = jnp.asarray(True, dtype=jnp.bool_)
        if isinstance(term, FunctionalDelay):
            proxy = _PublicHistoryView(history, self.state_adapter, self.tangent_shape)
            window = DelayHistoryWindow(
                proxy, time, term.minimum_delay, term.maximum_delay
            )
            return (
                jnp.asarray(term.functional(time, public_state, window, public_args)),
                None,
                true_b,
            )
        if isinstance(term, DistributedDelay):
            raw_delayed, nodes_ok = history._values_with_validity(
                time - term.nodes, left=left
            )
            delayed = jnp.asarray(self.state_adapter.unpack_values(raw_delayed, 1))
            val = _distributed_delay_value(
                term, time, public_state, delayed, public_args, self.state_shape
            )
            return val, delayed, nodes_ok
        if isinstance(term, DerivativeDelay):
            return self._eval_derivative_term(
                term, time, public_state, public_args, history, left, predicates, messages
            )
        lag = (
            term.delay
            if isinstance(term, ConstantDelay)
            else term.value(time, public_state, public_args)
        )
        raw_val, val_ok = history._value_with_validity(time - lag, left=left)
        value = jnp.asarray(self.state_adapter.unpack_state(raw_val))
        return value, value[None, ...], val_ok

    def _validate_term_output(
        self,
        term: DelayTerm,
        public_state: Array,
        value: Array,
        delayed_states: Array | None,
        predicates: list[Array],
        messages: list[str],
        /,
    ) -> None:
        is_tangent = isinstance(term, DerivativeDelay) or (
            isinstance(term, FunctionalDelay) and term.output_kind == "tangent"
        )
        expected = self.tangent_shape if is_tangent else self.state_shape
        if value.shape != expected:
            raise ValueError(
                f"Delay term {term.name!r} changed its declared role shape; "
                f"expected {expected}, got {value.shape}."
            )
        if self.geometry is None:
            return
        if delayed_states is not None:
            _check_geometry_batch(self.geometry, delayed_states, predicates, messages)
        if isinstance(term, DistributedDelay):
            _check_geometry_point(
                self.geometry,
                value,
                f"DistributedDelay {term.name!r} reducer returned a point outside state_geometry.",
                predicates,
                messages,
            )
        elif isinstance(term, FunctionalDelay) and term.output_kind == "point":
            _check_geometry_point(
                self.geometry,
                value,
                f"FunctionalDelay {term.name!r} returned a point outside state_geometry.",
                predicates,
                messages,
            )
        elif not self.geometry.trivial and is_tangent:
            msg = (
                f"DerivativeDelay {term.name!r} transport must return a tangent at the current state."
                if isinstance(term, DerivativeDelay)
                else f"FunctionalDelay {term.name!r} returned a non-tangent value."
            )
            predicates.append(
                _invalid_geometry_tangent(
                    self.geometry, public_state, value, self.tangent_shape
                )
            )
            messages.append(msg)

    def _eval_truncated_term(
        self,
        term: CertifiedTruncatedFunctionalDelay,
        time: Array,
        public_args: Any,
        history: DelayHistoryView,
        min_lag: Array,
        occupancy: Array,
        /,
    ) -> tuple[Array, InfiniteMemoryEvidence]:
        proxy = _PublicHistoryView(history, self.state_adapter, self.tangent_shape)
        window = DelayHistoryWindow(
            proxy, time, min_lag, jnp.asarray(term.retained_window, dtype=time.dtype)
        )
        return evaluate_certified_truncated_delay(
            term, time, window, args=public_args, memory_occupancy=occupancy
        )

    def evaluate_memory(
        self,
        time: Array,
        packed_state: Array,
        computed_history: _ComputedDelayHistory,
        packed_args: Any,
        /,
        *,
        left: bool = False,
        exp_moments: tuple[Array, ...] = (),
    ) -> tuple[DelayValues, _DelayValidation, tuple[InfiniteMemoryEvidence, ...], Array]:
        public_state = jnp.asarray(self.state_adapter.unpack_state(packed_state))
        public_args = self.state_adapter.unpack_args(packed_args)
        history = self._history_view(computed_history, packed_args)
        occupancy = (
            computed_history.size
            if isinstance(computed_history, (DenseDelayHistory, RollingDelayHistory))
            else jnp.int32(0)
        )
        exp_map = {t.name: (i, t) for i, t in enumerate(self.exponential_delays)}
        trunc_map = {t.name: t for t in self.certified_truncated_delays}
        names: list[str] = []
        values: list[Array] = []
        predicates: list[Array] = []
        messages: list[str] = []
        trunc_evs: list[InfiniteMemoryEvidence] = []
        consumed: set[str] = set()
        history_valid = jnp.asarray(True, dtype=jnp.bool_)

        for term in self.delay_terms:
            names.append(term.name)
            if term.name in exp_map:
                idx, exp_term = exp_map[term.name]
                consumed.add(term.name)
                values.append(exp_term.observation(exp_moments[idx], public_args))
            elif term.name in trunc_map:
                consumed.add(term.name)
                val, ev = self._eval_truncated_term(
                    trunc_map[term.name],
                    time,
                    public_args,
                    history,
                    jnp.asarray(term.minimum_delay, dtype=time.dtype),
                    occupancy,
                )
                values.append(val)
                trunc_evs.append(ev)
            else:
                val, delayed, term_ok = self._eval_single_term(
                    term,
                    time,
                    public_state,
                    public_args,
                    history,
                    left,
                    predicates,
                    messages,
                )
                history_valid = history_valid & term_ok
                self._validate_term_output(
                    term, public_state, val, delayed, predicates, messages
                )
                values.append(val)

        for idx, exp_term in enumerate(self.exponential_delays):
            if exp_term.name not in consumed:
                names.append(exp_term.name)
                values.append(exp_term.observation(exp_moments[idx], public_args))
        for trunc_term in self.certified_truncated_delays:
            if trunc_term.name not in consumed:
                val, ev = self._eval_truncated_term(
                    trunc_term,
                    time,
                    public_args,
                    history,
                    jnp.asarray(0.0, dtype=time.dtype),
                    occupancy,
                )
                names.append(trunc_term.name)
                values.append(val)
                trunc_evs.append(ev)

        validation = _DelayValidation(
            jnp.stack(tuple(predicates))
            if predicates
            else jnp.empty((0,), dtype=jnp.bool_),
            tuple(messages),
        )
        return (
            DelayValues(tuple(names), tuple(values)),
            validation,
            tuple(trunc_evs),
            history_valid,
        )


def _evaluate_drift_with_memory(
    drift_fn: Callable[[Array, Array, DelayValues, Any], ArrayLike],
    evaluator: _DelayEvaluator,
    time: Array,
    packed_state: Array,
    memory: DelayValues,
    validation: _DelayValidation,
    packed_args: Any,
    /,
    *,
    history_valid: Array | None = None,
) -> Array:
    if packed_state.shape != evaluator.backend_shape:
        raise ValueError("Delay solver state changed its backend coordinate shape.")
    current = jnp.asarray(evaluator.state_adapter.unpack_state(packed_state))
    if evaluator.geometry is not None:
        mem_ok = jnp.asarray(evaluator.geometry.contains(current), dtype=jnp.bool_)
        if mem_ok.shape != ():
            raise ValueError("State geometry contains() must return a scalar boolean.")
        current = eqx.error_if(
            current,
            ~mem_ok,
            "A geometric delay solver stage lies outside state_geometry.",
        )
    value = jnp.asarray(
        drift_fn(time, current, memory, evaluator.state_adapter.unpack_args(packed_args))
    )
    if value.shape != evaluator.tangent_shape:
        raise ValueError(
            "Delay drift changed its declared physical tangent shape; "
            f"expected {evaluator.tangent_shape}, got {value.shape}."
        )
    value = validation.apply(value)
    if evaluator.geometry is not None:
        value = _physical_tangent(
            evaluator.geometry, current, value, "Geometric delay drift"
        )
    packed = jnp.asarray(
        evaluator.state_adapter.pack_tangent(
            value, evaluator.tangent_shape, owner="Delay drift"
        )
    )
    if history_valid is not None:
        packed = jnp.where(
            history_valid, packed, jnp.asarray(jnp.nan, dtype=packed.dtype)
        )
    return packed


@final
class _RetardedVectorField(StrictModule):
    """Side-aware native vector field binding a live accepted delay history."""

    drift_fn: Callable[[Array, Array, DelayValues, Any], ArrayLike]
    evaluator: _DelayEvaluator
    history: _ComputedDelayHistory
    exp_moments: tuple[Array, ...] = ()
    sided_sensitive: bool = eqx.field(static=True, default=False)

    def _eval_side(self, t: Array, state: Array, args: Any, *, left: bool) -> Array:
        memory, validation, _, hist_ok = self.evaluator.evaluate_memory(
            t, state, self.history, args, left=left, exp_moments=self.exp_moments
        )
        return _evaluate_drift_with_memory(
            self.drift_fn,
            self.evaluator,
            t,
            state,
            memory,
            validation,
            args,
            history_valid=hist_ok,
        )

    def evaluate_sided(
        self, t: Array, y: PyTree[Any], args: Any, /, *, right: Array
    ) -> Array:
        state = jnp.asarray(y)
        if not self.sided_sensitive:
            return self._eval_side(t, state, args, left=False)
        return _filter_cond(
            jnp.asarray(right, dtype=jnp.bool_),
            lambda _: self._eval_side(t, state, args, left=False),
            lambda _: self._eval_side(t, state, args, left=True),
            None,
        )

    def __call__(self, t: Array, y: PyTree[Any], args: Any) -> Array:
        return self.evaluate_sided(t, y, args, right=jnp.asarray(True, dtype=jnp.bool_))


@final
class _LiftedExponentialVectorField(StrictModule):
    """Coupled ODE vector field for exact Prony exponential-convolution memory."""

    drift_fn: Callable[[Array, Array, DelayValues, Any], ArrayLike]
    evaluator: _DelayEvaluator
    history: _ComputedDelayHistory

    def evaluate_sided(
        self, t: Array, state_tuple: PyTree[Any], args: Any, /, *, right: Array
    ) -> tuple[Array, tuple[Array, ...]]:
        del right
        packed_y, moments = state_tuple
        y_arr = jnp.asarray(packed_y)
        memory, validation, _, hist_ok = self.evaluator.evaluate_memory(
            t, y_arr, self.history, args, left=False, exp_moments=moments
        )
        dy = _evaluate_drift_with_memory(
            self.drift_fn,
            self.evaluator,
            t,
            y_arr,
            memory,
            validation,
            args,
            history_valid=hist_ok,
        )
        pub_y = jnp.asarray(self.evaluator.state_adapter.unpack_state(y_arr))
        dm_list = [
            -term.rates.reshape((term.rates.size,) + (1,) * pub_y.ndim).astype(
                m_val.dtype
            )
            * m_val
            + pub_y[None, ...].astype(m_val.dtype)
            for term, m_val in zip(
                self.evaluator.exponential_delays, moments, strict=True
            )
        ]
        return dy, tuple(dm_list)

    def __call__(
        self, t: Array, state_tuple: PyTree[Any], args: Any
    ) -> tuple[Array, tuple[Array, ...]]:
        return self.evaluate_sided(
            t, state_tuple, args, right=jnp.asarray(True, dtype=jnp.bool_)
        )


def _compute_neutral_transformed_state(
    problem: NeutralDelayProblem,
    evaluator: _DelayEvaluator,
    time: Array,
    packed_y: Array,
    computed_history: _ComputedDelayHistory,
    packed_args: Any,
    exp_moments: tuple[Array, ...],
    /,
) -> tuple[Array, Array]:
    """Compute ``z = y - N(t, delayed_left, args) - N_end(t, y, delayed_left, args)``."""
    y_pub = jnp.asarray(evaluator.state_adapter.unpack_state(packed_y))
    pub_args = evaluator.state_adapter.unpack_args(packed_args)
    mem, val, _, hist_ok = evaluator.evaluate_memory(
        time,
        packed_y,
        computed_history,
        packed_args,
        left=True,
        exp_moments=exp_moments,
    )
    n_ret = jnp.asarray(problem.neutral_functional(time, mem, pub_args))
    n_end = (
        jnp.zeros_like(y_pub)
        if problem.endpoint_neutral is None
        else jnp.asarray(problem.endpoint_neutral(time, y_pub, mem, pub_args))
    )
    z_pub = val.apply(y_pub - n_ret - n_end)
    z_packed = jnp.asarray(
        evaluator.state_adapter.pack_state(z_pub, owner="Transformed neutral state")
    )
    return z_packed, hist_ok


def _recover_neutral_state(
    problem: NeutralDelayProblem,
    evaluator: _DelayEvaluator,
    time: Array,
    packed_z: Array,
    packed_y_hint: Array,
    computed_history: _ComputedDelayHistory,
    packed_args: Any,
    /,
    *,
    exp_moments: tuple[Array, ...] = (),
) -> tuple[Array, DelayValues, _DelayValidation, Array, Array]:
    """Recover physical state ``y`` from transformed neutral state ``z``."""
    z_pub = jnp.asarray(evaluator.state_adapter.unpack_state(packed_z))
    pub_args = evaluator.state_adapter.unpack_args(packed_args)
    needs_implicit = problem.implicit_recovery or problem.has_state_dependent_delays

    if not needs_implicit:
        memory, validation, _, hist_ok = evaluator.evaluate_memory(
            time,
            packed_y_hint,
            computed_history,
            packed_args,
            left=False,
            exp_moments=exp_moments,
        )
        y_pub = validation.apply(
            z_pub + jnp.asarray(problem.neutral_functional(time, memory, pub_args))
        )
        packed_y = jnp.asarray(
            evaluator.state_adapter.pack_state(y_pub, owner="Recovered neutral state")
        )
        return packed_y, memory, validation, jnp.all(jnp.isfinite(y_pub)), hist_ok

    mem_hint, _, _, hist_hint_ok = evaluator.evaluate_memory(
        time,
        packed_y_hint,
        computed_history,
        packed_args,
        left=False,
        exp_moments=exp_moments,
    )
    if problem.recovery_initial_guess is not None:
        guess = jnp.asarray(
            problem.recovery_initial_guess(time, z_pub, mem_hint, pub_args)
        )
    else:
        guess = z_pub + jnp.asarray(problem.neutral_functional(time, mem_hint, pub_args))
    endpoint_fn = problem.endpoint_neutral

    def residual(candidate: Array, residual_args: Any) -> Array:
        t_val, z_val, hist_val, p_args, m_tup = residual_args
        p_cand = jnp.asarray(
            evaluator.state_adapter.pack_state(candidate, owner="Neutral candidate")
        )
        mem_c, val_c, _, hist_c_ok = evaluator.evaluate_memory(
            t_val, p_cand, hist_val, p_args, left=False, exp_moments=m_tup
        )
        pub_a = evaluator.state_adapter.unpack_args(p_args)
        n_ret = jnp.asarray(problem.neutral_functional(t_val, mem_c, pub_a))
        n_end = (
            jnp.zeros_like(candidate)
            if endpoint_fn is None
            else jnp.asarray(endpoint_fn(t_val, candidate, mem_c, pub_a))
        )
        res_val = val_c.apply(candidate - n_ret - n_end - z_val)
        return jnp.where(hist_c_ok, res_val, jnp.asarray(jnp.nan, dtype=res_val.dtype))

    root_res = implicit_root_result(
        NonlinearSystemProblem(residual),
        guess,
        method=problem.recovery_solver,
        termination=problem.recovery_termination,
        args=(time, z_pub, computed_history, packed_args, exp_moments),
    )
    y_pub = jnp.asarray(root_res.state)
    ok = root_res.successful & jnp.all(jnp.isfinite(y_pub))
    packed_y = jnp.asarray(
        evaluator.state_adapter.pack_state(y_pub, owner="Recovered neutral state")
    )
    mem_final, val_final, _, hist_final_ok = evaluator.evaluate_memory(
        time, packed_y, computed_history, packed_args, left=False, exp_moments=exp_moments
    )
    return packed_y, mem_final, val_final, ok, hist_hint_ok & hist_final_ok


@final
class _NeutralVectorField(StrictModule):
    """Transformed-state ODE vector field for arbitrary-order NeutralDelayProblem."""

    problem: NeutralDelayProblem
    evaluator: _DelayEvaluator
    history: _ComputedDelayHistory
    y_hint: Array
    exp_moments: tuple[Array, ...] = ()

    def evaluate_sided(
        self, t: Array, z: PyTree[Any], args: Any, /, *, right: Array
    ) -> Array:
        del right
        packed_y, memory, validation, _, hist_ok = _recover_neutral_state(
            self.problem,
            self.evaluator,
            t,
            jnp.asarray(z),
            self.y_hint,
            self.history,
            args,
            exp_moments=self.exp_moments,
        )
        return _evaluate_drift_with_memory(
            self.problem.drift,
            self.evaluator,
            t,
            packed_y,
            memory,
            validation,
            args,
            history_valid=hist_ok,
        )

    def __call__(self, t: Array, z: PyTree[Any], args: Any) -> Array:
        return self.evaluate_sided(t, z, args, right=jnp.asarray(True, dtype=jnp.bool_))


def _fit_neutral_physical_dense(
    problem: NeutralDelayProblem,
    evaluator: _DelayEvaluator,
    t0: Array,
    t1: Array,
    y0: Array,
    z_interp: AbstractLocalInterpolation,
    history: _ComputedDelayHistory,
    packed_args: Any,
    high_order: bool,
    exp_moments: tuple[Array, ...],
    /,
) -> tuple[Array, Any, Array, Array]:
    """Recover physical endpoint ``y1`` and build physical local dense payload."""
    z1 = jnp.asarray(z_interp.evaluate(t1))
    y1, _, _, ok1, hist_ok = _recover_neutral_state(
        problem, evaluator, t1, z1, y0, history, packed_args, exp_moments=exp_moments
    )
    if not high_order:
        return y1, (y0, y1), ok1, hist_ok

    dt = t1 - t0
    node_values: list[Array] = [y0]
    all_ok = ok1
    all_hist_ok = hist_ok
    for theta in _NEUTRAL_POLY_NODES[1:-1]:
        t_node = t0 + jnp.asarray(theta, dtype=t0.dtype) * dt
        z_node = jnp.asarray(z_interp.evaluate(t_node))
        y_node, _, _, ok_node, hist_node = _recover_neutral_state(
            problem,
            evaluator,
            t_node,
            z_node,
            y0,
            history,
            packed_args,
            exp_moments=exp_moments,
        )
        node_values.append(y_node)
        all_ok = all_ok & ok_node
        all_hist_ok = all_hist_ok & hist_node
    node_values.append(y1)
    diffs = jnp.stack(node_values[1:], axis=0) - y0
    vinv_sub = jnp.asarray(_NEUTRAL_POLY_VINV[1:, 1:], dtype=diffs.real.dtype).astype(
        diffs.dtype
    )
    high = (vinv_sub @ diffs.reshape((4, -1))).reshape((4,) + y0.shape)
    c4 = (y1 - y0) - high[0] - high[1] - high[2]
    coeffs = jnp.concatenate([y0[None, ...], high[:3], c4[None, ...]], axis=0)
    return y1, coeffs, all_ok, all_hist_ok


# ---------------------------------------------------------------------------
# Stochastic delay diffusion helpers
# ---------------------------------------------------------------------------


def _combined_delay_diffusion_matrix(
    terms: tuple[DelayWienerTerm, ...],
    evaluator: _DelayEvaluator,
    time: Array,
    packed_state: Array,
    memory: DelayValues,
    validation: _DelayValidation,
    packed_args: Any,
    path_sign: Array,
    noise_shape: tuple[int, ...],
    /,
    *,
    history_valid: Array | None = None,
) -> Array:
    pub_state = jnp.asarray(evaluator.state_adapter.unpack_state(packed_state))
    pub_args = evaluator.state_adapter.unpack_args(packed_args)
    columns: list[Array] = []
    for term in terms:
        value = jnp.asarray(term.coefficient(time, pub_state, memory, pub_args))
        expected = evaluator.tangent_shape + term.noise_shape
        if tuple(value.shape) != expected:
            raise ValueError(
                f"DelayWienerTerm {term.name!r} changed its declared coefficient "
                f"shape; expected tangent-plus-noise {expected}, got {value.shape}."
            )
        columns.append(value.reshape(evaluator.tangent_shape + (term.noise_size,)))
    coeff_flat = validation.apply(
        path_sign.astype(columns[0].real.dtype).astype(columns[0].dtype)
        * jnp.concatenate(columns, axis=-1)
    )
    geom = evaluator.geometry
    if geom is not None:
        invalid = jax.vmap(
            lambda col: _invalid_geometry_tangent(
                geom, pub_state, col, evaluator.tangent_shape
            ),
            in_axes=-1,
        )(coeff_flat)
        coeff_flat = eqx.error_if(
            coeff_flat,
            jnp.any(invalid),
            "Geometric delay diffusion must be tangent-compatible with state_geometry.",
        )
    packed = jnp.asarray(
        evaluator.state_adapter.pack_diffusion(
            coeff_flat, (coeff_flat.shape[-1],), output_shape=evaluator.tangent_shape
        )
    )
    if history_valid is not None:
        packed = jnp.where(
            history_valid, packed, jnp.asarray(jnp.nan, dtype=packed.dtype)
        )
    return packed.reshape(evaluator.backend_tangent_shape + noise_shape)


def _contract_delay_diffusion(coeff: Array, increment: Array, /) -> Array:
    if increment.ndim == 0:
        return coeff * increment.astype(coeff.real.dtype).astype(coeff.dtype)
    n = increment.ndim
    inc = increment.astype(coeff.real.dtype).astype(coeff.dtype)
    return jnp.tensordot(coeff, inc, axes=(tuple(range(-n, 0)), tuple(range(n))))


@final
class _DelayDiffusionApply(StrictModule):
    """Native ``diffusion_apply(t, y, args, dW)`` for stochastic delay problems."""

    terms: tuple[DelayWienerTerm, ...]
    evaluator: _DelayEvaluator
    history: _ComputedDelayHistory
    path_sign: Array
    noise_shape: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, t: Array, y: PyTree[Any], args: Any, dW: Array) -> Array:
        state = jnp.asarray(y)
        memory, validation, _, hist_ok = self.evaluator.evaluate_memory(
            t, state, self.history, args, left=False
        )
        coeff = _combined_delay_diffusion_matrix(
            self.terms,
            self.evaluator,
            t,
            state,
            memory,
            validation,
            args,
            self.path_sign,
            self.noise_shape,
            history_valid=hist_ok,
        )
        return _contract_delay_diffusion(coeff, dW)


@final
class _FrozenMemoryDiffusionCallback(StrictModule):
    """Path-consistent diffusion callback for Stratonovich delay local interpolation."""

    terms: tuple[DelayWienerTerm, ...]
    evaluator: _DelayEvaluator
    packed_args: Any
    path_sign: Array
    noise_shape: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, t: Array, state: Array, memory: Any) -> Array:
        empty_val = _DelayValidation(jnp.empty((0,), dtype=jnp.bool_), ())
        return _combined_delay_diffusion_matrix(
            self.terms,
            self.evaluator,
            t,
            state,
            memory,
            empty_val,
            self.packed_args,
            self.path_sign,
            self.noise_shape,
        )


# ---------------------------------------------------------------------------
# Unified Native Delay Step Loop (shared by whole, segmented & jump engines)
# ---------------------------------------------------------------------------


@final
class _JumpScheduleSpec(StrictModule):
    """Optional on-device finite-activity jump schedule wired into the delay loop."""

    times: Array
    channels: Array
    marks: Array
    valid: Array
    count: Array
    jump_map: Callable[[Array, Array, DelayValues, Array, Array, Any], ArrayLike]


@final
class _DelayLoopState(StrictModule):
    """Checkpointed numerical state carried across every delay integration step."""

    t_prev: Array
    t_next: Array
    y: Array
    z: Array | None
    exp_moments: tuple[Array, ...]
    solver_state: Any
    controller_state: Any
    history: _DelayHistoryBuffer
    dynamic_discontinuities: DynamicDiscontinuityState | None
    target_discontinuity: Array
    made_jump: Array
    status: Array
    done: Array
    num_steps: Array
    num_accepted: Array
    num_rejected: Array
    num_nl: Array
    num_lin: Array
    num_events: Array
    save_index: Array
    last_event_time: Array
    event_mask: Any
    event_terminal: Array
    event_cap_exceeded: Array
    jump_index: Array
    trunc_valid: Array
    history_violation: Array


@final
class _DelayLoopBuffers(StrictModule):
    """Write-once output buffers excluded from online binomial checkpoint slots."""

    save_ts_out: Array
    save_ys: Array
    jump_pre_states: Array | None = None
    jump_post_states: Array | None = None
    dense_archive: DenseDelayHistory | None = None


@final
class _DelayLoopConfig(StrictModule):
    """Static and invariant configuration shared across all iterations of one solve."""

    problem: _DelayProblem
    evaluator: _DelayEvaluator
    solver: AbstractTemporalSolver
    controller: AbstractDifferentialStepController
    controller_mode: str = eqx.field(static=True)
    dt_fixed: Array | None
    t0: Array
    t1: Array
    save_ts: Array
    packed_args: Any
    maximum_step: Array
    discontinuity_schedule: DiscontinuitySchedule
    dynamic_tracker: StateDependentDiscontinuityTracker | None
    event: DifferentialEvent | None
    brownian: VirtualBrownianTree | None
    path_sign: Array | None
    stochastic_mode: StochasticDelayInterpolationMode | None = eqx.field(static=True)
    neutral_high_order: bool = eqx.field(static=True)
    lift_exponential: bool = eqx.field(static=True)
    decision_dtype: np.dtype[Any] = eqx.field(static=True)
    jump_spec: _JumpScheduleSpec | None = None


def _extract_y_dense_info(solver: AbstractTemporalSolver, dense_info: Any, /) -> Any:
    cls = solver.interpolation_cls
    if cls is LocalLinearInterpolation:
        y0_t, y1_t = dense_info
        return (y0_t[0], y1_t[0])
    if cls is ThirdOrderHermiteInterpolation:
        y0_t, y1_t, k0_t, k1_t = dense_info
        return (y0_t[0], y1_t[0], k0_t[0], k1_t[0])
    if cls is PolynomialRKInterpolation:
        if isinstance(dense_info, _PolynomialRKStepData):
            return _PolynomialRKStepData(
                y0=dense_info.y0[0], y1=dense_info.y1[0], terms=dense_info.terms[0]
            )
        return dense_info[0]
    raise TypeError(
        f"Exponential lifting is not supported with interpolation {cls.__name__}."
    )


def _config_history_cls(
    problem: _DelayProblem,
    solver: AbstractTemporalSolver,
    stochastic_mode: StochasticDelayInterpolationMode | None,
    neutral_high_order: bool,
    /,
) -> type[AbstractLocalInterpolation]:
    if stochastic_mode is not None:
        return StochasticDelayLocalInterpolation
    if isinstance(problem, NeutralDelayProblem):
        return (
            PolynomialRKInterpolation if neutral_high_order else LocalLinearInterpolation
        )
    return solver.interpolation_cls


def _config_history_spec(
    problem: _DelayProblem,
    evaluator: _DelayEvaluator,
    solver: AbstractTemporalSolver,
    y0_packed: Array,
    packed_args: Any,
    stochastic_mode: StochasticDelayInterpolationMode | None,
    neutral_high_order: bool,
    /,
) -> Any:
    if stochastic_mode is not None:
        if not isinstance(problem, DelayDifferentialProblem):
            raise RuntimeError("Stochastic delay requires DelayDifferentialProblem.")
        mem0, _, _, _ = evaluator.evaluate_memory(
            problem.t0, y0_packed, EmptyDelayHistory(y0_packed), packed_args, left=False
        )
        return StochasticDelayLocalData(
            y0=jnp.zeros_like(y0_packed),
            y1=jnp.zeros_like(y0_packed),
            drift=jnp.zeros(evaluator.backend_tangent_shape, dtype=y0_packed.dtype),
            diffusion_at_t0=jnp.zeros(
                evaluator.backend_tangent_shape + problem.noise_shape,
                dtype=y0_packed.dtype,
            ),
            midpoint_state=None,
            step_aux=jax.tree.map(jnp.zeros_like, mem0),
        )
    if isinstance(problem, NeutralDelayProblem):
        if neutral_high_order:
            return jax.ShapeDtypeStruct((5,) + y0_packed.shape, y0_packed.dtype)
        s = jax.ShapeDtypeStruct(y0_packed.shape, y0_packed.dtype)
        return (s, s)
    return solver.dense_info_spec(y0_packed)


def _zero_width_jump_dense_info(config: _DelayLoopConfig, y_post: Array, /) -> Any:
    """Construct a constant local dense payload at ``y_post`` for a zero-width jump knot."""
    cls = _config_history_cls(
        config.problem, config.solver, config.stochastic_mode, config.neutral_high_order
    )
    if cls is LocalLinearInterpolation:
        return (y_post, y_post)
    if cls is ThirdOrderHermiteInterpolation:
        zeros = jnp.zeros_like(y_post)
        return (y_post, y_post, zeros, zeros)
    if cls is PolynomialRKInterpolation:
        spec = _config_history_spec(
            config.problem,
            config.evaluator,
            config.solver,
            y_post,
            config.packed_args,
            config.stochastic_mode,
            config.neutral_high_order,
        )
        if isinstance(spec, _PolynomialRKStepData):
            terms = jnp.zeros(spec.terms.shape, dtype=spec.terms.dtype)
            return _PolynomialRKStepData(y0=y_post, y1=y_post, terms=terms)
        zeros = jnp.zeros((spec.shape[0] - 1,) + y_post.shape, dtype=y_post.dtype)
        return jnp.concatenate((y_post[None, ...], zeros), axis=0)
    if cls is GeometricLocalInterpolation:
        geom = config.evaluator.geometry
        if geom is None:
            raise RuntimeError("GeometricLocalInterpolation requires state_geometry.")
        tangent_zero = jnp.asarray(geom.project_tangent(y_post, jnp.zeros_like(y_post)))
        local_zero = jnp.asarray(
            geom.retraction_inverse_jvp(y_post, y_post, tangent_zero)
        )
        return GeometricDensePayload(
            y0=y_post, y1=y_post, local_increment=local_zero, geometry=geom
        )
    if cls is StochasticDelayLocalInterpolation:
        prob = config.problem
        if not isinstance(prob, DelayDifferentialProblem):
            raise RuntimeError("Stochastic jump requires DelayDifferentialProblem.")
        mem0, _, _, _ = config.evaluator.evaluate_memory(
            config.t0, y_post, EmptyDelayHistory(y_post), config.packed_args, left=False
        )
        return StochasticDelayLocalData(
            y0=y_post,
            y1=y_post,
            drift=jnp.zeros(config.evaluator.backend_tangent_shape, dtype=y_post.dtype),
            diffusion_at_t0=jnp.zeros(
                config.evaluator.backend_tangent_shape + prob.noise_shape,
                dtype=y_post.dtype,
            ),
            step_aux=mem0,
        )
    raise TypeError(f"Unsupported delay history interpolation class {cls.__name__}.")


def _cap_proposed_end(
    config: _DelayLoopConfig,
    t_curr: Array,
    proposed_end: Array,
    dyn_state: DynamicDiscontinuityState | None,
    target_disc: Array,
    jump_index: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Cap ``proposed_end`` by causal bound, discontinuities, and scheduled jumps."""
    clock_dtype = t_curr.dtype
    capped = jnp.minimum(
        proposed_end,
        jnp.minimum(t_curr + config.maximum_step.astype(clock_dtype), config.t1),
    )
    static_next = config.discontinuity_schedule.next_after(t_curr)
    capped = jnp.minimum(capped, static_next)
    if config.dynamic_tracker is not None and dyn_state is not None:
        capped = config.dynamic_tracker.cap_next(dyn_state, t_curr, capped)
    capped = jnp.minimum(capped, target_disc)

    hit_jump_event = jnp.asarray(False, dtype=jnp.bool_)
    if config.jump_spec is not None:
        spec = config.jump_spec
        has_jump = jump_index < spec.count
        safe_idx = jnp.minimum(jump_index, jnp.int32(max(spec.times.shape[0] - 1, 0)))
        next_jump_t = jnp.where(
            has_jump,
            spec.times[safe_idx].astype(clock_dtype),
            jnp.asarray(jnp.inf, dtype=clock_dtype),
        )
        capped = jnp.minimum(capped, next_jump_t)
        hit_jump_event = has_jump & (capped == next_jump_t)

    tol_k = (
        jnp.asarray(100.0, dtype=clock_dtype)
        * jnp.finfo(clock_dtype).eps
        * jnp.maximum(jnp.asarray(1.0, dtype=clock_dtype), jnp.abs(capped))
    )
    hit_static = jnp.isfinite(static_next) & (jnp.abs(capped - static_next) <= tol_k)
    hit_target = jnp.isfinite(target_disc) & (jnp.abs(capped - target_disc) <= tol_k)
    return capped, hit_static | hit_target | hit_jump_event, hit_jump_event


def _build_step_context(
    config: _DelayLoopConfig,
    history: _DelayHistoryBuffer,
    y_hint: Array,
    exp_moments: tuple[Array, ...],
    /,
) -> tuple[TemporalStepContext, Callable[[Array, PyTree[Array], Any], Any]]:
    problem = config.problem
    if isinstance(problem, NeutralDelayProblem):
        vf_n = _NeutralVectorField(
            problem, config.evaluator, history, y_hint, exp_moments
        )
        return TemporalStepContext(drift=vf_n), vf_n
    if config.lift_exponential:
        vf_l = _LiftedExponentialVectorField(problem.drift, config.evaluator, history)
        return TemporalStepContext(drift=vf_l), vf_l
    vf_r = _RetardedVectorField(
        problem.drift,
        config.evaluator,
        history,
        exp_moments,
        sided_sensitive=(problem.neutral or config.jump_spec is not None),
    )
    if config.brownian is None or config.path_sign is None:
        if isinstance(config.solver, SRKMK):
            zero_diff_tshape = config.evaluator.backend_tangent_shape

            def _zero_diff(t: Array, y: PyTree[Any], args: Any, dW: Array) -> Array:
                del t, args, dW
                return jnp.zeros(zero_diff_tshape, dtype=jnp.asarray(y).dtype)

            zero_brownian = VirtualBrownianTree(
                t0=config.t0,
                t1=config.t1,
                tol=1e-2,
                shape=(1,),
                key=jax.random.key(0),
                dtype=jnp.float64,
            )
            return (
                TemporalStepContext(
                    drift=vf_r,
                    diffusion_apply=_zero_diff,
                    brownian=zero_brownian,
                    path_sign=jnp.asarray(0.0, dtype=config.t0.dtype),
                ),
                vf_r,
            )
        return TemporalStepContext(drift=vf_r), vf_r
    diff_apply = _DelayDiffusionApply(
        problem.wiener_terms,
        config.evaluator,
        history,
        config.path_sign,
        problem.noise_shape,
    )
    return (
        TemporalStepContext(
            drift=vf_r,
            diffusion_apply=diff_apply,
            brownian=config.brownian,
            path_sign=jnp.asarray(1.0, dtype=config.t0.dtype),
        ),
        vf_r,
    )


def _write_delay_saves_while(
    interp: AbstractLocalInterpolation,
    t_next: Array,
    t_seg_end: Array,
    y_end: Array,
    ev_recorded: Array,
    accepted: Array,
    save_ts: Array,
    save_index: Array,
    save_ts_out: Array,
    save_ys: Array,
    jump_at_end: Array,
    y_post_jump: Array,
    /,
) -> tuple[Array, Array, Array]:
    """O(1)-amortized pending-save writer via ``jax.lax.while_loop``."""
    num_saves = save_ts.shape[0]
    limit = jnp.int32(num_saves)
    last_slot = jnp.int32(num_saves - 1)
    one = jnp.int32(1)
    true_b = jnp.asarray(True, dtype=jnp.bool_)

    def _cond(carry: tuple[Array, Array, Array]) -> Array:
        s_idx, _, _ = carry
        safe_idx = jnp.minimum(s_idx, last_slot)
        return accepted & (s_idx < limit) & (save_ts[safe_idx] <= t_seg_end)

    def _body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        s_idx, cur_ts, cur_ys = carry
        safe_idx = jnp.minimum(s_idx, last_slot)
        t_q = save_ts[safe_idx]
        active_slot = accepted & (s_idx < limit) & (t_q <= t_seg_end)
        t_safe = jnp.where(active_slot, t_q, interp.t0)
        at_end = (~ev_recorded) & (t_q == t_next)
        y_val = jnp.where(at_end, y_end, jnp.asarray(interp.evaluate(t_safe)))
        y_val = jnp.where(at_end & jump_at_end, y_post_jump, y_val)
        return (
            s_idx + one,
            write_once(cur_ts, safe_idx, t_q, true_b),
            write_once(cur_ys, safe_idx, y_val, true_b),
        )

    return jax.lax.while_loop(_cond, _body, (save_index, save_ts_out, save_ys))


@eqx.filter_custom_vjp
def _write_delay_saves_vjp(
    vjp_arg: tuple[
        AbstractLocalInterpolation,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ],
    non_diff: tuple[Array, Array, Array, Array],
) -> tuple[Array, Array, Array]:
    interp, t_next, t_seg_end, y_end, y_post_jump, save_ts, save_ts_out, save_ys = vjp_arg
    ev_recorded, accepted, jump_at_end, save_index = non_diff
    return _write_delay_saves_while(
        interp,
        t_next,
        t_seg_end,
        y_end,
        ev_recorded,
        accepted,
        save_ts,
        save_index,
        save_ts_out,
        save_ys,
        jump_at_end,
        y_post_jump,
    )


@_write_delay_saves_vjp.def_fwd
def _write_delay_saves_vjp_fwd(
    perturbed: Any,
    vjp_arg: tuple[
        AbstractLocalInterpolation,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ],
    non_diff: tuple[Array, Array, Array, Array],
) -> tuple[tuple[Array, Array, Array], tuple[Array, Array]]:
    del perturbed
    interp, t_next, t_seg_end, y_end, y_post_jump, save_ts, save_ts_out, save_ys = vjp_arg
    ev_recorded, accepted, jump_at_end, save_index = non_diff
    end_idx, out_ts, out_ys = _write_delay_saves_while(
        interp,
        t_next,
        t_seg_end,
        y_end,
        ev_recorded,
        accepted,
        save_ts,
        save_index,
        save_ts_out,
        save_ys,
        jump_at_end,
        y_post_jump,
    )
    return (end_idx, out_ts, out_ys), (save_index, end_idx)


@_write_delay_saves_vjp.def_bwd
def _write_delay_saves_vjp_bwd(
    residuals: tuple[Array, Array],
    grad_out: tuple[Any, Any, Any],
    perturbed: Any,
    vjp_arg: tuple[
        AbstractLocalInterpolation,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ],
    non_diff: tuple[Array, Array, Array, Array],
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    del perturbed
    start_idx, end_idx = residuals
    _, g_ts_out, g_ys_out = grad_out
    interp, t_next, t_seg_end, y_end, y_post_jump, save_ts, save_ts_out, save_ys = vjp_arg
    ev_recorded, _accepted, jump_at_end, _save_index = non_diff
    g_ts = jnp.zeros_like(save_ts_out) if g_ts_out is None else g_ts_out
    g_ys = jnp.zeros_like(save_ys) if g_ys_out is None else g_ys_out
    diff_in = (interp, t_next, t_seg_end, y_end, y_post_jump, save_ts)
    dyn_in, static_in = eqx.partition(diff_in, eqx.is_inexact_array)
    zero_dyn = jax.tree.map(jnp.zeros_like, dyn_in)
    last_slot = jnp.int32(save_ts.shape[0] - 1)
    one = jnp.int32(1)
    zero_t = jnp.asarray(0.0, dtype=g_ts.dtype)
    zero_y = jnp.zeros_like(y_end)
    true_b = jnp.asarray(True, dtype=jnp.bool_)

    def _cond(carry: tuple[Array, Any, Array, Array]) -> Array:
        idx, _, _, _ = carry
        return idx < end_idx

    def _body(
        carry: tuple[Array, Any, Array, Array],
    ) -> tuple[Array, Any, Array, Array]:
        idx, acc_g, cur_g_ts, cur_g_ys = carry
        safe_idx = jnp.minimum(idx, last_slot)
        active_slot = idx < end_idx
        ct_t = cur_g_ts[safe_idx]
        ct_y = cur_g_ys[safe_idx]

        def _slot_fn(d_in: Any) -> tuple[Array, Array]:
            i_obj, tn, _tse, ye, ypj, sts = eqx.combine(d_in, static_in)
            t_q = sts[safe_idx]
            t_safe = jnp.where(active_slot, t_q, i_obj.t0)
            at_end = (~ev_recorded) & (t_q == tn)
            y_val = jnp.where(at_end, ye, jnp.asarray(i_obj.evaluate(t_safe)))
            y_val = jnp.where(at_end & jump_at_end, ypj, y_val)
            return t_q, y_val

        _, pb = jax.vjp(_slot_fn, dyn_in)
        (slot_g,) = pb((ct_t, ct_y))
        next_acc = jax.tree.map(jnp.add, acc_g, slot_g)
        next_g_ts = write_once(cur_g_ts, safe_idx, zero_t, true_b)
        next_g_ys = write_once(cur_g_ys, safe_idx, zero_y, true_b)
        return idx + one, next_acc, next_g_ts, next_g_ys

    _, final_g, rem_g_ts, rem_g_ys = jax.lax.while_loop(
        _cond, _body, (start_idx, zero_dyn, g_ts, g_ys)
    )
    full_g = eqx.combine(final_g, jax.tree.map(lambda _: None, static_in))
    return (
        full_g[0],
        full_g[1],
        full_g[2],
        full_g[3],
        full_g[4],
        full_g[5],
        rem_g_ts,
        rem_g_ys,
    )


def _write_delay_saves_masked(
    interp: AbstractLocalInterpolation,
    t_next: Array,
    t_seg_end: Array,
    y_end: Array,
    ev_recorded: Array,
    accepted: Array,
    save_ts: Array,
    save_index: Array,
    save_ts_out: Array,
    save_ys: Array,
    jump_at_end: Array,
    y_post_jump: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Single-mask vectorized save writer supporting JVP, VJP, and higher-order AD."""
    num_saves = save_ts.shape[0]
    safe_idx = jnp.minimum(save_index, jnp.int32(num_saves - 1))
    has_pending = (
        accepted & (save_index < jnp.int32(num_saves)) & (save_ts[safe_idx] <= t_seg_end)
    )

    def _write_batch(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        s_idx, cur_ts, cur_ys = carry
        slots = jnp.arange(num_saves, dtype=jnp.int32)
        mask = accepted & (slots >= s_idx) & (save_ts <= t_seg_end)
        t_safe = jnp.where(mask, save_ts, interp.t0)
        eval_ys = jax.vmap(lambda tq: jnp.asarray(interp.evaluate(tq)))(t_safe)
        at_end = (~ev_recorded) & (save_ts == t_next)
        at_end_b = at_end.reshape((num_saves,) + (1,) * y_end.ndim)
        y_vals = jnp.where(at_end_b, y_end[None, ...], eval_ys)
        y_vals = jnp.where(at_end_b & jump_at_end, y_post_jump[None, ...], y_vals)
        mask_b = mask.reshape((num_saves,) + (1,) * y_end.ndim)
        next_ts = jnp.where(mask, save_ts, cur_ts)
        next_ys = jnp.where(mask_b, y_vals, cur_ys)
        next_idx = s_idx + jnp.sum(mask, dtype=jnp.int32)
        return next_idx, next_ts, next_ys

    return jax.lax.cond(
        has_pending, _write_batch, lambda c: c, (save_index, save_ts_out, save_ys)
    )


def _write_delay_saves(
    interp: AbstractLocalInterpolation,
    t_next: Array,
    t_seg_end: Array,
    y_end: Array,
    ev_recorded: Array,
    accepted: Array,
    save_ts: Array,
    save_index: Array,
    save_ts_out: Array,
    save_ys: Array,
    /,
    *,
    jump_at_end: Array,
    y_post_jump: Array,
    save_writer: _SaveWriterMode = "custom_vjp",
) -> tuple[Array, Array, Array]:
    """Write pending ``save_ts`` up to ``t_seg_end`` (right-continuous at jumps)."""
    match save_writer:
        case "while":
            return _write_delay_saves_while(
                interp,
                t_next,
                t_seg_end,
                y_end,
                ev_recorded,
                accepted,
                save_ts,
                save_index,
                save_ts_out,
                save_ys,
                jump_at_end,
                y_post_jump,
            )
        case "custom_vjp":
            return _write_delay_saves_vjp(
                (
                    interp,
                    t_next,
                    t_seg_end,
                    y_end,
                    y_post_jump,
                    save_ts,
                    save_ts_out,
                    save_ys,
                ),
                (ev_recorded, accepted, jump_at_end, save_index),
            )
        case "masked":
            return _write_delay_saves_masked(
                interp,
                t_next,
                t_seg_end,
                y_end,
                ev_recorded,
                accepted,
                save_ts,
                save_index,
                save_ts_out,
                save_ys,
                jump_at_end,
                y_post_jump,
            )
        case unreachable:
            assert_never(unreachable)


def _append_delay_history(
    history: _DelayHistoryBuffer,
    t_prev: Array,
    t_next: Array,
    dense_info: Any,
    should_append: Array,
    /,
    *,
    committed_end: Array | None = None,
) -> tuple[_DelayHistoryBuffer, Array]:
    """Append one accepted step without triggering ``eqx.error_if`` on overflow."""
    if isinstance(history, RollingDelayHistory):

        def _do_roll(h: RollingDelayHistory) -> tuple[RollingDelayHistory, Array]:
            updated = h.append(t_prev, t_next, dense_info, committed_end=committed_end)
            return updated, updated.overflowed

        return _filter_cond(
            should_append,
            _do_roll,
            lambda h: (h, jnp.asarray(False, dtype=jnp.bool_)),
            history,
        )
    has_room = history.size < jnp.int32(history.capacity)
    overflow = should_append & (~has_room)
    updated = history._append_conditional(
        t_prev, t_next, dense_info, should_append & has_room
    )
    return updated, overflow


def _build_local_interp_for_step(
    config: _DelayLoopConfig,
    history: _DelayHistoryBuffer,
    t_prev: Array,
    t_next: Array,
    y_prev: Array,
    y_next: Array,
    raw_dense_info: Any,
    /,
) -> tuple[Any, AbstractLocalInterpolation, Array]:
    if config.stochastic_mode is not None:
        problem = config.problem
        if not isinstance(problem, DelayDifferentialProblem) or config.path_sign is None:
            raise RuntimeError(
                "Stochastic delay requires DelayDifferentialProblem and path_sign."
            )
        mem0, val0, _, hist_ok = config.evaluator.evaluate_memory(
            t_prev, y_prev, history, config.packed_args, left=False
        )
        drift0 = _evaluate_drift_with_memory(
            problem.drift,
            config.evaluator,
            t_prev,
            y_prev,
            mem0,
            val0,
            config.packed_args,
            history_valid=hist_ok,
        )
        diff0 = _combined_delay_diffusion_matrix(
            problem.wiener_terms,
            config.evaluator,
            t_prev,
            y_prev,
            mem0,
            val0,
            config.packed_args,
            config.path_sign,
            problem.noise_shape,
            history_valid=hist_ok,
        )
        payload = StochasticDelayLocalData(
            y0=y_prev, y1=y_next, drift=drift0, diffusion_at_t0=diff0, step_aux=mem0
        )
        interp = StochasticDelayLocalInterpolation.from_local_data_with_context(
            t_prev, t_next, payload, history.interpolation_context
        )
        return payload, interp, hist_ok
    dense_data = (
        _extract_y_dense_info(config.solver, raw_dense_info)
        if config.lift_exponential
        else raw_dense_info
    )
    return (
        dense_data,
        config.solver.interpolation_cls.from_local_data(t_prev, t_next, dense_data),
        jnp.asarray(True, dtype=jnp.bool_),
    )


@final
class _CandidateStep(StrictModule):
    y_next: Array
    z_next: Array | None
    exp_moments: tuple[Array, ...]
    y_error: Any
    solver_state: Any
    phys_interp: AbstractLocalInterpolation
    phys_dense: Any
    status: Array
    nl_iters: Array
    lin_iters: Array
    history_valid: Array


@final
class _ControllerDecision(StrictModule):
    keep: Array
    t0_next: Array
    t1_next: Array
    controller_state: Any
    status: Array
    made_jump: Array


@final
class _StepEventOutcome(StrictModule):
    ev_trig: Array
    ev_term: Array
    ev_root_fail: Array
    ev_time: Array
    ev_mask: Any
    ev_post: Array
    disc_restart: Array
    disc_root_t: Array
    dyn_next: DynamicDiscontinuityState | None
    disc_landed_jump: Array
    at_target: Array


def _advance_solver_candidate(
    config: _DelayLoopConfig, state: _DelayLoopState, t_prev: Array, t_next: Array, /
) -> _CandidateStep:
    ctx, _ = _build_step_context(config, state.history, state.y, state.exp_moments)
    r_start = jnp.asarray(True, dtype=jnp.bool_)
    r_end = jnp.asarray(False, dtype=jnp.bool_)
    if isinstance(config.problem, NeutralDelayProblem):
        if state.z is None:
            raise RuntimeError("NeutralDelayProblem requires transformed state z.")
        out = config.solver.step(
            ctx,
            t_prev,
            t_next,
            state.z,
            config.packed_args,
            state.solver_state,
            state.made_jump,
            right_at_start=r_start,
            right_at_end=r_end,
            dense=True,
        )
        z_next = jnp.asarray(out.y1)
        z_interp = config.solver.interpolation_cls.from_local_data(
            t_prev, t_next, out.dense_info
        )
        y_next, phys_dense, rec_ok, hist_ok = _fit_neutral_physical_dense(
            config.problem,
            config.evaluator,
            t_prev,
            t_next,
            state.y,
            z_interp,
            state.history,
            config.packed_args,
            config.neutral_high_order,
            state.exp_moments,
        )
        phys_cls = (
            PolynomialRKInterpolation
            if config.neutral_high_order
            else LocalLinearInterpolation
        )
        step_status = jnp.where(
            rec_ok,
            out.status,
            temporal_status_array(TemporalStatus.NONLINEAR_SOLVE_FAILED),
        )
        return _CandidateStep(
            y_next,
            z_next,
            state.exp_moments,
            out.y_error,
            out.solver_state,
            phys_cls.from_local_data(t_prev, t_next, phys_dense),
            phys_dense,
            step_status,
            out.nonlinear_iterations,
            out.linear_iterations,
            hist_ok,
        )

    solver_in: Any = (state.y, state.exp_moments) if config.lift_exponential else state.y
    out = config.solver.step(
        ctx,
        t_prev,
        t_next,
        solver_in,
        config.packed_args,
        state.solver_state,
        state.made_jump,
        right_at_start=r_start,
        right_at_end=r_end,
        dense=True,
    )
    if config.lift_exponential:
        y_next = jnp.asarray(out.y1[0])
        next_moments = tuple(jnp.asarray(m) for m in out.y1[1])
    else:
        y_next = jnp.asarray(out.y1)
        pub_y = jnp.asarray(config.evaluator.state_adapter.unpack_state(state.y))
        next_moments = tuple(
            term.advance(m, pub_y, t_next - t_prev)
            for term, m in zip(
                config.evaluator.exponential_delays, state.exp_moments, strict=True
            )
        )
    phys_dense, phys_interp, hist_ok = _build_local_interp_for_step(
        config, state.history, t_prev, t_next, state.y, y_next, out.dense_info
    )
    return _CandidateStep(
        y_next,
        None,
        next_moments,
        out.y_error,
        out.solver_state,
        phys_interp,
        phys_dense,
        out.status,
        out.nonlinear_iterations,
        out.linear_iterations,
        hist_ok,
    )


def _adapt_delay_controller(
    config: _DelayLoopConfig,
    state: _DelayLoopState,
    t_prev: Array,
    t_next: Array,
    cand: _CandidateStep,
    hit_knot: Array,
    /,
) -> _ControllerDecision:
    clock_dtype = t_prev.dtype
    step_ok = cand.status == jnp.int32(TemporalStatus.SUCCESS)
    nl_failed = (cand.status == jnp.int32(TemporalStatus.NONLINEAR_SOLVE_FAILED)) | (
        cand.status == jnp.int32(TemporalStatus.LINEAR_SOLVE_FAILED)
    )
    if config.controller_mode == "fixed":
        if config.dt_fixed is None:
            raise RuntimeError("Fixed delay mode requires dt_fixed.")
        next_t_prev = jnp.where(step_ok, t_next, t_prev)
        return _ControllerDecision(
            step_ok,
            next_t_prev,
            next_t_prev + config.dt_fixed.astype(clock_dtype),
            state.controller_state,
            cand.status,
            hit_knot,
        )
    y_prev_ctrl: Any = (
        state.z
        if isinstance(config.problem, NeutralDelayProblem)
        else ((state.y, state.exp_moments) if config.lift_exponential else state.y)
    )
    y_next_ctrl: Any = (
        cand.z_next
        if isinstance(config.problem, NeutralDelayProblem)
        else ((cand.y_next, cand.exp_moments) if config.lift_exponential else cand.y_next)
    )
    order = (
        config.solver.capabilities.embedded_order or config.solver.capabilities.order or 1
    )
    adapt = config.controller.adapt_step_size(
        t_prev,
        t_next,
        y_prev_ctrl,
        y_next_ctrl,
        cand.y_error,
        state.controller_state,
        error_order=order,
        t_final=config.t1,
        made_jump=state.made_jump | hit_knot,
        nonlinear_failed=nl_failed,
        decision_dtype=config.decision_dtype,
    )
    return _ControllerDecision(
        adapt.keep_step & step_ok,
        adapt.t0_next.astype(clock_dtype),
        adapt.t1_next.astype(clock_dtype),
        adapt.controller_state,
        jnp.where(step_ok | nl_failed, adapt.status, cand.status),
        adapt.made_jump | hit_knot,
    )


def _resolve_step_events_and_discontinuities(
    config: _DelayLoopConfig,
    state: _DelayLoopState,
    t_prev: Array,
    t_next: Array,
    cand: _CandidateStep,
    keep: Array,
    /,
) -> _StepEventOutcome:
    clock_dtype = t_prev.dtype
    false_b = jnp.asarray(False, dtype=jnp.bool_)
    ev_trig, ev_term, ev_root_fail = false_b, false_b, false_b
    ev_time, ev_post, ev_mask = t_next, cand.y_next, state.event_mask

    if config.event is not None:
        packed_ev = config.evaluator.state_adapter.wrap_event(config.event)
        if packed_ev is not None:
            res = detect_and_resolve_events(
                packed_ev,
                cand.phys_interp,
                t_prev,
                t_next,
                state.y,
                cand.y_next,
                config.packed_args,
                made_jump=state.made_jump,
                last_event_time=state.last_event_time,
            )
            ev_trig = keep & res.triggered
            ev_term = ev_trig & res.terminal
            ev_root_fail = keep & res.root_failed
            ev_time = jnp.where(ev_trig, res.event_time.astype(clock_dtype), t_next)
            ev_post = jnp.asarray(res.post_state)
            ev_mask = tree_where(ev_trig, res.event_mask, state.event_mask)

    tol = (
        jnp.asarray(100.0, dtype=clock_dtype)
        * jnp.finfo(clock_dtype).eps
        * jnp.maximum(jnp.asarray(1.0, dtype=clock_dtype), jnp.abs(t_next))
    )
    at_target = jnp.isfinite(state.target_discontinuity) & (
        jnp.abs(t_next - state.target_discontinuity) <= tol
    )
    dyn_next = state.dynamic_discontinuities
    disc_restart, disc_root_t, disc_landed_jump = false_b, t_next, at_target
    tracker = config.dynamic_tracker

    if tracker is not None and dyn_next is not None:
        pub_args = config.evaluator.state_adapter.unpack_args(config.packed_args)
        sg_interp, sg_args = (
            _stop_grad_arrays(cand.phys_interp),
            _stop_grad_arrays(pub_args),
        )
        sg_t_next = jax.lax.stop_gradient(t_next)
        crossed, r_time, cand_dyn = _filter_cond(
            keep & (~at_target),
            lambda d: _stop_grad_arrays(
                localize_state_dependent_discontinuity(tracker, d, sg_interp, sg_args)
            ),
            lambda d: (false_b, sg_t_next, d),
            _stop_grad_arrays(dyn_next),
        )
        disc_wins = crossed & ((~ev_trig) | (r_time < ev_time))
        strictly_interior = disc_wins & (r_time < t_next - tol)
        disc_restart = strictly_interior
        disc_root_t = jnp.where(strictly_interior, r_time, t_next)
        disc_landed_jump = at_target | (disc_wins & (~strictly_interior))
        dyn_after_root = tree_where(disc_wins, cand_dyn, dyn_next)
        dyn_next, landed_pending = _filter_cond(
            keep & (~disc_restart) & (~ev_trig),
            lambda d: _stop_grad_arrays(tracker.mark_pending_landed(d, sg_t_next)),
            lambda d: (d, false_b),
            _stop_grad_arrays(dyn_after_root),
        )
        disc_landed_jump = disc_landed_jump | landed_pending
        ev_trig = ev_trig & (~disc_restart)
        ev_term = ev_term & (~disc_restart)
        ev_mask = tree_where(disc_restart, state.event_mask, ev_mask)

    return _StepEventOutcome(
        ev_trig,
        ev_term,
        ev_root_fail,
        ev_time,
        ev_mask,
        ev_post,
        disc_restart,
        disc_root_t,
        dyn_next,
        disc_landed_jump,
        at_target,
    )


def _apply_scheduled_jump(
    config: _DelayLoopConfig,
    history: _DelayHistoryBuffer,
    t_jump: Array,
    y_pre: Array,
    jump_index: Array,
    apply_jump: Array,
    buffers: _DelayLoopBuffers,
    /,
) -> tuple[Array, _DelayHistoryBuffer, Array, _DelayLoopBuffers, Array]:
    false_b = jnp.asarray(False, dtype=jnp.bool_)
    spec = config.jump_spec
    if spec is None:
        return y_pre, history, jump_index, buffers, false_b

    def _do_jump(
        inputs: tuple[Array, _DelayHistoryBuffer, Array, _DelayLoopBuffers, Array],
    ) -> tuple[Array, _DelayHistoryBuffer, Array, _DelayLoopBuffers, Array]:
        cur_y, cur_hist, cur_idx, cur_buf, _ = inputs
        safe_idx = jnp.minimum(cur_idx, jnp.int32(max(spec.times.shape[0] - 1, 0)))
        mem, val, _, hist_ok = config.evaluator.evaluate_memory(
            t_jump, cur_y, cur_hist, config.packed_args, left=True
        )
        pub_y = jnp.asarray(config.evaluator.state_adapter.unpack_state(cur_y))
        pub_args = config.evaluator.state_adapter.unpack_args(config.packed_args)
        post_pub = jnp.asarray(
            spec.jump_map(
                t_jump,
                pub_y,
                mem,
                spec.channels[safe_idx],
                spec.marks[safe_idx],
                pub_args,
            )
        )
        if post_pub.shape != config.problem.state_shape:
            raise ValueError("Jump map must preserve the delay state shape.")
        finite_ok = jnp.all(jnp.isfinite(post_pub))
        val_ok = ~jnp.any(val.predicates)
        geom_ok = jnp.asarray(True, dtype=jnp.bool_)
        if config.evaluator.geometry is not None:
            mem_ok = jnp.asarray(
                config.evaluator.geometry.contains(post_pub), dtype=jnp.bool_
            )
            if mem_ok.shape != ():
                raise ValueError(
                    "State geometry contains() must return a scalar boolean."
                )
            geom_ok = mem_ok
        jump_viol = ~(hist_ok & val_ok & finite_ok & geom_ok)
        post_packed = jnp.asarray(
            config.evaluator.state_adapter.pack_state(post_pub, owner="Jump post-state")
        )
        zero_dense = _zero_width_jump_dense_info(config, post_packed)
        true_b = jnp.asarray(True, dtype=jnp.bool_)
        next_hist, _ = _append_delay_history(cur_hist, t_jump, t_jump, zero_dense, true_b)
        next_pre = (
            None
            if cur_buf.jump_pre_states is None
            else write_once(cur_buf.jump_pre_states, safe_idx, pub_y, true_b)
        )
        next_post = (
            None
            if cur_buf.jump_post_states is None
            else write_once(cur_buf.jump_post_states, safe_idx, post_pub, true_b)
        )
        next_buf = eqx.tree_at(
            lambda b: (b.jump_pre_states, b.jump_post_states),
            cur_buf,
            (next_pre, next_post),
            is_leaf=lambda x: x is None,
        )
        return post_packed, next_hist, cur_idx + jnp.int32(1), next_buf, jump_viol

    return _filter_cond(
        apply_jump,
        _do_jump,
        lambda x: x,
        (y_pre, history, jump_index, buffers, false_b),
    )


def _recompute_neutral_reset_z(
    config: _DelayLoopConfig,
    state: _DelayLoopState,
    cand: _CandidateStep,
    t_seg_end: Array,
    y_commit: Array,
    next_hist: _DelayHistoryBuffer,
    reset_happened: Array,
    accepted_ok: Array,
    /,
) -> tuple[Array | None, Array]:
    """Resync transformed state ``z`` after a neutral event reset or jump."""
    true_b = jnp.asarray(True, dtype=jnp.bool_)
    if state.z is None or cand.z_next is None:
        return None, true_b
    if not isinstance(config.problem, NeutralDelayProblem):
        return jnp.where(accepted_ok, cand.z_next, state.z), true_b
    problem = config.problem

    def _compute_z(_: None) -> tuple[Array, Array]:
        return _compute_neutral_transformed_state(
            problem,
            config.evaluator,
            t_seg_end,
            y_commit,
            next_hist,
            config.packed_args,
            cand.exp_moments,
        )

    z_post, z_hist_ok = _filter_cond(
        reset_happened,
        _compute_z,
        lambda _: (cand.z_next, true_b),
        None,
    )
    z_commit = jnp.where(reset_happened, z_post, cand.z_next)
    return jnp.where(accepted_ok, z_commit, state.z), z_hist_ok


def _commit_delay_step_status(
    state_status: Array,
    ctrl_status: Array,
    overflow: Array,
    ev_root_fail: Array,
    ev_cap: Array,
    ctrl_failed: Array,
    ev_term_recorded: Array,
    /,
) -> Array:
    return jnp.where(
        overflow,
        temporal_status_array(TemporalStatus.HISTORY_OVERFLOW),
        jnp.where(
            ev_root_fail,
            temporal_status_array(TemporalStatus.EVENT_ROOT_FAILED),
            jnp.where(
                ev_cap,
                temporal_status_array(TemporalStatus.EVENT_CAPACITY_EXCEEDED),
                jnp.where(
                    ctrl_failed,
                    ctrl_status,
                    jnp.where(
                        ev_term_recorded,
                        temporal_status_array(TemporalStatus.EVENT_OCCURRED),
                        state_status,
                    ),
                ),
            ),
        ),
    )


def _commit_delay_step_state(
    config: _DelayLoopConfig,
    state: _DelayLoopState,
    t_prev: Array,
    t_seg_end: Array,
    cand: _CandidateStep,
    ctrl: _ControllerDecision,
    ev: _StepEventOutcome,
    next_hist: _DelayHistoryBuffer,
    y_after_jump: Array,
    next_jump_idx: Array,
    next_s_idx: Array,
    *,
    active: Array,
    accepted: Array,
    accepted_ok: Array,
    overflow: Array,
    ev_cap: Array,
    ev_rec: Array,
    apply_jump: Array,
    jump_violation: Array,
) -> tuple[_DelayLoopState, Array]:
    ctrl_failed = active & (~ctrl.keep) & (~is_temporal_okay(ctrl.status))
    step_failed = overflow | ev.ev_root_fail | ev_cap | ctrl_failed
    final_status = _commit_delay_step_status(
        state.status,
        ctrl.status,
        overflow,
        ev.ev_root_fail,
        ev_cap,
        ctrl_failed,
        ev_rec & ev.ev_term,
    )
    y_commit = jnp.where(
        ev_rec, ev.ev_post, jnp.where(apply_jump, y_after_jump, cand.y_next)
    )
    next_y = jnp.where(accepted_ok, y_commit, state.y)
    reset_happened = ev_rec | apply_jump
    next_z, z_hist_ok = _recompute_neutral_reset_z(
        config,
        state,
        cand,
        t_seg_end,
        y_commit,
        next_hist,
        reset_happened,
        accepted_ok,
    )
    dt_ev = jnp.maximum(
        ctrl.t1_next - ctrl.t0_next, jnp.asarray(1e-12, dtype=t_prev.dtype)
    )
    next_made_jump = jnp.where(
        accepted_ok,
        ctrl.made_jump | ev.disc_landed_jump | reset_happened,
        jnp.asarray(False, dtype=jnp.bool_),
    )
    hold_ctrl = ev.disc_restart | ev_cap | overflow
    hist_viol = (
        state.history_violation
        | jump_violation
        | (accepted_ok & (~cand.history_valid))
        | (reset_happened & (~z_hist_ok))
    )
    next_state = _DelayLoopState(
        t_prev=jnp.where(accepted_ok, t_seg_end, t_prev),
        t_next=jnp.where(
            ev.disc_restart,
            ev.disc_root_t,
            jnp.where(ev_rec, t_seg_end + dt_ev, ctrl.t1_next),
        ),
        y=next_y,
        z=next_z,
        exp_moments=tuple(
            jnp.where(accepted_ok, nm, om)
            for nm, om in zip(cand.exp_moments, state.exp_moments, strict=True)
        ),
        solver_state=tree_where(accepted_ok, cand.solver_state, state.solver_state),
        controller_state=tree_where(
            hold_ctrl, state.controller_state, ctrl.controller_state
        ),
        history=next_hist,
        dynamic_discontinuities=ev.dyn_next,
        target_discontinuity=jnp.where(
            ev.disc_restart,
            ev.disc_root_t,
            jnp.where(
                accepted_ok & ev.at_target,
                jnp.asarray(jnp.inf, dtype=t_prev.dtype),
                state.target_discontinuity,
            ),
        ),
        made_jump=next_made_jump,
        status=final_status,
        done=state.done
        | (accepted_ok & (t_seg_end >= config.t1) & (~ev_rec))
        | (ev_rec & ev.ev_term)
        | step_failed,
        num_steps=state.num_steps + (active & (~overflow) & (~ev_cap)).astype(jnp.int32),
        num_accepted=state.num_accepted + accepted_ok.astype(jnp.int32),
        num_rejected=state.num_rejected
        + (active & (~accepted) & (~ev.disc_restart) & (~overflow)).astype(jnp.int32),
        num_nl=state.num_nl + jnp.where(active, cand.nl_iters, jnp.int32(0)),
        num_lin=state.num_lin + jnp.where(active, cand.lin_iters, jnp.int32(0)),
        num_events=state.num_events + ev_rec.astype(jnp.int32),
        save_index=next_s_idx,
        last_event_time=jnp.where(ev_rec, ev.ev_time, state.last_event_time),
        event_mask=tree_where(ev_rec, ev.ev_mask, state.event_mask),
        event_terminal=state.event_terminal | (ev_rec & ev.ev_term),
        event_cap_exceeded=state.event_cap_exceeded | ev_cap,
        jump_index=next_jump_idx,
        trunc_valid=state.trunc_valid & tree_allfinite(next_y),
        history_violation=hist_viol,
    )
    return next_state, next_made_jump


def _delay_step_body(
    config: _DelayLoopConfig,
    state: _DelayLoopState,
    buffers: _DelayLoopBuffers,
    active: Array,
    /,
    *,
    save_writer: _SaveWriterMode = "custom_vjp",
    event_limit: Array | None = None,
) -> tuple[_DelayLoopState, _DelayLoopBuffers, Array, Array, Array, Array]:
    t_prev = state.t_prev
    t_next, hit_knot, hit_jump_event = _cap_proposed_end(
        config,
        t_prev,
        state.t_next,
        state.dynamic_discontinuities,
        state.target_discontinuity,
        state.jump_index,
    )
    cand = _advance_solver_candidate(config, state, t_prev, t_next)
    ctrl = _adapt_delay_controller(config, state, t_prev, t_next, cand, hit_knot)
    ev = _resolve_step_events_and_discontinuities(
        config, state, t_prev, t_next, cand, ctrl.keep
    )
    accepted = active & ctrl.keep & (~ev.disc_restart) & (~ev.ev_root_fail)
    max_events = jnp.int32(0 if config.event is None else config.event.maximum_events)
    if event_limit is not None:
        max_events = jnp.minimum(max_events, event_limit)
    ev_cap = (
        accepted
        & ev.ev_trig
        & jnp.asarray(config.event is not None, dtype=jnp.bool_)
        & (state.num_events >= max_events)
    )
    can_commit = accepted & (~ev_cap)
    archive = buffers.dense_archive
    archive_overflow = (
        jnp.asarray(False, dtype=jnp.bool_)
        if archive is None
        else can_commit & (archive.size >= jnp.int32(archive.capacity))
    )
    t_seg_end = jnp.where(ev.ev_trig, ev.ev_time, t_next)
    next_hist, history_overflow = _append_delay_history(
        state.history,
        t_prev,
        t_next,
        cand.phys_dense,
        can_commit & (~archive_overflow),
        committed_end=t_seg_end,
    )
    overflow = history_overflow | archive_overflow
    accepted_ok = can_commit & (~overflow)
    ev_rec = accepted_ok & ev.ev_trig
    apply_jump = accepted_ok & hit_jump_event & (~ev_rec)
    y_after_jump, next_hist, next_jump_idx, next_buf, jump_viol = _apply_scheduled_jump(
        config, next_hist, t_next, cand.y_next, state.jump_index, apply_jump, buffers
    )
    next_s_idx, next_s_ts, next_s_ys = _write_delay_saves(
        cand.phys_interp,
        t_next,
        t_seg_end,
        cand.y_next,
        ev_rec,
        accepted_ok,
        config.save_ts,
        state.save_index,
        next_buf.save_ts_out,
        next_buf.save_ys,
        jump_at_end=apply_jump,
        y_post_jump=y_after_jump,
        save_writer=save_writer,
    )
    next_archive = (
        None
        if archive is None
        else archive._append_conditional(t_prev, t_next, cand.phys_dense, accepted_ok)
    )
    out_buffers = eqx.tree_at(
        lambda b: (b.save_ts_out, b.save_ys, b.dense_archive),
        next_buf,
        (next_s_ts, next_s_ys, next_archive),
        is_leaf=lambda x: x is None,
    )
    next_state, next_made_jump = _commit_delay_step_state(
        config,
        state,
        t_prev,
        t_seg_end,
        cand,
        ctrl,
        ev,
        next_hist,
        y_after_jump,
        next_jump_idx,
        next_s_idx,
        active=active,
        accepted=accepted,
        accepted_ok=accepted_ok,
        overflow=overflow,
        ev_cap=ev_cap,
        ev_rec=ev_rec,
        apply_jump=apply_jump,
        jump_violation=jump_viol,
    )
    return next_state, out_buffers, t_prev, t_next, accepted_ok, next_made_jump


def _replay_step_jump_target(
    config: _DelayLoopConfig,
    jump_index: Array,
    t1_k: Array,
    active_k: Array,
    /,
) -> tuple[Array, Array]:
    """Identify whether replay step ``t1_k`` lands on the next scheduled jump."""
    false_b = jnp.asarray(False, dtype=jnp.bool_)
    spec = config.jump_spec
    if spec is None:
        return t1_k, false_b
    clock_dtype = t1_k.dtype
    has_jump = active_k & (jump_index < spec.count)
    safe_idx = jnp.minimum(jump_index, jnp.int32(max(spec.times.shape[0] - 1, 0)))
    next_jump_t = jnp.where(
        has_jump,
        spec.times[safe_idx].astype(clock_dtype),
        jnp.asarray(jnp.inf, dtype=clock_dtype),
    )
    hit_jump = has_jump & (t1_k == next_jump_t)
    return jnp.where(hit_jump, next_jump_t, t1_k), hit_jump


def _resolve_replay_events(
    config: _DelayLoopConfig,
    state: _DelayLoopState,
    step_t0: Array,
    step_t1: Array,
    cand: _CandidateStep,
    active_k: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Any]:
    false_b = jnp.asarray(False, dtype=jnp.bool_)
    ev_trig, ev_term, ev_root_fail = false_b, false_b, false_b
    ev_time, ev_post, ev_mask = step_t1, cand.y_next, state.event_mask
    if config.event is not None:
        packed_ev = config.evaluator.state_adapter.wrap_event(config.event)
        if packed_ev is not None:
            res = detect_and_resolve_events(
                packed_ev,
                cand.phys_interp,
                step_t0,
                step_t1,
                state.y,
                cand.y_next,
                config.packed_args,
                made_jump=state.made_jump,
                last_event_time=state.last_event_time,
            )
            ev_trig = active_k & res.triggered
            ev_term = ev_trig & res.terminal
            ev_root_fail = active_k & res.root_failed
            ev_time = jnp.where(ev_trig, res.event_time.astype(step_t0.dtype), step_t1)
            ev_post = jnp.asarray(res.post_state)
            ev_mask = tree_where(ev_trig, res.event_mask, state.event_mask)
    return ev_trig, ev_term, ev_root_fail, ev_time, ev_post, ev_mask


def _commit_delay_replay_state(
    config: _DelayLoopConfig,
    state: _DelayLoopState,
    cand: _CandidateStep,
    t_seg_end: Array,
    next_hist: _DelayHistoryBuffer,
    y_after_jump: Array,
    next_jump_idx: Array,
    next_s_idx: Array,
    jump_k: Array,
    *,
    accepted_ok: Array,
    overflow: Array,
    ev_cap: Array,
    ev_rec: Array,
    ev_term: Array,
    ev_root_fail: Array,
    ev_time: Array,
    ev_post: Array,
    ev_mask: Any,
    apply_jump: Array,
    jump_viol: Array,
) -> _DelayLoopState:
    y_commit = jnp.where(
        ev_rec, ev_post, jnp.where(apply_jump, y_after_jump, cand.y_next)
    )
    reset_happened = ev_rec | apply_jump
    next_z, z_hist_ok = _recompute_neutral_reset_z(
        config,
        state,
        cand,
        t_seg_end,
        y_commit,
        next_hist,
        reset_happened,
        accepted_ok,
    )
    replay_status = _commit_delay_step_status(
        jnp.where(accepted_ok, cand.status, state.status),
        cand.status,
        overflow,
        ev_root_fail,
        ev_cap,
        jnp.asarray(False, dtype=jnp.bool_),
        ev_rec & ev_term,
    )
    hist_viol = (
        state.history_violation
        | jump_viol
        | (accepted_ok & (~cand.history_valid))
        | (reset_happened & (~z_hist_ok))
    )
    return eqx.tree_at(
        lambda s: (
            s.t_prev,
            s.t_next,
            s.y,
            s.z,
            s.exp_moments,
            s.solver_state,
            s.history,
            s.made_jump,
            s.status,
            s.done,
            s.num_steps,
            s.num_accepted,
            s.num_nl,
            s.num_lin,
            s.num_events,
            s.save_index,
            s.last_event_time,
            s.event_mask,
            s.event_terminal,
            s.event_cap_exceeded,
            s.jump_index,
            s.history_violation,
        ),
        state,
        (
            jnp.where(accepted_ok, t_seg_end, state.t_prev),
            jnp.where(accepted_ok, t_seg_end, state.t_next),
            jnp.where(accepted_ok, y_commit, state.y),
            next_z,
            tuple(
                jnp.where(accepted_ok, nm, om)
                for nm, om in zip(cand.exp_moments, state.exp_moments, strict=True)
            ),
            tree_where(accepted_ok, cand.solver_state, state.solver_state),
            next_hist,
            jnp.where(accepted_ok, jump_k | reset_happened, state.made_jump),
            replay_status,
            state.done | (ev_rec & ev_term) | overflow | ev_root_fail | ev_cap,
            state.num_steps + accepted_ok.astype(jnp.int32),
            state.num_accepted + accepted_ok.astype(jnp.int32),
            state.num_nl + jnp.where(accepted_ok, cand.nl_iters, jnp.int32(0)),
            state.num_lin + jnp.where(accepted_ok, cand.lin_iters, jnp.int32(0)),
            state.num_events + ev_rec.astype(jnp.int32),
            next_s_idx,
            jnp.where(ev_rec, ev_time, state.last_event_time),
            tree_where(ev_rec, ev_mask, state.event_mask),
            state.event_terminal | (ev_rec & ev_term),
            state.event_cap_exceeded | ev_cap,
            next_jump_idx,
            hist_viol,
        ),
        is_leaf=lambda x: x is None,
    )


def _delay_replay_step(
    config: _DelayLoopConfig,
    carry: tuple[_DelayLoopState, _DelayLoopBuffers],
    t0_k: Array,
    t1_k: Array,
    active_k: Array,
    jump_k: Array,
    /,
) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
    state, buffers = carry
    step_t0 = jnp.where(active_k, state.t_prev, t0_k)
    step_t1, hit_jump_event = _replay_step_jump_target(
        config, state.jump_index, t1_k, active_k
    )
    cand = _advance_solver_candidate(config, state, step_t0, step_t1)
    ev_trig, ev_term, ev_root_fail, ev_time, ev_post, ev_mask = _resolve_replay_events(
        config, state, step_t0, step_t1, cand, active_k
    )
    max_events = jnp.int32(0 if config.event is None else config.event.maximum_events)
    ev_cap = (
        active_k
        & (~ev_root_fail)
        & ev_trig
        & jnp.asarray(config.event is not None, dtype=jnp.bool_)
        & (state.num_events >= max_events)
    )
    can_commit = active_k & (~ev_root_fail) & (~ev_cap)
    t_seg_end = jnp.where(ev_trig, ev_time, step_t1)
    next_hist, overflow = _append_delay_history(
        state.history,
        step_t0,
        step_t1,
        cand.phys_dense,
        can_commit,
        committed_end=t_seg_end,
    )
    accepted_ok = can_commit & (~overflow)
    ev_rec = accepted_ok & ev_trig
    apply_jump = accepted_ok & hit_jump_event & (~ev_rec)
    y_after_jump, next_hist, next_jump_idx, next_buf, jump_viol = _apply_scheduled_jump(
        config, next_hist, step_t1, cand.y_next, state.jump_index, apply_jump, buffers
    )
    next_s_idx, next_s_ts, next_s_ys = _write_delay_saves(
        cand.phys_interp,
        step_t1,
        t_seg_end,
        cand.y_next,
        ev_rec,
        accepted_ok,
        config.save_ts,
        state.save_index,
        next_buf.save_ts_out,
        next_buf.save_ys,
        jump_at_end=apply_jump,
        y_post_jump=y_after_jump,
        save_writer="masked",
    )
    out_buffers = eqx.tree_at(
        lambda b: (b.save_ts_out, b.save_ys), next_buf, (next_s_ts, next_s_ys)
    )
    next_state = _commit_delay_replay_state(
        config,
        state,
        cand,
        t_seg_end,
        next_hist,
        y_after_jump,
        next_jump_idx,
        next_s_idx,
        jump_k,
        accepted_ok=accepted_ok,
        overflow=overflow,
        ev_cap=ev_cap,
        ev_rec=ev_rec,
        ev_term=ev_term,
        ev_root_fail=ev_root_fail,
        ev_time=ev_time,
        ev_post=ev_post,
        ev_mask=ev_mask,
        apply_jump=apply_jump,
        jump_viol=jump_viol,
    )
    return next_state, out_buffers


def _allocate_delay_history(
    config: _DelayLoopConfig,
    y0_packed: Array,
    history_mode: DelayHistoryMode,
    history_capacity: int,
    maximum_lag: Array | None,
    interpolation_context: StochasticDelayInterpolationContext | None,
    /,
) -> _DelayHistoryBuffer:
    interp_cls = _config_history_cls(
        config.problem, config.solver, config.stochastic_mode, config.neutral_high_order
    )
    dense_spec = _config_history_spec(
        config.problem,
        config.evaluator,
        config.solver,
        y0_packed,
        config.packed_args,
        config.stochastic_mode,
        config.neutral_high_order,
    )
    if history_mode == "full":
        return DenseDelayHistory.allocate(
            time=config.t0,
            dense_info_structure=dense_spec,
            capacity=history_capacity,
            interpolation_cls=interp_cls,
            interpolation_context=interpolation_context,
        )
    return RollingDelayHistory.allocate(
        time=config.t0,
        dense_info_structure=dense_spec,
        capacity=history_capacity,
        interpolation_cls=interp_cls,
        maximum_lag=config.maximum_step if maximum_lag is None else maximum_lag,
        interpolation_context=interpolation_context,
    )


def _init_delay_controller_proposal(
    config: _DelayLoopConfig,
    solver_y0: Any,
    rhs_callable: Callable[[Array, PyTree[Array], Any], Any],
    /,
) -> tuple[Array, Any]:
    clock_dtype = config.t0.dtype
    if config.controller_mode == "fixed":
        if config.dt_fixed is None:
            raise RuntimeError("Fixed delay mode requires dt_fixed.")
        return config.t0 + config.dt_fixed.astype(clock_dtype), None
    order = (
        config.solver.capabilities.embedded_order or config.solver.capabilities.order or 1
    )
    f0_val = (
        None
        if config.dt_fixed is not None
        else rhs_callable(config.t0, solver_y0, config.packed_args)
    )
    prop = config.controller.init(
        config.t0,
        config.t1,
        solver_y0,
        config.dt_fixed,
        rhs=rhs_callable,
        f0=f0_val,
        args=config.packed_args,
        order=order,
        decision_dtype=config.decision_dtype,
    )
    return prop.t1.astype(clock_dtype), prop.controller_state


def _init_delay_buffers(
    config: _DelayLoopConfig, y0_packed: Array, /
) -> tuple[_DelayLoopBuffers, Array]:
    clock_dtype = config.t0.dtype
    num_saves = config.save_ts.shape[0]
    at_start = config.save_ts[0] == config.t0
    init_save_ts = write_once(
        jnp.full((num_saves,), jnp.nan, dtype=clock_dtype),
        jnp.int32(0),
        config.t0,
        at_start,
    )
    init_save_ys = write_once(
        jnp.full((num_saves,) + y0_packed.shape, jnp.nan, dtype=y0_packed.dtype),
        jnp.int32(0),
        y0_packed,
        at_start,
    )
    jump_pre: Array | None = None
    jump_post: Array | None = None
    if config.jump_spec is not None:
        jump_pre = jnp.zeros(
            (config.jump_spec.times.shape[0],) + config.problem.state_shape,
            dtype=config.problem.initial_state.dtype,
        )
        jump_post = jnp.zeros_like(jump_pre)
    return _DelayLoopBuffers(init_save_ts, init_save_ys, jump_pre, jump_post), at_start


def _initialize_delay_loop(
    config: _DelayLoopConfig,
    *,
    y0_packed: Array,
    z0_packed: Array | None,
    exp_moments: tuple[Array, ...],
    history_mode: DelayHistoryMode,
    history_capacity: int,
    maximum_lag: Array | None,
    interpolation_context: StochasticDelayInterpolationContext | None = None,
) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
    clock_dtype = config.t0.dtype
    history = _allocate_delay_history(
        config,
        y0_packed,
        history_mode,
        history_capacity,
        maximum_lag,
        interpolation_context,
    )
    init_ctx, rhs_callable = _build_step_context(config, history, y0_packed, exp_moments)
    solver_y0: Any = (
        z0_packed
        if isinstance(config.problem, NeutralDelayProblem)
        else ((y0_packed, exp_moments) if config.lift_exponential else y0_packed)
    )
    t_init_end = jnp.minimum(
        config.t0 + config.maximum_step.astype(clock_dtype), config.t1
    )
    solver_state = config.solver.init(
        init_ctx, config.t0, t_init_end, solver_y0, config.packed_args
    )
    prop_t1, ctrl_state = _init_delay_controller_proposal(config, solver_y0, rhs_callable)
    dyn_state = (
        None
        if config.dynamic_tracker is None
        else config.dynamic_tracker.initial_state(
            config.t0,
            jnp.asarray(config.evaluator.state_adapter.unpack_state(y0_packed)),
            config.evaluator.state_adapter.unpack_args(config.packed_args),
        )
    )
    buffers, at_start = _init_delay_buffers(config, y0_packed)
    event_mask = (
        None
        if config.event is None
        else jax.tree.unflatten(
            config.event.condition_treedef,
            [jnp.asarray(False, dtype=jnp.bool_) for _ in config.event.flat_conditions],
        )
    )
    zero_i, false_b = jnp.int32(0), jnp.asarray(False, dtype=jnp.bool_)
    state = _DelayLoopState(
        t_prev=config.t0,
        t_next=prop_t1,
        y=y0_packed,
        z=z0_packed,
        exp_moments=exp_moments,
        solver_state=solver_state,
        controller_state=ctrl_state,
        history=history,
        dynamic_discontinuities=dyn_state,
        target_discontinuity=jnp.asarray(jnp.inf, dtype=clock_dtype),
        made_jump=false_b,
        status=temporal_status_array(TemporalStatus.SUCCESS),
        done=(config.t0 >= config.t1),
        num_steps=zero_i,
        num_accepted=zero_i,
        num_rejected=zero_i,
        num_nl=zero_i,
        num_lin=zero_i,
        num_events=zero_i,
        save_index=jnp.where(at_start, jnp.int32(1), zero_i),
        last_event_time=jnp.asarray(-jnp.inf, dtype=clock_dtype),
        event_mask=event_mask,
        event_terminal=false_b,
        event_cap_exceeded=false_b,
        jump_index=zero_i,
        trunc_valid=jnp.asarray(True, dtype=jnp.bool_),
        history_violation=false_b,
    )
    return state, buffers


@eqx.filter_jit
def _run_delay_loop_jit(
    config: _DelayLoopConfig,
    init_state: _DelayLoopState,
    init_buffers: _DelayLoopBuffers,
    adjoint: DelayAdjointPolicy,
    max_steps: int | None,
    /,
) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
    def cond_fun(st: _DelayLoopState) -> Array:
        return ~st.done

    def _make_step(
        writer: _SaveWriterMode,
    ) -> Callable[
        [_DelayLoopState, _DelayLoopBuffers, Array],
        tuple[_DelayLoopState, _DelayLoopBuffers],
    ]:
        def step_fun(
            st: _DelayLoopState, buf: _DelayLoopBuffers, active: Array
        ) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
            ns, nb, _, _, _, _ = _delay_step_body(
                config, st, buf, active, save_writer=writer
            )
            return ns, nb

        return step_fun

    route = delay_adjoint_route(adjoint)
    match route:
        case "online-binomial":
            ckpts = (
                adjoint.checkpoints
                if isinstance(adjoint, (CheckpointedDelayAdjoint, OnlineBinomialAdjoint))
                else None
            )
            strat = (
                adjoint.budget_strategy
                if isinstance(adjoint, (CheckpointedDelayAdjoint, OnlineBinomialAdjoint))
                else "sqrt"
            )
            resolved_ckpts = resolve_checkpoint_count(
                max_steps, ckpts, budget_strategy=strat
            )
            writer: _SaveWriterMode = "while" if resolved_ckpts is None else "custom_vjp"
            final_s, final_b = run_online_binomial_loop(
                cond_fun,
                _make_step(writer),
                init_state,
                init_buffers,
                max_steps=max_steps,
                checkpoints=ckpts,
                budget_strategy=strat,
            )
        case "segmented":
            if not isinstance(adjoint, SegmentedDelayAdjoint):
                raise TypeError("Expected SegmentedDelayAdjoint.")
            final_s, final_b = adjoint.run_segment_loop(
                cond_fun,
                _make_step("custom_vjp"),
                init_state,
                init_buffers,
                max_steps=max_steps,
            )
        case "forward":
            final_s, final_b = run_forward_mode_loop(
                cond_fun,
                _make_step("while"),
                init_state,
                init_buffers,
                max_steps=max_steps,
            )
        case "frozen-replay":
            if not isinstance(adjoint, FrozenScheduleReplayAdjoint):
                raise TypeError("Expected FrozenScheduleReplayAdjoint.")
            final_s, final_b = run_frozen_schedule_replay(
                lambda carry: ~carry[0].done,
                lambda carry, act: _adaptive_step_outcome(config, carry, act),
                (init_state, init_buffers),
                lambda carry, t0_k, t1_k, act_k, jmp_k: _delay_replay_step(
                    config, carry, t0_k, t1_k, act_k, jmp_k
                ),
                (init_state, init_buffers),
                max_steps=max_steps,
                replay_mode=adjoint.replay_mode,
                block_size=adjoint.block_size,
                schedule=adjoint.schedule,
            )
        case "backsolve-delay":
            raise ValueError(
                "BacksolveDelayAdjoint cannot execute through the forward delay loop; "
                "use deterministic whole-horizon solve_delay or a discrete delay adjoint."
            )
        case "backsolve" | "implicit":
            raise ValueError(f"Unsupported delay adjoint route {route!r}.")
        case unreachable:
            assert_never(unreachable)

    exhausted = (~final_s.done) & is_temporal_okay(final_s.status)
    final_status = jnp.where(
        exhausted, temporal_status_array(TemporalStatus.MAX_STEPS_REACHED), final_s.status
    )
    checked_y = eqx.error_if(
        final_s.y,
        jax.lax.stop_gradient(final_s.history_violation),
        "A delayed history query or jump transition violated solver invariants during integration.",
    )
    return eqx.tree_at(
        lambda s: (s.y, s.status), final_s, (checked_y, final_status)
    ), final_b


def _run_delay_loop(
    config: _DelayLoopConfig,
    init_state: _DelayLoopState,
    init_buffers: _DelayLoopBuffers,
    adjoint: DelayAdjointPolicy,
    max_steps: int | None,
    /,
) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
    norm_config = jax.tree.map(lambda x: jnp.asarray(x) if eqx.is_array(x) else x, config)
    return _run_delay_loop_jit(norm_config, init_state, init_buffers, adjoint, max_steps)


def _adaptive_step_outcome(
    config: _DelayLoopConfig,
    carry: tuple[_DelayLoopState, _DelayLoopBuffers],
    active: Array,
    /,
) -> AdaptiveStepOutcome:
    ns, nb, t0_s, t1_s, acc_s, jmp_s = _delay_step_body(
        config, carry[0], carry[1], active, save_writer="while"
    )
    return AdaptiveStepOutcome(
        carry=(ns, nb), t0=t0_s, t1=t1_s, accepted=acc_s, made_jump=jmp_s
    )


# ---------------------------------------------------------------------------
# Continuous Delay Backsolve Adjoint (`BacksolveDelayAdjoint`)
# ---------------------------------------------------------------------------


def _extract_backsolve_lags(
    problem: _DelayProblem,
    /,
) -> tuple[tuple[float, ...], tuple[tuple[str, str, int, int, Any], ...]]:
    if problem.stochastic or problem.neutral:
        raise ValueError(
            "BacksolveDelayAdjoint supports deterministic retarded delay equations only."
        )
    if problem.has_state_dependent_delays or problem.has_functional_delays:
        raise ValueError(
            "BacksolveDelayAdjoint supports constant and static distributed delays only."
        )
    lags: list[float] = []
    layout: list[tuple[str, str, int, int, Any]] = []
    for term in problem.delay_terms:
        start = len(lags)
        if isinstance(term, ConstantDelay):
            if _is_traced_value(term.delay):
                raise ValueError(
                    "BacksolveDelayAdjoint requires concrete (non-traced) constant delays; "
                    "use CheckpointedDelayAdjoint or FrozenScheduleReplayAdjoint for traced delays."
                )
            lags.append(float(jax.device_get(term.delay)))
            layout.append((term.name, "constant", start, start + 1, term))
        elif isinstance(term, DistributedDelay):
            if _is_traced_value(term.nodes):
                raise ValueError(
                    "BacksolveDelayAdjoint requires concrete (non-traced) distributed delay nodes; "
                    "use CheckpointedDelayAdjoint or FrozenScheduleReplayAdjoint for traced delays."
                )
            nodes = np.asarray(jax.device_get(term.nodes), dtype=np.float64)
            lags.extend(float(v) for v in nodes)
            layout.append((term.name, "distributed", start, len(lags), term))
        else:
            raise ValueError(
                f"BacksolveDelayAdjoint does not support {type(term).__name__}."
            )
    return tuple(lags), tuple(layout)


def _eval_backsolve_tape_drift(
    time: Array,
    state: Array,
    delayed: Array,
    bundled: Any,
    lags_arr: Array,
    layout: tuple[tuple[str, str, int, int, Any], ...],
    t_start: Array,
    state_shape: tuple[int, ...],
    /,
) -> Array:
    hist_fn, drift_fn, prob_args = bundled
    eff = jnp.stack(
        [
            jnp.where(
                (time - lags_arr[j]) < t_start,
                jnp.asarray(hist_fn(time - lags_arr[j], prob_args)),
                delayed[j],
            )
            for j in range(lags_arr.shape[0])
        ],
        axis=0,
    )
    names_m: list[str] = []
    vals_m: list[Array] = []
    for name, kind, s_i, e_i, term in layout:
        names_m.append(name)
        vals_m.append(
            eff[s_i]
            if kind == "constant"
            else _distributed_delay_value(
                term, time, state, eff[s_i:e_i], prob_args, state_shape
            )
        )
    return jnp.asarray(
        drift_fn(time, state, DelayValues(tuple(names_m), tuple(vals_m)), prob_args)
    )


def _merge_backsolve_problem_grad(
    prob: DelayDifferentialProblem, prob_init_grad: Any, dyn_bundle_grad: Any, /
) -> Any:
    if dyn_bundle_grad is None:
        return prob_init_grad
    h_g, d_g, a_g = dyn_bundle_grad
    zero_prob = jax.tree.map(
        lambda x: jnp.zeros_like(x) if eqx.is_inexact_array(x) else None, prob
    )
    bundle_prob = eqx.tree_at(
        lambda p: (p.history, p.drift, p.args),
        zero_prob,
        (h_g, d_g, a_g),
        is_leaf=lambda x: x is None,
    )
    return jax.tree.map(
        lambda a, b: (
            None
            if a is None and b is None
            else (b if a is None else (a if b is None else a + b))
        ),
        prob_init_grad,
        bundle_prob,
        is_leaf=lambda x: x is None,
    )


def _prepare_backsolve_tape_template(
    problem: DelayDifferentialProblem,
    t0: Array,
    t1: Array,
    max_lag: float,
    total_nodes: int,
    /,
) -> DelayPrimalTape:
    clock_dtype = t0.dtype
    host_dtype = np.dtype(clock_dtype)
    with jax.ensure_compile_time_eval():
        shell = DelayPrimalTape(
            np.linspace(-max_lag, 1.0, total_nodes, dtype=host_dtype),
            np.zeros(
                (total_nodes,) + problem.state_shape, dtype=problem.initial_state.dtype
            ),
            np.ones((total_nodes,), dtype=np.bool_),
            solve_start_time=np.asarray(0.0, dtype=host_dtype),
            problem_id=problem.problem_id,
            interpolation_id="piecewise-linear",
        )
    device_times = jnp.linspace(
        t0 - jnp.asarray(max_lag, dtype=clock_dtype), t1, total_nodes, dtype=clock_dtype
    )
    return eqx.tree_at(
        lambda tape: (tape.times, tape.solve_start_time),
        shell,
        (device_times, t0),
    )


def _run_backsolve_backward_pass(
    prob: DelayDifferentialProblem,
    tape_template: DelayPrimalTape,
    adjoint: BacksolveDelayAdjoint,
    lags: tuple[float, ...],
    lags_arr: Array,
    layout: tuple[tuple[str, str, int, int, Any], ...],
    n_pre: int,
    residuals: tuple[Array, Array, Array, Array, Array],
    grad_save_ys: Array,
    /,
) -> Any:
    tape_ts, tape_ys, tape_act, save_ts, t_start = residuals
    tape = eqx.tree_at(
        lambda t: (t.times, t.states, t.active, t.solve_start_time),
        tape_template,
        (tape_ts, tape_ys, tape_act, t_start),
    )
    impulses = jnp.zeros_like(tape_ys)
    solve_ts = tape_ts[n_pre:]
    for idx in range(save_ts.shape[0]):
        slot = n_pre + jnp.argmin(jnp.abs(solve_ts - save_ts[idx])).astype(jnp.int32)
        impulses = impulses.at[slot].add(grad_save_ys[idx])
    dyn_b, static_b = eqx.partition(
        (prob.history, prob.drift, prob.args), eqx.is_inexact_array
    )
    lambda_t0, dyn_grad, _ = backsolve_delay_adjoint(
        adjoint,
        tape,
        lambda t, y, z, db: _eval_backsolve_tape_drift(
            t,
            y,
            z,
            eqx.combine(db, static_b),
            lags_arr,
            layout,
            t_start,
            prob.state_shape,
        ),
        lags,
        jnp.zeros(prob.state_shape, dtype=prob.initial_state.dtype),
        args=dyn_b,
        loss_impulses=impulses,
    )
    _, init_vjp = eqx.filter_vjp(lambda p: jnp.asarray(p.history(t_start, p.args)), prob)
    raw_prob_grad = _merge_backsolve_problem_grad(prob, init_vjp(lambda_t0)[0], dyn_grad)
    return jax.tree.map(
        lambda p_lf, g_lf: (
            (jnp.zeros_like(p_lf) if g_lf is None else g_lf)
            if eqx.is_inexact_array(p_lf)
            else None
        ),
        prob,
        raw_prob_grad,
        is_leaf=lambda x: x is None,
    )


def _solve_delay_backsolve_adjoint(
    config: _DelayLoopConfig,
    init_state: _DelayLoopState,
    init_buffers: _DelayLoopBuffers,
    adjoint: BacksolveDelayAdjoint,
    max_steps: int,
    /,
) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
    problem = config.problem
    if not isinstance(problem, DelayDifferentialProblem):
        raise ValueError("BacksolveDelayAdjoint requires DelayDifferentialProblem.")
    if config.event is not None:
        raise ValueError("BacksolveDelayAdjoint does not support events.")
    if config.evaluator.state_adapter.active or config.evaluator.geometry is not None:
        raise ValueError(
            "BacksolveDelayAdjoint requires Euclidean un-packed real/complex state."
        )
    lags, layout = _extract_backsolve_lags(problem)
    max_lag = max(lags)
    clock_dtype = config.t0.dtype
    n_pre = max(8, min(64, adjoint.maximum_backward_steps // 2))
    n_grid = adjoint.maximum_backward_steps
    total_nodes = n_pre + n_grid + 1
    tape_template = _prepare_backsolve_tape_template(
        problem, config.t0, config.t1, max_lag, total_nodes
    )
    lags_arr = jnp.asarray(lags, dtype=clock_dtype)

    type _BacksolveArg = tuple[
        DelayDifferentialProblem,
        _DelayLoopConfig,
        _DelayLoopState,
        _DelayLoopBuffers,
    ]

    @eqx.filter_custom_vjp
    def _backsolve_core(
        vjp_arg: _BacksolveArg,
    ) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
        _, cfg, st0, buf0 = vjp_arg
        return _run_delay_loop(cfg, st0, buf0, ForwardModeAdjoint(), max_steps)

    @_backsolve_core.def_fwd
    def _backsolve_fwd(
        perturbed: Any, vjp_arg: _BacksolveArg
    ) -> tuple[tuple[_DelayLoopState, _DelayLoopBuffers], Any]:
        del perturbed
        prob, cfg, st0, buf0 = vjp_arg
        fs, fb = _run_delay_loop(cfg, st0, buf0, ForwardModeAdjoint(), max_steps)
        pre_ts = jnp.linspace(
            cfg.t0 - jnp.asarray(max_lag, dtype=clock_dtype),
            cfg.t0,
            n_pre + 1,
            dtype=clock_dtype,
        )[:-1]
        solve_ts = jnp.linspace(cfg.t0, fs.t_prev, n_grid + 1, dtype=clock_dtype)
        all_ts = jnp.concatenate((pre_ts, solve_ts))
        view = DelayHistoryView(
            initial_history=prob.history,
            initial_derivative=prob.history_derivative,
            args=prob.args,
            initial_time=cfg.t0,
            computed_history=fs.history,
            state_shape=prob.state_shape,
            geometry=None,
        )
        all_ys = view.values(all_ts, left=True)
        residuals = (
            jax.lax.stop_gradient(all_ts),
            jax.lax.stop_gradient(all_ys),
            jax.lax.stop_gradient(jnp.ones((total_nodes,), dtype=jnp.bool_)),
            jax.lax.stop_gradient(cfg.save_ts),
            jax.lax.stop_gradient(cfg.t0),
        )
        return (fs, fb), residuals

    @_backsolve_core.def_bwd
    def _backsolve_bwd(
        residuals: Any,
        grad_out: tuple[Any, Any],
        perturbed: Any,
        vjp_arg: _BacksolveArg,
    ) -> tuple[Any, Any, Any, Any]:
        del perturbed
        zero_all = jax.tree.map(
            lambda x: jnp.zeros_like(x) if eqx.is_inexact_array(x) else None, vjp_arg
        )
        grad_fb = grad_out[1]
        grad_save_ys = None if grad_fb is None else grad_fb.save_ys
        if grad_save_ys is None:
            return zero_all
        prob_grad = _run_backsolve_backward_pass(
            vjp_arg[0],
            tape_template,
            adjoint,
            lags,
            lags_arr,
            layout,
            n_pre,
            residuals,
            grad_save_ys,
        )
        return (prob_grad, zero_all[1], zero_all[2], zero_all[3])

    return _backsolve_core((problem, config, init_state, init_buffers))


# ---------------------------------------------------------------------------
# Adaptive SDDE (`AdaptiveStochasticDelayPolicy`) Engine
# ---------------------------------------------------------------------------


def _stochastic_single_step(
    problem: DelayDifferentialProblem,
    evaluator: _DelayEvaluator,
    heun: bool,
    t0: Array,
    t1: Array,
    y0: Array,
    dw: Array,
    history: _DelayHistoryBuffer,
    packed_args: Any,
    path_sign: Array,
    /,
) -> Array:
    mem, val, _, hist_ok = evaluator.evaluate_memory(
        t0, y0, history, packed_args, left=False
    )
    drift = _evaluate_drift_with_memory(
        problem.drift, evaluator, t0, y0, mem, val, packed_args, history_valid=hist_ok
    )
    coeff0 = _combined_delay_diffusion_matrix(
        problem.wiener_terms,
        evaluator,
        t0,
        y0,
        mem,
        val,
        packed_args,
        path_sign,
        problem.noise_shape,
        history_valid=hist_ok,
    )
    first = _contract_delay_diffusion(coeff0, dw)
    if heun:
        coeff1 = _combined_delay_diffusion_matrix(
            problem.wiener_terms,
            evaluator,
            t0,
            y0 + first,
            mem,
            val,
            packed_args,
            path_sign,
            problem.noise_shape,
            history_valid=hist_ok,
        )
        corrected = _contract_delay_diffusion(coeff1, dw)
        stoch = jnp.asarray(0.5, dtype=first.real.dtype).astype(first.dtype) * (
            first + corrected
        )
    else:
        stoch = first
    return y0 + (t1 - t0).astype(y0.real.dtype).astype(y0.dtype) * drift + stoch


@final
class _AdaptiveStochSpec(StrictModule):
    problem: DelayDifferentialProblem
    evaluator: _DelayEvaluator
    heun: bool = eqx.field(static=True)
    policy: AdaptiveStochasticDelayPolicy
    realization: WienerRealization
    y0_packed: Array
    packed_args: Any
    save_ts: Array
    dt_init: Array
    max_causal: Array
    disc_schedule: DiscontinuitySchedule
    history_mode: DelayHistoryMode = eqx.field(static=True)
    cap: int = eqx.field(static=True)
    max_lag: Array
    brownian_dtype: np.dtype[Any] = eqx.field(static=True)


@final
class _AdaptiveStochCarry(StrictModule):
    time: Array
    state: Array
    dt: Array
    acc_cnt: Array
    finished: Array
    failed: Array
    status: Array
    hist: _DelayHistoryBuffer
    s_idx: Array
    s_ts: Array
    s_ys: Array
    att_t: Array
    att_dt: Array
    errs: Array
    att_acc: Array
    att_act: Array
    acc_t: Array
    acc_y: Array
    acc_act: Array


def _adaptive_stoch_trial_error(
    spec: _AdaptiveStochSpec,
    brownian: VirtualBrownianTree,
    path_sign: Array,
    c: _AdaptiveStochCarry,
    dt_cap: Array,
    mid: Array,
    end: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Run full and two-half Brownian trials and compute AD-safe controller error."""
    dw1 = brownian.evaluate_increment(c.time, mid)
    dw2 = brownian.evaluate_increment(mid, end)
    full = _stochastic_single_step(
        spec.problem,
        spec.evaluator,
        spec.heun,
        c.time,
        end,
        c.state,
        dw1 + dw2,
        c.hist,
        spec.packed_args,
        path_sign,
    )
    half = _stochastic_single_step(
        spec.problem,
        spec.evaluator,
        spec.heun,
        c.time,
        mid,
        c.state,
        dw1,
        c.hist,
        spec.packed_args,
        path_sign,
    )
    two_half = _stochastic_single_step(
        spec.problem,
        spec.evaluator,
        spec.heun,
        mid,
        end,
        half,
        dw2,
        c.hist,
        spec.packed_args,
        path_sign,
    )
    full_sg = jax.lax.stop_gradient(full)
    two_half_sg = jax.lax.stop_gradient(two_half)
    scale = spec.policy.absolute_tolerance + spec.policy.relative_tolerance * jnp.maximum(
        jnp.abs(full_sg), jnp.abs(two_half_sg)
    )
    err_dec = jax.lax.stop_gradient(
        jnp.sqrt(jnp.mean(jnp.square(jnp.abs((two_half_sg - full_sg) / scale))))
    )
    safe_err = jnp.where(err_dec > 0.0, err_dec, jnp.asarray(1.0, dtype=err_dec.dtype))
    factor = jnp.where(
        err_dec > 0.0,
        jnp.asarray(0.9, dtype=err_dec.dtype) * safe_err ** (-0.5),
        jnp.asarray(2.0, dtype=err_dec.dtype),
    )
    proposed = jax.lax.stop_gradient(
        jnp.minimum(
            jnp.clip(
                c.dt * jnp.clip(factor, 0.25, 2.0),
                spec.policy.minimum_step,
                spec.policy.maximum_step,
            ),
            spec.max_causal,
        )
    )
    del dt_cap
    return half, two_half, err_dec, proposed


def _adaptive_stoch_next_status(
    cur_status: Array,
    active: Array,
    overflow: Array,
    finite: Array,
    dt_min_fail: Array,
    cap_fail: Array,
    /,
) -> Array:
    return jnp.where(
        overflow,
        temporal_status_array(TemporalStatus.HISTORY_OVERFLOW),
        jnp.where(
            active & (~finite),
            temporal_status_array(TemporalStatus.NONFINITE_STATE),
            jnp.where(
                dt_min_fail,
                temporal_status_array(TemporalStatus.DT_MIN_REACHED),
                jnp.where(
                    cap_fail,
                    temporal_status_array(TemporalStatus.MAX_STEPS_REACHED),
                    cur_status,
                ),
            ),
        ),
    )


def _adaptive_stoch_step(
    spec: _AdaptiveStochSpec,
    brownian: VirtualBrownianTree,
    path_sign: Array,
    zero_y: Array,
    index: Array,
    c: _AdaptiveStochCarry,
    /,
) -> _AdaptiveStochCarry:
    clock_dtype = spec.problem.t0.dtype
    n_max = spec.policy.maximum_accepted_steps
    active = (~c.finished) & (~c.failed)
    dt_cap = jax.lax.stop_gradient(
        jnp.minimum(
            jnp.minimum(c.dt, spec.problem.t1 - c.time),
            jnp.minimum(spec.max_causal, spec.disc_schedule.next_after(c.time) - c.time),
        )
    )
    mid = c.time + jnp.asarray(0.5, dtype=clock_dtype) * dt_cap
    end = c.time + dt_cap
    half, two_half, err_dec, proposed = _adaptive_stoch_trial_error(
        spec, brownian, path_sign, c, dt_cap, mid, end
    )
    finite = jnp.isfinite(err_dec) & jnp.all(jnp.isfinite(two_half))
    want = active & finite & (err_dec <= 1.0) & (c.acc_cnt < n_max)
    payload = StochasticDelayLocalData(
        y0=c.state, y1=two_half, drift=zero_y, diffusion_at_t0=zero_y, midpoint_state=half
    )
    next_hist, overflow = _append_delay_history(c.hist, c.time, end, payload, want)
    accept = want & (~overflow)
    interp = StochasticDelayLocalInterpolation(
        c.time, end, c.state, two_half, midpoint_state=half, mode="midpoint"
    )
    false_b = jnp.asarray(False, dtype=jnp.bool_)
    next_s_idx, next_s_ts, next_s_ys = _write_delay_saves(
        interp,
        end,
        end,
        two_half,
        false_b,
        accept,
        spec.save_ts,
        c.s_idx,
        c.s_ts,
        c.s_ys,
        jump_at_end=false_b,
        y_post_jump=two_half,
        save_writer="masked",
    )
    next_cnt = c.acc_cnt + accept.astype(jnp.int32)
    slot = jnp.minimum(next_cnt, n_max)
    dt_min_fail = active & (~want) & finite & (dt_cap <= spec.policy.minimum_step)
    cap_fail = active & (c.acc_cnt >= n_max)
    next_status = _adaptive_stoch_next_status(
        c.status, active, overflow, finite, dt_min_fail, cap_fail
    )
    return _AdaptiveStochCarry(
        time=jnp.where(accept, end, c.time),
        state=jnp.where(accept, two_half, c.state),
        dt=proposed,
        acc_cnt=next_cnt,
        finished=c.finished | (accept & (end >= spec.problem.t1)),
        failed=c.failed | overflow | (active & (~finite)) | dt_min_fail | cap_fail,
        status=next_status,
        hist=next_hist,
        s_idx=next_s_idx,
        s_ts=next_s_ts,
        s_ys=next_s_ys,
        att_t=c.att_t.at[index].set(jnp.where(active, c.time, 0.0)),
        att_dt=c.att_dt.at[index].set(jnp.where(active, dt_cap, 0.0)),
        errs=c.errs.at[index].set(jnp.where(active, err_dec, 0.0)),
        att_acc=c.att_acc.at[index].set(accept),
        att_act=c.att_act.at[index].set(active),
        acc_t=c.acc_t.at[slot].set(jnp.where(accept, end, c.acc_t[slot])),
        acc_y=c.acc_y.at[slot].set(jnp.where(accept, two_half, c.acc_y[slot])),
        acc_act=c.acc_act.at[slot].set(accept | c.acc_act[slot]),
    )


def _run_adaptive_stochastic_path(
    spec: _AdaptiveStochSpec, path_key: Array, path_sign: Array, /
) -> tuple[Array, Array, Array, _DelayHistoryBuffer, StochasticDelayControllerEvidence]:
    clock_dtype = spec.problem.t0.dtype
    brownian = spec.realization.brownian_tree(path_key, dtype=spec.brownian_dtype)
    mid_ctx = StochasticDelayInterpolationContext(mode="midpoint")
    zero_y = jnp.zeros_like(spec.y0_packed)
    dense_spec = StochasticDelayLocalData(
        y0=zero_y, y1=zero_y, drift=zero_y, diffusion_at_t0=zero_y, midpoint_state=zero_y
    )
    if spec.history_mode == "full":
        init_hist: _DelayHistoryBuffer = DenseDelayHistory.allocate(
            time=spec.problem.t0,
            dense_info_structure=dense_spec,
            capacity=spec.cap,
            interpolation_cls=StochasticDelayLocalInterpolation,
            interpolation_context=mid_ctx,
        )
    else:
        init_hist = RollingDelayHistory.allocate(
            time=spec.problem.t0,
            dense_info_structure=dense_spec,
            capacity=spec.cap,
            interpolation_cls=StochasticDelayLocalInterpolation,
            maximum_lag=spec.max_lag,
            interpolation_context=mid_ctx,
        )
    n, m = spec.policy.maximum_attempts, spec.policy.maximum_accepted_steps
    num_saves = spec.save_ts.shape[0]
    at_start = spec.save_ts[0] == spec.problem.t0
    init_carry = _AdaptiveStochCarry(
        time=spec.problem.t0,
        state=spec.y0_packed,
        dt=spec.dt_init,
        acc_cnt=jnp.int32(0),
        finished=jnp.asarray(False, dtype=jnp.bool_),
        failed=jnp.asarray(False, dtype=jnp.bool_),
        status=temporal_status_array(TemporalStatus.SUCCESS),
        hist=init_hist,
        s_idx=jnp.where(at_start, jnp.int32(1), jnp.int32(0)),
        s_ts=write_once(
            jnp.full((num_saves,), jnp.nan, dtype=clock_dtype),
            jnp.int32(0),
            spec.problem.t0,
            at_start,
        ),
        s_ys=write_once(
            jnp.full(
                (num_saves,) + spec.y0_packed.shape, jnp.nan, dtype=spec.y0_packed.dtype
            ),
            jnp.int32(0),
            spec.y0_packed,
            at_start,
        ),
        att_t=jnp.zeros((n,), dtype=clock_dtype),
        att_dt=jnp.zeros((n,), dtype=clock_dtype),
        errs=jnp.zeros((n,), dtype=spec.brownian_dtype),
        att_acc=jnp.zeros((n,), dtype=jnp.bool_),
        att_act=jnp.zeros((n,), dtype=jnp.bool_),
        acc_t=jnp.zeros((m + 1,), dtype=clock_dtype).at[0].set(spec.problem.t0),
        acc_y=jnp.zeros((m + 1,) + spec.y0_packed.shape, dtype=spec.y0_packed.dtype)
        .at[0]
        .set(spec.y0_packed),
        acc_act=jnp.zeros((m + 1,), dtype=jnp.bool_).at[0].set(True),
    )
    final = jax.lax.fori_loop(
        0,
        n,
        lambda i, c: _adaptive_stoch_step(spec, brownian, path_sign, zero_y, i, c),
        init_carry,
    )
    final_status = jnp.where(
        (~final.finished) & (~final.failed),
        temporal_status_array(TemporalStatus.MAX_STEPS_REACHED),
        final.status,
    )
    cap_exceeded = final.failed | (~final.finished)
    ev = StochasticDelayControllerEvidence(
        final.att_t,
        final.att_dt,
        final.errs,
        final.att_acc,
        final.acc_t,
        final.acc_y,
        final.att_act,
        final.acc_act,
        jnp.sum(final.att_act.astype(jnp.int32)),
        final.acc_cnt,
        spec.realization.law_id,
        jnp.where(cap_exceeded, spec.policy.failure, 0).astype(jnp.int32),
        cap_exceeded,
        spec.policy.policy_id,
    )
    return final.s_ys, final.time, final_status, final.hist, ev


@eqx.filter_jit
def _run_adaptive_stochastic_batch(
    spec: _AdaptiveStochSpec,
    flat_keys: Array,
    flat_signs: Array,
    /,
) -> tuple[Array, Array, Array, _DelayHistoryBuffer, StochasticDelayControllerEvidence]:
    return jax.vmap(lambda k, s: _run_adaptive_stochastic_path(spec, k, s))(
        flat_keys, flat_signs
    )


def _build_adaptive_stoch_spec(
    problem: DelayDifferentialProblem,
    evaluator: _DelayEvaluator,
    solver: AbstractTemporalSolver,
    policy: AdaptiveStochasticDelayPolicy,
    realization: WienerRealization,
    execution_plan: DelayExecutionPlan,
    save_ts: Array,
    dt0: ArrayLike | None,
    controller_knots: Array,
    history_mode: DelayHistoryMode,
    history_capacity: int | None,
    /,
) -> _AdaptiveStochSpec:
    if execution_plan.geometric:
        raise ValueError(
            "AdaptiveStochasticDelayPolicy currently requires Euclidean state geometry."
        )
    heun = isinstance(solver, EulerHeun)
    if not (isinstance(solver, Euler) or heun):
        raise ValueError("AdaptiveStochasticDelayPolicy requires Euler or EulerHeun.")
    clock_dtype = problem.t0.dtype
    y0_packed = jnp.asarray(
        evaluator.state_adapter.pack_state(
            problem.initial_state, owner="Initial delay state"
        )
    )
    max_causal = execution_plan.minimum_delay.astype(clock_dtype)
    cap = policy.maximum_accepted_steps if history_capacity is None else history_capacity
    brownian_dtype = np.dtype(jnp.empty((), dtype=problem.initial_state.dtype).real.dtype)
    return _AdaptiveStochSpec(
        problem=problem,
        evaluator=evaluator,
        heun=heun,
        policy=policy,
        realization=realization,
        y0_packed=y0_packed,
        packed_args=evaluator.state_adapter.pack_args(problem.args),
        save_ts=save_ts,
        dt_init=jnp.minimum(
            jnp.asarray(policy.maximum_step if dt0 is None else dt0, dtype=clock_dtype),
            max_causal,
        ),
        max_causal=max_causal,
        disc_schedule=_schedule_from_knots(controller_knots, problem.t1),
        history_mode=history_mode,
        cap=cap,
        max_lag=(
            max_causal
            if execution_plan.maximum_delay is None
            else execution_plan.maximum_delay.astype(clock_dtype)
        ),
        brownian_dtype=brownian_dtype,
    )


def _solve_stochastic_delay_adaptive(
    problem: DelayDifferentialProblem,
    evaluator: _DelayEvaluator,
    solver: AbstractTemporalSolver,
    policy: AdaptiveStochasticDelayPolicy,
    realization: WienerRealization,
    execution_plan: DelayExecutionPlan,
    save_ts: Array,
    dt0: ArrayLike | None,
    controller_knots: Array,
    history_mode: DelayHistoryMode,
    history_capacity: int | None,
    dense: bool,
    throw: bool,
    /,
) -> MemoryEquationSolution:
    spec = _build_adaptive_stoch_spec(
        problem,
        evaluator,
        solver,
        policy,
        realization,
        execution_plan,
        save_ts,
        dt0,
        controller_knots,
        history_mode,
        history_capacity,
    )
    sample_shape = realization.sample_shape
    flat_keys = realization.path_keys.reshape((-1,) + tuple(realization.root_key.shape))
    flat_signs = realization.path_signs.reshape((-1,)).astype(spec.brownian_dtype)
    if sample_shape:
        ys_flat, final_ts, statuses, histories, evidences = (
            _run_adaptive_stochastic_batch(spec, flat_keys, flat_signs)
        )
        states_packed = ys_flat.reshape(
            sample_shape + (save_ts.shape[0],) + spec.y0_packed.shape
        )
        states = jnp.asarray(
            evaluator.state_adapter.unpack_values(states_packed, len(sample_shape) + 1)
        )
        backend_result = statuses.reshape(sample_shape)
        any_bad = jnp.any(~is_temporal_okay(statuses))
        interp = (
            _build_dense_interpolation(
                evaluator, histories, spec.packed_args, final_ts, sample_shape
            )
            if dense
            else None
        )
    else:
        ys_one, final_t, status_one, hist_one, evidences = _run_adaptive_stochastic_path(
            spec, flat_keys[0], flat_signs[0]
        )
        states = jnp.asarray(evaluator.state_adapter.unpack_values(ys_one, 1))
        backend_result = status_one
        any_bad = ~is_temporal_okay(status_one)
        interp = (
            _build_dense_interpolation(evaluator, hist_one, spec.packed_args, final_t, ())
            if dense
            else None
        )
    if throw:
        states = eqx.error_if(
            states, any_bad, "Adaptive stochastic delay solve failed to complete."
        )
    solver_name = type(solver).__name__
    return MemoryEquationSolution(
        times=save_ts,
        states=states,
        valid=_valid_values(save_ts, states, sample_ndim=len(sample_shape)),
        interpolation=interp,
        backend_result=backend_result,
        stats={
            "num_steps": evidences.attempt_count,
            "num_accepted_steps": evidences.accepted_count,
            "num_rejected_steps": evidences.attempt_count - evidences.accepted_count,
            "num_delays": problem.num_delays,
            "history_mode": history_mode,
            "history_capacity": spec.cap,
            "controller_mode": "adaptive-stochastic-step-doubling",
            "continuous_extension": "two-half-step-midpoint",
            "stochastic_controller_evidence": evidences,
            "minimum_delay": problem.minimum_delay,
            "stage_time_extent": execution_plan.stage_time_extent,
            "maximum_causal_step": spec.max_causal,
        },
        event_mask=None,
        realization=realization,
        state_shape=problem.state_shape,
        solver_name=solver_name,
        solver_id=solver.solver_id,
        resolved_method=f"{solver_name}:adaptive-stochastic-step-doubling",
        metadata={
            **_build_stochastic_metadata(
                problem,
                realization,
                "adaptive-retarded-stochastic",
                "two-half-step-midpoint",
                history_mode,
            ),
            "policy_id": policy.policy_id,
        },
    )


# ---------------------------------------------------------------------------
# Fixed-Step Stochastic Path Driver & Deterministic Assembly
# ---------------------------------------------------------------------------


def _valid_values(times: Array, states: Array, /, *, sample_ndim: int) -> Array:
    state_axes = tuple(range(sample_ndim + 1, states.ndim))
    finite_states = jnp.all(jnp.isfinite(states), axis=state_axes)
    finite_times = jnp.isfinite(times)
    if sample_ndim:
        finite_times = jnp.broadcast_to(
            finite_times.reshape((1,) * sample_ndim + times.shape), finite_states.shape
        )
    return finite_times & finite_states


def _distributed_metadata(problem: _DelayProblem, /) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "name": term.name,
            "family": term.quadrature_family,
            "order": term.quadrature_order,
            "node_count": term.node_count,
            "effective_lag_range": term.effective_lag_range,
        }
        for term in problem.delay_terms
        if isinstance(term, DistributedDelay)
    )


def _functional_metadata(problem: _DelayProblem, /) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "name": term.name,
            "lag_interval": (term.minimum_delay, term.maximum_delay),
            "output_kind": term.output_kind,
            "discontinuity_lags": term.discontinuity_lags,
            "infinite_memory": term.infinite_memory,
        }
        for term in problem.delay_terms
        if isinstance(term, FunctionalDelay)
    )


def _build_infinite_memory_evidence(
    evaluator: _DelayEvaluator, final_state: _DelayLoopState, packed_args: Any, /
) -> tuple[InfiniteMemoryEvidence, ...]:
    evidences: list[InfiniteMemoryEvidence] = []
    for term in evaluator.exponential_delays:
        rank = jnp.asarray(term.rates.size, dtype=jnp.int32)
        evidences.append(
            InfiniteMemoryEvidence(
                exact=jnp.asarray(True, dtype=jnp.bool_),
                truncated=jnp.asarray(False, dtype=jnp.bool_),
                realization_dimension=rank,
                retained_window=jnp.asarray(0.0, dtype=final_state.t_prev.dtype),
                tail_bound=jnp.asarray(0.0, dtype=final_state.t_prev.dtype),
                tolerance=jnp.asarray(0.0, dtype=final_state.t_prev.dtype),
                valid=jnp.asarray(True, dtype=jnp.bool_),
                memory_occupancy=rank,
                status=jnp.asarray(0, dtype=jnp.int32),
                memory_id=term.memory_id,
            )
        )
    if evaluator.certified_truncated_delays:
        _, _, trunc_evs, _ = evaluator.evaluate_memory(
            final_state.t_prev,
            final_state.y,
            final_state.history,
            packed_args,
            left=True,
            exp_moments=final_state.exp_moments,
        )
        evidences.extend(trunc_evs)
    return tuple(evidences)


def _delay_solver_provenance(
    solver: AbstractTemporalSolver,
    problem: _DelayProblem,
    dynamic_tracker: StateDependentDiscontinuityTracker | None,
    has_dynamic_delays: bool,
    /,
) -> tuple[str, str]:
    solver_name = type(solver).__name__
    if isinstance(solver, AbstractGeometricSolver):
        solver_id, resolved = solver.solver_id, solver.resolved_method
    else:
        solver_id = solver.solver_id
        if isinstance(problem, NeutralDelayProblem):
            resolved = f"{solver_name}:transformed-neutral-method-of-steps"
        elif problem.stochastic:
            ext = (
                "euler-heun-wiener-path"
                if isinstance(solver, EulerHeun)
                else "euler-maruyama-wiener-path"
            )
            resolved = f"{solver_name}:causal-{ext}"
        elif problem.neutral:
            resolved = f"{solver_name}:causal-neutral-method-of-steps"
        else:
            resolved = f"{solver_name}:causal-retarded-method-of-steps"
    if dynamic_tracker is not None:
        resolved = f"{resolved}:dynamic-discontinuity-tracking"
    elif has_dynamic_delays and not problem.stochastic:
        resolved = f"{resolved}:low-order-state-dependent"
    return solver_id, resolved


def _prepare_single_path_stochastic(
    problem: DelayDifferentialProblem,
    evaluator: _DelayEvaluator,
    solver: AbstractTemporalSolver,
    realization: WienerRealization,
    packed_args: Any,
    /,
    *,
    path_key: Array | None = None,
    path_sign: Array | None = None,
) -> tuple[
    VirtualBrownianTree,
    Array,
    StochasticDelayInterpolationMode,
    StochasticDelayInterpolationContext,
    str,
]:
    """Construct pathwise Brownian tree, sign, and local interpolation context."""
    b_dtype = np.dtype(jnp.empty((), dtype=problem.initial_state.dtype).real.dtype)
    brownian = (
        realization.brownian_tree(dtype=b_dtype)
        if path_key is None
        else realization.brownian_tree(path_key, dtype=b_dtype)
    )
    sign = (
        realization.path_signs.reshape(()).astype(b_dtype)
        if path_sign is None
        else path_sign.astype(b_dtype)
    )
    if isinstance(solver, SRKMK):
        mode: StochasticDelayInterpolationMode = "srkmk"
        extension = "srkmk-wiener-path"
    elif isinstance(solver, EulerHeun):
        mode, extension = "euler_heun", "euler-heun-wiener-path"
    else:
        mode, extension = "euler", "euler-maruyama-wiener-path"
    diff_cb = (
        _FrozenMemoryDiffusionCallback(
            problem.wiener_terms, evaluator, packed_args, sign, problem.noise_shape
        )
        if mode in ("euler_heun", "srkmk")
        else None
    )
    ctx = StochasticDelayInterpolationContext(
        brownian=brownian,
        mode=mode,
        diffusion_fn=diff_cb,
        geometry=problem.state_geometry if mode == "srkmk" else None,
    )
    return brownian, sign, mode, ctx, extension


def _build_rolling_stats(
    history: _DelayHistoryBuffer,
    status: Array,
    history_mode: DelayHistoryMode,
    history_capacity: int,
    /,
    *,
    batched: bool = False,
) -> tuple[dict[str, Any], Array | None]:
    rolling = history if isinstance(history, RollingDelayHistory) else None
    retained = (
        None
        if rolling is None
        else jnp.stack(rolling.retained_interval, axis=-1 if batched else 0)
    )
    stats: dict[str, Any] = {
        "history_mode": history_mode,
        "history_capacity": history_capacity,
        "history_max_occupancy": None if rolling is None else rolling.max_size,
        "num_history_evictions": 0 if rolling is None else rolling.num_evictions,
        "history_capacity_exhausted": (
            rolling.overflowed
            if rolling is not None
            else (status == jnp.int32(TemporalStatus.HISTORY_OVERFLOW))
        ),
        "active_history_bytes": None if rolling is None else rolling.allocated_bytes,
        "retained_history_interval": retained,
    }
    return stats, retained


def _build_stochastic_metadata(
    problem: DelayDifferentialProblem,
    realization: WienerRealization,
    delay_mode: str,
    extension: str,
    history_mode: DelayHistoryMode,
    /,
) -> dict[str, Any]:
    return {
        "problem_id": problem.problem_id,
        "backend": "backend:native",
        "delay_mode": delay_mode,
        "driver_family": "wiener",
        "interpretation": problem.interpretation,
        "noise_id": problem.noise_id,
        "wiener_term_names": tuple(t.name for t in problem.wiener_terms),
        "wiener_term_slices": problem.wiener_term_slices,
        "noise_structures": tuple(t.structure for t in problem.wiener_terms),
        "basis_ids": tuple(t.basis_id for t in problem.wiener_terms),
        "levy_area": realization.levy_area,
        "continuous_extension": extension,
        "history_mode": history_mode,
    }


def _build_discontinuity_stats(
    dyn: DynamicDiscontinuityState | None,
    discontinuities: Array,
    clock_dtype: np.dtype[Any],
    depth: int | None,
    tracking_mode: str,
    /,
) -> tuple[dict[str, Any], Array, Array]:
    tracked_times = dyn.times if dyn is not None else discontinuities
    root_times = dyn.root_times if dyn is not None else jnp.empty((0,), dtype=clock_dtype)
    stats: dict[str, Any] = {
        "discontinuity_depth": depth,
        "num_tracked_discontinuities": (
            dyn.count if dyn is not None else jnp.sum(jnp.isfinite(discontinuities))
        ),
        "num_dynamic_discontinuity_roots": (
            dyn.num_roots if dyn is not None else jnp.int32(0)
        ),
        "dynamic_discontinuity_root_times": root_times,
        "num_internal_discontinuity_restarts": (
            dyn.num_restarts if dyn is not None else jnp.int32(0)
        ),
        "state_dependent_tracking": tracking_mode,
    }
    return stats, tracked_times, root_times


@final
class _FixedStochasticRunSpec(StrictModule):
    problem: DelayDifferentialProblem
    evaluator: _DelayEvaluator
    solver: AbstractTemporalSolver
    controller: AbstractDifferentialStepController
    adjoint: DelayAdjointPolicy
    realization: WienerRealization
    execution_plan: DelayExecutionPlan
    save_ts: Array
    dt_fixed: Array
    discontinuities: Array
    controller_knots: Array
    history_mode: DelayHistoryMode = eqx.field(static=True)
    history_capacity: int = eqx.field(static=True)
    max_steps: int | None = eqx.field(static=True)
    dense: bool = eqx.field(static=True)
    throw: bool = eqx.field(static=True)
    event: DifferentialEvent | None
    exp_terms: tuple[ExponentialConvolutionDelay, ...]
    effective_max_lag: Array | None


def _solve_single_stochastic_fixed_path(
    spec: _FixedStochasticRunSpec,
    y0_packed: Array,
    packed_args: Any,
    disc_schedule: DiscontinuitySchedule,
    maximum_step: Array,
    exp_init: tuple[Array, ...],
    path_key: Array,
    path_sign: Array,
    /,
) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
    problem, evaluator, solver = spec.problem, spec.evaluator, spec.solver
    brownian, sign, stoch_mode, interp_ctx, _ = _prepare_single_path_stochastic(
        problem,
        evaluator,
        solver,
        spec.realization,
        packed_args,
        path_key=path_key,
        path_sign=path_sign,
    )
    cfg = _DelayLoopConfig(
        problem=problem,
        evaluator=evaluator,
        solver=solver,
        controller=spec.controller,
        controller_mode="fixed",
        dt_fixed=spec.dt_fixed,
        t0=problem.t0,
        t1=problem.t1,
        save_ts=spec.save_ts,
        packed_args=packed_args,
        maximum_step=maximum_step,
        discontinuity_schedule=disc_schedule,
        dynamic_tracker=None,
        event=spec.event,
        brownian=brownian,
        path_sign=sign,
        stochastic_mode=stoch_mode,
        neutral_high_order=False,
        lift_exponential=False,
        decision_dtype=np.dtype(problem.t0.dtype),
    )
    st0, buf0 = _initialize_delay_loop(
        cfg,
        y0_packed=y0_packed,
        z0_packed=None,
        exp_moments=exp_init,
        history_mode=spec.history_mode,
        history_capacity=spec.history_capacity,
        maximum_lag=spec.effective_max_lag,
        interpolation_context=interp_ctx,
    )
    return _run_delay_loop(cfg, st0, buf0, spec.adjoint, spec.max_steps)


@eqx.filter_jit
def _run_fixed_stochastic_batch(
    spec: _FixedStochasticRunSpec,
    y0_packed: Array,
    packed_args: Any,
    disc_schedule: DiscontinuitySchedule,
    maximum_step: Array,
    exp_init: tuple[Array, ...],
    flat_keys: Array,
    flat_signs: Array,
    /,
) -> tuple[_DelayLoopState, _DelayLoopBuffers]:
    return jax.vmap(
        lambda k, s: _solve_single_stochastic_fixed_path(
            spec,
            y0_packed,
            packed_args,
            disc_schedule,
            maximum_step,
            exp_init,
            k,
            s,
        )
    )(flat_keys, flat_signs)


def _assemble_fixed_stochastic_solution(
    spec: _FixedStochasticRunSpec,
    final_s: _DelayLoopState,
    states: Array,
    backend_result: Array,
    ev_mask: Any,
    packed_args: Any,
    maximum_step: Array,
    extension: str,
    sample_shape: tuple[int, ...],
    /,
) -> MemoryEquationSolution:
    problem, evaluator, solver = spec.problem, spec.evaluator, spec.solver
    if spec.throw:
        states = eqx.error_if(
            states,
            jnp.any(final_s.status == jnp.int32(TemporalStatus.HISTORY_OVERFLOW)),
            "Rolling delay history exhausted history_capacity before its lag window could be pruned.",
        )
        states = eqx.error_if(
            states,
            jnp.any(~is_temporal_okay(final_s.status)),
            "Stochastic delay solve failed to complete.",
        )
    interp = (
        _build_dense_interpolation(
            evaluator, final_s.history, packed_args, final_s.t_prev, sample_shape
        )
        if spec.dense
        else None
    )
    roll_stats, retained = _build_rolling_stats(
        final_s.history,
        final_s.status,
        spec.history_mode,
        spec.history_capacity,
        batched=bool(sample_shape),
    )
    solver_id, resolved_method = _delay_solver_provenance(solver, problem, None, False)
    diff_evidence = delay_differentiation_evidence(
        spec.adjoint,
        adaptive=False,
        has_event=spec.event is not None,
        stochastic=True,
        maximum_steps=spec.max_steps,
    )
    sd_track = (
        "first-order-pathwise-untracked"
        if problem.has_state_dependent_delays
        else "not-applicable"
    )
    delay_mode = (
        "declared-functional-retarded-stochastic"
        if spec.execution_plan.has_functional_delays
        else "declared-retarded-stochastic"
    )
    return MemoryEquationSolution(
        times=spec.save_ts,
        states=states,
        valid=_valid_values(spec.save_ts, states, sample_ndim=len(sample_shape)),
        interpolation=interp,
        backend_result=backend_result,
        stats={
            "num_steps": final_s.num_steps,
            "num_accepted_steps": final_s.num_accepted,
            "num_rejected_steps": final_s.num_rejected,
            "num_delays": problem.num_delays,
            **roll_stats,
            "discontinuity_depth": 1,
            "num_tracked_discontinuities": jnp.sum(jnp.isfinite(spec.discontinuities)),
            "state_dependent_tracking": sd_track,
            "functional_tracking": (
                "declared-lag-translations"
                if spec.execution_plan.has_functional_delays
                else "not-applicable"
            ),
            "minimum_delay": problem.minimum_delay,
            "stage_time_extent": spec.execution_plan.stage_time_extent,
            "maximum_causal_step": maximum_step,
            "controller_mode": "fixed",
            "continuous_extension": extension,
        },
        event_mask=ev_mask,
        realization=spec.realization,
        state_shape=problem.state_shape,
        solver_name=type(solver).__name__,
        solver_id=solver_id,
        resolved_method=resolved_method,
        metadata={
            **_build_stochastic_metadata(
                problem, spec.realization, delay_mode, extension, spec.history_mode
            ),
            "state_dependent_tracking": sd_track,
            "infinite_memory": spec.execution_plan.has_infinite_memory,
            "distributed_delay_quadrature": _distributed_metadata(problem),
            "functional_delay_contracts": _functional_metadata(problem),
            "state_geometry_id": problem.state_geometry_id,
            "retained_history_interval": retained,
            "differentiation_evidence": diff_evidence,
        },
    )


def _run_stochastic_fixed_delay(
    spec: _FixedStochasticRunSpec, /
) -> MemoryEquationSolution:
    problem, evaluator, solver = spec.problem, spec.evaluator, spec.solver
    y0_packed = jnp.asarray(
        evaluator.state_adapter.pack_state(
            problem.initial_state, owner="Initial delay state"
        )
    )
    packed_args = evaluator.state_adapter.pack_args(problem.args)
    b_dtype = np.dtype(jnp.empty((), dtype=problem.initial_state.dtype).real.dtype)
    sample_shape = spec.realization.sample_shape
    flat_keys = spec.realization.path_keys.reshape(
        (-1,) + tuple(spec.realization.root_key.shape)
    )
    flat_signs = spec.realization.path_signs.reshape((-1,)).astype(b_dtype)
    disc_schedule = _schedule_from_knots(spec.controller_knots, problem.t1)
    maximum_step = (
        spec.execution_plan.minimum_delay / spec.execution_plan.stage_time_extent
    )
    exp_init = tuple(t.initial_moments for t in spec.exp_terms)
    extension = (
        "srkmk-wiener-path"
        if isinstance(solver, SRKMK)
        else "euler-heun-wiener-path"
        if isinstance(solver, EulerHeun)
        else "euler-maruyama-wiener-path"
    )
    if sample_shape:
        final_s, final_b = _run_fixed_stochastic_batch(
            spec,
            y0_packed,
            packed_args,
            disc_schedule,
            maximum_step,
            exp_init,
            flat_keys,
            flat_signs,
        )
        states_packed = final_b.save_ys.reshape(
            sample_shape + (spec.save_ts.shape[0],) + y0_packed.shape
        )
        states = jnp.asarray(
            evaluator.state_adapter.unpack_values(states_packed, len(sample_shape) + 1)
        )
        backend_result = final_s.status.reshape(sample_shape)
        ev_mask = (
            None
            if final_s.event_mask is None
            else jax.tree.map(lambda lf: lf.reshape(sample_shape), final_s.event_mask)
        )
    else:
        final_s, final_b = _solve_single_stochastic_fixed_path(
            spec,
            y0_packed,
            packed_args,
            disc_schedule,
            maximum_step,
            exp_init,
            flat_keys[0],
            flat_signs[0],
        )
        states = jnp.asarray(evaluator.state_adapter.unpack_values(final_b.save_ys, 1))
        backend_result, ev_mask = final_s.status, final_s.event_mask

    return _assemble_fixed_stochastic_solution(
        spec,
        final_s,
        states,
        backend_result,
        ev_mask,
        packed_args,
        maximum_step,
        extension,
        sample_shape,
    )


def _prepare_evaluator(
    problem: _DelayProblem,
    state_adapter: _PreparedStateAdapter,
    exp_terms: tuple[ExponentialConvolutionDelay, ...],
    trunc_terms: tuple[CertifiedTruncatedFunctionalDelay, ...],
    /,
) -> tuple[_DelayEvaluator, Array, Array | None]:
    y0_packed = jnp.asarray(
        state_adapter.pack_state(problem.initial_state, owner="Initial delay state")
    )
    initial_deriv = (
        problem.initial_right_derivative
        if problem.neutral
        else jnp.zeros(problem.tangent_shape, dtype=problem.initial_state.dtype)
    )
    packed_deriv = jnp.asarray(
        state_adapter.pack_tangent(
            initial_deriv, problem.tangent_shape, owner="Initial delay derivative"
        )
    )
    evaluator = _DelayEvaluator(
        delay_terms=problem.delay_terms,
        initial_history=_CoordinateDelayHistory(problem.history, state_adapter),
        initial_derivative=(
            None
            if problem.history_derivative is None
            else _CoordinateDelayDerivative(
                problem.history_derivative, state_adapter, problem.tangent_shape
            )
        ),
        initial_time=problem.t0,
        horizon_end=problem.t1,
        state_shape=problem.state_shape,
        tangent_shape=problem.tangent_shape,
        backend_shape=state_adapter.backend_shape,
        backend_tangent_shape=tuple(packed_deriv.shape),
        geometry=problem.state_geometry,
        state_adapter=state_adapter,
        exponential_delays=exp_terms,
        certified_truncated_delays=trunc_terms,
    )
    z0_packed = (
        jnp.asarray(
            state_adapter.pack_state(
                problem.transformed_initial_state,
                owner="Initial transformed neutral state",
            )
        )
        if isinstance(problem, NeutralDelayProblem)
        else None
    )
    return evaluator, y0_packed, z0_packed


def _build_dynamic_tracker(
    execution_plan: DelayExecutionPlan,
    schedule_lags: Array,
    tracker_times: Array,
    tracker_gens: Array,
    t1: Array,
    tracker_depth: int,
    max_discontinuities: int,
    root_rtol: float,
    root_atol: float,
    max_root_iterations: int,
    /,
) -> tuple[StateDependentDiscontinuityTracker | None, str]:
    dynamic_delays = execution_plan.state_dependent_delays
    if not dynamic_delays:
        return None, "constant-additive-fast-path"
    if tracker_depth <= 0:
        return None, "tracking-disabled-depth-zero"
    tracker = StateDependentDiscontinuityTracker(
        dynamic_delays,
        schedule_lags,
        tracker_times,
        tracker_gens,
        t1,
        depth=tracker_depth,
        capacity=max_discontinuities,
        root_rtol=root_rtol,
        root_atol=root_atol,
        max_root_iterations=max_root_iterations,
    )
    mode = (
        "sign-isolated-nonmonotone-roots"
        if any(not d.monotone_argument for d in dynamic_delays)
        else "high-order-dynamic-roots"
    )
    return tracker, mode


def _throw_if_failed(states: Array, status: Array, /) -> Array:
    states = eqx.error_if(
        states,
        status == jnp.int32(TemporalStatus.HISTORY_OVERFLOW),
        "Delay history exhausted history_capacity before its lag window could be pruned.",
    )
    states = eqx.error_if(
        states,
        status == jnp.int32(TemporalStatus.NONLINEAR_SOLVE_FAILED),
        "Nonlinear recovery or implicit stage solver failed to converge.",
    )
    states = eqx.error_if(
        states,
        status == jnp.int32(TemporalStatus.MAX_STEPS_REACHED),
        "Delay solve reached max_steps before completing the solve interval.",
    )
    return eqx.error_if(
        states,
        ~is_temporal_okay(status),
        "Delay solve terminated with a numerical failure.",
    )


def _deterministic_solution_stats(
    config: _DelayLoopConfig,
    execution_plan: DelayExecutionPlan,
    final_s: _DelayLoopState,
    roll_stats: dict[str, Any],
    disc_stats: dict[str, Any],
    inf_evidence: tuple[InfiniteMemoryEvidence, ...],
    /,
) -> dict[str, Any]:
    problem = config.problem
    neutral_imp = isinstance(problem, NeutralDelayProblem) and (
        problem.implicit_recovery or problem.has_state_dependent_delays
    )
    recovery_mode = (
        "implicit-root"
        if neutral_imp
        else ("explicit" if isinstance(problem, NeutralDelayProblem) else None)
    )
    stats: dict[str, Any] = {
        "num_steps": final_s.num_steps,
        "num_accepted_steps": final_s.num_accepted,
        "num_rejected_steps": final_s.num_rejected,
        "num_nonlinear_iterations": final_s.num_nl,
        "num_linear_iterations": final_s.num_lin,
        "num_delays": problem.num_delays,
        **roll_stats,
        **disc_stats,
        "infinite_memory": execution_plan.has_infinite_memory,
        "functional_tracking": (
            "declared-lag-translations"
            if execution_plan.has_functional_delays
            else "not-applicable"
        ),
        "minimum_delay": problem.minimum_delay,
        "stage_time_extent": execution_plan.stage_time_extent,
        "maximum_causal_step": config.maximum_step,
        "controller_mode": config.controller_mode,
        "initial_derivative_compatible": problem.initial_derivative_compatible,
        "neutral_discontinuity_horizon": problem.t1 if problem.neutral else None,
        "neutral_recovery_mode": recovery_mode,
        "neutral_recovery_solver": (
            type(problem.recovery_solver).__name__ if neutral_imp else None
        ),
        "stage_abscissae": (
            config.solver.stage_abscissae
            if isinstance(config.solver, AbstractGeometricSolver)
            else None
        ),
    }
    if inf_evidence:
        stats["infinite_memory_evidence"] = inf_evidence
    if final_s.exp_moments:
        stats["exponential_moments"] = final_s.exp_moments
    return stats


def _deterministic_solution_metadata(
    problem: _DelayProblem,
    evaluator: _DelayEvaluator,
    execution_plan: DelayExecutionPlan,
    *,
    history_mode: DelayHistoryMode,
    retained: Array | None,
    tracking_mode: str,
    declared_sources: Array,
    tracked_times: Array,
    root_times: Array,
    diff_evidence: Any,
) -> dict[str, Any]:
    if isinstance(problem, NeutralDelayProblem):
        delay_mode = "transformed-neutral"
    elif problem.neutral:
        delay_mode = "declared-neutral"
    elif execution_plan.has_functional_delays:
        delay_mode = "declared-functional-retarded"
    else:
        delay_mode = "declared-retarded"
    init_deriv_time = (
        jnp.where(
            problem.initial_derivative_compatible,
            jnp.asarray(jnp.inf, dtype=problem.t0.dtype),
            problem.t0,
        )
        if problem.neutral
        else None
    )
    return {
        "problem_id": problem.problem_id,
        "backend": "backend:native",
        "state_coordinate_evidence_id": (
            None
            if evaluator.state_adapter.evidence is None
            else evaluator.state_adapter.evidence.evidence_id
        ),
        "delay_mode": delay_mode,
        "state_geometry_id": problem.state_geometry_id,
        "distributed_delay_quadrature": _distributed_metadata(problem),
        "state_dependent_tracking": tracking_mode,
        "declared_discontinuity_sources": declared_sources,
        "tracked_discontinuity_times": tracked_times,
        "dynamic_discontinuity_root_times": root_times,
        "functional_delay_contracts": _functional_metadata(problem),
        "infinite_memory": execution_plan.has_infinite_memory,
        "history_mode": history_mode,
        "retained_history_interval": retained,
        "initial_derivative_source_time": init_deriv_time,
        "initial_derivative_source_active": (
            ~problem.initial_derivative_compatible if problem.neutral else None
        ),
        "initial_left_derivative": problem.initial_left_derivative,
        "initial_right_derivative": problem.initial_right_derivative,
        "initial_derivative_jump": problem.initial_derivative_jump,
        "initial_derivative_compatible": problem.initial_derivative_compatible,
        "differentiation_evidence": diff_evidence,
    }


def _assemble_deterministic_solution(
    config: _DelayLoopConfig,
    execution_plan: DelayExecutionPlan,
    final_s: _DelayLoopState,
    final_b: _DelayLoopBuffers,
    adjoint: DelayAdjointPolicy,
    *,
    history_mode: DelayHistoryMode,
    history_capacity: int,
    max_steps: int | None,
    dense: bool,
    throw: bool,
    depth: int | None,
    declared_sources: Array,
    discontinuities: Array,
    tracking_mode: str,
) -> MemoryEquationSolution:
    problem, evaluator = config.problem, config.evaluator
    states = jnp.asarray(evaluator.state_adapter.unpack_values(final_b.save_ys, 1))
    inf_evidence = _build_infinite_memory_evidence(evaluator, final_s, config.packed_args)
    trunc_failed = (
        jnp.any(jnp.stack([~ev.valid for ev in inf_evidence]))
        if inf_evidence
        else jnp.asarray(False, dtype=jnp.bool_)
    )
    status = jnp.where(
        trunc_failed & is_temporal_okay(final_s.status),
        temporal_status_array(TemporalStatus.NONFINITE_STATE),
        final_s.status,
    )
    if throw:
        states = _throw_if_failed(states, status)
    interp = (
        _build_dense_interpolation(
            evaluator, final_s.history, config.packed_args, final_s.t_prev, ()
        )
        if dense
        else None
    )
    roll_stats, retained = _build_rolling_stats(
        final_s.history, status, history_mode, history_capacity
    )
    disc_stats, tracked_times, root_times = _build_discontinuity_stats(
        final_s.dynamic_discontinuities,
        discontinuities,
        np.dtype(problem.t0.dtype),
        depth,
        tracking_mode,
    )
    solver_id, resolved_method = _delay_solver_provenance(
        config.solver,
        problem,
        config.dynamic_tracker,
        bool(execution_plan.state_dependent_delays),
    )
    diff_evidence = delay_differentiation_evidence(
        adjoint,
        adaptive=(config.controller_mode == "adaptive"),
        has_event=config.event is not None,
        event_aware=config.event is not None,
        stochastic=False,
        maximum_steps=max_steps,
        neutral=problem.neutral,
        state_dependent=bool(execution_plan.state_dependent_delays),
    )
    stats = _deterministic_solution_stats(
        config, execution_plan, final_s, roll_stats, disc_stats, inf_evidence
    )
    metadata = _deterministic_solution_metadata(
        problem,
        evaluator,
        execution_plan,
        history_mode=history_mode,
        retained=retained,
        tracking_mode=tracking_mode,
        declared_sources=declared_sources,
        tracked_times=tracked_times,
        root_times=root_times,
        diff_evidence=diff_evidence,
    )
    return MemoryEquationSolution(
        times=config.save_ts,
        states=states,
        valid=_valid_values(config.save_ts, states, sample_ndim=0),
        interpolation=interp,
        backend_result=status,
        stats=stats,
        event_mask=final_s.event_mask,
        realization=None,
        state_shape=problem.state_shape,
        solver_name=type(config.solver).__name__,
        solver_id=solver_id,
        resolved_method=resolved_method,
        metadata=metadata,
    )


def _solve_stochastic_branch(
    problem: _DelayProblem,
    evaluator: _DelayEvaluator,
    selected_solver: AbstractTemporalSolver,
    stepsize_controller: _DelayControllerInput,
    resolved_adjoint: DelayAdjointPolicy,
    realization: WienerRealization | None,
    execution_plan: DelayExecutionPlan,
    save_ts: Array,
    *,
    dt0: ArrayLike | None,
    rtol: float,
    atol: float,
    maximum_step: Array,
    discontinuities: Array,
    controller_knots: Array,
    history_mode: DelayHistoryMode,
    history_capacity: int | None,
    history_margin: int,
    max_steps: int | None,
    dense: bool,
    throw: bool,
    event: DifferentialEvent | None,
    exp_terms: tuple[ExponentialConvolutionDelay, ...],
    max_lag: Array | None,
) -> MemoryEquationSolution:
    if not isinstance(problem, DelayDifferentialProblem):
        raise ValueError("Stochastic neutral delay terms are not supported.")
    if isinstance(resolved_adjoint, BacksolveDelayAdjoint):
        raise ValueError(
            "BacksolveDelayAdjoint is not supported for stochastic delay equations; "
            "use CheckpointedDelayAdjoint or FrozenScheduleReplayAdjoint."
        )
    if isinstance(stepsize_controller, AdaptiveStochasticDelayPolicy):
        if event is not None:
            raise ValueError(
                "AdaptiveStochasticDelayPolicy does not support delay events."
            )
        valid_real = _validate_stochastic_realization(
            problem, realization, selected_solver, dt0
        )
        return _solve_stochastic_delay_adaptive(
            problem,
            evaluator,
            selected_solver,
            stepsize_controller,
            valid_real,
            execution_plan,
            save_ts,
            dt0,
            controller_knots,
            history_mode,
            history_capacity,
            dense,
            throw,
        )
    valid_real = _validate_stochastic_realization(
        problem, realization, selected_solver, dt0
    )
    controller, ctrl_mode, dt_fixed = _resolve_delay_controller(
        selected_solver,
        stepsize_controller,
        rtol=rtol,
        atol=atol,
        dt0=dt0,
        maximum_step=maximum_step,
        stochastic=True,
    )
    if dt_fixed is not None and dt0 is None:
        valid_real = _validate_stochastic_realization(
            problem, valid_real, selected_solver, dt_fixed
        )
    cap = _resolve_history_capacity(
        history_mode,
        ctrl_mode,
        max_steps,
        history_capacity,
        history_margin,
        max_lag,
        dt_fixed,
        controller_knots,
        problem.t0,
    )
    if dt_fixed is None:
        raise RuntimeError("Stochastic fixed delay requires dt_fixed.")
    return _run_stochastic_fixed_delay(
        _FixedStochasticRunSpec(
            problem=problem,
            evaluator=evaluator,
            solver=selected_solver,
            controller=controller,
            adjoint=resolved_adjoint,
            realization=valid_real,
            execution_plan=execution_plan,
            save_ts=save_ts,
            dt_fixed=dt_fixed,
            discontinuities=discontinuities,
            controller_knots=controller_knots,
            history_mode=history_mode,
            history_capacity=cap,
            max_steps=max_steps,
            dense=dense,
            throw=throw,
            event=event,
            exp_terms=exp_terms,
            effective_max_lag=max_lag,
        )
    )


@final
class _DelayCorePrep(StrictModule):
    state_adapter: _PreparedStateAdapter
    solver: AbstractTemporalSolver
    plan: DelayExecutionPlan
    adjoint: DelayAdjointPolicy
    evaluator: _DelayEvaluator
    y0_packed: Array
    z0_packed: Array | None
    packed_args: Any
    maximum_step: Array
    exp_terms: tuple[ExponentialConvolutionDelay, ...]
    max_lag: Array | None


def _prepare_delay_core(
    problem: _DelayProblem,
    *,
    execution: DelayExecutionMode,
    history_mode: DelayHistoryMode,
    solver: AbstractTemporalSolver | None,
    adjoint: DelayAdjointPolicy | None,
    max_steps: int | None,
    history_capacity: int | None,
    history_margin: int,
    max_discontinuities: int,
    rtol: float,
    atol: float,
    root_rtol: float,
    root_atol: float,
    max_root_iterations: int,
    dense: bool,
    throw: bool,
    complex_state_policy: ComplexStatePolicy | None,
    state_coordinates: AbstractRealCoordinateMap | None,
    exponential_delays: Sequence[ExponentialConvolutionDelay] = (),
    certified_truncated_delays: Sequence[CertifiedTruncatedFunctionalDelay] = (),
) -> _DelayCorePrep:
    state_adapter = _validate_delay_controls(
        problem,
        dense=dense,
        history_mode=history_mode,
        max_steps=max_steps,
        history_capacity=history_capacity,
        history_margin=history_margin,
        max_discontinuities=max_discontinuities,
        rtol=rtol,
        atol=atol,
        root_rtol=root_rtol,
        root_atol=root_atol,
        max_root_iterations=max_root_iterations,
        throw=throw,
        complex_state_policy=complex_state_policy,
        state_coordinates=state_coordinates,
    )
    exp_terms, trunc_terms, unbounded_override, eff_max_lag = _validate_memory_extensions(
        problem, exponential_delays, certified_truncated_delays
    )
    selected_solver = resolve_delay_solver(problem, solver)
    plan = compile_delay_execution_plan(
        problem,
        selected_solver,
        execution=execution,
        history_mode=history_mode,
        allow_unbounded_override=unbounded_override,
    )
    resolved_adjoint = _validate_delay_adjoint(adjoint, max_steps=max_steps)
    evaluator, y0_packed, z0_packed = _prepare_evaluator(
        problem, state_adapter, exp_terms, trunc_terms
    )
    return _DelayCorePrep(
        state_adapter=state_adapter,
        solver=selected_solver,
        plan=plan,
        adjoint=resolved_adjoint,
        evaluator=evaluator,
        y0_packed=y0_packed,
        z0_packed=z0_packed,
        packed_args=state_adapter.pack_args(problem.args),
        maximum_step=plan.minimum_delay / plan.stage_time_extent,
        exp_terms=exp_terms,
        max_lag=eff_max_lag if unbounded_override else plan.maximum_delay,
    )


def _build_deterministic_loop_config(
    prep: _DelayCorePrep,
    problem: _DelayProblem,
    save_ts: Array,
    controller: AbstractDifferentialStepController,
    ctrl_mode: str,
    dt_init: Array | None,
    controller_knots: Array,
    dynamic_tracker: StateDependentDiscontinuityTracker | None,
    normalized_event: DifferentialEvent | None,
    exp_terms: tuple[ExponentialConvolutionDelay, ...],
    /,
) -> _DelayLoopConfig:
    return _DelayLoopConfig(
        problem=problem,
        evaluator=prep.evaluator,
        solver=prep.solver,
        controller=controller,
        controller_mode=ctrl_mode,
        dt_fixed=dt_init,
        t0=problem.t0,
        t1=problem.t1,
        save_ts=save_ts,
        packed_args=prep.packed_args,
        maximum_step=prep.maximum_step,
        discontinuity_schedule=_schedule_from_knots(controller_knots, problem.t1),
        dynamic_tracker=dynamic_tracker,
        event=normalized_event,
        brownian=None,
        path_sign=None,
        stochastic_mode=None,
        neutral_high_order=isinstance(problem, NeutralDelayProblem)
        and (prep.solver.capabilities.order or 1) > 1,
        lift_exponential=bool(exp_terms)
        and not prep.plan.geometric
        and not isinstance(problem, NeutralDelayProblem),
        decision_dtype=np.dtype(problem.t0.dtype),
    )


def _solve_deterministic_delay(
    prep: _DelayCorePrep,
    problem: _DelayProblem,
    save_ts: Array,
    *,
    stepsize_controller: _DelayControllerInput,
    dt0: ArrayLike | None,
    rtol: float,
    atol: float,
    normalized_event: DifferentialEvent | None,
    history_mode: DelayHistoryMode,
    history_capacity: int | None,
    history_margin: int,
    max_steps: int | None,
    max_discontinuities: int,
    root_rtol: float,
    root_atol: float,
    max_root_iterations: int,
    dense: bool,
    throw: bool,
    exp_terms: tuple[ExponentialConvolutionDelay, ...],
    max_lag: Array | None,
    disc_data: tuple[Array, Array, Array, Array, Array, Array, int | None, int],
) -> MemoryEquationSolution:
    (
        declared_sources,
        controller_knots,
        discontinuities,
        schedule_lags,
        tracker_times,
        tracker_gens,
        depth,
        tracker_depth,
    ) = disc_data
    controller, ctrl_mode, dt_init = _resolve_delay_controller(
        prep.solver,
        stepsize_controller,
        rtol=rtol,
        atol=atol,
        dt0=dt0,
        maximum_step=prep.maximum_step,
        stochastic=False,
    )
    dynamic_tracker, tracking_mode = _build_dynamic_tracker(
        prep.plan,
        schedule_lags,
        tracker_times,
        tracker_gens,
        problem.t1,
        tracker_depth,
        max_discontinuities,
        root_rtol,
        root_atol,
        max_root_iterations,
    )
    cap = _resolve_history_capacity(
        history_mode,
        ctrl_mode,
        max_steps,
        history_capacity,
        history_margin,
        max_lag,
        dt_init,
        controller_knots,
        problem.t0,
    )
    config = _build_deterministic_loop_config(
        prep,
        problem,
        save_ts,
        controller,
        ctrl_mode,
        dt_init,
        controller_knots,
        dynamic_tracker,
        normalized_event,
        exp_terms,
    )
    init_state, init_buffers = _initialize_delay_loop(
        config,
        y0_packed=prep.y0_packed,
        z0_packed=prep.z0_packed,
        exp_moments=tuple(t.initial_moments for t in exp_terms),
        history_mode=history_mode,
        history_capacity=cap,
        maximum_lag=max_lag,
    )
    if isinstance(prep.adjoint, BacksolveDelayAdjoint):
        if max_steps is None:
            raise ValueError("BacksolveDelayAdjoint requires a finite max_steps.")
        final_s, final_b = _solve_delay_backsolve_adjoint(
            config, init_state, init_buffers, prep.adjoint, max_steps
        )
    else:
        final_s, final_b = _run_delay_loop(
            config, init_state, init_buffers, prep.adjoint, max_steps
        )
    return _assemble_deterministic_solution(
        config,
        prep.plan,
        final_s,
        final_b,
        prep.adjoint,
        history_mode=history_mode,
        history_capacity=cap,
        max_steps=max_steps,
        dense=dense,
        throw=throw,
        depth=depth,
        declared_sources=declared_sources,
        discontinuities=discontinuities,
        tracking_mode=tracking_mode,
    )


def _normalize_delay_event(event: NativeEventInput, /) -> DifferentialEvent | None:
    normalized = _normalize_event(event)
    if normalized is not None and any(
        isinstance(condition, SteadyStateCondition)
        for condition in normalized.flat_conditions
    ):
        raise ValueError(
            "SteadyStateCondition is not supported for delay solves: "
            "it requires a history-bound vector field."
        )
    return normalized


def solve_delay(
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    /,
    *,
    save_times: ArrayLike,
    realization: WienerRealization | None = None,
    solver: AbstractTemporalSolver | None = None,
    stepsize_controller: _DelayControllerInput = None,
    adjoint: DelayAdjointPolicy | None = None,
    dt0: ArrayLike | None = None,
    event: NativeEventInput = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    dense: bool = False,
    history_mode: DelayHistoryMode = "full",
    history_capacity: int | None = None,
    history_margin: int = 2,
    max_steps: int | None = 4096,
    initial_discontinuities: ArrayLike | Sequence[float] | None = None,
    discontinuity_depth: int | None = None,
    max_discontinuities: int = 8192,
    root_rtol: float = 1e-10,
    root_atol: float = 1e-12,
    max_root_iterations: int = 64,
    throw: bool = False,
    complex_state_policy: ComplexStatePolicy | None = None,
    state_coordinates: AbstractRealCoordinateMap | None = None,
    exponential_delays: Sequence[ExponentialConvolutionDelay] = (),
    certified_truncated_delays: Sequence[CertifiedTruncatedFunctionalDelay] = (),
) -> MemoryEquationSolution:
    """Solve a retarded, neutral, geometric, or stochastic delay differential equation."""
    prep = _prepare_delay_core(
        problem,
        execution="whole",
        history_mode=history_mode,
        solver=solver,
        adjoint=adjoint,
        max_steps=max_steps,
        history_capacity=history_capacity,
        history_margin=history_margin,
        max_discontinuities=max_discontinuities,
        rtol=rtol,
        atol=atol,
        root_rtol=root_rtol,
        root_atol=root_atol,
        max_root_iterations=max_root_iterations,
        dense=dense,
        throw=throw,
        complex_state_policy=complex_state_policy,
        state_coordinates=state_coordinates,
        exponential_delays=exponential_delays,
        certified_truncated_delays=certified_truncated_delays,
    )
    normalized_event = _normalize_delay_event(event)
    save_ts = validate_save_times(problem.t0, problem.t1, save_times)
    disc_data = _prepare_discontinuity_data(
        problem,
        prep.solver,
        prep.plan.constant_lags,
        initial_discontinuities,
        1 if problem.stochastic and discontinuity_depth is None else discontinuity_depth,
        max_discontinuities,
    )
    if problem.stochastic:
        return _solve_stochastic_branch(
            problem,
            prep.evaluator,
            prep.solver,
            stepsize_controller,
            prep.adjoint,
            realization,
            prep.plan,
            save_ts,
            dt0=dt0,
            rtol=rtol,
            atol=atol,
            maximum_step=prep.maximum_step,
            discontinuities=disc_data[2],
            controller_knots=disc_data[1],
            history_mode=history_mode,
            history_capacity=history_capacity,
            history_margin=history_margin,
            max_steps=max_steps,
            dense=dense,
            throw=throw,
            event=normalized_event,
            exp_terms=prep.exp_terms,
            max_lag=prep.max_lag,
        )
    if realization is not None:
        raise ValueError(
            "Deterministic delay problems do not accept a WienerRealization."
        )
    if isinstance(stepsize_controller, AdaptiveStochasticDelayPolicy):
        raise ValueError(
            "AdaptiveStochasticDelayPolicy requires a stochastic delay problem."
        )
    return _solve_deterministic_delay(
        prep,
        problem,
        save_ts,
        stepsize_controller=stepsize_controller,
        dt0=dt0,
        rtol=rtol,
        atol=atol,
        normalized_event=normalized_event,
        history_mode=history_mode,
        history_capacity=history_capacity,
        history_margin=history_margin,
        max_steps=max_steps,
        max_discontinuities=max_discontinuities,
        root_rtol=root_rtol,
        root_atol=root_atol,
        max_root_iterations=max_root_iterations,
        dense=dense,
        throw=throw,
        exp_terms=prep.exp_terms,
        max_lag=prep.max_lag,
        disc_data=disc_data,
    )


__all__ = ["solve_delay"]
