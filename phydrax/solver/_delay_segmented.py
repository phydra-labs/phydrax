#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast, Literal, TYPE_CHECKING, TypeAlias

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax._strict import StrictModule
from phydrax.typing import PyTree

from .._frozendict import frozendict
from ..linalg import AbstractRealCoordinateMap
from ..stochastic._wiener import WienerRealization
from ._delay import (
    ConstantDelay,
    DelayDifferentialProblem,
    DerivativeDelay,
    DistributedDelay,
    FunctionalDelay,
    NeutralDelayProblem,
)
from ._delay_adjoint import CheckpointedDelayAdjoint, SegmentedDelayAdjoint
from ._delay_discontinuity import (
    constant_discontinuity_schedule,
    DynamicControllerState,
    StateDependentAdaptiveController,
    StateDependentDiscontinuityTracker,
    StateDependentFixedController,
)
from ._delay_history import EmptyDelayHistory, RollingDelayHistory
from ._delay_plan import (
    compile_delay_execution_plan,
    fixed_delay_history_capacity,
    resolve_delay_solver,
)
from ._diffrax_backend import (
    _realized_wiener_path,
    _validated_realization_interval,
)
from ._diffrax_delay_backend import (
    _bind_delay_history,
    _CausalAdaptiveStepSizeController,
    _CausalFixedStepSizeController,
    _CoordinateDelayDerivative,
    _CoordinateDelayHistory,
    _CoordinateDelayInterpolation,
    _DelayVectorField,
    _deterministic_delay_terms,
    _diffrax_time,
    _neutral_discontinuity_times,
    _neutral_vector_field,
    _NeutralInnerState,
    _resolved_discontinuity_depth,
    _underlying_neutral_vector_field,
    solve_diffrax_delay,
)
from ._diffrax_delay_stochastic import (
    _brownian_dense_info,
    _DelayDiffusionVectorField,
    _PathConsistentInterpolationFactory,
    _underlying_control_term,
    _validated_solver as _validated_stochastic_delay_solver,
    _validation_contract,
)
from ._diffrax_state_packing import (
    _prepare_diffrax_state_adapter,
    DiffraxComplexStatePolicy,
)
from ._geometric import AbstractGeometricSolver, SRKMK
from ._memory import MemoryEquationSolution
from ._save_schedule import validate_save_times
from ._segmented_execution import (
    FixedCapacitySegmentEvidence,
    FixedCapacitySegmentPolicy,
)


if TYPE_CHECKING:
    import optimistix as optx
    from diffrax._custom_types import (
        Args,
        BoolScalarLike,
        DenseInfo,
        IntScalarLike,
        RealScalarLike,
        VF,
        Y,
    )


class SegmentedDelayResult(str, Enum):
    """Host-level terminal status for a segmented delay solve."""

    successful = "successful"
    event_occurred = "event_occurred"
    segment_limit_reached = "segment_limit_reached"
    history_capacity_exhausted = "history_capacity_exhausted"
    solver_failure = "solver_failure"


class _RollingRetardedSolverState(StrictModule):
    inner_state: Any
    history: RollingDelayHistory
    error_template: Any
    dense_info_template: Any


if TYPE_CHECKING:
    _RollingStepOutput: TypeAlias = tuple[
        Y, Y | None, DenseInfo, _RollingRetardedSolverState, dfx.RESULTS
    ]
    _RestartableControllerState: TypeAlias = tuple[object, RealScalarLike]
    _ControllerStepOutput: TypeAlias = tuple[
        BoolScalarLike,
        RealScalarLike,
        RealScalarLike,
        BoolScalarLike,
        _RestartableControllerState,
        dfx.RESULTS,
    ]
    _StepSizeFunc: TypeAlias = Callable[
        [PyTree[dfx.AbstractTerm], RealScalarLike, Y, Args], VF
    ]


class _RollingRetardedSolver(dfx.AbstractWrappedSolver):
    """Diffrax wrapper retaining only the declared live lag window."""

    solver: dfx.AbstractSolver  # ty: ignore[incompatible-attribute-override]
    history_capacity: int = eqx.field(static=True)
    maximum_lag: Array

    @property
    def term_structure(  # ty: ignore[incompatible-property-override]
        self,
    ) -> PyTree[type[dfx.AbstractTerm]]:
        return self.solver.term_structure

    @property
    def interpolation_cls(  # ty: ignore[incompatible-property-override]
        self,
    ) -> Callable[..., dfx.AbstractLocalInterpolation]:
        return self.solver.interpolation_cls

    @property
    def term_compatible_contr_kwargs(  # ty: ignore[incompatible-property-override]
        self,
    ) -> PyTree[dict[str, Any]]:
        return self.solver.term_compatible_contr_kwargs

    @property
    def root_finder(self) -> optx.AbstractRootFinder:
        return cast(Any, self.solver).root_finder

    @property
    def root_find_max_steps(self) -> int:
        return cast(Any, self.solver).root_find_max_steps

    @property
    def scan_kind(self) -> Literal["lax", "checkpointed", "bounded"] | None:
        return cast(Any, self.solver).scan_kind

    def order(self, terms: PyTree[dfx.AbstractTerm]) -> int | None:
        return self.solver.order(terms)

    def strong_order(self, terms: PyTree[dfx.AbstractTerm]) -> RealScalarLike | None:
        return self.solver.strong_order(terms)

    def error_order(self, terms: PyTree[dfx.AbstractTerm]) -> RealScalarLike | None:
        return self.solver.error_order(terms)

    def func(
        self, terms: PyTree[dfx.AbstractTerm], t0: RealScalarLike, y0: Y, args: Args
    ) -> VF:
        return self.solver.func(terms, t0, y0, args)

    def init(
        self,
        terms: PyTree[dfx.AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        args: Args,
    ) -> _RollingRetardedSolverState:
        provisional_state = self.solver.init(terms, t0, t1, y0, args)
        _, error_structure, dense_info_structure, _, _ = eqx.filter_eval_shape(
            self.solver.step,
            terms,
            t0,
            t1,
            y0,
            args,
            provisional_state,
            False,
        )

        def zero(value: object) -> object:
            if isinstance(value, jax.ShapeDtypeStruct):
                return jnp.zeros(value.shape, value.dtype)
            return value

        history = RollingDelayHistory.allocate(
            time=_diffrax_time(t0),
            dense_info_structure=dense_info_structure,
            capacity=self.history_capacity,
            interpolation_cls=self.solver.interpolation_cls,
            maximum_lag=self.maximum_lag,
        )
        bound_terms = _bind_delay_history(terms, history)
        inner_state = self.solver.init(bound_terms, t0, t1, y0, args)
        return _RollingRetardedSolverState(
            inner_state=inner_state,
            history=history,
            error_template=jax.tree.map(zero, error_structure),
            dense_info_template=jax.tree.map(zero, dense_info_structure),
        )

    def step(
        self,
        terms: PyTree[dfx.AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        args: Args,
        solver_state: _RollingRetardedSolverState,
        made_jump: BoolScalarLike,
    ) -> _RollingStepOutput:
        def exhausted(_: None) -> _RollingStepOutput:
            return (
                y0,
                solver_state.error_template,
                solver_state.dense_info_template,
                solver_state,
                dfx.RESULTS.internal_error,
            )

        def advance(_: None) -> _RollingStepOutput:
            bound_terms = _bind_delay_history(terms, solver_state.history)
            y1, y_error, dense_info, inner_state, result = self.solver.step(
                bound_terms,
                t0,
                t1,
                y0,
                args,
                solver_state.inner_state,
                made_jump,
            )
            history = solver_state.history.append(
                _diffrax_time(t0), _diffrax_time(t1), dense_info
            )
            state = _RollingRetardedSolverState(
                inner_state=inner_state,
                history=history,
                error_template=solver_state.error_template,
                dense_info_template=solver_state.dense_info_template,
            )
            return y1, y_error, dense_info, state, result

        return jax.lax.cond(solver_state.history.overflowed, exhausted, advance, None)


class _RollingNeutralRetardedSolver(_RollingRetardedSolver):
    """Rolling transformed neutral solver returning physical states."""

    initial_transformed_state: Array

    @property
    def interpolation_cls(
        self,
    ) -> type[dfx.LocalLinearInterpolation]:
        return dfx.LocalLinearInterpolation

    def init(
        self,
        terms: PyTree[dfx.AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        args: Args,
    ) -> _RollingRetardedSolverState:
        dense_info = {"y0": y0, "y1": y0}
        history = RollingDelayHistory.allocate(
            time=_diffrax_time(t0),
            dense_info_structure=dense_info,
            capacity=self.history_capacity,
            interpolation_cls=self.interpolation_cls,
            maximum_lag=self.maximum_lag,
        )
        bound_terms = _bind_delay_history(terms, history)
        solver_state = self.solver.init(
            bound_terms,
            t0,
            t1,
            self.initial_transformed_state,
            args,
        )
        inner = _NeutralInnerState(
            solver_state=solver_state,
            transformed_state=self.initial_transformed_state,
        )
        return _RollingRetardedSolverState(
            inner_state=inner,
            history=history,
            error_template=None,
            dense_info_template=dense_info,
        )

    def step(
        self,
        terms: PyTree[dfx.AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        args: Args,
        solver_state: _RollingRetardedSolverState,
        made_jump: BoolScalarLike,
    ) -> _RollingStepOutput:
        def exhausted(_: None) -> _RollingStepOutput:
            return (
                y0,
                solver_state.error_template,
                solver_state.dense_info_template,
                solver_state,
                dfx.RESULTS.internal_error,
            )

        def advance(_: object) -> _RollingStepOutput:
            bound_terms = _bind_delay_history(terms, solver_state.history)
            inner = solver_state.inner_state
            transformed, y_error, _, next_solver_state, result = self.solver.step(
                bound_terms,
                t0,
                t1,
                inner.transformed_state,
                args,
                inner.solver_state,
                made_jump,
            )
            vector_field = _underlying_neutral_vector_field(bound_terms)
            start, end = _diffrax_time(t0), _diffrax_time(t1)
            y1 = vector_field.recovery.recover(end, transformed, args)
            dense_info = {"y0": y0, "y1": y1}
            history = solver_state.history.append(start, end, dense_info)
            state = _RollingRetardedSolverState(
                inner_state=_NeutralInnerState(
                    solver_state=next_solver_state,
                    transformed_state=transformed,
                ),
                history=history,
                error_template=solver_state.error_template,
                dense_info_template=solver_state.dense_info_template,
            )
            return y1, y_error, dense_info, state, result

        return jax.lax.cond(solver_state.history.overflowed, exhausted, advance, None)


class _RollingStochasticRetardedSolver(_RollingRetardedSolver):
    """Rolling accepted history with the certified Wiener-path local extension."""

    heun: bool = eqx.field(static=True)
    path_key: Array
    path_shape: Any = eqx.field(static=True)
    path_levy_area: type = eqx.field(static=True)
    path_key_impl: Any = eqx.field(static=True)
    geometry: Any

    @property
    def interpolation_cls(
        self,
    ) -> _PathConsistentInterpolationFactory:
        return _PathConsistentInterpolationFactory(
            path_shape=self.path_shape,
            path_levy_area=self.path_levy_area,
            path_key_impl=self.path_key_impl,
            heun=self.heun,
            geometry=self.geometry,
        )

    def _step_with_extension(
        self,
        terms: PyTree[dfx.AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        args: Args,
        inner_state: object,
        made_jump: BoolScalarLike,
    ) -> tuple[Y, Y | None, DenseInfo, object, dfx.RESULTS]:
        y1, y_error, _, next_state, result = self.solver.step(
            terms,
            t0,
            t1,
            y0,
            args,
            inner_state,
            made_jump,
        )
        drift_term, wrapped_diffusion_term = terms.terms
        diffusion_term = _underlying_control_term(wrapped_diffusion_term)
        vector_field = diffusion_term.vector_field
        if not isinstance(vector_field, _DelayDiffusionVectorField):
            raise TypeError("Certified stochastic delay terms require delayed diffusion.")
        dense_info = {
            "y0": y0,
            "drift": jnp.asarray(drift_term.vf(t0, y0, args)),
            "diffusion": vector_field.freeze(_diffrax_time(t0), y0, args),
            **_brownian_dense_info(diffusion_term.control, self.path_key),
        }
        if self.geometry is not None:
            dense_info["y1"] = y1
        return y1, y_error, dense_info, next_state, result

    def init(
        self,
        terms: PyTree[dfx.AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        args: Args,
    ) -> _RollingRetardedSolverState:
        provisional_state = self.solver.init(terms, t0, t1, y0, args)
        _, error_structure, dense_info_structure, _, _ = eqx.filter_eval_shape(
            self._step_with_extension,
            terms,
            t0,
            t1,
            y0,
            args,
            provisional_state,
            False,
        )

        def zero(value: object) -> object:
            if isinstance(value, jax.ShapeDtypeStruct):
                return jnp.zeros(value.shape, value.dtype)
            return value

        history = RollingDelayHistory.allocate(
            time=_diffrax_time(t0),
            dense_info_structure=dense_info_structure,
            capacity=self.history_capacity,
            interpolation_cls=self.interpolation_cls,
            maximum_lag=self.maximum_lag,
        )
        bound_terms = _bind_delay_history(terms, history)
        inner_state = self.solver.init(bound_terms, t0, t1, y0, args)
        return _RollingRetardedSolverState(
            inner_state=inner_state,
            history=history,
            error_template=jax.tree.map(zero, error_structure),
            dense_info_template=jax.tree.map(zero, dense_info_structure),
        )

    def step(
        self,
        terms: PyTree[dfx.AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        args: Args,
        solver_state: _RollingRetardedSolverState,
        made_jump: BoolScalarLike,
    ) -> _RollingStepOutput:
        def exhausted(_: None) -> _RollingStepOutput:
            return (
                y0,
                solver_state.error_template,
                solver_state.dense_info_template,
                solver_state,
                dfx.RESULTS.internal_error,
            )

        def advance(_: None) -> _RollingStepOutput:
            bound_terms = _bind_delay_history(terms, solver_state.history)
            y1, y_error, dense_info, inner_state, result = self._step_with_extension(
                bound_terms,
                t0,
                t1,
                y0,
                args,
                solver_state.inner_state,
                made_jump,
            )
            history = solver_state.history.append(
                _diffrax_time(t0), _diffrax_time(t1), dense_info
            )
            state = _RollingRetardedSolverState(
                inner_state=inner_state,
                history=history,
                error_template=solver_state.error_template,
                dense_info_template=solver_state.dense_info_template,
            )
            return y1, y_error, dense_info, state, result

        return jax.lax.cond(solver_state.history.overflowed, exhausted, advance, None)


class _ItoRollingStochasticRetardedSolver(
    _RollingStochasticRetardedSolver,
    dfx.AbstractItoSolver,
):
    pass


class _StratonovichRollingStochasticRetardedSolver(
    _RollingStochasticRetardedSolver,
    dfx.AbstractStratonovichSolver,
):
    pass


class _RestartableAdaptiveController(dfx.AbstractAdaptiveStepSizeController):
    """Adaptive wrapper retaining the exact next proposal across host windows."""

    controller: dfx.AbstractAdaptiveStepSizeController

    def __init__(self, controller: dfx.AbstractAdaptiveStepSizeController) -> None:
        self.controller = controller

    @property
    def rtol(self) -> RealScalarLike:  # ty: ignore[incompatible-property-override]
        return self.controller.rtol

    @property
    def atol(self) -> RealScalarLike:  # ty: ignore[incompatible-property-override]
        return self.controller.atol

    @property
    def norm(  # ty: ignore[incompatible-property-override]
        self,
    ) -> Callable[[PyTree], RealScalarLike]:
        return self.controller.norm

    def wrap(self, direction: IntScalarLike) -> _RestartableAdaptiveController:
        return _RestartableAdaptiveController(
            cast(dfx.AbstractAdaptiveStepSizeController, self.controller.wrap(direction))
        )

    def init(
        self,
        terms: PyTree[dfx.AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        dt0: RealScalarLike | None,
        args: Args,
        func: _StepSizeFunc,
        error_order: RealScalarLike | None,
    ) -> tuple[RealScalarLike, _RestartableControllerState]:
        next_t1, inner_state = self.controller.init(
            terms, t0, t1, y0, dt0, args, func, error_order
        )
        return next_t1, (inner_state, next_t1 - t0)

    def adapt_step_size(
        self,
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        y1_candidate: Y,
        args: Args,
        y_error: Y | None,
        error_order: RealScalarLike,
        controller_state: _RestartableControllerState,
    ) -> _ControllerStepOutput:
        inner_state, _ = controller_state
        keep, next_t0, next_t1, made_jump, next_inner, result = (
            self.controller.adapt_step_size(
                t0,
                t1,
                y0,
                y1_candidate,
                args,
                y_error,
                error_order,
                inner_state,
            )
        )
        return (
            keep,
            next_t0,
            next_t1,
            made_jump,
            (next_inner, next_t1 - next_t0),
            result,
        )


class _RestartableFixedController(dfx.AbstractStepSizeController):
    """Fixed wrapper retaining the exact jump-clipped proposal across windows."""

    controller: dfx.AbstractStepSizeController

    def __init__(self, controller: dfx.AbstractStepSizeController) -> None:
        self.controller = controller

    def wrap(self, direction: IntScalarLike) -> _RestartableFixedController:
        return _RestartableFixedController(self.controller.wrap(direction))

    def init(
        self,
        terms: PyTree[dfx.AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        dt0: RealScalarLike | None,
        args: Args,
        func: _StepSizeFunc,
        error_order: RealScalarLike | None,
    ) -> tuple[RealScalarLike, _RestartableControllerState]:
        next_t1, inner_state = self.controller.init(
            terms, t0, t1, y0, dt0, args, func, error_order
        )
        return next_t1, (inner_state, next_t1 - t0)

    def adapt_step_size(
        self,
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: Y,
        y1_candidate: Y,
        args: Args,
        y_error: Y | None,
        error_order: RealScalarLike,
        controller_state: _RestartableControllerState,
    ) -> _ControllerStepOutput:
        inner_state, _ = controller_state
        keep, next_t0, next_t1, made_jump, next_inner, result = (
            self.controller.adapt_step_size(
                t0,
                t1,
                y0,
                y1_candidate,
                args,
                y_error,
                error_order,
                inner_state,
            )
        )
        return (
            keep,
            next_t0,
            next_t1,
            made_jump,
            (next_inner, next_t1 - next_t0),
            result,
        )


class DelaySegmentContinuation(StrictModule):
    """Complete restart state at one accepted segmented-solve boundary."""

    time: Array
    state: Array
    solver_state: _RollingRetardedSolverState
    controller_state: Any
    made_jump: Array
    realization: WienerRealization | None
    stats: frozendict[str, Any]
    event_state: Any
    discontinuity_tracker: Any
    problem_id: str = eqx.field(static=True)
    coordinate_id: str = eqx.field(static=True)
    solver_name: str = eqx.field(static=True)
    controller_mode: str = eqx.field(static=True)
    resumable: bool = eqx.field(static=True)

    @property
    def active_history(self) -> RollingDelayHistory:
        return self.solver_state.history


class DelaySegmentArchive(StrictModule):
    """Host archive of finite compiled-segment interpolations."""

    starts: np.ndarray
    ends: np.ndarray
    interpolations: tuple[Any, ...]

    def _scalar(self, time: Array, left: bool, derivative: bool) -> Array:
        side = "left" if left else "right"
        index = jnp.searchsorted(self.ends, time, side=side)
        index = jnp.clip(index, 0, len(self.interpolations) - 1)
        first_query = jnp.clip(time, self.starts[0], self.ends[0])
        value = (
            self.interpolations[0].derivative(first_query, left=left)
            if derivative
            else self.interpolations[0].evaluate(first_query, left=left)
        )
        for position, interpolation in enumerate(self.interpolations[1:], start=1):
            query = jnp.clip(time, self.starts[position], self.ends[position])
            candidate = (
                interpolation.derivative(query, left=left)
                if derivative
                else interpolation.evaluate(query, left=left)
            )
            predicate = index == position
            predicate = jnp.reshape(
                predicate, predicate.shape + (1,) * (candidate.ndim - predicate.ndim)
            )
            value = jnp.where(predicate, candidate, value)
        return value

    def _validated_query(self, query_times: ArrayLike, /) -> Array:
        query = jnp.asarray(query_times)
        if jnp.iscomplexobj(query):
            raise TypeError("Segmented dense query times must be real-valued.")
        if query.size == 0:
            raise ValueError("Segmented dense query times must be non-empty.")
        query = query.astype("float64")
        query = eqx.error_if(
            query,
            ~jnp.all(jnp.isfinite(query)),
            "Segmented dense query times must be finite.",
        )
        return eqx.error_if(
            query,
            jnp.any((query < self.starts[0]) | (query > self.ends[-1])),
            "Segmented dense query lies outside the archived solve interval.",
        )

    @eqx.filter_jit
    def evaluate(self, query_times: ArrayLike, /, *, left: bool = True) -> Array:
        if not isinstance(left, bool):
            raise TypeError("left must be a bool.")
        query = self._validated_query(query_times)
        values = jax.vmap(lambda time: self._scalar(time, left, False))(
            query.reshape((-1,))
        )
        return values.reshape(query.shape + values.shape[1:])

    @eqx.filter_jit
    def derivative(self, query_times: ArrayLike, /, *, left: bool = True) -> Array:
        if not isinstance(left, bool):
            raise TypeError("left must be a bool.")
        query = self._validated_query(query_times)
        values = jax.vmap(lambda time: self._scalar(time, left, True))(
            query.reshape((-1,))
        )
        return values.reshape(query.shape + values.shape[1:])


def _host_bool(value: Any, /) -> bool:
    return bool(np.asarray(jax.device_get(value)))


def _host_scalar(value: Any, /) -> float:
    return float(np.asarray(jax.device_get(value)))


def _accumulated_stats(
    previous: Mapping[str, Any], current: Mapping[str, Any], /
) -> frozendict[str, Any]:
    return frozendict(
        {
            "num_steps": previous.get("num_steps", 0) + current["num_steps"],
            "num_accepted_steps": previous.get("num_accepted_steps", 0)
            + current["num_accepted_steps"],
            "num_rejected_steps": previous.get("num_rejected_steps", 0)
            + current["num_rejected_steps"],
            "num_segments": previous.get("num_segments", 0) + 1,
        }
    )


@dataclass(frozen=True, slots=True)
class _NativeSegmentBoundary:
    time: Array
    host_time: np.ndarray
    state: Any
    solver_state: _RollingRetardedSolverState
    saved_offsets: np.ndarray
    termination: SegmentedDelayResult | None


def _read_native_segment_boundary(
    native: dfx.Solution, /
) -> _NativeSegmentBoundary | None:
    """Read only host scheduling evidence; keep accepted states on device."""
    saved_times = native.ts
    saved_states = native.ys
    if saved_times is None or saved_states is None:
        raise RuntimeError("Diffrax did not return saved segment times and states.")
    final_time = jnp.asarray(saved_times["final"])[0]
    solver_state = native.solver_state
    overflow = (
        (solver_state.history.overflowed, solver_state.history.overflow_time)
        if isinstance(solver_state, _RollingRetardedSolverState)
        else None
    )
    final_host, requested_times, overflow_host, event, success, restart = jax.device_get(
        (
            final_time,
            saved_times["requested"],
            overflow,
            native.result == dfx.RESULTS.event_occurred,
            native.result == dfx.RESULTS.successful,
            native.result == dfx.RESULTS.max_steps_reached,
        )
    )
    if np.isfinite(final_host):
        next_time = final_time
        host_time = np.asarray(final_host)
        next_state = jax.tree.map(lambda leaf: leaf[0], saved_states["final"])
    else:
        # The fallback consumes at most max_steps_per_segment + 1 time knots.
        step_times = np.asarray(jax.device_get(saved_times["steps"]))
        finite_indices = np.flatnonzero(np.isfinite(step_times))
        if not finite_indices.size:
            return None
        last_index = finite_indices[-1].item()
        next_time = jnp.asarray(saved_times["steps"][last_index])
        host_time = np.asarray(step_times[last_index])
        next_state = jax.tree.map(lambda leaf: leaf[last_index], saved_states["steps"])
    if not isinstance(solver_state, _RollingRetardedSolverState) or overflow_host is None:
        raise RuntimeError("Diffrax did not return rolling retarded solver state.")
    overflowed, overflow_time = overflow_host
    if overflowed:
        next_time = solver_state.history.overflow_time
        host_time = np.asarray(overflow_time)
        termination = SegmentedDelayResult.history_capacity_exhausted
    elif event:
        termination = SegmentedDelayResult.event_occurred
    elif success:
        termination = SegmentedDelayResult.successful
    elif restart:
        termination = None
    else:
        termination = SegmentedDelayResult.solver_failure
    saved_offsets = np.flatnonzero(
        np.isfinite(requested_times) & (requested_times <= float(host_time))
    )
    return _NativeSegmentBoundary(
        next_time, host_time, next_state, solver_state, saved_offsets, termination
    )


def _discontinuity_schedule(
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    solver: dfx.AbstractSolver,
    terms: Any,
    initial_discontinuities: ArrayLike | Sequence[float] | None,
    discontinuity_depth: int | None,
    max_discontinuities: int,
    /,
) -> tuple[Array, Array, Array, int]:
    if initial_discontinuities is None:
        declared_sources = (
            jnp.empty((0,), dtype=problem.t0.dtype)
            if problem.neutral
            else problem.t0.reshape((1,))
        )
    else:
        declared_sources = jnp.asarray(
            initial_discontinuities,
            dtype=problem.t0.dtype,
        )
        if declared_sources.ndim != 1:
            raise ValueError("initial_discontinuities must be a rank-1 array or None.")
        if not _host_bool(jnp.all(jnp.isfinite(declared_sources))):
            raise ValueError("initial_discontinuities must be finite.")
    lags = []
    for term in problem.delay_terms:
        if isinstance(term, ConstantDelay):
            lags.append(term.delay)
        elif isinstance(term, DistributedDelay):
            lags.extend(tuple(term.nodes))
        elif isinstance(term, FunctionalDelay):
            lags.extend(tuple(term.discontinuity_lags))
        elif isinstance(term, DerivativeDelay) and isinstance(term.delay, ConstantDelay):
            lags.append(term.delay.delay)
    schedule_lags = (
        jnp.stack(tuple(lags)) if lags else jnp.empty((0,), dtype=problem.t0.dtype)
    )
    if problem.neutral:
        compatibility_source = jnp.where(
            problem.initial_derivative_compatible,
            jnp.asarray(jnp.inf, dtype=problem.t0.dtype),
            problem.t0,
        ).reshape((1,))
        sources = jnp.concatenate((declared_sources, compatibility_source))
        schedule = _neutral_discontinuity_times(
            schedule_lags,
            sources,
            problem.t1,
            max_discontinuities=max_discontinuities,
        )
        tracker_times = sources
        tracker_generations = jnp.zeros(sources.shape, dtype=jnp.int32)
        depth = max_discontinuities
    else:
        depth = _resolved_discontinuity_depth(
            solver,
            terms,
            discontinuity_depth,
        )
        schedule, generations = constant_discontinuity_schedule(
            schedule_lags,
            declared_sources,
            depth=depth,
            max_discontinuities=max_discontinuities,
        )
        tracker_times = schedule
        tracker_generations = generations
    controller_schedule = jnp.sort(
        jnp.where(
            (schedule > problem.t0) & (schedule < problem.t1),
            schedule,
            jnp.asarray(jnp.inf, dtype=problem.t0.dtype),
        )
    )
    return controller_schedule, tracker_times, tracker_generations, depth


def _bounded_delay_segment_evidence(
    policy: FixedCapacitySegmentPolicy,
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    accepted_steps: Array,
    event_count: Array,
    /,
) -> FixedCapacitySegmentEvidence:
    count = jnp.where(
        accepted_steps > 0,
        (accepted_steps + policy.maximum_steps_per_segment - 1)
        // policy.maximum_steps_per_segment,
        1,
    ).astype(jnp.int32)
    indices = jnp.arange(policy.maximum_segments, dtype=jnp.int32)
    active = indices < jnp.minimum(count, policy.maximum_segments)
    span = problem.t1 - problem.t0
    denominator = jnp.maximum(count, 1).astype(span.dtype)
    starts = problem.t0 + span * indices.astype(span.dtype) / denominator
    ends = problem.t0 + span * (indices + 1).astype(span.dtype) / denominator
    starts = jnp.where(active, starts, 0)
    ends = jnp.where(active, jnp.minimum(ends, problem.t1), 0)
    remaining = jnp.maximum(
        accepted_steps - indices * policy.maximum_steps_per_segment, 0
    )
    step_counts = jnp.where(
        active,
        jnp.minimum(remaining, policy.maximum_steps_per_segment),
        0,
    ).astype(jnp.int32)
    event_counts = jnp.zeros((policy.maximum_segments,), dtype=jnp.int32)
    event_counts = event_counts.at[
        jnp.maximum(jnp.minimum(count, policy.maximum_segments) - 1, 0)
    ].set(event_count)
    exceeded = (count > policy.maximum_segments) | (event_count > policy.maximum_events)
    return FixedCapacitySegmentEvidence(
        starts,
        ends,
        step_counts,
        event_counts,
        active,
        jnp.minimum(count, policy.maximum_segments),
        jnp.where(exceeded, policy.failure, 0).astype(jnp.int32),
        exceeded,
        policy.policy_id,
    )


@dataclass(frozen=True, slots=True)
class _SegmentedDelayExecution:
    state_adapter: Any
    maximum_lag: Any
    realization: WienerRealization | None
    solve_start: Any
    solve_end: Any
    solver: Any
    heun: bool
    plan: Any
    adjoint: Any


def _solve_bounded_segmented_delay(
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    *,
    save_times: ArrayLike,
    solver: Any | None,
    stepsize_controller: Any | None,
    adjoint: Any | None,
    dt0: ArrayLike | None,
    event: Any | None,
    rtol: float,
    atol: float,
    dense: bool,
    history_capacity: int | None,
    history_margin: int,
    max_steps_per_segment: int,
    realization: WienerRealization | None,
    initial_discontinuities: ArrayLike | Sequence[float] | None,
    discontinuity_depth: int | None,
    max_discontinuities: int,
    root_rtol: float,
    root_atol: float,
    max_root_iterations: int,
    throw: bool,
    complex_state_policy: DiffraxComplexStatePolicy | None,
    state_coordinates: AbstractRealCoordinateMap | None,
    continuation: DelaySegmentContinuation | None,
    segment_policy: FixedCapacitySegmentPolicy | None,
) -> MemoryEquationSolution:
    if not isinstance(adjoint, SegmentedDelayAdjoint):
        raise TypeError(
            "Compiled segmented execution requires SegmentedDelayAdjoint or an explicit FixedCapacitySegmentPolicy."
        )
    if continuation is not None:
        raise ValueError("Segmented adjoint replay does not accept a continuation state.")
    if dense:
        raise ValueError("Segmented adjoint replay does not support dense output.")
    replay = solve_diffrax_delay(
        problem,
        save_times=save_times,
        solver=solver,
        stepsize_controller=stepsize_controller,
        adjoint=adjoint,
        dt0=dt0,
        event=event,
        rtol=rtol,
        atol=atol,
        dense=False,
        history_mode="rolling",
        history_capacity=(
            history_capacity
            if history_capacity is not None
            else max_steps_per_segment * adjoint.max_segments + history_margin + 2
        ),
        history_margin=history_margin,
        max_steps=max_steps_per_segment * adjoint.max_segments,
        realization=realization,
        initial_discontinuities=initial_discontinuities,
        discontinuity_depth=discontinuity_depth,
        max_discontinuities=max_discontinuities,
        root_rtol=root_rtol,
        root_atol=root_atol,
        max_root_iterations=max_root_iterations,
        throw=throw,
        complex_state_policy=complex_state_policy,
        state_coordinates=state_coordinates,
    )
    event_count = (
        jnp.asarray(0, dtype=jnp.int32)
        if replay.event_mask is None
        else jnp.sum(jnp.asarray(replay.event_mask, dtype=jnp.int32))
    )
    evidence = (
        None
        if segment_policy is None
        else _bounded_delay_segment_evidence(
            segment_policy,
            problem,
            jnp.asarray(replay.stats["num_accepted_steps"], dtype=jnp.int32),
            event_count,
        )
    )
    execution_mode = (
        "segmented-adjoint-replay"
        if segment_policy is None
        else "fixed-capacity-segmented"
    )
    return MemoryEquationSolution(
        times=replay.times,
        states=replay.states,
        valid=replay.valid
        & (jnp.asarray(True) if evidence is None else ~evidence.capacity_exceeded),
        interpolation=None,
        backend_result=replay.backend_result,
        stats={
            **dict(replay.stats),
            "execution_mode": execution_mode,
            "max_steps_per_segment": max_steps_per_segment,
            "max_segments": adjoint.max_segments,
            "segment_evidence": evidence,
        },
        event_mask=replay.event_mask,
        realization=replay.realization,
        state_shape=replay.state_shape,
        solver_name=replay.solver_name,
        solver_id=f"{replay.solver_id}:{execution_mode}",
        resolved_method=f"{replay.resolved_method}:{execution_mode}",
        metadata={
            **dict(replay.metadata),
            "execution_mode": execution_mode,
            "adjoint": "SegmentedDelayAdjoint",
            "segment_policy_id": (
                None if segment_policy is None else segment_policy.policy_id
            ),
        },
    )


def _prepare_segmented_delay_execution(
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    *,
    solver: Any | None,
    adjoint: Any | None,
    dt0: ArrayLike | None,
    dense: bool,
    throw: bool,
    max_steps_per_segment: int,
    max_segments: int | None,
    max_discontinuities: int,
    root_rtol: float,
    root_atol: float,
    max_root_iterations: int,
    history_margin: int,
    realization: WienerRealization | None,
    discontinuity_depth: int | None,
    complex_state_policy: DiffraxComplexStatePolicy | None,
    state_coordinates: AbstractRealCoordinateMap | None,
) -> _SegmentedDelayExecution:
    state_adapter = _prepare_diffrax_state_adapter(
        problem.initial_state,
        complex_state_policy,
        state_coordinates,
        problem.state_geometry,
    )
    if not isinstance(dense, bool) or not isinstance(throw, bool):
        raise TypeError("dense and throw must be bool values.")
    if (
        not isinstance(max_steps_per_segment, int)
        or isinstance(max_steps_per_segment, bool)
        or max_steps_per_segment <= 0
    ):
        raise ValueError("max_steps_per_segment must be a positive integer.")
    if max_segments is not None and (
        not isinstance(max_segments, int)
        or isinstance(max_segments, bool)
        or max_segments <= 0
    ):
        raise ValueError("max_segments must be a positive integer or None.")
    if (
        not isinstance(max_discontinuities, int)
        or isinstance(max_discontinuities, bool)
        or max_discontinuities <= 0
    ):
        raise ValueError("max_discontinuities must be a positive integer.")
    if root_rtol < 0.0 or root_atol <= 0.0:
        raise ValueError("root_rtol must be nonnegative and root_atol positive.")
    if (
        not isinstance(max_root_iterations, int)
        or isinstance(max_root_iterations, bool)
        or max_root_iterations <= 0
    ):
        raise ValueError("max_root_iterations must be a positive integer.")
    if (
        not isinstance(history_margin, int)
        or isinstance(history_margin, bool)
        or history_margin < 1
    ):
        raise ValueError("history_margin must be a positive integer.")
    maximum_lag = problem.maximum_delay
    if maximum_lag is None:
        raise ValueError(
            "Segmented delay solves require every delay term to declare a finite maximum lag."
        )
    maximum_lag_value = _host_scalar(maximum_lag)
    if not np.isfinite(maximum_lag_value) or maximum_lag_value <= 0.0:
        raise ValueError("The declared maximum delay must be finite and positive.")
    if problem.neutral and discontinuity_depth is not None:
        raise ValueError(
            "Neutral delay solves propagate discontinuities through the full horizon; discontinuity_depth must be None."
        )
    stochastic_execution: tuple[DelayDifferentialProblem, WienerRealization] | None = None
    solve_start = problem.t0
    solve_end = problem.t1
    if problem.stochastic:
        if not isinstance(problem, DelayDifferentialProblem):
            raise ValueError("Stochastic neutral delay terms are not supported.")
        if realization is None:
            raise ValueError("Stochastic segmented delay requires a WienerRealization.")
        if not isinstance(realization, WienerRealization):
            raise TypeError("realization must be a WienerRealization or None.")
        stochastic_execution = (problem, realization)
        if realization.sample_shape:
            raise ValueError(
                "Segmented stochastic delay currently requires a scalar realization."
            )
        if dt0 is None:
            raise ValueError("Stochastic segmented delay requires an explicit dt0.")
        if problem.neutral:
            raise ValueError("Stochastic neutral delay terms are not supported.")
        if discontinuity_depth not in (None, 1):
            raise ValueError(
                "Fixed-step stochastic segmented delay requires discontinuity_depth=1 or None."
            )
        selected_solver = resolve_delay_solver(problem, solver)
        heun = problem.interpretation == "stratonovich"
        solve_start, solve_end = _validated_realization_interval(
            _validation_contract(problem), realization
        )
        if _host_scalar(jnp.abs(jnp.asarray(dt0))) <= _host_scalar(realization.tolerance):
            raise ValueError(
                "WienerRealization tolerance must be strictly smaller than dt0."
            )
    else:
        if realization is not None:
            raise ValueError("realization is only valid for stochastic delay problems.")
        if isinstance(problem, NeutralDelayProblem):
            selected_solver = dfx.Euler() if solver is None else solver
            if type(selected_solver) is not dfx.Euler:
                raise ValueError(
                    "NeutralDelayProblem execution currently requires diffrax.Euler."
                )
        else:
            selected_solver = resolve_delay_solver(problem, solver)
        heun = False
    execution_plan = compile_delay_execution_plan(
        problem,
        selected_solver,
        execution="segmented",
        history_mode="rolling",
    )
    validated_realization = None
    if stochastic_execution is not None:
        stochastic_problem, validated_realization = stochastic_execution
        selected_solver, heun = _validated_stochastic_delay_solver(
            stochastic_problem, selected_solver, validated_realization
        )
    selected_adjoint = CheckpointedDelayAdjoint() if adjoint is None else adjoint
    if isinstance(selected_adjoint, dfx.BacksolveAdjoint):
        raise ValueError("BacksolveAdjoint is not supported for delay equations.")
    return _SegmentedDelayExecution(
        state_adapter,
        maximum_lag,
        validated_realization,
        solve_start,
        solve_end,
        selected_solver,
        heun,
        execution_plan,
        selected_adjoint,
    )


def _prepare_segmented_delay_controller(
    selected_solver: dfx.AbstractSolver,
    stepsize_controller: Any | None,
    maximum_lag: Array,
    maximum_step: Array,
    discontinuities: Array,
    initial_time: Array,
    /,
    *,
    dt0: ArrayLike | None,
    history_capacity: int | None,
    history_margin: int,
    rtol: float,
    atol: float,
) -> tuple[
    _CausalAdaptiveStepSizeController | _CausalFixedStepSizeController,
    Literal["adaptive", "fixed"],
    int,
]:
    """Bind the causal controller and certify the rolling-history window."""
    if stepsize_controller is None:
        base_controller = (
            dfx.PIDController(rtol=float(rtol), atol=float(atol))
            if isinstance(selected_solver, dfx.AbstractAdaptiveSolver)
            else dfx.ConstantStepSize()
        )
    else:
        base_controller = stepsize_controller
    if not isinstance(base_controller, dfx.AbstractStepSizeController):
        raise TypeError("stepsize_controller must be a Diffrax controller.")
    if isinstance(selected_solver, AbstractGeometricSolver):
        if dt0 is None:
            raise ValueError("Geometric segmented delay solvers require an explicit dt0.")
        if not isinstance(base_controller, dfx.ConstantStepSize):
            raise ValueError(
                "Geometric segmented delay solvers require diffrax.ConstantStepSize."
            )
    if isinstance(base_controller, dfx.AbstractAdaptiveStepSizeController):
        if not isinstance(selected_solver, dfx.AbstractAdaptiveSolver):
            raise ValueError("Adaptive controllers require an adaptive Diffrax solver.")
        if history_capacity is None:
            raise ValueError(
                "Adaptive segmented delay solves require an explicit history_capacity per window."
            )
        clipped = (
            base_controller
            if discontinuities.size == 0
            else dfx.ClipStepSizeController(
                base_controller, jump_ts=jax.lax.stop_gradient(discontinuities)
            )
        )
        adaptive = _CausalAdaptiveStepSizeController(clipped, maximum_step)
        controller, mode, capacity = adaptive, "adaptive", history_capacity
    else:
        if not isinstance(base_controller, dfx.ConstantStepSize):
            raise ValueError("Fixed segmented delay solves require ConstantStepSize.")
        if dt0 is None:
            raise ValueError("Fixed segmented delay solves require dt0.")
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
        fixed = _CausalFixedStepSizeController(
            maximum_step=maximum_step, jump_ts=jax.lax.stop_gradient(discontinuities)
        )
        controller, mode, capacity = (
            fixed,
            "fixed",
            required if history_capacity is None else history_capacity,
        )
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
        raise ValueError("history_capacity must be a positive integer.")
    return controller, mode, capacity


def solve_diffrax_delay_segmented(
    problem: DelayDifferentialProblem | NeutralDelayProblem,
    /,
    *,
    save_times: ArrayLike,
    solver: Any | None = None,
    stepsize_controller: Any | None = None,
    adjoint: Any | None = None,
    dt0: ArrayLike | None = None,
    event: Any | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    dense: bool = False,
    history_capacity: int | None = None,
    history_margin: int = 2,
    max_steps_per_segment: int = 256,
    max_segments: int | None = None,
    segment_policy: FixedCapacitySegmentPolicy | None = None,
    continuation: DelaySegmentContinuation | None = None,
    realization: WienerRealization | None = None,
    initial_discontinuities: ArrayLike | Sequence[float] | None = None,
    discontinuity_depth: int | None = None,
    max_discontinuities: int = 8192,
    root_rtol: float = 1e-10,
    root_atol: float = 1e-12,
    max_root_iterations: int = 64,
    throw: bool = False,
    complex_state_policy: DiffraxComplexStatePolicy | None = None,
    state_coordinates: AbstractRealCoordinateMap | None = None,
) -> MemoryEquationSolution:
    """Run host-streamed or explicitly bounded whole-JIT delay segments.

    ``segment_policy=None`` preserves resumable host streaming. An explicit
    :class:`FixedCapacitySegmentPolicy` binds one fixed-shape compiled solve and
    emits canonical active/count/overflow evidence. Dense variable host archives
    remain available only on the unbounded host route.
    """
    if not isinstance(problem, (DelayDifferentialProblem, NeutralDelayProblem)):
        raise TypeError(
            "solve_diffrax_delay_segmented requires a delay differential problem."
        )
    if segment_policy is not None:
        if not isinstance(segment_policy, FixedCapacitySegmentPolicy):
            raise TypeError("segment_policy must be FixedCapacitySegmentPolicy or None.")
        if max_segments is not None and max_segments != segment_policy.maximum_segments:
            raise ValueError("max_segments must match segment_policy.maximum_segments.")
        max_segments = segment_policy.maximum_segments
        max_steps_per_segment = segment_policy.maximum_steps_per_segment
        if adjoint is None:
            adjoint = SegmentedDelayAdjoint(segment_policy.maximum_segments)
    if isinstance(adjoint, SegmentedDelayAdjoint):
        if max_segments is None:
            max_segments = adjoint.max_segments
        elif max_segments != adjoint.max_segments:
            raise ValueError(
                "max_segments must match SegmentedDelayAdjoint.max_segments."
            )
    host_inputs = (problem, save_times, realization, dt0)
    traced = any(
        isinstance(leaf, jax_core.Tracer) for leaf in jax.tree.leaves(host_inputs)
    )
    bounded = segment_policy is not None
    if traced and not bounded and not isinstance(adjoint, SegmentedDelayAdjoint):
        raise TypeError(
            "The segmented host driver cannot be traced; provide an explicit "
            "FixedCapacitySegmentPolicy for compiled execution."
        )
    if traced or bounded:
        return _solve_bounded_segmented_delay(
            problem,
            save_times=save_times,
            solver=solver,
            stepsize_controller=stepsize_controller,
            adjoint=adjoint,
            dt0=dt0,
            event=event,
            rtol=rtol,
            atol=atol,
            dense=dense,
            history_capacity=history_capacity,
            history_margin=history_margin,
            max_steps_per_segment=max_steps_per_segment,
            realization=realization,
            initial_discontinuities=initial_discontinuities,
            discontinuity_depth=discontinuity_depth,
            max_discontinuities=max_discontinuities,
            root_rtol=root_rtol,
            root_atol=root_atol,
            max_root_iterations=max_root_iterations,
            throw=throw,
            complex_state_policy=complex_state_policy,
            state_coordinates=state_coordinates,
            continuation=continuation,
            segment_policy=segment_policy,
        )
    execution = _prepare_segmented_delay_execution(
        problem,
        solver=solver,
        adjoint=adjoint,
        dt0=dt0,
        dense=dense,
        throw=throw,
        max_steps_per_segment=max_steps_per_segment,
        max_segments=max_segments,
        max_discontinuities=max_discontinuities,
        root_rtol=root_rtol,
        root_atol=root_atol,
        max_root_iterations=max_root_iterations,
        history_margin=history_margin,
        realization=realization,
        discontinuity_depth=discontinuity_depth,
        complex_state_policy=complex_state_policy,
        state_coordinates=state_coordinates,
    )
    state_adapter = execution.state_adapter
    maximum_lag = execution.maximum_lag
    validated_realization = execution.realization
    stochastic = validated_realization is not None
    solve_start = execution.solve_start
    solve_end = execution.solve_end
    selected_solver = execution.solver
    heun = execution.heun
    execution_plan = execution.plan
    selected_adjoint = execution.adjoint

    packed_initial = state_adapter.pack_state(
        problem.initial_state,
        owner="Initial segmented delay state",
    )
    initial_computed_derivative = (
        jnp.zeros(problem.tangent_shape, dtype=problem.initial_state.dtype)
        if stochastic or not problem.neutral
        else problem.initial_right_derivative
    )
    packed_derivative = state_adapter.pack_tangent(
        initial_computed_derivative,
        problem.tangent_shape,
        owner="Initial segmented delay derivative",
    )
    real_dtype = jax.tree.leaves(packed_initial)[0].real.dtype
    history_context = _DelayVectorField(
        function=problem.drift,
        initial_history=_CoordinateDelayHistory(problem.history, state_adapter),
        initial_derivative=(
            None
            if problem.history_derivative is None
            else _CoordinateDelayDerivative(
                problem.history_derivative,
                state_adapter,
                problem.tangent_shape,
            )
        ),
        delay_terms=problem.delay_terms,
        initial_time=solve_start,
        state_shape=problem.state_shape,
        tangent_shape=problem.tangent_shape,
        geometry=problem.state_geometry,
        state_adapter=state_adapter,
        backend_shape=state_adapter.backend_shape,
        backend_tangent_shape=tuple(packed_derivative.shape),
        computed_history=EmptyDelayHistory(
            packed_initial,
            packed_derivative,
        ),
    )
    if validated_realization is not None:
        brownian, path_sign = _realized_wiener_path(
            validated_realization,
            validated_realization.path_keys,
            validated_realization.path_signs,
            real_dtype,
        )
        diffusion_field = _DelayDiffusionVectorField(
            context=history_context,
            terms=problem.wiener_terms,
            path_sign=path_sign,
            state_shape=problem.state_shape,
            state_adapter=state_adapter,
        )
        terms = dfx.MultiTerm(
            dfx.ODETerm(history_context),
            dfx.ControlTerm(diffusion_field, brownian),
        )
    elif isinstance(problem, NeutralDelayProblem):
        vector_field = _neutral_vector_field(problem, history_context)
        terms = dfx.ODETerm(vector_field)
    else:
        vector_field = history_context
        terms = _deterministic_delay_terms(selected_solver, vector_field)
    (
        discontinuities,
        tracker_initial_times,
        tracker_initial_generations,
        depth,
    ) = _discontinuity_schedule(
        problem,
        selected_solver,
        terms,
        initial_discontinuities,
        discontinuity_depth,
        max_discontinuities,
    )
    stage_time_extent = execution_plan.stage_time_extent
    maximum_step = execution_plan.minimum_delay / stage_time_extent

    controller, controller_mode, resolved_capacity = _prepare_segmented_delay_controller(
        selected_solver,
        stepsize_controller,
        maximum_lag,
        maximum_step,
        discontinuities,
        problem.t0,
        dt0=dt0,
        history_capacity=history_capacity,
        history_margin=history_margin,
        rtol=rtol,
        atol=atol,
    )
    dynamic_tracker = None
    tracking_mode = "constant-additive-fast-path"
    dynamic_delays = execution_plan.state_dependent_delays
    if dynamic_delays and stochastic:
        tracking_mode = "first-order-pathwise-untracked"
    elif dynamic_delays:
        if depth > 0:
            constant_lags = (
                jnp.stack(execution_plan.constant_lags)
                if execution_plan.constant_lags
                else jnp.empty((0,), dtype=problem.t0.dtype)
            )
            dynamic_tracker = StateDependentDiscontinuityTracker(
                dynamic_delays,
                constant_lags,
                tracker_initial_times,
                tracker_initial_generations,
                problem.t1,
                depth=depth,
                capacity=max_discontinuities,
                root_rtol=root_rtol,
                root_atol=root_atol,
                max_root_iterations=max_root_iterations,
            )
            if isinstance(controller, dfx.AbstractAdaptiveStepSizeController):
                controller = StateDependentAdaptiveController(controller, dynamic_tracker)
            else:
                controller = StateDependentFixedController(controller, dynamic_tracker)
            tracking_mode = (
                "sign-isolated-nonmonotone-roots"
                if any(not delay.monotone_argument for delay in dynamic_delays)
                else "high-order-dynamic-roots"
            )
        else:
            tracking_mode = "tracking-disabled-depth-zero"
    if isinstance(controller, dfx.AbstractAdaptiveStepSizeController):
        controller = _RestartableAdaptiveController(controller)
    else:
        controller = _RestartableFixedController(controller)

    if validated_realization is not None:
        stochastic_wrapper = (
            _ItoRollingStochasticRetardedSolver
            if problem.interpretation == "ito"
            else _StratonovichRollingStochasticRetardedSolver
        )
        wrapped_solver = stochastic_wrapper(
            solver=selected_solver,
            history_capacity=resolved_capacity,
            maximum_lag=jnp.asarray(maximum_lag),
            heun=heun,
            path_key=validated_realization.path_keys,
            path_shape=brownian.shape,
            path_levy_area=brownian.levy_area,
            path_key_impl=jr.key_impl(validated_realization.path_keys),
            geometry=(
                selected_solver.geometry if isinstance(selected_solver, SRKMK) else None
            ),
        )
    elif isinstance(problem, NeutralDelayProblem):
        wrapped_solver = _RollingNeutralRetardedSolver(
            solver=selected_solver,
            history_capacity=resolved_capacity,
            maximum_lag=jnp.asarray(maximum_lag),
            initial_transformed_state=state_adapter.pack_state(
                problem.transformed_initial_state,
                owner="Initial segmented neutral transformed state",
            ),
        )
    else:
        wrapped_solver = _RollingRetardedSolver(
            solver=selected_solver,
            history_capacity=resolved_capacity,
            maximum_lag=jnp.asarray(maximum_lag),
        )
    execution_coordinate_id = (
        f"native:{state_adapter.public_dtype}:{state_adapter.backend_shape}"
        if state_adapter.evidence is None
        else state_adapter.evidence.evidence_id
    )
    if continuation is not None:
        if not isinstance(continuation, DelaySegmentContinuation):
            raise TypeError("continuation must be a DelaySegmentContinuation or None.")
        if not continuation.resumable:
            raise ValueError(
                "This continuation is terminal and cannot be resumed; event-terminated "
                "history is visibility-capped at its root."
            )
        if continuation.coordinate_id != execution_coordinate_id:
            raise ValueError(
                "Continuation real-coordinate identity does not match this solve."
            )
    start_time = solve_start if continuation is None else continuation.time
    times = validate_save_times(start_time, solve_end, save_times)
    states = jax.tree.map(
        lambda leaf: jnp.zeros((times.size,) + leaf.shape, dtype=leaf.dtype),
        packed_initial,
    )
    pending = np.ones(times.shape, dtype=np.bool_)
    packed_args = state_adapter.pack_args(problem.args)
    packed_event = state_adapter.wrap_event(event)

    if continuation is None:
        current_time = solve_start
        current_state = packed_initial
        solver_state = None
        controller_state = None
        made_jump = None
        accumulated = frozendict(
            {
                "num_steps": 0,
                "num_accepted_steps": 0,
                "num_rejected_steps": 0,
                "num_segments": 0,
            }
        )
    else:
        if continuation.problem_id != problem.problem_id:
            raise ValueError("Continuation problem identity does not match problem.")
        if continuation.solver_name != type(selected_solver).__name__:
            raise ValueError("Continuation solver identity does not match solver.")
        if continuation.controller_mode != controller_mode:
            raise ValueError("Continuation controller mode does not match controller.")
        if continuation.active_history.capacity != resolved_capacity:
            raise ValueError("Continuation active-history capacity does not match.")
        if continuation.realization is not validated_realization:
            raise ValueError("Continuation Wiener realization identity does not match.")
        current_time = continuation.time
        current_state = continuation.state
        solver_state = continuation.solver_state
        controller_state = continuation.controller_state
        made_jump = continuation.made_jump
        accumulated = continuation.stats

    archive_starts: list[np.ndarray] = []
    archive_ends: list[np.ndarray] = []
    archive_interpolations: list[Any] = []
    event_state = None if continuation is None else continuation.event_state
    final_result = SegmentedDelayResult.solver_failure
    segments_this_call = 0
    native_result: Any = dfx.RESULTS.successful

    host_times, current_host, end_host = jax.device_get((times, current_time, solve_end))
    current_host = np.asarray(current_host)
    solve_end_host = float(end_host)
    while float(current_host) < solve_end_host:
        if max_segments is not None and segments_this_call >= max_segments:
            final_result = SegmentedDelayResult.segment_limit_reached
            break
        pending_requested_indices = np.flatnonzero(
            pending & (host_times >= float(current_host))
        )
        if solver_state is None:
            segment_dt0 = dt0
        else:
            if controller_state is None:
                raise RuntimeError("Continuation controller state is missing.")
            segment_dt0 = controller_state[1]
        native = dfx.diffeqsolve(
            terms,
            wrapped_solver,
            t0=current_time,
            t1=solve_end,
            dt0=segment_dt0,
            y0=current_state,
            args=packed_args,
            saveat=dfx.SaveAt(
                subs={
                    "steps": dfx.SubSaveAt(t0=True, steps=True),
                    "final": dfx.SubSaveAt(t1=True),
                    "requested": dfx.SubSaveAt(
                        ts=times[jnp.asarray(pending_requested_indices)]
                    ),
                },
                dense=True,
                solver_state=True,
                controller_state=True,
                made_jump=True,
            ),
            stepsize_controller=controller,
            adjoint=selected_adjoint,
            event=packed_event,
            max_steps=max_steps_per_segment,
            throw=False,
            solver_state=solver_state,
            controller_state=controller_state,
            made_jump=made_jump,
        )
        boundary = _read_native_segment_boundary(native)
        if boundary is None:
            final_result = SegmentedDelayResult.solver_failure
            native_result = native.result
            break
        solver_state = boundary.solver_state
        accumulated = _accumulated_stats(accumulated, native.stats)
        if boundary.termination is SegmentedDelayResult.history_capacity_exhausted:
            accumulated = frozendict(
                {
                    **accumulated,
                    "num_steps": accumulated["num_steps"] - 1,
                    "num_accepted_steps": accumulated["num_accepted_steps"] - 1,
                }
            )
        segments_this_call += 1

        saved_requested_offsets = boundary.saved_offsets
        if saved_requested_offsets.size:
            requested_indices = pending_requested_indices[saved_requested_offsets]
            indices = jnp.asarray(requested_indices)
            saved_offsets = jnp.asarray(saved_requested_offsets)
            requested_states = jax.tree.map(
                lambda leaf: leaf[saved_offsets], native.ys["requested"]
            )
            states = jax.tree.map(
                lambda storage, values: storage.at[indices].set(values),
                states,
                requested_states,
            )
            pending[requested_indices] = False

        if dense and float(boundary.host_time) > float(current_host):
            archive_starts.append(current_host)
            archive_ends.append(boundary.host_time)
            archive_interpolations.append(jax.device_get(native.interpolation))

        controller_state = native.controller_state
        made_jump = native.made_jump
        event_state = native.event_mask
        native_result = native.result
        current_time = boundary.time
        current_host = boundary.host_time
        current_state = boundary.state

        if boundary.termination is not None:
            final_result = boundary.termination
            break

    if solver_state is None:
        raise RuntimeError("Segmented delay solve produced no continuation state.")
    if final_result is SegmentedDelayResult.event_occurred:
        capped_history = solver_state.history.with_visible_end(current_time)
        solver_state = eqx.tree_at(
            lambda state: state.history,
            solver_state,
            capped_history,
        )
    if controller_state is None:
        raise RuntimeError("Segmented delay solve produced no controller state.")
    inner_controller_state = controller_state[0]
    if isinstance(inner_controller_state, DynamicControllerState):
        dynamic_state = inner_controller_state.discontinuities
        dynamic_root_count = dynamic_state.num_roots
        dynamic_root_times = dynamic_state.root_times
        internal_restarts = dynamic_state.num_restarts
        tracked_discontinuity_count = dynamic_state.count
    else:
        dynamic_state = None
        dynamic_root_count = jnp.asarray(0, dtype=jnp.int32)
        dynamic_root_times = jnp.empty((0,), dtype=problem.t0.dtype)
        internal_restarts = jnp.asarray(0, dtype=jnp.int32)
        tracked_discontinuity_count = jnp.sum(jnp.isfinite(discontinuities))
    continuation_out = DelaySegmentContinuation(
        time=current_time,
        state=current_state,
        solver_state=solver_state,
        controller_state=controller_state,
        made_jump=jnp.asarray(False) if made_jump is None else jnp.asarray(made_jump),
        realization=validated_realization,
        stats=accumulated,
        event_state=event_state,
        discontinuity_tracker=dynamic_state,
        problem_id=problem.problem_id,
        coordinate_id=execution_coordinate_id,
        solver_name=type(selected_solver).__name__,
        controller_mode=controller_mode,
        resumable=final_result is SegmentedDelayResult.segment_limit_reached,
    )
    if throw and final_result not in (
        SegmentedDelayResult.successful,
        SegmentedDelayResult.event_occurred,
        SegmentedDelayResult.segment_limit_reached,
    ):
        if final_result is SegmentedDelayResult.history_capacity_exhausted:
            raise RuntimeError(
                "Segmented delay active history exhausted history_capacity before its lag window could be pruned."
            )
        raise RuntimeError(f"Segmented delay solve failed: {native_result}.")

    interpolation = None
    if dense and archive_interpolations:
        interpolation = DelaySegmentArchive(
            starts=np.stack(tuple(archive_starts)),
            ends=np.stack(tuple(archive_ends)),
            interpolations=tuple(archive_interpolations),
        )
        if state_adapter.active:
            interpolation = _CoordinateDelayInterpolation(
                interpolation,
                state_adapter,
                problem.tangent_shape,
            )
    solver_name = type(selected_solver).__name__
    extension = (
        "srkmk-wiener-path"
        if stochastic and isinstance(selected_solver, SRKMK)
        else "euler-heun-wiener-path"
        if stochastic and heun
        else "euler-maruyama-wiener-path"
        if stochastic
        else None
    )
    if isinstance(selected_solver, AbstractGeometricSolver):
        solver_id = selected_solver.solver_id
        resolved_method = selected_solver.resolved_method
    elif stochastic:
        solver_id = f"solver:diffrax-delay-stochastic:{solver_name}:segmented-retarded"
        resolved_method = f"{solver_name}:segmented-causal-wiener-path"
    elif isinstance(problem, NeutralDelayProblem):
        solver_id = "solver:diffrax-delay:Euler:segmented-transformed-neutral"
        resolved_method = "Euler:segmented-transformed-neutral-method-of-steps"
    else:
        solver_id = f"solver:diffrax-delay:{solver_name}:segmented-retarded"
        resolved_method = f"{solver_name}:segmented-causal-method-of-steps"
    stats = {
        **accumulated,
        "history_capacity": resolved_capacity,
        "num_delays": problem.num_delays,
        "active_history_bytes": continuation_out.active_history.allocated_bytes,
        "history_mode": "rolling",
        "history_max_occupancy": continuation_out.active_history.max_size,
        "num_history_evictions": continuation_out.active_history.num_evictions,
        "history_capacity_exhausted": continuation_out.active_history.overflowed,
        "retained_history_interval": jnp.stack(
            continuation_out.active_history.retained_interval
        ),
        "maximum_delay": maximum_lag,
        "minimum_delay": problem.minimum_delay,
        "stage_time_extent": stage_time_extent,
        "maximum_causal_step": maximum_step,
        "controller_mode": controller_mode,
        "discontinuity_depth": depth,
        "num_tracked_discontinuities": tracked_discontinuity_count,
        "num_dynamic_discontinuity_roots": dynamic_root_count,
        "dynamic_discontinuity_root_times": dynamic_root_times,
        "num_internal_discontinuity_restarts": internal_restarts,
        "state_dependent_tracking": tracking_mode,
        "functional_tracking": (
            "declared-lag-translations"
            if execution_plan.has_functional_delays
            else "not-applicable"
        ),
        "max_steps_per_segment": max_steps_per_segment,
        "continuous_extension": extension,
        "neutral_recovery_mode": (
            "implicit-root"
            if isinstance(problem, NeutralDelayProblem) and problem.implicit_recovery
            else "explicit"
            if isinstance(problem, NeutralDelayProblem)
            else None
        ),
        "neutral_recovery_solver": (
            type(problem.recovery_solver).__name__
            if isinstance(problem, NeutralDelayProblem) and problem.implicit_recovery
            else None
        ),
    }
    return MemoryEquationSolution(
        times=times,
        states=state_adapter.unpack_values(states, 1),
        valid=jnp.asarray(~pending),
        interpolation=interpolation,
        backend_result=final_result,
        stats=stats,
        event_mask=event_state,
        realization=realization,
        state_shape=problem.state_shape,
        solver_name=solver_name,
        solver_id=solver_id,
        resolved_method=resolved_method,
        metadata={
            "problem_id": problem.problem_id,
            "state_dependent_tracking": tracking_mode,
            "dynamic_discontinuity_root_times": dynamic_root_times,
            "backend": "diffrax",
            "delay_mode": (
                "segmented-transformed-neutral"
                if isinstance(problem, NeutralDelayProblem)
                else "segmented-functional-retarded"
                if execution_plan.has_functional_delays
                else "segmented-rolling-retarded"
            ),
            "native_result": native_result,
            "delay_term_types": tuple(
                type(term).__name__ for term in problem.delay_terms
            ),
            "functional_delay_contracts": tuple(
                {
                    "name": term.name,
                    "lag_interval": (term.minimum_delay, term.maximum_delay),
                    "output_kind": term.output_kind,
                    "discontinuity_lags": term.discontinuity_lags,
                }
                for term in problem.delay_terms
                if isinstance(term, FunctionalDelay)
            ),
            "continuation_resumable": continuation_out.resumable,
            "interpretation": problem.interpretation if stochastic else None,
            "driver_family": "wiener" if stochastic else "deterministic",
            "noise_id": problem.noise_id if stochastic else None,
            "realization_id": (
                validated_realization.realization_id
                if validated_realization is not None
                else None
            ),
            "coupling_id": (
                validated_realization.coupling_id
                if validated_realization is not None
                else None
            ),
        },
        continuation=continuation_out,
    )


__all__ = [
    "DelaySegmentArchive",
    "DelaySegmentContinuation",
    "SegmentedDelayResult",
    "fixed_delay_history_capacity",
    "solve_diffrax_delay_segmented",
]
