#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from collections.abc import Callable
from math import isfinite
from typing import Any, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike
from jaxtyping import PyTree

from .._bounds import Bounds
from .._iteration import (
    bind_iteration_scope,
    finalize_iteration,
    initialize_iteration,
    IterationCapabilities,
    IterationCoordinates,
    IterationPhase,
    IterationPlan,
    IterationRecord,
    IterationRuntimeState,
    IterationScope,
    update_iteration,
)
from .._linear_refresh import LinearRefreshState, prepare_refresh_state
from .._strict import StrictModule
from .._tree_math import (
    tree_add_scaled as _tree_add_scaled,
    tree_allfinite as _tree_allfinite,
    tree_inner as _tree_inner,
    tree_negative as _tree_negative,
    tree_norm as _tree_norm,
    tree_where as _tree_where,
    validate_real_inexact_tree as _validate_real_inexact_tree,
)
from ..linalg import (
    AbstractVectorSpace,
    FunctionLinearOperator,
    GeneralizedLSMR,
    IdentityLinearOperator,
    JacobianLinearOperator,
    LeastSquaresProblem as LinearLeastSquaresProblem,
    LinearSolvePolicy,
    LinearSolveStatus,
    OperatorProperties,
    prepare_linearization,
    PreparedLinearization,
    PyTreeSpace,
    ScaledLinearOperator,
    solve as solve_linear,
    TolerancePolicy,
)
from ..typing import checked
from ._iteration import attach_terminal_optimization_iteration
from ._iterative._base import AbstractLeastSquaresMethod
from ._iterative._globalization import armijo_backtracking, ArmijoLineSearch
from ._iterative._types import (
    IterativeStepMetrics,
    LeastSquaresResult,
    NonlinearLeastSquaresProblem,
    OptimizationCapabilities,
    OptimizationDiagnostics,
    OptimizationProvenance,
    OptimizationStatus,
    OptimizationTermination,
)
from ._trust_region import (
    solve_trust_region_subproblem,
    SteihaugToint,
    TrustRegionQuadraticProblem,
)


class LeastSquaresState(StrictModule):
    """Persistent state and exact counters for native least-squares methods."""

    iteration: Array
    initial_optimality_norm: Array
    damping: Array
    accepted_steps: Array
    rejected_steps: Array
    residual_evaluations: Array
    scalar_evaluations: Array
    scalar_gradient_evaluations: Array
    scalar_hvp_evaluations: Array
    jvp_evaluations: Array
    vjp_evaluations: Array
    linear_iterations: Array
    linear_solves: Array
    direction_fallbacks: Array
    setup_refreshes: Array
    numeric_refreshes: Array
    linear_refresh_state: LinearRefreshState | None
    metrics: IterativeStepMetrics

    def __init__(
        self,
        *,
        iteration: Any = 0,
        initial_optimality_norm: Any = jnp.nan,
        damping: Any = 0.0,
        accepted_steps: Any = 0,
        rejected_steps: Any = 0,
        residual_evaluations: Any = 0,
        scalar_evaluations: Any = 0,
        scalar_gradient_evaluations: Any = 0,
        scalar_hvp_evaluations: Any = 0,
        jvp_evaluations: Any = 0,
        vjp_evaluations: Any = 0,
        linear_iterations: Any = 0,
        linear_solves: Any = 0,
        direction_fallbacks: Any = 0,
        setup_refreshes: Any = 0,
        numeric_refreshes: Any = 0,
        linear_refresh_state: LinearRefreshState | None = None,
        metrics: IterativeStepMetrics | None = None,
    ) -> None:
        self.iteration = jnp.asarray(iteration, dtype=jnp.int32)
        self.initial_optimality_norm = jnp.asarray(initial_optimality_norm)
        self.damping = jnp.asarray(damping)
        self.accepted_steps = jnp.asarray(accepted_steps, dtype=jnp.int32)
        self.rejected_steps = jnp.asarray(rejected_steps, dtype=jnp.int32)
        self.residual_evaluations = jnp.asarray(residual_evaluations, dtype=jnp.int32)
        self.scalar_evaluations = jnp.asarray(scalar_evaluations, dtype=jnp.int32)
        self.scalar_gradient_evaluations = jnp.asarray(
            scalar_gradient_evaluations, dtype=jnp.int32
        )
        self.scalar_hvp_evaluations = jnp.asarray(scalar_hvp_evaluations, dtype=jnp.int32)
        self.jvp_evaluations = jnp.asarray(jvp_evaluations, dtype=jnp.int32)
        self.vjp_evaluations = jnp.asarray(vjp_evaluations, dtype=jnp.int32)
        self.linear_iterations = jnp.asarray(linear_iterations, dtype=jnp.int32)
        self.linear_solves = jnp.asarray(linear_solves, dtype=jnp.int32)
        self.setup_refreshes = jnp.asarray(setup_refreshes, dtype=jnp.int32)
        self.numeric_refreshes = jnp.asarray(numeric_refreshes, dtype=jnp.int32)
        if linear_refresh_state is not None and not isinstance(
            linear_refresh_state, LinearRefreshState
        ):
            raise TypeError("linear_refresh_state must be a LinearRefreshState or None.")
        self.linear_refresh_state = linear_refresh_state
        self.direction_fallbacks = jnp.asarray(direction_fallbacks, dtype=jnp.int32)
        self.metrics = IterativeStepMetrics() if metrics is None else metrics


class _ResidualModel(StrictModule):
    residual: PyTree[Array]
    jacobian: JacobianLinearOperator
    gradient: PyTree[Array]
    objective: Array
    optimality_norm: Array

    def __init__(
        self,
        *,
        residual: PyTree[Array],
        jacobian: JacobianLinearOperator,
        gradient: PyTree[Array],
        objective: Array,
        optimality_norm: Array,
    ) -> None:
        self.residual = residual
        self.jacobian = jacobian
        self.gradient = gradient
        self.objective = jnp.asarray(objective)
        self.optimality_norm = jnp.asarray(optimality_norm)


# Levenberg–Marquardt trial loop carry: trial, damping, accepted, candidate
# parameters, candidate objective, accepted step norm, ratio, residual/JVP/VJP
# evaluations, linear iterations, last linear status, usable-step flag,
# finite-trial flag, and the array partition of the linear refresh state.
_LMTrialCarry: TypeAlias = tuple[
    Array,
    Array,
    Array,
    PyTree[Array],
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    LinearRefreshState,
]
# One Levenberg–Marquardt trial outcome: damping, accepted, parameters,
# objective, step norm, ratio, residual/JVP increments, and finite flag.
_LMTrialOutcome: TypeAlias = tuple[
    Array, Array, PyTree[Array], Array, Array, Array, Array, Array, Array
]


def _default_linear_policy() -> LinearSolvePolicy:
    return LinearSolvePolicy(
        GeneralizedLSMR(),
        tolerance=TolerancePolicy(relative=1e-6, absolute=1e-10),
    )


def _usable_inexact_linear_status(status: Any, /) -> Array:
    status_ = jnp.asarray(status, dtype=jnp.int32)
    return (
        (status_ == int(LinearSolveStatus.SUCCESS))
        | (status_ == int(LinearSolveStatus.MAXIMUM_STEPS_REACHED))
        | (status_ == int(LinearSolveStatus.STAGNATION))
        | (status_ == int(LinearSolveStatus.CONDITION_LIMIT_REACHED))
    )


def _prepare_residual_model(
    residual_function: (Callable[[PyTree[Any]], PyTree[Any]] | PreparedLinearization),
    parameters: PyTree[Any],
    /,
) -> _ResidualModel:
    source = PyTreeSpace(parameters)
    if isinstance(residual_function, PreparedLinearization):
        linearization = residual_function
        if not isinstance(linearization.source, AbstractVectorSpace):
            raise TypeError("Prepared residual source must be an AbstractVectorSpace.")
        if not isinstance(linearization.target, AbstractVectorSpace):
            raise TypeError("Prepared residual target must be an AbstractVectorSpace.")
        if not source.compatible(linearization.source):
            raise ValueError(
                "Prepared residual source must match the canonical parameter space."
            )
        linearization.source.validate(parameters)
        source.validate(linearization.point)
        linearization.target.validate(linearization.primal)
    else:
        if not callable(residual_function):
            raise TypeError(
                "Residual model requires a callable or PreparedLinearization."
            )
        linearization = prepare_linearization(
            residual_function,
            parameters,
            source=source,
        )
    jacobian = JacobianLinearOperator(linearization)
    residual = _validate_real_inexact_tree(linearization.primal, name="residual")
    gradient = jacobian.adjoint_mv(residual)
    objective = 0.5 * _tree_inner(residual, residual)
    return _ResidualModel(
        residual=residual,
        jacobian=jacobian,
        gradient=gradient,
        objective=objective,
        optimality_norm=_tree_norm(gradient),
    )


type _ResidualLinearization = Callable[[PyTree[Any]], PreparedLinearization]


def _prepare_point_residual_model(
    residual_function: Callable[[PyTree[Any]], PyTree[Any]],
    parameters: PyTree[Any],
    residual_linearization: _ResidualLinearization | None,
    /,
) -> _ResidualModel:
    if not callable(residual_function):
        raise TypeError("residual_function must be callable.")
    if residual_linearization is None:
        return _prepare_residual_model(residual_function, parameters)
    if not callable(residual_linearization):
        raise TypeError("residual_linearization must be callable or None.")
    linearization = residual_linearization(parameters)
    if not isinstance(linearization, PreparedLinearization):
        raise TypeError("residual_linearization must return PreparedLinearization.")
    return _prepare_residual_model(linearization, parameters)


def _bind_residual_linearization(
    problem: NonlinearLeastSquaresProblem,
    args: Any,
    /,
) -> _ResidualLinearization | None:
    provider = problem.residual_linearization
    if provider is None:
        return None

    def bound(candidate: PyTree[Any]) -> PreparedLinearization:
        return provider(candidate, args)

    return bound


def _linear_least_squares_problem(
    model: _ResidualModel,
    damping: Any | None = None,
    /,
) -> LinearLeastSquaresProblem:
    regularizer = None
    if damping is not None:
        identity = IdentityLinearOperator(model.jacobian.source)
        regularizer = ScaledLinearOperator(identity, jnp.sqrt(damping))
    return LinearLeastSquaresProblem(model.jacobian, regularizer=regularizer)


def _initial_optimality(state: LeastSquaresState, current: Array, /) -> Array:
    return jnp.where(state.iteration == 0, current, state.initial_optimality_norm)


def _converged(
    termination: OptimizationTermination | None,
    initial: Array,
    current: Array,
    /,
) -> Array:
    if termination is None:
        return jnp.asarray(False)
    return current <= termination.optimality_threshold(initial)


def _stagnated(
    termination: OptimizationTermination | None,
    parameters: PyTree[Any],
    step_norm: Array,
    /,
) -> Array:
    if termination is None:
        return jnp.asarray(False)
    return step_norm <= termination.step_threshold(_tree_norm(parameters))


class GaussNewton(AbstractLeastSquaresMethod):
    """Matrix-free Gauss–Newton with direct rectangular linear least squares."""

    linear_policy: LinearSolvePolicy
    line_search: ArmijoLineSearch

    def __init__(
        self,
        *,
        linear_policy: LinearSolvePolicy | None = None,
        line_search: ArmijoLineSearch | None = None,
    ) -> None:
        policy = _default_linear_policy() if linear_policy is None else linear_policy
        search = ArmijoLineSearch() if line_search is None else line_search
        if not isinstance(policy, LinearSolvePolicy):
            raise TypeError("linear_policy must be a LinearSolvePolicy or None.")
        if not isinstance(search, ArmijoLineSearch):
            raise TypeError("line_search must be an ArmijoLineSearch or None.")
        self.linear_policy = policy
        self.line_search = search

    @property
    def method_id(self) -> str:
        return "gauss-newton"

    @property
    def globalization_id(self) -> str:
        return "armijo"

    @property
    def capabilities(self) -> OptimizationCapabilities:
        return OptimizationCapabilities(
            scalar_objective=False,
            residual_objective=True,
            matrix_free=True,
            prepared_refresh=True,
            implicit_differentiation=True,
        )

    def init(self, parameters: PyTree[Any], /) -> LeastSquaresState:
        parameters = _validate_real_inexact_tree(parameters, name="parameters")
        PyTreeSpace(parameters)
        metric_nan = jnp.asarray(jnp.nan, dtype=_tree_norm(parameters).dtype)
        return LeastSquaresState(
            initial_optimality_norm=metric_nan,
            metrics=IterativeStepMetrics(objective=metric_nan),
        )

    def prepare_state(
        self,
        residual_function: Callable[[PyTree[Any]], PyTree[Any]],
        parameters: PyTree[Any],
        /,
        *,
        residual_linearization: _ResidualLinearization | None = None,
    ) -> LeastSquaresState:
        parameters = _validate_real_inexact_tree(parameters, name="parameters")
        model = _prepare_point_residual_model(
            residual_function,
            parameters,
            residual_linearization,
        )
        metric_nan = jnp.asarray(jnp.nan, dtype=model.objective.dtype)
        _, refresh_state = prepare_refresh_state(
            _linear_least_squares_problem(model),
            self.linear_policy,
        )
        return LeastSquaresState(
            initial_optimality_norm=metric_nan,
            residual_evaluations=1,
            vjp_evaluations=1,
            setup_refreshes=1,
            numeric_refreshes=1,
            linear_refresh_state=refresh_state,
            metrics=IterativeStepMetrics(objective=metric_nan),
        )

    @checked
    def step(
        self,
        residual_function: Callable[[PyTree[Any]], PyTree[Any]],
        parameters: PyTree[Any],
        state: LeastSquaresState,
        /,
        *,
        termination: OptimizationTermination | None,
        residual_linearization: _ResidualLinearization | None = None,
    ) -> tuple[PyTree[Any], LeastSquaresState, Array]:
        model = _prepare_point_residual_model(
            residual_function,
            parameters,
            residual_linearization,
        )
        linear_problem = _linear_least_squares_problem(model)
        if state.linear_refresh_state is None:
            prepared, refresh_state = prepare_refresh_state(
                linear_problem,
                self.linear_policy,
            )
            setup_increment = 1
            bind_increment = 1
        else:
            prepared = None
            refresh_state = state.linear_refresh_state
            setup_increment = 0
            bind_increment = 0
        state_with_refresh = eqx.tree_at(
            lambda value: value.linear_refresh_state,
            state,
            refresh_state,
        )
        _, static_state = eqx.partition(state_with_refresh, eqx.is_array)
        initial_optimality = _initial_optimality(state, model.optimality_norm)
        finite_model = (
            jnp.isfinite(model.objective)
            & jnp.isfinite(model.optimality_norm)
            & _tree_allfinite(model.residual)
            & _tree_allfinite(model.gradient)
        )
        converged = _converged(
            termination,
            initial_optimality,
            model.optimality_norm,
        )

        def terminal_step(_: None) -> tuple[PyTree[Array], LeastSquaresState, Array]:
            status = jnp.where(
                finite_model,
                int(OptimizationStatus.SUCCESS),
                int(OptimizationStatus.NONFINITE_EVALUATION),
            )
            metrics = IterativeStepMetrics(
                objective=model.objective,
                optimality_norm=model.optimality_norm,
                accepted=finite_model,
                status=status,
            )
            updated = LeastSquaresState(
                iteration=state.iteration + 1,
                initial_optimality_norm=initial_optimality,
                damping=state.damping,
                accepted_steps=state.accepted_steps,
                rejected_steps=(state.rejected_steps + (~finite_model).astype(jnp.int32)),
                residual_evaluations=state.residual_evaluations + 1,
                jvp_evaluations=state.jvp_evaluations,
                vjp_evaluations=state.vjp_evaluations + 1,
                linear_iterations=state.linear_iterations,
                linear_solves=state.linear_solves,
                setup_refreshes=state.setup_refreshes + setup_increment,
                numeric_refreshes=state.numeric_refreshes + bind_increment,
                linear_refresh_state=refresh_state,
                direction_fallbacks=state.direction_fallbacks,
                metrics=metrics,
            )
            dynamic_updated, _ = eqx.partition(updated, eqx.is_array)
            return parameters, dynamic_updated, model.objective

        def gauss_newton_step(
            _: None,
        ) -> tuple[PyTree[Array], LeastSquaresState, Array]:
            if prepared is None:
                current_prepared, next_refresh_state = refresh_state.refresh(
                    linear_problem
                )
                refresh_increment = 1
            else:
                current_prepared = prepared
                next_refresh_state = refresh_state
                refresh_increment = 0
            linear_result = solve_linear(
                current_prepared,
                _tree_negative(model.residual),
            )
            proposed_direction = linear_result.value
            proposed_directional = _tree_inner(
                model.gradient,
                proposed_direction,
            )
            usable_direction = (
                _usable_inexact_linear_status(linear_result.status)
                & _tree_allfinite(proposed_direction)
                & jnp.isfinite(proposed_directional)
                & (proposed_directional < 0.0)
            )
            direction = _tree_where(
                usable_direction,
                proposed_direction,
                _tree_negative(model.gradient),
            )
            directional = _tree_inner(model.gradient, direction)

            def objective(candidate: PyTree[Array]) -> Array:
                residual = residual_function(candidate)
                return 0.5 * _tree_inner(residual, residual)

            search = armijo_backtracking(
                objective,
                parameters,
                model.objective,
                direction,
                directional,
                step=_tree_add_scaled,
                contains=_tree_allfinite,
                policy=self.line_search,
            )
            accepted = search.accepted
            step_norm = search.rate * _tree_norm(direction)
            status = jnp.where(
                accepted & _stagnated(termination, parameters, step_norm),
                int(OptimizationStatus.STAGNATION),
                jnp.where(
                    accepted,
                    int(OptimizationStatus.ITERATING),
                    jnp.where(
                        search.finite_candidate_seen,
                        int(OptimizationStatus.LINE_SEARCH_FAILED),
                        int(OptimizationStatus.NONFINITE_EVALUATION),
                    ),
                ),
            )
            linear_iterations = jnp.asarray(linear_result.diagnostics.iterations).reshape(
                ()
            )
            metrics = IterativeStepMetrics(
                objective=search.value,
                optimality_norm=model.optimality_norm,
                step_norm=step_norm,
                accepted_step_size=search.rate,
                globalization_evaluations=search.evaluations,
                accepted=accepted,
                linear_iterations=linear_iterations,
                linear_status=linear_result.status,
                direction_fallback=~usable_direction,
                status=status,
            )
            updated = LeastSquaresState(
                iteration=state.iteration + 1,
                initial_optimality_norm=initial_optimality,
                damping=state.damping,
                accepted_steps=state.accepted_steps + accepted.astype(jnp.int32),
                rejected_steps=(state.rejected_steps + (~accepted).astype(jnp.int32)),
                residual_evaluations=(
                    state.residual_evaluations + 1 + search.evaluations
                ),
                jvp_evaluations=(
                    state.jvp_evaluations + linear_result.diagnostics.matvec_count
                ),
                vjp_evaluations=(
                    state.vjp_evaluations
                    + 1
                    + linear_result.diagnostics.adjoint_matvec_count
                ),
                linear_iterations=state.linear_iterations + linear_iterations,
                linear_solves=state.linear_solves + 1,
                setup_refreshes=state.setup_refreshes + setup_increment,
                numeric_refreshes=(
                    state.numeric_refreshes + bind_increment + refresh_increment
                ),
                linear_refresh_state=next_refresh_state,
                direction_fallbacks=(
                    state.direction_fallbacks + (~usable_direction).astype(jnp.int32)
                ),
                metrics=metrics,
            )
            dynamic_updated, _ = eqx.partition(updated, eqx.is_array)
            return search.parameters, dynamic_updated, search.value

        parameters, dynamic_updated, objective = jax.lax.cond(
            (~finite_model) | converged,
            terminal_step,
            gauss_newton_step,
            None,
        )
        return (
            parameters,
            eqx.combine(dynamic_updated, static_state),
            objective,
        )

    @checked
    def step_metrics(self, state: LeastSquaresState, /) -> IterativeStepMetrics:
        return state.metrics

    def solve(
        self,
        problem: NonlinearLeastSquaresProblem,
        initial_parameters: PyTree[Any],
        /,
        *,
        termination: OptimizationTermination,
        args: Any,
        iteration: IterationPlan | None = None,
    ) -> LeastSquaresResult:
        return _solve_least_squares(
            self,
            problem,
            initial_parameters,
            termination=termination,
            args=args,
            iteration=iteration,
        )


class LevenbergMarquardt(AbstractLeastSquaresMethod):
    """Matrix-free damped Gauss–Newton with ratio-based trust control."""

    linear_policy: LinearSolvePolicy
    initial_damping: float = eqx.field(static=True)
    minimum_damping: float = eqx.field(static=True)
    maximum_damping: float = eqx.field(static=True)
    damping_increase: float = eqx.field(static=True)
    damping_decrease: float = eqx.field(static=True)
    acceptance_ratio: float = eqx.field(static=True)
    decrease_ratio: float = eqx.field(static=True)
    increase_ratio: float = eqx.field(static=True)
    maximum_trials: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        linear_policy: LinearSolvePolicy | None = None,
        initial_damping: float = 1e-3,
        minimum_damping: float = 1e-12,
        maximum_damping: float = 1e12,
        damping_increase: float = 2.0,
        damping_decrease: float = 0.5,
        acceptance_ratio: float = 1e-4,
        decrease_ratio: float = 0.75,
        increase_ratio: float = 0.25,
        maximum_trials: int = 12,
    ) -> None:
        policy = _default_linear_policy() if linear_policy is None else linear_policy
        if not isinstance(policy, LinearSolvePolicy):
            raise TypeError("linear_policy must be a LinearSolvePolicy or None.")
        damping_values = (
            float(initial_damping),
            float(minimum_damping),
            float(maximum_damping),
        )
        if any(not isfinite(value) or value <= 0.0 for value in damping_values):
            raise ValueError("Levenberg–Marquardt damping values must be positive.")
        if not damping_values[1] <= damping_values[0] <= damping_values[2]:
            raise ValueError("initial_damping must lie within the damping bounds.")
        increase = float(damping_increase)
        decrease = float(damping_decrease)
        if not isfinite(increase) or increase <= 1.0:
            raise ValueError("damping_increase must be finite and greater than one.")
        if not isfinite(decrease) or not 0.0 < decrease < 1.0:
            raise ValueError("damping_decrease must lie strictly between zero and one.")
        ratios = (
            float(acceptance_ratio),
            float(decrease_ratio),
            float(increase_ratio),
        )
        if any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in ratios):
            raise ValueError("Trust-region ratios must lie in [0, 1].")
        if not ratios[0] <= ratios[2] < ratios[1]:
            raise ValueError(
                "Ratios must satisfy acceptance_ratio <= increase_ratio < decrease_ratio."
            )
        trials = int(maximum_trials)
        if trials < 1:
            raise ValueError("maximum_trials must be positive.")
        self.linear_policy = policy
        self.initial_damping, self.minimum_damping, self.maximum_damping = damping_values
        self.damping_increase = increase
        self.damping_decrease = decrease
        self.acceptance_ratio, self.decrease_ratio, self.increase_ratio = ratios
        self.maximum_trials = trials

    @property
    def method_id(self) -> str:
        return "levenberg-marquardt"

    @property
    def globalization_id(self) -> str:
        return "damped-trust-region"

    @property
    def capabilities(self) -> OptimizationCapabilities:
        return OptimizationCapabilities(
            scalar_objective=False,
            residual_objective=True,
            matrix_free=True,
            prepared_refresh=True,
            implicit_differentiation=True,
        )

    def init(self, parameters: PyTree[Any], /) -> LeastSquaresState:
        parameters = _validate_real_inexact_tree(parameters, name="parameters")
        PyTreeSpace(parameters)
        metric_nan = jnp.asarray(jnp.nan, dtype=_tree_norm(parameters).dtype)
        damping = jnp.asarray(self.initial_damping, dtype=metric_nan.dtype)
        return LeastSquaresState(
            initial_optimality_norm=metric_nan,
            damping=damping,
            metrics=IterativeStepMetrics(objective=metric_nan),
        )

    def prepare_state(
        self,
        residual_function: Callable[[PyTree[Any]], PyTree[Any]],
        parameters: PyTree[Any],
        /,
        *,
        residual_linearization: _ResidualLinearization | None = None,
    ) -> LeastSquaresState:
        parameters = _validate_real_inexact_tree(parameters, name="parameters")
        model = _prepare_point_residual_model(
            residual_function,
            parameters,
            residual_linearization,
        )
        metric_nan = jnp.asarray(jnp.nan, dtype=model.objective.dtype)
        damping = jnp.asarray(self.initial_damping, dtype=model.objective.dtype)
        _, refresh_state = prepare_refresh_state(
            _linear_least_squares_problem(model, damping),
            self.linear_policy,
        )
        return LeastSquaresState(
            initial_optimality_norm=metric_nan,
            damping=damping,
            residual_evaluations=1,
            vjp_evaluations=1,
            setup_refreshes=1,
            numeric_refreshes=1,
            linear_refresh_state=refresh_state,
            metrics=IterativeStepMetrics(objective=metric_nan),
        )

    @checked
    def step(
        self,
        residual_function: Callable[[PyTree[Any]], PyTree[Any]],
        parameters: PyTree[Any],
        state: LeastSquaresState,
        /,
        *,
        termination: OptimizationTermination | None,
        residual_linearization: _ResidualLinearization | None = None,
    ) -> tuple[PyTree[Any], LeastSquaresState, Array]:
        model = _prepare_point_residual_model(
            residual_function,
            parameters,
            residual_linearization,
        )
        if state.linear_refresh_state is None:
            _, refresh_state = prepare_refresh_state(
                _linear_least_squares_problem(model, state.damping),
                self.linear_policy,
            )
            setup_increment = 1
            bind_increment = 1
        else:
            refresh_state = state.linear_refresh_state
            setup_increment = 0
            bind_increment = 0
        state_with_refresh = eqx.tree_at(
            lambda value: value.linear_refresh_state,
            state,
            refresh_state,
        )
        _, static_state = eqx.partition(state_with_refresh, eqx.is_array)
        initial_optimality = _initial_optimality(state, model.optimality_norm)
        finite_model = (
            jnp.isfinite(model.objective)
            & jnp.isfinite(model.optimality_norm)
            & _tree_allfinite(model.residual)
            & _tree_allfinite(model.gradient)
        )
        converged = _converged(
            termination,
            initial_optimality,
            model.optimality_norm,
        )

        def terminal_step(_: None) -> tuple[PyTree[Array], LeastSquaresState, Array]:
            status = jnp.where(
                finite_model,
                int(OptimizationStatus.SUCCESS),
                int(OptimizationStatus.NONFINITE_EVALUATION),
            )
            metrics = IterativeStepMetrics(
                objective=model.objective,
                optimality_norm=model.optimality_norm,
                damping=state.damping,
                accepted=finite_model,
                status=status,
            )
            updated = LeastSquaresState(
                iteration=state.iteration + 1,
                initial_optimality_norm=initial_optimality,
                damping=state.damping,
                accepted_steps=state.accepted_steps,
                rejected_steps=(state.rejected_steps + (~finite_model).astype(jnp.int32)),
                residual_evaluations=state.residual_evaluations + 1,
                jvp_evaluations=state.jvp_evaluations,
                vjp_evaluations=state.vjp_evaluations + 1,
                linear_iterations=state.linear_iterations,
                linear_solves=state.linear_solves,
                setup_refreshes=state.setup_refreshes + setup_increment,
                numeric_refreshes=state.numeric_refreshes + bind_increment,
                linear_refresh_state=refresh_state,
                direction_fallbacks=state.direction_fallbacks,
                metrics=metrics,
            )
            dynamic_updated, _ = eqx.partition(updated, eqx.is_array)
            return parameters, dynamic_updated, model.objective

        def lm_step(_: None) -> tuple[PyTree[Array], LeastSquaresState, Array]:
            dynamic_refresh_state, static_refresh_state = eqx.partition(
                refresh_state,
                eqx.is_array,
            )

            def trial_condition(carry: _LMTrialCarry) -> Array:
                trial, _, accepted, *_ = carry
                return (trial < self.maximum_trials) & (~accepted)

            def trial_body(carry: _LMTrialCarry) -> _LMTrialCarry:
                (
                    trial,
                    damping,
                    _,
                    candidate_parameters,
                    candidate_objective,
                    accepted_step_norm,
                    ratio,
                    residual_evaluations,
                    jvp_evaluations,
                    vjp_evaluations,
                    total_linear_iterations,
                    _,
                    usable_linear_step_seen,
                    finite_trial_seen,
                    dynamic_refresh_state_for_trial,
                ) = carry
                refresh_state_for_trial = eqx.combine(
                    dynamic_refresh_state_for_trial,
                    static_refresh_state,
                )
                current_prepared, current_refresh_state = refresh_state_for_trial.refresh(
                    _linear_least_squares_problem(model, damping)
                )
                linear_result = solve_linear(
                    current_prepared,
                    _tree_negative(model.residual),
                )
                direction = linear_result.value
                directional = _tree_inner(model.gradient, direction)
                usable = (
                    _usable_inexact_linear_status(linear_result.status)
                    & _tree_allfinite(direction)
                    & jnp.isfinite(directional)
                    & (directional < 0.0)
                )

                def evaluate_trial(_: None) -> _LMTrialOutcome:
                    linearized_residual = jax.tree.map(
                        lambda residual, change: residual + change,
                        model.residual,
                        model.jacobian.mv(direction),
                    )
                    predicted = model.objective - 0.5 * _tree_inner(
                        linearized_residual,
                        linearized_residual,
                    )
                    proposed = _tree_add_scaled(parameters, direction, 1.0)
                    proposed_residual = residual_function(proposed)
                    proposed_objective = 0.5 * _tree_inner(
                        proposed_residual,
                        proposed_residual,
                    )
                    actual = model.objective - proposed_objective
                    finite_trial = (
                        _tree_allfinite(proposed)
                        & _tree_allfinite(proposed_residual)
                        & jnp.isfinite(proposed_objective)
                        & jnp.isfinite(predicted)
                    )
                    trial_ratio = jnp.where(
                        finite_trial & (predicted > 0.0),
                        actual / predicted,
                        -jnp.inf,
                    )
                    next_damping = jnp.where(
                        trial_ratio > self.decrease_ratio,
                        jnp.maximum(
                            self.minimum_damping,
                            damping * self.damping_decrease,
                        ),
                        jnp.where(
                            trial_ratio < self.increase_ratio,
                            jnp.minimum(
                                self.maximum_damping,
                                damping * self.damping_increase,
                            ),
                            damping,
                        ),
                    )
                    trial_accepted = finite_trial & (trial_ratio >= self.acceptance_ratio)
                    return (
                        next_damping,
                        trial_accepted,
                        _tree_where(
                            trial_accepted,
                            proposed,
                            candidate_parameters,
                        ),
                        jnp.where(
                            trial_accepted,
                            proposed_objective,
                            candidate_objective,
                        ),
                        jnp.where(
                            trial_accepted,
                            _tree_norm(direction),
                            accepted_step_norm,
                        ),
                        trial_ratio,
                        jnp.asarray(1, dtype=jnp.int32),
                        jnp.asarray(1, dtype=jnp.int32),
                        finite_trial,
                    )

                def reject_linear_step(_: None) -> _LMTrialOutcome:
                    return (
                        jnp.minimum(
                            self.maximum_damping,
                            damping * self.damping_increase,
                        ),
                        jnp.asarray(False),
                        candidate_parameters,
                        candidate_objective,
                        accepted_step_norm,
                        ratio,
                        jnp.asarray(0, dtype=jnp.int32),
                        jnp.asarray(0, dtype=jnp.int32),
                        jnp.asarray(False),
                    )

                (
                    next_damping,
                    accepted,
                    next_parameters,
                    next_objective,
                    next_step_norm,
                    next_ratio,
                    residual_increment,
                    jvp_increment,
                    finite_trial,
                ) = jax.lax.cond(
                    usable,
                    evaluate_trial,
                    reject_linear_step,
                    None,
                )
                linear_iterations = jnp.asarray(
                    linear_result.diagnostics.iterations,
                    dtype=jnp.int32,
                ).reshape(())
                dynamic_current_refresh_state, _ = eqx.partition(
                    current_refresh_state,
                    eqx.is_array,
                )
                return (
                    trial + 1,
                    next_damping,
                    accepted,
                    next_parameters,
                    next_objective,
                    next_step_norm,
                    next_ratio,
                    residual_evaluations + residual_increment,
                    jvp_evaluations
                    + jnp.asarray(
                        linear_result.diagnostics.matvec_count,
                        dtype=jnp.int32,
                    )
                    + jvp_increment,
                    vjp_evaluations
                    + jnp.asarray(
                        linear_result.diagnostics.adjoint_matvec_count,
                        dtype=jnp.int32,
                    ),
                    total_linear_iterations + linear_iterations,
                    jnp.asarray(linear_result.status, dtype=jnp.int32),
                    usable_linear_step_seen | usable,
                    finite_trial_seen | finite_trial,
                    dynamic_current_refresh_state,
                )

            initial_trial = (
                jnp.asarray(0, dtype=jnp.int32),
                state.damping,
                jnp.asarray(False),
                parameters,
                model.objective,
                jnp.zeros_like(model.optimality_norm),
                jnp.full_like(model.objective, jnp.nan),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(-1, dtype=jnp.int32),
                jnp.asarray(False),
                jnp.asarray(False),
                dynamic_refresh_state,
            )
            (
                trials,
                damping,
                accepted,
                candidate_parameters,
                candidate_objective,
                accepted_step_norm,
                ratio,
                trial_residual_evaluations,
                trial_jvp_evaluations,
                trial_vjp_evaluations,
                trial_linear_iterations,
                last_linear_status,
                usable_linear_step_seen,
                finite_trial_seen,
                final_refresh_state,
            ) = jax.lax.while_loop(
                trial_condition,
                trial_body,
                initial_trial,
            )
            final_refresh_state = eqx.combine(
                final_refresh_state,
                static_refresh_state,
            )
            status = jnp.where(
                accepted
                & _stagnated(
                    termination,
                    parameters,
                    accepted_step_norm,
                ),
                int(OptimizationStatus.STAGNATION),
                jnp.where(
                    accepted,
                    int(OptimizationStatus.ITERATING),
                    jnp.where(
                        usable_linear_step_seen,
                        jnp.where(
                            finite_trial_seen,
                            int(OptimizationStatus.TRUST_REGION_FAILED),
                            int(OptimizationStatus.NONFINITE_EVALUATION),
                        ),
                        int(OptimizationStatus.LINEAR_SOLVE_FAILED),
                    ),
                ),
            )
            metrics = IterativeStepMetrics(
                objective=candidate_objective,
                optimality_norm=model.optimality_norm,
                step_norm=accepted_step_norm,
                accepted_step_size=accepted.astype(candidate_objective.dtype),
                globalization_evaluations=trial_residual_evaluations,
                accepted=accepted,
                linear_iterations=trial_linear_iterations,
                linear_status=last_linear_status,
                damping=damping,
                reduction_ratio=ratio,
                status=status,
            )
            updated = LeastSquaresState(
                iteration=state.iteration + 1,
                initial_optimality_norm=initial_optimality,
                damping=damping,
                accepted_steps=state.accepted_steps + accepted.astype(jnp.int32),
                rejected_steps=(state.rejected_steps + (~accepted).astype(jnp.int32)),
                residual_evaluations=(
                    state.residual_evaluations + 1 + trial_residual_evaluations
                ),
                jvp_evaluations=(state.jvp_evaluations + trial_jvp_evaluations),
                vjp_evaluations=(state.vjp_evaluations + 1 + trial_vjp_evaluations),
                linear_iterations=(state.linear_iterations + trial_linear_iterations),
                linear_solves=state.linear_solves + trials,
                setup_refreshes=state.setup_refreshes + setup_increment,
                numeric_refreshes=(state.numeric_refreshes + bind_increment + trials),
                linear_refresh_state=final_refresh_state,
                direction_fallbacks=state.direction_fallbacks,
                metrics=metrics,
            )
            dynamic_updated, _ = eqx.partition(updated, eqx.is_array)
            return candidate_parameters, dynamic_updated, candidate_objective

        parameters, dynamic_updated, objective = jax.lax.cond(
            (~finite_model) | converged,
            terminal_step,
            lm_step,
            None,
        )
        return (
            parameters,
            eqx.combine(dynamic_updated, static_state),
            objective,
        )

    @checked
    def step_metrics(self, state: LeastSquaresState, /) -> IterativeStepMetrics:
        return state.metrics

    def solve(
        self,
        problem: NonlinearLeastSquaresProblem,
        initial_parameters: PyTree[Any],
        /,
        *,
        termination: OptimizationTermination,
        args: Any,
        iteration: IterationPlan | None = None,
    ) -> LeastSquaresResult:
        return _solve_least_squares(
            self,
            problem,
            initial_parameters,
            termination=termination,
            args=args,
            iteration=iteration,
        )


class BoundedResidualFunction(StrictModule):
    """Residual callable carrying the bounds required by one-step methods."""

    function: Any
    bounds: Bounds

    @checked
    def __init__(self, function: Any, bounds: Bounds, /) -> None:
        if not callable(function):
            raise TypeError("function must be callable.")
        self.function = function
        self.bounds = bounds

    def __call__(self, parameters: PyTree[Array]) -> PyTree[Array]:
        return self.function(parameters)


class AbstractBoundedLeastSquaresMethod(AbstractLeastSquaresMethod):
    """Shared complete-solve contract for bound-aware residual methods."""

    subproblem: SteihaugToint
    initial_radius: float = eqx.field(static=True)
    maximum_radius: float = eqx.field(static=True)
    minimum_radius: float = eqx.field(static=True)
    damping_increase: float = eqx.field(static=True)
    damping_decrease: float = eqx.field(static=True)
    minimum_damping: float = eqx.field(static=True)
    maximum_damping: float = eqx.field(static=True)
    active_tolerance: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        subproblem: SteihaugToint | None = None,
        initial_radius: float = 1.0,
        maximum_radius: float = 1e4,
        minimum_radius: float = 1e-12,
        damping: float | None = None,
        damping_increase: float = 2.0,
        damping_decrease: float = 0.5,
        minimum_damping: float = 1e-12,
        maximum_damping: float = 1e12,
        active_tolerance: float = 1e-10,
    ) -> None:
        subproblem_ = SteihaugToint() if subproblem is None else subproblem
        if not isinstance(subproblem_, SteihaugToint):
            raise TypeError("subproblem must be SteihaugToint or None.")
        damping_ = self.default_damping if damping is None else float(damping)
        values = tuple(
            float(value)
            for value in (
                initial_radius,
                maximum_radius,
                minimum_radius,
                damping_,
                damping_increase,
                damping_decrease,
                minimum_damping,
                maximum_damping,
                active_tolerance,
            )
        )
        if any(not isfinite(value) or value <= 0.0 for value in values[:3]):
            raise ValueError("Bounded least-squares radii must be positive and finite.")
        if not values[2] <= values[0] <= values[1]:
            raise ValueError(
                "Radii must satisfy minimum_radius <= initial_radius <= maximum_radius."
            )
        if not isfinite(values[3]) or values[3] < 0.0:
            raise ValueError("damping must be finite and non-negative.")
        if not isfinite(values[4]) or values[4] <= 1.0:
            raise ValueError("damping_increase must be finite and exceed one.")
        if not isfinite(values[5]) or not 0.0 < values[5] < 1.0:
            raise ValueError("damping_decrease must lie in (0, 1).")
        if any(not isfinite(value) or value <= 0.0 for value in values[6:8]):
            raise ValueError("Damping bounds must be positive and finite.")
        if not values[6] <= max(values[3], values[6]) <= values[7]:
            raise ValueError("Initial damping must not exceed maximum_damping.")
        if not isfinite(values[8]) or values[8] < 0.0:
            raise ValueError("active_tolerance must be finite and non-negative.")
        self.subproblem = subproblem_
        self.initial_radius = values[0]
        self.maximum_radius = values[1]
        self.minimum_radius = values[2]
        self.damping_increase = values[4]
        self.damping_decrease = values[5]
        self.minimum_damping = values[6]
        self.maximum_damping = values[7]
        self.active_tolerance = values[8]
        self._initial_damping = values[3]

    _initial_damping: float = eqx.field(static=True)

    @property
    @abc.abstractmethod
    def default_damping(self) -> float:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def adaptive_damping(self) -> bool:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def method_id(self) -> str:
        raise NotImplementedError

    @property
    def globalization_id(self) -> str:
        return "projected-residual-trust-region"

    @property
    def capabilities(self) -> OptimizationCapabilities:
        return OptimizationCapabilities(
            scalar_objective=False,
            residual_objective=True,
            matrix_free=True,
            prepared_refresh=False,
            implicit_differentiation=False,
        )

    def init(self, parameters: PyTree[Any], /) -> LeastSquaresState:
        parameters_ = _validate_real_inexact_tree(parameters, name="parameters")
        dtype = jax.tree.leaves(parameters_)[0].dtype
        metric_nan = jnp.asarray(jnp.nan, dtype=dtype)
        return LeastSquaresState(
            initial_optimality_norm=metric_nan,
            damping=jnp.asarray(self._initial_damping, dtype=dtype),
            metrics=IterativeStepMetrics(
                objective=metric_nan,
                damping=jnp.asarray(self.initial_radius, dtype=dtype),
            ),
        )

    def prepare_state(
        self,
        residual_function: Callable[[PyTree[Any]], PyTree[Any]],
        parameters: PyTree[Any],
        /,
        *,
        residual_linearization: _ResidualLinearization | None = None,
    ) -> LeastSquaresState:
        if not isinstance(residual_function, BoundedResidualFunction):
            raise TypeError("Bounded methods require BoundedResidualFunction context.")
        if residual_linearization is not None and not callable(residual_linearization):
            raise TypeError("residual_linearization must be callable or None.")
        return self.init(parameters)

    @checked
    def step(
        self,
        residual_function: Callable[[PyTree[Any]], PyTree[Any]],
        parameters: PyTree[Any],
        state: LeastSquaresState,
        /,
        *,
        termination: OptimizationTermination | None,
        residual_linearization: _ResidualLinearization | None = None,
    ) -> tuple[PyTree[Array], LeastSquaresState, Array]:
        if not isinstance(residual_function, BoundedResidualFunction):
            raise TypeError("residual_function must be BoundedResidualFunction.")
        if not isinstance(termination, OptimizationTermination):
            raise TypeError("termination must be OptimizationTermination.")
        one_step = OptimizationTermination(
            absolute_optimality=termination.absolute_optimality,
            relative_optimality=termination.relative_optimality,
            absolute_step=termination.absolute_step,
            relative_step=termination.relative_step,
            maximum_steps=1,
            maximum_evaluations=termination.maximum_evaluations,
        )
        bound_linearization = (
            None
            if residual_linearization is None
            else lambda value, _args: residual_linearization(value)
        )
        problem = NonlinearLeastSquaresProblem(
            lambda value, args: residual_function(value),
            bounds=residual_function.bounds,
            problem_id=f"{self.method_id}/step-context",
            residual_linearization=bound_linearization,
        )
        result = _solve_bounded_least_squares(
            self,
            problem,
            parameters,
            termination=one_step,
            args=None,
            initial_state=state,
        )
        diagnostics = result.diagnostics
        next_state = LeastSquaresState(
            iteration=diagnostics.iterations,
            initial_optimality_norm=diagnostics.initial_optimality_norm,
            damping=diagnostics.damping,
            accepted_steps=diagnostics.accepted_steps,
            rejected_steps=diagnostics.rejected_steps,
            residual_evaluations=diagnostics.residual_evaluations,
            scalar_evaluations=state.scalar_evaluations,
            scalar_gradient_evaluations=state.scalar_gradient_evaluations,
            scalar_hvp_evaluations=state.scalar_hvp_evaluations,
            jvp_evaluations=diagnostics.jvp_evaluations,
            vjp_evaluations=diagnostics.vjp_evaluations,
            linear_iterations=diagnostics.linear_iterations,
            linear_solves=diagnostics.linear_solves,
            direction_fallbacks=diagnostics.direction_fallbacks,
            setup_refreshes=diagnostics.setup_refreshes,
            numeric_refreshes=diagnostics.numeric_refreshes,
            linear_refresh_state=state.linear_refresh_state,
            metrics=IterativeStepMetrics(
                objective=result.objective,
                optimality_norm=diagnostics.final_optimality_norm,
                step_norm=diagnostics.final_step_norm,
                accepted_step_size=diagnostics.accepted_step_size,
                accepted=diagnostics.accepted_steps > 0,
                linear_iterations=diagnostics.linear_iterations,
                damping=diagnostics.damping,
                reduction_ratio=diagnostics.reduction_ratio,
                status=result.status,
            ),
        )
        return result.parameters, next_state, result.objective

    @checked
    def step_metrics(self, state: LeastSquaresState, /) -> IterativeStepMetrics:
        return state.metrics

    def solve(
        self,
        problem: NonlinearLeastSquaresProblem,
        initial_parameters: PyTree[Any],
        /,
        *,
        termination: OptimizationTermination,
        args: Any,
    ) -> LeastSquaresResult:
        return _solve_bounded_least_squares(
            self,
            problem,
            initial_parameters,
            termination=termination,
            args=args,
        )


class BoundedGaussNewton(AbstractBoundedLeastSquaresMethod):
    """Projected matrix-free Gauss--Newton trust-region method."""

    if TYPE_CHECKING:
        __init__ = AbstractBoundedLeastSquaresMethod.__init__

    @property
    def default_damping(self) -> float:
        return 0.0

    @property
    def adaptive_damping(self) -> bool:
        return False

    @property
    def method_id(self) -> str:
        return "bounded-gauss-newton"


class BoundedLevenbergMarquardt(AbstractBoundedLeastSquaresMethod):
    """Projected Levenberg--Marquardt with ratio-based damping and radius."""

    if TYPE_CHECKING:
        __init__ = AbstractBoundedLeastSquaresMethod.__init__

    @property
    def default_damping(self) -> float:
        return 1e-3

    @property
    def adaptive_damping(self) -> bool:
        return True

    @property
    def method_id(self) -> str:
        return "bounded-levenberg-marquardt"


class _LeastSquaresRun(StrictModule):
    parameters: PyTree[Array]
    state: LeastSquaresState
    status: Array

    def __init__(
        self,
        parameters: PyTree[Any],
        state: LeastSquaresState,
        status: Any,
        /,
    ) -> None:
        self.parameters = parameters
        self.state = state
        self.status = jnp.asarray(status, dtype=jnp.int32)


def _least_squares_iteration_record(
    state: LeastSquaresState,
    status: ArrayLike,
    phase: IterationPhase | ArrayLike,
    /,
    *,
    active: ArrayLike = True,
    committed: ArrayLike = False,
    terminal: ArrayLike = False,
) -> IterationRecord:
    return IterationRecord(
        IterationCoordinates(
            phase,
            state.iteration,
            attempt=state.iteration,
            accepted=state.accepted_steps,
            rejected=state.rejected_steps,
            active=active,
            committed=committed,
            terminal=terminal,
        ),
        status,
        state.metrics,
    )


def _solve_bounded_least_squares(
    method: AbstractBoundedLeastSquaresMethod,
    problem: NonlinearLeastSquaresProblem,
    initial_parameters: PyTree[Any],
    /,
    *,
    termination: OptimizationTermination,
    args: Any,
    initial_state: LeastSquaresState | None = None,
) -> LeastSquaresResult:
    if not isinstance(problem, NonlinearLeastSquaresProblem):
        raise TypeError("problem must be NonlinearLeastSquaresProblem.")
    if problem.bounds is None:
        raise ValueError("A bounded least-squares method requires problem.bounds.")
    if not isinstance(termination, OptimizationTermination):
        raise TypeError("termination must be OptimizationTermination.")
    if initial_state is not None and not isinstance(initial_state, LeastSquaresState):
        raise TypeError("initial_state must be LeastSquaresState or None.")
    bounds = problem.bounds
    parameters = bounds.project(
        _validate_real_inexact_tree(
            initial_parameters,
            name="initial_parameters",
        )
    )

    def residual_function(candidate: PyTree[Array]) -> PyTree[Array]:
        residual, _ = problem.value(candidate, args)
        return residual

    residual_linearization = _bind_residual_linearization(problem, args)
    state = method.init(parameters) if initial_state is None else initial_state
    iteration_limit = state.iteration + termination.maximum_steps
    initial_status = jnp.where(
        _tree_allfinite(parameters),
        int(OptimizationStatus.ITERATING),
        int(OptimizationStatus.NONFINITE_INPUT),
    ).astype(jnp.int32)
    run = _LeastSquaresRun(parameters, state, initial_status)

    def condition(current: _LeastSquaresRun) -> Array:
        within_evaluations = (
            jnp.asarray(True)
            if termination.maximum_evaluations is None
            else current.state.residual_evaluations + 2 <= termination.maximum_evaluations
        )
        return (
            (current.status == int(OptimizationStatus.ITERATING))
            & (current.state.iteration < iteration_limit)
            & within_evaluations
        )

    def body(current: _LeastSquaresRun) -> _LeastSquaresRun:
        model = _prepare_point_residual_model(
            residual_function,
            current.parameters,
            residual_linearization,
        )
        projected_gradient = bounds.projected_gradient(
            current.parameters,
            model.gradient,
        )
        optimality = _tree_norm(projected_gradient)
        initial_optimality = jnp.where(
            current.state.iteration == 0,
            optimality,
            current.state.initial_optimality_norm,
        )
        finite = (
            jnp.isfinite(model.objective)
            & jnp.isfinite(optimality)
            & _tree_allfinite(current.parameters)
            & _tree_allfinite(model.residual)
            & _tree_allfinite(model.gradient)
        )
        converged = optimality <= termination.optimality_threshold(initial_optimality)

        def terminal(_: None) -> _LeastSquaresRun:
            status = jnp.where(
                ~finite,
                int(OptimizationStatus.NONFINITE_EVALUATION),
                int(OptimizationStatus.SUCCESS),
            ).astype(jnp.int32)
            next_state = LeastSquaresState(
                iteration=current.state.iteration + 1,
                initial_optimality_norm=initial_optimality,
                damping=current.state.damping,
                accepted_steps=current.state.accepted_steps,
                rejected_steps=current.state.rejected_steps + (~finite).astype(jnp.int32),
                residual_evaluations=current.state.residual_evaluations + 1,
                scalar_evaluations=current.state.scalar_evaluations,
                scalar_gradient_evaluations=(current.state.scalar_gradient_evaluations),
                scalar_hvp_evaluations=current.state.scalar_hvp_evaluations,
                jvp_evaluations=current.state.jvp_evaluations,
                vjp_evaluations=current.state.vjp_evaluations + 1,
                linear_iterations=current.state.linear_iterations,
                linear_solves=current.state.linear_solves,
                direction_fallbacks=current.state.direction_fallbacks,
                setup_refreshes=current.state.setup_refreshes,
                numeric_refreshes=current.state.numeric_refreshes,
                linear_refresh_state=current.state.linear_refresh_state,
                metrics=IterativeStepMetrics(
                    objective=model.objective,
                    optimality_norm=optimality,
                    step_norm=current.state.metrics.step_norm,
                    accepted_step_size=current.state.metrics.accepted_step_size,
                    accepted=finite,
                    damping=current.state.metrics.damping,
                    reduction_ratio=current.state.metrics.reduction_ratio,
                    status=status,
                ),
            )
            return _LeastSquaresRun(current.parameters, next_state, status)

        def take_step(_: None) -> _LeastSquaresRun:
            active = bounds.active_mask(
                current.parameters,
                model.gradient,
                tolerance=method.active_tolerance,
            )
            free_gradient = jax.tree.map(
                lambda value, mask: jnp.where(mask, 0.0, value),
                model.gradient,
                active,
            )
            space = PyTreeSpace(current.parameters)

            def normal_action(direction: PyTree[Array]) -> PyTree[Array]:
                free_direction = jax.tree.map(
                    lambda value, mask: jnp.where(mask, 0.0, value),
                    direction,
                    active,
                )
                image = model.jacobian.mv(free_direction)
                normal = model.jacobian.adjoint_mv(image)
                regularized = _tree_add_scaled(
                    normal,
                    free_direction,
                    current.state.damping,
                )
                return jax.tree.map(
                    lambda value, mask: jnp.where(mask, 0.0, value),
                    regularized,
                    active,
                )

            normal_operator = FunctionLinearOperator(
                normal_action,
                source=space,
                target=space,
                properties=OperatorProperties(
                    self_adjoint=True,
                    positive_semidefinite=True,
                    evidence={
                        "self_adjoint": "construction",
                        "positive_semidefinite": "construction",
                    },
                ),
                operator_id="bounded-gauss-newton-normal-operator",
                closure_convert=False,
            )
            radius = current.state.metrics.damping
            subproblem = solve_trust_region_subproblem(
                TrustRegionQuadraticProblem(
                    normal_operator,
                    free_gradient,
                    radius,
                ),
                method=method.subproblem,
            )
            unprojected = _tree_add_scaled(
                current.parameters,
                subproblem.step,
                1.0,
            )
            candidate = bounds.project(unprojected)
            displacement = jax.tree.map(
                lambda new, old: new - old,
                candidate,
                current.parameters,
            )
            normal_displacement = normal_operator.mv(displacement)
            predicted = -(
                _tree_inner(model.gradient, displacement)
                + 0.5 * _tree_inner(displacement, normal_displacement)
            )
            candidate_residual = residual_function(candidate)
            candidate_objective = 0.5 * _tree_inner(
                candidate_residual,
                candidate_residual,
            )
            actual = model.objective - candidate_objective
            ratio = actual / jnp.maximum(predicted, 1e-30)
            candidate_finite = (
                _tree_allfinite(candidate)
                & _tree_allfinite(candidate_residual)
                & jnp.isfinite(candidate_objective)
            )
            accepted = (
                subproblem.successful
                & candidate_finite
                & jnp.isfinite(predicted)
                & (predicted > 0.0)
                & jnp.isfinite(ratio)
                & (ratio >= 1e-4)
            )
            step_norm = _tree_norm(displacement)
            shrink = (
                ~subproblem.successful
                | ~candidate_finite
                | ~jnp.isfinite(ratio)
                | (ratio < 0.25)
            )
            expand = accepted & (ratio > 0.75) & subproblem.diagnostics.boundary_hit
            next_radius = jnp.where(
                shrink,
                jnp.maximum(method.minimum_radius, 0.25 * radius),
                jnp.where(
                    expand,
                    jnp.minimum(method.maximum_radius, 2.0 * radius),
                    radius,
                ),
            )
            next_damping = (
                jnp.where(
                    accepted & (ratio > 0.75),
                    jnp.maximum(
                        method.minimum_damping,
                        method.damping_decrease * current.state.damping,
                    ),
                    jnp.where(
                        ~accepted | (ratio < 0.25),
                        jnp.minimum(
                            method.maximum_damping,
                            method.damping_increase
                            * jnp.maximum(
                                current.state.damping,
                                method.minimum_damping,
                            ),
                        ),
                        current.state.damping,
                    ),
                )
                if method.adaptive_damping
                else jnp.asarray(0.0, dtype=current.state.damping.dtype)
            )
            accepted_parameters = _tree_where(
                accepted,
                candidate,
                current.parameters,
            )
            stagnated = (
                accepted
                & (
                    step_norm
                    <= termination.step_threshold(_tree_norm(accepted_parameters))
                )
                & (optimality > termination.optimality_threshold(initial_optimality))
            )
            failed = (~accepted) & (next_radius <= method.minimum_radius)
            status = jnp.where(
                stagnated,
                int(OptimizationStatus.STAGNATION),
                jnp.where(
                    failed,
                    int(OptimizationStatus.TRUST_REGION_FAILED),
                    int(OptimizationStatus.ITERATING),
                ),
            ).astype(jnp.int32)
            hessian_actions = subproblem.diagnostics.hessian_actions + 1
            next_state = LeastSquaresState(
                iteration=current.state.iteration + 1,
                initial_optimality_norm=initial_optimality,
                damping=next_damping,
                accepted_steps=current.state.accepted_steps + accepted.astype(jnp.int32),
                rejected_steps=current.state.rejected_steps
                + (~accepted).astype(jnp.int32),
                residual_evaluations=current.state.residual_evaluations + 2,
                scalar_evaluations=current.state.scalar_evaluations,
                scalar_gradient_evaluations=(current.state.scalar_gradient_evaluations),
                scalar_hvp_evaluations=current.state.scalar_hvp_evaluations,
                jvp_evaluations=current.state.jvp_evaluations + hessian_actions,
                vjp_evaluations=current.state.vjp_evaluations + hessian_actions + 1,
                linear_iterations=current.state.linear_iterations
                + subproblem.diagnostics.iterations,
                linear_solves=current.state.linear_solves + 1,
                direction_fallbacks=current.state.direction_fallbacks,
                setup_refreshes=current.state.setup_refreshes + 1,
                numeric_refreshes=current.state.numeric_refreshes + 1,
                linear_refresh_state=current.state.linear_refresh_state,
                metrics=IterativeStepMetrics(
                    objective=jnp.where(
                        accepted,
                        candidate_objective,
                        model.objective,
                    ),
                    optimality_norm=optimality,
                    step_norm=step_norm,
                    accepted_step_size=jnp.where(accepted, 1.0, 0.0),
                    accepted=accepted,
                    linear_iterations=subproblem.diagnostics.iterations,
                    damping=next_radius,
                    reduction_ratio=ratio,
                    status=status,
                ),
            )
            return _LeastSquaresRun(accepted_parameters, next_state, status)

        return jax.lax.cond(
            (~finite) | converged,
            terminal,
            take_step,
            None,
        )

    run = jax.lax.while_loop(condition, body, run)
    exhausted_evaluations = (
        jnp.asarray(False)
        if termination.maximum_evaluations is None
        else run.state.residual_evaluations >= termination.maximum_evaluations
    )
    status = jnp.where(
        run.status == int(OptimizationStatus.ITERATING),
        jnp.where(
            exhausted_evaluations,
            int(OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED),
            int(OptimizationStatus.MAXIMUM_STEPS_REACHED),
        ),
        run.status,
    ).astype(jnp.int32)
    packaged = _package_least_squares_result(
        method,
        problem,
        _LeastSquaresRun(run.parameters, run.state, status),
        residual_function,
        termination,
        args,
    )
    diagnostics = eqx.tree_at(
        lambda value: value.primal_feasibility,
        packaged.diagnostics,
        bounds.violation(packaged.parameters),
    )
    provenance = OptimizationProvenance(
        problem_id=problem.problem_id,
        method=method.method_id,
        backend="phydrax-native",
        globalization=method.globalization_id,
        matrix_free=True,
        implicit_differentiation=False,
        notes="Every accepted least-squares parameter is projected into its bounds.",
    )
    return LeastSquaresResult(
        packaged.parameters,
        packaged.residual,
        packaged.objective,
        packaged.auxiliary,
        packaged.status,
        diagnostics,
        provenance,
    )


def _require_residual_linearization_support(
    method: AbstractLeastSquaresMethod, /
) -> GaussNewton | LevenbergMarquardt | AbstractBoundedLeastSquaresMethod:
    """Narrow ``method`` to native least-squares owners supporting linearization hooks."""
    if not isinstance(
        method,
        (GaussNewton, LevenbergMarquardt, AbstractBoundedLeastSquaresMethod),
    ):
        raise ValueError(
            f"Least-squares method {method.method_id!r} does not "
            "support residual_linearization."
        )
    return method


def _prepare_method_state(
    method: AbstractLeastSquaresMethod,
    residual_function: Callable[[PyTree[Any]], PyTree[Any]],
    parameters: PyTree[Any],
    residual_linearization: _ResidualLinearization | None,
    /,
) -> Any:
    if residual_linearization is None:
        return method.prepare_state(residual_function, parameters)
    supported = _require_residual_linearization_support(method)
    return supported.prepare_state(
        residual_function,
        parameters,
        residual_linearization=residual_linearization,
    )


def _step_method(
    method: AbstractLeastSquaresMethod,
    residual_function: Callable[[PyTree[Any]], PyTree[Any]],
    parameters: PyTree[Any],
    state: Any,
    /,
    *,
    termination: OptimizationTermination | None,
    residual_linearization: _ResidualLinearization | None,
) -> tuple[PyTree[Any], Any, Any]:
    if residual_linearization is None:
        return method.step(
            residual_function,
            parameters,
            state,
            termination=termination,
        )
    supported = _require_residual_linearization_support(method)
    return supported.step(
        residual_function,
        parameters,
        state,
        termination=termination,
        residual_linearization=residual_linearization,
    )


def _run_least_squares_iterations(
    method: AbstractLeastSquaresMethod,
    residual_function: Callable[[PyTree[Any]], PyTree[Any]],
    initial_parameters: PyTree[Any],
    termination: OptimizationTermination,
    iteration: IterationPlan | None = None,
    /,
    *,
    residual_linearization: _ResidualLinearization | None = None,
) -> tuple[
    _LeastSquaresRun,
    IterationScope | None,
    IterationCapabilities | None,
    IterationRuntimeState | None,
]:
    state = _prepare_method_state(
        method,
        residual_function,
        initial_parameters,
        residual_linearization,
    )
    state, static_state = eqx.partition(state, eqx.is_array)
    initial_status = jnp.where(
        _tree_allfinite(initial_parameters),
        int(OptimizationStatus.ITERATING),
        int(OptimizationStatus.NONFINITE_INPUT),
    ).astype(jnp.int32)
    iteration_scope = None
    iteration_capabilities = None
    iteration_state = None
    if iteration is not None:
        iteration_capabilities = IterationCapabilities(
            ("terminal", "step", "attempt"),
            device_stop=True,
            mapped_records=True,
        )
        if iteration.stop_rule is not None and iteration.granularity == "terminal":
            raise ValueError("Terminal-only least-squares observation cannot stop.")
        iteration_scope = bind_iteration_scope(
            iteration,
            iteration_capabilities,
            method.method_id,
        )
        iteration_state = initialize_iteration(
            iteration,
            _least_squares_iteration_record(
                eqx.combine(state, static_state),
                initial_status,
                IterationPhase.START,
            ),
        )

    def condition(carry: tuple[PyTree[Array], LeastSquaresState, Array]) -> Array:
        _, current_state, status = carry
        within_evaluations = (
            jnp.asarray(True)
            if termination.maximum_evaluations is None
            else current_state.residual_evaluations < termination.maximum_evaluations
        )
        return (
            (status == int(OptimizationStatus.ITERATING))
            & (current_state.iteration < termination.maximum_steps)
            & within_evaluations
        )

    def body(
        carry: tuple[PyTree[Array], LeastSquaresState, Array],
    ) -> tuple[PyTree[Array], LeastSquaresState, Array]:
        current_parameters, dynamic_state, _ = carry
        current_state = eqx.combine(dynamic_state, static_state)
        next_parameters, next_state, _ = _step_method(
            method,
            residual_function,
            current_parameters,
            current_state,
            termination=termination,
            residual_linearization=residual_linearization,
        )
        next_status = method.step_metrics(next_state).status
        if termination.maximum_evaluations is not None:
            exhausted = (next_status == int(OptimizationStatus.ITERATING)) & (
                next_state.residual_evaluations >= termination.maximum_evaluations
            )
            next_status = jnp.where(
                exhausted,
                int(OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED),
                next_status,
            )
        dynamic_next_state, _ = eqx.partition(next_state, eqx.is_array)
        return next_parameters, dynamic_next_state, next_status

    if iteration is None:
        parameters, state, status = jax.lax.while_loop(
            condition,
            body,
            (initial_parameters, state, initial_status),
        )
    else:
        assert iteration_state is not None

        def observed_condition(
            carry: tuple[PyTree[Array], LeastSquaresState, Array, IterationRuntimeState],
        ) -> Array:
            return condition(carry[:3]) & ~carry[3].stop_requested

        def observed_body(
            carry: tuple[PyTree[Array], LeastSquaresState, Array, IterationRuntimeState],
        ) -> tuple[PyTree[Array], LeastSquaresState, Array, IterationRuntimeState]:
            previous_state = eqx.combine(carry[1], static_state)
            next_carry = body(carry[:3])
            next_state = eqx.combine(next_carry[1], static_state)
            advanced = next_state.iteration > previous_state.iteration
            committed = next_state.accepted_steps > previous_state.accepted_steps
            selected = advanced & (committed if iteration.granularity == "step" else True)
            phase = jnp.where(
                committed,
                int(IterationPhase.COMMIT),
                int(IterationPhase.ATTEMPT),
            )
            record = _least_squares_iteration_record(
                next_state,
                next_carry[2],
                phase,
                active=selected,
                committed=committed,
            )
            observed = update_iteration(
                iteration,
                carry[3],
                record,
                allow_stop=committed,
            )
            return (*next_carry, observed)

        parameters, state, status, iteration_state = jax.lax.while_loop(
            observed_condition,
            observed_body,
            (initial_parameters, state, initial_status, iteration_state),
        )
    state = eqx.combine(state, static_state)
    if termination.maximum_evaluations is not None:
        status = jnp.where(
            (status == int(OptimizationStatus.ITERATING))
            & (state.residual_evaluations >= termination.maximum_evaluations),
            int(OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED),
            status,
        )
    status = jnp.where(
        status == int(OptimizationStatus.ITERATING),
        int(OptimizationStatus.MAXIMUM_STEPS_REACHED),
        status,
    )
    if iteration_state is not None:
        status = jnp.where(
            iteration_state.stop_requested,
            int(OptimizationStatus.USER_STOPPED),
            status,
        )
    return (
        _LeastSquaresRun(parameters, state, status),
        iteration_scope,
        iteration_capabilities,
        iteration_state,
    )


def _validate_least_squares_inputs(
    problem: NonlinearLeastSquaresProblem,
    initial_parameters: PyTree[Any],
    termination: OptimizationTermination,
    /,
) -> PyTree[Array]:
    if not isinstance(problem, NonlinearLeastSquaresProblem):
        raise TypeError("problem must be a NonlinearLeastSquaresProblem.")
    if not isinstance(termination, OptimizationTermination):
        raise TypeError("termination must be an OptimizationTermination.")
    return _validate_real_inexact_tree(
        initial_parameters,
        name="initial_parameters",
    )


def _package_least_squares_result(
    method: GaussNewton | LevenbergMarquardt | AbstractBoundedLeastSquaresMethod,
    problem: NonlinearLeastSquaresProblem,
    run: _LeastSquaresRun,
    residual_function: Callable[[PyTree[Any]], PyTree[Any]],
    termination: OptimizationTermination,
    args: Any,
    /,
) -> LeastSquaresResult:
    parameters, state, status = run.parameters, run.state, run.status
    final_model = _prepare_point_residual_model(
        residual_function,
        parameters,
        _bind_residual_linearization(problem, args),
    )
    residual_evaluations = state.residual_evaluations + 1
    auxiliary = None
    if problem.has_aux:
        _, auxiliary = problem.value(parameters, args)
        residual_evaluations = residual_evaluations + 1
    finite_final = (
        jnp.isfinite(final_model.objective)
        & jnp.isfinite(final_model.optimality_norm)
        & _tree_allfinite(final_model.residual)
        & _tree_allfinite(final_model.gradient)
    )
    initial_nonfinite = status == int(OptimizationStatus.NONFINITE_INPUT)
    status = jnp.where(
        initial_nonfinite,
        status,
        jnp.where(
            ~finite_final,
            int(OptimizationStatus.NONFINITE_EVALUATION),
            jnp.where(
                final_model.optimality_norm
                <= termination.optimality_threshold(state.initial_optimality_norm),
                int(OptimizationStatus.SUCCESS),
                status,
            ),
        ),
    )
    final_metrics = method.step_metrics(state)
    diagnostics = OptimizationDiagnostics(
        iterations=state.iteration,
        accepted_steps=state.accepted_steps,
        rejected_steps=state.rejected_steps,
        objective_evaluations=residual_evaluations,
        residual_evaluations=residual_evaluations,
        jvp_evaluations=state.jvp_evaluations,
        vjp_evaluations=state.vjp_evaluations + 1,
        linear_iterations=state.linear_iterations,
        linear_solves=state.linear_solves,
        setup_refreshes=state.setup_refreshes,
        numeric_refreshes=state.numeric_refreshes,
        globalization_evaluations=(state.residual_evaluations - state.iteration - 1),
        initial_optimality_norm=state.initial_optimality_norm,
        final_optimality_norm=final_model.optimality_norm,
        final_step_norm=final_metrics.step_norm,
        accepted_step_size=final_metrics.accepted_step_size,
        damping=state.damping,
        reduction_ratio=final_metrics.reduction_ratio,
        direction_fallbacks=state.direction_fallbacks,
    )
    return LeastSquaresResult(
        parameters,
        final_model.residual,
        final_model.objective,
        auxiliary,
        status,
        diagnostics,
        OptimizationProvenance(
            problem_id=problem.problem_id,
            method=method.method_id,
            backend="phydrax-native",
            globalization=method.globalization_id,
            matrix_free=True,
            implicit_differentiation=method.capabilities.implicit_differentiation,
        ),
    )


def _solve_least_squares(
    method: GaussNewton | LevenbergMarquardt,
    problem: NonlinearLeastSquaresProblem,
    initial_parameters: PyTree[Any],
    /,
    *,
    termination: OptimizationTermination,
    args: Any,
    iteration: IterationPlan | None = None,
) -> LeastSquaresResult:
    if problem.bounds is not None:
        raise ValueError(
            "GaussNewton, LevenbergMarquardt, and finite-difference methods "
            "do not silently ignore bounds; use a bounded least-squares method."
        )
    parameters = _validate_least_squares_inputs(
        problem,
        initial_parameters,
        termination,
    )

    def residual_function(candidate: PyTree[Array]) -> PyTree[Array]:
        residual, _ = problem.value(candidate, args)
        return residual

    residual_linearization = _bind_residual_linearization(problem, args)
    (
        run,
        iteration_scope,
        iteration_capabilities,
        iteration_state,
    ) = _run_least_squares_iterations(
        method,
        residual_function,
        parameters,
        termination,
        iteration,
        residual_linearization=residual_linearization,
    )
    result = _package_least_squares_result(
        method,
        problem,
        run,
        residual_function,
        termination,
        args,
    )
    if iteration is None:
        return result
    assert iteration_scope is not None
    assert iteration_capabilities is not None
    assert iteration_state is not None
    terminal = _least_squares_iteration_record(
        run.state,
        result.status,
        IterationPhase.TERMINAL,
        active=True,
        committed=result.successful,
        terminal=True,
    )
    evidence = finalize_iteration(
        iteration,
        iteration_scope,
        iteration_capabilities,
        iteration_state,
        terminal,
    )
    return eqx.tree_at(
        lambda value: value.iteration_evidence,
        result,
        evidence,
        is_leaf=lambda value: value is None,
    )


def least_squares(
    problem_or_residual: NonlinearLeastSquaresProblem | Callable[[PyTree[Any], Any], Any],
    initial_parameters: PyTree[Any],
    /,
    *,
    method: AbstractLeastSquaresMethod | None = None,
    termination: OptimizationTermination | None = None,
    args: Any = None,
    has_aux: bool = False,
    iteration: IterationPlan | None = None,
) -> LeastSquaresResult:
    """Solve one nonlinear least-squares problem with explicit method semantics."""

    problem = (
        problem_or_residual
        if isinstance(problem_or_residual, NonlinearLeastSquaresProblem)
        else NonlinearLeastSquaresProblem(problem_or_residual, has_aux=has_aux)
    )
    method_ = GaussNewton() if method is None else method
    termination_ = OptimizationTermination() if termination is None else termination
    if not isinstance(method_, AbstractLeastSquaresMethod):
        raise TypeError("method must be an AbstractLeastSquaresMethod or None.")
    if iteration is not None and not isinstance(iteration, IterationPlan):
        raise TypeError("iteration must be IterationPlan or None.")
    if problem.residual_linearization is not None:
        _require_residual_linearization_support(method_)
    if isinstance(method_, (GaussNewton, LevenbergMarquardt)):
        return method_.solve(
            problem,
            initial_parameters,
            termination=termination_,
            args=args,
            iteration=iteration,
        )
    if iteration is not None and iteration.granularity != "terminal":
        raise ValueError(
            "This least-squares method supports terminal iteration evidence only."
        )
    result = method_.solve(
        problem,
        initial_parameters,
        termination=termination_,
        args=args,
    )
    return attach_terminal_optimization_iteration(
        result,
        iteration,
        method_.method_id,
    )


__all__ = [
    "AbstractBoundedLeastSquaresMethod",
    "BoundedGaussNewton",
    "BoundedLevenbergMarquardt",
    "BoundedResidualFunction",
    "GaussNewton",
    "LeastSquaresState",
    "LevenbergMarquardt",
    "least_squares",
]
