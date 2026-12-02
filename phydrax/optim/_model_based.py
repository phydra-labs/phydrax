#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from collections.abc import Callable
from math import isfinite
from typing import Any, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.flatten_util import ravel_pytree

from phydrax.typing import PyTree

from .._nonlinear_precision import NonlinearPrecisionPolicy
from .._tree_math import validate_real_inexact_tree
from ..linalg import (
    DenseLinearOperator,
    DenseLU,
    LinearSolvePolicy,
    LinearSystem,
    solve as solve_linear,
)
from ..typing import checked
from ._constrained_model import prepare_constrained_model
from ._interpolation_model import (
    coordinate_interpolation_points,
    fit_quadratic_scalar_model,
    QuadraticScalarModel,
)
from ._iterative import (
    AbstractMinimizationMethod,
    MinimizationProblem,
    MinimizationResult,
    OptimizationCapabilities,
    OptimizationDiagnostics,
    OptimizationProvenance,
    OptimizationStatus,
    OptimizationTermination,
)


def _coordinate_norm(value: Array, precision: NonlinearPrecisionPolicy, /) -> Array:
    return precision.decision(jnp.linalg.norm(precision.accumulation(value)))


ModelBasedKind: TypeAlias = Literal["bobyqa", "cobyqa"]


type _ModelValue = tuple[Array, Array, Array, Array, Any]


def _certify_interpolation_endpoint(
    evaluate: Callable[[Array], _ModelValue],
    center: Array,
    radius: float,
    feasibility: Array,
    precision: NonlinearPrecisionPolicy,
    termination: OptimizationTermination,
    initial_optimality: Array | None,
    status: int,
    /,
) -> tuple[int, Array, Array]:
    finite_difference_step = max(radius, 1e-6)
    gradient_columns = []
    for index in range(center.size):
        direction = jnp.zeros_like(center).at[index].set(finite_difference_step)
        plus = evaluate(center + direction)[3]
        minus = evaluate(center - direction)[3]
        gradient_columns.append((plus - minus) / (2.0 * finite_difference_step))
    independent_gradient = jnp.stack(gradient_columns)
    final_optimality = precision.decision(
        jnp.linalg.norm(
            precision.accumulation(independent_gradient),
            ord=jnp.inf,
        )
    )
    if (
        float(final_optimality)
        <= float(
            termination.optimality_threshold(
                final_optimality if initial_optimality is None else initial_optimality
            )
        )
        and float(feasibility) <= termination.absolute_optimality
    ):
        status = int(OptimizationStatus.SUCCESS)
    return status, independent_gradient, final_optimality


def _rebuild_interpolation_region(
    method: AbstractModelBasedTrustRegion,
    points: Array,
    values: Array,
    center: Array,
    candidate: _ModelValue,
    step: Array,
    ratio: Array,
    finite: bool,
    radius: float,
    /,
) -> tuple[Array, Array, float, QuadraticScalarModel]:
    replace = int(
        jnp.argmax(
            jnp.linalg.norm(
                method.precision.accumulation(points - center[None, :]),
                axis=1,
            )
        )
    )
    points = points.at[replace].set(candidate[0])
    values = values.at[replace].set(candidate[3])
    if ratio < 0.25 or not finite:
        radius = max(method.minimum_radius, 0.25 * radius)
    elif (
        ratio > 0.75
        and _coordinate_norm(
            step,
            method.precision,
        )
        >= 0.9 * radius
    ):
        radius = min(method.maximum_radius, 2.0 * radius)
    model = fit_quadratic_scalar_model(
        points,
        values,
        center,
        radius,
        precision=method.precision,
    )
    return points, values, radius, model


def _model_trust_trial(
    method: AbstractModelBasedTrustRegion,
    model: QuadraticScalarModel,
    evaluate: Callable[[Array], _ModelValue],
    center: Array,
    gradient: Array,
    hessian: Array,
    radius: float,
    merit: Array,
    /,
) -> tuple[_ModelValue, Array, Array, bool, bool | Array, int]:
    poll_evaluations = 0
    regularized = hessian + 1e-8 * jnp.eye(center.size, dtype=hessian.dtype)
    linear_result = solve_linear(
        LinearSystem(DenseLinearOperator(regularized)),
        -gradient,
        policy=method.precision.bind_linear(method.linear),
    )
    newton_step = method.precision.direction(linear_result.value)
    newton_step = (
        jnp.minimum(
            1.0,
            radius
            / jnp.maximum(
                _coordinate_norm(newton_step, method.precision),
                1e-30,
            ),
        )
        * newton_step
    )
    cauchy_step = (
        -radius
        * gradient
        / jnp.maximum(
            _coordinate_norm(gradient, method.precision),
            1e-30,
        )
    )
    step = jnp.where(
        jnp.all(jnp.isfinite(newton_step))
        & (
            method.precision.decision(
                jnp.real(
                    jnp.sum(
                        jnp.conj(method.precision.accumulation(gradient))
                        * method.precision.accumulation(newton_step)
                    )
                )
            )
            < 0.0
        )
        & (model.condition_estimate < 1e12),
        newton_step,
        cauchy_step,
    )
    candidate = evaluate(center + step)
    predicted = merit - model.value(candidate[0])
    actual = merit - candidate[3]
    ratio = actual / jnp.maximum(predicted, 1e-30)
    finite = bool(jnp.isfinite(candidate[3]))
    accept = finite and predicted > 0.0 and ratio >= 1e-4
    if not accept:
        identity = jnp.eye(center.size, dtype=center.dtype)
        poll_directions = [
            sign * radius * identity[index]
            for index in range(center.size)
            for sign in (-1.0, 1.0)
        ]
        poll_directions.extend(
            sign * radius * (identity[left] - identity[right]) / jnp.sqrt(2.0)
            for left in range(center.size)
            for right in range(left + 1, center.size)
            for sign in (-1.0, 1.0)
        )
        poll = [evaluate(center + direction) for direction in poll_directions]
        poll_evaluations += len(poll)
        best_poll = min(poll, key=lambda value: float(value[3]))
        if float(best_poll[3]) < float(merit):
            candidate = best_poll
            step = candidate[0] - center
            actual = merit - candidate[3]
            predicted = jnp.maximum(actual, 1e-30)
            ratio = jnp.asarray(1.0, dtype=merit.dtype)
            finite = bool(jnp.isfinite(candidate[3]))
            accept = finite
    return candidate, step, ratio, finite, accept, poll_evaluations


class AbstractModelBasedTrustRegion(AbstractMinimizationMethod):
    """Shared scalar quadratic interpolation trust-region optimizer."""

    initial_radius: float = eqx.field(static=True)
    minimum_radius: float = eqx.field(static=True)
    maximum_radius: float = eqx.field(static=True)
    penalty: float = eqx.field(static=True)
    maximum_dimension: int = eqx.field(static=True)
    linear: LinearSolvePolicy
    precision: NonlinearPrecisionPolicy

    def __init__(
        self,
        *,
        initial_radius: float = 0.25,
        minimum_radius: float = 1e-8,
        maximum_radius: float = 1e3,
        penalty: float = 100.0,
        maximum_dimension: int = 64,
        linear: LinearSolvePolicy | None = None,
        precision: NonlinearPrecisionPolicy | None = None,
    ) -> None:
        values = tuple(
            float(value)
            for value in (
                initial_radius,
                minimum_radius,
                maximum_radius,
                penalty,
            )
        )
        dimension = int(maximum_dimension)
        if any(not isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("Model-based controls must be finite and positive.")
        if not values[1] <= values[0] <= values[2] or dimension < 1:
            raise ValueError("Model-based radius ordering or dimension is invalid.")
        linear_ = LinearSolvePolicy(DenseLU()) if linear is None else linear
        precision_ = NonlinearPrecisionPolicy() if precision is None else precision
        if not isinstance(linear_, LinearSolvePolicy):
            raise TypeError("linear must be LinearSolvePolicy or None.")
        if not isinstance(precision_, NonlinearPrecisionPolicy):
            raise TypeError("precision must be NonlinearPrecisionPolicy or None.")
        (
            self.initial_radius,
            self.minimum_radius,
            self.maximum_radius,
            self.penalty,
        ) = values
        self.maximum_dimension = dimension
        self.linear = linear_
        self.precision = precision_

    @property
    @abc.abstractmethod
    def kind(self) -> ModelBasedKind:
        raise NotImplementedError

    @property
    def method_id(self) -> str:
        return self.kind

    @property
    def capabilities(self) -> OptimizationCapabilities:
        return OptimizationCapabilities(
            scalar_objective=True,
            residual_objective=False,
            matrix_free=False,
            prepared_refresh=False,
            implicit_differentiation=False,
        )

    @checked
    def solve(
        self,
        problem: MinimizationProblem,
        initial_parameters: PyTree[Any],
        /,
        *,
        termination: OptimizationTermination,
        args: Any,
    ) -> MinimizationResult:
        self.precision.validate_tolerance(termination.absolute_optimality)
        if self.kind == "bobyqa" and problem.bounds is None:
            raise ValueError("BOBYQA requires parameter bounds.")
        if self.kind == "bobyqa" and problem.constraints:
            raise ValueError("BOBYQA supports bounds only; use COBYQA for constraints.")
        parameters = validate_real_inexact_tree(initial_parameters, name="parameters")
        if problem.bounds is not None:
            parameters = problem.bounds.project(parameters)
        center, unflatten = ravel_pytree(parameters)
        coordinate_dtype = center.dtype
        if center.size > self.maximum_dimension:
            raise ValueError("Model-based dimension exceeds maximum_dimension.")
        constrained = (
            prepare_constrained_model(problem, parameters, args=args)
            if problem.constraints or problem.bounds is not None
            else None
        )

        def evaluate(coordinates: Array) -> tuple[Array, Array, Array, Array, Any]:
            coordinates = jnp.asarray(coordinates, dtype=coordinate_dtype)
            value = unflatten(coordinates)
            if problem.bounds is not None:
                value = problem.bounds.project(value)
                coordinates, _ = ravel_pytree(value)
            objective, auxiliary = problem.value(value, args)
            feasibility = (
                jnp.asarray(0.0, dtype=objective.dtype)
                if constrained is None
                else constrained.evaluate(value, args).primal_feasibility
            )
            merit = self.precision.decision(
                self.precision.accumulation(objective)
                + self.penalty * self.precision.accumulation(feasibility) ** 2
            )
            return coordinates, objective, feasibility, merit, auxiliary

        radius = self.initial_radius
        raw_points = coordinate_interpolation_points(center, radius)
        evaluated = [evaluate(point) for point in raw_points]
        points = jnp.stack([value[0] for value in evaluated])
        values = jnp.stack([value[3] for value in evaluated])
        center_eval = evaluate(center)
        objective = center_eval[1]
        feasibility = center_eval[2]
        merit = center_eval[3]
        auxiliary = center_eval[4]
        evaluations = len(evaluated) + 1
        model = fit_quadratic_scalar_model(
            points,
            values,
            center,
            radius,
            precision=self.precision,
        )
        accepted = rejected = iterations = 0
        step_norm = 0.0
        ratio = jnp.asarray(jnp.nan, dtype=objective.dtype)
        status = int(OptimizationStatus.ITERATING)
        initial_optimality = None
        while (
            status == int(OptimizationStatus.ITERATING)
            and iterations < termination.maximum_steps
        ):
            gradient = model.gradient(center)
            hessian = model.hessian(center)
            optimality = self.precision.decision(
                jnp.linalg.norm(
                    self.precision.accumulation(gradient),
                    ord=jnp.inf,
                )
            )
            if initial_optimality is None:
                initial_optimality = optimality
            if float(optimality) <= float(
                termination.optimality_threshold(initial_optimality)
            ) and float(feasibility) <= float(termination.absolute_optimality):
                status = int(OptimizationStatus.SUCCESS)
                break
            candidate, step, ratio, finite, accept, poll_evaluations = _model_trust_trial(
                self, model, evaluate, center, gradient, hessian, radius, merit
            )
            evaluations += poll_evaluations
            if accept:
                center = candidate[0]
                objective = candidate[1]
                feasibility = candidate[2]
                merit = candidate[3]
                auxiliary = candidate[4]
                accepted += 1
            else:
                rejected += 1
            points, values, radius, model = _rebuild_interpolation_region(
                self, points, values, center, candidate, step, ratio, finite, radius
            )
            evaluations += 1
            iterations += 1
            step_norm = float(_coordinate_norm(step, self.precision))
            if accept and step_norm <= float(
                termination.step_threshold(_coordinate_norm(center, self.precision))
            ):
                status = int(OptimizationStatus.STAGNATION)
            elif not accept and radius <= self.minimum_radius:
                status = int(OptimizationStatus.TRUST_REGION_FAILED)
            elif (
                termination.maximum_evaluations is not None
                and evaluations >= termination.maximum_evaluations
            ):
                status = int(OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED)
        if status == int(OptimizationStatus.ITERATING):
            status = int(OptimizationStatus.MAXIMUM_STEPS_REACHED)
        status, independent_gradient, final_optimality = _certify_interpolation_endpoint(
            evaluate,
            center,
            radius,
            feasibility,
            self.precision,
            termination,
            initial_optimality,
            status,
        )
        evaluations += 2 * center.size
        model_parameters = unflatten(center)
        output_parameters = jax.tree.map(
            self.precision.output,
            model_parameters,
        )
        diagnostics = OptimizationDiagnostics(
            iterations=iterations,
            accepted_steps=accepted,
            rejected_steps=rejected,
            objective_evaluations=evaluations,
            initial_optimality_norm=(
                final_optimality if initial_optimality is None else initial_optimality
            ),
            final_optimality_norm=final_optimality,
            final_step_norm=step_norm,
            accepted_step_size=1.0 if accepted else 0.0,
            damping=radius,
            reduction_ratio=ratio,
            primal_feasibility=feasibility,
        )
        provenance = OptimizationProvenance(
            problem_id=problem.problem_id,
            method=self.method_id,
            backend="phydrax-native",
            globalization="quadratic-interpolation-trust-region",
            matrix_free=False,
            implicit_differentiation=False,
            precision_policy_id=self.precision.policy_id,
            notes=(
                f"poisedness-condition={float(model.condition_estimate):.6g};linear-plan={model.linear_plan_id}"
            ),
        )
        precision_evidence = self.precision.evidence_for(
            model_parameters,
            unflatten(self.precision.residual(independent_gradient)),
            children={"interpolation-model": model.precision_evidence},
            output_value=output_parameters,
        )
        return MinimizationResult(
            output_parameters,
            self.precision.output(objective),
            auxiliary,
            status,
            diagnostics,
            provenance,
            precision_evidence=precision_evidence,
        )


class BOBYQA(AbstractModelBasedTrustRegion):
    if TYPE_CHECKING:
        __init__ = AbstractModelBasedTrustRegion.__init__

    @property
    def kind(self) -> ModelBasedKind:
        return "bobyqa"


class COBYQA(AbstractModelBasedTrustRegion):
    if TYPE_CHECKING:
        __init__ = AbstractModelBasedTrustRegion.__init__

    @property
    def kind(self) -> ModelBasedKind:
        return "cobyqa"


__all__ = ["BOBYQA", "COBYQA", "ModelBasedKind"]
