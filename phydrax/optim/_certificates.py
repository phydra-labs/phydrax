#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import Array
from jax.flatten_util import ravel_pytree

from .._nonlinear_precision import NonlinearPrecisionPolicy
from ..linalg import (
    DenseLinearOperator,
    DenseSVD,
    LeastSquaresProblem,
    LinearSolvePolicy,
    LinearSolveResult,
    solve as solve_linear,
)
from ._constrained_model import PreparedConstrainedModel
from ._iterative import (
    ConstrainedOptimalityCertificate,
    NonlinearLeastSquaresProblem,
    OptimizationCertificate,
    OptimizationStatus,
    OptimizationStatusEvidence,
    OptimizationTermination,
)


def _least_squares_solve(
    matrix: Array,
    right_hand_side: Array,
    precision: NonlinearPrecisionPolicy,
    linear: LinearSolvePolicy | None,
    /,
) -> LinearSolveResult:
    linear_ = LinearSolvePolicy(DenseSVD()) if linear is None else linear
    if not isinstance(linear_, LinearSolvePolicy):
        raise TypeError("linear must be LinearSolvePolicy or None.")
    return solve_linear(
        LeastSquaresProblem(DenseLinearOperator(precision.accumulation(matrix))),
        precision.accumulation(right_hand_side),
        policy=precision.bind_linear(linear_),
    )


def reconcile_optimization_status(
    internal_status: Any,
    certificate: OptimizationCertificate,
    /,
    *,
    allow_certificate_promotion: bool,
) -> OptimizationStatusEvidence:
    if not isinstance(certificate, OptimizationCertificate):
        raise TypeError("certificate must be OptimizationCertificate.")
    internal = int(internal_status)
    internal_success = internal == int(OptimizationStatus.SUCCESS)
    certified = bool(certificate.certified)
    if internal_success and certified:
        public = internal
        promoted = False
        demoted = False
        reason = "internal-and-certificate-success"
    elif internal_success:
        promoted = False
        demoted = True
        if not bool(certificate.finite):
            public = int(OptimizationStatus.NONFINITE_EVALUATION)
            reason = "nonfinite-certificate"
        elif float(certificate.primal_feasibility) > float(certificate.tolerance):
            public = int(OptimizationStatus.INFEASIBLE)
            reason = "feasibility-failed"
        elif not bool(certificate.regular):
            public = int(OptimizationStatus.CONSTRAINT_QUALIFICATION_FAILED)
            reason = "regularity-failed"
        elif float(certificate.complementarity) > float(certificate.tolerance):
            public = int(OptimizationStatus.CERTIFICATION_FAILED)
            reason = "complementarity-failed"
        else:
            public = int(OptimizationStatus.CERTIFICATION_FAILED)
            reason = "stationarity-failed"
    elif certified and allow_certificate_promotion:
        public = int(OptimizationStatus.SUCCESS)
        promoted = True
        demoted = False
        reason = "certificate-promoted"
    else:
        public = internal
        promoted = False
        demoted = False
        reason = (
            "certificate-unavailable"
            if not bool(certificate.finite)
            else "stationarity-failed"
        )
    return OptimizationStatusEvidence(
        internal_status=internal,
        public_status=public,
        certificate=certificate,
        promoted=promoted,
        demoted=demoted,
        decision_reason=reason,
    )


def _residual_objective(residual: Any, precision: NonlinearPrecisionPolicy, /) -> Array:
    flat = precision.accumulation(ravel_pytree(residual)[0])
    return precision.decision(0.5 * jnp.real(jnp.sum(jnp.conj(flat) * flat)))


def certify_least_squares_physical(
    problem: NonlinearLeastSquaresProblem,
    parameters: Any,
    args: Any,
    termination: OptimizationTermination,
    /,
    *,
    certificate_step: float | None = None,
    kind: Literal[
        "least-squares-normal", "derivative-free-stationarity"
    ] = "derivative-free-stationarity",
    linear: LinearSolvePolicy | None = None,
    precision: NonlinearPrecisionPolicy | None = None,
) -> OptimizationCertificate:
    if not isinstance(problem, NonlinearLeastSquaresProblem):
        raise TypeError("problem must be NonlinearLeastSquaresProblem.")
    if not isinstance(termination, OptimizationTermination):
        raise TypeError("termination must be OptimizationTermination.")
    precision_ = NonlinearPrecisionPolicy() if precision is None else precision
    if not isinstance(precision_, NonlinearPrecisionPolicy):
        raise TypeError("precision must be NonlinearPrecisionPolicy or None.")
    precision_.validate_tolerance(termination.absolute_optimality)
    model_parameters = precision_.state(parameters)
    physical_parameters = precision_.certificate(parameters)
    coordinates, unflatten = ravel_pytree(physical_parameters)
    physical_residual, _ = problem.value(physical_parameters, args)
    objective = _residual_objective(physical_residual, precision_)
    epsilon_dtype = (
        coordinates.real.dtype
        if precision_.certificate_dtype is None
        else jnp.dtype(precision_.certificate_dtype)
    )
    epsilon = jnp.finfo(epsilon_dtype).eps
    lower = jnp.full_like(coordinates, -jnp.inf)
    upper = jnp.full_like(coordinates, jnp.inf)
    if problem.bounds is not None:
        lower_tree, upper_tree = problem.bounds.materialize(physical_parameters)
        lower = ravel_pytree(lower_tree)[0]
        upper = ravel_pytree(upper_tree)[0]
    scale = jnp.sqrt(epsilon) * (1.0 + jnp.abs(coordinates))
    step = scale if certificate_step is None else jnp.maximum(scale, certificate_step)
    left = jnp.maximum(coordinates - lower, 0.0)
    right = jnp.maximum(upper - coordinates, 0.0)
    central = jnp.minimum(step, jnp.minimum(left, right))
    forward = jnp.minimum(step, 0.5 * right)
    backward = jnp.minimum(step, 0.5 * left)
    fixed = jnp.isfinite(lower) & jnp.isfinite(upper) & (lower == upper)
    use_central = (central > 0.0) & (central >= forward) & (central >= backward)
    use_forward = (forward > 0.0) & (forward >= backward)
    method = jnp.select(
        [fixed, use_central, use_forward, backward > 0.0], [0, 1, 2, 3], default=4
    )
    distance = jnp.select(
        [use_central, use_forward], [central, forward], default=backward
    )

    def evaluate(point: Array) -> Array:
        sampled, _ = problem.value(unflatten(point), args)
        return _residual_objective(sampled, precision_)

    # Physical certification admits opaque host callbacks. Observe the complete
    # stencil schedule once, then evaluate only its two actual points in order.
    evaluations = 1
    gradients = []
    for index, branch in enumerate(jax.device_get(method).tolist()):
        if branch in (0, 4):
            gradients.append(
                jnp.asarray(0.0 if branch == 0 else jnp.nan, dtype=objective.dtype)
            )
            continue
        size = distance[index]
        direction = jnp.zeros_like(coordinates).at[index].set(size)
        if branch == 1:
            plus = evaluate(coordinates + direction)
            minus = evaluate(coordinates - direction)
            derivative = (plus - minus) / (2.0 * size)
        elif branch == 2:
            plus = evaluate(coordinates + direction)
            second = evaluate(coordinates + 2.0 * direction)
            derivative = (-3.0 * objective + 4.0 * plus - second) / (2.0 * size)
        else:
            minus = evaluate(coordinates - direction)
            second = evaluate(coordinates - 2.0 * direction)
            derivative = (3.0 * objective - 4.0 * minus + second) / (2.0 * size)
        gradients.append(derivative)
        evaluations += 2
    gradient_coordinates = jnp.stack(gradients)
    gradient = unflatten(gradient_coordinates)
    projected = (
        gradient
        if problem.bounds is None
        else problem.bounds.projected_gradient(physical_parameters, gradient)
    )
    projected_coordinates = ravel_pytree(projected)[0]
    stationarity = precision_.decision(
        jnp.linalg.norm(
            precision_.accumulation(projected_coordinates),
            ord=jnp.inf,
        )
    )
    feasibility = (
        jnp.asarray(0.0, dtype=objective.dtype)
        if problem.bounds is None
        else problem.bounds.violation(physical_parameters)
    )
    finite = (
        jnp.isfinite(objective)
        & jnp.all(jnp.isfinite(gradient_coordinates))
        & jnp.isfinite(feasibility)
    )
    tolerance = precision_.decision(termination.absolute_optimality)
    certified = finite & (stationarity <= tolerance) & (feasibility <= tolerance)
    return OptimizationCertificate(
        kind=kind,
        tolerance=tolerance,
        optimality_norm=stationarity,
        primal_feasibility=feasibility,
        projected_stationarity=stationarity,
        finite=finite,
        regular=True,
        certified=certified,
        evaluation_work=evaluations,
        certificate_id=f"{problem.problem_id}/{kind}",
        precision_evidence=precision_.evidence_for(
            model_parameters,
            precision_.residual(physical_residual),
        ),
    )


def _independent_active_multipliers(
    gradient: Array,
    equality_jacobian: Array,
    inequality_jacobian: Array,
    active_mask: Array,
    precision: NonlinearPrecisionPolicy,
    linear: LinearSolvePolicy | None,
) -> tuple[Array, Array, Array]:
    selected = jax.device_get(jnp.where(active_mask)[0]).tolist()
    equality_count = equality_jacobian.shape[0]
    # Each removal changes the actual operator dimension passed to the linear
    # policy. Padding would change rank/cutoff and provider resource evidence.
    while True:
        selected_indices = jnp.asarray(selected, dtype=jnp.int32)
        selected_jacobian = inequality_jacobian[selected_indices]
        multiplier_matrix = jnp.concatenate(
            [
                jnp.conj(equality_jacobian.T),
                -jnp.conj(selected_jacobian.T),
            ],
            axis=1,
        )
        if multiplier_matrix.shape[1]:
            multiplier_result = _least_squares_solve(
                multiplier_matrix,
                -gradient,
                precision,
                linear,
            )
            multipliers = precision.direction(multiplier_result.value)
            successful = multiplier_result.successful
        else:
            multipliers = jnp.empty((0,), dtype=gradient.dtype)
            successful = jnp.asarray(True)
        selected_multipliers = multipliers[equality_count:]
        if not selected:
            break
        negative = selected_multipliers < 0.0
        # Transfer only the next structural decision, not multiplier values.
        # argmin chooses the first equal minimum, in the unchanged column order.
        worst = jnp.argmin(jnp.where(negative, selected_multipliers, jnp.inf))
        decision = jnp.where(successful & jnp.any(negative), worst, -1)
        index = int(jax.device_get(decision))
        if index < 0:
            break
        selected.pop(index)
    equality_multipliers = multipliers[:equality_count]
    inequality_multipliers = jnp.zeros(
        (inequality_jacobian.shape[0],),
        dtype=gradient.dtype,
    )
    if selected:
        inequality_multipliers = inequality_multipliers.at[
            jnp.asarray(selected, dtype=jnp.int32)
        ].set(selected_multipliers)
    return equality_multipliers, inequality_multipliers, successful


def certify_constrained_physical(
    prepared: PreparedConstrainedModel,
    parameters: Any,
    canonical: ConstrainedOptimalityCertificate,
    tolerance: Any,
    /,
    *,
    kind: Literal["active-kkt", "barrier-kkt"] = "active-kkt",
    args: Any = None,
    linear: LinearSolvePolicy | None = None,
    precision: NonlinearPrecisionPolicy | None = None,
) -> OptimizationCertificate:
    if not isinstance(prepared, PreparedConstrainedModel):
        raise TypeError("prepared must be PreparedConstrainedModel.")
    if not isinstance(canonical, ConstrainedOptimalityCertificate):
        raise TypeError("canonical must be ConstrainedOptimalityCertificate.")
    precision_ = NonlinearPrecisionPolicy() if precision is None else precision
    if not isinstance(precision_, NonlinearPrecisionPolicy):
        raise TypeError("precision must be NonlinearPrecisionPolicy or None.")
    model_parameters = precision_.state(parameters)
    physical_parameters = precision_.certificate(parameters)
    evaluation = prepared.evaluate(physical_parameters, args)
    equality_jacobian = evaluation.constraint_jacobian[prepared.equality_indices]
    lower_jacobian = evaluation.constraint_jacobian[prepared.lower_indices]
    upper_jacobian = -evaluation.constraint_jacobian[prepared.upper_indices]
    inequality_jacobian = jnp.concatenate(
        [lower_jacobian, upper_jacobian],
        axis=0,
    )
    tolerance_ = precision_.decision(tolerance)
    active_mask = evaluation.inequality_slacks <= jnp.sqrt(tolerance_)
    if kind == "active-kkt":
        equality_multipliers, inequality_multipliers, multiplier_successful = (
            _independent_active_multipliers(
                evaluation.gradient,
                equality_jacobian,
                inequality_jacobian,
                active_mask,
                precision_,
                linear,
            )
        )
    else:
        equality_multipliers = canonical.equality_multipliers
        inequality_multipliers = canonical.inequality_multipliers
        multiplier_successful = jnp.asarray(True)
    gradient_ = precision_.accumulation(evaluation.gradient)
    equality_jacobian_ = precision_.accumulation(equality_jacobian)
    inequality_jacobian_ = precision_.accumulation(inequality_jacobian)
    equality_multipliers_ = precision_.accumulation(equality_multipliers)
    inequality_multipliers_ = precision_.accumulation(inequality_multipliers)
    stationarity_coordinates = (
        gradient_
        + jnp.conj(equality_jacobian_.T) @ equality_multipliers_
        - jnp.conj(inequality_jacobian_.T) @ inequality_multipliers_
    )
    stationarity = precision_.decision(
        jnp.linalg.norm(stationarity_coordinates, ord=jnp.inf)
    )
    physical_slacks = jnp.maximum(evaluation.inequality_slacks, 0.0)
    physical_complementarity = jnp.max(
        jnp.abs(physical_slacks * inequality_multipliers),
        initial=0.0,
    )
    multiplier_violation = jnp.max(
        jnp.maximum(-inequality_multipliers, 0.0),
        initial=0.0,
    )
    if kind == "active-kkt":
        primal = evaluation.primal_feasibility
        dual = jnp.maximum(stationarity, multiplier_violation)
        complementarity = physical_complementarity
    else:
        primal = jnp.maximum(
            evaluation.primal_feasibility,
            canonical.primal_feasibility,
        )
        dual = jnp.maximum(
            stationarity,
            jnp.maximum(canonical.dual_feasibility, multiplier_violation),
        )
        complementarity = jnp.maximum(
            canonical.complementarity,
            physical_complementarity,
        )
    active_rows = jnp.concatenate(
        [
            equality_jacobian,
            inequality_jacobian[active_mask],
        ],
        axis=0,
    )
    if active_rows.shape[0] == 0:
        regular = jnp.asarray(True)
    else:
        regularity_result = _least_squares_solve(
            jnp.conj(active_rows.T),
            jnp.zeros((active_rows.shape[1],), dtype=active_rows.dtype),
            precision_,
            linear,
        )
        regular = (
            regularity_result.successful
            & (regularity_result.diagnostics.rank >= active_rows.shape[0])
            & jnp.isfinite(regularity_result.diagnostics.condition_estimate)
        )
    finite = (
        evaluation.finite
        & jnp.all(jnp.isfinite(equality_multipliers))
        & jnp.all(jnp.isfinite(inequality_multipliers))
        & jnp.all(jnp.isfinite(stationarity_coordinates))
        & jnp.isfinite(primal)
        & jnp.isfinite(dual)
        & jnp.isfinite(complementarity)
    )
    certified = (
        finite
        & regular
        & multiplier_successful
        & (stationarity <= tolerance_)
        & (primal <= tolerance_)
        & (dual <= tolerance_)
        & (complementarity <= tolerance_)
    )
    return OptimizationCertificate(
        kind=kind,
        tolerance=tolerance_,
        optimality_norm=jnp.maximum(
            stationarity,
            jnp.maximum(primal, jnp.maximum(dual, complementarity)),
        ),
        primal_feasibility=primal,
        dual_feasibility=dual,
        complementarity=complementarity,
        projected_stationarity=stationarity,
        finite=finite,
        regular=regular,
        certified=certified,
        evaluation_work=1,
        certificate_id=f"{prepared.problem.problem_id}/{kind}",
        precision_evidence=precision_.evidence_for(
            model_parameters,
            precision_.residual(evaluation.gradient),
            children=(
                {}
                if canonical.precision_evidence is None
                else {"canonical-kkt": canonical.precision_evidence}
            ),
        ),
    )


__all__ = [
    "certify_constrained_physical",
    "certify_least_squares_physical",
    "reconcile_optimization_status",
]
