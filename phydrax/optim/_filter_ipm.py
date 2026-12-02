#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from phydrax._strict import StrictModule
from phydrax.typing import PyTree

from .._nonlinear_precision import NonlinearPrecisionPolicy
from .._precision import PrecisionEvidenceEnvelope
from .._tree_math import validate_real_inexact_tree
from ..linalg import (
    DenseLinearOperator,
    DenseSVD,
    LeastSquaresProblem,
    LinearSolvePolicy,
    solve as solve_linear,
)
from ..typing import checked
from ._certificates import (
    certify_constrained_physical,
    reconcile_optimization_status,
)
from ._constrained_model import (
    ConstrainedModelEvaluation,
    ConstrainedModelValues,
    prepare_constrained_model_evaluation,
    PreparedConstrainedModel,
)
from ._iterative import (
    AbstractMinimizationMethod,
    ConstrainedOptimalityCertificate,
    MinimizationProblem,
    MinimizationResult,
    OptimizationCapabilities,
    OptimizationCertificate,
    OptimizationDiagnostics,
    OptimizationProvenance,
    OptimizationStatus,
    OptimizationTermination,
)
from ._kkt import (
    factor_kkt,
    KKTFactorization,
    KKTPlan,
    KKTSolveResult,
    plan_kkt,
    solve_factored_kkt,
)


def _max_abs(value: jax.Array) -> jax.Array:
    return jnp.max(jnp.abs(value), initial=0.0)


def _fraction_to_boundary(
    value: jax.Array, direction: jax.Array, fraction: float
) -> jax.Array:
    ratios = jnp.where(direction < 0.0, -value / direction, jnp.inf)
    return jnp.minimum(1.0, fraction * jnp.min(ratios, initial=jnp.inf))


class _IPMDirection(StrictModule):
    primal: jax.Array
    equality_dual: jax.Array
    inequality_dual: jax.Array
    slack: jax.Array
    kkt: KKTSolveResult


class FilterInteriorPointEvidence(StrictModule):
    """KKT reuse and restoration evidence for one interior-point solve."""

    kkt_plan_id: str = eqx.field(static=True)
    kkt_form: str = eqx.field(static=True)
    kkt_factorizations: jax.Array
    kkt_rhs_solves: jax.Array
    kkt_factorization_reuses: jax.Array
    restoration_steps: jax.Array
    final_barrier: jax.Array


def _condensed_hessian(
    hessian: jax.Array,
    inequality_jacobian: jax.Array,
    slack: jax.Array,
    dual: jax.Array,
) -> jax.Array:
    inverse_slack = 1.0 / jnp.maximum(slack, 1e-30)
    diagonal = dual * inverse_slack
    return hessian + jnp.conj(inequality_jacobian.T) @ (
        diagonal[:, None] * inequality_jacobian
    )


def _condensed_kkt_direction(
    factorization: KKTFactorization,
    inequality_jacobian: jax.Array,
    slack: jax.Array,
    dual: jax.Array,
    dual_residual: jax.Array,
    equality_residual: jax.Array,
    inequality_residual: jax.Array,
    complementarity_residual: jax.Array,
) -> _IPMDirection:
    inverse_slack = 1.0 / jnp.maximum(slack, 1e-30)
    correction = inverse_slack * (complementarity_residual + dual * inequality_residual)
    adjusted_dual = dual_residual + jnp.conj(inequality_jacobian.T) @ correction
    kkt = solve_factored_kkt(
        factorization,
        adjusted_dual,
        equality_residual,
    )
    primal = kkt.primal_step
    equality_dual = kkt.dual_step
    slack_direction = inequality_jacobian @ primal + inequality_residual
    inequality_dual = -inverse_slack * (complementarity_residual + dual * slack_direction)
    return _IPMDirection(
        primal,
        equality_dual,
        inequality_dual,
        slack_direction,
        kkt,
    )


@eqx.filter_jit
def _select_derivative_trial(
    model: PreparedConstrainedModel,
    values: ConstrainedModelValues,
    eligible: jax.Array,
    initial: ConstrainedModelEvaluation,
    args: Any,
    batch_size: int,
) -> tuple[jax.Array, ConstrainedModelEvaluation, jax.Array]:
    """Select the first derivative-finite eligible alpha with bounded scratch."""
    capacity = eligible.size
    indices = jnp.nonzero(eligible, size=capacity, fill_value=0)[0].astype(jnp.int32)
    count = jnp.sum(eligible, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    missing = jnp.asarray(capacity, dtype=jnp.int32)

    def full_condition(
        carry: tuple[jax.Array, jax.Array, ConstrainedModelEvaluation],
    ) -> jax.Array:
        offset, selected, _ = carry
        return (offset + batch_size <= count) & (selected == missing)

    def full_batch(
        carry: tuple[jax.Array, jax.Array, ConstrainedModelEvaluation],
    ) -> tuple[jax.Array, jax.Array, ConstrainedModelEvaluation]:
        offset, selected, accepted = carry
        batch_indices = indices[offset + jnp.arange(batch_size, dtype=jnp.int32)]
        batch_values = jax.tree.map(lambda value: value[batch_indices], values)
        evaluations = eqx.filter_vmap(
            lambda value: model.evaluate_derivatives(value, args)
        )(batch_values)
        found = jnp.any(evaluations.finite)
        first = jnp.argmax(evaluations.finite)
        accepted = jax.lax.cond(
            found,
            lambda _: jax.tree.map(lambda value: value[first], evaluations),
            lambda _: accepted,
            operand=None,
        )
        return (
            offset + batch_size,
            jnp.where(found, batch_indices[first], selected),
            accepted,
        )

    offset, selected, accepted = jax.lax.while_loop(
        full_condition, full_batch, (zero, missing, initial)
    )

    def tail_condition(
        carry: tuple[jax.Array, jax.Array, ConstrainedModelEvaluation],
    ) -> jax.Array:
        offset, selected, _ = carry
        return (offset < count) & (selected == missing)

    def tail_trial(
        carry: tuple[jax.Array, jax.Array, ConstrainedModelEvaluation],
    ) -> tuple[jax.Array, jax.Array, ConstrainedModelEvaluation]:
        offset, selected, accepted = carry
        index = indices[offset]
        trial_values = jax.tree.map(lambda value: value[index], values)
        evaluation = model.evaluate_derivatives(trial_values, args)
        accepted = jax.lax.cond(
            evaluation.finite, lambda _: evaluation, lambda _: accepted, operand=None
        )
        return offset + 1, jnp.where(evaluation.finite, index, selected), accepted

    offset, selected, accepted = jax.lax.while_loop(
        tail_condition, tail_trial, (offset, selected, accepted)
    )
    return selected, accepted, offset


def _predict_correct_filter_kkt(
    method: FilterInteriorPoint,
    kkt_plan: KKTPlan,
    hessian: jax.Array,
    equality_jacobian: jax.Array,
    inequality_jacobian: jax.Array,
    slack: jax.Array,
    inequality_dual: jax.Array,
    dual_residual: jax.Array,
    equality_residual: jax.Array,
    inequality_residual: jax.Array,
    complementarity_residual: jax.Array,
    barrier: jax.Array,
    /,
) -> tuple[_IPMDirection | None, int]:
    condensed_hessian = _condensed_hessian(
        hessian,
        inequality_jacobian,
        slack,
        inequality_dual,
    )
    kkt_factorization = factor_kkt(
        condensed_hessian,
        equality_jacobian,
        kkt_plan,
        precision=method.precision,
    )
    affine = _condensed_kkt_direction(
        kkt_factorization,
        inequality_jacobian,
        slack,
        inequality_dual,
        dual_residual,
        equality_residual,
        inequality_residual,
        complementarity_residual,
    )
    if not bool(affine.kkt.finite & affine.kkt.inertia_matches):
        return None, 1
    alpha_affine = jnp.minimum(
        _fraction_to_boundary(slack, affine.slack, 1.0),
        _fraction_to_boundary(
            inequality_dual,
            affine.inequality_dual,
            1.0,
        ),
    )
    affine_mu = jnp.vdot(
        slack + alpha_affine * affine.slack,
        inequality_dual + alpha_affine * affine.inequality_dual,
    ).real / max(inequality_dual.size, 1)
    sigma = jnp.clip(
        (affine_mu / jnp.maximum(barrier, 1e-30)) ** 3,
        0.0,
        1.0,
    )
    corrected_center = (
        complementarity_residual + affine.slack * affine.inequality_dual - sigma * barrier
    )
    direction = _condensed_kkt_direction(
        kkt_factorization,
        inequality_jacobian,
        slack,
        inequality_dual,
        dual_residual,
        equality_residual,
        inequality_residual,
        corrected_center,
    )
    if not bool(direction.kkt.finite & direction.kkt.inertia_matches):
        return None, 2
    return direction, 2


class _FilterTrialSearch(NamedTuple):
    selected: int
    alpha: jax.Array
    candidate_parameters: PyTree[jax.Array]
    evaluation: ConstrainedModelEvaluation
    slack: jax.Array
    inequality_dual: jax.Array
    equality_dual: jax.Array
    derivative_evaluations: jax.Array


def _select_filter_trial(
    method: FilterInteriorPoint,
    model: PreparedConstrainedModel,
    evaluation: ConstrainedModelEvaluation,
    direction: _IPMDirection,
    slack: jax.Array,
    inequality_dual: jax.Array,
    equality_dual: jax.Array,
    primal: jax.Array,
    initial_optimality: jax.Array,
    filter_pairs: list[tuple[float, float]],
    termination: OptimizationTermination,
    args: Any,
    /,
) -> _FilterTrialSearch:
    """Evaluate admitted trials and differentiate only the accepted filter candidates."""
    alpha = jnp.minimum(
        _fraction_to_boundary(
            slack,
            direction.slack,
            method.fraction_to_boundary,
        ),
        _fraction_to_boundary(
            inequality_dual,
            direction.inequality_dual,
            method.fraction_to_boundary,
        ),
    )
    current_pair = (float(evaluation.objective), float(primal))
    filter_pairs.append(current_pair)
    line_search_alphas = alpha * 0.5 ** jnp.arange(
        method.maximum_line_search_steps,
        dtype=alpha.dtype,
    )

    def evaluate_trial(
        step_size: jax.Array,
    ) -> tuple[
        PyTree[jax.Array],
        ConstrainedModelValues,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        candidate_coordinates = evaluation.coordinates + step_size * direction.primal
        candidate = model.unflatten(candidate_coordinates)
        candidate_evaluation = model.evaluate_values(candidate, args)
        candidate_slack = slack + step_size * direction.slack
        candidate_dual = inequality_dual + step_size * direction.inequality_dual
        candidate_equality_dual = equality_dual + step_size * direction.equality_dual
        candidate_ineq_residual = candidate_evaluation.inequality_slacks - candidate_slack
        candidate_primal = jnp.maximum(
            _max_abs(candidate_evaluation.equalities),
            _max_abs(candidate_ineq_residual),
        )
        return (
            candidate,
            candidate_evaluation,
            candidate_slack,
            candidate_dual,
            candidate_equality_dual,
            candidate_primal,
        )

    (
        candidate_parameters,
        candidate_evaluations,
        candidate_slacks,
        candidate_duals,
        candidate_equality_duals,
        candidate_primals,
    ) = eqx.filter_vmap(evaluate_trial)(line_search_alphas)
    filter_objectives = jnp.asarray(
        tuple(value for value, _ in filter_pairs),
        dtype=evaluation.objective.dtype,
    )
    filter_violations = jnp.asarray(
        tuple(value for _, value in filter_pairs),
        dtype=candidate_primals.dtype,
    )
    dominated = jnp.any(
        (
            candidate_evaluations.objective[:, None]
            >= filter_objectives[None, :]
            - method.filter_margin * filter_violations[None, :]
        )
        & (
            candidate_primals[:, None]
            >= (1.0 - method.filter_margin) * filter_violations[None, :]
        ),
        axis=-1,
    )
    # A trial that leaves the primal iterate in place only recenters the
    # slacks and multipliers: its (objective, violation) pair equals the
    # current filter entry, so the filter cannot rank it. Admit it when it
    # does not raise the primal violation.
    centering = (
        line_search_alphas * jnp.linalg.norm(direction.primal)
        <= termination.step_threshold(jnp.linalg.norm(evaluation.coordinates))
    ) & (
        candidate_primals
        <= jnp.maximum(
            primal,
            termination.optimality_threshold(initial_optimality),
        )
    )
    acceptable = (
        candidate_evaluations.finite
        & jnp.all(candidate_slacks > 0.0, axis=-1)
        & jnp.all(candidate_duals > 0.0, axis=-1)
        & (~dominated | centering)
    )
    selected_index, selected_evaluation, derivative_evaluations = (
        _select_derivative_trial(
            model,
            candidate_evaluations,
            acceptable,
            evaluation,
            args,
            method.derivative_batch_size,
        )
    )
    selected = int(selected_index)
    accepted_trial = selected < method.maximum_line_search_steps
    selected_alpha = (
        line_search_alphas[selected] if accepted_trial else line_search_alphas[-1] * 0.5
    )
    return _FilterTrialSearch(
        selected,
        selected_alpha,
        candidate_parameters,
        selected_evaluation,
        candidate_slacks,
        candidate_duals,
        candidate_equality_duals,
        derivative_evaluations,
    )


def _audit_filter_kkt(
    method: FilterInteriorPoint,
    model: PreparedConstrainedModel,
    final: ConstrainedModelEvaluation,
    parameters: PyTree[jax.Array],
    equality_dual: jax.Array,
    inequality_dual: jax.Array,
    status: int,
    evaluations: int,
    termination: OptimizationTermination,
    args: Any,
    /,
) -> tuple[
    ConstrainedOptimalityCertificate,
    OptimizationCertificate,
    bool,
    jax.Array,
    PrecisionEvidenceEnvelope,
]:
    """Certify in physical coordinates only when the remaining budget admits it."""
    raw_jacobian = final.constraint_jacobian
    equality_jacobian = raw_jacobian[model.equality_indices]
    inequality_jacobian = jnp.concatenate(
        [raw_jacobian[model.lower_indices], -raw_jacobian[model.upper_indices]],
        axis=0,
    )
    dual_residual = (
        final.gradient
        + jnp.conj(equality_jacobian.T) @ equality_dual
        - jnp.conj(inequality_jacobian.T) @ inequality_dual
    )
    multiplier_violation = jnp.max(
        jnp.maximum(-inequality_dual, 0.0),
        initial=0.0,
    )
    final_dual = jnp.maximum(
        _max_abs(dual_residual),
        multiplier_violation,
    )
    physical_slacks = jnp.maximum(final.inequality_slacks, 0.0)
    final_complementarity = _max_abs(physical_slacks * inequality_dual)
    active_tolerance = jnp.sqrt(
        jnp.asarray(
            termination.absolute_optimality,
            dtype=final.objective.dtype,
        )
    )
    canonical_evidence = method.precision.evidence_for(
        parameters,
        model.unflatten(dual_residual),
    )
    canonical = ConstrainedOptimalityCertificate(
        equality_multipliers=equality_dual,
        inequality_multipliers=inequality_dual,
        slacks=physical_slacks,
        active_mask=final.inequality_slacks <= active_tolerance,
        stationarity_residual=model.unflatten(dual_residual),
        primal_feasibility=final.primal_feasibility,
        dual_feasibility=final_dual,
        complementarity=final_complementarity,
        equality_sources=model.equality_sources,
        inequality_sources=model.inequality_sources,
        precision_evidence=canonical_evidence,
    )
    budget_reached = status == int(OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED)
    if not budget_reached and (
        termination.maximum_evaluations is None
        or evaluations < termination.maximum_evaluations
    ):
        certificate = certify_constrained_physical(
            model,
            parameters,
            canonical,
            termination.absolute_optimality,
            kind="active-kkt",
            args=args,
            linear=method.linear,
            precision=method.precision,
        )
    else:
        canonical_optimality = jnp.maximum(
            canonical.primal_feasibility,
            jnp.maximum(
                canonical.dual_feasibility,
                canonical.complementarity,
            ),
        )
        finite = (
            final.finite
            & jnp.isfinite(canonical_optimality)
            & jnp.isfinite(final.objective)
        )
        certificate = OptimizationCertificate(
            kind="active-kkt",
            tolerance=termination.absolute_optimality,
            optimality_norm=canonical_optimality,
            primal_feasibility=canonical.primal_feasibility,
            dual_feasibility=canonical.dual_feasibility,
            complementarity=canonical.complementarity,
            projected_stationarity=canonical.dual_feasibility,
            finite=finite,
            regular=True,
            certified=finite & (canonical_optimality <= termination.absolute_optimality),
            evaluation_work=0,
            certificate_id=f"{model.problem.problem_id}/budgeted-active-kkt",
            precision_evidence=canonical_evidence,
        )
    return canonical, certificate, budget_reached, dual_residual, canonical_evidence


class _FilterWork(NamedTuple):
    accepted: int
    rejected: int
    linear_solves: int
    evaluations: int
    gradients: int
    constraints: int
    globalization_evaluations: int
    iterations: int
    restorations: int
    factorizations: int
    factorization_reuses: int
    step_norm: float


class _FilterTerminal(NamedTuple):
    parameters: PyTree[jax.Array]
    evaluation: ConstrainedModelEvaluation
    equality_dual: jax.Array
    inequality_dual: jax.Array
    barrier: jax.Array
    status: int
    initial_optimality: jax.Array | None
    work: _FilterWork


def _run_filter_iterations(
    method: FilterInteriorPoint,
    model: PreparedConstrainedModel,
    kkt_plan: KKTPlan,
    parameters: PyTree[jax.Array],
    evaluation: ConstrainedModelEvaluation,
    slack: jax.Array,
    equality_dual: jax.Array,
    inequality_dual: jax.Array,
    barrier: jax.Array,
    termination: OptimizationTermination,
    args: Any,
    /,
) -> _FilterTerminal:
    """Own the accepted iterate, feasibility restoration, and actual work through stop."""
    mi = inequality_dual.size
    filter_pairs: list[tuple[float, float]] = []
    accepted = rejected = linear_solves = 0
    evaluations = gradients = constraints = 1
    globalization_evaluations = 0
    iterations = restorations = factorizations = factorization_reuses = 0
    step_norm = 0.0
    status = int(OptimizationStatus.ITERATING)
    initial_optimality = None
    while (
        status == int(OptimizationStatus.ITERATING)
        and iterations < termination.maximum_steps
        and (
            termination.maximum_evaluations is None
            or evaluations + method.maximum_line_search_steps
            <= termination.maximum_evaluations
        )
    ):
        raw_jacobian = evaluation.constraint_jacobian
        equality_jacobian = raw_jacobian[model.equality_indices]
        lower_jacobian = raw_jacobian[model.lower_indices]
        upper_jacobian = -raw_jacobian[model.upper_indices]
        inequality_jacobian = jnp.concatenate([lower_jacobian, upper_jacobian], axis=0)
        lower_count = evaluation.lower_slacks.size
        lower_dual = inequality_dual[:lower_count]
        upper_dual = inequality_dual[lower_count:]
        hessian = model.lagrangian_hessian(
            parameters,
            equality_dual,
            lower_dual,
            upper_dual,
            args,
        )
        dual_residual = (
            evaluation.gradient
            + jnp.conj(equality_jacobian.T) @ equality_dual
            - jnp.conj(inequality_jacobian.T) @ inequality_dual
        )
        equality_residual = evaluation.equalities
        inequality_residual = evaluation.inequality_slacks - slack
        complementarity_residual = slack * inequality_dual
        primal = jnp.maximum(_max_abs(equality_residual), _max_abs(inequality_residual))
        dual = _max_abs(dual_residual)
        complementarity = _max_abs(complementarity_residual)
        optimality = jnp.maximum(primal, jnp.maximum(dual, complementarity))
        if initial_optimality is None:
            initial_optimality = optimality
        if float(optimality) <= float(
            termination.optimality_threshold(initial_optimality)
        ):
            status = int(OptimizationStatus.SUCCESS)
            break
        direction, solves = _predict_correct_filter_kkt(
            method,
            kkt_plan,
            hessian,
            equality_jacobian,
            inequality_jacobian,
            slack,
            inequality_dual,
            dual_residual,
            equality_residual,
            inequality_residual,
            complementarity_residual,
            barrier,
        )
        factorizations += 1
        linear_solves += solves
        factorization_reuses += solves - 1
        if direction is None:
            status = int(OptimizationStatus.LINEAR_SOLVE_FAILED)
            break
        trial = _select_filter_trial(
            method,
            model,
            evaluation,
            direction,
            slack,
            inequality_dual,
            equality_dual,
            primal,
            initial_optimality,
            filter_pairs,
            termination,
            args,
        )
        selected = trial.selected
        accepted_trial = selected < method.maximum_line_search_steps
        rejected += selected if accepted_trial else method.maximum_line_search_steps
        if accepted_trial:
            parameters = jax.tree.map(
                lambda value: value[selected],
                trial.candidate_parameters,
            )
            evaluation = trial.evaluation
            slack = trial.slack[selected]
            inequality_dual = trial.inequality_dual[selected]
            equality_dual = trial.equality_dual[selected]
            accepted += 1
        alpha = trial.alpha
        trial_evaluations = method.maximum_line_search_steps
        evaluations += trial_evaluations
        gradients += int(trial.derivative_evaluations)
        constraints += trial_evaluations
        globalization_evaluations += trial_evaluations
        iterations += 1
        step_norm = float(jnp.linalg.norm(alpha * direction.primal))
        iterate_step_norm = jnp.linalg.norm(
            alpha
            * jnp.concatenate(
                [
                    direction.primal,
                    direction.slack,
                    direction.inequality_dual,
                    direction.equality_dual,
                ]
            )
        )
        if accepted_trial:
            barrier = jnp.maximum(
                method.minimum_barrier,
                jnp.vdot(slack, inequality_dual).real / max(mi, 1),
            )
            filter_pairs = [
                pair
                for pair in filter_pairs
                if not (
                    pair[0] >= float(evaluation.objective)
                    and pair[1] >= float(evaluation.primal_feasibility)
                )
            ]
        else:
            restorations += 1
            if (
                termination.maximum_evaluations is not None
                and evaluations >= termination.maximum_evaluations
            ):
                status = int(OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED)
            else:
                constraint_matrix = jnp.concatenate(
                    [equality_jacobian, inequality_jacobian], axis=0
                )
                restoration_rhs = -jnp.concatenate(
                    [equality_residual, inequality_residual]
                )
                restoration_direction = method.precision.direction(
                    solve_linear(
                        LeastSquaresProblem(
                            DenseLinearOperator(
                                method.precision.accumulation(constraint_matrix)
                            )
                        ),
                        method.precision.accumulation(restoration_rhs),
                        policy=method.precision.bind_linear(method.linear),
                    ).value
                )
                parameters = model.unflatten(
                    jnp.asarray(
                        evaluation.coordinates + 0.5 * restoration_direction,
                        dtype=evaluation.coordinates.dtype,
                    )
                )
                restored = model.evaluate(parameters, args)
                evaluation = restored
                evaluations += 1
                gradients += 1
                constraints += 1
                slack = jnp.maximum(restored.inequality_slacks, 1e-8)
                if restorations >= method.maximum_restoration_steps:
                    status = int(OptimizationStatus.RESTORATION_FAILED)
        if status == int(OptimizationStatus.ITERATING) and float(
            iterate_step_norm
        ) <= float(
            termination.step_threshold(
                jnp.linalg.norm(
                    jnp.concatenate(
                        [
                            evaluation.coordinates,
                            slack,
                            inequality_dual,
                            equality_dual,
                        ]
                    )
                )
            )
        ):
            status = int(OptimizationStatus.STAGNATION)
    if status == int(OptimizationStatus.ITERATING):
        status = (
            int(OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED)
            if (
                termination.maximum_evaluations is not None
                and evaluations + method.maximum_line_search_steps
                > termination.maximum_evaluations
            )
            else int(OptimizationStatus.MAXIMUM_STEPS_REACHED)
        )
    return _FilterTerminal(
        parameters,
        evaluation,
        equality_dual,
        inequality_dual,
        barrier,
        status,
        initial_optimality,
        _FilterWork(
            accepted,
            rejected,
            linear_solves,
            evaluations,
            gradients,
            constraints,
            globalization_evaluations,
            iterations,
            restorations,
            factorizations,
            factorization_reuses,
            step_norm,
        ),
    )


def _publish_filter_result(
    method: FilterInteriorPoint,
    problem: MinimizationProblem,
    model: PreparedConstrainedModel,
    kkt_plan: KKTPlan,
    terminal: _FilterTerminal,
    termination: OptimizationTermination,
    args: Any,
    /,
) -> MinimizationResult:
    (
        parameters,
        final,
        equality_dual,
        inequality_dual,
        barrier,
        status,
        initial_optimality,
        work,
    ) = terminal
    evaluations = work.evaluations
    (
        canonical,
        certificate,
        budget_reached,
        dual_residual,
        canonical_evidence,
    ) = _audit_filter_kkt(
        method,
        model,
        final,
        parameters,
        equality_dual,
        inequality_dual,
        status,
        evaluations,
        termination,
        args,
    )
    status_evidence = reconcile_optimization_status(
        status,
        certificate,
        allow_certificate_promotion=False,
    )
    evidence = FilterInteriorPointEvidence(
        kkt_plan.plan_id,
        kkt_plan.form,
        jnp.asarray(work.factorizations, dtype=jnp.int32),
        jnp.asarray(work.linear_solves, dtype=jnp.int32),
        jnp.asarray(work.factorization_reuses, dtype=jnp.int32),
        jnp.asarray(work.restorations, dtype=jnp.int32),
        jnp.asarray(barrier),
    )
    if not budget_reached and (
        termination.maximum_evaluations is None
        or evaluations + certificate.evaluation_work < termination.maximum_evaluations
    ):
        objective, auxiliary = problem.value(parameters, args)
        evaluations += 1
    else:
        objective, auxiliary = final.objective, None
    diagnostics = OptimizationDiagnostics(
        iterations=work.iterations,
        accepted_steps=work.accepted,
        rejected_steps=work.rejected,
        objective_evaluations=evaluations + certificate.evaluation_work,
        gradient_evaluations=work.gradients + certificate.evaluation_work,
        constraint_evaluations=work.constraints + certificate.evaluation_work,
        jacobian_evaluations=work.gradients + certificate.evaluation_work,
        linear_solves=work.linear_solves,
        linear_iterations=work.linear_solves,
        globalization_evaluations=work.globalization_evaluations,
        initial_optimality_norm=(
            certificate.optimality_norm
            if initial_optimality is None
            else initial_optimality
        ),
        final_optimality_norm=certificate.optimality_norm,
        final_step_norm=work.step_norm,
        accepted_step_size=1.0 if work.accepted else 0.0,
        damping=barrier,
        primal_feasibility=certificate.primal_feasibility,
        dual_feasibility=certificate.dual_feasibility,
        complementarity=certificate.complementarity,
        active_constraints=jnp.sum(canonical.active_mask),
    )
    provenance = OptimizationProvenance(
        problem_id=problem.problem_id,
        method=method.method_id,
        backend="phydrax-native",
        globalization="objective-feasibility-filter",
        matrix_free=False,
        implicit_differentiation=True,
        precision_policy_id=method.precision.policy_id,
        notes=(
            f"restorations={work.restorations};kkt-plan={kkt_plan.plan_id};"
            f"internal-status={status};derivative-batch-size={method.derivative_batch_size}"
        ),
    )
    output_parameters = jax.tree.map(method.precision.output, parameters)
    certificate_evidence = certificate.precision_evidence
    # Both certificate branches above attach precision evidence by construction.
    if not (certificate_evidence is not None):
        raise RuntimeError("Internal invariant failed: certificate_evidence is not None.")
    precision_evidence = method.precision.evidence_for(
        parameters,
        model.unflatten(dual_residual),
        children={
            "canonical-kkt": canonical_evidence,
            "physical-certificate": certificate_evidence,
        },
        output_value=output_parameters,
    )
    return MinimizationResult(
        output_parameters,
        method.precision.output(objective),
        auxiliary,
        status_evidence.public_status,
        diagnostics,
        provenance,
        certificate=canonical,
        optimality_certificate=certificate,
        status_evidence=status_evidence,
        method_evidence=evidence,
        precision_evidence=precision_evidence,
    )


class FilterInteriorPoint(AbstractMinimizationMethod):
    """Dense primal-dual filter interior-point method with restoration."""

    fraction_to_boundary: float = eqx.field(static=True)
    minimum_barrier: float = eqx.field(static=True)
    filter_margin: float = eqx.field(static=True)
    maximum_line_search_steps: int = eqx.field(static=True)
    derivative_batch_size: int = eqx.field(static=True)
    maximum_restoration_steps: int = eqx.field(static=True)
    max_dense_dimension: int = eqx.field(static=True)
    linear: LinearSolvePolicy
    precision: NonlinearPrecisionPolicy

    def __init__(
        self,
        *,
        fraction_to_boundary: float = 0.995,
        minimum_barrier: float = 1e-10,
        filter_margin: float = 1e-4,
        maximum_line_search_steps: int = 24,
        derivative_batch_size: int = 1,
        maximum_restoration_steps: int = 3,
        max_dense_dimension: int = 512,
        linear: LinearSolvePolicy | None = None,
        precision: NonlinearPrecisionPolicy | None = None,
    ) -> None:
        values = tuple(
            float(value)
            for value in (fraction_to_boundary, minimum_barrier, filter_margin)
        )
        search = int(maximum_line_search_steps)
        restoration = int(maximum_restoration_steps)
        dimension = int(max_dense_dimension)
        if isinstance(derivative_batch_size, bool) or not isinstance(
            derivative_batch_size, int
        ):
            raise TypeError("derivative_batch_size must be an integer.")
        if derivative_batch_size < 1:
            raise ValueError("derivative_batch_size must be positive.")
        if any(not isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("Interior-point controls must be finite and positive.")
        if values[0] >= 1.0 or values[2] >= 1.0:
            raise ValueError("Fraction-to-boundary and filter margin must be below one.")
        if search < 1 or restoration < 1 or dimension < 1:
            raise ValueError("Interior-point step and dimension limits must be positive.")
        linear_ = LinearSolvePolicy(DenseSVD()) if linear is None else linear
        precision_ = NonlinearPrecisionPolicy() if precision is None else precision
        if not isinstance(linear_, LinearSolvePolicy):
            raise TypeError("linear must be LinearSolvePolicy or None.")
        if not isinstance(precision_, NonlinearPrecisionPolicy):
            raise TypeError("precision must be NonlinearPrecisionPolicy or None.")
        self.fraction_to_boundary, self.minimum_barrier, self.filter_margin = values
        self.maximum_line_search_steps = search
        self.derivative_batch_size = derivative_batch_size
        self.maximum_restoration_steps = restoration
        self.max_dense_dimension = dimension
        self.linear = linear_
        self.precision = precision_

    @property
    def method_id(self) -> str:
        return "filter-interior-point"

    @property
    def capabilities(self) -> OptimizationCapabilities:
        return OptimizationCapabilities(
            scalar_objective=True,
            residual_objective=False,
            matrix_free=False,
            prepared_refresh=False,
            implicit_differentiation=True,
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
        parameters = self.precision.state(
            validate_real_inexact_tree(initial_parameters, name="parameters")
        )
        model, evaluation = prepare_constrained_model_evaluation(
            problem, parameters, args=args
        )
        if model.template_coordinates.size > self.max_dense_dimension:
            raise ValueError("FilterInteriorPoint exceeds max_dense_dimension.")
        me = evaluation.equalities.size
        mi = evaluation.inequality_slacks.size
        initial_equality_jacobian = evaluation.constraint_jacobian[model.equality_indices]
        jacobian_density = (
            0.0
            if initial_equality_jacobian.size == 0
            else float(
                jnp.count_nonzero(initial_equality_jacobian)
                / initial_equality_jacobian.size
            )
        )
        kkt_plan = plan_kkt(
            evaluation.coordinates.size,
            evaluation.equalities.size,
            jacobian_density=jacobian_density,
        )
        equality_dual = jnp.zeros((me,), dtype=evaluation.coordinates.dtype)
        slack = jnp.maximum(evaluation.inequality_slacks, 1.0)
        inequality_dual = jnp.ones((mi,), dtype=evaluation.coordinates.dtype)
        barrier = jnp.maximum(
            self.minimum_barrier,
            jnp.vdot(slack, inequality_dual).real / max(mi, 1),
        )
        terminal = _run_filter_iterations(
            self,
            model,
            kkt_plan,
            parameters,
            evaluation,
            slack,
            equality_dual,
            inequality_dual,
            barrier,
            termination,
            args,
        )
        return _publish_filter_result(
            self, problem, model, kkt_plan, terminal, termination, args
        )


__all__ = ["FilterInteriorPoint", "FilterInteriorPointEvidence"]
