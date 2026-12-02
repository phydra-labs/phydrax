#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, assert_never, final

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core
from jax.flatten_util import ravel_pytree

from phydrax._strict import StrictModule
from phydrax.ein import contract
from phydrax.typing import PyTree

from ..linalg import LinearSolvePolicy
from ._iterative._types import (
    ConstrainedOptimalityCertificate,
    OptimizationDiagnostics,
    OptimizationProvenance,
    OptimizationStatus,
    OptimizationTermination,
)
from ._mma import (
    _gcmma_backoff_rho,
    _gcmma_relax_rho,
    _gcmma_subproblem_trial,
    _gcmma_update_rho,
    _mma_subproblem,
    _MMAState,
    _move_box,
    _require_array,
    _update_asymptotes,
    MMAEvidence,
    MMAPolicy,
)
from ._pde_constrained import (
    _default_adjoint_policy,
    AbstractStateDesignMethod,
    AdjointAcceptanceEvidence,
    StateAcceptanceEvidence,
    StateDesignConstraint,
    StateDesignProblem,
    StateDesignResult,
    StateEquationResult,
)
from ._state_design_linearization import (
    _linearize_state_design,
    state_design_response_vjp,
)


@dataclass(frozen=True, slots=True)
class _StateInequality:
    constraint: StateDesignConstraint
    sign: float
    bound: float
    source: str

    def value(self, state: PyTree[Any], design: PyTree[Any], args: Any) -> Array:
        raw = jnp.asarray(self.constraint.value(state, design, args))
        return self.sign * (raw - self.bound)


@final
class _ReducedMMAState(StrictModule):
    state_result: StateEquationResult
    mma: _MMAState
    adjoint: PyTree[Array]
    status: Array
    state_solves: Array
    adjoint_solves: Array
    linear_iterations: Array
    rejected_steps: Array


@final
class _ReducedGCMMAInnerCarry(StrictModule):
    candidate: Array
    candidate_state: StateEquationResult
    multipliers: Array
    subproblem_residual: Array
    rho_objective: Array
    rho_constraints: Array
    move_limit: Array
    inner_steps: Array
    state_solves: Array
    linear_iterations: Array
    done: Array
    state_valid: Array
    conservative: Array


@final
class ReducedMMA(AbstractStateDesignMethod):
    """Reduced state/design MMA using exact matrix-free adjoint gradients."""

    policy: MMAPolicy
    linear_policy: LinearSolvePolicy

    def __init__(
        self,
        *,
        policy: MMAPolicy | None = None,
        linear_policy: LinearSolvePolicy | None = None,
    ) -> None:
        policy_ = MMAPolicy() if policy is None else policy
        linear_policy_ = (
            _default_adjoint_policy() if linear_policy is None else linear_policy
        )
        if not isinstance(policy_, MMAPolicy):
            raise TypeError("policy must be MMAPolicy or None.")
        if not isinstance(linear_policy_, LinearSolvePolicy):
            raise TypeError("linear_policy must be LinearSolvePolicy or None.")
        self.policy = policy_
        self.linear_policy = linear_policy_

    @property
    def method_id(self) -> str:  # ty: ignore[incompatible-property-override]
        return f"reduced-mma/{self.policy.policy_id}"

    def solve(
        self,
        problem: StateDesignProblem,
        initial_state: PyTree[Any],
        initial_design: PyTree[Any],
        /,
        *,
        termination: OptimizationTermination,
        args: Any,
    ) -> StateDesignResult:
        return _solve_reduced_mma(
            self,
            problem,
            initial_state,
            initial_design,
            termination=termination,
            args=args,
        )


def _state_inequalities(
    problem: StateDesignProblem,
    state: PyTree[Any],
    design: PyTree[Any],
    args: Any,
    /,
) -> tuple[_StateInequality, ...]:
    inequalities: list[_StateInequality] = []
    for constraint in problem.constraints:
        abstract = jax.eval_shape(
            lambda current_state, current_design, constraint=constraint: constraint.value(
                current_state, current_design, args
            ),
            state,
            design,
        )
        leaves = jax.tree.leaves(abstract)
        if len(leaves) != 1 or leaves[0].shape != ():
            raise ValueError(
                "ReducedMMA currently requires scalar state-design constraints."
            )
        lower = np.asarray(constraint.lower)
        upper = np.asarray(constraint.upper)
        if lower.shape != () or upper.shape != ():
            raise ValueError("ReducedMMA constraint bounds must be scalar.")
        lower_value = float(lower)
        upper_value = float(upper)
        if (
            np.isfinite(lower_value)
            and np.isfinite(upper_value)
            and lower_value == upper_value
        ):
            raise ValueError("ReducedMMA supports inequalities, not equalities.")
        if np.isfinite(lower_value):
            inequalities.append(
                _StateInequality(
                    constraint,
                    -1.0,
                    lower_value,
                    f"{constraint.constraint_id}:lower",
                )
            )
        if np.isfinite(upper_value):
            inequalities.append(
                _StateInequality(
                    constraint,
                    1.0,
                    upper_value,
                    f"{constraint.constraint_id}:upper",
                )
            )
    if not inequalities:
        raise ValueError("ReducedMMA requires at least one finite inequality.")
    return tuple(inequalities)


def _reduced_values_and_gradients(
    problem: StateDesignProblem,
    inequalities: tuple[_StateInequality, ...],
    state: PyTree[Any],
    design: PyTree[Any],
    args: Any,
    linear_policy: LinearSolvePolicy,
    state_acceptance: StateAcceptanceEvidence,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    PyTree[Array],
    AdjointAcceptanceEvidence,
    Array,
    Array,
    Array,
]:
    point = _linearize_state_design(
        problem, state, design, args, linear_policy, state_acceptance
    )
    objective = state_design_response_vjp(point)
    objective_acceptance = objective.adjoint_acceptance
    if objective_acceptance is None:
        raise RuntimeError("Objective response omitted its required adjoint evidence.")
    flat_objective_gradient, _ = ravel_pytree(objective.design_cotangent)
    values = []
    rows = []
    adjoint_results = []
    usable_responses = [objective.accepted]
    for inequality in inequalities:
        response = state_design_response_vjp(
            point,
            inequality.value,
            depends_on_state=inequality.constraint.depends_on_state,
        )
        flat_gradient, _ = ravel_pytree(response.design_cotangent)
        values.append(response.values)
        rows.append(flat_gradient)
        usable_responses.append(response.accepted)
        if response.linear_result is not None:
            adjoint_results.append(response.linear_result)
    all_results = (objective.linear_result,) + tuple(adjoint_results)
    usable = jnp.all(jnp.stack(tuple(usable_responses)))
    linear_iterations = sum(
        (result.diagnostics.iterations for result in all_results),
        start=jnp.asarray(0, dtype=jnp.int32),
    )
    return (
        objective.values,
        flat_objective_gradient,
        jnp.stack(values),
        jnp.stack(rows),
        objective.adjoint,
        objective_acceptance,
        usable,
        jnp.asarray(len(all_results), dtype=jnp.int32),
        linear_iterations,
    )


def _evaluate_reduced_candidate(
    problem: StateDesignProblem,
    inequalities: tuple[_StateInequality, ...],
    unravel: Callable[[Array], PyTree[Any]],
    candidate: Array,
    current_state: PyTree[Any],
    args: Any,
    /,
) -> tuple[StateEquationResult, Array, Array, Array]:
    candidate_design = unravel(candidate)
    candidate_state = problem.solve_state(
        candidate_design,
        current_state,
        args=args,
    )
    candidate_value, _ = problem.value(candidate_state.state, candidate_design, args)
    candidate_constraints = jnp.stack(
        tuple(
            item.value(candidate_state.state, candidate_design, args)
            for item in inequalities
        )
    )
    # Gate conservatism strictly on converged accepted states and finite outputs;
    # failed state solves tighten move_limit and rho without consuming invalid values.
    state_valid = (
        candidate_state.acceptance.accepted
        & jnp.isfinite(candidate_value)
        & jnp.all(jnp.isfinite(candidate_constraints))
        & jnp.all(jnp.isfinite(candidate))
    )
    return candidate_state, candidate_value, candidate_constraints, state_valid


def _reduced_gcmma_inner_step(
    carry: _ReducedGCMMAInnerCarry,
    current: _ReducedMMAState,
    current_value: Array,
    gradient: Array,
    constraint_values: Array,
    constraint_jacobian: Array,
    asymptote_lower: Array,
    asymptote_upper: Array,
    lower: Array,
    upper: Array,
    span: Array,
    problem: StateDesignProblem,
    inequalities: tuple[_StateInequality, ...],
    unravel: Callable[[Array], PyTree[Any]],
    args: Any,
    policy: MMAPolicy,
) -> _ReducedGCMMAInnerCarry:
    alpha, beta = _move_box(
        current.mma.parameters,
        asymptote_lower,
        asymptote_upper,
        lower,
        upper,
        carry.move_limit,
    )
    (
        candidate,
        multipliers,
        residual,
        surrogate_obj,
        surrogate_con,
        d_denom,
    ) = _gcmma_subproblem_trial(
        current.mma.parameters,
        current_value,
        gradient,
        constraint_values,
        constraint_jacobian,
        asymptote_lower,
        asymptote_upper,
        alpha,
        beta,
        span,
        carry.rho_objective,
        carry.rho_constraints,
        policy,
    )
    candidate_state, candidate_value, candidate_constraints, state_valid = (
        _evaluate_reduced_candidate(
            problem,
            inequalities,
            unravel,
            candidate,
            current.state_result.state,
            args,
        )
    )
    tol = jnp.asarray(policy.conservatism_tolerance, dtype=current.mma.parameters.dtype)
    conservative = (
        state_valid
        & (candidate_value <= surrogate_obj + tol)
        & jnp.all(candidate_constraints <= surrogate_con + tol)
    )
    updated_rho_obj = jnp.where(
        state_valid,
        _gcmma_update_rho(
            carry.rho_objective, candidate_value, surrogate_obj, d_denom, policy
        ),
        _gcmma_backoff_rho(carry.rho_objective, policy),
    )
    updated_rho_con = jnp.where(
        state_valid,
        _gcmma_update_rho(
            carry.rho_constraints,
            candidate_constraints,
            surrogate_con,
            d_denom,
            policy,
        ),
        _gcmma_backoff_rho(carry.rho_constraints, policy),
    )
    shrunk_move = jnp.maximum(
        policy.minimum_move,
        carry.move_limit * policy.asymptote_shrink,
    )
    next_move = jnp.where(state_valid, carry.move_limit, shrunk_move)
    retry = (~conservative) & (carry.inner_steps < policy.max_inner_steps)
    return _ReducedGCMMAInnerCarry(
        candidate,
        candidate_state,
        multipliers,
        residual,
        jnp.where(conservative, carry.rho_objective, updated_rho_obj),
        jnp.where(conservative, carry.rho_constraints, updated_rho_con),
        jnp.where(conservative, carry.move_limit, next_move),
        carry.inner_steps + retry.astype(jnp.int32),
        carry.state_solves + 1,
        carry.linear_iterations + candidate_state.diagnostics.linear_iterations,
        ~retry,
        state_valid,
        conservative,
    )


def _reduced_gcmma_inner_loop(
    current: _ReducedMMAState,
    current_value: Array,
    gradient: Array,
    constraint_values: Array,
    constraint_jacobian: Array,
    asymptote_lower: Array,
    asymptote_upper: Array,
    lower: Array,
    upper: Array,
    adjoints_usable: Array,
    problem: StateDesignProblem,
    inequalities: tuple[_StateInequality, ...],
    unravel: Callable[[Array], PyTree[Any]],
    args: Any,
    policy: MMAPolicy,
) -> _ReducedGCMMAInnerCarry:
    span = upper - lower
    rho_obj = _require_array(current.mma.rho_objective, "rho_objective")
    rho_con = _require_array(current.mma.rho_constraints, "rho_constraints")
    initial = _ReducedGCMMAInnerCarry(
        current.mma.parameters,
        current.state_result,
        current.mma.multipliers,
        current.mma.subproblem_residual,
        rho_obj,
        rho_con,
        jnp.maximum(policy.minimum_move, current.mma.final_move_limit),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        ~adjoints_usable,
        jnp.asarray(False),
        jnp.asarray(False),
    )

    def condition(carry: _ReducedGCMMAInnerCarry) -> Array:
        return (~carry.done) & (carry.inner_steps <= policy.max_inner_steps)

    def body(carry: _ReducedGCMMAInnerCarry) -> _ReducedGCMMAInnerCarry:
        return _reduced_gcmma_inner_step(
            carry,
            current,
            current_value,
            gradient,
            constraint_values,
            constraint_jacobian,
            asymptote_lower,
            asymptote_upper,
            lower,
            upper,
            span,
            problem,
            inequalities,
            unravel,
            args,
            policy,
        )

    return jax.lax.while_loop(condition, body, initial)


def _reduced_step_status(
    accepted: Array,
    parameters: Array,
    step_norm: Array,
    move_limit: Array,
    policy: MMAPolicy,
    termination: OptimizationTermination,
    /,
) -> Array:
    exhausted = (~accepted) & (move_limit <= 1.01 * policy.minimum_move)
    stagnated = accepted & (
        step_norm <= termination.step_threshold(jnp.max(jnp.abs(parameters), initial=0.0))
    )
    return jnp.where(
        exhausted,
        int(OptimizationStatus.BACKEND_FAILED),
        jnp.where(
            stagnated,
            int(OptimizationStatus.STAGNATION),
            int(OptimizationStatus.ITERATING),
        ),
    ).astype(jnp.int32)


def _commit_reduced_state(
    current: _ReducedMMAState,
    *,
    accepted: Array,
    candidate_state: StateEquationResult,
    next_mma: _MMAState,
    objective_adjoint: PyTree[Array],
    next_status: Array,
    state_solves: Array,
    adjoint_solves: Array,
    linear_iterations: Array,
) -> _ReducedMMAState:
    next_state = jax.tree.map(
        lambda candidate_value, current_value: jnp.where(
            accepted, candidate_value, current_value
        ),
        candidate_state,
        current.state_result,
    )
    next_adjoint = jax.tree.map(
        lambda new, old: jnp.where(accepted, new, old),
        objective_adjoint,
        current.adjoint,
    )
    return _ReducedMMAState(
        next_state,
        next_mma,
        next_adjoint,
        next_status,
        current.state_solves + state_solves,
        current.adjoint_solves + adjoint_solves,
        current.linear_iterations + linear_iterations,
        current.rejected_steps + (~accepted).astype(jnp.int32),
    )


def _reduced_mma_step(
    current: _ReducedMMAState,
    method: ReducedMMA,
    problem: StateDesignProblem,
    inequalities: tuple[_StateInequality, ...],
    unravel: Callable[[Array], PyTree[Any]],
    lower: Array,
    upper: Array,
    termination: OptimizationTermination,
    args: Any,
) -> _ReducedMMAState:
    design = unravel(current.mma.parameters)
    (
        _,
        gradient,
        constraint_values,
        constraint_jacobian,
        objective_adjoint,
        _,
        adjoints_usable,
        adjoint_solves,
        linear_iterations,
    ) = _reduced_values_and_gradients(
        problem,
        inequalities,
        current.state_result.state,
        design,
        args,
        method.linear_policy,
        current.state_result.acceptance,
    )
    candidate, asymptote_lower, asymptote_upper, multipliers, subproblem_residual = (
        _mma_subproblem(
            current.mma,
            gradient,
            constraint_values,
            constraint_jacobian,
            lower,
            upper,
            method.policy,
        )
    )
    candidate_state = problem.solve_state(
        unravel(candidate),
        current.state_result.state,
        args=args,
    )
    finite = (
        candidate_state.acceptance.accepted
        & adjoints_usable
        & jnp.all(jnp.isfinite(candidate))
    )
    step_norm = jnp.max(jnp.abs(candidate - current.mma.parameters), initial=0.0)
    accepted_move = jnp.maximum(
        method.policy.minimum_move,
        current.mma.final_move_limit * method.policy.move_decay,
    )
    rejected_move = jnp.maximum(
        method.policy.minimum_move,
        current.mma.final_move_limit * method.policy.asymptote_shrink,
    )
    next_status = _reduced_step_status(
        finite,
        current.mma.parameters,
        step_norm,
        current.mma.final_move_limit,
        method.policy,
        termination,
    )
    next_mma = _MMAState(
        jnp.where(finite, candidate, current.mma.parameters),
        jnp.where(finite, current.mma.parameters, current.mma.previous),
        jnp.where(finite, current.mma.previous, current.mma.previous_previous),
        asymptote_lower,
        asymptote_upper,
        jnp.where(finite, multipliers, current.mma.multipliers),
        jnp.where(finite, subproblem_residual, current.mma.subproblem_residual),
        next_status,
        current.mma.iterations + 1,
        current.mma.objective_evaluations + 1,
        current.mma.gradient_evaluations + 1,
        current.mma.constraint_evaluations + 1,
        current.mma.accepted_steps + finite.astype(jnp.int32),
        step_norm,
        current.mma.initial_optimality,
        jnp.where(finite, accepted_move, rejected_move),
        current.mma.rho_objective,
        current.mma.rho_constraints,
        current.mma.inner_iterations,
    )
    return _commit_reduced_state(
        current,
        accepted=finite,
        candidate_state=candidate_state,
        next_mma=next_mma,
        objective_adjoint=objective_adjoint,
        next_status=next_status,
        state_solves=jnp.asarray(1, dtype=jnp.int32),
        adjoint_solves=adjoint_solves,
        linear_iterations=linear_iterations
        + candidate_state.diagnostics.linear_iterations,
    )


def _next_reduced_gcmma_mma_state(
    current: _MMAState,
    inner: _ReducedGCMMAInnerCarry,
    asymptote_lower: Array,
    asymptote_upper: Array,
    accepted: Array,
    step_norm: Array,
    next_status: Array,
    policy: MMAPolicy,
    /,
) -> _MMAState:
    accepted_move = jnp.maximum(
        policy.minimum_move,
        inner.move_limit * policy.move_decay,
    )
    rejected_move = jnp.minimum(
        inner.move_limit,
        jnp.maximum(
            policy.minimum_move,
            current.final_move_limit * policy.asymptote_shrink,
        ),
    )
    relax = accepted & inner.conservative
    next_rho_obj = jnp.where(
        relax,
        _gcmma_relax_rho(inner.rho_objective, policy),
        inner.rho_objective,
    )
    next_rho_con = jnp.where(
        relax,
        _gcmma_relax_rho(inner.rho_constraints, policy),
        inner.rho_constraints,
    )
    prev_inner = _require_array(current.inner_iterations, "inner_iterations")
    return _MMAState(
        jnp.where(accepted, inner.candidate, current.parameters),
        jnp.where(accepted, current.parameters, current.previous),
        jnp.where(accepted, current.previous, current.previous_previous),
        asymptote_lower,
        asymptote_upper,
        jnp.where(accepted, inner.multipliers, current.multipliers),
        jnp.where(accepted, inner.subproblem_residual, current.subproblem_residual),
        next_status,
        current.iterations + 1,
        current.objective_evaluations + 1 + inner.state_solves,
        current.gradient_evaluations + 1,
        current.constraint_evaluations + 1 + inner.state_solves,
        current.accepted_steps + accepted.astype(jnp.int32),
        step_norm,
        current.initial_optimality,
        jnp.where(accepted, accepted_move, rejected_move),
        next_rho_obj,
        next_rho_con,
        prev_inner + inner.inner_steps,
    )


def _reduced_gcmma_step(
    current: _ReducedMMAState,
    method: ReducedMMA,
    problem: StateDesignProblem,
    inequalities: tuple[_StateInequality, ...],
    unravel: Callable[[Array], PyTree[Any]],
    lower: Array,
    upper: Array,
    termination: OptimizationTermination,
    args: Any,
) -> _ReducedMMAState:
    design = unravel(current.mma.parameters)
    (
        current_value,
        gradient,
        constraint_values,
        constraint_jacobian,
        objective_adjoint,
        _,
        adjoints_usable,
        adjoint_solves,
        linear_iterations,
    ) = _reduced_values_and_gradients(
        problem,
        inequalities,
        current.state_result.state,
        design,
        args,
        method.linear_policy,
        current.state_result.acceptance,
    )
    asymptote_lower, asymptote_upper = _update_asymptotes(
        current.mma, lower, upper, method.policy
    )
    inner = _reduced_gcmma_inner_loop(
        current,
        current_value,
        gradient,
        constraint_values,
        constraint_jacobian,
        asymptote_lower,
        asymptote_upper,
        lower,
        upper,
        adjoints_usable,
        problem,
        inequalities,
        unravel,
        args,
        method.policy,
    )
    accepted = adjoints_usable & inner.state_valid
    step_norm = jnp.max(jnp.abs(inner.candidate - current.mma.parameters), initial=0.0)
    next_status = _reduced_step_status(
        accepted,
        current.mma.parameters,
        step_norm,
        current.mma.final_move_limit,
        method.policy,
        termination,
    )
    next_mma = _next_reduced_gcmma_mma_state(
        current.mma,
        inner,
        asymptote_lower,
        asymptote_upper,
        accepted,
        step_norm,
        next_status,
        method.policy,
    )
    return _commit_reduced_state(
        current,
        accepted=accepted,
        candidate_state=inner.candidate_state,
        next_mma=next_mma,
        objective_adjoint=objective_adjoint,
        next_status=next_status,
        state_solves=inner.state_solves,
        adjoint_solves=adjoint_solves,
        linear_iterations=linear_iterations + inner.linear_iterations,
    )


def _solve_reduced_mma(
    method: ReducedMMA,
    problem: StateDesignProblem,
    initial_state: PyTree[Any],
    initial_design: PyTree[Any],
    /,
    *,
    termination: OptimizationTermination,
    args: Any,
) -> StateDesignResult:
    if not isinstance(problem, StateDesignProblem):
        raise TypeError("problem must be a StateDesignProblem.")
    if problem.design_bounds is None:
        raise ValueError("ReducedMMA requires finite design bounds.")
    state = problem.solve_state(initial_design, initial_state, args=args)
    inequalities = _state_inequalities(problem, state.state, initial_design, args)
    flat_design, unravel = ravel_pytree(initial_design)
    lower_tree, upper_tree = problem.design_bounds.materialize(initial_design)
    lower, _ = ravel_pytree(lower_tree)
    upper, _ = ravel_pytree(upper_tree)
    if not isinstance(lower, core.Tracer):
        lower_host, upper_host = np.asarray(lower), np.asarray(upper)
        if np.any(
            ~np.isfinite(lower_host)
            | ~np.isfinite(upper_host)
            | (upper_host <= lower_host)
        ):
            raise ValueError(
                "ReducedMMA requires finite design bounds with positive width."
            )

    (
        initial_value,
        initial_gradient,
        initial_constraints,
        _,
        initial_adjoint,
        _,
        initial_adjoint_usable,
        initial_adjoint_solves,
        initial_linear_iterations,
    ) = _reduced_values_and_gradients(
        problem,
        inequalities,
        state.state,
        initial_design,
        args,
        method.linear_policy,
        state.acceptance,
    )
    initial_projected = problem.design_bounds.projected_gradient(
        initial_design, unravel(initial_gradient)
    )
    initial_projected_flat, _ = ravel_pytree(initial_projected)
    feasibility = jnp.max(jnp.maximum(initial_constraints, 0.0), initial=0.0)
    initial_optimality = jnp.maximum(
        jnp.max(jnp.abs(initial_projected_flat), initial=0.0), feasibility
    )
    valid = (
        state.acceptance.accepted
        & initial_adjoint_usable
        & problem.design_bounds.contains(initial_design)
        & (feasibility <= method.policy.feasibility_tolerance)
        & jnp.isfinite(initial_value)
    )
    status = jnp.where(
        valid,
        int(OptimizationStatus.ITERATING),
        int(OptimizationStatus.INFEASIBLE),
    ).astype(jnp.int32)
    span = upper - lower
    mma = _MMAState(
        flat_design,
        flat_design,
        flat_design,
        flat_design - method.policy.asymptote_initial * span,
        flat_design + method.policy.asymptote_initial * span,
        jnp.zeros_like(initial_constraints),
        jnp.asarray(0.0, flat_design.dtype),
        status,
        jnp.asarray(0, jnp.int32),
        jnp.asarray(1, jnp.int32),
        jnp.asarray(1, jnp.int32),
        jnp.asarray(1, jnp.int32),
        jnp.asarray(0, jnp.int32),
        jnp.asarray(0.0, flat_design.dtype),
        initial_optimality,
        jnp.asarray(method.policy.move_limit, flat_design.dtype),
        jnp.asarray(method.policy.rho_initial, flat_design.dtype),
        jnp.full_like(initial_constraints, method.policy.rho_initial),
        jnp.asarray(0, jnp.int32),
    )
    carry = _ReducedMMAState(
        state,
        mma,
        initial_adjoint,
        status,
        jnp.asarray(1, jnp.int32),
        initial_adjoint_solves,
        initial_linear_iterations,
        jnp.asarray(0, jnp.int32),
    )

    def condition(current: _ReducedMMAState) -> Array:
        return (current.status == int(OptimizationStatus.ITERATING)) & (
            current.mma.iterations < termination.maximum_steps
        )

    def body(current: _ReducedMMAState) -> _ReducedMMAState:
        match method.policy.globalization:
            case "none":
                return _reduced_mma_step(
                    current,
                    method,
                    problem,
                    inequalities,
                    unravel,
                    lower,
                    upper,
                    termination,
                    args,
                )
            case "gcmma":
                return _reduced_gcmma_step(
                    current,
                    method,
                    problem,
                    inequalities,
                    unravel,
                    lower,
                    upper,
                    termination,
                    args,
                )
            case _:
                assert_never(method.policy.globalization)

    carry = jax.lax.while_loop(condition, body, carry)
    design = unravel(carry.mma.parameters)
    (
        final_value,
        final_gradient,
        final_constraints,
        final_jacobian,
        final_adjoint,
        final_adjoint_acceptance,
        final_adjoint_usable,
        final_adjoint_solves,
        final_linear_iterations,
    ) = _reduced_values_and_gradients(
        problem,
        inequalities,
        carry.state_result.state,
        design,
        args,
        method.linear_policy,
        carry.state_result.acceptance,
    )
    lagrangian_gradient = final_gradient + contract(
        "m,mn->n", carry.mma.multipliers, final_jacobian
    )
    projected_tree = problem.design_bounds.projected_gradient(
        design, unravel(lagrangian_gradient)
    )
    projected, _ = ravel_pytree(projected_tree)
    projected_norm = jnp.max(jnp.abs(projected), initial=0.0)
    primal = jnp.maximum(
        jnp.max(jnp.maximum(final_constraints, 0.0), initial=0.0),
        problem.design_bounds.violation(design),
    )
    dual = jnp.max(jnp.maximum(-carry.mma.multipliers, 0.0), initial=0.0)
    slacks = jnp.maximum(-final_constraints, 0.0)
    complementarity = jnp.max(jnp.abs(carry.mma.multipliers * slacks), initial=0.0)
    optimality = jnp.maximum(
        jnp.maximum(projected_norm, primal), jnp.maximum(dual, complementarity)
    )
    threshold = termination.optimality_threshold(carry.mma.initial_optimality)
    certified = (
        carry.state_result.acceptance.accepted
        & final_adjoint_usable
        & final_adjoint_acceptance.accepted
        & jnp.isfinite(final_value)
        & jnp.isfinite(optimality)
        & (optimality <= threshold)
    )
    status = jnp.where(
        certified,
        int(OptimizationStatus.SUCCESS),
        jnp.where(
            carry.status == int(OptimizationStatus.ITERATING),
            int(OptimizationStatus.MAXIMUM_STEPS_REACHED),
            carry.status,
        ),
    ).astype(jnp.int32)
    active = final_constraints >= -method.policy.feasibility_tolerance
    certificate = ConstrainedOptimalityCertificate(
        equality_multipliers=jnp.empty((0,), carry.mma.parameters.dtype),
        inequality_multipliers=carry.mma.multipliers,
        slacks=slacks,
        active_mask=active,
        stationarity_residual=unravel(projected),
        primal_feasibility=primal,
        dual_feasibility=dual,
        complementarity=complementarity,
        inequality_sources=tuple(item.source for item in inequalities),
    )
    diagnostics = OptimizationDiagnostics(
        iterations=carry.mma.iterations,
        accepted_steps=carry.mma.accepted_steps,
        rejected_steps=carry.rejected_steps,
        objective_evaluations=carry.mma.objective_evaluations + 1,
        gradient_evaluations=carry.mma.gradient_evaluations + 1,
        constraint_evaluations=carry.mma.constraint_evaluations + 1,
        linear_solves=carry.adjoint_solves + final_adjoint_solves,
        linear_iterations=carry.linear_iterations + final_linear_iterations,
        initial_optimality_norm=carry.mma.initial_optimality,
        final_optimality_norm=optimality,
        final_step_norm=carry.mma.final_step_norm,
        accepted_step_size=carry.mma.final_move_limit,
        primal_feasibility=primal,
        dual_feasibility=dual,
        complementarity=complementarity,
        active_constraints=jnp.sum(active, dtype=jnp.int32),
    )
    match method.policy.globalization:
        case "none":
            globalization_label = "reduced-moving-asymptotes"
            notes = "State-converged candidates with exact reduced adjoint gradients."
        case "gcmma":
            globalization_label = "reduced-globally-convergent-moving-asymptotes"
            notes = (
                "State-converged conservative GCMMA with exact reduced adjoint gradients."
            )
        case _:
            assert_never(method.policy.globalization)
    provenance = OptimizationProvenance(
        problem_id=problem.problem_id,
        method=method.method_id,
        backend="phydrax",
        globalization=globalization_label,
        matrix_free=True,
        implicit_differentiation=False,
        notes=notes,
    )
    inner_iterations = _require_array(carry.mma.inner_iterations, "inner_iterations")
    evidence = MMAEvidence(
        carry.mma.lower_asymptotes,
        carry.mma.upper_asymptotes,
        carry.mma.multipliers,
        carry.mma.subproblem_residual,
        carry.mma.final_move_limit,
        (carry.mma.iterations + inner_iterations) * method.policy.dual_iterations,
        inner_iterations,
    )
    _, auxiliary = problem.value(carry.state_result.state, design, args)
    return StateDesignResult(
        carry.state_result.state,
        design,
        final_value,
        auxiliary,
        final_adjoint,
        status,
        diagnostics,
        provenance,
        state_acceptance=carry.state_result.acceptance,
        adjoint_acceptance=final_adjoint_acceptance,
        certificate=certificate,
        method_evidence=evidence,
    )


__all__ = ["ReducedMMA"]
