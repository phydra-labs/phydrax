#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final, Literal, NamedTuple, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.typing import PyTree

from .._strict import StrictModule
from .._tree_math import tree_allfinite, tree_where
from ..linalg import (
    DifferentiationPolicy,
    FunctionLinearOperator,
    GMRES,
    LinearSolvePolicy,
    LinearSystem,
    PyTreeSpace,
    solve as solve_linear,
    TolerancePolicy,
)
from ..typing import checked, parse
from ._linearization import (
    _jacobian_solve_direction,
    _jacobian_solve_operator,
    _jacobian_solve_right_hand_side,
)
from ._newton import NewtonKrylov, NewtonTrustRegion
from ._precision import NonlinearPrecisionPolicy
from ._types import (
    AbstractNonlinearMethod,
    NonlinearDiagnostics,
    NonlinearProvenance,
    NonlinearResult,
    NonlinearStatus,
    NonlinearSystemProblem,
    NonlinearTermination,
    NonlinearTransformationEvidence,
)


NormReduction: TypeAlias = Literal["local-l2", "global-l2"]


def _precision_tree_norm(
    value: PyTree[Any],
    precision: NonlinearPrecisionPolicy,
    /,
) -> Array:
    terms = tuple(
        jnp.sum(jnp.real(jnp.conj(leaf_) * leaf_))
        for leaf in jax.tree.leaves(value)
        if (leaf_ := precision.accumulation(leaf)).size
    )
    if not terms:
        raise ValueError("A nonlinear residual requires at least one non-empty leaf.")
    squared = terms[0]
    for term in terms[1:]:
        squared = squared + term
    return precision.decision(jnp.sqrt(jnp.maximum(squared, 0.0)))


class ShardedNonlinearPolicy(StrictModule):
    """Explicit state/residual sharding and norm-reduction semantics."""

    state_sharding: Any
    residual_sharding: Any
    axis_name: str | None = eqx.field(static=True)
    norm_reduction: NormReduction = eqx.field(static=True)
    replicated_status: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        state_sharding: Any,
        residual_sharding: Any,
        axis_name: str | None = None,
        norm_reduction: NormReduction = "global-l2",
        replicated_status: bool = True,
    ) -> None:
        if not isinstance(state_sharding, jax.sharding.Sharding):
            raise TypeError("state_sharding must implement jax.sharding.Sharding.")
        if not isinstance(residual_sharding, jax.sharding.Sharding):
            raise TypeError("residual_sharding must implement jax.sharding.Sharding.")
        norm_reduction = parse(norm_reduction, NormReduction, "norm_reduction")
        self.state_sharding = state_sharding
        self.residual_sharding = residual_sharding
        self.axis_name = None if axis_name is None else str(axis_name)
        self.norm_reduction = norm_reduction
        self.replicated_status = bool(replicated_status)

    def place_state(self, state: PyTree[Any], /) -> PyTree[Array]:
        return jax.tree.map(
            lambda value: jax.device_put(value, self.state_sharding),
            state,
        )

    def place_residual(self, residual: PyTree[Any], /) -> PyTree[Array]:
        return jax.tree.map(
            lambda value: jax.device_put(value, self.residual_sharding),
            residual,
        )

    def residual_norm(self, residual: PyTree[Any], /) -> Array:
        local_squared = sum(
            jnp.real(jnp.vdot(value, value)) for value in jax.tree.leaves(residual)
        )
        if self.norm_reduction == "global-l2" and self.axis_name is not None:
            squared = jax.lax.psum(local_squared, self.axis_name)
        else:
            squared = local_squared
        return jnp.sqrt(jnp.maximum(squared, 0.0))


class _DefectCorrectionState(NamedTuple):
    state: PyTree[Array]
    residual: PyTree[Array]
    auxiliary: Any
    residual_norm: Array
    certified: Array
    active: Array
    sweeps: Array
    evals: Array
    jvps: Array
    linear_solves: Array
    linear_iterations: Array
    accepted_steps: Array
    rejected_steps: Array
    domain_failures: Array
    nonfinite_trials: Array
    last_step_norm: Array
    last_linear_status: Array
    last_linear_rank: Array
    last_linear_condition_estimate: Array
    last_linear_residual_norm: Array
    last_linear_converged: Array


class _DefectSearchCarry(NamedTuple):
    state: PyTree[Array]
    residual: PyTree[Array]
    auxiliary: Any
    residual_norm: Array
    alpha: Array
    accepted: Array
    halvings: Array
    evals: Array
    domain_failures: Array
    nonfinite_trials: Array


class _DefectSearchResult(NamedTuple):
    state: PyTree[Array]
    residual: PyTree[Array]
    auxiliary: Any
    residual_norm: Array
    accepted: Array
    evals: Array
    step_norm: Array
    domain_failures: Array
    nonfinite_trials: Array


class _CertificationOutcome(NamedTuple):
    physical_state: PyTree[Array]
    physical_residual: PyTree[Array]
    physical_auxiliary: Any
    physical_norm: Array
    model_state: PyTree[Array]
    model_residual: PyTree[Array]
    status: Array
    corrected: _DefectCorrectionState | None
    component_evidence: tuple[str, ...]
    notes_suffix: str


def _to_model_state(
    precision: NonlinearPrecisionPolicy, value: PyTree[Any], /
) -> PyTree[Array]:
    return (
        precision.model(value)
        if precision.model_dtype is not None
        else precision.state(value)
    )


def _to_model_residual(
    precision: NonlinearPrecisionPolicy, value: PyTree[Any], /
) -> PyTree[Array]:
    return (
        precision.model(value)
        if precision.model_dtype is not None
        else precision.residual(value)
    )


def _model_solve_termination(
    termination: NonlinearTermination,
    precision: NonlinearPrecisionPolicy,
    defect_correction_steps: int,
    /,
) -> NonlinearTermination:
    abs_tol = termination.absolute_residual
    rel_tol = termination.relative_residual
    max_res = termination.maximum_residual
    if defect_correction_steps > 0 and precision.certificate_dtype is not None:
        model_dtype = (
            precision.model_dtype or precision.residual_dtype or precision.state_dtype
        )
        if model_dtype is not None:
            model_eps = float(jnp.finfo(jnp.dtype(model_dtype)).eps)
            cert_eps = float(jnp.finfo(jnp.dtype(precision.certificate_dtype)).eps)
            if model_eps > cert_eps:
                floor = 8.0 * model_eps
                abs_tol = max(abs_tol, floor)
                if rel_tol > 0.0:
                    rel_tol = max(rel_tol, floor)
                if max_res is not None:
                    max_res = max(max_res, floor)
    return NonlinearTermination(
        absolute_residual=abs_tol,
        relative_residual=rel_tol,
        maximum_residual=max_res,
        absolute_step=termination.absolute_step,
        relative_step=termination.relative_step,
        maximum_steps=termination.maximum_steps,
        maximum_evaluations=(
            None
            if termination.maximum_evaluations is None
            else termination.maximum_evaluations - 2
        ),
        maximum_linear_iterations=termination.maximum_linear_iterations,
        divergence_factor=termination.divergence_factor,
    )


def _defect_linear_policy(
    precision: NonlinearPrecisionPolicy,
    termination: NonlinearTermination,
    /,
) -> LinearSolvePolicy:
    max_steps = (
        64
        if termination.maximum_linear_iterations is None
        else min(64, termination.maximum_linear_iterations)
    )
    base_policy = LinearSolvePolicy(
        GMRES(restart=16),
        tolerance=TolerancePolicy(
            relative=1e-5,
            absolute=0.0,
            max_steps=max_steps,
        ),
        differentiation=DifferentiationPolicy("none"),
    )
    return precision.bind_linear(base_policy)


def _solve_defect_direction(
    state: PyTree[Array],
    residual: PyTree[Array],
    residual_norm: Array,
    model_residual: Callable[[PyTree[Any], Any], tuple[PyTree[Array], Any]],
    args: Any,
    precision: NonlinearPrecisionPolicy,
    linear_policy: LinearSolvePolicy,
    /,
) -> tuple[PyTree[Array], Array, Array, Array, Array, Array, Array, Array]:
    safe_scale = jnp.where(
        residual_norm > 0.0, residual_norm, jnp.ones_like(residual_norm)
    )
    scaled_residual = jax.tree.map(
        lambda leaf: leaf / safe_scale.astype(leaf.dtype), residual
    )
    model_state = _to_model_state(precision, state)
    model_scaled_residual = _to_model_residual(precision, scaled_residual)

    def residual_only(current_state: PyTree[Any]) -> PyTree[Array]:
        return _to_model_residual(precision, model_residual(current_state, args)[0])

    def jvp_action(tangent: PyTree[Any]) -> PyTree[Array]:
        _, directional = jax.jvp(residual_only, (model_state,), (tangent,))
        return directional

    operator = _jacobian_solve_operator(
        FunctionLinearOperator(
            jvp_action,
            source=PyTreeSpace(model_state),
            target=PyTreeSpace(model_scaled_residual),
        )
    )
    rhs = _jacobian_solve_right_hand_side(operator, model_scaled_residual)
    linear_result = solve_linear(LinearSystem(operator), rhs, policy=linear_policy)
    model_direction = _jacobian_solve_direction(operator, linear_result.value)
    cert_direction = precision.certificate(model_direction)
    direction = jax.tree.map(
        lambda leaf: leaf * residual_norm.astype(leaf.dtype), cert_direction
    )
    diag = linear_result.diagnostics
    return (
        direction,
        jnp.asarray(diag.matvec_count, dtype=jnp.int32),
        jnp.asarray(diag.iterations, dtype=jnp.int32),
        jnp.asarray(linear_result.status, dtype=jnp.int32),
        jnp.asarray(diag.rank, dtype=jnp.int32),
        diag.condition_estimate,
        diag.residual_norm,
        jnp.asarray(diag.converged, dtype=jnp.bool_),
    )


def _defect_initial_step_limit(
    problem: NonlinearSystemProblem,
    state: PyTree[Array],
    direction: PyTree[Array],
    args: Any,
    alpha_dtype: DTypeLike,
    du_finite: Array,
    /,
) -> tuple[Array, Array, Array]:
    one = jnp.asarray(1.0, dtype=alpha_dtype)
    zero = jnp.asarray(0.0, dtype=alpha_dtype)
    if problem.step_limit_function is None:
        return (
            one,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(True, dtype=jnp.bool_),
        )
    safe_direction = tree_where(
        du_finite, direction, jax.tree.map(jnp.zeros_like, direction)
    )
    declared_limit = problem.step_limit(state, safe_direction, args)
    bound_finite = jnp.isfinite(declared_limit)
    limit_zero = jnp.asarray(0.0, dtype=declared_limit.dtype)
    limit_one = jnp.asarray(1.0, dtype=declared_limit.dtype)
    bound_valid = (
        bound_finite & (declared_limit > limit_zero) & (declared_limit <= limit_one)
    )
    limit = declared_limit.astype(alpha_dtype)
    if declared_limit.dtype != limit.dtype:
        limit = jnp.where(
            limit.astype(declared_limit.dtype) > declared_limit,
            jnp.nextafter(limit, jnp.full_like(limit, -jnp.inf)),
            limit,
        )
    bound_valid = bound_valid & (limit > zero)
    init_alpha = jnp.where(bound_valid, jnp.minimum(one, limit), zero)
    return init_alpha, bound_finite, bound_valid


def _defect_backtracking_search(
    problem: NonlinearSystemProblem,
    state: PyTree[Array],
    residual: PyTree[Array],
    auxiliary: Any,
    residual_norm: Array,
    direction: PyTree[Array],
    args: Any,
    precision: NonlinearPrecisionPolicy,
    max_evals: Array | None,
    /,
) -> _DefectSearchResult:
    du_finite = tree_allfinite(direction)
    zero_int = jnp.asarray(0, dtype=jnp.int32)
    one_int = jnp.asarray(1, dtype=jnp.int32)
    init_alpha, bound_finite, bound_valid = _defect_initial_step_limit(
        problem, state, direction, args, residual_norm.dtype, du_finite
    )
    can_search = du_finite & bound_valid
    init_domain_failures = (du_finite & bound_finite & (~bound_valid)).astype(jnp.int32)
    init_nonfinite_trials = ((~du_finite) | (~bound_finite)).astype(jnp.int32)
    init_carry = _DefectSearchCarry(
        state=state,
        residual=residual,
        auxiliary=auxiliary,
        residual_norm=residual_norm,
        alpha=init_alpha,
        accepted=jnp.asarray(False, dtype=jnp.bool_),
        halvings=zero_int,
        evals=zero_int,
        domain_failures=init_domain_failures,
        nonfinite_trials=init_nonfinite_trials,
    )

    def cond_fun(carry: _DefectSearchCarry) -> Array:
        has_budget = (
            jnp.asarray(True, dtype=jnp.bool_)
            if max_evals is None
            else carry.evals < max_evals
        )
        return can_search & (~carry.accepted) & (carry.halvings <= 6) & has_budget

    def body_fun(carry: _DefectSearchCarry) -> _DefectSearchCarry:
        trial_u = jax.tree.map(
            lambda u_leaf, d_leaf: u_leaf + carry.alpha.astype(d_leaf.dtype) * d_leaf,
            state,
            direction,
        )
        trial_r_raw, trial_aux = problem.evaluate(trial_u, args)
        trial_r = precision.certificate(trial_r_raw)
        trial_norm = _precision_tree_norm(trial_r, precision)
        trial_finite = (
            tree_allfinite(trial_u) & tree_allfinite(trial_r) & jnp.isfinite(trial_norm)
        )
        trial_valid = problem.valid(trial_u, trial_r, trial_aux, args)
        ok = trial_finite & trial_valid & (trial_norm < residual_norm)
        eval_increment = (
            one_int
            if problem.trial_validity_function is None
            else problem.trial_valid(trial_u, args).astype(jnp.int32)
        )
        next_alpha = jnp.where(
            ok,
            carry.alpha,
            jnp.asarray(0.5, dtype=carry.alpha.dtype) * carry.alpha,
        )
        return _DefectSearchCarry(
            state=tree_where(ok, trial_u, carry.state),
            residual=tree_where(ok, trial_r, carry.residual),
            auxiliary=tree_where(ok, trial_aux, carry.auxiliary),
            residual_norm=jnp.where(ok, trial_norm, carry.residual_norm),
            alpha=next_alpha,
            accepted=ok,
            halvings=carry.halvings + one_int,
            evals=carry.evals + eval_increment,
            domain_failures=carry.domain_failures
            + (trial_finite & (~trial_valid)).astype(jnp.int32),
            nonfinite_trials=carry.nonfinite_trials + (~trial_finite).astype(jnp.int32),
        )

    out = jax.lax.while_loop(cond_fun, body_fun, init_carry)
    scaled_step = jax.tree.map(
        lambda d_leaf: out.alpha.astype(d_leaf.dtype) * d_leaf, direction
    )
    raw_step_norm = _precision_tree_norm(scaled_step, precision)
    step_norm = jnp.where(out.accepted, raw_step_norm, jnp.zeros_like(raw_step_norm))
    return _DefectSearchResult(
        state=out.state,
        residual=out.residual,
        auxiliary=out.auxiliary,
        residual_norm=out.residual_norm,
        accepted=out.accepted,
        evals=out.evals,
        step_norm=step_norm,
        domain_failures=out.domain_failures,
        nonfinite_trials=out.nonfinite_trials,
    )


def _initial_defect_state(
    physical_state: PyTree[Array],
    physical_residual: PyTree[Array],
    physical_auxiliary: Any,
    physical_norm: Array,
    threshold: Array,
    initial_valid: Array,
    base_diagnostics: NonlinearDiagnostics,
    precision: NonlinearPrecisionPolicy,
    /,
) -> _DefectCorrectionState:
    initial_certified = initial_valid & (physical_norm <= threshold)
    zero_int = jnp.asarray(0, dtype=jnp.int32)
    return _DefectCorrectionState(
        state=physical_state,
        residual=physical_residual,
        auxiliary=physical_auxiliary,
        residual_norm=physical_norm,
        certified=initial_certified,
        active=initial_valid & (~initial_certified),
        sweeps=zero_int,
        evals=zero_int,
        jvps=zero_int,
        linear_solves=zero_int,
        linear_iterations=zero_int,
        accepted_steps=zero_int,
        rejected_steps=zero_int,
        domain_failures=zero_int,
        nonfinite_trials=zero_int,
        last_step_norm=precision.decision(base_diagnostics.final_step_norm),
        last_linear_status=jnp.asarray(
            base_diagnostics.final_linear_status, dtype=jnp.int32
        ),
        last_linear_rank=jnp.asarray(base_diagnostics.final_linear_rank, dtype=jnp.int32),
        last_linear_condition_estimate=base_diagnostics.final_linear_condition_estimate,
        last_linear_residual_norm=base_diagnostics.final_linear_residual_norm,
        last_linear_converged=jnp.asarray(
            base_diagnostics.final_linear_converged, dtype=jnp.bool_
        ),
    )


def _run_fp64_defect_correction(
    problem: NonlinearSystemProblem,
    model_residual: Callable[[PyTree[Any], Any], tuple[PyTree[Array], Any]],
    init_state: _DefectCorrectionState,
    threshold: Array,
    args: Any,
    precision: NonlinearPrecisionPolicy,
    termination: NonlinearTermination,
    defect_correction_steps: int,
    eval_budget: Array | None,
    /,
) -> _DefectCorrectionState:
    linear_policy = _defect_linear_policy(precision, termination)
    zero_int = jnp.asarray(0, dtype=jnp.int32)
    one_int = jnp.asarray(1, dtype=jnp.int32)

    def cond_fun(carry: _DefectCorrectionState) -> Array:
        has_budget = (
            jnp.asarray(True, dtype=jnp.bool_)
            if eval_budget is None
            else carry.evals < eval_budget
        )
        return (
            carry.active
            & (~carry.certified)
            & (carry.sweeps < defect_correction_steps)
            & has_budget
        )

    def body_fun(carry: _DefectCorrectionState) -> _DefectCorrectionState:
        (
            direction,
            jvp_count,
            lin_iters,
            lin_status,
            lin_rank,
            lin_cond,
            lin_res,
            lin_conv,
        ) = _solve_defect_direction(
            carry.state,
            carry.residual,
            carry.residual_norm,
            model_residual,
            args,
            precision,
            linear_policy,
        )
        remaining = (
            None
            if eval_budget is None
            else jnp.maximum(zero_int, eval_budget - carry.evals)
        )
        search = _defect_backtracking_search(
            problem,
            carry.state,
            carry.residual,
            carry.auxiliary,
            carry.residual_norm,
            direction,
            args,
            precision,
            remaining,
        )
        next_certified = search.accepted & (search.residual_norm <= threshold)
        cond_dtype = carry.last_linear_condition_estimate.dtype
        res_dtype = carry.last_linear_residual_norm.dtype
        return _DefectCorrectionState(
            state=search.state,
            residual=search.residual,
            auxiliary=search.auxiliary,
            residual_norm=search.residual_norm,
            certified=next_certified,
            active=search.accepted & (~next_certified),
            sweeps=carry.sweeps + one_int,
            evals=carry.evals + search.evals,
            jvps=carry.jvps + jvp_count,
            linear_solves=carry.linear_solves + one_int,
            linear_iterations=carry.linear_iterations + lin_iters,
            accepted_steps=carry.accepted_steps + search.accepted.astype(jnp.int32),
            rejected_steps=carry.rejected_steps + (~search.accepted).astype(jnp.int32),
            domain_failures=carry.domain_failures + search.domain_failures,
            nonfinite_trials=carry.nonfinite_trials + search.nonfinite_trials,
            last_step_norm=jnp.where(
                search.accepted, search.step_norm, carry.last_step_norm
            ),
            last_linear_status=lin_status,
            last_linear_rank=lin_rank,
            last_linear_condition_estimate=lin_cond.astype(cond_dtype),
            last_linear_residual_norm=lin_res.astype(res_dtype),
            last_linear_converged=lin_conv,
        )

    return jax.lax.while_loop(cond_fun, body_fun, init_state)


def _build_mixed_precision_diagnostics(
    base_diag: NonlinearDiagnostics,
    initial_norm: Array,
    physical_norm: Array,
    precision: NonlinearPrecisionPolicy,
    corrected: _DefectCorrectionState | None,
    /,
) -> NonlinearDiagnostics:
    if corrected is None:
        return NonlinearDiagnostics(
            initial_residual_norm=initial_norm,
            final_residual_norm=physical_norm,
            final_step_norm=precision.decision(base_diag.final_step_norm),
            iterations=base_diag.iterations,
            residual_evaluations=base_diag.residual_evaluations + 2,
            jvp_evaluations=base_diag.jvp_evaluations,
            vjp_evaluations=base_diag.vjp_evaluations,
            jacobian_preparations=base_diag.jacobian_preparations,
            linear_solves=base_diag.linear_solves,
            linear_iterations=base_diag.linear_iterations,
            accepted_steps=base_diag.accepted_steps,
            rejected_steps=base_diag.rejected_steps,
            domain_failures=base_diag.domain_failures,
            nonfinite_trials=base_diag.nonfinite_trials,
            acceleration_restarts=base_diag.acceleration_restarts,
            setup_refreshes=base_diag.setup_refreshes,
            numeric_refreshes=base_diag.numeric_refreshes,
            final_forcing=base_diag.final_forcing,
            final_trust_radius=base_diag.final_trust_radius,
            final_linear_status=base_diag.final_linear_status,
            final_linear_rank=base_diag.final_linear_rank,
            final_linear_condition_estimate=base_diag.final_linear_condition_estimate,
            final_linear_residual_norm=base_diag.final_linear_residual_norm,
            final_linear_converged=base_diag.final_linear_converged,
            counts_complete=base_diag.counts_complete,
        )
    has_dc_linear = corrected.linear_solves > 0
    return NonlinearDiagnostics(
        initial_residual_norm=initial_norm,
        final_residual_norm=physical_norm,
        final_step_norm=corrected.last_step_norm,
        iterations=base_diag.iterations + corrected.sweeps,
        residual_evaluations=base_diag.residual_evaluations + 2 + corrected.evals,
        jvp_evaluations=base_diag.jvp_evaluations + corrected.jvps,
        vjp_evaluations=base_diag.vjp_evaluations,
        jacobian_preparations=base_diag.jacobian_preparations,
        linear_solves=base_diag.linear_solves + corrected.linear_solves,
        linear_iterations=base_diag.linear_iterations + corrected.linear_iterations,
        accepted_steps=base_diag.accepted_steps + corrected.accepted_steps,
        rejected_steps=base_diag.rejected_steps + corrected.rejected_steps,
        domain_failures=base_diag.domain_failures + corrected.domain_failures,
        nonfinite_trials=base_diag.nonfinite_trials + corrected.nonfinite_trials,
        acceleration_restarts=base_diag.acceleration_restarts,
        setup_refreshes=base_diag.setup_refreshes,
        numeric_refreshes=base_diag.numeric_refreshes,
        final_forcing=base_diag.final_forcing,
        final_trust_radius=base_diag.final_trust_radius,
        final_linear_status=jnp.where(
            has_dc_linear,
            corrected.last_linear_status,
            base_diag.final_linear_status,
        ),
        final_linear_rank=jnp.where(
            has_dc_linear,
            corrected.last_linear_rank,
            base_diag.final_linear_rank,
        ),
        final_linear_condition_estimate=jnp.where(
            has_dc_linear,
            corrected.last_linear_condition_estimate,
            base_diag.final_linear_condition_estimate,
        ),
        final_linear_residual_norm=jnp.where(
            has_dc_linear,
            corrected.last_linear_residual_norm,
            base_diag.final_linear_residual_norm,
        ),
        final_linear_converged=jnp.where(
            has_dc_linear,
            corrected.last_linear_converged,
            base_diag.final_linear_converged,
        ),
        counts_complete=base_diag.counts_complete,
    )


def _prepare_model_problem(
    problem: NonlinearSystemProblem,
    initial_state: PyTree[Any],
    precision: NonlinearPrecisionPolicy,
    /,
) -> tuple[
    NonlinearSystemProblem,
    PyTree[Array],
    Callable[[PyTree[Any], Any], tuple[PyTree[Array], Any]],
]:
    model_initial = precision.state(initial_state)
    if problem.step_limit_function is not None:
        physical_initial = problem.validate_state(initial_state)
        model_state = precision.state(physical_initial)
        if any(
            physical.dtype != model.dtype
            for physical, model in zip(
                jax.tree.leaves(physical_initial),
                jax.tree.leaves(model_state),
                strict=True,
            )
        ):
            raise ValueError(
                "Mixed-precision state conversion cannot preserve a certified "
                "linear-path step_limit; keep the physical state dtype."
            )

    def model_residual(
        state: PyTree[Any], current_args: Any
    ) -> tuple[PyTree[Array], Any]:
        residual, auxiliary = problem.residual_function(state, current_args), None
        if problem.has_aux:
            residual, auxiliary = residual
        return precision.residual(residual), auxiliary

    def model_validity(
        state: PyTree[Any],
        residual: PyTree[Any],
        auxiliary: Any,
        current_args: Any,
    ) -> ArrayLike:
        if problem.validity_function is None:
            raise RuntimeError("Internal invariant failed: validity_function is None.")
        return problem.validity_function(state, residual, auxiliary, current_args)

    model_problem = NonlinearSystemProblem(
        model_residual,
        has_aux=True,
        validity=(None if problem.validity_function is None else model_validity),
        trial_validity=problem.trial_validity_function,
        trial_validity_id=problem.trial_validity_id,
        potential=problem.potential_function,
        potential_id=problem.potential_id,
        step_limit=problem.step_limit_function,
        step_limit_id=problem.step_limit_id,
        problem_id=f"{problem.problem_id}/mixed-precision",
    )
    return model_problem, model_initial, model_residual


def _apply_defect_correction_stage(
    problem: NonlinearSystemProblem,
    model_residual: Callable[[PyTree[Any], Any], tuple[PyTree[Array], Any]],
    result: NonlinearResult,
    physical_state: PyTree[Array],
    physical_residual: PyTree[Array],
    physical_auxiliary: Any,
    physical_norm: Array,
    threshold: Array,
    initial_valid: Array,
    args: Any,
    precision: NonlinearPrecisionPolicy,
    termination: NonlinearTermination,
    defect_correction_steps: int,
    /,
) -> _CertificationOutcome:
    if defect_correction_steps == 0:
        certified = initial_valid & (physical_norm <= threshold)
        status = jnp.where(
            result.successful & ~certified,
            int(NonlinearStatus.TRANSFORMATION_CERTIFICATION_FAILED),
            result.status,
        ).astype(jnp.int32)
        return _CertificationOutcome(
            physical_state=physical_state,
            physical_residual=physical_residual,
            physical_auxiliary=physical_auxiliary,
            physical_norm=physical_norm,
            model_state=precision.state(result.state),
            model_residual=precision.residual(result.residual),
            status=status,
            corrected=None,
            component_evidence=result.component_evidence,
            notes_suffix="",
        )

    zero_int = jnp.asarray(0, dtype=jnp.int32)
    two_int = jnp.asarray(2, dtype=jnp.int32)
    used_evals = jnp.asarray(result.diagnostics.residual_evaluations, dtype=jnp.int32)
    eval_budget: Array | None = (
        None
        if termination.maximum_evaluations is None
        else jnp.maximum(
            zero_int,
            jnp.asarray(termination.maximum_evaluations, dtype=jnp.int32)
            - (used_evals + two_int),
        )
    )
    init_defect = _initial_defect_state(
        physical_state,
        physical_residual,
        physical_auxiliary,
        physical_norm,
        threshold,
        initial_valid,
        result.diagnostics,
        precision,
    )
    corrected = _run_fp64_defect_correction(
        problem,
        model_residual,
        init_defect,
        threshold,
        args,
        precision,
        termination,
        defect_correction_steps,
        eval_budget,
    )
    status = jnp.where(
        corrected.certified,
        int(NonlinearStatus.SUCCESS),
        jnp.where(
            result.successful | (corrected.sweeps > 0),
            int(NonlinearStatus.TRANSFORMATION_CERTIFICATION_FAILED),
            result.status,
        ),
    ).astype(jnp.int32)
    return _CertificationOutcome(
        physical_state=corrected.state,
        physical_residual=corrected.residual,
        physical_auxiliary=corrected.auxiliary,
        physical_norm=corrected.residual_norm,
        model_state=precision.state(corrected.state),
        model_residual=precision.residual(corrected.residual),
        status=status,
        corrected=corrected,
        component_evidence=(*result.component_evidence, "defect-correction-enabled"),
        notes_suffix=f";defect_correction_steps={defect_correction_steps}",
    )


def _finalize_mixed_precision_result(
    problem: NonlinearSystemProblem,
    result: NonlinearResult,
    initial_norm: Array,
    outcome: _CertificationOutcome,
    precision: NonlinearPrecisionPolicy,
    /,
) -> NonlinearResult:
    notes = (
        f"model={precision.model_dtype};"
        f"direction={precision.direction_dtype};"
        f"certificate={precision.certificate_dtype}"
        f"{outcome.notes_suffix}"
    )
    diagnostics = _build_mixed_precision_diagnostics(
        result.diagnostics,
        initial_norm,
        outcome.physical_norm,
        precision,
        outcome.corrected,
    )
    provenance = NonlinearProvenance(
        problem_id=problem.problem_id,
        method_id=result.provenance.method_id,
        derivative_id=result.provenance.derivative_id,
        globalization_id=result.provenance.globalization_id,
        linear_plan_id=result.provenance.linear_plan_id,
        precision_policy_id=precision.policy_id,
        notes=notes,
    )
    children = (
        {}
        if result.precision_evidence is None
        else {"model-solve": result.precision_evidence}
    )
    output_state = jax.tree.map(precision.output, outcome.physical_state)
    precision_evidence = precision.evidence_for(
        outcome.model_state,
        outcome.model_residual,
        children=children,
        output_value=output_state,
    )
    return NonlinearResult(
        state=output_state,
        residual=outcome.physical_residual,
        auxiliary=outcome.physical_auxiliary,
        status=outcome.status,
        diagnostics=diagnostics,
        provenance=provenance,
        transformation_evidence=NonlinearTransformationEvidence(
            state=outcome.model_state,
            residual=outcome.model_residual,
            auxiliary=result.auxiliary,
        ),
        precision_evidence=precision_evidence,
        attempts=result.attempts,
        component_evidence=outcome.component_evidence,
    )


@final
class MixedPrecisionRootExecution(StrictModule):
    """Model-precision solve followed by higher-precision physical certification."""

    precision: NonlinearPrecisionPolicy
    defect_correction_steps: int = eqx.field(static=True)

    def __init__(
        self,
        precision: NonlinearPrecisionPolicy | None = None,
        /,
        *,
        defect_correction_steps: int = 0,
    ) -> None:
        policy = NonlinearPrecisionPolicy() if precision is None else precision
        if not isinstance(policy, NonlinearPrecisionPolicy):
            raise TypeError("precision must be NonlinearPrecisionPolicy or None.")
        if isinstance(defect_correction_steps, bool) or not isinstance(
            defect_correction_steps, int
        ):
            raise TypeError("defect_correction_steps must be an int.")
        if defect_correction_steps < 0:
            raise ValueError("defect_correction_steps must be non-negative.")
        self.precision = policy
        self.defect_correction_steps = defect_correction_steps

    @checked
    def solve(
        self,
        problem: NonlinearSystemProblem,
        initial_state: PyTree[Any],
        method: AbstractNonlinearMethod,
        termination: NonlinearTermination,
        /,
        *,
        args: Any = None,
    ) -> NonlinearResult:
        self.precision.validate_tolerance(termination.absolute_residual)
        if (
            termination.maximum_evaluations is not None
            and termination.maximum_evaluations < 3
        ):
            raise ValueError(
                "Mixed-precision root execution requires at least three residual "
                "evaluations to solve and certify the physical problem."
            )
        model_termination = _model_solve_termination(
            termination, self.precision, self.defect_correction_steps
        )
        model_problem, model_initial, model_residual = _prepare_model_problem(
            problem, initial_state, self.precision
        )
        if isinstance(method, (NewtonKrylov, NewtonTrustRegion)):
            result = method.solve(
                model_problem,
                model_initial,
                termination=model_termination,
                args=args,
                precision=self.precision,
            )
        else:
            result = method.solve(
                model_problem,
                model_initial,
                termination=model_termination,
                args=args,
            )
        physical_state = self.precision.certificate(result.state)
        physical_residual, physical_auxiliary = problem.evaluate(physical_state, args)
        physical_residual = self.precision.certificate(physical_residual)
        initial_residual, _ = problem.evaluate(
            self.precision.certificate(initial_state), args
        )
        initial_residual = self.precision.certificate(initial_residual)
        physical_norm = _precision_tree_norm(physical_residual, self.precision)
        initial_norm = _precision_tree_norm(initial_residual, self.precision)
        finite = tree_allfinite(physical_state) & tree_allfinite(physical_residual)
        valid = problem.valid(physical_state, physical_residual, physical_auxiliary, args)
        threshold = self.precision.decision(termination.residual_threshold(initial_norm))
        outcome = _apply_defect_correction_stage(
            problem,
            model_residual,
            result,
            physical_state,
            physical_residual,
            physical_auxiliary,
            physical_norm,
            threshold,
            finite & valid,
            args,
            self.precision,
            termination,
            self.defect_correction_steps,
        )
        return _finalize_mixed_precision_result(
            problem, result, initial_norm, outcome, self.precision
        )


__all__ = [
    "MixedPrecisionRootExecution",
    "NormReduction",
    "ShardedNonlinearPolicy",
]
