#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from numbers import Real
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._strict import StrictModule
from .._tree_math import tree_allfinite, tree_negative, tree_where
from ..linalg import (
    AbstractLinearOperator,
    AbstractVectorSpace,
    IdentityLinearOperator,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSolveStatus,
    LinearSystem,
    ScaledLinearOperator,
    solve as solve_linear,
    SumLinearOperator,
)
from ..typing import parse
from ._linearization import (
    _jacobian_jvp_actions,
    JacobianPolicy,
    prepare_jacobian,
    PreparedJacobian,
)
from ._precision import NonlinearPrecisionPolicy
from ._types import (
    AbstractNonlinearMethod,
    NonlinearCapabilities,
    NonlinearDiagnostics,
    NonlinearProvenance,
    NonlinearResult,
    NonlinearStatus,
    NonlinearSystemProblem,
    NonlinearTermination,
)


PseudoTransientAcceptance: TypeAlias = Literal["monotone", "linear-reduction"]
PseudoTransientNormReference: TypeAlias = Literal["initial", "peak"]


def _validate_positive_float(value: object, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    parsed = float(value)
    if not isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return parsed


def _validate_optional_callback(
    callback_name: str,
    id_name: str,
    callback: Any,
    callback_id: str | None,
    /,
) -> tuple[Any, str | None]:
    if (callback is None) != (callback_id is None):
        raise ValueError(f"{callback_name} and {id_name} must be supplied together.")
    if callback is not None and not callable(callback):
        raise TypeError(f"{callback_name} must be callable or None.")
    if callback_id is not None:
        if not isinstance(callback_id, str):
            raise TypeError(f"{id_name} must be a string or None.")
        if not callback_id:
            raise ValueError(f"{id_name} must be a non-empty string.")
    return callback, callback_id


def _validate_step_controls(
    initial_step: float,
    minimum_step: float,
    maximum_step: float,
    growth_limit: float,
    rejection_shrink: float,
    /,
) -> tuple[float, float, float, float, float]:
    names = (
        "initial_step",
        "minimum_step",
        "maximum_step",
        "growth_limit",
        "rejection_shrink",
    )
    raw = (initial_step, minimum_step, maximum_step, growth_limit, rejection_shrink)
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in raw):
        raise TypeError("Pseudo-transient controls must be real numbers.")
    initial = float(initial_step)
    minimum = float(minimum_step)
    maximum = float(maximum_step)
    growth = float(growth_limit)
    shrink = float(rejection_shrink)
    values = (initial, minimum, maximum, growth, shrink)
    if any(not isfinite(value) or value <= 0.0 for value in values):
        raise ValueError(
            f"Pseudo-transient controls ({', '.join(names)}) must be finite and positive."
        )
    if not minimum <= initial <= maximum:
        raise ValueError("Pseudo steps must satisfy minimum <= initial <= maximum.")
    if growth < 1.0 or shrink >= 1.0:
        raise ValueError(
            "growth_limit must exceed one and rejection_shrink be below one."
        )
    return values


def _validate_stalled_steps(stalled_steps: int | None, /) -> int | None:
    if stalled_steps is None:
        return None
    if isinstance(stalled_steps, bool) or not isinstance(stalled_steps, int):
        raise TypeError("stalled_steps must be an exact integer or None.")
    if stalled_steps < 2:
        raise ValueError("stalled_steps must be at least 2 or None.")
    return stalled_steps


@final
class ObservableSettledPolicy(StrictModule):
    """Stop a pseudo-transient solve once tracked observables settle behind a residual gate."""

    observable: Callable[[PyTree[Array], Any], ArrayLike]
    window: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    relative_residual_gate: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        observable: Callable[[PyTree[Array], Any], ArrayLike],
        *,
        window: int = 5,
        tolerance: float = 1e-5,
        relative_residual_gate: float = 1e-2,
        policy_id: str,
    ) -> None:
        if not callable(observable):
            raise TypeError("observable must be callable.")
        if isinstance(window, bool) or not isinstance(window, int):
            raise TypeError("window must be an exact integer.")
        if window < 2:
            raise ValueError("window must be at least 2.")
        tolerance_ = _validate_positive_float(tolerance, "tolerance")
        gate_ = _validate_positive_float(relative_residual_gate, "relative_residual_gate")
        if not isinstance(policy_id, str):
            raise TypeError("policy_id must be a string.")
        if not policy_id:
            raise ValueError("policy_id must be a non-empty string.")
        self.observable = observable
        self.window = window
        self.tolerance = tolerance_
        self.relative_residual_gate = gate_
        self.policy_id = policy_id


@final
class _PseudoRun(StrictModule):
    state: PyTree[Array]
    residual: PyTree[Array]
    auxiliary: Any
    initial_norm: Array
    peak_norm: Array
    norm: Array
    step_norm: Array
    pseudo_step: Array
    iteration: Array
    residual_evaluations: Array
    jvp_evaluations: Array
    jacobian_preparations: Array
    linear_solves: Array
    linear_iterations: Array
    accepted_steps: Array
    rejected_steps: Array
    domain_failures: Array
    nonfinite_trials: Array
    stall_count: Array
    observable_buffer: Array | None
    observable_count: Array | None
    final_linear_status: Array
    final_linear_residual_norm: Array
    final_linear_converged: Array
    status: Array


def _evaluate_observable_vector(
    policy: ObservableSettledPolicy,
    state: PyTree[Array],
    args: Any,
    /,
) -> Array:
    array = jnp.asarray(policy.observable(state, args))
    if not jnp.issubdtype(array.dtype, jnp.floating):
        raise TypeError(
            "ObservableSettledPolicy.observable must return real floating values."
        )
    if array.ndim > 1:
        raise ValueError(
            "ObservableSettledPolicy.observable must return a scalar or 1D array."
        )
    flat = jnp.reshape(array, (-1,))
    if flat.shape[0] < 1:
        raise ValueError(
            "ObservableSettledPolicy.observable must return at least one value."
        )
    return flat


def _initialize_observable_state(
    policy: ObservableSettledPolicy | None,
    state: PyTree[Array],
    args: Any,
    /,
) -> tuple[Array | None, Array | None]:
    if policy is None:
        return None, None
    abstract = eqx.filter_eval_shape(_evaluate_observable_vector, policy, state, args)
    if not isinstance(abstract, jax.ShapeDtypeStruct):
        raise TypeError("ObservableSettledPolicy.observable must return an array.")
    return (
        jnp.zeros((policy.window, abstract.shape[0]), dtype=abstract.dtype),
        jnp.asarray(0, dtype=jnp.int32),
    )


def _update_settled_buffer(
    policy: ObservableSettledPolicy | None,
    buffer: Array | None,
    count: Array | None,
    candidate: PyTree[Array],
    args: Any,
    accepted: Array,
    candidate_norm: Array,
    ref_norm: Array,
    /,
) -> tuple[Array | None, Array | None, Array]:
    if policy is None:
        return None, None, jnp.asarray(False, dtype=jnp.bool_)
    if buffer is None or count is None:
        raise RuntimeError(
            "Internal invariant failed: observable tracking buffer must be initialized."
        )
    obs_value = jax.lax.cond(
        accepted,
        lambda _: _evaluate_observable_vector(policy, candidate, args),
        lambda _: jnp.zeros((buffer.shape[1],), dtype=buffer.dtype),
        operand=None,
    )
    window = jnp.asarray(policy.window, dtype=jnp.int32)
    slot = count % window
    next_buffer = jnp.where(accepted, buffer.at[slot].set(obs_value), buffer)
    next_count = count + accepted.astype(jnp.int32)
    obs_finite = jnp.all(jnp.isfinite(next_buffer))
    spread = jnp.max(jnp.max(next_buffer, axis=0) - jnp.min(next_buffer, axis=0))
    gate_threshold = (
        jnp.asarray(policy.relative_residual_gate, dtype=ref_norm.dtype) * ref_norm
    )
    tolerance = jnp.asarray(policy.tolerance, dtype=spread.dtype)
    settled = (
        accepted
        & (next_count >= window)
        & obs_finite
        & jnp.isfinite(spread)
        & (candidate_norm <= gate_threshold)
        & (spread <= tolerance)
    )
    return next_buffer, next_count, settled


def _build_lhs_problem(
    method: PseudoTransient,
    problem: NonlinearSystemProblem,
    /,
) -> NonlinearSystemProblem:
    if method.linearization_residual is None:
        return problem
    return NonlinearSystemProblem(
        method.linearization_residual,
        state_space=problem.state_space,
        residual_space=problem.residual_space,
        has_aux=False,
        trial_validity=problem.trial_validity_function,
        trial_validity_id=problem.trial_validity_id,
        linear_setup=problem.linear_setup_function,
        problem_id=f"{problem.problem_id}/linearization:{method.linearization_residual_id}",
    )


def _build_mass_operator(
    method: PseudoTransient,
    state: PyTree[Array],
    residual: PyTree[Array],
    args: Any,
    state_space: AbstractVectorSpace,
    residual_space: AbstractVectorSpace,
    /,
) -> AbstractLinearOperator:
    if method.mass_operator_factory is None:
        return IdentityLinearOperator(state_space)
    mass_op = method.mass_operator_factory(state, residual, args)
    if not isinstance(mass_op, AbstractLinearOperator):
        raise TypeError("mass_operator_factory must return an AbstractLinearOperator.")
    if mass_op.batch_shape:
        raise ValueError(
            "mass_operator_factory must return an unbatched linear operator."
        )
    if not state_space.compatible(mass_op.source) or not residual_space.compatible(
        mass_op.target
    ):
        raise ValueError(
            "mass_operator_factory source and target spaces must match the problem spaces."
        )
    return mass_op


def _bind_step_linear_policy(
    method: PseudoTransient,
    problem: NonlinearSystemProblem,
    state: PyTree[Array],
    args: Any,
    mass_op: AbstractLinearOperator,
    inv_step: Array,
    /,
) -> LinearSolvePolicy:
    linear_policy = method.precision.bind_linear(method.linear)
    setup_base = problem.linear_setup(state, args)
    if setup_base is None:
        return linear_policy
    preconditioning = linear_policy.preconditioning
    if preconditioning is None:
        raise ValueError("setup_operator requires a preconditioning policy.")
    shifted_setup = SumLinearOperator(
        setup_base,
        ScaledLinearOperator(mass_op, inv_step),
    )
    return eqx.tree_at(
        lambda selected: selected.preconditioning,
        linear_policy,
        preconditioning.with_setup_operator(shifted_setup),
    )


def _apply_step_controls(
    method: PseudoTransient,
    problem: NonlinearSystemProblem,
    state: PyTree[Array],
    direction: PyTree[Array],
    args: Any,
    state_space: AbstractVectorSpace,
    /,
) -> tuple[PyTree[Array], Array, Array]:
    damped = (
        direction
        if method.step_relaxation is None
        else state_space.validate(method.step_relaxation(state, direction, args))
    )
    bound_finite = jnp.asarray(True, dtype=jnp.bool_)
    bound_valid = jnp.asarray(True, dtype=jnp.bool_)
    if problem.step_limit_function is not None:
        declared_limit = problem.step_limit(state, damped, args)
        bound_finite = jnp.isfinite(declared_limit)
        zero_limit = jnp.asarray(0.0, dtype=declared_limit.dtype)
        one_limit = jnp.asarray(1.0, dtype=declared_limit.dtype)
        bound_valid = (
            bound_finite & (declared_limit > zero_limit) & (declared_limit <= one_limit)
        )
        safe_limit = jnp.where(bound_valid, declared_limit, zero_limit)
        scaled = jax.tree.map(
            lambda leaf: leaf * safe_limit.astype(leaf.dtype),
            damped,
        )
        damped = tree_where(bound_valid, scaled, jax.tree.map(jnp.zeros_like, damped))
    return damped, bound_finite, bound_valid


def _evaluate_acceptance_and_step(
    method: PseudoTransient,
    linear_result: LinearSolveResult,
    current_norm: Array,
    current_step: Array,
    candidate_norm: Array,
    candidate_finite: Array,
    candidate_valid: Array,
    bound_valid: Array,
    /,
) -> tuple[Array, Array]:
    step_dtype = current_step.dtype
    eps_norm = jnp.asarray(1e-30, dtype=current_norm.dtype)
    safe_candidate_norm = jnp.where(candidate_finite, candidate_norm, current_norm)
    ratio = (current_norm / jnp.maximum(safe_candidate_norm, eps_norm)).astype(step_dtype)
    min_step = jnp.asarray(method.minimum_step, dtype=step_dtype)
    max_step = jnp.asarray(method.maximum_step, dtype=step_dtype)
    growth_limit = jnp.asarray(method.growth_limit, dtype=step_dtype)
    rejection_shrink = jnp.asarray(method.rejection_shrink, dtype=step_dtype)
    grown = jnp.clip(current_step * jnp.minimum(ratio, growth_limit), min_step, max_step)
    rejected_step = jnp.maximum(min_step, rejection_shrink * current_step)

    match method.acceptance:
        case "monotone":
            linear_ok = jnp.all(linear_result.diagnostics.converged)
            accepted = (
                linear_ok
                & bound_valid
                & candidate_finite
                & candidate_valid
                & (candidate_norm < current_norm)
            )
            next_step = jnp.where(accepted, grown, rejected_step)
        case "linear-reduction":
            rel_res = linear_result.diagnostics.relative_residual
            tol = jnp.asarray(method.linear_reduction_tolerance, dtype=rel_res.dtype)
            linear_status = jnp.asarray(linear_result.status, dtype=jnp.int32)
            inexact_status_ok = (
                linear_status
                == jnp.asarray(
                    int(LinearSolveStatus.MAXIMUM_STEPS_REACHED), dtype=jnp.int32
                )
            ) | (
                linear_status
                == jnp.asarray(int(LinearSolveStatus.RESIDUAL_TOO_LARGE), dtype=jnp.int32)
            )
            linear_ok = jnp.all(
                linear_result.diagnostics.converged
                | (
                    inexact_status_ok
                    & linear_result.diagnostics.finite
                    & jnp.isfinite(rel_res)
                    & (rel_res <= tol)
                )
            )
            accepted = linear_ok & bound_valid & candidate_finite & candidate_valid
            smooth_shrink = jnp.maximum(
                min_step,
                current_step * jnp.maximum(rejection_shrink, ratio),
            )
            accepted_step = jnp.where(
                candidate_norm <= current_norm, grown, smooth_shrink
            )
            next_step = jnp.where(accepted, accepted_step, rejected_step)
        case unreachable:
            assert_never(unreachable)
    return accepted, jnp.asarray(next_step, dtype=step_dtype)


def _reference_norm(
    norm_reference: PseudoTransientNormReference,
    initial_norm: Array,
    peak_norm: Array,
    candidate_norm: Array,
    candidate_finite: Array,
    /,
) -> tuple[Array, Array]:
    safe_candidate_norm = jnp.where(candidate_finite, candidate_norm, peak_norm)
    candidate_peak = jnp.maximum(peak_norm, safe_candidate_norm)
    match norm_reference:
        case "initial":
            return candidate_peak, initial_norm
        case "peak":
            return candidate_peak, candidate_peak
        case unreachable:
            assert_never(unreachable)


def _next_run_status(
    converged: Array,
    stagnated: Array,
    linear_exhausted: Array,
    failed_at_floor: Array,
    /,
) -> Array:
    return jnp.where(
        converged,
        jnp.asarray(int(NonlinearStatus.SUCCESS), dtype=jnp.int32),
        jnp.where(
            stagnated,
            jnp.asarray(int(NonlinearStatus.RESIDUAL_STAGNATION), dtype=jnp.int32),
            jnp.where(
                linear_exhausted,
                jnp.asarray(
                    int(NonlinearStatus.MAXIMUM_LINEAR_ITERATIONS_REACHED),
                    dtype=jnp.int32,
                ),
                jnp.where(
                    failed_at_floor,
                    jnp.asarray(int(NonlinearStatus.LINE_SEARCH_FAILED), dtype=jnp.int32),
                    jnp.asarray(int(NonlinearStatus.ITERATING), dtype=jnp.int32),
                ),
            ),
        ),
    )


def _provenance_notes(method: PseudoTransient, /) -> str:
    entries: list[str] = []
    if method.mass_operator_id is not None:
        entries.append(f"mass={method.mass_operator_id}")
    if method.linearization_residual_id is not None:
        entries.append(f"linearization={method.linearization_residual_id}")
    if method.acceptance != "monotone":
        entries.append(
            f"acceptance={method.acceptance};"
            f"linear-reduction-tolerance={method.linear_reduction_tolerance:g}"
        )
    if method.norm_reference != "initial":
        entries.append(f"norm-reference={method.norm_reference}")
    if method.step_relaxation_id is not None:
        entries.append(f"step-relaxation={method.step_relaxation_id}")
    if method.stalled_steps is not None:
        entries.append(f"stalled-steps={method.stalled_steps}")
    if method.observable_settled is not None:
        obs = method.observable_settled
        entries.append(
            f"observable-settled={obs.policy_id};"
            f"observable-window={obs.window};"
            f"observable-tolerance={obs.tolerance:g};"
            f"observable-residual-gate={obs.relative_residual_gate:g}"
        )
    return ";".join(entries)


@final
class PseudoTransient(AbstractNonlinearMethod):
    """SER-adaptive pseudo-transient continuation for difficult roots."""

    jacobian: JacobianPolicy
    linear: LinearSolvePolicy
    initial_step: float = eqx.field(static=True)
    minimum_step: float = eqx.field(static=True)
    maximum_step: float = eqx.field(static=True)
    growth_limit: float = eqx.field(static=True)
    rejection_shrink: float = eqx.field(static=True)
    precision: NonlinearPrecisionPolicy
    mass_operator_factory: (
        Callable[[PyTree[Array], PyTree[Array], Any], AbstractLinearOperator] | None
    )
    mass_operator_id: str | None = eqx.field(static=True)
    linearization_residual: Callable[[PyTree[Array], Any], PyTree[Array]] | None
    linearization_residual_id: str | None = eqx.field(static=True)
    acceptance: PseudoTransientAcceptance = eqx.field(static=True)
    linear_reduction_tolerance: float = eqx.field(static=True)
    norm_reference: PseudoTransientNormReference = eqx.field(static=True)
    step_relaxation: Callable[[PyTree[Array], PyTree[Array], Any], PyTree[Array]] | None
    step_relaxation_id: str | None = eqx.field(static=True)
    stalled_steps: int | None = eqx.field(static=True)
    observable_settled: ObservableSettledPolicy | None

    def __init__(
        self,
        *,
        jacobian: JacobianPolicy | None = None,
        linear: LinearSolvePolicy | None = None,
        initial_step: float = 1e-2,
        minimum_step: float = 1e-12,
        maximum_step: float = 1e12,
        growth_limit: float = 10.0,
        rejection_shrink: float = 0.25,
        precision: NonlinearPrecisionPolicy | None = None,
        mass_operator_factory: Callable[
            [PyTree[Array], PyTree[Array], Any], AbstractLinearOperator
        ]
        | None = None,
        mass_operator_id: str | None = None,
        linearization_residual: Callable[[PyTree[Array], Any], PyTree[Array]]
        | None = None,
        linearization_residual_id: str | None = None,
        acceptance: PseudoTransientAcceptance = "monotone",
        linear_reduction_tolerance: float = 0.9,
        norm_reference: PseudoTransientNormReference = "initial",
        step_relaxation: Callable[[PyTree[Array], PyTree[Array], Any], PyTree[Array]]
        | None = None,
        step_relaxation_id: str | None = None,
        stalled_steps: int | None = None,
        observable_settled: ObservableSettledPolicy | None = None,
    ) -> None:
        jacobian_ = JacobianPolicy() if jacobian is None else jacobian
        linear_ = LinearSolvePolicy() if linear is None else linear
        precision_ = NonlinearPrecisionPolicy() if precision is None else precision
        if not isinstance(jacobian_, JacobianPolicy):
            raise TypeError("jacobian must be JacobianPolicy or None.")
        if not isinstance(linear_, LinearSolvePolicy):
            raise TypeError("linear must be LinearSolvePolicy or None.")
        if not isinstance(precision_, NonlinearPrecisionPolicy):
            raise TypeError("precision must be NonlinearPrecisionPolicy or None.")
        values = _validate_step_controls(
            initial_step,
            minimum_step,
            maximum_step,
            growth_limit,
            rejection_shrink,
        )
        mass_factory_, mass_id_ = _validate_optional_callback(
            "mass_operator_factory",
            "mass_operator_id",
            mass_operator_factory,
            mass_operator_id,
        )
        lin_res_, lin_res_id_ = _validate_optional_callback(
            "linearization_residual",
            "linearization_residual_id",
            linearization_residual,
            linearization_residual_id,
        )
        relax_, relax_id_ = _validate_optional_callback(
            "step_relaxation",
            "step_relaxation_id",
            step_relaxation,
            step_relaxation_id,
        )
        acceptance_ = parse(acceptance, PseudoTransientAcceptance, "acceptance")
        norm_reference_ = parse(
            norm_reference, PseudoTransientNormReference, "norm_reference"
        )
        lin_tol_ = _validate_positive_float(
            linear_reduction_tolerance, "linear_reduction_tolerance"
        )
        if lin_tol_ > 1.0:
            raise ValueError("linear_reduction_tolerance must lie in (0, 1].")
        stalled_ = _validate_stalled_steps(stalled_steps)
        if observable_settled is not None and not isinstance(
            observable_settled, ObservableSettledPolicy
        ):
            raise TypeError("observable_settled must be ObservableSettledPolicy or None.")
        self.jacobian = jacobian_
        self.linear = linear_
        (
            self.initial_step,
            self.minimum_step,
            self.maximum_step,
            self.growth_limit,
            self.rejection_shrink,
        ) = values
        self.precision = precision_
        self.mass_operator_factory = mass_factory_
        self.mass_operator_id = mass_id_
        self.linearization_residual = lin_res_
        self.linearization_residual_id = lin_res_id_
        self.acceptance = acceptance_
        self.linear_reduction_tolerance = lin_tol_
        self.norm_reference = norm_reference_
        self.step_relaxation = relax_
        self.step_relaxation_id = relax_id_
        self.stalled_steps = stalled_
        self.observable_settled = observable_settled

    @property
    def method_id(self) -> str:
        parts = ["pseudo-transient-ser"]
        if self.linearization_residual_id is not None:
            parts.append("defect-correction")
        if self.acceptance != "monotone":
            parts.append(self.acceptance)
        return "/".join(parts)

    @property
    def capabilities(self) -> NonlinearCapabilities:
        return NonlinearCapabilities(
            matrix_free=True,
            prepared_refresh=False,
            jit=True,
            implicit_differentiation=self.observable_settled is None,
        )

    def _initialize_run(
        self,
        problem: NonlinearSystemProblem,
        state: PyTree[Array],
        residual: PyTree[Array],
        auxiliary: Any,
        initial_evaluations: int,
        termination: NonlinearTermination,
        args: Any,
        /,
    ) -> _PseudoRun:
        norm = self.precision.norm(problem.residual_space, residual)
        finite = tree_allfinite(state) & tree_allfinite(residual)
        valid = problem.valid(state, residual, auxiliary, args)
        converged = finite & valid & (norm <= termination.residual_threshold(norm))
        initial_norm = jnp.maximum(norm, jnp.asarray(1e-30, dtype=norm.dtype))
        obs_buffer, obs_count = _initialize_observable_state(
            self.observable_settled, state, args
        )
        zero_i32 = jnp.asarray(0, dtype=jnp.int32)
        return _PseudoRun(
            state=state,
            residual=residual,
            auxiliary=auxiliary,
            initial_norm=initial_norm,
            peak_norm=initial_norm,
            norm=norm,
            step_norm=jnp.asarray(0.0, dtype=norm.dtype),
            pseudo_step=jnp.asarray(
                self.initial_step,
                dtype=jnp.real(jax.tree.leaves(state)[0]).dtype,
            ),
            iteration=zero_i32,
            residual_evaluations=jnp.asarray(initial_evaluations, dtype=jnp.int32),
            jvp_evaluations=zero_i32,
            jacobian_preparations=zero_i32,
            linear_solves=zero_i32,
            linear_iterations=zero_i32,
            accepted_steps=zero_i32,
            rejected_steps=zero_i32,
            domain_failures=(finite & ~valid).astype(jnp.int32),
            nonfinite_trials=(~finite).astype(jnp.int32),
            stall_count=zero_i32,
            observable_buffer=obs_buffer,
            observable_count=obs_count,
            final_linear_status=jnp.asarray(-1, dtype=jnp.int32),
            final_linear_residual_norm=jnp.asarray(jnp.nan, dtype=norm.dtype),
            final_linear_converged=jnp.asarray(False, dtype=jnp.bool_),
            status=jnp.where(
                converged,
                jnp.asarray(int(NonlinearStatus.SUCCESS), dtype=jnp.int32),
                jnp.where(
                    finite & valid,
                    jnp.asarray(int(NonlinearStatus.ITERATING), dtype=jnp.int32),
                    jnp.where(
                        finite,
                        jnp.asarray(
                            int(NonlinearStatus.UNRECOVERABLE_DOMAIN_FAILURE),
                            dtype=jnp.int32,
                        ),
                        jnp.asarray(
                            int(NonlinearStatus.NONFINITE_INPUT), dtype=jnp.int32
                        ),
                    ),
                ),
            ),
        )

    def _solve_step_direction(
        self,
        current: _PseudoRun,
        problem: NonlinearSystemProblem,
        lhs_problem: NonlinearSystemProblem,
        state_space: AbstractVectorSpace,
        residual_space: AbstractVectorSpace,
        args: Any,
        /,
    ) -> tuple[PreparedJacobian, LinearSolveResult, PyTree[Array], Array, Array]:
        jacobian = prepare_jacobian(lhs_problem, current.state, self.jacobian, args)
        mass_op = _build_mass_operator(
            self,
            current.state,
            current.residual,
            args,
            state_space,
            residual_space,
        )
        leaf_dtype = jax.tree.leaves(current.state)[0].dtype
        inv_step = (
            jnp.asarray(1.0, dtype=current.pseudo_step.dtype) / current.pseudo_step
        ).astype(leaf_dtype)
        operator = SumLinearOperator(
            jacobian.operator,
            ScaledLinearOperator(mass_op, inv_step),
        )
        linear_policy = _bind_step_linear_policy(
            self, problem, current.state, args, mass_op, inv_step
        )
        linear_result = solve_linear(
            LinearSystem(operator),
            tree_negative(current.residual),
            policy=linear_policy,
        )
        damped_direction, bound_finite, bound_valid = _apply_step_controls(
            self, problem, current.state, linear_result.value, args, state_space
        )
        return jacobian, linear_result, damped_direction, bound_finite, bound_valid

    def _evaluate_step_status(
        self,
        current: _PseudoRun,
        state_space: AbstractVectorSpace,
        termination: NonlinearTermination,
        accepted: Array,
        candidate_norm: Array,
        ref_norm: Array,
        settled: Array,
        step_norm: Array,
        next_pseudo_step: Array,
        next_linear: Array,
        /,
    ) -> tuple[Array, Array]:
        one_i32 = jnp.asarray(1, dtype=jnp.int32)
        converged = (
            accepted & (candidate_norm <= termination.residual_threshold(ref_norm))
        ) | settled
        improved = accepted & (candidate_norm < current.norm)
        next_stall_count = jnp.where(
            improved,
            jnp.asarray(0, dtype=jnp.int32),
            current.stall_count + one_i32,
        )
        step_stagnated = (
            accepted
            & ~converged
            & (
                step_norm
                <= termination.step_threshold(
                    self.precision.norm(state_space, current.state)
                )
            )
        )
        residual_stalled = (
            jnp.asarray(False, dtype=jnp.bool_)
            if self.stalled_steps is None
            else (~converged)
            & (next_stall_count >= jnp.asarray(self.stalled_steps, dtype=jnp.int32))
        )
        linear_exhausted = (
            jnp.asarray(False, dtype=jnp.bool_)
            if termination.maximum_linear_iterations is None
            else next_linear
            >= jnp.asarray(termination.maximum_linear_iterations, dtype=jnp.int32)
        )
        min_step = jnp.asarray(self.minimum_step, dtype=next_pseudo_step.dtype)
        status = _next_run_status(
            converged,
            step_stagnated | residual_stalled,
            linear_exhausted,
            (~accepted) & (next_pseudo_step <= min_step),
        )
        return next_stall_count, status

    def _evaluate_candidate(
        self,
        current: _PseudoRun,
        problem: NonlinearSystemProblem,
        residual_space: AbstractVectorSpace,
        damped_direction: PyTree[Array],
        bound_valid: Array,
        args: Any,
        /,
    ) -> tuple[PyTree[Array], PyTree[Array], Any, Array, Array, Array]:
        candidate = jax.tree.map(
            lambda value, delta: jnp.asarray(value + delta, dtype=value.dtype),
            current.state,
            damped_direction,
        )
        candidate_residual, candidate_auxiliary = jax.lax.cond(
            bound_valid,
            lambda _: problem.evaluate(candidate, args),
            lambda _: (current.residual, current.auxiliary),
            operand=None,
        )
        candidate_norm = self.precision.norm(residual_space, candidate_residual)
        candidate_finite = tree_allfinite(candidate) & tree_allfinite(candidate_residual)
        candidate_valid = problem.valid(
            candidate, candidate_residual, candidate_auxiliary, args
        )
        return (
            candidate,
            candidate_residual,
            candidate_auxiliary,
            candidate_norm,
            candidate_finite,
            candidate_valid,
        )

    def _step_acceptance_and_update(
        self,
        current: _PseudoRun,
        problem: NonlinearSystemProblem,
        state_space: AbstractVectorSpace,
        residual_space: AbstractVectorSpace,
        termination: NonlinearTermination,
        args: Any,
        jacobian: PreparedJacobian,
        linear_result: LinearSolveResult,
        damped_direction: PyTree[Array],
        bound_finite: Array,
        bound_valid: Array,
        /,
    ) -> _PseudoRun:
        (
            candidate,
            candidate_residual,
            candidate_auxiliary,
            candidate_norm,
            candidate_finite,
            candidate_valid,
        ) = self._evaluate_candidate(
            current, problem, residual_space, damped_direction, bound_valid, args
        )
        accepted, next_pseudo_step = _evaluate_acceptance_and_step(
            self,
            linear_result,
            current.norm,
            current.pseudo_step,
            candidate_norm,
            candidate_finite,
            candidate_valid,
            bound_valid,
        )
        updated_peak = jnp.maximum(current.peak_norm, current.norm)
        candidate_peak, ref_norm = _reference_norm(
            self.norm_reference,
            current.initial_norm,
            updated_peak,
            candidate_norm,
            candidate_finite,
        )
        next_obs_buf, next_obs_count, settled = _update_settled_buffer(
            self.observable_settled,
            current.observable_buffer,
            current.observable_count,
            candidate,
            args,
            accepted,
            candidate_norm,
            ref_norm,
        )
        step_norm = self.precision.norm(state_space, damped_direction)
        one_i32 = jnp.asarray(1, dtype=jnp.int32)
        next_linear = current.linear_iterations + jnp.sum(
            linear_result.diagnostics.iterations, dtype=jnp.int32
        )
        next_stall_count, status = self._evaluate_step_status(
            current,
            state_space,
            termination,
            accepted,
            candidate_norm,
            ref_norm,
            settled,
            step_norm,
            next_pseudo_step,
            next_linear,
        )
        step_domain_failure = (bound_finite & ~bound_valid) | (
            bound_valid & candidate_finite & ~candidate_valid
        )
        step_nonfinite_trial = (~bound_finite) | (bound_valid & ~candidate_finite)
        return _PseudoRun(
            state=tree_where(accepted, candidate, current.state),
            residual=tree_where(accepted, candidate_residual, current.residual),
            auxiliary=tree_where(accepted, candidate_auxiliary, current.auxiliary),
            initial_norm=current.initial_norm,
            peak_norm=jnp.where(accepted, candidate_peak, updated_peak),
            norm=jnp.where(accepted, candidate_norm, current.norm),
            step_norm=jnp.where(accepted, step_norm, current.step_norm),
            pseudo_step=next_pseudo_step,
            iteration=current.iteration + one_i32,
            residual_evaluations=current.residual_evaluations
            + jnp.asarray(jacobian.residual_evaluations, dtype=jnp.int32)
            + bound_valid.astype(jnp.int32),
            jvp_evaluations=current.jvp_evaluations
            + jacobian.setup_jvp_evaluations
            + _jacobian_jvp_actions(
                jacobian.operator,
                jnp.sum(linear_result.diagnostics.matvec_count, dtype=jnp.int32),
            ),
            jacobian_preparations=current.jacobian_preparations + one_i32,
            linear_solves=current.linear_solves + one_i32,
            linear_iterations=next_linear,
            accepted_steps=current.accepted_steps + accepted.astype(jnp.int32),
            rejected_steps=current.rejected_steps + (~accepted).astype(jnp.int32),
            domain_failures=current.domain_failures
            + step_domain_failure.astype(jnp.int32),
            nonfinite_trials=current.nonfinite_trials
            + step_nonfinite_trial.astype(jnp.int32),
            stall_count=next_stall_count,
            observable_buffer=next_obs_buf,
            observable_count=next_obs_count,
            final_linear_status=jnp.asarray(linear_result.status, dtype=jnp.int32),
            final_linear_residual_norm=jnp.max(
                jnp.asarray(
                    linear_result.diagnostics.residual_norm,
                    dtype=current.norm.dtype,
                )
            ),
            final_linear_converged=jnp.all(linear_result.diagnostics.converged),
            status=status,
        )

    def _step(
        self,
        current: _PseudoRun,
        problem: NonlinearSystemProblem,
        lhs_problem: NonlinearSystemProblem,
        state_space: AbstractVectorSpace,
        residual_space: AbstractVectorSpace,
        termination: NonlinearTermination,
        args: Any,
        /,
    ) -> _PseudoRun:
        (
            jacobian,
            linear_result,
            damped_direction,
            bound_finite,
            bound_valid,
        ) = self._solve_step_direction(
            current, problem, lhs_problem, state_space, residual_space, args
        )
        return self._step_acceptance_and_update(
            current,
            problem,
            state_space,
            residual_space,
            termination,
            args,
            jacobian,
            linear_result,
            damped_direction,
            bound_finite,
            bound_valid,
        )

    def _package_result(
        self,
        problem: NonlinearSystemProblem,
        run: _PseudoRun,
        termination: NonlinearTermination,
        /,
    ) -> NonlinearResult:
        steps_exhausted = run.iteration >= jnp.asarray(
            termination.maximum_steps, dtype=jnp.int32
        )
        evaluations_exhausted = (
            jnp.asarray(False, dtype=jnp.bool_)
            if termination.maximum_evaluations is None
            else run.residual_evaluations + jnp.asarray(2, dtype=jnp.int32)
            > jnp.asarray(termination.maximum_evaluations, dtype=jnp.int32)
        )
        linear_exhausted = (
            jnp.asarray(False, dtype=jnp.bool_)
            if termination.maximum_linear_iterations is None
            else run.linear_iterations
            >= jnp.asarray(termination.maximum_linear_iterations, dtype=jnp.int32)
        )
        iterating_exit = jnp.where(
            ~steps_exhausted & evaluations_exhausted,
            jnp.asarray(
                int(NonlinearStatus.MAXIMUM_EVALUATIONS_REACHED), dtype=jnp.int32
            ),
            jnp.where(
                ~steps_exhausted & linear_exhausted,
                jnp.asarray(
                    int(NonlinearStatus.MAXIMUM_LINEAR_ITERATIONS_REACHED),
                    dtype=jnp.int32,
                ),
                jnp.asarray(int(NonlinearStatus.MAXIMUM_STEPS_REACHED), dtype=jnp.int32),
            ),
        )
        status = jnp.where(
            run.status == jnp.asarray(int(NonlinearStatus.ITERATING), dtype=jnp.int32),
            iterating_exit,
            run.status,
        )
        diagnostics = NonlinearDiagnostics(
            initial_residual_norm=run.initial_norm,
            final_residual_norm=run.norm,
            final_step_norm=run.step_norm,
            iterations=run.iteration,
            residual_evaluations=run.residual_evaluations,
            jvp_evaluations=run.jvp_evaluations,
            jacobian_preparations=run.jacobian_preparations,
            linear_solves=run.linear_solves,
            linear_iterations=run.linear_iterations,
            accepted_steps=run.accepted_steps,
            rejected_steps=run.rejected_steps,
            domain_failures=run.domain_failures,
            nonfinite_trials=run.nonfinite_trials,
            final_trust_radius=run.pseudo_step,
            final_linear_status=run.final_linear_status,
            final_linear_residual_norm=run.final_linear_residual_norm,
            final_linear_converged=run.final_linear_converged,
        )
        derivative_id = (
            self.jacobian.mode
            if self.linearization_residual_id is None
            else f"{self.jacobian.mode}:linearization={self.linearization_residual_id}"
        )
        globalization_id = (
            "pseudo-time-ser"
            if self.acceptance == "monotone" and self.norm_reference == "initial"
            else f"pseudo-time-ser:{self.acceptance}:{self.norm_reference}"
        )
        output_state = jax.tree.map(self.precision.output, run.state)
        return NonlinearResult(
            state=output_state,
            residual=run.residual,
            auxiliary=run.auxiliary,
            status=status,
            diagnostics=diagnostics,
            provenance=NonlinearProvenance(
                problem_id=problem.problem_id,
                method_id=self.method_id,
                derivative_id=derivative_id,
                globalization_id=globalization_id,
                precision_policy_id=self.precision.policy_id,
                notes=_provenance_notes(self),
            ),
            precision_evidence=self.precision.evidence_for(
                run.state,
                run.residual,
                output_value=output_state,
            ),
        )

    def solve(
        self,
        problem: NonlinearSystemProblem,
        initial_state: PyTree[Any],
        /,
        *,
        termination: NonlinearTermination,
        args: Any = None,
        _initial_evaluation: tuple[
            NonlinearSystemProblem, PyTree[Array], PyTree[Array], Any
        ]
        | None = None,
    ) -> NonlinearResult:
        self.precision.validate_tolerance(termination.absolute_residual)
        if _initial_evaluation is None:
            state = problem.validate_state(initial_state)
            residual, auxiliary = problem.evaluate(state, args)
            problem_ = problem.bind_spaces(state, residual)
            initial_evaluations = 1
        else:
            problem_, state, residual, auxiliary = _initial_evaluation
            state = problem_.validate_state(state)
            residual = problem_.validate_residual(residual)
            initial_evaluations = 0
        if problem_.state_space is None or problem_.residual_space is None:
            raise ValueError("Pseudo-transient solve requires bound spaces.")
        state_space = problem_.state_space
        residual_space = problem_.residual_space
        if self.mass_operator_factory is None and not state_space.compatible(
            residual_space
        ):
            raise ValueError(
                "Pseudo-transient mass identity requires compatible state/residual spaces."
            )
        self.precision.validate_trees(state, residual)
        self.precision.validate_accumulation_space(state_space)
        self.precision.validate_accumulation_space(residual_space)
        lhs_problem = _build_lhs_problem(self, problem_)
        run = self._initialize_run(
            problem_,
            state,
            residual,
            auxiliary,
            initial_evaluations,
            termination,
            args,
        )

        def condition(current: _PseudoRun) -> Array:
            within_evaluations = (
                jnp.asarray(True, dtype=jnp.bool_)
                if termination.maximum_evaluations is None
                else current.residual_evaluations + jnp.asarray(2, dtype=jnp.int32)
                <= jnp.asarray(termination.maximum_evaluations, dtype=jnp.int32)
            )
            within_linear = (
                jnp.asarray(True, dtype=jnp.bool_)
                if termination.maximum_linear_iterations is None
                else current.linear_iterations
                < jnp.asarray(termination.maximum_linear_iterations, dtype=jnp.int32)
            )
            return (
                (
                    current.status
                    == jnp.asarray(int(NonlinearStatus.ITERATING), dtype=jnp.int32)
                )
                & (
                    current.iteration
                    < jnp.asarray(termination.maximum_steps, dtype=jnp.int32)
                )
                & within_evaluations
                & within_linear
            )

        def body(current: _PseudoRun) -> _PseudoRun:
            return self._step(
                current,
                problem_,
                lhs_problem,
                state_space,
                residual_space,
                termination,
                args,
            )

        run = jax.lax.while_loop(condition, body, run)
        return self._package_result(problem_, run, termination)


__all__ = [
    "ObservableSettledPolicy",
    "PseudoTransient",
    "PseudoTransientAcceptance",
    "PseudoTransientNormReference",
]
