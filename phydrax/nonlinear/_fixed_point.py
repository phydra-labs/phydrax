#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import PyTree

from .._fingerprint import canonical_fingerprint
from .._iteration import IterationPlan
from .._strict import StrictModule
from .._trainable import fixed_field
from .._tree_math import (
    tree_add_scaled,
    tree_allfinite,
    tree_where,
    validate_inexact_tree,
)
from ..linalg import (
    AbstractPreconditioner,
    DenseLinearOperator,
    DenseSVD,
    LeastSquaresProblem,
    LinearSolveControl,
    LinearSolvePolicy,
    plan as plan_linear,
    PyTreeSpace,
    solve as solve_linear,
)
from ..typing import checked
from ._precision import NonlinearPrecisionPolicy
from ._types import (
    FixedPointProblem,
    NonlinearCapabilities,
    NonlinearDiagnostics,
    NonlinearProvenance,
    NonlinearResult,
    NonlinearStatus,
    NonlinearSystemProblem,
    NonlinearTermination,
)


def _validate_fixed_point_iteration(iteration: IterationPlan | None, /) -> None:
    if iteration is not None and not isinstance(iteration, IterationPlan):
        raise TypeError("iteration must be IterationPlan or None.")
    if iteration is not None and iteration.granularity != "terminal":
        raise ValueError(
            "Fixed-point methods currently support terminal iteration evidence."
        )


def _validate_auxiliary_output_precision(
    problem: FixedPointProblem,
    state: PyTree[Array],
    precision: NonlinearPrecisionPolicy,
    /,
) -> None:
    if problem.has_aux and precision.output_dtype is not None:
        for leaf in jax.tree.leaves(state):
            output = jax.eval_shape(
                precision.output, jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
            )
            if output.dtype != leaf.dtype:
                raise ValueError(
                    "Auxiliary fixed-point results require output precision to "
                    "preserve the evaluated state dtype."
                )


def _attach_fixed_point_iteration(
    result: NonlinearResult,
    iteration: IterationPlan | None,
    method_id: str,
    /,
) -> NonlinearResult:
    from ._newton import _attach_terminal_nonlinear_iteration

    return _attach_terminal_nonlinear_iteration(result, iteration, method_id)


from ._updates import (
    AbstractNonlinearUpdate,
    NonlinearUpdateCapabilities,
    NonlinearUpdateControl,
    NonlinearUpdateDiagnostics,
    NonlinearUpdateProvenance,
    NonlinearUpdateResult,
    NonlinearUpdateStatus,
    PreparedNonlinearUpdate,
)
from ._work import NonlinearWork


def _coordinate_norm(value: Array, precision: NonlinearPrecisionPolicy, /) -> Array:
    return precision.decision(jnp.linalg.norm(precision.accumulation(value)))


@final
class AitkenRelaxation(StrictModule):
    """Bounded Irons–Tuck relaxation for commensurate coordinates."""

    initial_relaxation: float = eqx.field(static=True)
    minimum_relaxation: float = eqx.field(static=True)
    maximum_relaxation: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        initial_relaxation: float = 1.0,
        minimum_relaxation: float = 0.05,
        maximum_relaxation: float = 1.5,
    ) -> None:
        initial = float(initial_relaxation)
        minimum = float(minimum_relaxation)
        maximum = float(maximum_relaxation)
        if not all(isfinite(value) for value in (initial, minimum, maximum)):
            raise ValueError("Aitken relaxation bounds must be finite.")
        if not 0.0 < minimum <= initial <= maximum:
            raise ValueError(
                "Aitken relaxation requires 0 < minimum <= initial <= maximum."
            )
        self.initial_relaxation = initial
        self.minimum_relaxation = minimum
        self.maximum_relaxation = maximum

    def update(
        self,
        previous_increment: Array,
        increment: Array,
        relaxation: Array,
        /,
    ) -> Array:
        return self._update_with_retention(previous_increment, increment, relaxation)[0]

    def _update_with_retention(
        self,
        previous_increment: Array,
        increment: Array,
        relaxation: Array,
        /,
    ) -> tuple[Array, Array]:
        delta = increment - previous_increment
        denominator = jnp.real(jnp.vdot(delta, delta))
        candidate = (
            -relaxation
            * jnp.real(jnp.vdot(previous_increment, delta))
            / jnp.where(denominator == 0, jnp.ones_like(denominator), denominator)
        )
        retained = (denominator == 0) | ~jnp.isfinite(candidate)
        updated = jnp.where(retained, relaxation, candidate)
        return jnp.clip(
            updated, self.minimum_relaxation, self.maximum_relaxation
        ), retained


class AndersonAcceleration(StrictModule):
    """Fixed-capacity regularized Type-I or Type-II Anderson acceleration."""

    kind: Literal["type-i", "type-ii"] = eqx.field(static=True)
    history: int = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    safeguard_factor: float = eqx.field(static=True)
    restart_condition: float = eqx.field(static=True)
    linear: LinearSolvePolicy

    def __init__(
        self,
        *,
        kind: Literal["type-i", "type-ii"] = "type-ii",
        history: int = 5,
        regularization: float = 1e-10,
        safeguard_factor: float = 2.0,
        restart_condition: float = 1e12,
        linear: LinearSolvePolicy | None = None,
    ) -> None:
        history_ = int(history)
        regularization_ = float(regularization)
        safeguard_ = float(safeguard_factor)
        condition_ = float(restart_condition)
        if kind not in ("type-i", "type-ii"):
            raise ValueError("Anderson kind must be 'type-i' or 'type-ii'.")
        if history_ < 1:
            raise ValueError("Anderson history must be positive.")
        if not isfinite(regularization_) or regularization_ < 0.0:
            raise ValueError("Anderson regularization must be finite and non-negative.")
        if not isfinite(safeguard_) or safeguard_ < 1.0:
            raise ValueError("Anderson safeguard_factor must be finite and at least one.")
        if not isfinite(condition_) or condition_ <= 1.0:
            raise ValueError("Anderson restart_condition must be finite and exceed one.")
        linear_ = LinearSolvePolicy(DenseSVD()) if linear is None else linear
        if not isinstance(linear_, LinearSolvePolicy):
            raise TypeError("linear must be LinearSolvePolicy or None.")
        self.history = history_
        self.kind = kind
        self.regularization = regularization_
        self.safeguard_factor = safeguard_
        self.restart_condition = condition_
        self.linear = linear_


class _FixedPointRun(StrictModule):
    state: Array
    residual: Array
    auxiliary: Any
    initial_residual_norm: Array
    residual_norm: Array
    step_norm: Array
    iteration: Array
    evaluations: Array
    linear_solves: Array
    linear_iterations: Array
    accepted_steps: Array
    rejected_steps: Array
    nonfinite_trials: Array
    restarts: Array
    history_states: Array | None
    history_residuals: Array | None
    history_count: Array
    previous_residual: Array | None
    relaxation: Array | None
    has_previous: Array
    final_linear_status: Array
    final_linear_rank: Array
    final_linear_condition_estimate: Array
    final_linear_residual_norm: Array
    final_linear_converged: Array
    status: Array
    # Exact problem-reported work of every executed evaluation; None when the
    # problem reports no work.
    evaluation_work: PyTree[Array] | None


# Proposed state, accelerated flag, then the coefficient solve's linear status,
# rank, condition estimate, residual norm, convergence flag, and iterations.
_AndersonCandidate: TypeAlias = tuple[
    Array, Array, Array, Array, Array, Array, Array, Array
]


def _anderson_candidate(
    raw: Array,
    residual: Array,
    run: _FixedPointRun,
    policy: AndersonAcceleration,
    precision: NonlinearPrecisionPolicy,
    damping: float,
    maximum_linear_iterations: int | None,
    /,
) -> _AndersonCandidate:
    if run.history_states is None or run.history_residuals is None:
        raise ValueError("Anderson acceleration requires its history buffers.")
    capacity = run.history_states.shape[0] - 1
    active_count = jnp.minimum(run.history_count, capacity)
    indices = jnp.arange(capacity, dtype=jnp.int32)
    active = indices >= (capacity - active_count)
    previous_states = run.history_states[:capacity]
    previous_residuals = run.history_residuals[:capacity]
    next_states = run.history_states[1 : capacity + 1]
    next_residuals = run.history_residuals[1 : capacity + 1]
    delta_states = next_states - previous_states
    delta_residuals = next_residuals - previous_residuals
    delta_states = jnp.where(active[:, None], delta_states, 0.0)
    delta_residuals = jnp.where(active[:, None], delta_residuals, 0.0)
    states = precision.accumulation(delta_states).T
    residuals = precision.accumulation(delta_residuals).T
    residual_ = precision.accumulation(residual)
    if policy.kind == "type-ii":
        regularization = jnp.where(
            active,
            jnp.sqrt(jnp.asarray(policy.regularization, dtype=residual_.real.dtype)),
            jnp.asarray(1.0, dtype=residual_.real.dtype),
        )
        linear_problem = LeastSquaresProblem(
            DenseLinearOperator(residuals),
            regularizer=DenseLinearOperator(
                jnp.diag(regularization.astype(residuals.dtype))
            ),
        )
        right = residual_
    else:
        system = jnp.conj(states.T) @ residuals
        right = jnp.conj(states.T) @ residual_
        diagonal = jnp.where(
            active,
            jnp.asarray(policy.regularization, dtype=system.real.dtype),
            jnp.asarray(1.0, dtype=system.real.dtype),
        )
        linear_problem = LeastSquaresProblem(
            DenseLinearOperator(system + jnp.diag(diagonal.astype(system.dtype)))
        )
    linear_policy = precision.bind_linear(policy.linear)
    linear_plan = plan_linear(linear_problem, linear_policy)
    if maximum_linear_iterations is not None and linear_plan.backend in (
        "lineax",
        "native-block-krylov",
    ):
        raise ValueError(
            "The selected Anderson coefficient backend cannot enforce the aggregate maximum_linear_iterations budget."
        )
    structural_linear_limit = linear_policy.tolerance.max_steps or max(
        linear_problem.operator.source.size,
        linear_problem.operator.target.size,
    )
    control = (
        None
        if maximum_linear_iterations is None or linear_plan.backend != "native-krylov"
        else LinearSolveControl(
            maximum_steps=jnp.minimum(
                jnp.maximum(
                    maximum_linear_iterations - run.linear_iterations,
                    1,
                ),
                structural_linear_limit,
            )
        )
    )
    linear_result = solve_linear(
        linear_problem,
        right,
        policy=linear_plan,
        control=control,
    )
    coefficients = jnp.where(active, linear_result.value, 0.0)
    correction = (states + damping * residuals) @ coefficients
    candidate = jnp.asarray(raw - correction, dtype=raw.dtype)
    condition = precision.decision(linear_result.diagnostics.condition_estimate)
    restart_condition = jnp.square(condition) if policy.kind == "type-ii" else condition
    usable = (
        linear_result.diagnostics.converged
        & jnp.all(jnp.isfinite(candidate))
        & jnp.isfinite(restart_condition)
        & (restart_condition <= policy.restart_condition)
    )
    linear_iterations = jnp.sum(
        linear_result.diagnostics.iterations,
        dtype=jnp.int32,
    )
    return (
        jnp.where(usable, candidate, raw),
        usable,
        linear_result.status,
        linear_result.diagnostics.rank,
        condition,
        linear_result.diagnostics.residual_norm,
        linear_result.diagnostics.converged,
        linear_iterations,
    )


class FixedPointIteration(StrictModule):
    """Damped fixed-point iteration with safeguarded Anderson or Aitken acceleration.

    The dynamic ``jax.lax.while_loop`` supports forward differentiation, not
    reverse differentiation. Implicit derivatives require the explicit
    ``implicit_fixed_point_result`` API.
    """

    damping: float = eqx.field(static=True)
    acceleration: AndersonAcceleration | AitkenRelaxation | None
    precision: NonlinearPrecisionPolicy

    def __init__(
        self,
        *,
        damping: float = 1.0,
        acceleration: AndersonAcceleration | AitkenRelaxation | None = None,
        precision: NonlinearPrecisionPolicy | None = None,
    ) -> None:
        damping_ = float(damping)
        if not isfinite(damping_) or not 0.0 < damping_ <= 1.0:
            raise ValueError("Fixed-point damping must lie in (0, 1].")
        match acceleration:
            case AitkenRelaxation():
                if damping_ != 1.0:
                    raise ValueError("Aitken acceleration requires damping == 1.0.")
            case AndersonAcceleration() | None:
                pass
            case _:
                raise TypeError(
                    "acceleration must be AndersonAcceleration, AitkenRelaxation, or None."
                )
        precision_ = NonlinearPrecisionPolicy() if precision is None else precision
        if not isinstance(precision_, NonlinearPrecisionPolicy):
            raise TypeError("precision must be NonlinearPrecisionPolicy or None.")
        self.damping = damping_
        self.acceleration = acceleration
        self.precision = precision_

    def _method_id(
        self, effective_history: int | None, /, *, has_aux: bool = False
    ) -> str:
        acceleration_payload: dict[str, object] | None
        match self.acceleration:
            case None:
                acceleration_payload = None
                prefix = "fixed-point"
            case AndersonAcceleration() as acceleration:
                acceleration_payload = {
                    "kind": acceleration.kind,
                    "history_requested": acceleration.history,
                    "history_effective": effective_history,
                    "regularization": float(acceleration.regularization).hex(),
                    "safeguard_factor": float(acceleration.safeguard_factor).hex(),
                    "restart_condition": float(acceleration.restart_condition).hex(),
                    "linear": repr(acceleration.linear),
                }
                prefix = "anderson-fixed-point"
            case AitkenRelaxation() as acceleration:
                acceleration_payload = {
                    "kind": "aitken",
                    "initial_relaxation": float(acceleration.initial_relaxation).hex(),
                    "minimum_relaxation": float(acceleration.minimum_relaxation).hex(),
                    "maximum_relaxation": float(acceleration.maximum_relaxation).hex(),
                }
                prefix = "aitken-fixed-point"
            case _ as unreachable:
                assert_never(unreachable)
        payload: dict[str, object] = {
            "kind": "fixed-point-iteration",
            "damping": float(self.damping).hex(),
            "acceleration": acceleration_payload,
        }
        if has_aux:
            payload["has_aux"] = True
        return f"{prefix}:{canonical_fingerprint(payload)}"

    @property
    def method_id(self) -> str:
        return self._method_id(None)

    @property
    def capabilities(self) -> NonlinearCapabilities:
        return NonlinearCapabilities(
            matrix_free=True,
            prepared_refresh=False,
            jit=True,
            implicit_differentiation=False,
            fixed_point=True,
        )

    @checked
    def solve(
        self,
        problem: FixedPointProblem,
        initial_state: PyTree[Any],
        /,
        *,
        termination: NonlinearTermination | None = None,
        args: Any = None,
        iteration: IterationPlan | None = None,
    ) -> NonlinearResult:
        termination_ = NonlinearTermination() if termination is None else termination
        if not isinstance(termination_, NonlinearTermination):
            raise TypeError("termination must be NonlinearTermination or None.")
        _validate_fixed_point_iteration(iteration)
        self.precision.validate_tolerance(termination_.absolute_residual)
        initial = validate_inexact_tree(initial_state, name="initial fixed-point state")
        _validate_auxiliary_output_precision(problem, initial, self.precision)
        space = PyTreeSpace(initial)
        flat_initial = space.flatten(initial)
        mapped, initial_auxiliary, initial_work = problem.evaluate(initial, args)
        flat_mapped = space.flatten(mapped)
        residual = flat_mapped - flat_initial
        self.precision.validate_trees(initial, residual)
        residual_norm = _coordinate_norm(residual, self.precision)
        match self.acceleration:
            case AndersonAcceleration() as acceleration:
                effective_history = min(acceleration.history, space.size)
                capacity = effective_history + 1
                history_states = (
                    jnp.zeros((capacity, space.size), dtype=flat_initial.dtype)
                    .at[-1]
                    .set(flat_initial)
                )
                history_residuals = (
                    jnp.zeros((capacity, space.size), dtype=residual.dtype)
                    .at[-1]
                    .set(residual)
                )
                previous_residual = None
                relaxation = None
            case AitkenRelaxation() as acceleration:
                effective_history = 0
                capacity = 0
                history_states = None
                history_residuals = None
                previous_residual = jnp.zeros_like(residual)
                relaxation = jnp.asarray(
                    acceleration.initial_relaxation, dtype=residual_norm.dtype
                )
            case None:
                effective_history = 0
                capacity = 1
                history_states = (
                    jnp.zeros((capacity, space.size), dtype=flat_initial.dtype)
                    .at[-1]
                    .set(flat_initial)
                )
                history_residuals = (
                    jnp.zeros((capacity, space.size), dtype=residual.dtype)
                    .at[-1]
                    .set(residual)
                )
                previous_residual = None
                relaxation = None
            case _ as unreachable:
                assert_never(unreachable)
        finite_input = jnp.all(jnp.isfinite(flat_initial))
        finite_evaluation = jnp.all(jnp.isfinite(residual))
        initial_converged = (
            finite_input
            & finite_evaluation
            & (residual_norm <= termination_.residual_threshold(residual_norm))
        )
        status = jnp.where(
            ~finite_input,
            int(NonlinearStatus.NONFINITE_INPUT),
            jnp.where(
                ~finite_evaluation,
                int(NonlinearStatus.NONFINITE_EVALUATION),
                jnp.where(
                    initial_converged,
                    int(NonlinearStatus.SUCCESS),
                    int(NonlinearStatus.ITERATING),
                ),
            ),
        ).astype(jnp.int32)
        run = _FixedPointRun(
            state=flat_initial,
            residual=residual,
            auxiliary=initial_auxiliary,
            initial_residual_norm=residual_norm,
            residual_norm=residual_norm,
            step_norm=jnp.asarray(0.0, dtype=residual_norm.dtype),
            iteration=jnp.asarray(0, dtype=jnp.int32),
            evaluations=jnp.asarray(1, dtype=jnp.int32),
            linear_solves=jnp.asarray(0, dtype=jnp.int32),
            linear_iterations=jnp.asarray(0, dtype=jnp.int32),
            accepted_steps=jnp.asarray(0, dtype=jnp.int32),
            rejected_steps=jnp.asarray(0, dtype=jnp.int32),
            nonfinite_trials=jnp.asarray(0, dtype=jnp.int32),
            restarts=jnp.asarray(0, dtype=jnp.int32),
            history_states=history_states,
            history_residuals=history_residuals,
            history_count=jnp.asarray(0, dtype=jnp.int32),
            previous_residual=previous_residual,
            relaxation=relaxation,
            has_previous=jnp.asarray(False),
            final_linear_status=jnp.asarray(-1, dtype=jnp.int32),
            final_linear_rank=jnp.asarray(-1, dtype=jnp.int32),
            final_linear_condition_estimate=jnp.asarray(
                jnp.nan, dtype=residual_norm.dtype
            ),
            final_linear_residual_norm=jnp.asarray(jnp.nan, dtype=residual_norm.dtype),
            final_linear_converged=jnp.asarray(False),
            status=status,
            evaluation_work=initial_work,
        )

        def required_evaluations(current: _FixedPointRun) -> Array:
            required = jnp.asarray(1, dtype=jnp.int32)
            if effective_history > 0:
                required = required + (current.history_count > 0).astype(jnp.int32)
            return required

        def condition(current: _FixedPointRun) -> Array:
            within_evaluations = (
                jnp.asarray(True)
                if termination_.maximum_evaluations is None
                else current.evaluations + required_evaluations(current)
                <= termination_.maximum_evaluations
            )
            return (
                (current.status == int(NonlinearStatus.ITERATING))
                & (current.iteration < termination_.maximum_steps)
                & within_evaluations
            )

        def evaluate_flat(
            candidate: Array,
        ) -> tuple[Array, Any, PyTree[Array] | None]:
            mapped, auxiliary, work = problem.evaluate(space.unflatten(candidate), args)
            return space.flatten(mapped), auxiliary, work

        unexecuted_work = jax.tree.map(jnp.zeros_like, initial_work)

        def body(current: _FixedPointRun) -> _FixedPointRun:
            raw = current.state + self.damping * current.residual
            attempted = jnp.asarray(False)
            proposed = raw
            accelerated = jnp.asarray(False)
            linear_status = jnp.asarray(-1, dtype=jnp.int32)
            linear_rank = jnp.asarray(-1, dtype=jnp.int32)
            linear_condition = jnp.asarray(jnp.nan, dtype=residual_norm.dtype)
            linear_residual = jnp.asarray(jnp.nan, dtype=residual_norm.dtype)
            linear_converged = jnp.asarray(False)
            coefficient_iterations = jnp.asarray(0, dtype=jnp.int32)
            retention = jnp.asarray(False)
            next_relaxation = current.relaxation
            match self.acceleration:
                case AitkenRelaxation() as aitken:
                    if current.previous_residual is None or current.relaxation is None:
                        raise ValueError(
                            "Aitken acceleration requires its residual carry."
                        )
                    previous = current.previous_residual
                    omega = current.relaxation

                    def update_relaxation(_: None) -> tuple[Array, Array]:
                        updated, retained = aitken._update_with_retention(
                            self.precision.accumulation(previous),
                            self.precision.accumulation(current.residual),
                            omega,
                        )
                        return jnp.asarray(updated, dtype=omega.dtype), retained

                    next_relaxation, retention = jax.lax.cond(
                        current.has_previous,
                        update_relaxation,
                        lambda _: (omega, jnp.asarray(False)),
                        operand=None,
                    )
                    proposed = jnp.asarray(
                        current.state + next_relaxation * current.residual,
                        dtype=current.state.dtype,
                    )
                case AndersonAcceleration() as acceleration if effective_history > 0:
                    attempted = current.history_count > 0

                    def accelerate(_: None) -> _AndersonCandidate:
                        return _anderson_candidate(
                            raw,
                            current.residual,
                            current,
                            acceleration,
                            self.precision,
                            self.damping,
                            termination_.maximum_linear_iterations,
                        )

                    def unaccelerated(_: None) -> _AndersonCandidate:
                        return (
                            raw,
                            jnp.asarray(False),
                            jnp.asarray(-1, dtype=jnp.int32),
                            jnp.asarray(-1, dtype=jnp.int32),
                            jnp.asarray(jnp.nan, dtype=residual_norm.dtype),
                            jnp.asarray(jnp.nan, dtype=residual_norm.dtype),
                            jnp.asarray(False),
                            jnp.asarray(0, dtype=jnp.int32),
                        )

                    (
                        proposed,
                        accelerated,
                        linear_status,
                        linear_rank,
                        linear_condition,
                        linear_residual,
                        linear_converged,
                        coefficient_iterations,
                    ) = jax.lax.cond(
                        attempted,
                        accelerate,
                        unaccelerated,
                        operand=None,
                    )
                case AndersonAcceleration() | None:
                    pass
                case _ as unreachable:
                    assert_never(unreachable)
            next_mapped, next_auxiliary, next_work = evaluate_flat(proposed)
            next_residual = next_mapped - proposed
            next_norm = _coordinate_norm(next_residual, self.precision)
            evaluation_work = jax.tree.map(jnp.add, current.evaluation_work, next_work)
            if isinstance(self.acceleration, AndersonAcceleration):
                # Only Anderson evaluates the unaccelerated fallback map, and only
                # for an accelerated proposal; only that executed evaluation adds work.
                raw_mapped, raw_auxiliary, raw_work = jax.lax.cond(
                    accelerated,
                    lambda _: evaluate_flat(raw),
                    lambda _: (next_mapped, next_auxiliary, unexecuted_work),
                    operand=None,
                )
                evaluation_work = jax.tree.map(jnp.add, evaluation_work, raw_work)
            else:
                # Without Anderson the evaluated proposal is the only trial.
                raw = proposed
                raw_mapped = next_mapped
                raw_auxiliary = next_auxiliary
            raw_residual = raw_mapped - raw
            raw_norm = _coordinate_norm(raw_residual, self.precision)
            safeguard = (
                (~accelerated)
                | (next_norm <= self.acceleration.safeguard_factor * raw_norm)
                if isinstance(self.acceleration, AndersonAcceleration)
                else jnp.asarray(True)
            )
            accepted_state = jnp.where(safeguard, proposed, raw)
            accepted_residual = jnp.where(safeguard, next_residual, raw_residual)
            accepted_auxiliary = tree_where(safeguard, next_auxiliary, raw_auxiliary)
            accepted_norm = jnp.where(safeguard, next_norm, raw_norm)
            finite = jnp.all(jnp.isfinite(accepted_state)) & jnp.all(
                jnp.isfinite(accepted_residual)
            )
            next_trial_finite = jnp.all(jnp.isfinite(proposed)) & jnp.all(
                jnp.isfinite(next_residual)
            )
            raw_trial_finite = jnp.all(jnp.isfinite(raw)) & jnp.all(
                jnp.isfinite(raw_residual)
            )
            nonfinite_trials = (~next_trial_finite).astype(jnp.int32) + jnp.where(
                accelerated,
                (~raw_trial_finite).astype(jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            )
            step_norm = _coordinate_norm(
                accepted_state - current.state,
                self.precision,
            )
            converged = finite & (
                accepted_norm
                <= termination_.residual_threshold(current.initial_residual_norm)
            )
            stagnated = (
                finite
                & ~converged
                & (
                    step_norm
                    <= termination_.step_threshold(
                        _coordinate_norm(current.state, self.precision)
                    )
                )
            )
            diverged = accepted_norm > (
                termination_.divergence_factor
                * jnp.maximum(current.initial_residual_norm, 1e-30)
            )
            next_linear_iterations = current.linear_iterations + coefficient_iterations
            linear_exhausted = (
                jnp.asarray(False)
                if termination_.maximum_linear_iterations is None
                else next_linear_iterations >= termination_.maximum_linear_iterations
            )
            next_status = jnp.where(
                ~finite,
                int(NonlinearStatus.NONFINITE_EVALUATION),
                jnp.where(
                    converged,
                    int(NonlinearStatus.SUCCESS),
                    jnp.where(
                        stagnated,
                        int(NonlinearStatus.RESIDUAL_STAGNATION),
                        jnp.where(
                            diverged,
                            int(NonlinearStatus.DIVERGENCE),
                            jnp.where(
                                linear_exhausted,
                                int(NonlinearStatus.MAXIMUM_LINEAR_ITERATIONS_REACHED),
                                int(NonlinearStatus.ITERATING),
                            ),
                        ),
                    ),
                ),
            ).astype(jnp.int32)
            restart = (
                attempted & ((~accelerated) | ~safeguard)
                if isinstance(self.acceleration, AndersonAcceleration)
                else retention
            )
            stored_state = jnp.where(finite, accepted_state, current.state)
            stored_residual = jnp.where(finite, accepted_residual, current.residual)
            stored_auxiliary = tree_where(finite, accepted_auxiliary, current.auxiliary)
            if current.history_states is None or current.history_residuals is None:
                next_states = None
                next_residuals = None
                next_count = current.history_count
            else:
                shifted_states = jnp.concatenate(
                    (current.history_states[1:], stored_state[None, :]), axis=0
                )
                shifted_residuals = jnp.concatenate(
                    (current.history_residuals[1:], stored_residual[None, :]), axis=0
                )
                reset_states = jnp.zeros_like(shifted_states).at[-1].set(stored_state)
                reset_residuals = (
                    jnp.zeros_like(shifted_residuals).at[-1].set(stored_residual)
                )
                next_states = jnp.where(restart, reset_states, shifted_states)
                next_residuals = jnp.where(restart, reset_residuals, shifted_residuals)
                next_count = jnp.where(
                    restart,
                    0,
                    jnp.minimum(current.history_count + 1, capacity - 1),
                )
            return _FixedPointRun(
                state=stored_state,
                residual=stored_residual,
                auxiliary=stored_auxiliary,
                initial_residual_norm=current.initial_residual_norm,
                residual_norm=jnp.where(finite, accepted_norm, current.residual_norm),
                step_norm=jnp.where(finite, step_norm, current.step_norm),
                iteration=current.iteration + finite.astype(jnp.int32),
                evaluations=(current.evaluations + 1 + accelerated.astype(jnp.int32)),
                linear_solves=current.linear_solves + attempted.astype(jnp.int32),
                linear_iterations=next_linear_iterations,
                accepted_steps=current.accepted_steps + finite.astype(jnp.int32),
                rejected_steps=(
                    current.rejected_steps
                    + (~finite).astype(jnp.int32)
                    + (accelerated & ~safeguard).astype(jnp.int32)
                ),
                nonfinite_trials=current.nonfinite_trials + nonfinite_trials,
                restarts=current.restarts + restart.astype(jnp.int32),
                history_states=next_states,
                history_residuals=next_residuals,
                history_count=next_count,
                previous_residual=(
                    current.residual if current.previous_residual is not None else None
                ),
                relaxation=next_relaxation,
                has_previous=jnp.asarray(True),
                final_linear_status=jnp.where(
                    attempted, linear_status, current.final_linear_status
                ),
                final_linear_rank=jnp.where(
                    attempted, linear_rank, current.final_linear_rank
                ),
                final_linear_condition_estimate=jnp.where(
                    attempted,
                    linear_condition,
                    current.final_linear_condition_estimate,
                ),
                final_linear_residual_norm=jnp.where(
                    attempted,
                    linear_residual,
                    current.final_linear_residual_norm,
                ),
                final_linear_converged=jnp.where(
                    attempted,
                    linear_converged,
                    current.final_linear_converged,
                ),
                status=next_status,
                evaluation_work=evaluation_work,
            )

        run = jax.lax.while_loop(condition, body, run)
        status = run.status
        exhausted = (
            jnp.asarray(False)
            if termination_.maximum_evaluations is None
            else run.evaluations + required_evaluations(run)
            > termination_.maximum_evaluations
        )
        status = jnp.where(
            (status == int(NonlinearStatus.ITERATING)) & exhausted,
            int(NonlinearStatus.MAXIMUM_EVALUATIONS_REACHED),
            status,
        )
        status = jnp.where(
            status == int(NonlinearStatus.ITERATING),
            int(NonlinearStatus.MAXIMUM_STEPS_REACHED),
            status,
        ).astype(jnp.int32)
        final_state = space.unflatten(run.state)
        final_residual = space.unflatten(run.residual)
        diagnostics = NonlinearDiagnostics(
            initial_residual_norm=run.initial_residual_norm,
            final_residual_norm=run.residual_norm,
            final_step_norm=run.step_norm,
            iterations=run.iteration,
            residual_evaluations=run.evaluations,
            linear_solves=run.linear_solves,
            linear_iterations=run.linear_iterations,
            accepted_steps=run.accepted_steps,
            rejected_steps=run.rejected_steps,
            nonfinite_trials=run.nonfinite_trials,
            acceleration_restarts=run.restarts,
            final_linear_status=run.final_linear_status,
            final_linear_rank=run.final_linear_rank,
            final_linear_condition_estimate=(run.final_linear_condition_estimate),
            final_linear_residual_norm=run.final_linear_residual_norm,
            final_linear_converged=run.final_linear_converged,
        )
        output_state = jax.tree.map(self.precision.output, final_state)
        method_id = self._method_id(effective_history, has_aux=problem.has_aux)
        match self.acceleration:
            case None:
                notes = (
                    f"damping={float(self.damping).hex()};"
                    f"history-requested=0;history-effective={effective_history}"
                )
            case AndersonAcceleration() as acceleration:
                notes = (
                    f"damping={float(self.damping).hex()};"
                    f"history-requested={acceleration.history};"
                    f"history-effective={effective_history};"
                    f"anderson-kind={acceleration.kind};"
                    f"regularization={float(acceleration.regularization).hex()};"
                    f"safeguard-factor={float(acceleration.safeguard_factor).hex()};"
                    f"restart-condition={float(acceleration.restart_condition).hex()}"
                )
            case AitkenRelaxation() as acceleration:
                notes = (
                    f"damping={float(self.damping).hex()};"
                    f"aitken-initial={float(acceleration.initial_relaxation).hex()};"
                    f"aitken-minimum={float(acceleration.minimum_relaxation).hex()};"
                    f"aitken-maximum={float(acceleration.maximum_relaxation).hex()}"
                )
            case _ as unreachable:
                assert_never(unreachable)
        result = NonlinearResult(
            state=output_state,
            residual=final_residual,
            auxiliary=run.auxiliary,
            status=status,
            diagnostics=diagnostics,
            provenance=NonlinearProvenance(
                problem_id=problem.problem_id,
                method_id=method_id,
                derivative_id="none",
                globalization_id="fixed-point-safeguard",
                precision_policy_id=self.precision.policy_id,
                notes=notes,
            ),
            precision_evidence=self.precision.evidence_for(
                final_state,
                final_residual,
                output_value=output_state,
            ),
            evaluation_work=run.evaluation_work,
        )
        return _attach_fixed_point_iteration(result, iteration, method_id)


class _SteffensenRun(StrictModule):
    state: Array
    residual: Array
    auxiliary: Any
    initial_norm: Array
    norm: Array
    step_norm: Array
    iteration: Array
    evaluations: Array
    accepted_steps: Array
    rejected_steps: Array
    restarts: Array
    nonfinite: Array
    status: Array
    evaluation_work: PyTree[Array] | None


class SteffensenIteration(StrictModule):
    """Elementwise Steffensen/Aitken acceleration with residual safeguarding."""

    denominator_tolerance: float = eqx.field(static=True)
    safeguard_factor: float = eqx.field(static=True)
    precision: NonlinearPrecisionPolicy

    def __init__(
        self,
        *,
        denominator_tolerance: float = 1e-12,
        safeguard_factor: float = 1.0,
        precision: NonlinearPrecisionPolicy | None = None,
    ) -> None:
        tolerance = float(denominator_tolerance)
        safeguard = float(safeguard_factor)
        if not isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("denominator_tolerance must be finite and positive.")
        if not isfinite(safeguard) or safeguard < 1.0:
            raise ValueError("safeguard_factor must be finite and at least one.")
        precision_ = NonlinearPrecisionPolicy() if precision is None else precision
        if not isinstance(precision_, NonlinearPrecisionPolicy):
            raise TypeError("precision must be NonlinearPrecisionPolicy or None.")
        self.denominator_tolerance = tolerance
        self.safeguard_factor = safeguard
        self.precision = precision_

    @property
    def method_id(self) -> str:
        return "steffensen-aitken"

    @property
    def capabilities(self) -> NonlinearCapabilities:
        return NonlinearCapabilities(
            matrix_free=True,
            prepared_refresh=False,
            jit=True,
            implicit_differentiation=False,
            fixed_point=True,
        )

    @checked
    def solve(
        self,
        problem: FixedPointProblem,
        initial_state: PyTree[Any],
        /,
        *,
        termination: NonlinearTermination | None = None,
        args: Any = None,
        iteration: IterationPlan | None = None,
    ) -> NonlinearResult:
        termination_ = NonlinearTermination() if termination is None else termination
        if not isinstance(termination_, NonlinearTermination):
            raise TypeError("termination must be NonlinearTermination or None.")
        _validate_fixed_point_iteration(iteration)
        self.precision.validate_tolerance(termination_.absolute_residual)
        initial = validate_inexact_tree(initial_state, name="initial fixed-point state")
        _validate_auxiliary_output_precision(problem, initial, self.precision)
        space = PyTreeSpace(initial)
        state = space.flatten(initial)
        mapped_initial, initial_auxiliary, initial_work = problem.evaluate(initial, args)
        first = space.flatten(mapped_initial)
        residual = first - state
        self.precision.validate_trees(initial, residual)
        norm = _coordinate_norm(residual, self.precision)
        finite = jnp.all(jnp.isfinite(state)) & jnp.all(jnp.isfinite(residual))
        run = _SteffensenRun(
            state=state,
            residual=residual,
            auxiliary=initial_auxiliary,
            initial_norm=jnp.maximum(norm, 1e-30),
            norm=norm,
            step_norm=jnp.asarray(0.0, dtype=norm.dtype),
            iteration=jnp.asarray(0, dtype=jnp.int32),
            evaluations=jnp.asarray(1, dtype=jnp.int32),
            accepted_steps=jnp.asarray(0, dtype=jnp.int32),
            rejected_steps=jnp.asarray(0, dtype=jnp.int32),
            restarts=jnp.asarray(0, dtype=jnp.int32),
            nonfinite=(~finite).astype(jnp.int32),
            status=jnp.where(
                finite & (norm <= termination_.residual_threshold(norm)),
                int(NonlinearStatus.SUCCESS),
                jnp.where(
                    finite,
                    int(NonlinearStatus.ITERATING),
                    int(NonlinearStatus.NONFINITE_INPUT),
                ),
            ).astype(jnp.int32),
            evaluation_work=initial_work,
        )

        def condition(current: _SteffensenRun) -> Array:
            within = (
                jnp.asarray(True)
                if termination_.maximum_evaluations is None
                else current.evaluations + 3 <= termination_.maximum_evaluations
            )
            return (
                (current.status == int(NonlinearStatus.ITERATING))
                & (current.iteration < termination_.maximum_steps)
                & within
            )

        def body(current: _SteffensenRun) -> _SteffensenRun:
            current_tree = space.unflatten(current.state)
            mapped_first, _, first_work = problem.evaluate(current_tree, args)
            first_coordinates = space.flatten(mapped_first)
            first_tree = space.unflatten(first_coordinates)
            mapped_second, plain_auxiliary, second_work = problem.evaluate(
                first_tree, args
            )
            second_coordinates = space.flatten(mapped_second)
            second_ = self.precision.accumulation(second_coordinates)
            first_ = self.precision.accumulation(first_coordinates)
            current_ = self.precision.accumulation(current.state)
            denominator = second_ - 2.0 * first_ + current_
            usable = jnp.abs(denominator) >= self.denominator_tolerance
            accelerated = jnp.asarray(
                current_
                - jnp.where(
                    usable,
                    (first_ - current_) ** 2 / denominator,
                    0.0,
                ),
                dtype=current.state.dtype,
            )
            accelerated_tree = space.unflatten(accelerated)
            mapped_accelerated_tree, accelerated_auxiliary, accelerated_work = (
                problem.evaluate(accelerated_tree, args)
            )
            mapped_accelerated = space.flatten(mapped_accelerated_tree)
            accelerated_residual = mapped_accelerated - accelerated
            plain_residual = second_coordinates - first_coordinates
            accelerated_norm = _coordinate_norm(
                accelerated_residual,
                self.precision,
            )
            plain_norm = _coordinate_norm(plain_residual, self.precision)
            finite_accelerated = jnp.all(jnp.isfinite(accelerated)) & jnp.all(
                jnp.isfinite(accelerated_residual)
            )
            take_accelerated = (
                jnp.any(usable)
                & finite_accelerated
                & (accelerated_norm <= self.safeguard_factor * plain_norm)
            )
            candidate = jnp.where(
                take_accelerated,
                accelerated,
                first_coordinates,
            )
            candidate_residual = jnp.where(
                take_accelerated,
                accelerated_residual,
                plain_residual,
            )
            candidate_auxiliary = tree_where(
                take_accelerated, accelerated_auxiliary, plain_auxiliary
            )
            candidate_norm = _coordinate_norm(candidate_residual, self.precision)
            step_norm = _coordinate_norm(
                candidate - current.state,
                self.precision,
            )
            converged = candidate_norm <= termination_.residual_threshold(
                current.initial_norm
            )
            stagnated = ~converged & (
                step_norm
                <= termination_.step_threshold(
                    _coordinate_norm(current.state, self.precision)
                )
            )
            finite_candidate = jnp.all(jnp.isfinite(candidate)) & jnp.all(
                jnp.isfinite(candidate_residual)
            )
            status = jnp.where(
                ~finite_candidate,
                int(NonlinearStatus.NONFINITE_EVALUATION),
                jnp.where(
                    converged,
                    int(NonlinearStatus.SUCCESS),
                    jnp.where(
                        stagnated,
                        int(NonlinearStatus.RESIDUAL_STAGNATION),
                        int(NonlinearStatus.ITERATING),
                    ),
                ),
            ).astype(jnp.int32)
            return _SteffensenRun(
                state=candidate,
                residual=candidate_residual,
                auxiliary=candidate_auxiliary,
                initial_norm=current.initial_norm,
                norm=candidate_norm,
                step_norm=step_norm,
                iteration=current.iteration + 1,
                evaluations=current.evaluations + 3,
                accepted_steps=current.accepted_steps + 1,
                rejected_steps=current.rejected_steps
                + (~take_accelerated).astype(jnp.int32),
                restarts=current.restarts + (~take_accelerated).astype(jnp.int32),
                nonfinite=current.nonfinite + (~finite_accelerated).astype(jnp.int32),
                status=status,
                evaluation_work=jax.tree.map(
                    lambda total, first, second, accelerated: (
                        total + first + second + accelerated
                    ),
                    current.evaluation_work,
                    first_work,
                    second_work,
                    accelerated_work,
                ),
            )

        run = jax.lax.while_loop(condition, body, run)
        evaluation_exhausted = (
            jnp.asarray(False)
            if termination_.maximum_evaluations is None
            else run.evaluations + 3 > termination_.maximum_evaluations
        )
        status = jnp.where(
            run.status == int(NonlinearStatus.ITERATING),
            jnp.where(
                evaluation_exhausted,
                int(NonlinearStatus.MAXIMUM_EVALUATIONS_REACHED),
                int(NonlinearStatus.MAXIMUM_STEPS_REACHED),
            ),
            run.status,
        ).astype(jnp.int32)
        final_state = space.unflatten(run.state)
        final_residual = space.unflatten(run.residual)
        output_state = jax.tree.map(self.precision.output, final_state)
        method_id = (
            f"{self.method_id}:"
            f"{canonical_fingerprint({'kind': self.method_id, 'has_aux': True})}"
            if problem.has_aux
            else self.method_id
        )
        result = NonlinearResult(
            state=output_state,
            residual=final_residual,
            auxiliary=(
                run.auxiliary
                if problem.has_aux
                else jax.tree.map(
                    lambda value, residual_value: value + residual_value,
                    final_state,
                    final_residual,
                )
            ),
            status=status,
            diagnostics=NonlinearDiagnostics(
                initial_residual_norm=run.initial_norm,
                final_residual_norm=run.norm,
                final_step_norm=run.step_norm,
                iterations=run.iteration,
                residual_evaluations=run.evaluations,
                accepted_steps=run.accepted_steps,
                rejected_steps=run.rejected_steps,
                nonfinite_trials=run.nonfinite,
                acceleration_restarts=run.restarts,
            ),
            provenance=NonlinearProvenance(
                problem_id=problem.problem_id,
                method_id=method_id,
                derivative_id="none",
                globalization_id="residual-safeguard",
                precision_policy_id=self.precision.policy_id,
            ),
            precision_evidence=self.precision.evidence_for(
                final_state,
                final_residual,
                output_value=output_state,
            ),
            evaluation_work=run.evaluation_work,
        )
        return _attach_fixed_point_iteration(result, iteration, method_id)


def _picard_candidate(
    inverse_action: Callable[[PyTree[Any]], PyTree[Any]] | AbstractPreconditioner,
    damping: float,
    state: PyTree[Any],
    residual: PyTree[Any],
    /,
) -> PyTree[Array]:
    correction = (
        inverse_action.apply(residual)
        if isinstance(inverse_action, AbstractPreconditioner)
        else inverse_action(residual)
    )
    return tree_add_scaled(state, correction, -damping)


class PicardUpdate(AbstractNonlinearUpdate):
    """One preconditioned Picard correction as a finite nonlinear update.

    ``inverse_action`` is an `AbstractPreconditioner` (an `ACCELERATOR` slot
    whose learned implementations keep their PARAMETER arrays) or a stateless
    operation or callable module held as a dynamic child; arrays hidden in
    closures are rejected at training and artifact boundaries.
    """

    inverse_action: Callable[[PyTree[Any]], PyTree[Any]] | AbstractPreconditioner
    damping: float = eqx.field(static=True)
    precision: NonlinearPrecisionPolicy

    def __init__(
        self,
        inverse_action: Callable[[PyTree[Any]], PyTree[Any]] | AbstractPreconditioner,
        /,
        *,
        damping: float = 1.0,
        precision: NonlinearPrecisionPolicy | None = None,
    ) -> None:
        if not callable(inverse_action) and not isinstance(
            inverse_action, AbstractPreconditioner
        ):
            raise TypeError("inverse_action must be callable or AbstractPreconditioner.")
        damping_ = float(damping)
        if not isfinite(damping_) or not 0.0 < damping_ <= 1.0:
            raise ValueError("Picard damping must lie in (0, 1].")
        precision_ = NonlinearPrecisionPolicy() if precision is None else precision
        if not isinstance(precision_, NonlinearPrecisionPolicy):
            raise TypeError("precision must be NonlinearPrecisionPolicy or None.")
        self.inverse_action = inverse_action
        self.damping = damping_
        self.precision = precision_

    @property
    def update_id(self) -> str:
        return "picard-update"

    @property
    def capabilities(self) -> NonlinearUpdateCapabilities:
        return NonlinearUpdateCapabilities(
            jit=True,
            prepared_refresh=True,
            differentiable_action=True,
        )

    @property
    def maximum_work(self) -> NonlinearWork:
        return NonlinearWork(
            residual_evaluations=2,
            validity_evaluations=1,
            preconditioner_applications=1,
        )

    def _prepare_internal(
        self,
        problem: NonlinearSystemProblem,
        state: PyTree[Any],
        args: Any,
        /,
    ) -> None:
        del problem, state, args
        return None

    def _refresh_internal(
        self,
        internal_state: Any,
        problem: NonlinearSystemProblem,
        state: PyTree[Any],
        args: Any,
        /,
    ) -> Any:
        del problem, state, args
        return internal_state

    def _apply(
        self,
        prepared: PreparedNonlinearUpdate,
        state: PyTree[Any],
        args: Any,
        control: NonlinearUpdateControl,
        /,
    ) -> tuple[NonlinearUpdateResult, Any]:
        problem = prepared.problem
        state_ = prepared.plan.state_space.validate(state)

        def skipped(_: None) -> tuple[NonlinearUpdateResult, Any]:
            diagnostics = NonlinearUpdateDiagnostics(
                initial_residual_norm=jnp.asarray(jnp.nan),
                final_residual_norm=jnp.asarray(jnp.nan),
                step_norm=0.0,
                work=NonlinearWork.zero(),
            )
            return (
                NonlinearUpdateResult(
                    state=state_,
                    residual=prepared.plan.residual_space.zeros(),
                    auxiliary=prepared.reference_auxiliary,
                    status=NonlinearUpdateStatus.BUDGET_EXHAUSTED,
                    diagnostics=diagnostics,
                    provenance=NonlinearUpdateProvenance(
                        problem_id=problem.problem_id,
                        update_id=self.update_id,
                        plan_id=prepared.plan.plan_id,
                        notes=f"precision-policy={self.precision.policy_id}",
                    ),
                ),
                prepared.internal_state,
            )

        def execute(_: None) -> tuple[NonlinearUpdateResult, Any]:
            residual = problem.evaluate(state_, args)[0]
            self.precision.validate_trees(state_, residual)
            initial_norm = self.precision.norm(
                prepared.plan.residual_space,
                residual,
            )
            candidate = prepared.plan.state_space.validate(
                _picard_candidate(
                    self.inverse_action,
                    self.damping,
                    state_,
                    residual,
                )
            )
            candidate_residual, candidate_auxiliary = problem.evaluate(
                candidate,
                args,
            )
            final_norm = self.precision.norm(
                prepared.plan.residual_space,
                candidate_residual,
            )
            finite = tree_allfinite(candidate) & tree_allfinite(candidate_residual)
            valid = problem.valid(
                candidate,
                candidate_residual,
                candidate_auxiliary,
                args,
            )
            status = jnp.where(
                ~finite,
                int(NonlinearUpdateStatus.NONFINITE_EVALUATION),
                jnp.where(
                    ~valid,
                    int(NonlinearUpdateStatus.DOMAIN_REJECTED),
                    int(NonlinearUpdateStatus.APPLIED),
                ),
            ).astype(jnp.int32)
            step = jax.tree.map(
                lambda new, old: new - old,
                candidate,
                state_,
            )
            diagnostics = NonlinearUpdateDiagnostics(
                initial_residual_norm=initial_norm,
                final_residual_norm=final_norm,
                step_norm=self.precision.norm(
                    prepared.plan.state_space,
                    step,
                ),
                work=self.maximum_work,
                accepted_steps=(status == int(NonlinearUpdateStatus.APPLIED)).astype(
                    jnp.int32
                ),
                rejected_steps=(status != int(NonlinearUpdateStatus.APPLIED)).astype(
                    jnp.int32
                ),
                domain_failures=(finite & ~valid).astype(jnp.int32),
                nonfinite_trials=(~finite).astype(jnp.int32),
            )
            return (
                NonlinearUpdateResult(
                    state=candidate,
                    residual=candidate_residual,
                    auxiliary=candidate_auxiliary,
                    status=status,
                    diagnostics=diagnostics,
                    provenance=NonlinearUpdateProvenance(
                        problem_id=problem.problem_id,
                        update_id=self.update_id,
                        plan_id=prepared.plan.plan_id,
                        notes=f"precision-policy={self.precision.policy_id}",
                    ),
                ),
                prepared.internal_state,
            )

        return jax.lax.cond(
            control.permits(self.maximum_work),
            execute,
            skipped,
            operand=None,
        )


class PicardIteration(StrictModule):
    """Preconditioned Picard iteration for a physical nonlinear residual."""

    inverse_action: Callable[[PyTree[Any]], PyTree[Any]] | AbstractPreconditioner
    damping: float = eqx.field(static=True)
    acceleration: AndersonAcceleration | None = fixed_field()
    precision: NonlinearPrecisionPolicy

    def __init__(
        self,
        inverse_action: Callable[[PyTree[Any]], PyTree[Any]] | AbstractPreconditioner,
        /,
        *,
        damping: float = 1.0,
        acceleration: AndersonAcceleration | None = None,
        precision: NonlinearPrecisionPolicy | None = None,
    ) -> None:
        if not callable(inverse_action) and not isinstance(
            inverse_action, AbstractPreconditioner
        ):
            raise TypeError("inverse_action must be callable or AbstractPreconditioner.")
        if not isfinite(float(damping)) or not 0.0 < float(damping) <= 1.0:
            raise ValueError("Picard damping must lie in (0, 1].")
        if acceleration is not None and not isinstance(
            acceleration, AndersonAcceleration
        ):
            raise TypeError("acceleration must be AndersonAcceleration or None.")
        precision_ = NonlinearPrecisionPolicy() if precision is None else precision
        if not isinstance(precision_, NonlinearPrecisionPolicy):
            raise TypeError("precision must be NonlinearPrecisionPolicy or None.")
        self.inverse_action = inverse_action
        self.damping = float(damping)
        self.acceleration = acceleration
        self.precision = precision_

    def _method_id(self, fixed_point_method_id: str | None, /) -> str:
        acceleration = self.acceleration
        payload: dict[str, object] = {
            "kind": "picard-iteration",
            "damping": float(self.damping).hex(),
            "precision_policy": self.precision.policy_id,
            "fixed_point_method": fixed_point_method_id,
            "acceleration": (
                None
                if acceleration is None
                else {
                    "kind": acceleration.kind,
                    "history": acceleration.history,
                    "regularization": float(acceleration.regularization).hex(),
                    "safeguard_factor": float(acceleration.safeguard_factor).hex(),
                    "restart_condition": float(acceleration.restart_condition).hex(),
                    "linear": repr(acceleration.linear),
                }
            ),
        }
        prefix = "picard" if acceleration is None else "picard-anderson"
        return f"{prefix}:{canonical_fingerprint(payload)}"

    @property
    def method_id(self) -> str:
        return self._method_id(None)

    @checked
    def solve(
        self,
        problem: NonlinearSystemProblem,
        initial_state: PyTree[Any],
        /,
        *,
        termination: NonlinearTermination | None = None,
        args: Any = None,
        iteration: IterationPlan | None = None,
    ) -> NonlinearResult:
        termination_ = NonlinearTermination() if termination is None else termination
        if not isinstance(termination_, NonlinearTermination):
            raise TypeError("termination must be NonlinearTermination or None.")
        _validate_fixed_point_iteration(iteration)
        self.precision.validate_tolerance(termination_.absolute_residual)
        if (
            termination_.maximum_evaluations is not None
            and termination_.maximum_evaluations < 3
        ):
            raise ValueError(
                "Picard iteration requires at least three residual evaluations "
                "to solve and certify the physical problem."
            )
        fixed_termination = NonlinearTermination(
            absolute_residual=termination_.absolute_residual,
            relative_residual=termination_.relative_residual,
            maximum_residual=termination_.maximum_residual,
            absolute_step=termination_.absolute_step,
            relative_step=termination_.relative_step,
            maximum_steps=termination_.maximum_steps,
            maximum_evaluations=(
                None
                if termination_.maximum_evaluations is None
                else termination_.maximum_evaluations - 2
            ),
            maximum_linear_iterations=termination_.maximum_linear_iterations,
            divergence_factor=termination_.divergence_factor,
        )

        def mapping(state: PyTree[Any], current_args: Any) -> PyTree[Array]:
            residual = problem.residual(state, current_args)
            return _picard_candidate(
                self.inverse_action,
                self.damping,
                state,
                residual,
            )

        fixed_problem = FixedPointProblem(
            mapping,
            problem_id=f"{problem.problem_id}/picard-map",
        )
        result = FixedPointIteration(
            damping=1.0,
            acceleration=self.acceleration,
            precision=self.precision,
        ).solve(
            fixed_problem,
            initial_state,
            termination=fixed_termination,
            args=args,
            iteration=iteration,
        )
        model_state = self.precision.state(result.state)
        physical_residual, auxiliary = problem.evaluate(model_state, args)
        initial_model_state = self.precision.state(initial_state)
        initial_physical_residual, _ = problem.evaluate(initial_model_state, args)
        problem_ = problem.bind_spaces(model_state, physical_residual)
        self.precision.validate_trees(model_state, physical_residual)
        if problem_.residual_space is None:
            raise RuntimeError(
                "Binding the fixed-point residual did not produce its space."
            )
        physical_norm = self.precision.norm(
            problem_.residual_space,
            physical_residual,
        )
        initial_physical_norm = self.precision.norm(
            problem_.residual_space,
            initial_physical_residual,
        )
        successful = problem_.valid(model_state, physical_residual, auxiliary, args) & (
            physical_norm <= termination_.residual_threshold(initial_physical_norm)
        )
        status = jnp.where(
            successful,
            int(NonlinearStatus.SUCCESS),
            jnp.where(
                result.status == int(NonlinearStatus.SUCCESS),
                int(NonlinearStatus.RESIDUAL_STAGNATION),
                result.status,
            ),
        ).astype(jnp.int32)
        diagnostics = eqx.tree_at(
            lambda item: (
                item.initial_residual_norm,
                item.final_residual_norm,
                item.residual_evaluations,
            ),
            result.diagnostics,
            (
                initial_physical_norm,
                physical_norm,
                result.diagnostics.residual_evaluations + 2,
            ),
        )
        output_state = jax.tree.map(self.precision.output, model_state)
        children = (
            {}
            if result.precision_evidence is None
            else {"fixed-point": result.precision_evidence}
        )
        method_id = self._method_id(result.provenance.method_id)
        physical = NonlinearResult(
            state=output_state,
            residual=physical_residual,
            auxiliary=auxiliary,
            status=status,
            diagnostics=diagnostics,
            provenance=NonlinearProvenance(
                problem_id=problem.problem_id,
                method_id=method_id,
                derivative_id="preconditioned-residual-map",
                globalization_id="fixed-point-safeguard",
                precision_policy_id=self.precision.policy_id,
                notes=(
                    f"picard-damping={float(self.damping).hex()};"
                    f"picard-precision-policy={self.precision.policy_id};"
                    f"{result.provenance.notes}"
                ),
            ),
            precision_evidence=self.precision.evidence_for(
                model_state,
                physical_residual,
                children=children,
                output_value=output_state,
            ),
            attempts=result.attempts,
        )
        return _attach_fixed_point_iteration(physical, iteration, method_id)


__all__ = [
    "AndersonAcceleration",
    "FixedPointIteration",
    "PicardIteration",
    "PicardUpdate",
    "SteffensenIteration",
]
