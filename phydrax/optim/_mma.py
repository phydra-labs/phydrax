#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core
from jax.flatten_util import ravel_pytree

from phydrax.ein import contract
from phydrax.typing import PyTree

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from ..typing import parse
from ._iterative._base import AbstractMinimizationMethod
from ._iterative._types import (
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
from ._nonlinear_constraints import _canonical_constraints, _constraint_layout


type MMAGlobalization = Literal["none", "gcmma"]


def _require_array(value: Array | None, name: str, /) -> Array:
    if value is None:
        raise RuntimeError(f"Internal MMA state is missing required field {name!r}.")
    return value


def _validate_gcmma_controls(
    globalization: MMAGlobalization,
    rho_initial: float,
    rho_minimum: float,
    rho_scale_factor: float,
    max_inner_steps: int,
    conservatism_tolerance: float,
    /,
) -> tuple[MMAGlobalization, float, float, float, int, float]:
    mode = parse(globalization, MMAGlobalization, "globalization")
    if any(
        isinstance(value, bool)
        for value in (rho_initial, rho_minimum, rho_scale_factor, conservatism_tolerance)
    ):
        raise TypeError("GCMMA scalar controls must be real numbers, not bool.")
    rho_init = float(rho_initial)
    rho_min = float(rho_minimum)
    rho_scale = float(rho_scale_factor)
    tol = float(conservatism_tolerance)
    if not isfinite(rho_init) or rho_init <= 0.0:
        raise ValueError("rho_initial must be finite and positive.")
    if not isfinite(rho_min) or rho_min <= 0.0 or rho_min > rho_init:
        raise ValueError("rho_minimum must be finite, positive, and <= rho_initial.")
    if not isfinite(rho_scale) or rho_scale <= 1.0:
        raise ValueError("rho_scale_factor must be finite and greater than one.")
    if not isfinite(tol) or tol < 0.0:
        raise ValueError("conservatism_tolerance must be finite and non-negative.")
    if isinstance(max_inner_steps, bool) or not isinstance(
        max_inner_steps, (int, np.integer)
    ):
        raise TypeError("max_inner_steps must be an integer.")
    inner_steps = int(max_inner_steps)
    if inner_steps < 1:
        raise ValueError("max_inner_steps must be at least one.")
    return mode, rho_init, rho_min, rho_scale, inner_steps, tol


@final
class MMAPolicy(StrictModule):
    """Moving-asymptote, GCMMA conservatism, and separable dual-subproblem controls."""

    asymptote_initial: float = eqx.field(static=True)
    asymptote_shrink: float = eqx.field(static=True)
    asymptote_grow: float = eqx.field(static=True)
    move_limit: float = eqx.field(static=True)
    move_decay: float = eqx.field(static=True)
    minimum_move: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    dual_iterations: int = eqx.field(static=True)
    dual_bisections: int = eqx.field(static=True)
    dual_bracket_steps: int = eqx.field(static=True)
    feasibility_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)
    globalization: MMAGlobalization = eqx.field(static=True)
    rho_initial: float = eqx.field(static=True)
    rho_minimum: float = eqx.field(static=True)
    rho_scale_factor: float = eqx.field(static=True)
    max_inner_steps: int = eqx.field(static=True)
    conservatism_tolerance: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        asymptote_initial: float = 0.5,
        asymptote_shrink: float = 0.7,
        asymptote_grow: float = 1.2,
        move_limit: float = 0.2,
        move_decay: float = 1.0,
        minimum_move: float = 1.0e-3,
        regularization: float = 1.0e-5,
        dual_iterations: int = 400,
        dual_bisections: int = 64,
        dual_bracket_steps: int = 48,
        feasibility_tolerance: float = 1.0e-9,
        globalization: MMAGlobalization = "none",
        rho_initial: float = 1.0e-5,
        rho_minimum: float = 1.0e-5,
        rho_scale_factor: float = 1.1,
        max_inner_steps: int = 10,
        conservatism_tolerance: float = 1.0e-9,
    ) -> None:
        values = tuple(
            float(value)
            for value in (
                asymptote_initial,
                asymptote_shrink,
                asymptote_grow,
                move_limit,
                move_decay,
                minimum_move,
                regularization,
                feasibility_tolerance,
            )
        )
        if any(not isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("MMA controls must be finite and positive.")
        if values[1] >= 1.0 or values[2] <= 1.0:
            raise ValueError(
                "MMA asymptote factors must shrink below and grow above one."
            )
        if values[3] > 1.0 or values[4] > 1.0 or values[5] > values[3]:
            raise ValueError(
                "MMA move controls require minimum <= initial <= one and decay <= one."
            )
        iteration_values = (dual_iterations, dual_bisections, dual_bracket_steps)
        if any(isinstance(value, bool) or int(value) <= 0 for value in iteration_values):
            raise ValueError("MMA dual iteration counts must be positive integers.")
        (
            mode,
            rho_init,
            rho_min,
            rho_scale,
            inner_steps,
            conservatism_tol,
        ) = _validate_gcmma_controls(
            globalization,
            rho_initial,
            rho_minimum,
            rho_scale_factor,
            max_inner_steps,
            conservatism_tolerance,
        )
        (
            self.asymptote_initial,
            self.asymptote_shrink,
            self.asymptote_grow,
            self.move_limit,
            self.move_decay,
            self.minimum_move,
            self.regularization,
            self.feasibility_tolerance,
        ) = values
        self.dual_iterations = int(dual_iterations)
        self.dual_bisections = int(dual_bisections)
        self.dual_bracket_steps = int(dual_bracket_steps)
        self.globalization = mode
        self.rho_initial = rho_init
        self.rho_minimum = rho_min
        self.rho_scale_factor = rho_scale
        self.max_inner_steps = inner_steps
        self.conservatism_tolerance = conservatism_tol
        payload: dict[str, Any] = {
            "kind": "mma-policy",
            "asymptote_initial": self.asymptote_initial,
            "asymptote_shrink": self.asymptote_shrink,
            "asymptote_grow": self.asymptote_grow,
            "move_limit": self.move_limit,
            "move_decay": self.move_decay,
            "minimum_move": self.minimum_move,
            "regularization": self.regularization,
            "dual_iterations": self.dual_iterations,
            "dual_bisections": self.dual_bisections,
            "dual_bracket_steps": self.dual_bracket_steps,
            "feasibility_tolerance": self.feasibility_tolerance,
        }
        if mode != "none":
            payload.update(
                {
                    "globalization": self.globalization,
                    "rho_initial": self.rho_initial,
                    "rho_minimum": self.rho_minimum,
                    "rho_scale_factor": self.rho_scale_factor,
                    "max_inner_steps": self.max_inner_steps,
                    "conservatism_tolerance": self.conservatism_tolerance,
                }
            )
        self.policy_id = canonical_fingerprint(payload)


@final
class MMAEvidence(StrictModule):
    """Final separable-subproblem and asymptote evidence."""

    lower_asymptotes: Array
    upper_asymptotes: Array
    inequality_multipliers: Array
    subproblem_residual: Array
    final_move_limit: Array
    subproblem_iterations: Array
    inner_iterations: Array | None = None


@final
class _MMAState(StrictModule):
    parameters: Array
    previous: Array
    previous_previous: Array
    lower_asymptotes: Array
    upper_asymptotes: Array
    multipliers: Array
    subproblem_residual: Array
    status: Array
    iterations: Array
    objective_evaluations: Array
    gradient_evaluations: Array
    constraint_evaluations: Array
    accepted_steps: Array
    final_step_norm: Array
    initial_optimality: Array
    final_move_limit: Array
    rho_objective: Array | None = None
    rho_constraints: Array | None = None
    inner_iterations: Array | None = None


@final
class _GCMMAInnerCarry(StrictModule):
    candidate: Array
    multipliers: Array
    subproblem_residual: Array
    rho_objective: Array
    rho_constraints: Array
    inner_steps: Array
    evaluations: Array
    done: Array
    finite: Array
    conservative: Array


@final
class MethodOfMovingAsymptotes(AbstractMinimizationMethod):
    """Bounded inequality-constrained MMA with independent final KKT evidence."""

    policy: MMAPolicy

    def __init__(self, policy: MMAPolicy | None = None, /) -> None:
        policy_ = MMAPolicy() if policy is None else policy
        if not isinstance(policy_, MMAPolicy):
            raise TypeError("policy must be MMAPolicy or None.")
        self.policy = policy_

    @property
    def method_id(self) -> str:
        return f"mma/{self.policy.policy_id}"

    @property
    def capabilities(self) -> OptimizationCapabilities:
        return OptimizationCapabilities(
            scalar_objective=True,
            residual_objective=False,
            matrix_free=True,
            prepared_refresh=False,
            implicit_differentiation=False,
        )

    def solve(
        self,
        problem: MinimizationProblem,
        initial_parameters: PyTree[Any],
        /,
        *,
        termination: OptimizationTermination,
        args: Any,
    ) -> MinimizationResult:
        return _solve_mma(
            self,
            problem,
            initial_parameters,
            termination=termination,
            args=args,
        )


def _gcmma_coefficients(
    gradient: Array,
    lower_asymptote: Array,
    upper_asymptote: Array,
    parameters: Array,
    span: Array,
    rho: Array | float,
) -> tuple[Array, Array]:
    """Compute Svanberg (2002) separable convexification coefficients (p, q)."""
    positive = jnp.maximum(gradient, 0.0)
    negative = jnp.maximum(-gradient, 0.0)
    regularizer = jnp.asarray(rho, dtype=parameters.dtype) / span
    p = (upper_asymptote - parameters) ** 2 * (
        1.001 * positive + 0.001 * negative + regularizer
    )
    q = (parameters - lower_asymptote) ** 2 * (
        0.001 * positive + 1.001 * negative + regularizer
    )
    return p, q


def _gcmma_surrogate_delta(
    parameters: Array,
    candidate: Array,
    lower_asymptote: Array,
    upper_asymptote: Array,
    p: Array,
    q: Array,
    span: Array,
) -> tuple[Array, Array]:
    """Exact separable surrogate increment and convexification denominator d(x, x_k)."""
    step = candidate - parameters
    upper_k = upper_asymptote - parameters
    upper_trial = upper_asymptote - candidate
    lower_k = parameters - lower_asymptote
    lower_trial = candidate - lower_asymptote
    # Factored algebraic identities avoid catastrophic cancellation for small steps.
    increment = jnp.sum(
        p * step / (upper_trial * upper_k) - q * step / (lower_trial * lower_k),
        axis=-1,
    )
    d_denom = jnp.sum(
        (step**2 * (upper_asymptote - lower_asymptote))
        / (span * upper_trial * lower_trial),
        axis=-1,
    )
    return increment, d_denom


def _gcmma_update_rho(
    rho: Array,
    actual: Array,
    surrogate: Array,
    d_denom: Array,
    policy: MMAPolicy,
) -> Array:
    """Apply Svanberg (2002) conservatism increase rule for non-conservative surrogates."""
    safe_denom = jnp.where(d_denom > 0.0, d_denom, jnp.ones_like(d_denom))
    delta = jnp.where(
        d_denom > 0.0,
        jnp.maximum(actual - surrogate, 0.0) / safe_denom,
        jnp.zeros_like(rho),
    )
    violated = actual > surrogate + jnp.asarray(
        policy.conservatism_tolerance, dtype=rho.dtype
    )
    proposed = jnp.minimum(
        10.0 * rho,
        jnp.asarray(policy.rho_scale_factor, dtype=rho.dtype) * (rho + delta),
    )
    return jnp.where(violated, proposed, rho)


def _gcmma_backoff_rho(rho: Array, policy: MMAPolicy) -> Array:
    """Safely tighten rho without consuming invalid/nonfinite function residuals."""
    factor = max(2.0, policy.rho_scale_factor)
    return jnp.minimum(10.0 * rho, jnp.asarray(factor, dtype=rho.dtype) * rho)


def _gcmma_relax_rho(rho: Array, policy: MMAPolicy) -> Array:
    """Relax rho at accepted outer iterations per Svanberg (2002)."""
    return jnp.maximum(0.1 * rho, jnp.asarray(policy.rho_minimum, dtype=rho.dtype))


def _move_box(
    parameters: Array,
    asymptote_lower: Array,
    asymptote_upper: Array,
    lower: Array,
    upper: Array,
    move: Array,
) -> tuple[Array, Array]:
    span = upper - lower
    alpha = jnp.maximum(
        lower,
        jnp.maximum(
            asymptote_lower + 0.1 * (parameters - asymptote_lower),
            parameters - move * span,
        ),
    )
    beta = jnp.minimum(
        upper,
        jnp.minimum(
            asymptote_upper - 0.1 * (asymptote_upper - parameters),
            parameters + move * span,
        ),
    )
    return jnp.minimum(alpha, beta), beta


def _update_asymptotes(
    state: _MMAState,
    lower: Array,
    upper: Array,
    policy: MMAPolicy,
) -> tuple[Array, Array]:
    span = upper - lower
    initial_lower = state.parameters - policy.asymptote_initial * span
    initial_upper = state.parameters + policy.asymptote_initial * span
    sign = (state.parameters - state.previous) * (
        state.previous - state.previous_previous
    )
    factor = jnp.where(
        sign < 0.0,
        policy.asymptote_shrink,
        jnp.where(sign > 0.0, policy.asymptote_grow, 1.0),
    )
    history_lower = state.parameters - factor * (state.previous - state.lower_asymptotes)
    history_upper = state.parameters + factor * (state.upper_asymptotes - state.previous)
    history_lower = jnp.clip(
        history_lower,
        state.parameters - 10.0 * span,
        state.parameters - 0.01 * span,
    )
    history_upper = jnp.clip(
        history_upper,
        state.parameters + 0.01 * span,
        state.parameters + 10.0 * span,
    )
    early = state.iterations < 2
    return (
        jnp.where(early, initial_lower, history_lower),
        jnp.where(early, initial_upper, history_upper),
    )


def _solve_separable_dual_subproblem(
    parameters: Array,
    asymptote_lower: Array,
    asymptote_upper: Array,
    alpha: Array,
    beta: Array,
    inequalities: Array,
    p0: Array,
    q0: Array,
    p_rows: Array,
    q_rows: Array,
    policy: MMAPolicy,
) -> tuple[Array, Array, Array]:
    offset = (
        jnp.sum(
            p_rows / (asymptote_upper - parameters)
            + q_rows / (parameters - asymptote_lower),
            axis=1,
        )
        - inequalities
    )

    def primal(multipliers: Array) -> Array:
        p = p0 + contract("m,mn->n", multipliers, p_rows)
        q = q0 + contract("m,mn->n", multipliers, q_rows)
        root_p = jnp.sqrt(jnp.maximum(p, jnp.finfo(p.dtype).tiny))
        root_q = jnp.sqrt(jnp.maximum(q, jnp.finfo(q.dtype).tiny))
        candidate = (root_p * asymptote_lower + root_q * asymptote_upper) / (
            root_p + root_q
        )
        return jnp.clip(candidate, alpha, beta)

    def approximate_constraints(candidate: Array) -> Array:
        return (
            jnp.sum(
                p_rows / (asymptote_upper - candidate)
                + q_rows / (candidate - asymptote_lower),
                axis=1,
            )
            - offset
        )

    count = inequalities.shape[0]
    multipliers = jnp.zeros((count,), dtype=parameters.dtype)
    if count > 0:

        def update_coordinate(index: Array, current: Array) -> Array:
            zeroed = current.at[index].set(0.0)

            def bracket_body(
                _: Array, bracket: tuple[Array, Array]
            ) -> tuple[Array, Array]:
                lo, hi = bracket
                trial = zeroed.at[index].set(hi)
                violated = approximate_constraints(primal(trial))[index] > 0.0
                return (
                    jnp.where(violated, hi, lo),
                    jnp.where(violated, 2.0 * hi, hi),
                )

            lo, hi = jax.lax.fori_loop(
                0,
                policy.dual_bracket_steps,
                bracket_body,
                (
                    jnp.asarray(0.0, parameters.dtype),
                    jnp.asarray(1.0, parameters.dtype),
                ),
            )

            def bisect_body(
                _: Array, bracket: tuple[Array, Array]
            ) -> tuple[Array, Array]:
                lower_multiplier, upper_multiplier = bracket
                midpoint = 0.5 * (lower_multiplier + upper_multiplier)
                trial = zeroed.at[index].set(midpoint)
                violated = approximate_constraints(primal(trial))[index] > 0.0
                return (
                    jnp.where(violated, midpoint, lower_multiplier),
                    jnp.where(violated, upper_multiplier, midpoint),
                )

            lo, hi = jax.lax.fori_loop(0, policy.dual_bisections, bisect_body, (lo, hi))
            derivative_at_zero = approximate_constraints(primal(zeroed))[index]
            value = jnp.where(derivative_at_zero <= 0.0, 0.0, 0.5 * (lo + hi))
            return current.at[index].set(value)

        sweeps = max(1, policy.dual_iterations // count)

        def sweep_body(_: Array, current: Array) -> Array:
            return jax.lax.fori_loop(0, count, update_coordinate, current)

        multipliers = jax.lax.fori_loop(0, sweeps, sweep_body, multipliers)
        candidate = primal(multipliers)
        zero = jnp.asarray(0.0, dtype=parameters.dtype)
        residual = jnp.max(
            jnp.maximum(approximate_constraints(candidate), zero),
            initial=zero,
        )
        return candidate, multipliers, jnp.maximum(residual, zero)

    return primal(multipliers), multipliers, jnp.asarray(0.0, dtype=parameters.dtype)


def _mma_subproblem(
    state: _MMAState,
    objective_gradient: Array,
    inequalities: Array,
    inequality_jacobian: Array,
    lower: Array,
    upper: Array,
    policy: MMAPolicy,
) -> tuple[Array, Array, Array, Array, Array]:
    span = upper - lower
    asymptote_lower, asymptote_upper = _update_asymptotes(state, lower, upper, policy)
    move = jnp.maximum(policy.minimum_move, state.final_move_limit)
    alpha, beta = _move_box(
        state.parameters, asymptote_lower, asymptote_upper, lower, upper, move
    )
    p0, q0 = _gcmma_coefficients(
        objective_gradient,
        asymptote_lower,
        asymptote_upper,
        state.parameters,
        span,
        policy.regularization,
    )
    p_rows, q_rows = jax.vmap(
        lambda row: _gcmma_coefficients(
            row,
            asymptote_lower,
            asymptote_upper,
            state.parameters,
            span,
            policy.regularization,
        )
    )(inequality_jacobian)
    candidate, multipliers, residual = _solve_separable_dual_subproblem(
        state.parameters,
        asymptote_lower,
        asymptote_upper,
        alpha,
        beta,
        inequalities,
        p0,
        q0,
        p_rows,
        q_rows,
        policy,
    )
    return candidate, asymptote_lower, asymptote_upper, multipliers, residual


def _gcmma_subproblem_trial(
    parameters: Array,
    current_value: Array,
    objective_gradient: Array,
    inequalities: Array,
    inequality_jacobian: Array,
    asymptote_lower: Array,
    asymptote_upper: Array,
    alpha: Array,
    beta: Array,
    span: Array,
    rho_objective: Array,
    rho_constraints: Array,
    policy: MMAPolicy,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    p0, q0 = _gcmma_coefficients(
        objective_gradient,
        asymptote_lower,
        asymptote_upper,
        parameters,
        span,
        rho_objective,
    )
    p_rows, q_rows = jax.vmap(
        lambda row, rho_c: _gcmma_coefficients(
            row,
            asymptote_lower,
            asymptote_upper,
            parameters,
            span,
            rho_c,
        ),
        in_axes=(0, 0),
    )(inequality_jacobian, rho_constraints)
    candidate, multipliers, residual = _solve_separable_dual_subproblem(
        parameters,
        asymptote_lower,
        asymptote_upper,
        alpha,
        beta,
        inequalities,
        p0,
        q0,
        p_rows,
        q_rows,
        policy,
    )
    obj_delta, d_denom = _gcmma_surrogate_delta(
        parameters, candidate, asymptote_lower, asymptote_upper, p0, q0, span
    )
    con_delta, _ = _gcmma_surrogate_delta(
        parameters, candidate, asymptote_lower, asymptote_upper, p_rows, q_rows, span
    )
    return (
        candidate,
        multipliers,
        residual,
        current_value + obj_delta,
        inequalities + con_delta,
        d_denom,
    )


def _gcmma_inner_loop(
    state: _MMAState,
    current_value: Array,
    gradient: Array,
    inequalities: Array,
    jacobian: Array,
    asymptote_lower: Array,
    asymptote_upper: Array,
    lower: Array,
    upper: Array,
    objective_flat: Callable[[Array], Array],
    inequalities_flat: Callable[[Array], Array],
    policy: MMAPolicy,
) -> _GCMMAInnerCarry:
    span = upper - lower
    move = jnp.maximum(policy.minimum_move, state.final_move_limit)
    alpha, beta = _move_box(
        state.parameters, asymptote_lower, asymptote_upper, lower, upper, move
    )
    rho_obj = _require_array(state.rho_objective, "rho_objective")
    rho_con = _require_array(state.rho_constraints, "rho_constraints")
    initial = _GCMMAInnerCarry(
        state.parameters,
        state.multipliers,
        state.subproblem_residual,
        rho_obj,
        rho_con,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(False),
    )

    def condition(carry: _GCMMAInnerCarry) -> Array:
        return (~carry.done) & (carry.inner_steps <= policy.max_inner_steps)

    def body(carry: _GCMMAInnerCarry) -> _GCMMAInnerCarry:
        (
            candidate,
            multipliers,
            residual,
            surrogate_obj,
            surrogate_con,
            d_denom,
        ) = _gcmma_subproblem_trial(
            state.parameters,
            current_value,
            gradient,
            inequalities,
            jacobian,
            asymptote_lower,
            asymptote_upper,
            alpha,
            beta,
            span,
            carry.rho_objective,
            carry.rho_constraints,
            policy,
        )
        cand_value = objective_flat(candidate)
        cand_ineq = inequalities_flat(candidate)
        finite = (
            jnp.isfinite(cand_value)
            & jnp.all(jnp.isfinite(cand_ineq))
            & jnp.all(jnp.isfinite(candidate))
        )
        tol = jnp.asarray(policy.conservatism_tolerance, dtype=state.parameters.dtype)
        conservative = (
            finite
            & (cand_value <= surrogate_obj + tol)
            & jnp.all(cand_ineq <= surrogate_con + tol)
        )
        updated_rho_obj = jnp.where(
            finite,
            _gcmma_update_rho(
                carry.rho_objective, cand_value, surrogate_obj, d_denom, policy
            ),
            _gcmma_backoff_rho(carry.rho_objective, policy),
        )
        updated_rho_con = jnp.where(
            finite,
            _gcmma_update_rho(
                carry.rho_constraints, cand_ineq, surrogate_con, d_denom, policy
            ),
            _gcmma_backoff_rho(carry.rho_constraints, policy),
        )
        retry = (~conservative) & (carry.inner_steps < policy.max_inner_steps)
        next_rho_obj = jnp.where(conservative, carry.rho_objective, updated_rho_obj)
        next_rho_con = jnp.where(conservative, carry.rho_constraints, updated_rho_con)
        return _GCMMAInnerCarry(
            candidate,
            multipliers,
            residual,
            next_rho_obj,
            next_rho_con,
            carry.inner_steps + retry.astype(jnp.int32),
            carry.evaluations + 1,
            ~retry,
            finite,
            conservative,
        )

    return jax.lax.while_loop(condition, body, initial)


def _mma_outer_step(
    current: _MMAState,
    evaluate: Callable[[Array], tuple[Array, Array, Array, Array]],
    lower: Array,
    upper: Array,
    policy: MMAPolicy,
    termination: OptimizationTermination,
) -> _MMAState:
    _, gradient, inequalities, jacobian = evaluate(current.parameters)
    candidate, asymptote_lower, asymptote_upper, multipliers, subproblem_residual = (
        _mma_subproblem(
            current,
            gradient,
            inequalities,
            jacobian,
            lower,
            upper,
            policy,
        )
    )
    candidate_value, candidate_gradient, candidate_inequalities, _ = evaluate(candidate)
    finite = (
        jnp.isfinite(candidate_value)
        & jnp.all(jnp.isfinite(candidate_gradient))
        & jnp.all(jnp.isfinite(candidate_inequalities))
        & jnp.all(jnp.isfinite(candidate))
    )
    step_norm = jnp.max(jnp.abs(candidate - current.parameters), initial=0.0)
    stagnated = step_norm <= termination.step_threshold(
        jnp.max(jnp.abs(current.parameters), initial=0.0)
    )
    status = jnp.where(
        ~finite,
        int(OptimizationStatus.NONFINITE_EVALUATION),
        jnp.where(
            stagnated,
            int(OptimizationStatus.STAGNATION),
            int(OptimizationStatus.ITERATING),
        ),
    ).astype(jnp.int32)
    move = jnp.maximum(
        policy.minimum_move,
        current.final_move_limit * policy.move_decay,
    )
    return _MMAState(
        jnp.where(finite, candidate, current.parameters),
        jnp.where(finite, current.parameters, current.previous),
        jnp.where(finite, current.previous, current.previous_previous),
        asymptote_lower,
        asymptote_upper,
        jnp.where(finite, multipliers, current.multipliers),
        jnp.where(finite, subproblem_residual, current.subproblem_residual),
        status,
        current.iterations + 1,
        current.objective_evaluations + 2,
        current.gradient_evaluations + 2,
        current.constraint_evaluations + 4,
        current.accepted_steps + finite.astype(jnp.int32),
        step_norm,
        current.initial_optimality,
        move,
        current.rho_objective,
        current.rho_constraints,
        current.inner_iterations,
    )


def _gcmma_outer_step(
    current: _MMAState,
    evaluate: Callable[[Array], tuple[Array, Array, Array, Array]],
    objective_flat: Callable[[Array], Array],
    inequalities_flat: Callable[[Array], Array],
    lower: Array,
    upper: Array,
    policy: MMAPolicy,
    termination: OptimizationTermination,
) -> _MMAState:
    current_value, gradient, inequalities, jacobian = evaluate(current.parameters)
    asymptote_lower, asymptote_upper = _update_asymptotes(current, lower, upper, policy)
    inner = _gcmma_inner_loop(
        current,
        current_value,
        gradient,
        inequalities,
        jacobian,
        asymptote_lower,
        asymptote_upper,
        lower,
        upper,
        objective_flat,
        inequalities_flat,
        policy,
    )
    finite = inner.finite
    step_norm = jnp.max(jnp.abs(inner.candidate - current.parameters), initial=0.0)
    stagnated = step_norm <= termination.step_threshold(
        jnp.max(jnp.abs(current.parameters), initial=0.0)
    )
    status = jnp.where(
        ~finite,
        int(OptimizationStatus.NONFINITE_EVALUATION),
        jnp.where(
            stagnated,
            int(OptimizationStatus.STAGNATION),
            int(OptimizationStatus.ITERATING),
        ),
    ).astype(jnp.int32)
    move = jnp.maximum(
        policy.minimum_move,
        current.final_move_limit * policy.move_decay,
    )
    relax = finite & inner.conservative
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
        jnp.where(finite, inner.candidate, current.parameters),
        jnp.where(finite, current.parameters, current.previous),
        jnp.where(finite, current.previous, current.previous_previous),
        asymptote_lower,
        asymptote_upper,
        jnp.where(finite, inner.multipliers, current.multipliers),
        jnp.where(finite, inner.subproblem_residual, current.subproblem_residual),
        status,
        current.iterations + 1,
        current.objective_evaluations + 1 + inner.evaluations,
        current.gradient_evaluations + 1,
        current.constraint_evaluations + 2 + inner.evaluations,
        current.accepted_steps + finite.astype(jnp.int32),
        step_norm,
        current.initial_optimality,
        move,
        next_rho_obj,
        next_rho_con,
        prev_inner + inner.inner_steps,
    )


def _validate_mma_bounds(
    problem: MinimizationProblem,
    initial_parameters: PyTree[Any],
    /,
) -> tuple[Array, Callable[[Array], PyTree[Any]], Array, Array]:
    if problem.bounds is None:
        raise ValueError("MMA requires explicit finite parameter bounds.")
    flat_initial, unravel = ravel_pytree(initial_parameters)
    lower_tree, upper_tree = problem.bounds.materialize(initial_parameters)
    lower, _ = ravel_pytree(lower_tree)
    upper, _ = ravel_pytree(upper_tree)
    if not isinstance(lower, core.Tracer):
        lower_host = np.asarray(lower)
        upper_host = np.asarray(upper)
        if np.any(
            ~np.isfinite(lower_host)
            | ~np.isfinite(upper_host)
            | (upper_host <= lower_host)
        ):
            raise ValueError("MMA requires finite parameter bounds with positive width.")
    flat_initial = eqx.error_if(
        flat_initial,
        jnp.any(~jnp.isfinite(lower) | ~jnp.isfinite(upper) | (upper <= lower)),
        "MMA requires finite parameter bounds with positive width.",
    )
    return flat_initial, unravel, lower, upper


def _mma_globalization_provenance(policy: MMAPolicy, /) -> tuple[str, str]:
    match policy.globalization:
        case "none":
            return (
                "moving-asymptotes",
                "Finite-box, feasible-start, inequality-constrained MMA.",
            )
        case "gcmma":
            return (
                "globally-convergent-moving-asymptotes",
                "Finite-box, feasible-start, conservative inequality-constrained GCMMA.",
            )
        case _:
            assert_never(policy.globalization)


def _solve_mma(
    method: MethodOfMovingAsymptotes,
    problem: MinimizationProblem,
    initial_parameters: PyTree[Any],
    /,
    *,
    termination: OptimizationTermination,
    args: Any,
) -> MinimizationResult:
    if not isinstance(problem, MinimizationProblem):
        raise TypeError("problem must be a MinimizationProblem.")
    if not isinstance(termination, OptimizationTermination):
        raise TypeError("termination must be an OptimizationTermination.")
    flat_initial, unravel, lower, upper = _validate_mma_bounds(
        problem, initial_parameters
    )
    bounds = problem.bounds
    if bounds is None:
        raise ValueError("MMA requires explicit finite parameter bounds.")
    constraints_only = MinimizationProblem(
        problem.objective,
        has_aux=problem.has_aux,
        constraints=problem.constraints,
        problem_id=problem.problem_id,
    )
    layout = _constraint_layout(constraints_only, initial_parameters, args)
    if layout.equality_indices.size:
        raise ValueError("MMA currently supports inequalities, not equalities.")

    def objective_flat(coordinates: Array) -> Array:
        value, _ = problem.value(unravel(coordinates), args)
        return value

    def inequalities_flat(coordinates: Array) -> Array:
        _, inequalities = _canonical_constraints(
            constraints_only,
            layout,
            unravel(coordinates),
            args,
        )
        return inequalities

    def evaluate(coordinates: Array) -> tuple[Array, Array, Array, Array]:
        value, gradient = jax.value_and_grad(objective_flat)(coordinates)
        inequalities = inequalities_flat(coordinates)
        jacobian = jax.jacrev(inequalities_flat)(coordinates)
        return value, gradient, inequalities, jacobian

    initial_value, initial_gradient, initial_inequalities, _ = evaluate(flat_initial)
    initial_feasibility = jnp.max(jnp.maximum(initial_inequalities, 0.0), initial=0.0)
    initial_projected = bounds.projected_gradient(
        initial_parameters,
        unravel(initial_gradient),
    )
    initial_projected_flat, _ = ravel_pytree(initial_projected)
    initial_optimality = jnp.maximum(
        jnp.max(jnp.abs(initial_projected_flat), initial=0.0),
        initial_feasibility,
    )
    feasible = (
        bounds.contains(initial_parameters)
        & (initial_feasibility <= method.policy.feasibility_tolerance)
        & jnp.isfinite(initial_value)
        & jnp.all(jnp.isfinite(initial_gradient))
    )
    initial_status = jnp.where(
        feasible,
        int(OptimizationStatus.ITERATING),
        int(OptimizationStatus.INFEASIBLE),
    ).astype(jnp.int32)
    span = upper - lower
    state = _MMAState(
        flat_initial,
        flat_initial,
        flat_initial,
        flat_initial - method.policy.asymptote_initial * span,
        flat_initial + method.policy.asymptote_initial * span,
        jnp.zeros_like(initial_inequalities),
        jnp.asarray(0.0, flat_initial.dtype),
        initial_status,
        jnp.asarray(0, jnp.int32),
        jnp.asarray(1, jnp.int32),
        jnp.asarray(1, jnp.int32),
        jnp.asarray(2, jnp.int32),
        jnp.asarray(0, jnp.int32),
        jnp.asarray(0.0, flat_initial.dtype),
        initial_optimality,
        jnp.asarray(method.policy.move_limit, flat_initial.dtype),
        jnp.asarray(method.policy.rho_initial, flat_initial.dtype),
        jnp.full_like(initial_inequalities, method.policy.rho_initial),
        jnp.asarray(0, jnp.int32),
    )

    def condition(current: _MMAState) -> Array:
        within_evaluations = (
            jnp.asarray(True)
            if termination.maximum_evaluations is None
            else current.objective_evaluations < termination.maximum_evaluations
        )
        return (
            (current.status == int(OptimizationStatus.ITERATING))
            & (current.iterations < termination.maximum_steps)
            & within_evaluations
        )

    def body(current: _MMAState) -> _MMAState:
        match method.policy.globalization:
            case "none":
                return _mma_outer_step(
                    current, evaluate, lower, upper, method.policy, termination
                )
            case "gcmma":
                return _gcmma_outer_step(
                    current,
                    evaluate,
                    objective_flat,
                    inequalities_flat,
                    lower,
                    upper,
                    method.policy,
                    termination,
                )
            case _:
                assert_never(method.policy.globalization)

    state = jax.lax.while_loop(condition, body, state)
    (final_value, auxiliary), final_gradient_tree = problem.value_and_gradient(
        unravel(state.parameters), args
    )
    final_gradient, _ = ravel_pytree(final_gradient_tree)
    final_inequalities = inequalities_flat(state.parameters)
    final_jacobian = jax.jacrev(inequalities_flat)(state.parameters)
    lagrangian_gradient = final_gradient + contract(
        "m,mn->n", state.multipliers, final_jacobian
    )
    projected_tree = bounds.projected_gradient(
        unravel(state.parameters), unravel(lagrangian_gradient)
    )
    projected, _ = ravel_pytree(projected_tree)
    projected_norm = jnp.max(jnp.abs(projected), initial=0.0)
    primal = jnp.maximum(
        jnp.max(jnp.maximum(final_inequalities, 0.0), initial=0.0),
        bounds.violation(unravel(state.parameters)),
    )
    dual = jnp.max(jnp.maximum(-state.multipliers, 0.0), initial=0.0)
    slacks = jnp.maximum(-final_inequalities, 0.0)
    complementarity = jnp.max(jnp.abs(state.multipliers * slacks), initial=0.0)
    optimality = jnp.maximum(
        jnp.maximum(projected_norm, primal), jnp.maximum(dual, complementarity)
    )
    threshold = termination.optimality_threshold(state.initial_optimality)
    finite = (
        jnp.isfinite(final_value)
        & jnp.all(jnp.isfinite(final_gradient))
        & jnp.all(jnp.isfinite(final_inequalities))
        & jnp.isfinite(optimality)
    )
    certified = finite & (optimality <= threshold)
    exhausted_evaluations = (
        jnp.asarray(False)
        if termination.maximum_evaluations is None
        else state.objective_evaluations >= termination.maximum_evaluations
    )
    status = jnp.where(
        certified,
        int(OptimizationStatus.SUCCESS),
        jnp.where(
            state.status == int(OptimizationStatus.ITERATING),
            jnp.where(
                exhausted_evaluations,
                int(OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED),
                int(OptimizationStatus.MAXIMUM_STEPS_REACHED),
            ),
            state.status,
        ),
    ).astype(jnp.int32)
    active = final_inequalities >= -method.policy.feasibility_tolerance
    constrained_certificate = ConstrainedOptimalityCertificate(
        equality_multipliers=jnp.empty((0,), state.parameters.dtype),
        inequality_multipliers=state.multipliers,
        slacks=slacks,
        active_mask=active,
        stationarity_residual=unravel(projected),
        primal_feasibility=primal,
        dual_feasibility=dual,
        complementarity=complementarity,
        inequality_sources=layout.inequality_sources,
    )
    certificate_id = canonical_fingerprint(
        {
            "kind": "mma-active-kkt",
            "problem": problem.problem_id,
            "policy": method.policy.policy_id,
        }
    )
    optimality_certificate = OptimizationCertificate(
        kind="active-kkt",
        tolerance=threshold,
        optimality_norm=optimality,
        primal_feasibility=primal,
        dual_feasibility=dual,
        complementarity=complementarity,
        projected_stationarity=projected_norm,
        finite=finite,
        regular=jnp.isfinite(state.subproblem_residual),
        certified=certified,
        evaluation_work=state.objective_evaluations + 1,
        certificate_id=certificate_id,
    )
    diagnostics = OptimizationDiagnostics(
        iterations=state.iterations,
        accepted_steps=state.accepted_steps,
        rejected_steps=state.iterations - state.accepted_steps,
        objective_evaluations=state.objective_evaluations + 1,
        gradient_evaluations=state.gradient_evaluations + 1,
        constraint_evaluations=state.constraint_evaluations + 2,
        initial_optimality_norm=state.initial_optimality,
        final_optimality_norm=optimality,
        final_step_norm=state.final_step_norm,
        accepted_step_size=state.final_move_limit,
        primal_feasibility=primal,
        dual_feasibility=dual,
        complementarity=complementarity,
        active_constraints=jnp.sum(active, dtype=jnp.int32),
    )
    globalization_label, notes = _mma_globalization_provenance(method.policy)
    provenance = OptimizationProvenance(
        problem_id=problem.problem_id,
        method=method.method_id,
        backend="phydrax",
        globalization=globalization_label,
        matrix_free=True,
        implicit_differentiation=False,
        notes=notes,
    )
    inner_iterations = _require_array(state.inner_iterations, "inner_iterations")
    evidence = MMAEvidence(
        state.lower_asymptotes,
        state.upper_asymptotes,
        state.multipliers,
        state.subproblem_residual,
        state.final_move_limit,
        (state.iterations + inner_iterations) * method.policy.dual_iterations,
        inner_iterations,
    )
    return MinimizationResult(
        unravel(state.parameters),
        final_value,
        auxiliary,
        status,
        diagnostics,
        provenance,
        certificate=constrained_certificate,
        optimality_certificate=optimality_certificate,
        method_evidence=evidence,
    )


__all__ = [
    "MMAEvidence",
    "MMAGlobalization",
    "MMAPolicy",
    "MethodOfMovingAsymptotes",
]
