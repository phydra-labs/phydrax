#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""AAD, implicit-system and symmetric-bump sensitivity evidence."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._validation import canonical_identifier
from ...linalg import (
    ArraySpace,
    DenseLinearOperator,
    FactorizationPolicy,
    factorize,
    LinearSystem,
    solve,
)
from ...sparse import (
    compile_sparse_hessian,
    compile_sparse_jacobian,
    prepare_sparse_linearization,
    SparseCoordinateOperator,
    SparseDerivativePlan,
    SparseDerivativeVerification,
    verify_sparse_derivative,
)
from ...typing import checked, parse, PRNGKey
from ...uq._sensitivity import (
    likelihood_ratio_gradient,
    SENSITIVITY_NONFINITE,
    SENSITIVITY_SUCCESS,
    SensitivityGradientResult,
)
from ..core._evidence import FinanceEvidenceBinding
from ..core._laws import PricingLaw
from ._types import ValuationResult


type GreekMethod = Literal["aad", "implicit", "central-bump"]
type HybridGreekMode = Literal["pathwise", "likelihood_ratio", "brownian_bridge_barrier"]
type BarrierSide = Literal["up", "down"]


@final
class GreekRequest(StrictModule):
    parameter_names: tuple[str, ...] = eqx.field(static=True)
    second_order_names: tuple[str, ...] = eqx.field(static=True)
    bump_sizes: Array | None
    parameter_count: int = eqx.field(static=True)

    def __init__(
        self,
        parameter_names: Sequence[str],
        /,
        *,
        second_order_names: Sequence[str] = (),
        bump_sizes: ArrayLike | None = None,
    ) -> None:
        names = tuple(parameter_names)
        if not names or any(not isinstance(value, str) or not value for value in names):
            raise ValueError("parameter_names must contain non-empty strings.")
        if len(set(names)) != len(names):
            raise ValueError("parameter_names must be unique.")
        second = tuple(second_order_names)
        if len(set(second)) != len(second) or any(value not in names for value in second):
            raise ValueError(
                "second_order_names must be a unique subset of parameter_names."
            )
        bumps = None if bump_sizes is None else jnp.asarray(bump_sizes, dtype=jnp.float64)
        if bumps is not None:
            if bumps.shape != (len(names),):
                raise ValueError("bump_sizes must contain one value per parameter.")
            bumps = eqx.error_if(
                bumps,
                jnp.any(~jnp.isfinite(bumps)) | jnp.any(bumps <= 0.0),
                "bump_sizes must be finite and positive.",
            )
        self.parameter_names, self.second_order_names = names, second
        self.bump_sizes, self.parameter_count = bumps, len(names)


@final
class GreekEvidence(StrictModule):
    finite: Array
    base_value: Array
    residual_norm: Array | None
    condition_estimate: Array | None
    truncation_estimate: Array | None
    binding: FinanceEvidenceBinding | None
    method: GreekMethod = eqx.field(static=True)
    valuation_id: str = eqx.field(static=True)


@final
class GreekResult(StrictModule):
    first_order: Array
    second_order_diagonal: Array
    request: GreekRequest
    evidence: GreekEvidence

    def __init__(
        self,
        first_order: ArrayLike,
        second_order_diagonal: ArrayLike,
        request: GreekRequest,
        evidence: GreekEvidence,
        /,
    ) -> None:
        if not isinstance(request, GreekRequest) or not isinstance(
            evidence, GreekEvidence
        ):
            raise TypeError("request/evidence must be Greek records.")
        first = jnp.asarray(first_order)
        second = jnp.asarray(second_order_diagonal, dtype=first.dtype)
        if first.shape != (request.parameter_count,) or second.shape != first.shape:
            raise ValueError(
                "Greek arrays must contain one entry per requested parameter."
            )
        self.first_order, self.second_order_diagonal = first, second
        self.request, self.evidence = request, evidence

    def first(self, name: str, /) -> Array:
        if name not in self.request.parameter_names:
            raise KeyError(name)
        return self.first_order[self.request.parameter_names.index(name)]

    def second(self, name: str, /) -> Array:
        if name not in self.request.second_order_names:
            raise KeyError(f"second-order Greek {name!r} was not requested.")
        return self.second_order_diagonal[self.request.parameter_names.index(name)]


def _scalar_value(value: Any) -> Array:
    resolved = value.value if isinstance(value, ValuationResult) else jnp.asarray(value)
    if resolved.shape != ():
        raise ValueError("Greek evaluation requires a scalar valuation output.")
    return resolved


def evaluate_aad_greeks(
    valuation: StrictModule,
    parameters: ArrayLike,
    request: GreekRequest,
    /,
    *,
    valuation_id: str,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> GreekResult:
    """Differentiate a content-addressable StrictModule valuation functional."""

    if not isinstance(valuation, StrictModule) or not callable(valuation):
        raise TypeError(
            "valuation must be a callable StrictModule; opaque callables are not accepted."
        )
    if not isinstance(request, GreekRequest):
        raise TypeError("request must be GreekRequest.")
    if not isinstance(valuation_id, str) or not valuation_id:
        raise ValueError("valuation_id must be a non-empty semantic identifier.")
    parameter_array = jnp.asarray(parameters, dtype=jnp.float64)
    if parameter_array.shape != (request.parameter_count,):
        raise ValueError("parameters must contain one value per requested parameter.")

    def function(candidate: Array) -> Array:
        return _scalar_value(valuation(candidate))

    diagonal = jnp.full_like(parameter_array, jnp.nan)
    if request.second_order_names:
        (base, gradient), gradient_action = jax.linearize(
            jax.value_and_grad(function), parameter_array
        )
        indices = jnp.asarray(
            tuple(
                request.parameter_names.index(name) for name in request.second_order_names
            ),
            dtype=jnp.int32,
        )

        def requested_diagonal(index: Array) -> Array:
            basis = jnp.zeros_like(parameter_array).at[index].set(1.0)
            _, response = gradient_action(basis)
            return response[index]

        diagonal = diagonal.at[indices].set(jax.lax.map(requested_diagonal, indices))
    else:
        base, gradient = jax.value_and_grad(function)(parameter_array)
    requested = jnp.asarray(
        tuple(name in request.second_order_names for name in request.parameter_names),
        dtype=jnp.bool_,
    )
    finite = (
        jnp.isfinite(base)
        & jnp.all(jnp.isfinite(gradient))
        & jnp.all(jnp.isfinite(jnp.where(requested, diagonal, 0.0)))
    )
    gradient = eqx.error_if(
        gradient, ~finite, "AAD Greek evaluation produced non-finite derivatives."
    )
    evidence = GreekEvidence(
        finite, base, None, None, None, evidence_binding, "aad", valuation_id
    )
    return GreekResult(gradient, diagonal, request, evidence)


def evaluate_implicit_greeks(
    state_jacobian: ArrayLike,
    residual_parameter_jacobian: ArrayLike,
    value_state_gradient: ArrayLike,
    direct_parameter_gradient: ArrayLike,
    request: GreekRequest,
    /,
    *,
    valuation_id: str,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> GreekResult:
    """Apply the implicit-function theorem to a converged calibration/root state."""

    if not isinstance(request, GreekRequest):
        raise TypeError("request must be GreekRequest.")
    if request.second_order_names:
        raise ValueError(
            "evaluate_implicit_greeks supports first-order sensitivities only; "
            "second_order_names must be empty."
        )
    jacobian = jnp.asarray(state_jacobian, dtype=jnp.float64)
    residual_parameter = jnp.asarray(residual_parameter_jacobian, dtype=jnp.float64)
    value_state = jnp.asarray(value_state_gradient, dtype=jnp.float64)
    direct = jnp.asarray(direct_parameter_gradient, dtype=jnp.float64)
    if jacobian.ndim != 2 or jacobian.shape[0] != jacobian.shape[1]:
        raise ValueError("state_jacobian must be square.")
    state_count = jacobian.shape[0]
    if (
        residual_parameter.shape != (state_count, request.parameter_count)
        or value_state.shape != (state_count,)
        or direct.shape != (request.parameter_count,)
    ):
        raise ValueError("implicit Greek derivative blocks have incompatible shapes.")
    factorization = factorize(DenseLinearOperator(jacobian), FactorizationPolicy("svd"))
    rank = factorization.rank()
    singular_values = factorization.singular_values()
    nonsingular = rank == state_count
    response = solve(LinearSystem(DenseLinearOperator(jacobian)), -residual_parameter)
    first = direct + value_state @ response.value
    residual = jacobian @ response.value + residual_parameter
    residual_norm = jnp.sqrt(jnp.sum(residual**2))
    min_sv = singular_values[-1]
    safe_min_sv = jnp.where(min_sv > 0.0, min_sv, 1.0)
    condition = jnp.where(min_sv > 0.0, singular_values[0] / safe_min_sv, jnp.inf)
    finite = (
        nonsingular
        & jnp.all(response.successful)
        & jnp.all(jnp.isfinite(first))
        & jnp.isfinite(condition)
    )
    first = eqx.error_if(
        first, ~finite, "implicit Greek system is singular or non-finite."
    )
    second = jnp.full_like(first, jnp.nan)
    evidence = GreekEvidence(
        finite,
        jnp.asarray(jnp.nan),
        residual_norm,
        condition,
        None,
        evidence_binding,
        "implicit",
        valuation_id,
    )
    return GreekResult(first, second, request, evidence)


def evaluate_bump_greeks(
    base_value: ArrayLike,
    upward_values: ArrayLike,
    downward_values: ArrayLike,
    request: GreekRequest,
    /,
    *,
    valuation_id: str,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> GreekResult:
    """Central first/second differences from explicitly replayable bumped values."""

    if not isinstance(request, GreekRequest) or request.bump_sizes is None:
        raise ValueError("bump Greeks require GreekRequest.bump_sizes.")
    base = jnp.asarray(base_value, dtype=jnp.float64)
    upward = jnp.asarray(upward_values, dtype=jnp.float64)
    downward = jnp.asarray(downward_values, dtype=jnp.float64)
    if (
        base.shape != ()
        or upward.shape != (request.parameter_count,)
        or downward.shape != upward.shape
    ):
        raise ValueError(
            "base/upward/downward valuation shapes are incompatible with the request."
        )
    first = (upward - downward) / (2.0 * request.bump_sizes)
    raw_second = (upward - 2.0 * base + downward) / request.bump_sizes**2
    requested = jnp.asarray(
        tuple(name in request.second_order_names for name in request.parameter_names)
    )
    second = jnp.where(requested, raw_second, jnp.nan)
    asymmetry = jnp.abs((upward - base) - (base - downward))
    finite = (
        jnp.isfinite(base)
        & jnp.all(jnp.isfinite(first))
        & jnp.all(jnp.isfinite(jnp.where(requested, second, 0.0)))
    )
    first = eqx.error_if(
        first, ~finite, "bump Greek inputs or derivatives are non-finite."
    )
    evidence = GreekEvidence(
        finite,
        base,
        None,
        None,
        asymmetry,
        evidence_binding,
        "central-bump",
        valuation_id,
    )
    return GreekResult(first, second, request, evidence)


def _unique_names(values: Sequence[str], owner: str, /) -> tuple[str, ...]:
    resolved = tuple(canonical_identifier(str(item), owner) for item in values)
    if not resolved:
        raise ValueError(f"{owner} must be non-empty.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{owner} must contain unique identifiers.")
    return resolved


@final
class PortfolioBookValuation(StrictModule):
    """Fixed-capacity portfolio book mapping risk factors to position values."""

    evaluator: StrictModule
    position_ids: tuple[str, ...] = eqx.field(static=True)
    factor_names: tuple[str, ...] = eqx.field(static=True)
    pricing_law: PricingLaw = eqx.field(static=True)
    book_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        evaluator: StrictModule,
        position_ids: Sequence[str],
        factor_names: Sequence[str],
        pricing_law: PricingLaw,
        /,
        *,
        book_id: str,
    ) -> None:
        if not callable(evaluator):
            raise TypeError("evaluator must be a callable StrictModule.")
        self.evaluator = evaluator
        self.position_ids = _unique_names(position_ids, "position_ids")
        self.factor_names = _unique_names(factor_names, "factor_names")
        self.pricing_law = pricing_law
        self.book_id = canonical_identifier(book_id, "book_id")

    @property
    def position_count(self) -> int:
        return len(self.position_ids)

    @property
    def factor_count(self) -> int:
        return len(self.factor_names)


@final
class BookGreekPlan(StrictModule):
    """Compiled JAXPR-colored sparse Jacobian and optional Cross-Greek Hessian plan."""

    book: PortfolioBookValuation
    jacobian_plan: SparseDerivativePlan
    hessian_plan: SparseDerivativePlan | None
    jacobian_colors: int = eqx.field(static=True)
    hessian_colors: int | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


@final
class BookGreekEvidence(StrictModule):
    """Sparsity, chromatic-number, finiteness, and probe-verification evidence."""

    jacobian_colors: int = eqx.field(static=True)
    hessian_colors: int | None = eqx.field(static=True)
    jacobian_nnz: int = eqx.field(static=True)
    hessian_nnz: int | None = eqx.field(static=True)
    jacobian_verified: Array | None
    hessian_verified: Array | None
    finite: Array
    pricing_law_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


@final
class SparseBookGreekResult(StrictModule):
    """Sparse position Jacobian, book gradient, and sparse Cross-Greek Hessian."""

    position_values: Array
    portfolio_value: Array
    position_jacobian: SparseCoordinateOperator
    portfolio_gradient: Array
    portfolio_hessian: SparseCoordinateOperator | None
    jacobian_verification: SparseDerivativeVerification | None
    hessian_verification: SparseDerivativeVerification | None
    evidence: BookGreekEvidence


@checked
def prepare_sparse_book_greeks(
    book: PortfolioBookValuation,
    reference_factors: ArrayLike,
    /,
    *,
    include_hessian: bool = True,
) -> BookGreekPlan:
    """Discover exact book-to-factor sparsity via JAXPR tracing and graph coloring."""

    factors = jnp.asarray(reference_factors, dtype=jnp.float64)
    if factors.shape != (book.factor_count,):
        raise ValueError(
            f"reference_factors must have shape ({book.factor_count},); got {factors.shape}."
        )
    evaluator = book.evaluator
    if not callable(evaluator):
        raise TypeError("book.evaluator must be callable.")
    sample_values = jnp.asarray(evaluator(factors), dtype=jnp.float64)
    if sample_values.shape != (book.position_count,):
        raise ValueError(
            f"book.evaluator must return shape ({book.position_count},); got {sample_values.shape}."
        )
    source = ArraySpace((book.factor_count,), dtype=jnp.float64)
    target = ArraySpace((book.position_count,), dtype=jnp.float64)

    def book_positions(x: Array, _args: Any) -> Array:
        return jnp.asarray(evaluator(x), dtype=jnp.float64)

    def book_total(x: Array, _args: Any) -> Array:
        return jnp.sum(jnp.asarray(evaluator(x), dtype=jnp.float64))

    jacobian_plan = compile_sparse_jacobian(
        book_positions,
        factors,
        source=source,
        target=target,
        plan_id=f"{book.book_id}:jacobian",
    )
    hessian_plan = (
        compile_sparse_hessian(
            book_total,
            factors,
            space=source,
            plan_id=f"{book.book_id}:hessian",
        )
        if include_hessian
        else None
    )
    jac_colors = jacobian_plan.coloring.num_colors
    hess_colors = None if hessian_plan is None else hessian_plan.coloring.num_colors
    plan_id = canonical_fingerprint(
        {
            "kind": "sparse-book-greek-plan",
            "book_id": book.book_id,
            "pricing_law_id": book.pricing_law.law_id,
            "positions": book.position_ids,
            "factors": book.factor_names,
            "include_hessian": bool(include_hessian),
            "jacobian_colors": jac_colors,
            "hessian_colors": hess_colors,
        }
    )
    return BookGreekPlan(
        book=book,
        jacobian_plan=jacobian_plan,
        hessian_plan=hessian_plan,
        jacobian_colors=jac_colors,
        hessian_colors=hess_colors,
        plan_id=plan_id,
    )


@checked
def evaluate_sparse_book_greeks(
    plan: BookGreekPlan,
    risk_factors: ArrayLike,
    /,
    *,
    verify_key: PRNGKey | None = None,
    num_verify_probes: int = 3,
) -> SparseBookGreekResult:
    """Evaluate sparse position Jacobians and Cross-Greek Hessians in O(colors) passes."""

    factors = jnp.asarray(risk_factors, dtype=jnp.float64)
    if factors.shape != (plan.book.factor_count,):
        raise ValueError(
            f"risk_factors must have shape ({plan.book.factor_count},); got {factors.shape}."
        )
    evaluator = plan.book.evaluator
    if not callable(evaluator):
        raise TypeError("plan.book.evaluator must be callable.")
    position_values = jnp.asarray(evaluator(factors), dtype=jnp.float64)
    portfolio_value = jnp.sum(position_values)
    prepared_jac = prepare_sparse_linearization(plan.jacobian_plan, factors)
    jac_op = prepared_jac.operator
    ones = jnp.ones((plan.book.position_count,), dtype=jnp.float64)
    portfolio_gradient = jnp.asarray(jac_op.transpose_mv(ones), dtype=jnp.float64)

    hess_op: SparseCoordinateOperator | None = None
    hess_nnz: int | None = None
    if plan.hessian_plan is not None:
        prepared_hess = prepare_sparse_linearization(plan.hessian_plan, factors)
        hess_op = prepared_hess.operator
        hess_nnz = plan.hessian_plan.coloring.pattern.nnz

    jac_ver: SparseDerivativeVerification | None = None
    hess_ver: SparseDerivativeVerification | None = None
    if verify_key is not None:
        jac_key, hess_key = jax.random.split(verify_key)
        jac_ver = verify_sparse_derivative(
            plan.jacobian_plan, factors, key=jac_key, num_probes=num_verify_probes
        )
        if plan.hessian_plan is not None:
            hess_ver = verify_sparse_derivative(
                plan.hessian_plan, factors, key=hess_key, num_probes=num_verify_probes
            )

    finite = (
        jnp.all(jnp.isfinite(position_values))
        & jnp.isfinite(portfolio_value)
        & jnp.all(jnp.isfinite(portfolio_gradient))
        & jnp.all(jnp.isfinite(jac_op.sparse_storage().values))
    )
    if hess_op is not None:
        finite = finite & jnp.all(jnp.isfinite(hess_op.sparse_storage().values))
    portfolio_gradient = eqx.error_if(
        portfolio_gradient,
        ~finite,
        "Sparse book Greek evaluation produced non-finite derivatives.",
    )
    evidence = BookGreekEvidence(
        jacobian_colors=plan.jacobian_colors,
        hessian_colors=plan.hessian_colors,
        jacobian_nnz=plan.jacobian_plan.coloring.pattern.nnz,
        hessian_nnz=hess_nnz,
        jacobian_verified=None if jac_ver is None else jac_ver.passed,
        hessian_verified=None if hess_ver is None else hess_ver.passed,
        finite=finite,
        pricing_law_id=plan.book.pricing_law.law_id,
        plan_id=plan.plan_id,
    )
    return SparseBookGreekResult(
        position_values=position_values,
        portfolio_value=portfolio_value,
        position_jacobian=jac_op,
        portfolio_gradient=portfolio_gradient,
        portfolio_hessian=hess_op,
        jacobian_verification=jac_ver,
        hessian_verification=hess_ver,
        evidence=evidence,
    )


def brownian_bridge_barrier_survival_probabilities(
    paths: ArrayLike,
    barrier: ArrayLike,
    volatility: ArrayLike,
    dt: ArrayLike,
    /,
    *,
    side: BarrierSide = "up",
) -> Array:
    """Exact step-wise Brownian-bridge survival probability for smooth barrier Greeks."""

    resolved_side = parse(side, BarrierSide, "side")
    spots = jnp.asarray(paths, dtype=jnp.float64)
    level = jnp.asarray(barrier, dtype=jnp.float64)
    vol = jnp.asarray(volatility, dtype=jnp.float64)
    step_dt = jnp.asarray(dt, dtype=jnp.float64)
    if spots.ndim != 2 or spots.shape[1] < 2:
        raise ValueError("paths must have shape (num_paths, num_times >= 2).")
    invalid = (
        jnp.any(~jnp.isfinite(spots))
        | jnp.any(spots <= 0.0)
        | jnp.any(~jnp.isfinite(level))
        | jnp.any(level <= 0.0)
        | jnp.any(~jnp.isfinite(vol))
        | jnp.any(vol <= 0.0)
        | jnp.any(~jnp.isfinite(step_dt))
        | jnp.any(step_dt <= 0.0)
    )
    spots = eqx.error_if(
        spots,
        invalid,
        "Brownian-bridge barrier survival requires finite strictly positive paths, barrier, volatility, and dt.",
    )
    s_left = spots[:, :-1]
    s_right = spots[:, 1:]
    if resolved_side == "up":
        alive_nodes = jnp.all(spots < level, axis=1)
        log_left = jnp.maximum(jnp.log(level / s_left), 0.0)
        log_right = jnp.maximum(jnp.log(level / s_right), 0.0)
    else:
        alive_nodes = jnp.all(spots > level, axis=1)
        log_left = jnp.maximum(jnp.log(s_left / level), 0.0)
        log_right = jnp.maximum(jnp.log(s_right / level), 0.0)
    denom = jnp.maximum(vol * vol * step_dt, 1.0e-30)
    hit_prob = jnp.exp(-2.0 * log_left * log_right / denom)
    step_survival = jnp.clip(1.0 - hit_prob, 0.0, 1.0)
    path_survival = jnp.prod(step_survival, axis=1)
    return jnp.where(alive_nodes, path_survival, 0.0)


@final
class HybridMCGreekResult(StrictModule):
    """Monte Carlo value, gradient, and variance evidence across smooth/discontinuous routes."""

    value: Array
    gradient: Array
    standard_error: Array
    gradient_standard_error: Array
    mode: HybridGreekMode = eqx.field(static=True)
    sample_count: int = eqx.field(static=True)
    pricing_law_id: str = eqx.field(static=True)
    finite: Array
    sensitivity_result: SensitivityGradientResult | None


def evaluate_hybrid_mc_greeks(
    mode: HybridGreekMode,
    parameters: ArrayLike,
    noise: ArrayLike,
    pricing_law: PricingLaw,
    /,
    *,
    payoff_fn: Callable[[Array, Array], Array] | None = None,
    score_fn: Callable[[Array, Array], Array] | None = None,
    barrier_path_fn: Callable[[Array, Array], tuple[Array, Array]] | None = None,
    barrier: ArrayLike | None = None,
    volatility_index: int | None = None,
    dt: ArrayLike | None = None,
    barrier_side: BarrierSide = "up",
    knock_in: bool = False,
    noise_id: str = "mc-noise",
) -> HybridMCGreekResult:
    """Compute Monte Carlo Greeks cleanly across smooth and discontinuous payoffs."""

    resolved_mode = parse(mode, HybridGreekMode, "mode")
    if not isinstance(pricing_law, PricingLaw):
        raise TypeError("pricing_law must be a PricingLaw.")
    params = jnp.asarray(parameters, dtype=jnp.float64)
    draws = jnp.asarray(noise, dtype=jnp.float64)
    if params.ndim != 1 or params.size == 0:
        raise ValueError("parameters must be a non-empty 1D vector.")
    if draws.ndim < 1 or draws.shape[0] < 2:
        raise ValueError(
            "noise must contain at least two Monte Carlo paths along axis 0."
        )
    sample_count = draws.shape[0]
    sqrt_count = jnp.sqrt(jnp.asarray(sample_count, dtype=jnp.float64))

    match resolved_mode:
        case "pathwise":
            if payoff_fn is None:
                raise ValueError("pathwise mode requires payoff_fn(params, draws).")
            if not noise_id:
                raise ValueError("noise_id must be non-empty.")

            def single_path_payoff(p: Array, z: Array) -> Array:
                return jnp.asarray(payoff_fn(p, z[None, ...]), dtype=jnp.float64).reshape(
                    ()
                )

            path_vals, per_path_grad = jax.vmap(
                jax.value_and_grad(single_path_payoff), in_axes=(None, 0)
            )(params, draws)
            value = jnp.mean(path_vals)
            grad = jnp.mean(per_path_grad, axis=0)
            se = jnp.std(path_vals, ddof=1) / sqrt_count
            grad_se = jnp.std(per_path_grad, axis=0, ddof=1) / sqrt_count
            sens_finite = (
                jnp.all(jnp.isfinite(params))
                & jnp.all(jnp.isfinite(draws))
                & jnp.all(jnp.isfinite(path_vals))
                & jnp.all(jnp.isfinite(grad))
                & jnp.all(jnp.isfinite(grad_se))
            )
            sens_out: SensitivityGradientResult | None = SensitivityGradientResult(
                grad,
                grad_se,
                valid=sens_finite,
                status=jnp.where(sens_finite, SENSITIVITY_SUCCESS, SENSITIVITY_NONFINITE),
                estimator_id="fixed_noise_pathwise",
                method_id="jax_vmap_value_and_grad_fixed_noise",
                noise_id=noise_id,
                resampling_id=None,
                approximation="exact_autodiff_for_fixed_realization",
                num_samples=sample_count,
            )
        case "likelihood_ratio":
            if payoff_fn is None or score_fn is None:
                raise ValueError(
                    "likelihood_ratio mode requires both payoff_fn and score_fn."
                )
            path_vals = jnp.asarray(payoff_fn(params, draws), dtype=jnp.float64)
            scores = jnp.asarray(score_fn(params, draws), dtype=jnp.float64)
            sens = likelihood_ratio_gradient(
                path_vals, scores, baseline="mean", noise_id=noise_id
            )
            centered = path_vals - jnp.mean(path_vals)
            per_path_grad = centered[:, None] * scores
            value = jnp.mean(path_vals)
            grad = jnp.asarray(sens.gradient, dtype=jnp.float64)
            se = jnp.std(path_vals, ddof=1) / sqrt_count
            grad_se = jnp.std(per_path_grad, axis=0, ddof=1) / sqrt_count
            sens_out = sens
        case "brownian_bridge_barrier":
            if (
                barrier_path_fn is None
                or barrier is None
                or volatility_index is None
                or dt is None
            ):
                raise ValueError(
                    "brownian_bridge_barrier mode requires barrier_path_fn, barrier, volatility_index, and dt."
                )
            if isinstance(volatility_index, bool) or not isinstance(
                volatility_index, int
            ):
                raise TypeError(
                    f"volatility_index must be an integer; got {type(volatility_index).__name__}."
                )
            if not (0 <= volatility_index < params.size):
                raise ValueError(
                    f"volatility_index must lie in [0, {params.size}); got {volatility_index!r}."
                )
            barrier_arr = jnp.asarray(barrier, dtype=jnp.float64)
            dt_arr = jnp.asarray(dt, dtype=jnp.float64)

            def per_path_expected(p: Array, z: Array) -> Array:
                path, terminal_payoff = barrier_path_fn(p, z)
                surv = brownian_bridge_barrier_survival_probabilities(
                    path[None, :],
                    barrier_arr,
                    p[volatility_index],
                    dt_arr,
                    side=barrier_side,
                )[0]
                weight = (1.0 - surv) if knock_in else surv
                return weight * terminal_payoff

            vals, per_path_grad = jax.vmap(
                jax.value_and_grad(per_path_expected), in_axes=(None, 0)
            )(params, draws)
            value = jnp.mean(vals)
            grad = jnp.mean(per_path_grad, axis=0)
            se = jnp.std(vals, ddof=1) / sqrt_count
            grad_se = jnp.std(per_path_grad, axis=0, ddof=1) / sqrt_count
            sens_out = None
        case _:
            assert_never(resolved_mode)

    finite = (
        jnp.isfinite(value)
        & jnp.all(jnp.isfinite(grad))
        & jnp.isfinite(se)
        & jnp.all(jnp.isfinite(grad_se))
    )
    grad = eqx.error_if(
        grad, ~finite, "Hybrid MC Greek evaluation produced non-finite values."
    )
    return HybridMCGreekResult(
        value=value,
        gradient=grad,
        standard_error=se,
        gradient_standard_error=grad_se,
        mode=resolved_mode,
        sample_count=sample_count,
        pricing_law_id=pricing_law.law_id,
        finite=finite,
        sensitivity_result=sens_out,
    )


__all__ = [
    "BarrierSide",
    "BookGreekEvidence",
    "BookGreekPlan",
    "GreekEvidence",
    "GreekMethod",
    "GreekRequest",
    "GreekResult",
    "HybridGreekMode",
    "HybridMCGreekResult",
    "PortfolioBookValuation",
    "SparseBookGreekResult",
    "brownian_bridge_barrier_survival_probabilities",
    "evaluate_aad_greeks",
    "evaluate_bump_greeks",
    "evaluate_hybrid_mc_greeks",
    "evaluate_implicit_greeks",
    "evaluate_sparse_book_greeks",
    "prepare_sparse_book_greeks",
]
