#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite
from typing import final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ...algebraic import SparsePolynomialSystem
from ...backends.clarabel import clarabel_availability
from ...optim import (
    ClarabelInteriorPoint,
    ConicProgram,
    ConvexSolvePolicy,
    ConvexTermination,
    NativeHomogeneousConic,
    PositiveSemidefiniteCone,
    ProductCone,
    solve_conic_program,
    ZeroCone,
)
from ...optim.polynomial import (
    audit_polynomial_relaxation,
    plan_polynomial_relaxation,
    PolynomialAuditTolerance,
    PolynomialDualBoundEvidence,
    PolynomialFlatnessEvidence,
    PolynomialOptimizationProblem,
    PolynomialOptimizationResult,
    PolynomialRelaxationResources,
    PolynomialRelaxationTemplate,
    prepare_polynomial_relaxation,
    PreparedPolynomialRelaxation,
)
from ...typing import checked
from ..core import FinanceEvidenceBinding, PricingLaw


type ArbitrageQuoteStatus = Literal[
    "no_quote",
    "within_bounds",
    "below_lower_bound",
    "above_upper_bound",
    "unverified",
]


def _validate_real_finite_polynomial(
    system: SparsePolynomialSystem, name: str, /
) -> None:
    if not isinstance(system, SparsePolynomialSystem):
        raise TypeError(f"{name} must be a SparsePolynomialSystem.")
    if jnp.issubdtype(system.coefficients.dtype, jnp.complexfloating):
        raise TypeError(f"{name} coefficients must be real-valued.")
    if bool(jnp.any(~jnp.isfinite(system.coefficients))):
        raise ValueError(f"{name} coefficients must be finite.")


def _system_max_degree(system: SparsePolynomialSystem | None, /) -> int:
    if system is None or system.support.term_count == 0:
        return 0
    exponents = np.asarray(system.support.exponents, dtype=np.int64)
    return int(np.max(np.sum(exponents, axis=1)))


def _validate_support_bound(
    value: ArrayLike | None,
    variable_count: int,
    name: str,
    /,
    *,
    is_lower: bool,
) -> Array | None:
    if value is None:
        return None
    arr = jnp.asarray(value, dtype=jnp.float64)
    if arr.shape != (variable_count,):
        raise ValueError(f"{name} must have shape ({variable_count},); got {arr.shape}.")
    if bool(jnp.any(jnp.isnan(arr))):
        raise ValueError(f"{name} cannot contain NaN.")
    if is_lower and bool(jnp.any(jnp.isposinf(arr))):
        raise ValueError("support_lower cannot contain +inf.")
    if not is_lower and bool(jnp.any(jnp.isneginf(arr))):
        raise ValueError("support_upper cannot contain -inf.")
    return arr


def _complete_evidence(binding: FinanceEvidenceBinding, /) -> bool:
    return bool(
        binding.data_evidence_ids
        and binding.model_evidence_ids
        and binding.numerical_evidence_ids
        and binding.use_evidence_ids
    )


def _validate_moment_constraints(
    moment_polynomials: SparsePolynomialSystem | None,
    moment_values: ArrayLike | None,
    labels: tuple[str, ...],
    /,
) -> Array:
    if moment_polynomials is None:
        if moment_values is not None:
            raw_values = jnp.asarray(moment_values, dtype=jnp.float64)
            if raw_values.shape != (0,):
                raise ValueError(
                    "moment_values cannot be nonempty without moment_polynomials."
                )
        return jnp.empty((0,), dtype=jnp.float64)
    _validate_real_finite_polynomial(moment_polynomials, "moment_polynomials")
    if tuple(moment_polynomials.support.variable_labels) != labels:
        raise ValueError("moment_polynomials must use the payoff's ordered asset labels.")
    if moment_values is None:
        raise ValueError("moment_values is required when moment_polynomials is provided.")
    values = jnp.asarray(moment_values, dtype=jnp.float64)
    expected = (moment_polynomials.support.equation_count,)
    if values.shape != expected:
        raise ValueError(f"moment_values must have shape {expected}; got {values.shape}.")
    if bool(jnp.any(~jnp.isfinite(values))):
        raise ValueError("moment_values must contain only finite numbers.")
    return values


def _box_support_degree(
    lower: Array | None, upper: Array | None, variables: int, /
) -> int:
    if lower is None and upper is None:
        return 0
    lo_host = (
        np.full((variables,), -np.inf, dtype=np.float64)
        if lower is None
        else np.asarray(lower, dtype=np.float64)
    )
    hi_host = (
        np.full((variables,), np.inf, dtype=np.float64)
        if upper is None
        else np.asarray(upper, dtype=np.float64)
    )
    if np.any(np.isfinite(lo_host) & np.isfinite(hi_host)):
        return 2
    if np.any(np.isfinite(lo_host) | np.isfinite(hi_host)):
        return 1
    return 0


@final
class MomentArbitrageProblem(StrictModule):
    """Multi-asset polynomial payoff bound problem under observed Q-moments and support."""

    payoff: SparsePolynomialSystem
    moment_polynomials: SparsePolynomialSystem | None
    moment_values: Array
    support_lower: Array | None
    support_upper: Array | None
    support_equalities: SparsePolynomialSystem | None
    support_inequalities: SparsePolynomialSystem | None
    pricing_law: PricingLaw
    relaxation_order: int = eqx.field(static=True)
    asset_ids: tuple[str, ...] = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        payoff: SparsePolynomialSystem,
        pricing_law: PricingLaw,
        /,
        *,
        moment_polynomials: SparsePolynomialSystem | None = None,
        moment_values: ArrayLike | None = None,
        support_lower: ArrayLike | None = None,
        support_upper: ArrayLike | None = None,
        support_equalities: SparsePolynomialSystem | None = None,
        support_inequalities: SparsePolynomialSystem | None = None,
        relaxation_order: int = 1,
    ) -> None:
        _validate_real_finite_polynomial(payoff, "payoff")
        if payoff.support.equation_count != 1:
            raise ValueError(
                "payoff must contain exactly one scalar polynomial equation."
            )
        labels = tuple(payoff.support.variable_labels)
        variables = len(labels)
        values_ = _validate_moment_constraints(moment_polynomials, moment_values, labels)

        for name, system in (
            ("support_equalities", support_equalities),
            ("support_inequalities", support_inequalities),
        ):
            if system is not None:
                _validate_real_finite_polynomial(system, name)
                if tuple(system.support.variable_labels) != labels:
                    raise ValueError(
                        f"{name} must use the payoff's ordered asset labels."
                    )

        lower_ = _validate_support_bound(
            support_lower, variables, "support_lower", is_lower=True
        )
        upper_ = _validate_support_bound(
            support_upper, variables, "support_upper", is_lower=False
        )
        if lower_ is not None and upper_ is not None:
            both_finite = jnp.isfinite(lower_) & jnp.isfinite(upper_)
            if bool(jnp.any(both_finite & (lower_ >= upper_))):
                raise ValueError(
                    "Finite support_lower entries must be strictly less than support_upper."
                )

        if isinstance(relaxation_order, bool) or not isinstance(relaxation_order, int):
            raise TypeError("relaxation_order must be a positive integer.")
        if relaxation_order < 1:
            raise ValueError("relaxation_order must be at least 1.")

        max_degree = max(
            _system_max_degree(payoff),
            _system_max_degree(moment_polynomials),
            _system_max_degree(support_equalities),
            _system_max_degree(support_inequalities),
            _box_support_degree(lower_, upper_, variables),
        )
        required_order = max(1, (max_degree + 1) // 2)
        if relaxation_order < required_order:
            raise ValueError(
                f"relaxation_order={relaxation_order} is below the required order "
                f"{required_order} for polynomial degree {max_degree}."
            )

        self.payoff = payoff
        self.moment_polynomials = moment_polynomials
        self.moment_values = values_
        self.support_lower = lower_
        self.support_upper = upper_
        self.support_equalities = support_equalities
        self.support_inequalities = support_inequalities
        self.pricing_law = pricing_law
        self.relaxation_order = relaxation_order
        self.asset_ids = labels
        self.problem_id = canonical_fingerprint(
            {
                "kind": "moment-arbitrage-problem",
                "payoff": payoff.system_id,
                "moments": None
                if moment_polynomials is None
                else moment_polynomials.system_id,
                "moment_values": array_tree_fingerprint(values_),
                "support_lower": None
                if lower_ is None
                else array_tree_fingerprint(lower_),
                "support_upper": None
                if upper_ is None
                else array_tree_fingerprint(upper_),
                "support_equalities": None
                if support_equalities is None
                else support_equalities.system_id,
                "support_inequalities": None
                if support_inequalities is None
                else support_inequalities.system_id,
                "law_id": pricing_law.law_id,
                "numeraire_id": pricing_law.numeraire_id,
                "relaxation_order": relaxation_order,
            }
        )

    @property
    def num_assets(self) -> int:
        return len(self.asset_ids)

    @property
    def num_moments(self) -> int:
        return self.moment_values.shape[0]


@final
class SemiStaticSOSWitness(StrictModule):
    """SOS dual sub-/super-hedging portfolio and optional market-quote audit."""

    lower_bound: Array
    upper_bound: Array
    lower_cash_weight: Array
    lower_moment_weights: Array
    lower_moment_gram: Array
    upper_cash_weight: Array
    upper_moment_weights: Array
    upper_moment_gram: Array
    market_quote: Array | None
    violation_magnitude: Array
    arbitrage_detected: Array
    active_payoff_position: Array
    active_cash_weight: Array
    active_moment_weights: Array
    quote_status: ArbitrageQuoteStatus = eqx.field(static=True)
    law_id: str = eqx.field(static=True)
    numeraire_id: str = eqx.field(static=True)
    valid: Array


@final
class SOSArbitrageBoundResult(StrictModule):
    """Candidate-only Lasserre moment-SOS multi-asset model-free bound result."""

    problem: MomentArbitrageProblem
    lower_bound: Array
    upper_bound: Array
    lower_moments: Array
    upper_moments: Array
    lower_relaxation: PolynomialOptimizationResult
    upper_relaxation: PolynomialOptimizationResult
    lower_dual: PolynomialDualBoundEvidence
    upper_dual: PolynomialDualBoundEvidence
    lower_flatness: PolynomialFlatnessEvidence
    upper_flatness: PolynomialFlatnessEvidence
    witness: SemiStaticSOSWitness
    evidence_binding: FinanceEvidenceBinding
    accepted: Array
    candidate_only: bool = eqx.field(static=True, default=True)


def _box_inequalities(
    problem: MomentArbitrageProblem, /
) -> SparsePolynomialSystem | None:
    if problem.support_lower is None and problem.support_upper is None:
        return None
    n = problem.num_assets
    lo = (
        np.full((n,), -np.inf, dtype=np.float64)
        if problem.support_lower is None
        else np.asarray(problem.support_lower, dtype=np.float64)
    )
    hi = (
        np.full((n,), np.inf, dtype=np.float64)
        if problem.support_upper is None
        else np.asarray(problem.support_upper, dtype=np.float64)
    )
    eq_labels: list[str] = []
    eq_indices: list[int] = []
    exponents: list[tuple[int, ...]] = []
    coefficients: list[float] = []
    eq_cursor = 0
    zero_exp = (0,) * n
    for axis in range(n):
        has_lo = bool(np.isfinite(lo[axis]))
        has_hi = bool(np.isfinite(hi[axis]))
        if not has_lo and not has_hi:
            continue
        unit_exp = tuple(1 if i == axis else 0 for i in range(n))
        sq_exp = tuple(2 if i == axis else 0 for i in range(n))
        if has_lo and has_hi:
            # Archimedean quadratic box: (x_i - l_i)(u_i - x_i) >= 0.
            low_val = float(lo[axis])
            high_val = float(hi[axis])
            eq_labels.append(f"box_archimedean_{axis}")
            eq_indices.extend((eq_cursor, eq_cursor, eq_cursor))
            exponents.extend((zero_exp, unit_exp, sq_exp))
            coefficients.extend((-low_val * high_val, low_val + high_val, -1.0))
            eq_cursor += 1
        elif has_lo:
            low_val = float(lo[axis])
            eq_labels.append(f"box_lower_{axis}")
            eq_indices.extend((eq_cursor, eq_cursor))
            exponents.extend((zero_exp, unit_exp))
            coefficients.extend((-low_val, 1.0))
            eq_cursor += 1
        else:
            high_val = float(hi[axis])
            eq_labels.append(f"box_upper_{axis}")
            eq_indices.extend((eq_cursor, eq_cursor))
            exponents.extend((zero_exp, unit_exp))
            coefficients.extend((high_val, -1.0))
            eq_cursor += 1
    if not eq_labels:
        return None
    return SparsePolynomialSystem.from_coo(
        problem.asset_ids,
        tuple(eq_labels),
        np.asarray(eq_indices, dtype=np.int32),
        np.asarray(exponents, dtype=np.int32),
        jnp.asarray(coefficients, dtype=jnp.float64),
    )


def _merge_polynomial_systems(
    systems: tuple[SparsePolynomialSystem | None, ...], /
) -> SparsePolynomialSystem | None:
    active = tuple(system for system in systems if system is not None)
    if not active:
        return None
    if len(active) == 1:
        return active[0]
    labels = active[0].support.variable_labels
    eq_labels: list[str] = []
    eq_indices: list[np.ndarray] = []
    exponents: list[np.ndarray] = []
    coefficients: list[Array] = []
    offset = 0
    for block_idx, system in enumerate(active):
        for label in system.support.equation_labels:
            eq_labels.append(f"s{block_idx}_{label}")
        eq_indices.append(
            np.asarray(system.support.equation_indices, dtype=np.int32) + offset
        )
        exponents.append(np.asarray(system.support.exponents, dtype=np.int32))
        coefficients.append(system.coefficients.astype(jnp.float64))
        offset += system.support.equation_count
    return SparsePolynomialSystem.from_coo(
        labels,
        tuple(eq_labels),
        np.concatenate(eq_indices, axis=0),
        np.concatenate(exponents, axis=0),
        jnp.concatenate(tuple(coefficients), axis=0),
    )


def _moment_equality_matrix(
    prepared: PreparedPolynomialRelaxation,
    moment_polynomials: SparsePolynomialSystem,
    /,
) -> Array:
    basis = prepared.template.moment_basis.moments
    lookup = {
        exponent: position for position, exponent in enumerate(basis.exponent_tuples)
    }
    num_moments = moment_polynomials.support.equation_count
    eq_indices = np.asarray(moment_polynomials.support.equation_indices, dtype=np.int32)
    exponents = np.asarray(moment_polynomials.support.exponents, dtype=np.int32)
    coeffs = moment_polynomials.coefficients.astype(jnp.float64)
    matrix = jnp.zeros((num_moments, basis.size), dtype=jnp.float64)
    for eq in range(num_moments):
        selection = np.flatnonzero(eq_indices == eq)
        positions = tuple(
            lookup[tuple(int(v) for v in exponents[idx])] for idx in selection
        )
        pos_arr = jnp.asarray(positions, dtype=jnp.int32)
        matrix = matrix.at[eq, pos_arr].add(
            coeffs[jnp.asarray(selection, dtype=jnp.int32)]
        )
    return matrix


def _prepare_augmented_relaxation(
    problem: MomentArbitrageProblem,
    resources: PolynomialRelaxationResources | None,
    /,
) -> tuple[PreparedPolynomialRelaxation, slice]:
    payoff_f64 = problem.payoff.with_coefficients(
        problem.payoff.coefficients.astype(jnp.float64)
    )
    combined_ineq = _merge_polynomial_systems(
        (_box_inequalities(problem), problem.support_inequalities)
    )
    poly_problem = PolynomialOptimizationProblem(
        payoff_f64,
        equalities=problem.support_equalities,
        inequalities=combined_ineq,
    )
    plan = plan_polynomial_relaxation(
        poly_problem,
        problem.relaxation_order,
        resources=resources,
    )
    if not plan.ready:
        raise ValueError(
            f"Polynomial relaxation planning failed ({plan.status.name}): {plan.message}."
        )

    num_moments = 0 if problem.moment_polynomials is None else problem.num_moments
    augmented_rows = plan.estimate.conic_rows + num_moments
    augmented_entries = augmented_rows * plan.estimate.moment_count
    if augmented_rows > plan.resources.max_conic_rows:
        raise ValueError(
            f"Augmented conic row count {augmented_rows} exceeds "
            f"max_conic_rows={plan.resources.max_conic_rows}."
        )
    if augmented_entries > plan.resources.max_dense_entries:
        raise ValueError(
            f"Augmented dense constraint entries {augmented_entries} exceed "
            f"max_dense_entries={plan.resources.max_dense_entries}."
        )

    base = prepare_polynomial_relaxation(plan)
    z0 = base.template.zero_slice.stop
    if problem.moment_polynomials is None or num_moments == 0:
        return base, slice(z0, z0)

    moment_matrix = _moment_equality_matrix(base, problem.moment_polynomials)
    base_matrix = jnp.asarray(base.program.constraint_matrix, dtype=jnp.float64)
    base_rhs = jnp.asarray(base.program.constraint_rhs, dtype=jnp.float64)
    aug_matrix = jnp.concatenate(
        (base_matrix[:z0], moment_matrix, base_matrix[z0:]), axis=0
    )
    aug_rhs = jnp.concatenate(
        (base_rhs[:z0], problem.moment_values, base_rhs[z0:]), axis=0
    )
    base_cone = base.program.cone
    if not isinstance(base_cone, ProductCone):
        raise RuntimeError("Prepared polynomial relaxation must use a ProductCone.")
    cones = (ZeroCone(z0 + num_moments), *base_cone.cones[1:])
    program = ConicProgram(
        None,
        base.program.linear.astype(jnp.float64),
        aug_matrix,
        aug_rhs,
        ProductCone(cones),
        problem_id=f"finance-sos-lower:{problem.problem_id}",
        convexity_evidence="Lasserre moment-SOS SDP with observed linear moment equalities",
    )
    template = PolynomialRelaxationTemplate(
        base.template.plan,
        base.template.moment_basis,
        base.template.equality_multiplier_bases,
        base.template.localizing_bases,
        base.template.equality_row_slices,
        slice(0, z0 + num_moments),
        slice(
            base.template.moment_psd_slice.start + num_moments,
            base.template.moment_psd_slice.stop + num_moments,
        ),
        tuple(
            slice(sl.start + num_moments, sl.stop + num_moments)
            for sl in base.template.localizing_psd_slices
        ),
        canonical_fingerprint(
            {
                "kind": "finance-sos-template",
                "base": base.template.template_id,
                "num_moments": num_moments,
            }
        ),
    )
    prepared = PreparedPolynomialRelaxation(
        template,
        poly_problem,
        program,
        0,
        canonical_fingerprint(
            {
                "kind": "finance-sos-binding",
                "template": template.template_id,
                "problem": problem.problem_id,
                "direction": "lower",
            }
        ),
    )
    return prepared, slice(z0, z0 + num_moments)


def _negate_prepared_relaxation(
    problem: MomentArbitrageProblem,
    lower_prepared: PreparedPolynomialRelaxation,
    /,
) -> PreparedPolynomialRelaxation:
    """Reuse the assembled augmented SDP topology with negated objective for upper bound."""
    negated_objective = lower_prepared.problem.objective.with_coefficients(
        -lower_prepared.problem.objective.coefficients
    )
    upper_poly_problem = PolynomialOptimizationProblem(
        negated_objective,
        equalities=lower_prepared.problem.equalities,
        inequalities=lower_prepared.problem.inequalities,
    )
    upper_program = ConicProgram(
        None,
        -lower_prepared.program.linear,
        lower_prepared.program.constraint_matrix,
        lower_prepared.program.constraint_rhs,
        lower_prepared.program.cone,
        problem_id=f"finance-sos-upper:{problem.problem_id}",
        convexity_evidence=lower_prepared.program.convexity_evidence,
    )
    return PreparedPolynomialRelaxation(
        lower_prepared.template,
        upper_poly_problem,
        upper_program,
        0,
        canonical_fingerprint(
            {
                "kind": "finance-sos-binding",
                "template": lower_prepared.template.template_id,
                "problem": problem.problem_id,
                "direction": "upper",
            }
        ),
    )


def _default_conic_policy() -> ConvexSolvePolicy:
    if clarabel_availability().available:
        return ConvexSolvePolicy(
            ClarabelInteriorPoint(presolve=False),
            termination=ConvexTermination(
                absolute=1e-8,
                relative=1e-8,
                maximum_steps=200,
            ),
        )
    return ConvexSolvePolicy(
        NativeHomogeneousConic(),
        termination=ConvexTermination(
            absolute=1e-7,
            relative=1e-7,
            maximum_steps=500,
        ),
    )


def _extract_witness(
    problem: MomentArbitrageProblem,
    lower_prepared: PreparedPolynomialRelaxation,
    lower_result: PolynomialOptimizationResult,
    upper_result: PolynomialOptimizationResult,
    moment_slice: slice,
    market_quote: ArrayLike | None,
    quote_tolerance: float,
    /,
) -> SemiStaticSOSWitness:
    psd_slice = lower_prepared.template.moment_psd_slice
    psd_cone = PositiveSemidefiniteCone(lower_prepared.template.moment_basis.matrix_size)
    lower_dual = lower_result.dual.dual
    upper_dual = upper_result.dual.dual

    lower_bound = lower_result.lower_bound
    upper_bound = -upper_result.lower_bound
    lower_cash = -lower_dual[0]
    lower_weights = -lower_dual[moment_slice]
    lower_gram = psd_cone.unpack(lower_dual[psd_slice])
    upper_cash = upper_dual[0]
    upper_weights = upper_dual[moment_slice]
    upper_gram = psd_cone.unpack(upper_dual[psd_slice])

    bounds_valid = (
        lower_result.lower_bound_available
        & upper_result.lower_bound_available
        & lower_result.psd.accepted
        & upper_result.psd.accepted
        & jnp.isfinite(lower_bound)
        & jnp.isfinite(upper_bound)
        & (lower_bound <= upper_bound + quote_tolerance)
    )
    zero_scalar = jnp.asarray(0.0, dtype=jnp.float64)
    zero_weights = jnp.zeros((problem.num_moments,), dtype=jnp.float64)

    quote_arr: Array | None
    if market_quote is None:
        quote_arr = None
        quote_status: ArbitrageQuoteStatus = (
            "no_quote" if bool(bounds_valid) else "unverified"
        )
        violation = zero_scalar
        arbitrage_detected = jnp.asarray(False, dtype=jnp.bool_)
        active_pos = zero_scalar
        active_cash = zero_scalar
        active_weights = zero_weights
    else:
        quote_arr = jnp.asarray(market_quote, dtype=jnp.float64)
        if quote_arr.shape != () or bool(~jnp.isfinite(quote_arr)):
            raise ValueError("market_quote must be a finite scalar.")
        if not bool(bounds_valid):
            quote_status = "unverified"
            violation = jnp.asarray(jnp.nan, dtype=jnp.float64)
            arbitrage_detected = jnp.asarray(False, dtype=jnp.bool_)
            active_pos = zero_scalar
            active_cash = zero_scalar
            active_weights = zero_weights
        else:
            below = lower_bound - quote_arr
            above = quote_arr - upper_bound
            if bool(below > quote_tolerance):
                quote_status = "below_lower_bound"
                violation = below
                arbitrage_detected = jnp.asarray(True, dtype=jnp.bool_)
                active_pos = jnp.asarray(1.0, dtype=jnp.float64)
                active_cash = -lower_cash
                active_weights = -lower_weights
            elif bool(above > quote_tolerance):
                quote_status = "above_upper_bound"
                violation = above
                arbitrage_detected = jnp.asarray(True, dtype=jnp.bool_)
                active_pos = jnp.asarray(-1.0, dtype=jnp.float64)
                active_cash = upper_cash
                active_weights = upper_weights
            else:
                quote_status = "within_bounds"
                violation = zero_scalar
                arbitrage_detected = jnp.asarray(False, dtype=jnp.bool_)
                active_pos = zero_scalar
                active_cash = zero_scalar
                active_weights = zero_weights

    return SemiStaticSOSWitness(
        lower_bound,
        upper_bound,
        lower_cash,
        lower_weights,
        lower_gram,
        upper_cash,
        upper_weights,
        upper_gram,
        quote_arr,
        violation,
        arbitrage_detected,
        active_pos,
        active_cash,
        active_weights,
        quote_status,
        problem.pricing_law.law_id,
        problem.pricing_law.numeraire_id,
        bounds_valid,
    )


@checked
def solve_sos_model_free_bounds(
    problem: MomentArbitrageProblem,
    evidence_binding: FinanceEvidenceBinding,
    /,
    *,
    market_quote: ArrayLike | None = None,
    policy: ConvexSolvePolicy | None = None,
    resources: PolynomialRelaxationResources | None = None,
    audit_tolerance: PolynomialAuditTolerance | None = None,
    quote_tolerance: float = 1e-6,
) -> SOSArbitrageBoundResult:
    """Compute candidate-only Lasserre moment-SOS model-free upper and lower bounds."""
    if policy is not None and not isinstance(policy, ConvexSolvePolicy):
        raise TypeError("policy must be a ConvexSolvePolicy or None.")
    if resources is not None and not isinstance(resources, PolynomialRelaxationResources):
        raise TypeError("resources must be a PolynomialRelaxationResources or None.")
    if audit_tolerance is not None and not isinstance(
        audit_tolerance, PolynomialAuditTolerance
    ):
        raise TypeError("audit_tolerance must be a PolynomialAuditTolerance or None.")
    quote_tol = float(quote_tolerance)
    if not isfinite(quote_tol) or quote_tol < 0.0:
        raise ValueError("quote_tolerance must be finite and nonnegative.")

    solve_policy = _default_conic_policy() if policy is None else policy
    lower_prepared, moment_slice = _prepare_augmented_relaxation(problem, resources)
    upper_prepared = _negate_prepared_relaxation(problem, lower_prepared)

    lower_raw = solve_conic_program(lower_prepared.program, policy=solve_policy)
    upper_raw = solve_conic_program(upper_prepared.program, policy=solve_policy)
    lower_audit = audit_polynomial_relaxation(
        lower_prepared, lower_raw, tolerance=audit_tolerance
    )
    upper_audit = audit_polynomial_relaxation(
        upper_prepared, upper_raw, tolerance=audit_tolerance
    )

    witness = _extract_witness(
        problem,
        lower_prepared,
        lower_audit,
        upper_audit,
        moment_slice,
        market_quote,
        quote_tol,
    )
    accepted = witness.valid & jnp.asarray(
        _complete_evidence(evidence_binding), dtype=jnp.bool_
    )
    return SOSArbitrageBoundResult(
        problem,
        witness.lower_bound,
        witness.upper_bound,
        lower_audit.moments,
        upper_audit.moments,
        lower_audit,
        upper_audit,
        lower_audit.dual,
        upper_audit.dual,
        lower_audit.flatness,
        upper_audit.flatness,
        witness,
        evidence_binding,
        accepted,
        True,
    )


__all__ = [
    "ArbitrageQuoteStatus",
    "MomentArbitrageProblem",
    "SOSArbitrageBoundResult",
    "SemiStaticSOSWitness",
    "solve_sos_model_free_bounds",
]
