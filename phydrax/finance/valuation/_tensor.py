#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite, prod
from numbers import Integral
from typing import assert_never, cast, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._numerics._quadrature_rules import gauss_legendre_data
from ..._strict import StrictModule
from ...linalg import DenseLinearOperator, LinearSystem, solve
from ...tensor_train import (
    BoundaryKind,
    BoundaryPolicy,
    DigitOrdering,
    identity_operator,
    kronecker_operator,
    laplacian_operator,
    plan_als,
    plan_amen,
    prepare_tensor_train_solve,
    qtt_digitize,
    qtt_evaluate,
    qtt_quadrature,
    QuanticsLayout,
    refresh_tensor_train_solve,
    shift_operator,
    solve_tensor_train,
    tensor_train_cross,
    TensorCompletionPlan,
    TensorCompletionResult,
    TensorFunction,
    TensorizedGrid,
    TensorTrain,
    TensorTrainCompressionResult,
    TensorTrainOperator,
    TensorTrainSolveMethod,
    TensorTrainSolvePlan,
    tt_svd,
    TTCrossPlan,
    TTCrossResult,
    weighted_tensor_completion,
)
from ...typing import checked, parse
from ...uq._gaussian_factor import gaussian_factor_from_covariance
from ..core import FinanceEvidenceBinding, PricingLaw


type TensorApproximation = TensorTrainCompressionResult | TTCrossResult
type TensorRoute = Literal["tt", "qtt"]
type TensorPDEKind = Literal["black_scholes", "fokker_planck"]
type TensorTimeScheme = Literal["implicit_euler", "crank_nicolson"]
type TerminalProjectionMethod = Literal["tt_svd", "tt_cross", "qtt_svd"]


@final
class TensorValuationApplicability(StrictModule):
    """Immutable grid, rank, law, support and resource envelope."""

    pricing_law: PricingLaw
    grid: TensorizedGrid
    quantics_layout: QuanticsLayout | None
    contract_id: str = eqx.field(static=True)
    domain_id: str = eqx.field(static=True)
    support_id: str = eqx.field(static=True)
    training_independence_id: str = eqx.field(static=True)
    route: TensorRoute = eqx.field(static=True)
    max_ranks: tuple[int, ...] = eqx.field(static=True)
    validation_tolerance: float = eqx.field(static=True)
    reconstruction_tolerance: float = eqx.field(static=True)
    maximum_core_bytes: int = eqx.field(static=True)
    maximum_validation_points: int = eqx.field(static=True)

    @checked
    def __init__(
        self,
        pricing_law: PricingLaw,
        grid: TensorizedGrid,
        /,
        *,
        contract_id: str,
        domain_id: str,
        support_id: str,
        training_independence_id: str,
        route: TensorRoute,
        max_ranks: tuple[int, ...],
        validation_tolerance: float,
        reconstruction_tolerance: float,
        maximum_core_bytes: int,
        maximum_validation_points: int,
        quantics_layout: QuanticsLayout | None = None,
    ) -> None:
        route = parse(route, TensorRoute, "route")
        if route == "qtt":
            if quantics_layout is None:
                raise TypeError("QTT applicability requires a QuanticsLayout.")
            if quantics_layout.axis_sizes != grid.mode_sizes:
                raise ValueError("QTT layout axes must match the physical grid modes.")
            order = quantics_layout.digit_count
        else:
            if quantics_layout is not None:
                raise ValueError("A TT route must not carry a quantics layout.")
            order = len(grid.mode_sizes)
        identifiers = tuple(
            str(value)
            for value in (contract_id, domain_id, support_id, training_independence_id)
        )
        if any(not value for value in identifiers):
            raise ValueError("Tensor applicability identities must be nonempty.")
        ranks = tuple(max_ranks)
        if len(ranks) != max(order - 1, 0) or any(rank < 1 for rank in ranks):
            raise ValueError("max_ranks must provide one positive cap per tensor cut.")
        validation = float(validation_tolerance)
        reconstruction = float(reconstruction_tolerance)
        byte_budget = int(maximum_core_bytes)
        point_budget = int(maximum_validation_points)
        if (
            not isfinite(validation)
            or validation < 0.0
            or not isfinite(reconstruction)
            or reconstruction < 0.0
            or byte_budget < 1
            or point_budget < 1
        ):
            raise ValueError("Tensor tolerances/resource budgets are invalid.")
        self.pricing_law = pricing_law
        self.grid = grid
        self.quantics_layout = quantics_layout
        (
            self.contract_id,
            self.domain_id,
            self.support_id,
            self.training_independence_id,
        ) = identifiers
        self.route = route
        self.max_ranks = ranks
        self.validation_tolerance = validation
        self.reconstruction_tolerance = reconstruction
        self.maximum_core_bytes = byte_budget
        self.maximum_validation_points = point_budget


@final
class TensorSupportEvidence(StrictModule):
    """Typed grid-domain support audit."""

    maximum_support_violation: Array
    domain_id: str = eqx.field(static=True)
    support_id: str = eqx.field(static=True)
    factor_layout_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    valid: Array

    def __init__(
        self,
        maximum_support_violation: ArrayLike,
        /,
        *,
        domain_id: str,
        support_id: str,
        factor_layout_id: str,
        evidence_id: str,
        tolerance: float,
    ) -> None:
        violation = jnp.asarray(maximum_support_violation, dtype=jnp.float64)
        identifiers = tuple(
            str(value) for value in (domain_id, support_id, factor_layout_id, evidence_id)
        )
        tolerance_ = float(tolerance)
        if violation.shape != () or any(not value for value in identifiers):
            raise ValueError("Tensor support evidence is malformed.")
        if not isfinite(tolerance_) or tolerance_ < 0.0:
            raise ValueError("Support tolerance must be finite and nonnegative.")
        self.maximum_support_violation = violation
        self.domain_id, self.support_id, self.factor_layout_id, self.evidence_id = (
            identifiers
        )
        self.tolerance = tolerance_
        self.valid = jnp.isfinite(violation) & (violation <= tolerance_)


@final
class TensorCausalityEvidence(StrictModule):
    """Predictability audit for tensor coordinates carrying path/history state."""

    maximum_future_dependency: Array
    filtration_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    valid: Array

    def __init__(
        self,
        maximum_future_dependency: ArrayLike,
        /,
        *,
        filtration_id: str,
        evidence_id: str,
        tolerance: float,
    ) -> None:
        dependency = jnp.asarray(maximum_future_dependency, dtype=jnp.float64)
        filtration = str(filtration_id)
        identifier = str(evidence_id)
        tolerance_ = float(tolerance)
        if dependency.shape != () or not filtration or not identifier:
            raise ValueError("Tensor causality evidence is malformed.")
        if not isfinite(tolerance_) or tolerance_ < 0.0:
            raise ValueError("Causality tolerance must be finite and nonnegative.")
        self.maximum_future_dependency = dependency
        self.filtration_id = filtration
        self.evidence_id = identifier
        self.tolerance = tolerance_
        self.valid = jnp.isfinite(dependency) & (dependency <= tolerance_)


@final
class TensorRankEvidence(StrictModule):
    """Observed numerical ranks, declared caps and fail-closed saturation evidence."""

    observed_ranks: Array
    max_ranks: tuple[int, ...] = eqx.field(static=True)
    rank_saturated: Array
    ranks_within_caps: Array
    base_approximation_converged: Array
    reported_relative_error: Array
    reported_error_is_bound: bool = eqx.field(static=True)


@final
class TensorResourceEvidence(StrictModule):
    core_entries: int = eqx.field(static=True)
    core_bytes: int = eqx.field(static=True)
    dense_entries: int = eqx.field(static=True)
    maximum_core_bytes: int = eqx.field(static=True)
    within_budget: bool = eqx.field(static=True)


@final
class TensorIndependentValidation(StrictModule):
    """Explicit independent point reconstruction evidence."""

    indices: Array
    predictions: Array
    reference_values: Array
    root_mean_square_error: Array
    relative_error: Array
    maximum_absolute_error: Array
    validation_point_count: int = eqx.field(static=True)
    validation_id: str = eqx.field(static=True)
    validation_independence_id: str = eqx.field(static=True)
    training_independence_id: str = eqx.field(static=True)
    independent: bool = eqx.field(static=True)
    finite: Array
    valid: Array


@final
class TensorValuationEvidence(StrictModule):
    rank: TensorRankEvidence
    resources: TensorResourceEvidence
    validation: TensorIndependentValidation | None
    support: TensorSupportEvidence
    causality: TensorCausalityEvidence
    evidence_binding: FinanceEvidenceBinding
    law_compatible: bool = eqx.field(static=True)
    domain_compatible: bool = eqx.field(static=True)
    complete_evidence_binding: bool = eqx.field(static=True)


@final
class TensorValuationCandidate(StrictModule):
    """Candidate-only TT/QTT approximation; dense reconstruction stays bounded."""

    applicability: TensorValuationApplicability
    tensor: TensorTrain
    evidence: TensorValuationEvidence
    accepted: Array
    candidate_only: bool = eqx.field(static=True, default=True)

    def reconstruct(self, /, *, max_entries: int) -> Array:
        """Materialize in physical grid ordering under an explicit entry budget."""
        if self.applicability.route == "tt":
            return self.tensor.to_dense(max_entries=max_entries)
        layout = self.applicability.quantics_layout
        if layout is None:
            raise ValueError("QTT reconstruction requires its declared QuanticsLayout.")
        digitized = self.tensor.to_dense(max_entries=max_entries)
        return layout.untensorize(digitized)


def _tensor_and_base_evidence(
    approximation: TensorApproximation, /
) -> tuple[TensorTrain, Array, Array, Array, bool]:
    if isinstance(approximation, TensorTrainCompressionResult):
        evidence = approximation.evidence
        return (
            approximation.tensor,
            evidence.selected_ranks,
            evidence.tolerance_met,
            evidence.relative_error_bound,
            True,
        )
    if isinstance(approximation, TTCrossResult):
        return (
            approximation.tensor,
            jnp.asarray(approximation.tensor.ranks, dtype=jnp.int32),
            approximation.converged,
            approximation.evidence.holdout_relative_error_estimator,
            False,
        )
    raise TypeError(
        "approximation must be TensorTrainCompressionResult or TTCrossResult; "
        "a bare tensor has no compression/convergence evidence."
    )


def tensor_rank_evidence(
    applicability: TensorValuationApplicability,
    approximation: TensorApproximation,
    /,
) -> TensorRankEvidence:
    if not isinstance(applicability, TensorValuationApplicability):
        raise TypeError("applicability must be TensorValuationApplicability.")
    tensor, observed, converged, reported, is_bound = _tensor_and_base_evidence(
        approximation
    )
    if len(tensor.ranks) != len(applicability.max_ranks):
        raise ValueError("Tensor order does not match the declared rank-cap layout.")
    caps = jnp.asarray(applicability.max_ranks, dtype=jnp.int32)
    return TensorRankEvidence(
        observed,
        applicability.max_ranks,
        jnp.any(observed >= caps),
        jnp.all(observed <= caps),
        jnp.asarray(converged, dtype=jnp.bool_),
        jnp.asarray(reported),
        is_bound,
    )


def tensor_independent_validation(
    applicability: TensorValuationApplicability,
    approximation: TensorApproximation,
    indices: ArrayLike,
    reference_values: ArrayLike,
    /,
    *,
    validation_id: str,
    validation_independence_id: str,
) -> TensorIndependentValidation:
    """Evaluate explicit held-out physical-grid indices and retain reconstruction."""
    if not isinstance(applicability, TensorValuationApplicability):
        raise TypeError("applicability must be TensorValuationApplicability.")
    tensor = _tensor_and_base_evidence(approximation)[0]
    points = jnp.asarray(indices, dtype=jnp.int32)
    reference = jnp.asarray(reference_values)
    if (
        points.ndim != 2
        or points.shape[0] < 1
        or points.shape[1] != applicability.grid.dimension
    ):
        raise ValueError("Validation indices need nonempty (point, physical_axis) shape.")
    if points.shape[0] > applicability.maximum_validation_points:
        raise ValueError("Validation point count exceeds the declared resource budget.")
    limits = jnp.asarray(applicability.grid.mode_sizes, dtype=jnp.int32)
    if bool(jnp.any((points < 0) | (points >= limits))):
        raise ValueError("Validation index lies outside the tensorized grid.")
    if reference.shape != (points.shape[0],):
        raise ValueError("reference_values must contain one scalar per validation point.")
    if applicability.route == "tt":
        if tensor.mode_sizes != applicability.grid.mode_sizes:
            raise ValueError("TT modes do not match the declared physical grid.")
        predictions = tensor.evaluate(points)
    else:
        layout = applicability.quantics_layout
        if layout is None or tensor.mode_sizes != layout.digit_mode_sizes:
            raise ValueError("QTT modes do not match the declared digit layout.")
        predictions = qtt_evaluate(tensor, layout, points)
    residual = predictions - reference
    rmse = jnp.sqrt(jnp.mean(jnp.abs(residual) ** 2))
    scale = jnp.sqrt(jnp.mean(jnp.abs(reference) ** 2))
    relative = rmse / jnp.where(scale > 0.0, scale, 1.0)
    maximum = jnp.max(jnp.abs(residual))
    identifier = str(validation_id)
    independence = str(validation_independence_id)
    if not identifier or not independence:
        raise ValueError("Validation IDs must be nonempty.")
    independent = independence != applicability.training_independence_id
    finite = (
        jnp.all(jnp.isfinite(predictions))
        & jnp.all(jnp.isfinite(reference))
        & jnp.isfinite(relative)
    )
    valid = (
        independent
        & finite
        & (relative <= applicability.validation_tolerance)
        & (maximum <= applicability.reconstruction_tolerance)
    )
    return TensorIndependentValidation(
        points,
        predictions,
        reference,
        rmse,
        relative,
        maximum,
        points.shape[0],
        identifier,
        independence,
        applicability.training_independence_id,
        independent,
        finite,
        valid,
    )


def _resource_evidence(
    applicability: TensorValuationApplicability, tensor: TensorTrain, /
) -> TensorResourceEvidence:
    entries = sum(core.size for core in tensor.cores)
    bytes_ = sum(core.size * core.dtype.itemsize for core in tensor.cores)
    dense_entries = applicability.grid.point_count
    return TensorResourceEvidence(
        entries,
        bytes_,
        dense_entries,
        applicability.maximum_core_bytes,
        bytes_ <= applicability.maximum_core_bytes,
    )


def _complete_binding(binding: FinanceEvidenceBinding, /) -> bool:
    return bool(
        binding.data_evidence_ids
        and binding.model_evidence_ids
        and binding.numerical_evidence_ids
        and binding.use_evidence_ids
    )


def assess_tensor_valuation_candidate(
    applicability: TensorValuationApplicability,
    approximation: TensorApproximation,
    pricing_law: PricingLaw,
    validation: TensorIndependentValidation | None,
    support: TensorSupportEvidence,
    causality: TensorCausalityEvidence,
    evidence_binding: FinanceEvidenceBinding,
    /,
) -> TensorValuationCandidate:
    """Fail closed on absent holdout, rank saturation, resources, law or domain."""
    if not isinstance(applicability, TensorValuationApplicability):
        raise TypeError("applicability must be TensorValuationApplicability.")
    tensor = _tensor_and_base_evidence(approximation)[0]
    if not isinstance(pricing_law, PricingLaw):
        raise TypeError("pricing_law must be a PricingLaw.")
    if validation is not None and not isinstance(validation, TensorIndependentValidation):
        raise TypeError("validation has the wrong evidence type.")
    if not isinstance(support, TensorSupportEvidence):
        raise TypeError("support must be TensorSupportEvidence.")
    if not isinstance(causality, TensorCausalityEvidence):
        raise TypeError("causality must be TensorCausalityEvidence.")
    if not isinstance(evidence_binding, FinanceEvidenceBinding):
        raise TypeError("evidence_binding must be a FinanceEvidenceBinding.")
    rank = tensor_rank_evidence(applicability, approximation)
    resources = _resource_evidence(applicability, tensor)
    expected = applicability.pricing_law
    law_compatible = (
        pricing_law.law_id == expected.law_id
        and pricing_law.measure_id == expected.measure_id
        and pricing_law.numeraire_id == expected.numeraire_id
        and pricing_law.collateral_convention_id == expected.collateral_convention_id
        and pricing_law.factor_layout_id == expected.factor_layout_id
        and pricing_law.filtration_id == expected.filtration_id
    )
    # TensorValuationApplicability requires a QuanticsLayout on the QTT route.
    expected_modes = (
        applicability.grid.mode_sizes
        if applicability.route == "tt"
        else cast(QuanticsLayout, applicability.quantics_layout).digit_mode_sizes
    )
    domain_compatible = (
        tensor.mode_sizes == expected_modes
        and support.domain_id == applicability.domain_id
        and support.support_id == applicability.support_id
        and support.factor_layout_id == pricing_law.factor_layout_id
        and causality.filtration_id == pricing_law.filtration_id
    )
    complete = _complete_binding(evidence_binding)
    accepted = (
        law_compatible
        & domain_compatible
        & support.valid
        & causality.valid
        & rank.ranks_within_caps
        & ~rank.rank_saturated
        & rank.base_approximation_converged
        & (rank.reported_relative_error <= applicability.validation_tolerance)
        & resources.within_budget
        & (False if validation is None else validation.valid)
        & complete
    )
    evidence = TensorValuationEvidence(
        rank,
        resources,
        validation,
        support,
        causality,
        evidence_binding,
        law_compatible,
        domain_compatible,
        complete,
    )
    return TensorValuationCandidate(
        applicability,
        tensor,
        evidence,
        accepted,
        True,
    )


def _require_positive_int(value: int, name: str, /, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}.")
    return int(value)


def _require_finite_float(
    value: float, name: str, /, *, minimum: float | None = None, strict: bool = False
) -> float:
    resolved = float(value)
    if not isfinite(resolved):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None:
        if strict and resolved <= minimum:
            raise ValueError(f"{name} must exceed {minimum}.")
        if not strict and resolved < minimum:
            raise ValueError(f"{name} must be at least {minimum}.")
    return resolved


def _validate_pde_plan_grid(
    mode_sizes: Sequence[int],
    log_spot_bounds: Sequence[tuple[float, float]],
    route: TensorRoute,
    projection: TerminalProjectionMethod,
    solve_method: TensorTrainSolveMethod,
    boundary: BoundaryKind,
    symmetrize: bool,
    ordering: DigitOrdering,
    /,
) -> tuple[tuple[int, ...], tuple[tuple[float, float], ...], tuple[int, ...]]:
    raw_modes = tuple(mode_sizes)
    if not raw_modes:
        raise ValueError("mode_sizes must contain at least one asset axis.")
    modes = tuple(
        _require_positive_int(size, "mode_sizes entry", minimum=2) for size in raw_modes
    )
    bounds = tuple((float(lower), float(upper)) for lower, upper in log_spot_bounds)
    if len(bounds) != len(modes):
        raise ValueError("log_spot_bounds must match the length of mode_sizes.")
    for lower, upper in bounds:
        if not (isfinite(lower) and isfinite(upper) and lower < 0.0 < upper):
            raise ValueError(
                "Each log_spot_bounds interval must be finite and strictly bracket 0."
            )
    if solve_method == "amen" and not symmetrize:
        raise ValueError(
            "AMEn PDE solves require symmetrize=True so the linear operator is SPD."
        )
    if solve_method == "amen" and len(modes) >= 2 and boundary == "neumann":
        raise ValueError(
            "Multi-asset AMEn PDE solves require 'dirichlet' or 'periodic' boundary for SPD cross-derivatives."
        )
    if route == "qtt":
        if projection == "tt_svd":
            raise ValueError(
                "projection_method='tt_svd' requires route='tt'; use 'qtt_svd' or 'tt_cross' for route='qtt'."
            )
        for size in modes:
            if size & (size - 1):
                raise ValueError("QTT mode_sizes must be positive powers of two.")
        tensor_modes = QuanticsLayout.binary(modes, ordering=ordering).digit_mode_sizes
    else:
        if projection == "qtt_svd":
            raise ValueError("projection_method='qtt_svd' requires route='qtt'.")
        tensor_modes = modes
    if projection == "tt_cross" and len(tensor_modes) < 2:
        raise ValueError(
            "projection_method='tt_cross' requires tensor order at least two."
        )
    return modes, bounds, tensor_modes


@final
class TensorPDEValuationPlan(StrictModule):
    """Static discretization, rank, solver, and resource policy for TT/QTT PDEs."""

    mode_sizes: tuple[int, ...] = eqx.field(static=True)
    log_spot_bounds: tuple[tuple[float, float], ...] = eqx.field(static=True)
    time_steps: int = eqx.field(static=True)
    route: TensorRoute = eqx.field(static=True)
    pde_kind: TensorPDEKind = eqx.field(static=True)
    time_scheme: TensorTimeScheme = eqx.field(static=True)
    solve_method: TensorTrainSolveMethod = eqx.field(static=True)
    projection_method: TerminalProjectionMethod = eqx.field(static=True)
    max_rank: int = eqx.field(static=True)
    enrichment_rank: int = eqx.field(static=True)
    sweeps: int = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    local_regularization: float = eqx.field(static=True)
    max_dense_entries: int = eqx.field(static=True)
    max_local_unknowns: int = eqx.field(static=True)
    boundary: BoundaryKind = eqx.field(static=True)
    symmetrize: bool = eqx.field(static=True)
    rannacher_steps: int = eqx.field(static=True)
    cell_average_order: int = eqx.field(static=True)
    tt_cross_budget: int | None = eqx.field(static=True)
    tt_cross_holdout: int | None = eqx.field(static=True)
    quantics_ordering: DigitOrdering = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        mode_sizes: Sequence[int],
        log_spot_bounds: Sequence[tuple[float, float]],
        /,
        *,
        time_steps: int = 20,
        route: TensorRoute = "tt",
        pde_kind: TensorPDEKind = "black_scholes",
        time_scheme: TensorTimeScheme = "crank_nicolson",
        solve_method: TensorTrainSolveMethod = "amen",
        projection_method: TerminalProjectionMethod = "tt_svd",
        max_rank: int = 8,
        enrichment_rank: int = 4,
        sweeps: int = 4,
        relative_tolerance: float = 1.0e-6,
        local_regularization: float = 1.0e-10,
        max_dense_entries: int | None = None,
        max_local_unknowns: int | None = None,
        boundary: BoundaryKind = "dirichlet",
        symmetrize: bool = True,
        rannacher_steps: int | None = None,
        cell_average_order: int = 1,
        tt_cross_budget: int | None = None,
        tt_cross_holdout: int | None = None,
        quantics_ordering: DigitOrdering = "interleaved",
    ) -> None:
        steps = _require_positive_int(time_steps, "time_steps", minimum=1)
        route_ = parse(route, TensorRoute, "route")
        pde_kind_ = parse(pde_kind, TensorPDEKind, "pde_kind")
        time_scheme_ = parse(time_scheme, TensorTimeScheme, "time_scheme")
        solve_method_ = parse(solve_method, TensorTrainSolveMethod, "solve_method")
        projection_ = parse(
            projection_method, TerminalProjectionMethod, "projection_method"
        )
        boundary_ = parse(boundary, BoundaryKind, "boundary")
        ordering_ = parse(quantics_ordering, DigitOrdering, "quantics_ordering")
        symmetrize_ = bool(symmetrize)
        modes, bounds, tensor_modes = _validate_pde_plan_grid(
            mode_sizes,
            log_spot_bounds,
            route_,
            projection_,
            solve_method_,
            boundary_,
            symmetrize_,
            ordering_,
        )
        rank = _require_positive_int(max_rank, "max_rank", minimum=1)
        enrich = _require_positive_int(enrichment_rank, "enrichment_rank", minimum=1)
        if enrich > rank:
            raise ValueError("enrichment_rank must not exceed max_rank.")
        sweep_count = _require_positive_int(sweeps, "sweeps", minimum=1)
        rel_tol = _require_finite_float(
            relative_tolerance, "relative_tolerance", minimum=0.0
        )
        ridge = _require_finite_float(
            local_regularization, "local_regularization", minimum=0.0, strict=True
        )
        cell_order = _require_positive_int(
            cell_average_order, "cell_average_order", minimum=1
        )
        default_rannacher = 2 if time_scheme_ == "crank_nicolson" else 0
        rannacher = (
            default_rannacher
            if rannacher_steps is None
            else _require_positive_int(rannacher_steps, "rannacher_steps", minimum=0)
        )
        if time_scheme_ == "implicit_euler" and rannacher > 0:
            raise ValueError(
                "rannacher_steps is supported only for time_scheme='crank_nicolson'."
            )
        total_points = prod(modes)
        dense_limit = (
            total_points * total_points
            if max_dense_entries is None
            else _require_positive_int(
                max_dense_entries,
                "max_dense_entries",
                minimum=total_points * total_points,
            )
        )
        default_local = max(rank * rank * max(tensor_modes), max(tensor_modes))
        local_limit = (
            default_local
            if max_local_unknowns is None
            else _require_positive_int(
                max_local_unknowns, "max_local_unknowns", minimum=1
            )
        )
        cross_budget = (
            None
            if tt_cross_budget is None
            else _require_positive_int(tt_cross_budget, "tt_cross_budget", minimum=2)
        )
        cross_holdout = (
            None
            if tt_cross_holdout is None
            else _require_positive_int(tt_cross_holdout, "tt_cross_holdout", minimum=1)
        )
        if (
            cross_budget is not None
            and cross_holdout is not None
            and cross_holdout >= cross_budget
        ):
            raise ValueError(
                "tt_cross_holdout must be strictly less than tt_cross_budget."
            )
        self.mode_sizes = modes
        self.log_spot_bounds = bounds
        self.time_steps = steps
        self.route = route_
        self.pde_kind = pde_kind_
        self.time_scheme = time_scheme_
        self.solve_method = solve_method_
        self.projection_method = projection_
        self.max_rank = rank
        self.enrichment_rank = enrich
        self.sweeps = sweep_count
        self.relative_tolerance = rel_tol
        self.local_regularization = ridge
        self.max_dense_entries = dense_limit
        self.max_local_unknowns = local_limit
        self.boundary = boundary_
        self.symmetrize = symmetrize_
        self.rannacher_steps = rannacher
        self.cell_average_order = cell_order
        self.tt_cross_budget = cross_budget
        self.tt_cross_holdout = cross_holdout
        self.quantics_ordering = ordering_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finance-tensor-pde-valuation-plan",
                "mode_sizes": modes,
                "log_spot_bounds": bounds,
                "time_steps": steps,
                "route": route_,
                "pde_kind": pde_kind_,
                "time_scheme": time_scheme_,
                "solve_method": solve_method_,
                "projection_method": projection_,
                "max_rank": rank,
                "enrichment_rank": enrich,
                "sweeps": sweep_count,
                "relative_tolerance": rel_tol,
                "local_regularization": ridge,
                "max_dense_entries": dense_limit,
                "max_local_unknowns": local_limit,
                "boundary": boundary_,
                "symmetrize": symmetrize_,
                "rannacher_steps": rannacher,
                "cell_average_order": cell_order,
                "quantics_ordering": ordering_,
            }
        )


@final
class TensorPDEValuationResult(StrictModule):
    """Candidate-only TT/QTT PDE valuation solution, residuals, and audit envelope."""

    value: Array
    solution_tensor: TensorTrain
    grid: TensorizedGrid
    quantics_layout: QuanticsLayout | None
    step_relative_residuals: Array
    max_step_relative_residual: Array
    observed_ranks: tuple[int, ...] = eqx.field(static=True)
    operator_ranks: tuple[int, ...] = eqx.field(static=True)
    quadrature_integral: Array
    terminal_projection_error: Array
    converged: Array
    candidate: TensorValuationCandidate
    plan: TensorPDEValuationPlan
    pricing_law_id: str = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True, default=True)
    live_trading: bool = eqx.field(static=True, default=False)


def _validate_tensor_pde_inputs(
    plan: TensorPDEValuationPlan,
    spots: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    volatilities: ArrayLike,
    dividend_yields: ArrayLike | None,
    correlation: ArrayLike | None,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    dim = len(plan.mode_sizes)
    spots_ = jnp.asarray(spots, dtype=jnp.float64)
    if spots_.shape != (dim,):
        raise ValueError(f"spots must have shape {(dim,)}; got {spots_.shape}.")
    vols_ = jnp.asarray(volatilities, dtype=jnp.float64)
    if vols_.shape != (dim,):
        raise ValueError(f"volatilities must have shape {(dim,)}; got {vols_.shape}.")
    maturity_ = jnp.asarray(maturity, dtype=jnp.float64)
    rate_ = jnp.asarray(rate, dtype=jnp.float64)
    if maturity_.shape != () or rate_.shape != ():
        raise ValueError("maturity and rate must be scalars.")
    divs_ = (
        jnp.zeros((dim,), dtype=jnp.float64)
        if dividend_yields is None
        else jnp.asarray(dividend_yields, dtype=jnp.float64)
    )
    if divs_.shape != (dim,):
        raise ValueError(f"dividend_yields must have shape {(dim,)}; got {divs_.shape}.")
    corr_ = (
        jnp.eye(dim, dtype=jnp.float64)
        if correlation is None
        else jnp.asarray(correlation, dtype=jnp.float64)
    )
    if corr_.shape != (dim, dim):
        raise ValueError(f"correlation must have shape {(dim, dim)}; got {corr_.shape}.")
    corr_factor = gaussian_factor_from_covariance(corr_, hermitian_tolerance=1.0e-10)
    diag_ok = jnp.allclose(
        jnp.diag(corr_), jnp.ones((dim,), dtype=jnp.float64), atol=1.0e-10
    )
    inputs_invalid = (
        jnp.any(~jnp.isfinite(spots_))
        | jnp.any(spots_ <= 0.0)
        | jnp.any(~jnp.isfinite(vols_))
        | jnp.any(vols_ <= 0.0)
        | ~jnp.isfinite(maturity_)
        | (maturity_ <= 0.0)
        | ~jnp.isfinite(rate_)
        | jnp.any(~jnp.isfinite(divs_))
        | ~corr_factor.valid
        | (corr_factor.numerical_rank < dim)
        | ~diag_ok
    )
    spots_ = eqx.error_if(
        spots_,
        inputs_invalid,
        "Tensor PDE valuation inputs must be finite, positive where required, with SPD correlation.",
    )
    covariance = (vols_[:, None] * corr_) * vols_[None, :]
    drift = rate_ - divs_ - 0.5 * vols_**2
    signed_drift = drift if plan.pde_kind == "black_scholes" else -drift
    gauge_solve = solve(LinearSystem(DenseLinearOperator(covariance)), signed_drift)
    alpha = eqx.error_if(
        gauge_solve.value,
        ~gauge_solve.successful | jnp.any(~jnp.isfinite(gauge_solve.value)),
        "Failed to solve SPD covariance system for PDE gauge transformation.",
    )
    quadratic_shift = 0.5 * jnp.dot(signed_drift, alpha)
    beta = (
        rate_ + quadratic_shift if plan.pde_kind == "black_scholes" else quadratic_shift
    )
    return spots_, maturity_, rate_, covariance, signed_drift, alpha, beta


def _first_derivative_1d(size: int, spacing: float, policy: BoundaryPolicy, /) -> Array:
    forward = shift_operator((size,), 0, offset=-1, boundary=policy, dtype=jnp.float64)
    backward = shift_operator((size,), 0, offset=1, boundary=policy, dtype=jnp.float64)
    matrix = (forward - backward).to_matrix(max_entries=size * size)
    return matrix / (2.0 * spacing)


def _build_physical_pde_operator(
    mode_sizes: tuple[int, ...],
    spacings: tuple[float, ...],
    covariance: Array,
    signed_drift: Array,
    rate: Array,
    policy: BoundaryPolicy,
    pde_kind: TensorPDEKind,
    symmetrize: bool,
    /,
) -> TensorTrainOperator:
    dim = len(mode_sizes)
    terms: list[TensorTrainOperator] = []
    for axis, (size, spacing) in enumerate(zip(mode_sizes, spacings, strict=True)):
        lap_1d = laplacian_operator(
            (size,), spacing=spacing, boundary=policy, dtype=jnp.float64
        ).cores[0][0, :, :, 0]
        factors = [jnp.eye(mode, dtype=jnp.float64) for mode in mode_sizes]
        factors[axis] = (0.5 * covariance[axis, axis]) * lap_1d
        terms.append(kronecker_operator(tuple(factors)))
    diff_1d = tuple(
        _first_derivative_1d(size, spacing, policy)
        for size, spacing in zip(mode_sizes, spacings, strict=True)
    )
    for first in range(dim):
        for second in range(first + 1, dim):
            factors = [jnp.eye(mode, dtype=jnp.float64) for mode in mode_sizes]
            factors[first] = (-covariance[first, second]) * diff_1d[first]
            factors[second] = diff_1d[second]
            terms.append(kronecker_operator(tuple(factors)))
    if not symmetrize:
        for axis in range(dim):
            factors = [jnp.eye(mode, dtype=jnp.float64) for mode in mode_sizes]
            factors[axis] = (-signed_drift[axis]) * diff_1d[axis]
            terms.append(kronecker_operator(tuple(factors)))
        if pde_kind == "black_scholes":
            terms.append(rate * identity_operator(mode_sizes, dtype=jnp.float64))
    operator = terms[0]
    for term in terms[1:]:
        operator = operator + term
    return operator


def _lift_operator_to_quantics(
    operator: TensorTrainOperator,
    layout: QuanticsLayout,
    max_rank: int,
    max_dense_entries: int,
    /,
) -> TensorTrainOperator:
    dense = operator.to_dense(max_entries=max_dense_entries)
    blocked_modes = tuple(base for axis in layout.axis_digit_sizes for base in axis)
    blocked_axes = tuple(
        (axis, digit)
        for axis, bases in enumerate(layout.axis_digit_sizes)
        for digit in range(len(bases))
    )
    digit_count = layout.digit_count
    single_perm = tuple(blocked_axes.index(pair) for pair in layout.digit_axes)
    full_perm = single_perm + tuple(index + digit_count for index in single_perm)
    reshaped = dense.reshape(blocked_modes + blocked_modes)
    permuted = jnp.transpose(reshaped, full_perm)
    return TensorTrainOperator.from_dense(
        permuted,
        layout.digit_mode_sizes,
        layout.digit_mode_sizes,
        max_ranks=max_rank,
        relative_tolerance=0.0,
    ).operator


def _gauge_tensor_train(
    grid: TensorizedGrid,
    alpha: Array,
    route: TensorRoute,
    layout: QuanticsLayout | None,
    /,
    *,
    sign: float,
) -> TensorTrain:
    axis_factors = tuple(
        jnp.exp(sign * alpha[axis] * nodes) for axis, nodes in enumerate(grid.axis_nodes)
    )
    if route == "tt":
        return TensorTrain(tuple(factor[None, :, None] for factor in axis_factors))
    if layout is None:
        raise ValueError("QTT gauge transform requires a QuanticsLayout.")
    dense = axis_factors[0]
    for factor in axis_factors[1:]:
        dense = dense[..., None] * factor
    return qtt_digitize(dense, layout, max_ranks=1, relative_tolerance=0.0).tensor


def _project_terminal_state(
    plan: TensorPDEValuationPlan,
    grid: TensorizedGrid,
    layout: QuanticsLayout | None,
    state_fn: Callable[[Array], Array],
    /,
) -> tuple[TensorTrain, Array]:
    tensor_modes = (
        plan.mode_sizes
        if plan.route == "tt"
        else cast(QuanticsLayout, layout).digit_mode_sizes
    )
    match plan.projection_method:
        case "tt_svd":
            tf = TensorFunction(
                state_fn, grid, vectorized=False, name="tensor-pde-initial"
            )
            dense = tf.tabulate(max_evaluations=grid.point_count)
            compressed = tt_svd(
                dense,
                max_ranks=plan.max_rank,
                relative_tolerance=plan.relative_tolerance,
            )
            return compressed.tensor, compressed.evidence.relative_error_bound
        case "qtt_svd":
            if layout is None:
                raise ValueError("qtt_svd projection requires a QuanticsLayout.")
            tf = TensorFunction(
                state_fn, grid, vectorized=False, name="tensor-pde-initial-qtt"
            )
            dense = tf.tabulate(max_evaluations=grid.point_count)
            compressed = qtt_digitize(
                dense,
                layout,
                max_ranks=plan.max_rank,
                relative_tolerance=plan.relative_tolerance,
            )
            return compressed.tensor, compressed.evidence.relative_error_bound
        case "tt_cross":
            total_points = prod(tensor_modes)
            budget = (
                total_points
                if plan.tt_cross_budget is None
                else min(plan.tt_cross_budget, total_points)
            )
            holdout = (
                max(1, min(budget // 5, budget - 1))
                if plan.tt_cross_holdout is None
                else plan.tt_cross_holdout
            )
            cross_local = max(
                plan.max_local_unknowns,
                plan.max_rank * plan.max_rank * max(tensor_modes) * max(tensor_modes),
            )
            cross_plan = TTCrossPlan(
                tensor_modes,
                max_rank=plan.max_rank,
                sweeps=plan.sweeps,
                evaluation_budget=budget,
                holdout_count=holdout,
                max_local_unknowns=cross_local,
                regularization=plan.local_regularization,
                relative_tolerance=plan.relative_tolerance,
            )

            def evaluate_batch(indices: Array) -> Array:
                physical = (
                    indices
                    if plan.route == "tt"
                    else cast(QuanticsLayout, layout).undigitize(indices)
                )
                coords = grid.coordinates(physical)
                return jax.vmap(state_fn)(coords)

            cross_result = tensor_train_cross(evaluate_batch, cross_plan)
            return (
                cross_result.tensor,
                cross_result.evidence.holdout_relative_error_estimator,
            )
        case _:
            assert_never(plan.projection_method)


def _make_tt_solve_plan(
    operator: TensorTrainOperator, plan: TensorPDEValuationPlan, /
) -> TensorTrainSolvePlan:
    match plan.solve_method:
        case "amen":
            return plan_amen(
                operator,
                max_rank=plan.max_rank,
                enrichment_rank=plan.enrichment_rank,
                sweeps=plan.sweeps,
                relative_tolerance=plan.relative_tolerance,
                local_regularization=plan.local_regularization,
                max_dense_entries=plan.max_dense_entries,
                max_local_unknowns=plan.max_local_unknowns,
            )
        case "als":
            return plan_als(
                operator,
                max_rank=plan.max_rank,
                enrichment_rank=plan.enrichment_rank,
                sweeps=plan.sweeps,
                relative_tolerance=plan.relative_tolerance,
                local_regularization=plan.local_regularization,
                max_dense_entries=plan.max_dense_entries,
                max_local_unknowns=plan.max_local_unknowns,
            )
        case _:
            assert_never(plan.solve_method)


def _run_time_stage(
    state: TensorTrain,
    lhs_operator: TensorTrainOperator,
    rhs_operator: TensorTrainOperator | None,
    steps: int,
    plan: TensorPDEValuationPlan,
    /,
) -> tuple[TensorTrain, list[Array], bool]:
    solve_plan = _make_tt_solve_plan(lhs_operator, plan)
    prepared = prepare_tensor_train_solve(solve_plan, lhs_operator, state, state)
    residuals: list[Array] = []
    all_converged = True
    current = state
    for _ in range(steps):
        if rhs_operator is None:
            rhs_tensor = current
        else:
            rhs_tensor = rhs_operator.apply_and_round(
                current,
                max_ranks=plan.max_rank,
                relative_tolerance=plan.relative_tolerance,
            ).tensor
        prepared = refresh_tensor_train_solve(
            prepared,
            operator=lhs_operator,
            right_hand_side=rhs_tensor,
            initial=current,
        )
        step_result = solve_tensor_train(prepared)
        current = step_result.solution
        residuals.append(step_result.evidence.relative_global_residual_norms[-1])
        all_converged = all_converged and step_result.converged
    return current, residuals, all_converged


def _cubic_lagrange_stencil_1d(nodes: Array, target: float = 0.0) -> tuple[Array, Array]:
    size = nodes.shape[0]
    right = int(np.searchsorted(np.asarray(nodes), target, side="right"))
    if size < 4:
        left = max(0, min(right - 1, size - 2))
        indices = jnp.asarray([left, left + 1], dtype=jnp.int32)
    else:
        start = max(0, min(right - 2, size - 4))
        indices = jnp.arange(start, start + 4, dtype=jnp.int32)
    stencil_nodes = nodes[indices]
    count = indices.shape[0]
    weights = []
    for pos in range(count):
        weight = jnp.asarray(1.0, dtype=jnp.float64)
        for other in range(count):
            if other != pos:
                weight = weight * (
                    (target - stencil_nodes[other])
                    / (stencil_nodes[pos] - stencil_nodes[other])
                )
        weights.append(weight)
    return indices, jnp.stack(weights)


def _evaluate_tensor_at_origin(
    tensor: TensorTrain,
    grid: TensorizedGrid,
    route: TensorRoute,
    layout: QuanticsLayout | None,
    /,
) -> Array:
    stencils = tuple(_cubic_lagrange_stencil_1d(nodes, 0.0) for nodes in grid.axis_nodes)
    if route == "tt":
        acc = jnp.ones((1,), dtype=tensor.dtype)
        for core, (indices, weights) in zip(tensor.cores, stencils, strict=True):
            selected = core[:, indices, :]
            contracted = ein.contract("aib,i->ab", selected, weights)
            acc = ein.contract("a,ab->b", acc, contracted)
        return acc[0]
    if layout is None:
        raise ValueError("QTT origin evaluation requires a QuanticsLayout.")
    index_grids = jnp.meshgrid(*(indices for indices, _ in stencils), indexing="ij")
    weight_grids = jnp.meshgrid(*(weights for _, weights in stencils), indexing="ij")
    points = jnp.stack(
        tuple(grid_axis.reshape((-1,)) for grid_axis in index_grids), axis=-1
    )
    combined_weights = jnp.ones((points.shape[0],), dtype=jnp.float64)
    for weight_axis in weight_grids:
        combined_weights = combined_weights * weight_axis.reshape((-1,))
    values = qtt_evaluate(tensor, layout, points)
    return ein.contract("i,i->", values, combined_weights)


def _grid_quadrature_integral(
    tensor: TensorTrain,
    grid: TensorizedGrid,
    route: TensorRoute,
    layout: QuanticsLayout | None,
    max_entries: int,
    /,
) -> Array:
    if route == "qtt":
        if layout is None:
            raise ValueError("QTT quadrature requires a QuanticsLayout.")
        return qtt_quadrature(tensor, layout, grid, max_entries=max_entries)
    weight_tt = TensorTrain(tuple(weight[None, :, None] for weight in grid.axis_weights))
    return tensor.inner(weight_tt)


def _build_tensor_pde_candidate(
    plan: TensorPDEValuationPlan,
    pricing_law: PricingLaw,
    grid: TensorizedGrid,
    layout: QuanticsLayout | None,
    compression: TensorTrainCompressionResult,
    /,
    *,
    contract_id: str,
    domain_id: str,
    support_id: str,
    evidence_binding: FinanceEvidenceBinding | None,
    validation_indices: ArrayLike | None,
    validation_reference_values: ArrayLike | None,
    validation_id: str,
    validation_independence_id: str,
) -> TensorValuationCandidate:
    order = (
        len(grid.mode_sizes)
        if plan.route == "tt"
        else cast(QuanticsLayout, layout).digit_count
    )
    core_bytes = sum(core.size * core.dtype.itemsize for core in compression.tensor.cores)
    validation_budget = (
        grid.point_count
        if validation_indices is None
        else max(grid.point_count, jnp.asarray(validation_indices).shape[0])
    )
    applicability = TensorValuationApplicability(
        pricing_law,
        grid,
        contract_id=contract_id,
        domain_id=domain_id,
        support_id=support_id,
        training_independence_id=f"tensor-pde:{plan.plan_id}",
        route=plan.route,
        max_ranks=(plan.max_rank,) * max(order - 1, 0),
        validation_tolerance=max(plan.relative_tolerance, 1.0e-2),
        reconstruction_tolerance=max(plan.relative_tolerance, 1.0e-1),
        maximum_core_bytes=max(core_bytes * 4, 4096),
        maximum_validation_points=validation_budget,
        quantics_layout=layout,
    )
    support = TensorSupportEvidence(
        0.0,
        domain_id=domain_id,
        support_id=support_id,
        factor_layout_id=pricing_law.factor_layout_id,
        evidence_id=f"{plan.plan_id}:support",
        tolerance=0.0,
    )
    causality = TensorCausalityEvidence(
        0.0,
        filtration_id=pricing_law.filtration_id,
        evidence_id=f"{plan.plan_id}:causality",
        tolerance=0.0,
    )
    validation = None
    if validation_indices is not None or validation_reference_values is not None:
        if validation_indices is None or validation_reference_values is None:
            raise ValueError(
                "validation_indices and validation_reference_values must be supplied together."
            )
        validation = tensor_independent_validation(
            applicability,
            compression,
            validation_indices,
            validation_reference_values,
            validation_id=validation_id,
            validation_independence_id=validation_independence_id,
        )
    binding = (
        FinanceEvidenceBinding(
            (f"{plan.plan_id}:data",),
            (f"{plan.plan_id}:model",),
            (f"{plan.plan_id}:numerical",),
            (f"{plan.plan_id}:use",),
        )
        if evidence_binding is None
        else evidence_binding
    )
    return assess_tensor_valuation_candidate(
        applicability,
        compression,
        pricing_law,
        validation,
        support,
        causality,
        binding,
    )


def _cell_quadrature_offsets(
    spacings: tuple[float, ...], order: int, /
) -> tuple[Array, Array]:
    rule = gauss_legendre_data(order)
    nodes_1d = jnp.asarray(rule.nodes, dtype=jnp.float64)
    weights_1d = 0.5 * jnp.asarray(rule.weights, dtype=jnp.float64)
    axis_offsets = tuple(0.5 * spacing * nodes_1d for spacing in spacings)
    axis_weights = tuple(weights_1d for _ in spacings)
    offset_grids = jnp.meshgrid(*axis_offsets, indexing="ij")
    weight_grids = jnp.meshgrid(*axis_weights, indexing="ij")
    offsets = jnp.stack(tuple(grid.reshape((-1,)) for grid in offset_grids), axis=-1)
    weights = jnp.ones((offsets.shape[0],), dtype=jnp.float64)
    for w_grid in weight_grids:
        weights = weights * w_grid.reshape((-1,))
    return offsets, weights


def _resolve_pde_initial_functions(
    plan: TensorPDEValuationPlan,
    spots: Array,
    spacings: tuple[float, ...],
    alpha: Array,
    payoff: Callable[[Array], ArrayLike],
    initial_density: Callable[[Array], ArrayLike] | None,
    /,
) -> tuple[Callable[[Array], Array], Callable[[Array], Array]]:
    def payoff_on_log_spot(log_ratio: Array) -> Array:
        spot_vec = spots * jnp.exp(log_ratio)
        return jnp.asarray(payoff(spot_vec), dtype=jnp.float64).reshape(())

    if plan.pde_kind == "black_scholes":
        if plan.cell_average_order > 1:
            offsets, weights = _cell_quadrature_offsets(spacings, plan.cell_average_order)

            def base_initial_fn(log_ratio: Array) -> Array:
                shifted = log_ratio[None, :] + offsets
                samples = jax.vmap(payoff_on_log_spot)(shifted)
                return jnp.dot(weights, samples)

        else:
            base_initial_fn = payoff_on_log_spot
    elif initial_density is not None:

        def base_initial_fn(log_ratio: Array) -> Array:
            return jnp.asarray(initial_density(log_ratio), dtype=jnp.float64).reshape(())

    else:
        sigma_init = jnp.asarray(spacings, dtype=jnp.float64)

        def base_initial_fn(log_ratio: Array) -> Array:
            z = log_ratio / sigma_init
            norm = jnp.prod(jnp.sqrt(2.0 * jnp.pi) * sigma_init)
            return jnp.exp(-0.5 * jnp.sum(z**2)) / norm

    def gauge_scaled_initial(log_ratio: Array) -> Array:
        raw = base_initial_fn(log_ratio)
        return raw * jnp.exp(jnp.dot(alpha, log_ratio)) if plan.symmetrize else raw

    return payoff_on_log_spot, gauge_scaled_initial


def _evolve_tensor_pde(
    plan: TensorPDEValuationPlan,
    state_tt: TensorTrain,
    pde_operator: TensorTrainOperator,
    ident_op: TensorTrainOperator,
    maturity: Array,
    /,
) -> tuple[TensorTrain, list[Array], bool]:
    dt = maturity / plan.time_steps
    residuals: list[Array] = []
    converged_flag = True
    current = state_tt
    match plan.time_scheme:
        case "implicit_euler":
            lhs_op = ident_op + dt * pde_operator
            current, step_res, stage_ok = _run_time_stage(
                current, lhs_op, None, plan.time_steps, plan
            )
            residuals.extend(step_res)
            converged_flag = converged_flag and stage_ok
        case "crank_nicolson":
            remaining_steps = plan.time_steps
            if plan.rannacher_steps > 0:
                sub_dt = dt / plan.rannacher_steps
                rannacher_lhs = ident_op + sub_dt * pde_operator
                current, r_res, r_ok = _run_time_stage(
                    current, rannacher_lhs, None, plan.rannacher_steps, plan
                )
                residuals.extend(r_res)
                converged_flag = converged_flag and r_ok
                remaining_steps -= 1
            if remaining_steps > 0:
                half_dt = 0.5 * dt
                cn_lhs = ident_op + half_dt * pde_operator
                cn_rhs = ident_op - half_dt * pde_operator
                current, cn_res, cn_ok = _run_time_stage(
                    current, cn_lhs, cn_rhs, remaining_steps, plan
                )
                residuals.extend(cn_res)
                converged_flag = converged_flag and cn_ok
        case _:
            assert_never(plan.time_scheme)
    return current, residuals, converged_flag


@checked
def solve_tensor_pde_valuation(
    plan: TensorPDEValuationPlan,
    /,
    *,
    spots: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    volatilities: ArrayLike,
    payoff: Callable[[Array], ArrayLike],
    pricing_law: PricingLaw,
    dividend_yields: ArrayLike | None = None,
    correlation: ArrayLike | None = None,
    initial_density: Callable[[Array], ArrayLike] | None = None,
    contract_id: str = "tensor-pde-contract",
    domain_id: str = "tensor-pde-log-spot-domain",
    support_id: str = "tensor-pde-support",
    evidence_binding: FinanceEvidenceBinding | None = None,
    validation_indices: ArrayLike | None = None,
    validation_reference_values: ArrayLike | None = None,
    validation_id: str = "tensor-pde-independent-validation",
    validation_independence_id: str = "tensor-pde-holdout",
) -> TensorPDEValuationResult:
    """Solve a multi-asset Black-Scholes or Fokker-Planck PDE in TT/QTT format."""
    spots_, maturity_, rate_, covariance, signed_drift, alpha, beta = (
        _validate_tensor_pde_inputs(
            plan, spots, maturity, rate, volatilities, dividend_yields, correlation
        )
    )
    grid = TensorizedGrid.uniform(
        plan.log_spot_bounds, plan.mode_sizes, rule="trapezoid", dtype=jnp.float64
    )
    layout = (
        QuanticsLayout.binary(plan.mode_sizes, ordering=plan.quantics_ordering)
        if plan.route == "qtt"
        else None
    )
    spacings = tuple(
        (upper - lower) / (size - 1)
        for (lower, upper), size in zip(
            plan.log_spot_bounds, plan.mode_sizes, strict=True
        )
    )
    physical_op = _build_physical_pde_operator(
        plan.mode_sizes,
        spacings,
        covariance,
        signed_drift,
        rate_,
        BoundaryPolicy(plan.boundary),
        plan.pde_kind,
        plan.symmetrize,
    )
    if plan.route == "qtt":
        assert_layout = cast(QuanticsLayout, layout)
        pde_operator = _lift_operator_to_quantics(
            physical_op, assert_layout, max(plan.max_rank, 12), plan.max_dense_entries
        )
        tensor_modes = assert_layout.digit_mode_sizes
    else:
        pde_operator = physical_op
        tensor_modes = plan.mode_sizes
    ident_op = identity_operator(tensor_modes, dtype=jnp.float64)

    payoff_on_log_spot, gauge_scaled_initial = _resolve_pde_initial_functions(
        plan, spots_, spacings, alpha, payoff, initial_density
    )
    state_tt, projection_error = _project_terminal_state(
        plan, grid, layout, gauge_scaled_initial
    )
    state_tt, residuals, converged_flag = _evolve_tensor_pde(
        plan, state_tt, pde_operator, ident_op, maturity_
    )

    if plan.symmetrize:
        inv_gauge = _gauge_tensor_train(grid, alpha, plan.route, layout, sign=-1.0)
        physical_tt = (jnp.exp(-beta * maturity_) * state_tt).hadamard(inv_gauge)
    else:
        physical_tt = state_tt

    rounded = physical_tt.round(
        max_ranks=plan.max_rank, relative_tolerance=plan.relative_tolerance
    )
    solution_tt = rounded.tensor
    quad_integral = _grid_quadrature_integral(
        solution_tt, grid, plan.route, layout, plan.max_dense_entries
    )
    if plan.pde_kind == "black_scholes":
        value = _evaluate_tensor_at_origin(solution_tt, grid, plan.route, layout)
    else:
        payoff_tt, _ = _project_terminal_state(plan, grid, layout, payoff_on_log_spot)
        expected_payoff = _grid_quadrature_integral(
            solution_tt.hadamard(payoff_tt),
            grid,
            plan.route,
            layout,
            plan.max_dense_entries,
        )
        value = jnp.exp(-rate_ * maturity_) * expected_payoff

    step_residuals = jnp.stack(residuals)
    max_residual = jnp.max(step_residuals)
    converged = jnp.asarray(converged_flag, dtype=jnp.bool_) & jnp.isfinite(value)
    candidate = _build_tensor_pde_candidate(
        plan,
        pricing_law,
        grid,
        layout,
        rounded,
        contract_id=contract_id,
        domain_id=domain_id,
        support_id=support_id,
        evidence_binding=evidence_binding,
        validation_indices=validation_indices,
        validation_reference_values=validation_reference_values,
        validation_id=validation_id,
        validation_independence_id=validation_independence_id,
    )
    return TensorPDEValuationResult(
        value=value,
        solution_tensor=solution_tt,
        grid=grid,
        quantics_layout=layout,
        step_relative_residuals=step_residuals,
        max_step_relative_residual=max_residual,
        observed_ranks=solution_tt.ranks,
        operator_ranks=pde_operator.ranks,
        quadrature_integral=quad_integral,
        terminal_projection_error=projection_error,
        converged=converged,
        candidate=candidate,
        plan=plan,
        pricing_law_id=pricing_law.law_id,
        candidate_only=True,
        live_trading=False,
    )


@final
class VolatilityCubeCompletionPlan(StrictModule):
    """Static rank, regularization, and static-arbitrage policy for 3D vol cubes."""

    cube_shape: tuple[int, int, int] = eqx.field(static=True)
    max_rank: int = eqx.field(static=True)
    sweeps: int = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    max_local_unknowns: int = eqx.field(static=True)
    positivity_floor: float = eqx.field(static=True)
    calendar_tolerance: float = eqx.field(static=True)
    butterfly_tolerance: float = eqx.field(static=True)
    holdout_fraction: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        cube_shape: tuple[int, int, int],
        /,
        *,
        max_rank: int = 4,
        sweeps: int = 8,
        relative_tolerance: float = 1.0e-2,
        regularization: float = 1.0e-8,
        max_local_unknowns: int | None = None,
        positivity_floor: float = 1.0e-6,
        calendar_tolerance: float = 1.0e-6,
        butterfly_tolerance: float = 1.0e-6,
        holdout_fraction: float = 0.2,
    ) -> None:
        raw_shape = tuple(cube_shape)
        if len(raw_shape) != 3:
            raise ValueError(
                "cube_shape must specify (num_underlyings, num_expiries, num_strikes)."
            )
        shape = (
            _require_positive_int(raw_shape[0], "num_underlyings", minimum=1),
            _require_positive_int(raw_shape[1], "num_expiries", minimum=1),
            _require_positive_int(raw_shape[2], "num_strikes", minimum=1),
        )
        rank = _require_positive_int(max_rank, "max_rank", minimum=1)
        sweep_count = _require_positive_int(sweeps, "sweeps", minimum=1)
        rel_tol = _require_finite_float(
            relative_tolerance, "relative_tolerance", minimum=0.0
        )
        ridge = _require_finite_float(
            regularization, "regularization", minimum=0.0, strict=True
        )
        floor = _require_finite_float(
            positivity_floor, "positivity_floor", minimum=0.0, strict=True
        )
        cal_tol = _require_finite_float(
            calendar_tolerance, "calendar_tolerance", minimum=0.0
        )
        bfly_tol = _require_finite_float(
            butterfly_tolerance, "butterfly_tolerance", minimum=0.0
        )
        holdout = _require_finite_float(
            holdout_fraction, "holdout_fraction", minimum=0.0, strict=True
        )
        if holdout >= 1.0:
            raise ValueError("holdout_fraction must lie strictly in (0, 1).")
        default_local = max(rank * rank * max(shape), max(shape))
        local_limit = (
            default_local
            if max_local_unknowns is None
            else _require_positive_int(
                max_local_unknowns, "max_local_unknowns", minimum=1
            )
        )
        self.cube_shape = shape
        self.max_rank = rank
        self.sweeps = sweep_count
        self.relative_tolerance = rel_tol
        self.regularization = ridge
        self.max_local_unknowns = local_limit
        self.positivity_floor = floor
        self.calendar_tolerance = cal_tol
        self.butterfly_tolerance = bfly_tol
        self.holdout_fraction = holdout
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finance-volatility-cube-completion-plan",
                "cube_shape": shape,
                "max_rank": rank,
                "sweeps": sweep_count,
                "relative_tolerance": rel_tol,
                "regularization": ridge,
                "max_local_unknowns": local_limit,
                "positivity_floor": floor,
                "calendar_tolerance": cal_tol,
                "butterfly_tolerance": bfly_tol,
                "holdout_fraction": holdout,
            }
        )


@final
class VolatilityCubeCompletionResult(StrictModule):
    """Completed 3D implied-volatility cube, TT diagnostics, and arbitrage audits."""

    completed_cube: Array
    tensor: TensorTrain
    completion_result: TensorCompletionResult
    training_rmse: Array
    holdout_rmse: Array
    holdout_relative_error: Array
    observed_ranks: tuple[int, ...] = eqx.field(static=True)
    effective_ranks: Array
    minimum_volatility: Array
    positivity_violation: Array
    positivity_passed: Array
    max_calendar_violation: Array
    calendar_monotonicity_passed: Array
    max_butterfly_violation: Array
    butterfly_convexity_passed: Array
    arbitrage_free: Array
    converged: Array
    butterfly_audited: bool = eqx.field(static=True)
    observed_count: int = eqx.field(static=True)
    holdout_count: int = eqx.field(static=True)
    plan: VolatilityCubeCompletionPlan
    pricing_law_id: str = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True, default=True)
    live_trading: bool = eqx.field(static=True, default=False)


def _split_observed_and_holdout(
    observed_mask: Array,
    holdout_mask: Array | None,
    holdout_fraction: float,
    /,
) -> tuple[Array, Array]:
    obs_host = np.asarray(observed_mask, dtype=np.bool_)
    if holdout_mask is not None:
        hold_host = np.asarray(holdout_mask, dtype=np.bool_)
        if hold_host.shape != obs_host.shape:
            raise ValueError("holdout_mask must match observed_mask shape.")
        if np.any(obs_host & hold_host):
            raise ValueError("observed_mask and holdout_mask must be disjoint.")
        obs_indices = np.argwhere(obs_host)
        hold_indices = np.argwhere(hold_host)
        if obs_indices.shape[0] < 1 or hold_indices.shape[0] < 1:
            raise ValueError(
                "Both observed_mask and holdout_mask must select at least one entry."
            )
        return (
            jnp.asarray(obs_indices, dtype=jnp.int32),
            jnp.asarray(hold_indices, dtype=jnp.int32),
        )
    all_obs = np.argwhere(obs_host)
    total = all_obs.shape[0]
    if total < 2:
        raise ValueError(
            "observed_mask must select at least two entries to split train/holdout."
        )
    stride = max(2, int(round(1.0 / holdout_fraction)))
    is_holdout = (np.arange(total) % stride) == 0
    if not np.any(is_holdout):
        is_holdout[-1] = True
    if np.all(is_holdout):
        is_holdout[0] = False
    return (
        jnp.asarray(all_obs[~is_holdout], dtype=jnp.int32),
        jnp.asarray(all_obs[is_holdout], dtype=jnp.int32),
    )


def _audit_cube_butterfly_convexity(
    total_variance: Array,
    log_moneyness: ArrayLike | None,
    butterfly_tolerance: float,
    /,
) -> tuple[Array, Array, bool]:
    """Audit Durrleman butterfly density g(k) >= 0 along the strike axis."""
    if log_moneyness is None:
        return (
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.all(jnp.isfinite(total_variance)),
            False,
        )
    k_grid = jnp.asarray(log_moneyness, dtype=jnp.float64)
    num_strikes = total_variance.shape[2]
    if k_grid.shape != (num_strikes,):
        raise ValueError(
            f"log_moneyness must have shape {(num_strikes,)}; got {k_grid.shape}."
        )
    k_grid = eqx.error_if(
        k_grid,
        jnp.any(~jnp.isfinite(k_grid))
        | (
            jnp.any(jnp.diff(k_grid) <= 0.0)
            if num_strikes > 1
            else jnp.asarray(False, dtype=jnp.bool_)
        ),
        "log_moneyness must be finite and strictly increasing.",
    )
    if num_strikes < 3:
        return (
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.all(jnp.isfinite(total_variance)),
            False,
        )
    h_minus = k_grid[1:-1] - k_grid[:-2]
    h_plus = k_grid[2:] - k_grid[1:-1]
    h_sum = h_minus + h_plus
    w_prev = total_variance[:, :, :-2]
    w_mid = total_variance[:, :, 1:-1]
    w_next = total_variance[:, :, 2:]
    dw = (
        (-h_plus / (h_minus * h_sum))[None, None, :] * w_prev
        + ((h_plus - h_minus) / (h_minus * h_plus))[None, None, :] * w_mid
        + (h_minus / (h_plus * h_sum))[None, None, :] * w_next
    )
    d2w = (
        (2.0 / (h_minus * h_sum))[None, None, :] * w_prev
        - (2.0 / (h_minus * h_plus))[None, None, :] * w_mid
        + (2.0 / (h_plus * h_sum))[None, None, :] * w_next
    )
    safe_w = jnp.maximum(w_mid, jnp.finfo(jnp.float64).tiny)
    k_mid = k_grid[None, None, 1:-1]
    durrleman_g = (
        (1.0 - (k_mid * dw) / (2.0 * safe_w)) ** 2
        - 0.25 * (dw**2) * (1.0 / safe_w + 0.25)
        + 0.5 * d2w
    )
    max_violation = jnp.maximum(jnp.max(-durrleman_g), 0.0)
    passed = jnp.all(jnp.isfinite(durrleman_g)) & (max_violation <= butterfly_tolerance)
    return max_violation, passed, True


@checked
def complete_volatility_cube_tt(
    plan: VolatilityCubeCompletionPlan,
    observed_cube: ArrayLike,
    observed_mask: ArrayLike,
    expiries: ArrayLike,
    /,
    *,
    weights: ArrayLike | None = None,
    holdout_mask: ArrayLike | None = None,
    log_moneyness: ArrayLike | None = None,
    pricing_law: PricingLaw | None = None,
) -> VolatilityCubeCompletionResult:
    """Complete a sparse 3D (underlying x expiry x strike) implied-vol cube via TT.

    Supply ``log_moneyness`` to run Durrleman butterfly convexity auditing along the
    strike axis in addition to positivity and calendar total-variance monotonicity.
    Supply ``pricing_law`` to bind the completed cube to a ``PricingLaw`` identity;
    omitting it produces an unbound candidate (``pricing_law_id == ""``).
    """
    cube = jnp.asarray(observed_cube, dtype=jnp.float64)
    mask = jnp.asarray(observed_mask, dtype=jnp.bool_)
    expiry_times = jnp.asarray(expiries, dtype=jnp.float64)
    if cube.shape != plan.cube_shape or mask.shape != plan.cube_shape:
        raise ValueError(
            f"observed_cube and observed_mask must have shape {plan.cube_shape}."
        )
    if expiry_times.shape != (plan.cube_shape[1],):
        raise ValueError(
            f"expiries must have shape {(plan.cube_shape[1],)}; got {expiry_times.shape}."
        )
    expiry_times = eqx.error_if(
        expiry_times,
        jnp.any(~jnp.isfinite(expiry_times))
        | jnp.any(expiry_times <= 0.0)
        | (
            jnp.any(jnp.diff(expiry_times) <= 0.0)
            if expiry_times.shape[0] > 1
            else jnp.asarray(False, dtype=jnp.bool_)
        ),
        "expiries must be finite, strictly positive, and strictly increasing.",
    )
    weight_cube = (
        jnp.ones(plan.cube_shape, dtype=jnp.float64)
        if weights is None
        else jnp.asarray(weights, dtype=jnp.float64)
    )
    if weight_cube.shape != plan.cube_shape:
        raise ValueError(f"weights must have shape {plan.cube_shape}.")
    hold_mask_array = (
        None if holdout_mask is None else jnp.asarray(holdout_mask, dtype=jnp.bool_)
    )
    train_indices, holdout_indices = _split_observed_and_holdout(
        mask, hold_mask_array, plan.holdout_fraction
    )
    train_values = cube[train_indices[:, 0], train_indices[:, 1], train_indices[:, 2]]
    train_weights = weight_cube[
        train_indices[:, 0], train_indices[:, 1], train_indices[:, 2]
    ]
    holdout_values = cube[
        holdout_indices[:, 0], holdout_indices[:, 1], holdout_indices[:, 2]
    ]
    holdout_weights = weight_cube[
        holdout_indices[:, 0], holdout_indices[:, 1], holdout_indices[:, 2]
    ]
    train_values = eqx.error_if(
        train_values,
        jnp.any(~jnp.isfinite(train_values)) | jnp.any(train_values <= 0.0),
        "Observed implied volatilities must be finite and strictly positive.",
    )
    holdout_values = eqx.error_if(
        holdout_values,
        jnp.any(~jnp.isfinite(holdout_values)) | jnp.any(holdout_values <= 0.0),
        "Holdout implied volatilities must be finite and strictly positive.",
    )
    completion_plan = TensorCompletionPlan(
        plan.cube_shape,
        max_rank=plan.max_rank,
        sweeps=plan.sweeps,
        relative_tolerance=plan.relative_tolerance,
        regularization=plan.regularization,
        max_local_unknowns=plan.max_local_unknowns,
    )
    completion = weighted_tensor_completion(
        completion_plan,
        train_indices,
        train_values,
        train_weights,
        holdout_indices,
        holdout_values,
        holdout_weights,
    )
    completed_cube = completion.tensor.to_dense(max_entries=prod(plan.cube_shape))
    rounded = completion.tensor.round(
        max_ranks=plan.max_rank, relative_tolerance=plan.relative_tolerance
    )
    min_vol = jnp.min(completed_cube)
    positivity_violation = jnp.maximum(plan.positivity_floor - min_vol, 0.0)
    positivity_passed = jnp.all(jnp.isfinite(completed_cube)) & (
        min_vol >= plan.positivity_floor
    )
    total_variance = (completed_cube**2) * expiry_times[None, :, None]
    if plan.cube_shape[1] > 1:
        calendar_diff = jnp.diff(total_variance, axis=1)
        max_cal_violation = jnp.maximum(jnp.max(-calendar_diff), 0.0)
        calendar_passed = jnp.all(jnp.isfinite(calendar_diff)) & (
            max_cal_violation <= plan.calendar_tolerance
        )
    else:
        max_cal_violation = jnp.asarray(0.0, dtype=jnp.float64)
        calendar_passed = jnp.all(jnp.isfinite(total_variance))
    max_butterfly_violation, butterfly_passed, butterfly_audited = (
        _audit_cube_butterfly_convexity(
            total_variance, log_moneyness, plan.butterfly_tolerance
        )
    )
    arbitrage_free = positivity_passed & calendar_passed & butterfly_passed
    return VolatilityCubeCompletionResult(
        completed_cube=completed_cube,
        tensor=completion.tensor,
        completion_result=completion,
        training_rmse=completion.evidence.training_weighted_root_mean_square_errors[-1],
        holdout_rmse=completion.evidence.holdout_weighted_root_mean_square_errors[-1],
        holdout_relative_error=completion.evidence.holdout_relative_error_estimator,
        observed_ranks=completion.tensor.ranks,
        effective_ranks=rounded.evidence.selected_ranks,
        minimum_volatility=min_vol,
        positivity_violation=positivity_violation,
        positivity_passed=positivity_passed,
        max_calendar_violation=max_cal_violation,
        calendar_monotonicity_passed=calendar_passed,
        max_butterfly_violation=max_butterfly_violation,
        butterfly_convexity_passed=butterfly_passed,
        arbitrage_free=arbitrage_free,
        converged=completion.converged,
        butterfly_audited=butterfly_audited,
        observed_count=train_indices.shape[0],
        holdout_count=holdout_indices.shape[0],
        plan=plan,
        pricing_law_id="" if pricing_law is None else pricing_law.law_id,
        candidate_only=True,
        live_trading=False,
    )


__all__ = [
    "TensorApproximation",
    "TensorCausalityEvidence",
    "TensorIndependentValidation",
    "TensorPDEKind",
    "TensorPDEValuationPlan",
    "TensorPDEValuationResult",
    "TensorRankEvidence",
    "TensorResourceEvidence",
    "TensorRoute",
    "TensorSupportEvidence",
    "TensorTimeScheme",
    "TensorValuationApplicability",
    "TensorValuationCandidate",
    "TensorValuationEvidence",
    "TerminalProjectionMethod",
    "VolatilityCubeCompletionPlan",
    "VolatilityCubeCompletionResult",
    "assess_tensor_valuation_candidate",
    "complete_volatility_cube_tt",
    "solve_tensor_pde_valuation",
    "tensor_independent_validation",
    "tensor_rank_evidence",
]
