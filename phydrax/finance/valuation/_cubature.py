#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Recombined Lyons--Victoir Wiener cubature valuation and smooth AAD Greeks."""

from __future__ import annotations

from collections.abc import Callable
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._polynomial._gaussian_cubature import GaussianCubatureFamily
from ..._polynomial._orthogonal import (
    legendre_rule_data,
    standard_normal_hermite_rule_data,
)
from ..._polynomial._total_degree import TotalDegreePolynomialFeatures
from ..._strict import StrictModule
from ..._validation import (
    finite_real_scalar,
    nonnegative_integer,
    positive_integer,
)
from ...coresets import moment_recombine, MomentRecombination
from ...integration._rules import GaussianCubatureRule
from ...linalg import (
    DenseLinearOperator,
    DensePropertyVerificationPolicy,
    DenseQR,
    DifferentiationPolicy,
    FactorizationPolicy,
    factorize,
    LeastSquaresProblem,
    LinearSolvePolicy,
    solve as solve_linear,
    verify_dense_properties,
)
from ...stochastic._cubature_path import (
    straight_wiener_cubature_path,
    WienerCubaturePathData,
)
from ...typing import checked, parse
from ..core._evidence import FinanceEvidenceBinding
from ..core._laws import PricingLaw
from ._types import ValuationEvidence, ValuationResult, ValuationStatus


type CubatureRecombinationMode = Literal["none", "moment_recombine"]
type CubatureTerminalSmoothing = Literal["none", "gaussian_kernel"]
type _CustomStepFn = Callable[[Array, Array, Array, Array], Array]
type _RecombineStepCarry = tuple[Array, Array, Array]
type _RecombineStepOutput = tuple[
    Array, Array, Array, Array, Array, Array, Array, Array, Array
]

_DEFAULT_CUBATURE_PATH_BYTES = 64 * 1024**2
_DEFAULT_MAXIMUM_EXPANDED_PARTICLES = 65_536
_DEFAULT_MAXIMUM_QUADRATURE_POINTS = 65_536


def _positive_real(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return resolved


def _nonnegative_real(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return resolved


def _open_unit_interval(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if not 0.0 < resolved < 1.0:
        raise ValueError(f"{name} must lie strictly between zero and one.")
    return resolved


def _default_cubature_evidence(
    law_id: str,
    plan_id: str,
    path_id: str,
    /,
) -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (canonical_fingerprint({"kind": "cubature-data-evidence", "law_id": law_id}),),
        (canonical_fingerprint({"kind": "cubature-model-evidence", "plan_id": plan_id}),),
        (
            canonical_fingerprint(
                {"kind": "cubature-numerical-evidence", "path_id": path_id}
            ),
        ),
        (
            canonical_fingerprint(
                {
                    "kind": "cubature-use-evidence",
                    "support_tier": "candidate",
                    "live_trading": False,
                }
            ),
        ),
    )


def _tensor_hermite_wiener_paths(
    noise_dimension: int,
    gaussian_degree: int,
    signature_degree: int,
    maximum_path_bytes: int,
    /,
) -> WienerCubaturePathData:
    order = max(2, (gaussian_degree + 1) // 2 + 1)
    exact_degree = 2 * order - 1
    point_capacity = maximum_path_bytes // (
        np.dtype(np.float64).itemsize * (noise_dimension + 1)
    )
    if order**noise_dimension > max(point_capacity, 1):
        raise ValueError(
            "Tensor Gauss--Hermite cubature path count exceeds maximum_path_bytes."
        )
    axis_rule = standard_normal_hermite_rule_data(order)
    axis_nodes = np.asarray(axis_rule.nodes, dtype=np.float64)
    axis_weights = np.asarray(axis_rule.weights, dtype=np.float64)
    mesh = np.meshgrid(*(axis_nodes for _ in range(noise_dimension)), indexing="ij")
    points = np.stack(mesh, axis=-1).reshape((-1, noise_dimension))
    weight_axes = np.meshgrid(
        *(axis_weights for _ in range(noise_dimension)),
        indexing="ij",
        sparse=True,
    )
    weights = np.ones((order,) * noise_dimension, dtype=np.float64)
    for factor in weight_axes:
        weights = weights * factor
    return WienerCubaturePathData(
        points[:, None, :],
        np.asarray([1.0], dtype=np.float64),
        weights.reshape((-1,)),
        gaussian_degree=exact_degree,
        signature_degree=signature_degree,
        family="straight-tensor-hermite",
        source_rule_id=f"{axis_rule.rule_id}:tensor:{noise_dimension}:{order}",
        maximum_path_bytes=maximum_path_bytes,
    )


def prepare_wiener_cubature_paths(
    noise_dimension: int,
    *,
    signature_degree: int = 3,
    gaussian_degree: int = 3,
    family: GaussianCubatureFamily = "auto",
    maximum_path_bytes: int = _DEFAULT_CUBATURE_PATH_BYTES,
) -> WienerCubaturePathData:
    """Prepare certified Lyons--Victoir straight Wiener cubature path controls."""
    dimension = positive_integer(noise_dimension, "noise_dimension")
    sig_degree = positive_integer(signature_degree, "signature_degree")
    gauss_degree = positive_integer(gaussian_degree, "gaussian_degree")
    byte_cap = positive_integer(maximum_path_bytes, "maximum_path_bytes")
    resolved_family = parse(family, GaussianCubatureFamily, "family")
    if sig_degree > gauss_degree:
        raise ValueError("signature_degree cannot exceed gaussian_degree.")
    if sig_degree >= 4:
        raise ValueError(
            "1-segment straight Wiener cubature paths support at most signature_degree=3 "
            f"(got signature_degree={sig_degree} for noise_dimension={dimension}); "
            "provide multi-segment fitted cubature_paths for higher signature degrees."
        )
    if gauss_degree <= 5:
        rule = GaussianCubatureRule(
            dimension,
            gauss_degree,
            family=resolved_family,
            maximum_rule_bytes=byte_cap,
        )
        if rule.exact_degree == sig_degree:
            return straight_wiener_cubature_path(
                rule.prepared,
                maximum_path_bytes=byte_cap,
            )
        return WienerCubaturePathData(
            np.asarray(rule.prepared.points, dtype=np.float64)[:, None, :],
            np.asarray([1.0], dtype=np.float64),
            np.asarray(rule.prepared.weights, dtype=np.float64),
            gaussian_degree=rule.exact_degree,
            signature_degree=sig_degree,
            family=f"straight-{rule.family}",
            source_rule_id=rule.rule_id,
            maximum_path_bytes=byte_cap,
        )
    match resolved_family:
        case "auto" | "tensor-hermite":
            return _tensor_hermite_wiener_paths(
                dimension,
                gauss_degree,
                sig_degree,
                byte_cap,
            )
        case (
            "stroud-secrest-3-1"
            | "hadamard-3"
            | "stroud-secrest-5-2"
            | "stroud-secrest-5-3"
        ):
            raise ValueError(
                "gaussian_degree above five supports only family='auto' or 'tensor-hermite'."
            )
        case _:
            assert_never(resolved_family)


@final
class CubatureValuationPlan(StrictModule):
    """Immutable Q-law plan for recombined Lyons--Victoir Wiener cubature."""

    pricing_law: PricingLaw = eqx.field(static=True)
    time_steps: int = eqx.field(static=True)
    recombination_mode: CubatureRecombinationMode = eqx.field(static=True)
    recombination_degree: int = eqx.field(static=True)
    signature_degree: int = eqx.field(static=True)
    gaussian_degree: int = eqx.field(static=True)
    terminal_smoothing: CubatureTerminalSmoothing = eqx.field(static=True)
    terminal_kernel_fraction: float = eqx.field(static=True)
    quadrature_nodes_per_axis: int = eqx.field(static=True)
    quadrature_sigma_radius: float = eqx.field(static=True)
    maximum_expanded_particles: int = eqx.field(static=True)
    maximum_quadrature_points: int = eqx.field(static=True)
    maximum_moment_error: float = eqx.field(static=True)
    compute_greeks: bool = eqx.field(static=True)
    compute_vega: bool = eqx.field(static=True)
    recombination_method: MomentRecombination
    support_tier: Literal["candidate"] = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        pricing_law: PricingLaw,
        /,
        *,
        time_steps: int = 4,
        recombination_mode: CubatureRecombinationMode = "moment_recombine",
        recombination_degree: int = 6,
        signature_degree: int = 3,
        gaussian_degree: int = 5,
        terminal_smoothing: CubatureTerminalSmoothing = "none",
        terminal_kernel_fraction: float = 0.4,
        quadrature_nodes_per_axis: int = 40,
        quadrature_sigma_radius: float = 6.5,
        maximum_expanded_particles: int = _DEFAULT_MAXIMUM_EXPANDED_PARTICLES,
        maximum_quadrature_points: int = _DEFAULT_MAXIMUM_QUADRATURE_POINTS,
        maximum_moment_error: float = 1.0e-9,
        compute_greeks: bool = True,
        compute_vega: bool = False,
        recombination_method: MomentRecombination | None = None,
    ) -> None:
        steps = positive_integer(time_steps, "time_steps")
        mode = parse(recombination_mode, CubatureRecombinationMode, "recombination_mode")
        recomb_deg = nonnegative_integer(recombination_degree, "recombination_degree")
        sig_deg = positive_integer(signature_degree, "signature_degree")
        gauss_deg = positive_integer(gaussian_degree, "gaussian_degree")
        if sig_deg > gauss_deg:
            raise ValueError("signature_degree cannot exceed gaussian_degree.")
        smoothing = parse(
            terminal_smoothing,
            CubatureTerminalSmoothing,
            "terminal_smoothing",
        )
        kernel_fraction = _open_unit_interval(
            terminal_kernel_fraction,
            "terminal_kernel_fraction",
        )
        if smoothing == "gaussian_kernel" and steps < 2:
            raise ValueError(
                "terminal_smoothing='gaussian_kernel' requires time_steps >= 2."
            )
        quad_nodes = positive_integer(
            quadrature_nodes_per_axis,
            "quadrature_nodes_per_axis",
        )
        quad_radius = _positive_real(quadrature_sigma_radius, "quadrature_sigma_radius")
        max_expanded = positive_integer(
            maximum_expanded_particles,
            "maximum_expanded_particles",
        )
        max_quad = positive_integer(
            maximum_quadrature_points,
            "maximum_quadrature_points",
        )
        moment_tol = _nonnegative_real(maximum_moment_error, "maximum_moment_error")
        method = (
            MomentRecombination()
            if recombination_method is None
            else recombination_method
        )
        if not isinstance(compute_greeks, bool) or not isinstance(compute_vega, bool):
            raise TypeError("compute_greeks and compute_vega must be booleans.")
        self.pricing_law = pricing_law
        self.time_steps = steps
        self.recombination_mode = mode
        self.recombination_degree = recomb_deg
        self.signature_degree = sig_deg
        self.gaussian_degree = gauss_deg
        self.terminal_smoothing = smoothing
        self.terminal_kernel_fraction = kernel_fraction
        self.quadrature_nodes_per_axis = quad_nodes
        self.quadrature_sigma_radius = quad_radius
        self.maximum_expanded_particles = max_expanded
        self.maximum_quadrature_points = max_quad
        self.maximum_moment_error = moment_tol
        self.compute_greeks = compute_greeks
        self.compute_vega = compute_vega
        self.recombination_method = method
        self.support_tier = "candidate"
        self.candidate_only = True
        self.live_trading = False
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finance-cubature-valuation-plan",
                "pricing_law_id": pricing_law.law_id,
                "measure_id": pricing_law.measure_id,
                "numeraire_id": pricing_law.numeraire_id,
                "time_steps": steps,
                "recombination_mode": mode,
                "recombination_degree": recomb_deg,
                "signature_degree": sig_deg,
                "gaussian_degree": gauss_deg,
                "terminal_smoothing": smoothing,
                "terminal_kernel_fraction": kernel_fraction,
                "quadrature_nodes_per_axis": quad_nodes,
                "quadrature_sigma_radius": quad_radius,
                "maximum_expanded_particles": max_expanded,
                "maximum_quadrature_points": max_quad,
                "maximum_moment_error": moment_tol,
                "compute_greeks": compute_greeks,
                "compute_vega": compute_vega,
                "rcond": method.rcond,
                "tree_reduction_factor": method.tree_reduction_factor,
                "support_tier": "candidate",
                "live_trading": False,
            }
        )


@final
class CubatureRecombinationEvidence(StrictModule):
    """Per-step compression and moment evidence, including lost propagation mass."""

    expanded_counts: Array
    compressed_counts: Array
    compression_ratios: Array
    numerical_ranks: Array
    mass_errors: Array
    moment_residuals: Array
    minimum_weights: Array
    step_valid: Array
    recombination_applied: Array
    max_moment_residual: Array
    max_compression_ratio: Array
    all_valid: Array
    recombination_mode: CubatureRecombinationMode = eqx.field(static=True)
    recombination_degree: int = eqx.field(static=True)
    feature_count: int = eqx.field(static=True)
    retained_capacity: int = eqx.field(static=True)
    expanded_capacity: int = eqx.field(static=True)

    @property
    def expanded_count(self) -> Array:
        return self.expanded_counts[-1]

    @property
    def compressed_count(self) -> Array:
        return self.compressed_counts[-1]


@final
class CubatureValuationResult(StrictModule):
    """Candidate-only recombined Wiener cubature price, AAD Greeks, and evidence."""

    price: Array
    delta: Array | None
    gamma: Array | None
    vega: Array | None
    terminal_spots: Array
    terminal_weights: Array
    terminal_mask: Array
    valuation: ValuationResult
    recombination: CubatureRecombinationEvidence
    valid: Array
    pricing_law: PricingLaw = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    path_id: str = eqx.field(static=True)
    support_tier: Literal["candidate"] = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.valid & self.valuation.successful


def _validate_market_arrays(
    initial_spots: ArrayLike,
    volatilities: ArrayLike,
    rate: ArrayLike,
    maturity: ArrayLike,
    dividend_yields: ArrayLike | None,
    correlation: ArrayLike | None,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    spots = jnp.atleast_1d(jnp.asarray(initial_spots, dtype=jnp.float64))
    vols = jnp.atleast_1d(jnp.asarray(volatilities, dtype=jnp.float64))
    if spots.ndim != 1 or spots.shape[0] < 1:
        raise ValueError("initial_spots must be a non-empty scalar or 1D vector.")
    asset_count = spots.shape[0]
    if vols.shape != (asset_count,):
        raise ValueError("volatilities must align with initial_spots.")
    rate_ = jnp.asarray(rate, dtype=jnp.float64)
    maturity_ = jnp.asarray(maturity, dtype=jnp.float64)
    if rate_.shape != () or maturity_.shape != ():
        raise ValueError("rate and maturity must be real scalars.")
    divs = (
        jnp.zeros((asset_count,), dtype=jnp.float64)
        if dividend_yields is None
        else jnp.atleast_1d(jnp.asarray(dividend_yields, dtype=jnp.float64))
    )
    if divs.shape != (asset_count,):
        raise ValueError("dividend_yields must align with initial_spots.")
    corr = (
        jnp.eye(asset_count, dtype=jnp.float64)
        if correlation is None
        else jnp.asarray(correlation, dtype=jnp.float64)
    )
    if corr.shape != (asset_count, asset_count):
        raise ValueError("correlation must have shape (asset_count, asset_count).")
    sym_tol = jnp.asarray(1.0e-10, dtype=jnp.float64)
    corr_sym = 0.5 * (corr + corr.T)
    corr_evidence = verify_dense_properties(
        corr_sym,
        policy=DensePropertyVerificationPolicy(require_positive_definite=True),
    )
    corr_factor = factorize(
        DenseLinearOperator(corr_evidence.matrix, properties=corr_evidence.properties),
        FactorizationPolicy("cholesky"),
    )
    chol_corr = jnp.asarray(corr_factor.prepared_solve.state.factor, dtype=jnp.float64)
    corr_valid = (
        jnp.all(jnp.isfinite(corr))
        & corr_evidence.successful
        & (corr_factor.rank() == asset_count)
        & jnp.all(jnp.isfinite(chol_corr))
        & jnp.all(jnp.abs(corr - corr.T) <= sym_tol)
        & jnp.all(jnp.abs(jnp.diag(corr) - 1.0) <= sym_tol)
    )
    inputs_valid = (
        jnp.all(jnp.isfinite(spots) & (spots > 0.0))
        & jnp.all(jnp.isfinite(vols) & (vols > 0.0))
        & jnp.isfinite(rate_)
        & jnp.isfinite(maturity_)
        & (maturity_ > 0.0)
        & jnp.all(jnp.isfinite(divs))
        & corr_valid
    )
    return spots, vols, rate_, maturity_, divs, chol_corr, inputs_valid


def _gbm_step_log_states(
    log_states: Array,
    vols: Array,
    rate: Array,
    divs: Array,
    chol_corr: Array,
    increments: Array,
    segment_widths: Array,
    dt: Array,
    /,
) -> Array:
    cov_chol = vols[:, None] * chol_corr
    drift = rate - divs - 0.5 * vols * vols
    total_width = jnp.sum(segment_widths)
    total_noise = jnp.sum(increments, axis=1)
    correlated_noise = ein.contract("pd,ad->pa", total_noise, cov_chol)
    deltas = drift[None, :] * (dt * total_width) + jnp.sqrt(dt) * correlated_noise
    return log_states[:, None, :] + deltas[None, :, :]


def _evaluate_smooth_monomials(
    points: Array,
    weights: Array,
    exponents: Array,
    degree: int,
    /,
) -> Array:
    """Evaluate standardized total-degree monomials via multiplication (C^inf at 0)."""
    feature_count = exponents.shape[0]
    if feature_count == 0:
        return jnp.zeros((points.shape[0], 0), dtype=points.dtype)
    center = ein.contract("n,nd->d", weights, points)
    centered = points - center[None, :]
    variance = ein.contract("n,nd->d", weights, centered * centered)
    floor = jnp.asarray(jnp.finfo(points.dtype).eps * 64.0, dtype=points.dtype)
    floor_sq = floor * floor
    safe_variance = jnp.where(variance > floor_sq, variance, 1.0)
    safe_scale = jnp.where(variance > floor_sq, jnp.sqrt(safe_variance), 1.0)
    standardized = centered / safe_scale[None, :]
    # Build integer powers [x^0, x^1, ..., x^degree] by multiplication so 0**0/0**1 never
    # enter second-order autodiff (jax.hessian).
    powers_list = [jnp.ones_like(standardized)]
    current = jnp.ones_like(standardized)
    for _ in range(degree):
        current = current * standardized
        powers_list.append(current)
    powers_nkd = jnp.swapaxes(jnp.stack(powers_list, axis=0), 0, 1)
    dim_indices = jnp.arange(points.shape[1], dtype=jnp.int32)[None, :]
    selected_powers = powers_nkd[:, exponents, dim_indices]
    return jnp.prod(selected_powers, axis=-1)


def _surrogate_recombined_weights(
    feature_values: Array,
    expanded_weights: Array,
    selected_indices: Array,
    selected_mask: Array,
    primal_log_weights: Array,
    /,
) -> Array:
    augmented = jnp.concatenate(
        (
            jnp.ones((feature_values.shape[0], 1), dtype=feature_values.dtype),
            feature_values,
        ),
        axis=1,
    )
    selected_features = augmented[selected_indices]
    retained_count = selected_features.shape[0]
    # Solve the rectangular moment system A_act^T w = m directly via Householder QR
    # without squaring the condition number in normal equations. Appending diag(~mask)
    # sets inactive weights to zero while preserving full column rank for AAD.
    active_design = jnp.where(selected_mask[None, :], selected_features.T, 0.0)
    inactive_diag = jnp.diag((~selected_mask).astype(selected_features.dtype))
    augmented_design = jnp.concatenate((active_design, inactive_diag), axis=0)
    target_moments = ein.contract("n,nk->k", expanded_weights, augmented)
    augmented_rhs = jnp.concatenate(
        (
            target_moments,
            jnp.zeros((retained_count,), dtype=selected_features.dtype),
        ),
        axis=0,
    )
    solve_result = solve_linear(
        LeastSquaresProblem(DenseLinearOperator(augmented_design)),
        augmented_rhs,
        policy=LinearSolvePolicy(
            DenseQR(),
            differentiation=DifferentiationPolicy("mathematical"),
        ),
    )
    surrogate = jnp.where(
        selected_mask,
        jnp.asarray(solve_result.value, dtype=selected_features.dtype),
        0.0,
    )
    stopped_log_w = jax.lax.stop_gradient(
        jnp.where(selected_mask, primal_log_weights, 0.0)
    )
    primal = jnp.where(selected_mask, jnp.exp(stopped_log_w), 0.0)
    return jax.lax.stop_gradient(primal - surrogate) + surrogate


def _direct_retained_step(
    safe_points: Array,
    weights: Array,
    expanded_mask: Array,
    expanded_count: Array,
    expansion_valid: Array,
    lost_mass: Array,
    retained_capacity: int,
    /,
) -> tuple[_RecombineStepCarry, _RecombineStepOutput]:
    direct_indices = jnp.nonzero(
        expanded_mask,
        size=retained_capacity,
        fill_value=0,
    )[0]
    direct_mask = jnp.arange(retained_capacity, dtype=jnp.int32) < expanded_count
    direct_points = safe_points[direct_indices]
    direct_weights = jnp.where(direct_mask, weights[direct_indices], 0.0)
    mass_err = lost_mass + jnp.abs(jnp.sum(direct_weights) - jnp.sum(weights))
    min_w = jnp.min(
        jnp.where(direct_mask, direct_weights, jnp.inf),
        initial=jnp.inf,
    )
    step_ok = (
        expansion_valid
        & (expanded_count > 0)
        & jnp.all(jnp.where(direct_mask[:, None], jnp.isfinite(direct_points), True))
    )
    output: _RecombineStepOutput = (
        expanded_count,
        expanded_count,
        jnp.asarray(1.0, dtype=jnp.float64),
        expanded_count,
        mass_err.astype(jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
        min_w.astype(jnp.float64),
        step_ok,
        jnp.asarray(False, dtype=jnp.bool_),
    )
    return (direct_points, direct_weights, direct_mask), output


def _recombine_retained_step(
    safe_points: Array,
    weights: Array,
    expanded_mask: Array,
    expanded_count: Array,
    expansion_valid: Array,
    lost_mass: Array,
    features: TotalDegreePolynomialFeatures,
    plan: CubatureValuationPlan,
    /,
) -> tuple[_RecombineStepCarry, _RecombineStepOutput]:
    tiny = jnp.finfo(jnp.float64).tiny
    feature_values = _evaluate_smooth_monomials(
        safe_points,
        weights,
        features.exponents,
        features.degree,
    )
    stopped_log_weights = jax.lax.stop_gradient(
        jnp.where(
            expanded_mask,
            jnp.log(jnp.maximum(weights, tiny)),
            -jnp.inf,
        )
    )
    selection = moment_recombine(
        jax.lax.stop_gradient(feature_values),
        plan.recombination_method,
        log_weights=stopped_log_weights,
        mask=expanded_mask,
    )
    selected_indices = jax.lax.stop_gradient(selection.indices)
    selected_mask = jax.lax.stop_gradient(selection.mask)
    selected_points = safe_points[selected_indices]
    selected_weights = _surrogate_recombined_weights(
        feature_values,
        weights,
        selected_indices,
        selected_mask,
        selection.log_weights,
    )
    selected_weights = jnp.where(selected_mask, selected_weights, 0.0)
    diag = jax.tree_util.tree_map(jax.lax.stop_gradient, selection.diagnostics)
    compressed_count = diag.active_points.astype(jnp.int32)
    ratio = expanded_count.astype(jnp.float64) / jnp.maximum(
        compressed_count.astype(jnp.float64),
        1.0,
    )
    step_ok = (
        expansion_valid
        & diag.valid
        & (diag.max_moment_error <= plan.maximum_moment_error)
        & jnp.all(jnp.where(selected_mask[:, None], jnp.isfinite(selected_points), True))
    )
    output: _RecombineStepOutput = (
        expanded_count,
        compressed_count,
        ratio,
        diag.numerical_rank.astype(jnp.int32),
        (lost_mass + diag.mass_error).astype(jnp.float64),
        diag.max_moment_error.astype(jnp.float64),
        diag.minimum_weight.astype(jnp.float64),
        step_ok,
        jnp.asarray(True, dtype=jnp.bool_),
    )
    return (selected_points, selected_weights, selected_mask), output


def _propagate_recombined(
    initial_log_spots: Array,
    vols: Array,
    rate: Array,
    divs: Array,
    chol_corr: Array,
    dt_step: Array,
    cubature_steps: int,
    paths: WienerCubaturePathData,
    features: TotalDegreePolynomialFeatures,
    plan: CubatureValuationPlan,
    custom_step: _CustomStepFn | None,
    /,
) -> tuple[Array, Array, Array, _RecombineStepOutput]:
    asset_count = initial_log_spots.shape[0]
    path_count = paths.path_count
    retained_capacity = features.feature_count + 1
    expanded_capacity = retained_capacity * path_count
    increments = jnp.asarray(paths.increments, dtype=jnp.float64)
    segment_widths = jnp.asarray(paths.segment_widths, dtype=jnp.float64)
    path_weights = jnp.asarray(paths.weights, dtype=jnp.float64)

    init_points = (
        jnp.zeros((retained_capacity, asset_count), dtype=jnp.float64)
        .at[0]
        .set(initial_log_spots)
    )
    init_weights = jnp.zeros((retained_capacity,), dtype=jnp.float64).at[0].set(1.0)
    init_mask = jnp.zeros((retained_capacity,), dtype=jnp.bool_).at[0].set(True)

    def one_step(
        carry: _RecombineStepCarry,
        _step_input: None,
    ) -> tuple[_RecombineStepCarry, _RecombineStepOutput]:
        source_points, source_weights, source_mask = carry
        if custom_step is None:
            propagated = _gbm_step_log_states(
                source_points,
                vols,
                rate,
                divs,
                chol_corr,
                increments,
                segment_widths,
                dt_step,
            )
        else:
            propagated = jnp.asarray(
                custom_step(source_points, increments, segment_widths, dt_step),
                dtype=jnp.float64,
            )
        expanded_points = propagated.reshape((expanded_capacity, asset_count))
        active_children = jnp.repeat(source_mask, path_count)
        raw_expanded_weights = (source_weights[:, None] * path_weights[None, :]).reshape(
            (expanded_capacity,)
        )
        finite_states = jnp.all(jnp.isfinite(expanded_points), axis=1)
        weighted_children = active_children & (raw_expanded_weights > 0.0)
        lost_mass = jnp.sum(
            jnp.where(weighted_children & ~finite_states, raw_expanded_weights, 0.0)
        )
        expanded_mask = weighted_children & finite_states
        masked_weights = jnp.where(expanded_mask, raw_expanded_weights, 0.0)
        total_weight = jnp.sum(masked_weights)
        expansion_valid = (
            (lost_mass == 0.0)
            & jnp.isfinite(total_weight)
            & (total_weight > 0.0)
            & jnp.all(jnp.isfinite(masked_weights))
        )
        safe_total = jnp.where(total_weight > 0.0, total_weight, 1.0)
        weights = masked_weights / safe_total
        safe_points = jnp.where(expanded_mask[:, None], expanded_points, 0.0)
        expanded_count = jnp.sum(expanded_mask, dtype=jnp.int32)
        return jax.lax.cond(
            expanded_count > retained_capacity,
            lambda: _recombine_retained_step(
                safe_points,
                weights,
                expanded_mask,
                expanded_count,
                expansion_valid,
                lost_mass,
                features,
                plan,
            ),
            lambda: _direct_retained_step(
                safe_points,
                weights,
                expanded_mask,
                expanded_count,
                expansion_valid,
                lost_mass,
                retained_capacity,
            ),
        )

    (final_points, final_weights, final_mask), history = jax.lax.scan(
        one_step,
        (init_points, init_weights, init_mask),
        None,
        length=cubature_steps,
    )
    return final_points, final_weights, final_mask, history


def _propagate_unrecombined(
    initial_log_spots: Array,
    vols: Array,
    rate: Array,
    divs: Array,
    chol_corr: Array,
    dt_step: Array,
    cubature_steps: int,
    paths: WienerCubaturePathData,
    custom_step: _CustomStepFn | None,
    /,
) -> tuple[Array, Array, Array, _RecombineStepOutput]:
    asset_count = initial_log_spots.shape[0]
    path_count = paths.path_count
    increments = jnp.asarray(paths.increments, dtype=jnp.float64)
    segment_widths = jnp.asarray(paths.segment_widths, dtype=jnp.float64)
    path_weights = jnp.asarray(paths.weights, dtype=jnp.float64)

    points = initial_log_spots[None, :]
    weights = jnp.ones((1,), dtype=jnp.float64)
    expanded_list: list[Array] = []
    compressed_list: list[Array] = []
    ratio_list: list[Array] = []
    rank_list: list[Array] = []
    mass_list: list[Array] = []
    moment_list: list[Array] = []
    min_w_list: list[Array] = []
    valid_list: list[Array] = []
    applied_list: list[Array] = []

    for _ in range(cubature_steps):
        if custom_step is None:
            propagated = _gbm_step_log_states(
                points,
                vols,
                rate,
                divs,
                chol_corr,
                increments,
                segment_widths,
                dt_step,
            )
        else:
            propagated = jnp.asarray(
                custom_step(points, increments, segment_widths, dt_step),
                dtype=jnp.float64,
            )
        next_count = points.shape[0] * path_count
        points = propagated.reshape((next_count, asset_count))
        weights = (weights[:, None] * path_weights[None, :]).reshape((next_count,))
        count_arr = jnp.asarray(next_count, dtype=jnp.int32)
        zero = jnp.asarray(0.0, dtype=jnp.float64)
        expanded_list.append(count_arr)
        compressed_list.append(count_arr)
        ratio_list.append(jnp.asarray(1.0, dtype=jnp.float64))
        rank_list.append(count_arr)
        mass_list.append(jnp.abs(jnp.sum(weights) - 1.0))
        moment_list.append(zero)
        min_w_list.append(jnp.min(weights))
        valid_list.append(jnp.all(jnp.isfinite(points)) & jnp.all(jnp.isfinite(weights)))
        applied_list.append(jnp.asarray(False, dtype=jnp.bool_))

    history: _RecombineStepOutput = (
        jnp.stack(expanded_list),
        jnp.stack(compressed_list),
        jnp.stack(ratio_list),
        jnp.stack(rank_list),
        jnp.stack(mass_list),
        jnp.stack(moment_list),
        jnp.stack(min_w_list),
        jnp.stack(valid_list),
        jnp.stack(applied_list),
    )
    mask = jnp.ones((points.shape[0],), dtype=jnp.bool_)
    return points, weights, mask, history


def _prepare_unit_quadrature_grid(
    asset_count: int,
    nodes_per_axis: int,
    sigma_radius: float,
    maximum_quadrature_points: int,
    /,
) -> tuple[Array, Array]:
    total_points = nodes_per_axis**asset_count
    if total_points > maximum_quadrature_points:
        raise ValueError(
            f"Terminal Gaussian kernel quadrature requires {total_points} points, "
            f"exceeding maximum_quadrature_points={maximum_quadrature_points}; "
            "use terminal_smoothing='none' for high-dimensional payoffs."
        )
    axis_rule = legendre_rule_data(nodes_per_axis, "gauss")
    axis_nodes = sigma_radius * np.asarray(axis_rule.nodes, dtype=np.float64)
    axis_weights = sigma_radius * np.asarray(axis_rule.weights, dtype=np.float64)
    mesh = np.meshgrid(*(axis_nodes for _ in range(asset_count)), indexing="ij")
    u_grid = np.stack(mesh, axis=-1).reshape((-1, asset_count))
    weight_axes = np.meshgrid(
        *(axis_weights for _ in range(asset_count)),
        indexing="ij",
        sparse=True,
    )
    u_weights = np.ones((nodes_per_axis,) * asset_count, dtype=np.float64)
    for factor in weight_axes:
        u_weights = u_weights * factor
    return (
        jnp.asarray(u_grid, dtype=jnp.float64),
        jnp.asarray(u_weights.reshape((-1,)), dtype=jnp.float64),
    )


def _evaluate_gaussian_kernel_terminal(
    log_points: Array,
    weights: Array,
    mask: Array,
    vols: Array,
    rate: Array,
    divs: Array,
    chol_corr: Array,
    dt_last: Array,
    maturity: Array,
    u_grid: Array,
    u_weights: Array,
    ref_spots: Array,
    ref_vols: Array,
    ref_rate: Array,
    ref_divs: Array,
    ref_chol_corr: Array,
    payoff: Callable[[Array], Array],
    /,
) -> Array:
    asset_count = log_points.shape[1]
    ref_cov_chol = ref_vols[:, None] * ref_chol_corr
    ref_drift = ref_rate - ref_divs - 0.5 * ref_vols * ref_vols
    ref_mean = jnp.log(ref_spots) + ref_drift * maturity
    y_grid = jax.lax.stop_gradient(
        ref_mean[None, :]
        + jnp.sqrt(maturity) * ein.contract("qd,ad->qa", u_grid, ref_cov_chol)
    )
    ref_det = jnp.prod(jnp.diag(ref_cov_chol)) * (jnp.sqrt(maturity) ** asset_count)
    y_weights = jax.lax.stop_gradient(u_weights * ref_det)
    payoff_values = jax.lax.stop_gradient(
        jnp.asarray(payoff(jnp.exp(y_grid)), dtype=jnp.float64).reshape((-1,))
    )
    cov_chol_last = jnp.sqrt(dt_last) * (vols[:, None] * chol_corr)
    drift = rate - divs - 0.5 * vols * vols
    means = log_points + drift[None, :] * dt_last
    diff = y_grid[None, :, :] - means[:, None, :]
    flat_diff = diff.reshape((-1, asset_count)).T
    whitened_t = jsp_linalg.solve_triangular(cov_chol_last, flat_diff, lower=True)
    whitened = whitened_t.T.reshape(diff.shape)
    det_last = jnp.prod(jnp.diag(cov_chol_last))
    norm_const = 1.0 / (((2.0 * jnp.pi) ** (0.5 * asset_count)) * det_last)
    pdf = norm_const * jnp.exp(-0.5 * jnp.sum(whitened * whitened, axis=-1))
    active_weights = jnp.where(mask, weights, 0.0)
    mixture_pdf = ein.contract("k,kq->q", active_weights, pdf)
    return jnp.exp(-rate * maturity) * jnp.sum(y_weights * payoff_values * mixture_pdf)


def _build_recombination_evidence(
    history: _RecombineStepOutput,
    plan: CubatureValuationPlan,
    feature_count: int,
    retained_capacity: int,
    expanded_capacity: int,
    /,
) -> CubatureRecombinationEvidence:
    (
        expanded_counts,
        compressed_counts,
        compression_ratios,
        numerical_ranks,
        mass_errors,
        moment_residuals,
        minimum_weights,
        step_valid,
        recombination_applied,
    ) = history
    return CubatureRecombinationEvidence(
        expanded_counts=expanded_counts,
        compressed_counts=compressed_counts,
        compression_ratios=compression_ratios,
        numerical_ranks=numerical_ranks,
        mass_errors=mass_errors,
        moment_residuals=moment_residuals,
        minimum_weights=minimum_weights,
        step_valid=step_valid,
        recombination_applied=recombination_applied,
        max_moment_residual=jnp.max(moment_residuals),
        max_compression_ratio=jnp.max(compression_ratios),
        all_valid=jnp.all(step_valid),
        recombination_mode=plan.recombination_mode,
        recombination_degree=plan.recombination_degree,
        feature_count=feature_count,
        retained_capacity=retained_capacity,
        expanded_capacity=expanded_capacity,
    )


def _prepare_cubature_schedule(
    plan: CubatureValuationPlan,
    asset_count: int,
    maturity: Array,
    paths: WienerCubaturePathData,
    /,
) -> tuple[
    int,
    Array,
    Array,
    tuple[Array, Array] | None,
    TotalDegreePolynomialFeatures | None,
    int,
    int,
]:
    match plan.terminal_smoothing:
        case "none":
            cubature_steps = plan.time_steps
            dt_step = maturity / float(cubature_steps)
            dt_last = jnp.asarray(0.0, dtype=jnp.float64)
            unit_quad = None
        case "gaussian_kernel":
            cubature_steps = plan.time_steps - 1
            dt_last = maturity * plan.terminal_kernel_fraction
            dt_step = (maturity - dt_last) / float(cubature_steps)
            unit_quad = _prepare_unit_quadrature_grid(
                asset_count,
                plan.quadrature_nodes_per_axis,
                plan.quadrature_sigma_radius,
                plan.maximum_quadrature_points,
            )
        case _:
            assert_never(plan.terminal_smoothing)

    match plan.recombination_mode:
        case "moment_recombine":
            features = TotalDegreePolynomialFeatures(
                asset_count,
                plan.recombination_degree,
            )
            retained_capacity = features.feature_count + 1
            expanded_capacity = retained_capacity * paths.path_count
        case "none":
            features = None
            expanded_capacity = paths.path_count**cubature_steps
            retained_capacity = expanded_capacity
        case _:
            assert_never(plan.recombination_mode)

    if expanded_capacity > plan.maximum_expanded_particles:
        raise ValueError(
            f"Cubature expansion requires {expanded_capacity} particles, "
            f"exceeding maximum_expanded_particles={plan.maximum_expanded_particles}."
        )
    return (
        cubature_steps,
        dt_step,
        dt_last,
        unit_quad,
        features,
        retained_capacity,
        expanded_capacity,
    )


@final
class _CubatureMarketData(StrictModule):
    rate: Array
    maturity: Array
    divs: Array
    chol_corr: Array
    dt_step: Array
    dt_last: Array
    unit_quad: tuple[Array, Array] | None


@final
class _CubatureRuntime(StrictModule):
    paths: WienerCubaturePathData
    features: TotalDegreePolynomialFeatures | None
    plan: CubatureValuationPlan
    payoff: Callable[[Array], Array]
    custom_step: _CustomStepFn | None
    cubature_steps: int = eqx.field(static=True)


def _propagate_and_price(
    spot_vec: Array,
    vol_vec: Array,
    ref_spots: Array,
    ref_vols: Array,
    market: _CubatureMarketData,
    runtime: _CubatureRuntime,
    /,
) -> tuple[Array, tuple[Array, Array, Array, _RecombineStepOutput]]:
    initial_log = jnp.log(spot_vec)
    if runtime.features is not None:
        log_pts, wts, msk, hist = _propagate_recombined(
            initial_log,
            vol_vec,
            market.rate,
            market.divs,
            market.chol_corr,
            market.dt_step,
            runtime.cubature_steps,
            runtime.paths,
            runtime.features,
            runtime.plan,
            runtime.custom_step,
        )
    else:
        log_pts, wts, msk, hist = _propagate_unrecombined(
            initial_log,
            vol_vec,
            market.rate,
            market.divs,
            market.chol_corr,
            market.dt_step,
            runtime.cubature_steps,
            runtime.paths,
            runtime.custom_step,
        )
    if market.unit_quad is not None:
        u_grid, u_weights = market.unit_quad
        value = _evaluate_gaussian_kernel_terminal(
            log_pts,
            wts,
            msk,
            vol_vec,
            market.rate,
            market.divs,
            market.chol_corr,
            market.dt_last,
            market.maturity,
            u_grid,
            u_weights,
            ref_spots,
            ref_vols,
            market.rate,
            market.divs,
            market.chol_corr,
            runtime.payoff,
        )
    else:
        safe_spots = jnp.where(msk[:, None], jnp.exp(log_pts), 1.0)
        payoff_vals = jnp.asarray(runtime.payoff(safe_spots), dtype=jnp.float64).reshape(
            (-1,)
        )
        value = jnp.exp(-market.rate * market.maturity) * jnp.sum(
            jnp.where(msk, wts * payoff_vals, 0.0)
        )
    return value, (log_pts, wts, msk, hist)


@eqx.filter_jit
def _execute_cubature_valuation(
    spots: Array,
    vols: Array,
    market: _CubatureMarketData,
    runtime: _CubatureRuntime,
    /,
) -> tuple[
    Array,
    Array | None,
    Array | None,
    Array | None,
    Array,
    Array,
    Array,
    _RecombineStepOutput,
]:
    def price_of_spot_vol(
        spot_vec: Array,
        vol_vec: Array,
    ) -> tuple[Array, tuple[Array, Array, Array, _RecombineStepOutput]]:
        return _propagate_and_price(
            spot_vec,
            vol_vec,
            spots,
            vols,
            market,
            runtime,
        )

    if runtime.plan.compute_greeks:

        def value_and_delta(
            spot_vec: Array,
        ) -> tuple[
            Array,
            tuple[Array, Array, tuple[Array, Array, Array, _RecombineStepOutput]],
        ]:
            (val, aux_out), delta_out = jax.value_and_grad(
                lambda s: price_of_spot_vol(s, vols),
                has_aux=True,
            )(spot_vec)
            return delta_out, (val, delta_out, aux_out)

        gamma_val, (value, delta_val, aux) = jax.jacfwd(
            value_and_delta,
            has_aux=True,
        )(spots)
    else:
        value, aux = price_of_spot_vol(spots, vols)
        delta_val = None
        gamma_val = None
    vega_val = (
        jax.grad(lambda v: price_of_spot_vol(spots, v)[0])(vols)
        if runtime.plan.compute_vega
        else None
    )
    log_pts, wts, msk, hist = aux
    return value, delta_val, gamma_val, vega_val, log_pts, wts, msk, hist


def _resolve_valuation_status(
    inputs_valid: Array,
    price_finite: Array,
    converged: Array,
    /,
) -> ValuationStatus:
    if (
        isinstance(inputs_valid, jax_core.Tracer)
        or isinstance(price_finite, jax_core.Tracer)
        or isinstance(converged, jax_core.Tracer)
    ):
        return ValuationStatus.SUCCESS
    if not bool(jax.device_get(inputs_valid)):
        return ValuationStatus.INVALID_INPUT
    if not bool(jax.device_get(price_finite)):
        return ValuationStatus.NONFINITE_RESULT
    if not bool(jax.device_get(converged)):
        return ValuationStatus.NOT_CONVERGED
    return ValuationStatus.SUCCESS


def _assemble_cubature_result(
    plan: CubatureValuationPlan,
    paths: WienerCubaturePathData,
    price: Array,
    delta: Array | None,
    gamma: Array | None,
    vega: Array | None,
    final_log_pts: Array,
    final_wts: Array,
    final_msk: Array,
    recomb_evidence: CubatureRecombinationEvidence,
    inputs_valid: Array,
    evidence_binding: FinanceEvidenceBinding | None,
    /,
) -> CubatureValuationResult:
    masked_price = jnp.where(inputs_valid, price, jnp.nan)
    masked_delta = None if delta is None else jnp.where(inputs_valid, delta, jnp.nan)
    masked_gamma = None if gamma is None else jnp.where(inputs_valid, gamma, jnp.nan)
    masked_vega = None if vega is None else jnp.where(inputs_valid, vega, jnp.nan)
    greeks_finite = jnp.asarray(True, dtype=jnp.bool_)
    for sensitivity in (masked_delta, masked_gamma, masked_vega):
        if sensitivity is not None:
            greeks_finite = greeks_finite & jnp.all(jnp.isfinite(sensitivity))
    price_finite = jnp.isfinite(masked_price) & greeks_finite
    valid = inputs_valid & price_finite & recomb_evidence.all_valid
    status = _resolve_valuation_status(
        inputs_valid,
        price_finite,
        recomb_evidence.all_valid,
    )
    binding = (
        _default_cubature_evidence(plan.pricing_law.law_id, plan.plan_id, paths.path_id)
        if evidence_binding is None
        else evidence_binding
    )
    valuation_evidence = ValuationEvidence(
        route="wiener-cubature-recombined",
        finite=price_finite,
        inputs_admissible=inputs_valid,
        converged=recomb_evidence.all_valid,
        residual_norm=recomb_evidence.max_moment_residual,
        binding=binding,
        pricing_law=plan.pricing_law,
        status=status,
    )
    valuation = ValuationResult(
        masked_price,
        valuation_evidence,
        diagnostics=recomb_evidence,
    )
    terminal_spots = jnp.where(final_msk[:, None], jnp.exp(final_log_pts), 0.0)
    result_id = canonical_fingerprint(
        {
            "kind": "finance-cubature-valuation-result",
            "plan_id": plan.plan_id,
            "path_id": paths.path_id,
            "pricing_law_id": plan.pricing_law.law_id,
            "support_tier": "candidate",
            "live_trading": False,
        }
    )
    return CubatureValuationResult(
        price=masked_price,
        delta=masked_delta,
        gamma=masked_gamma,
        vega=masked_vega,
        terminal_spots=terminal_spots,
        terminal_weights=final_wts,
        terminal_mask=final_msk,
        valuation=valuation,
        recombination=recomb_evidence,
        valid=valid,
        pricing_law=plan.pricing_law,
        plan_id=plan.plan_id,
        path_id=paths.path_id,
        support_tier="candidate",
        candidate_only=True,
        live_trading=False,
        result_id=result_id,
    )


@checked
def evaluate_recombined_wiener_cubature(
    plan: CubatureValuationPlan,
    initial_spots: ArrayLike,
    volatilities: ArrayLike,
    rate: ArrayLike,
    maturity: ArrayLike,
    payoff: Callable[[Array], Array],
    /,
    *,
    dividend_yields: ArrayLike | None = None,
    correlation: ArrayLike | None = None,
    cubature_paths: WienerCubaturePathData | None = None,
    custom_step: _CustomStepFn | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> CubatureValuationResult:
    """Evaluate a multi-asset derivative via recombined Lyons--Victoir cubature and AAD.

    A non-finite state on a positive-weight branch invalidates the valuation.
    In recombining mode, the step's mass error includes the discarded branch mass.
    Check ``successful`` before using the price; the status code is resolved
    only when the result is assembled eagerly.
    """
    if plan.terminal_smoothing == "gaussian_kernel" and custom_step is not None:
        raise ValueError(
            "terminal_smoothing='gaussian_kernel' requires correlated GBM dynamics (custom_step=None)."
        )

    spots, vols, rate_, maturity_, divs, chol_corr, inputs_valid = (
        _validate_market_arrays(
            initial_spots,
            volatilities,
            rate,
            maturity,
            dividend_yields,
            correlation,
        )
    )
    asset_count = spots.shape[0]
    paths = (
        prepare_wiener_cubature_paths(
            asset_count,
            signature_degree=plan.signature_degree,
            gaussian_degree=plan.gaussian_degree,
        )
        if cubature_paths is None
        else cubature_paths
    )
    if custom_step is None and paths.noise_dimension != asset_count:
        raise ValueError(
            "cubature_paths.noise_dimension must match the number of assets."
        )
    (
        cubature_steps,
        dt_step,
        dt_last,
        unit_quad,
        features,
        retained_capacity,
        expanded_capacity,
    ) = _prepare_cubature_schedule(plan, asset_count, maturity_, paths)
    market = _CubatureMarketData(
        rate=rate_,
        maturity=maturity_,
        divs=divs,
        chol_corr=chol_corr,
        dt_step=dt_step,
        dt_last=dt_last,
        unit_quad=unit_quad,
    )
    runtime = _CubatureRuntime(
        paths=paths,
        features=features,
        plan=plan,
        payoff=payoff,
        custom_step=custom_step,
        cubature_steps=cubature_steps,
    )
    price, delta, gamma, vega, final_log_pts, final_wts, final_msk, history = (
        _execute_cubature_valuation(spots, vols, market, runtime)
    )
    recomb_evidence = _build_recombination_evidence(
        history,
        plan,
        0 if features is None else features.feature_count,
        retained_capacity,
        expanded_capacity,
    )
    return _assemble_cubature_result(
        plan,
        paths,
        price,
        delta,
        gamma,
        vega,
        final_log_pts,
        final_wts,
        final_msk,
        recomb_evidence,
        inputs_valid,
        evidence_binding,
    )


__all__ = [
    "CubatureRecombinationEvidence",
    "CubatureRecombinationMode",
    "CubatureTerminalSmoothing",
    "CubatureValuationPlan",
    "CubatureValuationResult",
    "evaluate_recombined_wiener_cubature",
    "prepare_wiener_cubature_paths",
]
