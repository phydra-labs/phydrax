#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Auditable volatility-surface, stochastic-volatility, Dupire, and LSV calibration."""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from math import isfinite
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax._interpolation import linear_interpolate

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ...linalg import DenseLinearOperator, FactorizationPolicy, factorize
from ...optim import least_squares, LevenbergMarquardt, OptimizationTermination
from ...typing import checked, parse, PRNGKey
from ..core._evidence import FinanceEvidenceBinding
from ..models._diffusion import (
    BachelierModel,
    Black76Model,
    BlackScholesModel,
    HestonModel,
    LocalStochasticVolatilityModel,
    LocalVolatilityModel,
    SABRModel,
)
from ..models._jump import BatesModel
from ..valuation._analytic import (
    evaluate_bachelier_european,
    evaluate_black76_european,
    evaluate_black_scholes_european,
    invert_black76_implied_volatility,
    invert_black_scholes_implied_volatility,
)
from ..valuation._fourier import (
    CharacteristicCOSPlan,
    CharacteristicFourierPlan,
    evaluate_characteristic_cos,
    evaluate_characteristic_fourier,
)
from ._surface import (
    ESSVISurface,
    evaluate_surface_arbitrage,
    SurfaceArbitrageEvidence,
    SVIParameters,
    SVISlice,
    SVISurface,
    VolatilityObservationSet,
)


type CalibrationFamily = Literal["svi", "essvi"]
type CalibrationObjective = Literal["vega_weighted_price", "price", "implied_volatility"]
type SABRConvention = Literal["shifted_lognormal", "normal"]
type CharacteristicPricingPlan = CharacteristicCOSPlan | CharacteristicFourierPlan
type DupireSurface = SVISurface | ESSVISurface
type _LSVSubstepCarry = tuple[Array, Array, Array]
type _LSVExpiryCarry = tuple[Array, Array, Array]


class CalibrationStatus(IntEnum):
    SUCCESS = 0
    OPTIMIZER_FAILED = 1
    SINGULAR_JACOBIAN = 2
    STATIC_ARBITRAGE = 3
    NONFINITE = 4
    REPLAY_MISMATCH = 5


class CalibrationPlan(StrictModule):
    family: CalibrationFamily = eqx.field(static=True)
    slice_expiries: Array
    maximum_steps: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    initial_damping: float = eqx.field(static=True)
    fail_on_arbitrage: bool = eqx.field(static=True)
    parameter_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        family: CalibrationFamily,
        slice_expiries: ArrayLike,
        /,
        *,
        maximum_steps: int = 200,
        tolerance: float = 1.0e-9,
        initial_damping: float = 1.0e-3,
        fail_on_arbitrage: bool = True,
    ) -> None:
        family = parse(family, CalibrationFamily, "family")
        expiries = jnp.asarray(slice_expiries, dtype=jnp.float64)
        if expiries.ndim != 1 or expiries.size < (1 if family == "svi" else 2):
            raise ValueError("slice_expiries has insufficient slices for the family.")
        expiries = eqx.error_if(
            expiries,
            jnp.any(~jnp.isfinite(expiries))
            | jnp.any(expiries <= 0.0)
            | jnp.any(jnp.diff(expiries) <= 0.0),
            "slice_expiries must be positive and strictly increasing.",
        )
        max_steps, tolerance_, damping = _validate_optimizer_controls(
            maximum_steps, tolerance, initial_damping
        )
        if not isinstance(fail_on_arbitrage, bool):
            raise TypeError("fail_on_arbitrage must be boolean.")
        count = expiries.size
        self.family, self.slice_expiries = family, expiries
        self.maximum_steps, self.tolerance, self.initial_damping = (
            max_steps,
            tolerance_,
            damping,
        )
        self.fail_on_arbitrage = fail_on_arbitrage
        self.parameter_count = 5 * count if family == "svi" else 2 * count + 2
        self.plan_id = canonical_fingerprint(
            {
                "kind": "volatility-surface-calibration-plan",
                "family": family,
                "slice_expiries": np.asarray(expiries).tolist(),
                "maximum_steps": max_steps,
                "tolerance": tolerance_,
                "initial_damping": damping,
                "fail_on_arbitrage": fail_on_arbitrage,
            }
        )


class PreparedCalibration(StrictModule):
    plan: CalibrationPlan
    observations: VolatilityObservationSet
    initial_parameters: Array
    observation_slice_index: Array
    evidence_binding: FinanceEvidenceBinding | None
    prepared_id: str = eqx.field(static=True)


class CalibrationEvidence(StrictModule):
    finite: Array
    optimizer_converged: Array
    jacobian_nonsingular: Array
    arbitrage_free: Array
    binding: FinanceEvidenceBinding | None
    status: CalibrationStatus = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return (
            (self.status is CalibrationStatus.SUCCESS)
            & self.finite
            & self.optimizer_converged
            & self.jacobian_nonsingular
            & self.arbitrage_free
        )


class CalibrationResult(StrictModule):
    surface: SVISurface | ESSVISurface
    raw_parameters: Array
    fitted_implied_volatilities: Array
    residuals: Array
    jacobian_singular_values: Array
    objective: Array
    iterations: Array
    optimizer_status: Array
    arbitrage: SurfaceArbitrageEvidence
    evidence: CalibrationEvidence
    plan_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.evidence.successful


class CalibrationReplay(StrictModule):
    expected_fitted_volatilities: Array
    replayed_fitted_volatilities: Array
    maximum_absolute_difference: Array
    tolerance: Array
    matches: Array
    binding: FinanceEvidenceBinding | None
    plan_id: str = eqx.field(static=True)


@final
class ObservationArbitrageEvidence(StrictModule):
    """Discrete static no-arbitrage checks on quoted option smiles and term structure."""

    minimum_call_spread: Array
    maximum_call_spread: Array
    minimum_butterfly_slope: Array
    minimum_calendar_increment: Array
    call_spread_free: Array
    butterfly_free: Array
    calendar_free: Array
    finite: Array
    valid: Array


@final
class ParametricCalibrationResult[M](StrictModule):
    """Auditable nonlinear least-squares result for parametric volatility models."""

    model: M
    raw_parameters: Array
    fitted_implied_volatilities: Array
    fitted_prices: Array
    residuals: Array
    jacobian_singular_values: Array
    objective: Array
    iterations: Array
    optimizer_status: Array
    arbitrage: ObservationArbitrageEvidence
    evidence: CalibrationEvidence
    plan_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.evidence.successful


@final
class DupireExtractionResult(StrictModule):
    """Exact autodiff Gatheral/Dupire local-variance extraction and admissibility evidence."""

    model: LocalVolatilityModel | None
    expiries: Array
    log_moneyness: Array
    local_variance: Array
    time_derivative: Array
    density_factor: Array
    minimum_time_derivative: Array
    minimum_density_factor: Array
    minimum_local_variance: Array
    arbitrage: SurfaceArbitrageEvidence
    finite: Array
    positive: Array
    binding: FinanceEvidenceBinding | None
    status: CalibrationStatus = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return (
            (self.status is CalibrationStatus.SUCCESS)
            & self.finite
            & self.positive
            & self.arbitrage.valid
        )


@final
class LSVMarginalEvidence(StrictModule):
    """Marginal-matching diagnostics for particle-calibrated Gyöngy LSV leverage."""

    maximum_price_difference: Array
    maximum_implied_volatility_error: Array
    maximum_gyongy_residual: Array
    martingale_error: Array
    leverage_minimum: Array
    leverage_maximum: Array
    finite: Array
    valid: Array


@final
class LSVCalibrationResult(StrictModule):
    """Calibrated LocalStochasticVolatilityModel with Gyöngy marginal evidence."""

    model: LocalStochasticVolatilityModel
    leverage_variance: Array
    conditional_variance: Array
    marginal_evidence: LSVMarginalEvidence
    evidence: CalibrationEvidence
    plan_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.evidence.successful & self.marginal_evidence.valid


def _validate_optimizer_controls(
    maximum_steps: int, tolerance: float, initial_damping: float
) -> tuple[int, float, float]:
    if (
        isinstance(maximum_steps, bool)
        or not isinstance(maximum_steps, int)
        or maximum_steps < 1
    ):
        raise ValueError("maximum_steps must be a positive integer.")
    tolerance_, damping = float(tolerance), float(initial_damping)
    if (
        not isfinite(tolerance_)
        or tolerance_ <= 0.0
        or not isfinite(damping)
        or damping <= 0.0
    ):
        raise ValueError("calibration tolerance and damping must be finite and positive.")
    return maximum_steps, tolerance_, damping


def _resolve_status(
    finite: Array,
    converged: Array,
    nonsingular: Array,
    arbitrage_free: Array,
) -> CalibrationStatus:
    flags = (finite, converged, nonsingular, arbitrage_free)
    if any(isinstance(flag, jax.core.Tracer) for flag in flags):
        return CalibrationStatus.SUCCESS
    if not bool(finite):
        return CalibrationStatus.NONFINITE
    if not bool(arbitrage_free):
        return CalibrationStatus.STATIC_ARBITRAGE
    if not bool(nonsingular):
        return CalibrationStatus.SINGULAR_JACOBIAN
    if not bool(converged):
        return CalibrationStatus.OPTIMIZER_FAILED
    return CalibrationStatus.SUCCESS


def _svd_jacobian_diagnostics(
    residual_fn: Callable[[Array], Array],
    raw_parameters: Array,
    observation_count: int,
    parameter_count: int,
) -> tuple[Array, Array]:
    jacobian = jax.jacrev(residual_fn)(raw_parameters)
    jacobian_matrix = jacobian.reshape((observation_count, parameter_count))
    decomposition = factorize(
        DenseLinearOperator(jacobian_matrix), FactorizationPolicy("svd")
    )
    rank = decomposition.rank()
    singular_values = decomposition.singular_values()
    return singular_values, rank == parameter_count


def _inverse_softplus(value: Array) -> Array:
    value = jnp.maximum(value, 1.0e-8)
    return jnp.where(value > 20.0, value, jnp.log(jnp.expm1(value)))


def _inverse_sigmoid(probability: Array) -> Array:
    clipped = jnp.clip(probability, 1.0e-6, 1.0 - 1.0e-6)
    return jnp.log(clipped / (1.0 - clipped))


def _scalar_float(value: ArrayLike, name: str, *, positive: bool = False) -> Array:
    array = jnp.asarray(value, dtype=jnp.float64)
    if array.shape != ():
        raise ValueError(f"{name} must be scalar.")
    invalid = ~jnp.isfinite(array) | ((array <= 0.0) if positive else False)
    return eqx.error_if(
        array, invalid, f"{name} must be finite" + (" and positive." if positive else ".")
    )


def _ordered_grid(value: ArrayLike, name: str, *, positive: bool = False) -> Array:
    grid = jnp.asarray(value, dtype=jnp.float64)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError(f"{name} must be a 1D grid with at least two nodes.")
    invalid = jnp.any(~jnp.isfinite(grid)) | jnp.any(jnp.diff(grid) <= 0.0)
    if positive:
        invalid = invalid | jnp.any(grid <= 0.0)
    return eqx.error_if(grid, invalid, f"{name} must be finite and strictly increasing.")


def compile_calibration(
    observations: VolatilityObservationSet,
    /,
    *,
    family: CalibrationFamily = "svi",
    maximum_steps: int = 200,
    tolerance: float = 1.0e-9,
    initial_damping: float = 1.0e-3,
    fail_on_arbitrage: bool = True,
) -> CalibrationPlan:
    """Resolve expiry buckets on the host before fixed-shape optimization."""
    if not isinstance(observations, VolatilityObservationSet):
        raise TypeError("observations must be VolatilityObservationSet.")
    family = parse(family, CalibrationFamily, "family")
    host_expiries = np.asarray(observations.expiries)
    host_valid = np.asarray(observations.valid)
    unique = np.unique(host_expiries[host_valid])
    if unique.size < (1 if family == "svi" else 2):
        raise ValueError("observations contain insufficient active expiry slices.")
    minimum_per_slice = 5 if family == "svi" else 3
    if any(
        np.count_nonzero(host_valid & (host_expiries == expiry)) < minimum_per_slice
        for expiry in unique
    ):
        raise ValueError(
            "each expiry slice is undersampled for the requested surface family."
        )
    parameter_count = 5 * unique.size if family == "svi" else 2 * unique.size + 2
    if np.count_nonzero(host_valid) < parameter_count:
        raise ValueError("active observations are fewer than calibrated parameters.")
    return CalibrationPlan(
        family,
        unique,
        maximum_steps=maximum_steps,
        tolerance=tolerance,
        initial_damping=initial_damping,
        fail_on_arbitrage=fail_on_arbitrage,
    )


def _default_initial(
    plan: CalibrationPlan, observations: VolatilityObservationSet, indices: Array
) -> Array:
    count = plan.slice_expiries.size
    total_variance = observations.total_variances
    theta = jnp.stack(
        tuple(
            jnp.sum(
                jnp.where(
                    observations.valid & (indices == index),
                    observations.weights * total_variance,
                    0.0,
                )
            )
            / jnp.sum(
                jnp.where(
                    observations.valid & (indices == index), observations.weights, 0.0
                )
            )
            for index in range(count)
        )
    )
    match plan.family:
        case "svi":
            raw = jnp.zeros((count, 5), dtype=total_variance.dtype)
            raw = raw.at[:, 0].set(_inverse_softplus(0.5 * theta))
            raw = raw.at[:, 1].set(_inverse_softplus(0.1 * theta + 1.0e-4))
            raw = raw.at[:, 4].set(_inverse_softplus(jnp.full_like(theta, 0.2)))
            return raw
        case "essvi":
            increments = jnp.concatenate(
                (theta[:1], jnp.maximum(jnp.diff(theta), 1.0e-5))
            )
            return jnp.concatenate(
                (
                    _inverse_softplus(increments),
                    jnp.zeros((count + 2,), dtype=theta.dtype),
                )
            )
        case _:
            assert_never(plan.family)


def prepare_calibration(
    plan: CalibrationPlan,
    observations: VolatilityObservationSet,
    /,
    *,
    initial_parameters: ArrayLike | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> PreparedCalibration:
    if not isinstance(plan, CalibrationPlan) or not isinstance(
        observations, VolatilityObservationSet
    ):
        raise TypeError("plan and observations must be calibration records.")
    if evidence_binding is not None and not isinstance(
        evidence_binding, FinanceEvidenceBinding
    ):
        raise TypeError("evidence_binding must be FinanceEvidenceBinding or None.")
    differences = jnp.abs(observations.expiries[:, None] - plan.slice_expiries[None, :])
    indices = jnp.argmin(differences, axis=1).astype(jnp.int32)
    matched = jnp.take(plan.slice_expiries, indices)
    indices = eqx.error_if(
        indices,
        jnp.any(observations.valid & (matched != observations.expiries)),
        "observation expiry is absent from the compiled calibration plan.",
    )
    expected_shape = (
        (plan.slice_expiries.size, 5) if plan.family == "svi" else (plan.parameter_count,)
    )
    initial = (
        _default_initial(plan, observations, indices)
        if initial_parameters is None
        else jnp.asarray(initial_parameters, dtype=jnp.float64)
    )
    if initial.shape != expected_shape:
        raise ValueError(f"initial_parameters must have shape {expected_shape}.")
    initial = eqx.error_if(
        initial, jnp.any(~jnp.isfinite(initial)), "initial_parameters must be finite."
    )
    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-volatility-calibration",
            "plan": plan.plan_id,
            "observation_capacity": observations.observation_count,
        }
    )
    return PreparedCalibration(
        plan, observations, initial, indices, evidence_binding, prepared_id
    )


def _svi_transformed(raw: Array) -> tuple[Array, Array, Array, Array, Array]:
    return (
        jax.nn.softplus(raw[:, 0]),
        jax.nn.softplus(raw[:, 1]) + 1.0e-10,
        0.999 * jnp.tanh(raw[:, 2]),
        raw[:, 3],
        jax.nn.softplus(raw[:, 4]) + 1.0e-10,
    )


def _essvi_transformed(
    plan: CalibrationPlan, raw: Array
) -> tuple[Array, Array, Array, Array]:
    count = plan.slice_expiries.size
    theta = jnp.cumsum(jax.nn.softplus(raw[:count]) + 1.0e-10)
    rho = 0.999 * jnp.tanh(raw[count : 2 * count])
    gamma = jax.nn.sigmoid(raw[-1])
    base = theta**gamma * (1.0 + theta) ** (1.0 - gamma)
    first_bound = 4.0 * base / (theta * (1.0 + jnp.abs(rho)))
    second_bound = 2.0 * base / jnp.sqrt(theta * (1.0 + jnp.abs(rho)))
    eta_limit = 0.99 * jnp.min(jnp.minimum(first_bound, second_bound))
    eta = eta_limit * jax.nn.sigmoid(raw[-2])
    return theta, rho, eta, gamma


def _predicted_total_variance(prepared: PreparedCalibration, raw: Array) -> Array:
    observations, indices = prepared.observations, prepared.observation_slice_index
    match prepared.plan.family:
        case "svi":
            level, slope, rho, center, width = _svi_transformed(raw)
            shifted = observations.log_moneyness - center[indices]
            return level[indices] + slope[indices] * (
                rho[indices] * shifted + jnp.sqrt(shifted**2 + width[indices] ** 2)
            )
        case "essvi":
            theta, rho, eta, gamma = _essvi_transformed(prepared.plan, raw)
            theta_i, rho_i = theta[indices], rho[indices]
            phi = eta / (theta_i**gamma * (1.0 + theta_i) ** (1.0 - gamma))
            k = observations.log_moneyness
            return (
                0.5
                * theta_i
                * (
                    1.0
                    + rho_i * phi * k
                    + jnp.sqrt((phi * k + rho_i) ** 2 + 1.0 - rho_i**2)
                )
            )
        case _:
            assert_never(prepared.plan.family)


def _residual(prepared: PreparedCalibration, raw: Array) -> Array:
    prediction = _predicted_total_variance(prepared, raw)
    return jnp.where(
        prepared.observations.valid,
        jnp.sqrt(prepared.observations.weights)
        * (prediction - prepared.observations.total_variances),
        0.0,
    )


def _surface(prepared: PreparedCalibration, raw: Array) -> SVISurface | ESSVISurface:
    match prepared.plan.family:
        case "svi":
            transformed = _svi_transformed(raw)
            slices = tuple(
                SVISlice(
                    prepared.plan.slice_expiries[index],
                    SVIParameters(*(value[index] for value in transformed)),
                )
                for index in range(prepared.plan.slice_expiries.size)
            )
            return SVISurface(slices)
        case "essvi":
            theta, rho, eta, gamma = _essvi_transformed(prepared.plan, raw)
            return ESSVISurface(prepared.plan.slice_expiries, theta, rho, eta, gamma)
        case _:
            assert_never(prepared.plan.family)


def evaluate_calibration(prepared: PreparedCalibration, /) -> CalibrationResult:
    if not isinstance(prepared, PreparedCalibration):
        raise TypeError("evaluate_calibration requires PreparedCalibration.")
    optimizer = least_squares(
        lambda parameters, _: _residual(prepared, parameters),
        prepared.initial_parameters,
        method=LevenbergMarquardt(initial_damping=prepared.plan.initial_damping),
        termination=OptimizationTermination(
            absolute_optimality=prepared.plan.tolerance,
            relative_optimality=prepared.plan.tolerance,
            absolute_step=prepared.plan.tolerance,
            relative_step=prepared.plan.tolerance,
            maximum_steps=prepared.plan.maximum_steps,
        ),
    )
    raw = optimizer.parameters
    singular_values, nonsingular = _svd_jacobian_diagnostics(
        lambda parameters: _residual(prepared, parameters),
        raw,
        prepared.observations.observation_count,
        prepared.plan.parameter_count,
    )
    raw = eqx.error_if(raw, ~nonsingular, "calibration Jacobian is rank deficient.")
    surface = _surface(prepared, raw)
    arbitrage = evaluate_surface_arbitrage(surface)
    if prepared.plan.fail_on_arbitrage:
        raw = eqx.error_if(
            raw,
            ~arbitrage.valid,
            "calibrated surface violates static-arbitrage conditions.",
        )
    predicted_total = _predicted_total_variance(prepared, raw)
    fitted_volatility = jnp.where(
        prepared.observations.valid,
        jnp.sqrt(predicted_total / prepared.observations.expiries),
        0.0,
    )
    residuals = _residual(prepared, raw)
    finite = (
        jnp.all(jnp.isfinite(raw))
        & jnp.all(jnp.isfinite(fitted_volatility))
        & jnp.all(jnp.isfinite(residuals))
    )
    optimizer_converged = optimizer.successful
    raw = eqx.error_if(
        raw,
        ~optimizer_converged | ~finite,
        "surface calibration optimizer did not converge to finite parameters.",
    )
    status = _resolve_status(finite, optimizer_converged, nonsingular, arbitrage.valid)
    evidence = CalibrationEvidence(
        finite,
        optimizer_converged,
        nonsingular,
        arbitrage.valid,
        prepared.evidence_binding,
        status,
    )
    return CalibrationResult(
        surface,
        raw,
        fitted_volatility,
        residuals,
        singular_values,
        optimizer.objective,
        optimizer.diagnostics.iterations,
        optimizer.status,
        arbitrage,
        evidence,
        prepared.plan.plan_id,
    )


def replay_calibration(
    prepared: PreparedCalibration,
    expected: CalibrationResult,
    /,
    *,
    tolerance: ArrayLike = 1.0e-10,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> CalibrationReplay:
    if not isinstance(prepared, PreparedCalibration) or not isinstance(
        expected, CalibrationResult
    ):
        raise TypeError("prepared and expected must be calibration lifecycle records.")
    if expected.plan_id != prepared.plan.plan_id:
        raise ValueError("expected result was produced by a different calibration plan.")
    tolerance_ = jnp.asarray(tolerance, dtype=jnp.float64)
    if tolerance_.shape != ():
        raise ValueError("tolerance must be scalar.")
    tolerance_ = eqx.error_if(
        tolerance_,
        ~jnp.isfinite(tolerance_) | (tolerance_ < 0.0),
        "replay tolerance must be finite and non-negative.",
    )
    replay_total = _predicted_total_variance(prepared, expected.raw_parameters)
    replay = jnp.where(
        prepared.observations.valid,
        jnp.sqrt(replay_total / prepared.observations.expiries),
        0.0,
    )
    difference = jnp.max(jnp.abs(replay - expected.fitted_implied_volatilities))
    matches = jnp.isfinite(difference) & (difference <= tolerance_)
    return CalibrationReplay(
        expected.fitted_implied_volatilities,
        replay,
        difference,
        tolerance_,
        matches,
        evidence_binding,
        prepared.plan.plan_id,
    )


def _single_slice_arbitrage(
    strikes: Array, call_prices: Array, discount: Array
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Check call-spread monotonicity and butterfly convexity on sorted strikes."""
    order = jnp.argsort(strikes)
    k_sorted = strikes[order]
    c_sorted = call_prices[order]
    dk = jnp.diff(k_sorted)
    dc = jnp.diff(c_sorted)
    safe_dk = jnp.where(dk > 0.0, dk, 1.0)
    slopes = jnp.where(dk > 0.0, dc / safe_dk, 0.0)
    min_spread = (
        jnp.min(slopes) if slopes.size > 0 else jnp.asarray(0.0, dtype=jnp.float64)
    )
    max_spread = (
        jnp.max(slopes) if slopes.size > 0 else jnp.asarray(0.0, dtype=jnp.float64)
    )
    call_spread_ok = (min_spread >= -discount - 1.0e-7) & (max_spread <= 1.0e-7)
    if slopes.size >= 2:
        butterfly_diffs = jnp.diff(slopes)
        min_butterfly = jnp.min(butterfly_diffs)
        butterfly_ok = min_butterfly >= -1.0e-7
    else:
        min_butterfly = jnp.asarray(jnp.inf, dtype=jnp.float64)
        butterfly_ok = jnp.asarray(True, dtype=jnp.bool_)
    finite = jnp.all(jnp.isfinite(c_sorted)) & jnp.all(jnp.isfinite(slopes))
    return min_spread, max_spread, min_butterfly, call_spread_ok, butterfly_ok, finite


@checked
def evaluate_observation_arbitrage(
    observations: VolatilityObservationSet,
    spot: ArrayLike,
    rate: ArrayLike,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
) -> ObservationArbitrageEvidence:
    """Verify discrete call-spread, butterfly, and calendar no-arbitrage on quotes."""
    spot_ = _scalar_float(spot, "spot", positive=True)
    rate_ = _scalar_float(rate, "rate")
    dividend_ = _scalar_float(dividend_yield, "dividend_yield")
    host_expiries = np.asarray(observations.expiries)
    host_valid = np.asarray(observations.valid)
    unique_expiries = np.unique(host_expiries[host_valid])

    min_spread = jnp.asarray(jnp.inf, dtype=jnp.float64)
    max_spread = jnp.asarray(-jnp.inf, dtype=jnp.float64)
    min_butterfly = jnp.asarray(jnp.inf, dtype=jnp.float64)
    call_spread_ok = jnp.asarray(True, dtype=jnp.bool_)
    butterfly_ok = jnp.asarray(True, dtype=jnp.bool_)
    finite = jnp.asarray(True, dtype=jnp.bool_)
    slice_k_w: list[tuple[Array, Array]] = []

    for expiry_host in unique_expiries:
        mask = host_valid & (host_expiries == expiry_host)
        idx = jnp.asarray(np.flatnonzero(mask), dtype=jnp.int32)
        expiry = jnp.asarray(expiry_host, dtype=jnp.float64)
        k_slice = observations.log_moneyness[idx]
        vol_slice = observations.implied_volatilities[idx]
        forward = spot_ * jnp.exp((rate_ - dividend_) * expiry)
        strikes = forward * jnp.exp(k_slice)
        discount = jnp.exp(-rate_ * expiry)
        calls = jax.vmap(
            lambda strike, vol: (
                evaluate_black_scholes_european(
                    BlackScholesModel(vol),
                    spot_,
                    strike,
                    expiry,
                    rate_,
                    dividend_yield=dividend_,
                ).value
            )
        )(strikes, vol_slice)
        s_min, s_max, b_min, cs_ok, bf_ok, s_fin = _single_slice_arbitrage(
            strikes, calls, discount
        )
        min_spread = jnp.minimum(min_spread, s_min)
        max_spread = jnp.maximum(max_spread, s_max)
        min_butterfly = jnp.minimum(min_butterfly, b_min)
        call_spread_ok = call_spread_ok & cs_ok
        butterfly_ok = butterfly_ok & bf_ok
        finite = finite & s_fin
        order = jnp.argsort(k_slice)
        slice_k_w.append((k_slice[order], (vol_slice[order] ** 2) * expiry))

    min_calendar = jnp.asarray(jnp.inf, dtype=jnp.float64)
    for (k_prev, w_prev), (k_next, w_next) in zip(
        slice_k_w[:-1], slice_k_w[1:], strict=True
    ):
        overlap = (k_prev >= k_next[0]) & (k_prev <= k_next[-1])
        w_next_at_prev = linear_interpolate(k_next, w_next, k_prev).values
        increments = jnp.where(overlap, w_next_at_prev - w_prev, jnp.inf)
        min_calendar = jnp.minimum(min_calendar, jnp.min(increments))
    calendar_ok = min_calendar >= -1.0e-7
    valid = finite & call_spread_ok & butterfly_ok & calendar_ok
    return ObservationArbitrageEvidence(
        min_spread,
        max_spread,
        min_butterfly,
        min_calendar,
        call_spread_ok,
        butterfly_ok,
        calendar_ok,
        finite,
        valid,
    )


def _bs_call_vega(
    spot: Array,
    strike: Array,
    maturity: Array,
    rate: Array,
    dividend: Array,
    volatility: Array,
) -> Array:
    forward = spot * jnp.exp((rate - dividend) * maturity)
    discount = jnp.exp(-rate * maturity)
    root_t = jnp.sqrt(maturity)
    total = volatility * root_t
    d1 = (jnp.log(forward / strike) + 0.5 * total**2) / total
    return discount * forward * root_t * jnp.exp(-0.5 * d1**2) / jnp.sqrt(2.0 * jnp.pi)


def _prepare_expiry_groups(
    observations: VolatilityObservationSet,
    spot: Array,
    rate: Array,
    dividend: Array,
) -> tuple[
    tuple[tuple[Array, Array, Array, Array, Array, Array, Array], ...],
    int,
]:
    """Group active observations by unique expiry on host for batched transform pricing."""
    host_expiries = np.asarray(observations.expiries)
    host_valid = np.asarray(observations.valid)
    unique_expiries = np.unique(host_expiries[host_valid])
    active_count = int(np.count_nonzero(host_valid))
    groups: list[tuple[Array, Array, Array, Array, Array, Array, Array]] = []
    for expiry_host in unique_expiries:
        mask = host_valid & (host_expiries == expiry_host)
        idx = jnp.asarray(np.flatnonzero(mask), dtype=jnp.int32)
        expiry = jnp.asarray(expiry_host, dtype=jnp.float64)
        k_slice = observations.log_moneyness[idx]
        vol_slice = observations.implied_volatilities[idx]
        weight_slice = observations.weights[idx]
        forward = spot * jnp.exp((rate - dividend) * expiry)
        strikes = forward * jnp.exp(k_slice)
        target_prices = jax.vmap(
            lambda strike, vol: (
                evaluate_black_scholes_european(
                    BlackScholesModel(vol),
                    spot,
                    strike,
                    expiry,
                    rate,
                    dividend_yield=dividend,
                ).value
            )
        )(strikes, vol_slice)
        vegas = _bs_call_vega(spot, strikes, expiry, rate, dividend, vol_slice)
        groups.append(
            (expiry, idx, strikes, vol_slice, target_prices, vegas, weight_slice)
        )
    return tuple(groups), active_count


def _heston_from_raw(raw: Array, require_feller: bool) -> HestonModel:
    kappa = jax.nn.softplus(raw[0]) + 1.0e-5
    theta = jax.nn.softplus(raw[1]) + 1.0e-6
    if require_feller:
        xi = 0.995 * jnp.sqrt(2.0 * kappa * theta) * jax.nn.sigmoid(raw[2])
    else:
        xi = jax.nn.softplus(raw[2]) + 1.0e-5
    rho = 0.995 * jnp.tanh(raw[3])
    v0 = jax.nn.softplus(raw[4]) + 1.0e-6
    return HestonModel(kappa, theta, xi, rho, v0, require_feller=require_feller)


def _heston_to_raw(model: HestonModel, require_feller: bool) -> Array:
    u0 = _inverse_softplus(jnp.maximum(model.mean_reversion - 1.0e-5, 1.0e-6))
    u1 = _inverse_softplus(jnp.maximum(model.long_run_variance - 1.0e-6, 1.0e-6))
    if require_feller:
        limit = 0.995 * jnp.sqrt(2.0 * model.mean_reversion * model.long_run_variance)
        u2 = _inverse_sigmoid(model.volatility_of_variance / limit)
    else:
        u2 = _inverse_softplus(jnp.maximum(model.volatility_of_variance - 1.0e-5, 1.0e-6))
    u3 = jnp.arctanh(jnp.clip(model.correlation / 0.995, -0.9999, 0.9999))
    u4 = _inverse_softplus(jnp.maximum(model.initial_variance - 1.0e-6, 1.0e-6))
    return jnp.stack((u0, u1, u2, u3, u4))


def _bates_from_raw(raw: Array, require_feller: bool) -> BatesModel:
    heston = _heston_from_raw(raw[:5], require_feller)
    lam = jax.nn.softplus(raw[5]) + 1.0e-6
    mu_j = 2.0 * jnp.tanh(raw[6])
    sig_j = jax.nn.softplus(raw[7]) + 1.0e-5
    return BatesModel(heston, lam, mu_j, sig_j)


def _bates_to_raw(model: BatesModel, require_feller: bool) -> Array:
    h_raw = _heston_to_raw(model.heston, require_feller)
    u5 = _inverse_softplus(jnp.maximum(model.jump_intensity - 1.0e-6, 1.0e-6))
    u6 = jnp.arctanh(jnp.clip(model.jump_mean / 2.0, -0.9999, 0.9999))
    u7 = _inverse_softplus(jnp.maximum(model.jump_volatility - 1.0e-5, 1.0e-6))
    return jnp.concatenate((h_raw, jnp.stack((u5, u6, u7))))


def _price_characteristic_slice(
    model: HestonModel | BatesModel,
    spot: Array,
    strikes: Array,
    expiry: Array,
    rate: Array,
    dividend: Array,
    pricing_plan: CharacteristicPricingPlan,
) -> Array:
    if isinstance(pricing_plan, CharacteristicCOSPlan):
        return evaluate_characteristic_cos(
            model, spot, strikes, expiry, rate, pricing_plan, dividend_yield=dividend
        ).value
    return evaluate_characteristic_fourier(
        model, spot, strikes, expiry, rate, pricing_plan, dividend_yield=dividend
    ).value


def _characteristic_calibration_core[M: (HestonModel, BatesModel)](
    observations: VolatilityObservationSet,
    spot: ArrayLike,
    rate: ArrayLike,
    dividend_yield: ArrayLike,
    model_builder: Callable[[Array], M],
    initial_raw: Array,
    pricing_plan: CharacteristicPricingPlan,
    objective: CalibrationObjective,
    maximum_steps: int,
    tolerance: float,
    initial_damping: float,
    fail_on_arbitrage: bool,
    evidence_binding: FinanceEvidenceBinding | None,
    family_tag: str,
) -> ParametricCalibrationResult[M]:
    spot_ = _scalar_float(spot, "spot", positive=True)
    rate_ = _scalar_float(rate, "rate")
    dividend_ = _scalar_float(dividend_yield, "dividend_yield")
    objective_ = parse(objective, CalibrationObjective, "objective")
    max_steps, tol_, damping_ = _validate_optimizer_controls(
        maximum_steps, tolerance, initial_damping
    )
    if not isinstance(fail_on_arbitrage, bool):
        raise TypeError("fail_on_arbitrage must be boolean.")

    groups, active_count = _prepare_expiry_groups(observations, spot_, rate_, dividend_)
    param_count = initial_raw.size
    if active_count < param_count:
        raise ValueError(
            f"{family_tag} calibration requires at least {param_count} active observations."
        )
    arbitrage = evaluate_observation_arbitrage(
        observations, spot_, rate_, dividend_yield=dividend_
    )
    if fail_on_arbitrage:
        spot_ = eqx.error_if(
            spot_,
            ~arbitrage.valid,
            f"{family_tag} calibration observations violate static-arbitrage conditions.",
        )

    plan_id = canonical_fingerprint(
        {
            "kind": f"{family_tag}-calibration-plan",
            "objective": objective_,
            "maximum_steps": max_steps,
            "tolerance": tol_,
            "initial_damping": damping_,
            "fail_on_arbitrage": fail_on_arbitrage,
            "observation_count": observations.observation_count,
        }
    )

    def predict_prices(raw: Array) -> Array:
        model = model_builder(raw)
        prices = jnp.zeros((observations.observation_count,), dtype=jnp.float64)
        for expiry, idx, strikes, _, _, _, _ in groups:
            slice_prices = _price_characteristic_slice(
                model, spot_, strikes, expiry, rate_, dividend_, pricing_plan
            )
            prices = prices.at[idx].set(slice_prices)
        return prices

    def residual_fn(raw: Array) -> Array:
        model = model_builder(raw)
        residuals = jnp.zeros((observations.observation_count,), dtype=jnp.float64)
        for expiry, idx, strikes, target_vols, target_prices, vegas, weights in groups:
            model_prices = _price_characteristic_slice(
                model, spot_, strikes, expiry, rate_, dividend_, pricing_plan
            )
            sqrt_w = jnp.sqrt(weights)
            match objective_:
                case "vega_weighted_price":
                    scale = jnp.maximum(vegas, 1.0e-4 * spot_)
                    slice_res = sqrt_w * (model_prices - target_prices) / scale
                case "price":
                    slice_res = sqrt_w * (model_prices - target_prices)
                case "implied_volatility":
                    iv = invert_black_scholes_implied_volatility(
                        model_prices,
                        spot_,
                        strikes,
                        expiry,
                        rate_,
                        dividend_yield=dividend_,
                    ).volatility
                    slice_res = sqrt_w * (iv - target_vols)
                case _:
                    assert_never(objective_)
            residuals = residuals.at[idx].set(slice_res)
        return residuals

    optimizer = least_squares(
        lambda parameters, _: residual_fn(parameters),
        initial_raw,
        method=LevenbergMarquardt(initial_damping=damping_),
        termination=OptimizationTermination(
            absolute_optimality=tol_,
            relative_optimality=tol_,
            absolute_step=tol_,
            relative_step=tol_,
            maximum_steps=max_steps,
        ),
    )
    raw = optimizer.parameters
    singular_values, nonsingular = _svd_jacobian_diagnostics(
        residual_fn, raw, observations.observation_count, param_count
    )
    fitted_model = model_builder(raw)
    fitted_prices = predict_prices(raw)
    fitted_vols = jnp.zeros((observations.observation_count,), dtype=jnp.float64)
    for expiry, idx, strikes, _, _, _, _ in groups:
        slice_iv = invert_black_scholes_implied_volatility(
            fitted_prices[idx],
            spot_,
            strikes,
            expiry,
            rate_,
            dividend_yield=dividend_,
        ).volatility
        fitted_vols = fitted_vols.at[idx].set(slice_iv)
    final_residuals = residual_fn(raw)
    finite = (
        jnp.all(jnp.isfinite(raw))
        & jnp.all(jnp.isfinite(fitted_prices))
        & jnp.all(jnp.isfinite(fitted_vols))
        & jnp.all(jnp.isfinite(final_residuals))
    )
    converged = optimizer.successful
    status = _resolve_status(finite, converged, nonsingular, arbitrage.valid)
    evidence = CalibrationEvidence(
        finite,
        converged,
        nonsingular,
        arbitrage.valid,
        evidence_binding,
        status,
    )
    return ParametricCalibrationResult(
        fitted_model,
        raw,
        fitted_vols,
        fitted_prices,
        final_residuals,
        singular_values,
        optimizer.objective,
        optimizer.diagnostics.iterations,
        optimizer.status,
        arbitrage,
        evidence,
        plan_id,
    )


def _default_heston_initial(
    observations: VolatilityObservationSet, require_feller: bool
) -> HestonModel:
    active_vars = jnp.where(observations.valid, observations.implied_volatilities**2, 0.0)
    count = jnp.maximum(jnp.sum(observations.valid.astype(jnp.float64)), 1.0)
    avg_var = jnp.clip(jnp.sum(active_vars) / count, 1.0e-3, 1.0)
    kappa = jnp.asarray(2.0, dtype=jnp.float64)
    xi = jnp.minimum(0.3, 0.7 * jnp.sqrt(2.0 * kappa * avg_var))
    return HestonModel(kappa, avg_var, xi, -0.4, avg_var, require_feller=require_feller)


@checked
def calibrate_heston(
    observations: VolatilityObservationSet,
    spot: ArrayLike,
    rate: ArrayLike,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    initial_model: HestonModel | None = None,
    pricing_plan: CharacteristicPricingPlan | None = None,
    objective: CalibrationObjective = "vega_weighted_price",
    require_feller: bool = True,
    maximum_steps: int = 150,
    tolerance: float = 1.0e-8,
    initial_damping: float = 1.0e-2,
    fail_on_arbitrage: bool = True,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> ParametricCalibrationResult[HestonModel]:
    """Calibrate HestonModel via batched COS/Fourier pricing and Levenberg-Marquardt."""
    if not isinstance(require_feller, bool):
        raise TypeError("require_feller must be boolean.")
    plan = (
        CharacteristicCOSPlan(num_terms=160, truncation_width=12.0)
        if pricing_plan is None
        else pricing_plan
    )
    seed_model = (
        _default_heston_initial(observations, require_feller)
        if initial_model is None
        else initial_model
    )
    initial_raw = _heston_to_raw(seed_model, require_feller)
    return _characteristic_calibration_core(
        observations,
        spot,
        rate,
        dividend_yield,
        lambda raw: _heston_from_raw(raw, require_feller),
        initial_raw,
        plan,
        objective,
        maximum_steps,
        tolerance,
        initial_damping,
        fail_on_arbitrage,
        evidence_binding,
        "heston",
    )


@checked
def calibrate_bates(
    observations: VolatilityObservationSet,
    spot: ArrayLike,
    rate: ArrayLike,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    initial_model: BatesModel | None = None,
    pricing_plan: CharacteristicPricingPlan | None = None,
    objective: CalibrationObjective = "vega_weighted_price",
    require_feller: bool = True,
    maximum_steps: int = 200,
    tolerance: float = 1.0e-8,
    initial_damping: float = 1.0e-2,
    fail_on_arbitrage: bool = True,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> ParametricCalibrationResult[BatesModel]:
    """Calibrate BatesModel via batched COS/Fourier pricing and Levenberg-Marquardt."""
    if not isinstance(require_feller, bool):
        raise TypeError("require_feller must be boolean.")
    plan = (
        CharacteristicCOSPlan(num_terms=160, truncation_width=12.0)
        if pricing_plan is None
        else pricing_plan
    )
    seed_model = (
        BatesModel(
            _default_heston_initial(observations, require_feller), 0.25, -0.05, 0.12
        )
        if initial_model is None
        else initial_model
    )
    initial_raw = _bates_to_raw(seed_model, require_feller)
    return _characteristic_calibration_core(
        observations,
        spot,
        rate,
        dividend_yield,
        lambda raw: _bates_from_raw(raw, require_feller),
        initial_raw,
        plan,
        objective,
        maximum_steps,
        tolerance,
        initial_damping,
        fail_on_arbitrage,
        evidence_binding,
        "bates",
    )


@checked
def replay_characteristic_calibration(
    expected: ParametricCalibrationResult[HestonModel]
    | ParametricCalibrationResult[BatesModel],
    observations: VolatilityObservationSet,
    spot: ArrayLike,
    rate: ArrayLike,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    pricing_plan: CharacteristicPricingPlan | None = None,
    tolerance: ArrayLike = 1.0e-10,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> CalibrationReplay:
    """Deterministically replay a Heston or Bates calibration result."""
    spot_ = _scalar_float(spot, "spot", positive=True)
    rate_ = _scalar_float(rate, "rate")
    dividend_ = _scalar_float(dividend_yield, "dividend_yield")
    tol_ = _scalar_float(tolerance, "tolerance")
    tol_ = eqx.error_if(tol_, tol_ < 0.0, "replay tolerance must be non-negative.")
    plan = (
        CharacteristicCOSPlan(num_terms=160, truncation_width=12.0)
        if pricing_plan is None
        else pricing_plan
    )
    groups, _ = _prepare_expiry_groups(observations, spot_, rate_, dividend_)
    replayed_vols = jnp.zeros((observations.observation_count,), dtype=jnp.float64)
    for expiry, idx, strikes, _, _, _, _ in groups:
        slice_prices = _price_characteristic_slice(
            expected.model, spot_, strikes, expiry, rate_, dividend_, plan
        )
        slice_iv = invert_black_scholes_implied_volatility(
            slice_prices,
            spot_,
            strikes,
            expiry,
            rate_,
            dividend_yield=dividend_,
        ).volatility
        replayed_vols = replayed_vols.at[idx].set(slice_iv)
    difference = jnp.max(jnp.abs(replayed_vols - expected.fitted_implied_volatilities))
    matches = jnp.isfinite(difference) & (difference <= tol_)
    return CalibrationReplay(
        expected.fitted_implied_volatilities,
        replayed_vols,
        difference,
        tol_,
        matches,
        evidence_binding,
        expected.plan_id,
    )


@checked
def sabr_normal_implied_volatility(
    model: SABRModel,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    /,
) -> Array:
    """Hagan-Obloj normal (Bachelier) SABR implied volatility for beta in [0, 1]."""
    forward_, strike_, maturity_ = jnp.broadcast_arrays(
        jnp.asarray(forward, dtype=jnp.float64),
        jnp.asarray(strike, dtype=jnp.float64),
        jnp.asarray(maturity, dtype=jnp.float64),
    )
    forward_ = eqx.error_if(
        forward_,
        jnp.any(~jnp.isfinite(forward_))
        | jnp.any(~jnp.isfinite(strike_))
        | jnp.any(~jnp.isfinite(maturity_))
        | jnp.any(maturity_ < 0.0),
        "Normal SABR inputs must be finite with non-negative maturity.",
    )
    alpha = model.alpha
    beta = model.beta
    nu = model.volatility_of_volatility
    rho = model.correlation
    is_beta_zero = beta == 0.0

    # Exact beta = 0 normal SABR branch (admits arbitrary real forwards & strikes).
    zeta_0 = (nu / alpha) * (forward_ - strike_)
    root_0 = jnp.sqrt(jnp.maximum(1.0 - 2.0 * rho * zeta_0 + zeta_0**2, 0.0))
    x_0 = jnp.log((root_0 + zeta_0 - rho) / (1.0 - rho))
    near_0 = jnp.abs(zeta_0) < 1.0e-7
    z_over_x_0 = jnp.where(
        near_0,
        1.0 - 0.5 * rho * zeta_0 + ((2.0 - 3.0 * rho**2) / 12.0) * zeta_0**2,
        zeta_0 / jnp.where(near_0, 1.0, x_0),
    )
    normal_0 = (
        alpha * z_over_x_0 * (1.0 + ((2.0 - 3.0 * rho**2) / 24.0) * nu**2 * maturity_)
    )

    # General shifted beta in (0, 1] branch.
    f_shifted = forward_ + model.shift
    k_shifted = strike_ + model.shift
    f_shifted = eqx.error_if(
        f_shifted,
        (~is_beta_zero) & (jnp.any(f_shifted <= 0.0) | jnp.any(k_shifted <= 0.0)),
        "Shifted forward and strike must be positive when SABR beta > 0.",
    )
    safe_f = jnp.where(is_beta_zero, 1.0, f_shifted)
    safe_k = jnp.where(is_beta_zero, 1.0, k_shifted)
    log_fk = jnp.log(safe_f / safe_k)
    fk_mid = jnp.sqrt(safe_f * safe_k)
    one_minus_beta = 1.0 - beta
    half_log = 0.5 * log_fk
    u_arg = 0.5 * one_minus_beta * log_fk
    sinhc_half = jnp.where(
        jnp.abs(half_log) < 1.0e-6,
        1.0 + (half_log**2) / 6.0,
        jnp.sinh(half_log) / jnp.where(jnp.abs(half_log) < 1.0e-6, 1.0, half_log),
    )
    sinhc_u = jnp.where(
        jnp.abs(u_arg) < 1.0e-6,
        1.0 + (u_arg**2) / 6.0,
        jnp.sinh(u_arg) / jnp.where(jnp.abs(u_arg) < 1.0e-6, 1.0, u_arg),
    )
    fk_1mb = fk_mid**one_minus_beta
    delta_int = fk_1mb * log_fk * sinhc_u
    zeta = (nu / alpha) * delta_int
    root = jnp.sqrt(jnp.maximum(1.0 - 2.0 * rho * zeta + zeta**2, 0.0))
    x_z = jnp.log((root + zeta - rho) / (1.0 - rho))
    near_atm = jnp.abs(zeta) < 1.0e-7
    z_over_x = jnp.where(
        near_atm,
        1.0 - 0.5 * rho * zeta + ((2.0 - 3.0 * rho**2) / 12.0) * zeta**2,
        zeta / jnp.where(near_atm, 1.0, x_z),
    )
    leading = alpha * (fk_mid**beta) * (sinhc_half / sinhc_u) * z_over_x
    time_corr = 1.0 + maturity_ * (
        (beta * (beta - 2.0) / 24.0) * (alpha**2 / (fk_1mb**2))
        + 0.25 * rho * beta * nu * alpha / fk_1mb
        + ((2.0 - 3.0 * rho**2) / 24.0) * nu**2
    )
    normal_general = leading * time_corr
    return jnp.where(is_beta_zero, normal_0, normal_general)


def _sabr_implied_vol(
    model: SABRModel,
    forward: Array,
    strikes: Array,
    maturity: Array,
    convention: SABRConvention,
) -> Array:
    match convention:
        case "shifted_lognormal":
            return model.implied_volatility(forward, strikes, maturity)
        case "normal":
            return sabr_normal_implied_volatility(model, forward, strikes, maturity)
        case _:
            assert_never(convention)


def _sabr_call_prices(
    forward: Array,
    strikes: Array,
    maturity: Array,
    volatilities: Array,
    shift: Array,
    convention: SABRConvention,
) -> Array:
    discount = jnp.asarray(1.0, dtype=jnp.float64)
    match convention:
        case "shifted_lognormal":
            return jax.vmap(
                lambda k, vol: (
                    evaluate_black76_european(
                        Black76Model(vol), forward + shift, k + shift, maturity, discount
                    ).value
                )
            )(strikes, volatilities)
        case "normal":
            return jax.vmap(
                lambda k, vol: (
                    evaluate_bachelier_european(
                        BachelierModel(vol), forward, k, maturity, discount
                    ).value
                )
            )(strikes, volatilities)
        case _:
            assert_never(convention)


def _sabr_from_raw(raw: Array, fixed_beta: float | None, shift: Array) -> SABRModel:
    alpha = jax.nn.softplus(raw[0]) + 1.0e-8
    nu = jax.nn.softplus(raw[1]) + 1.0e-8
    rho = 0.995 * jnp.tanh(raw[2])
    beta = (
        jnp.asarray(fixed_beta, dtype=jnp.float64)
        if fixed_beta is not None
        else jax.nn.sigmoid(raw[3])
    )
    return SABRModel(alpha, beta, nu, rho, shift=shift)


def _sabr_to_raw(model: SABRModel, fixed_beta: float | None) -> Array:
    u0 = _inverse_softplus(jnp.maximum(model.alpha - 1.0e-8, 1.0e-8))
    u1 = _inverse_softplus(jnp.maximum(model.volatility_of_volatility - 1.0e-8, 1.0e-8))
    u2 = jnp.arctanh(jnp.clip(model.correlation / 0.995, -0.9999, 0.9999))
    if fixed_beta is not None:
        return jnp.stack((u0, u1, u2))
    u3 = _inverse_sigmoid(model.beta)
    return jnp.stack((u0, u1, u2, u3))


@checked
def calibrate_sabr(
    strikes: ArrayLike,
    implied_volatilities: ArrayLike,
    forward: ArrayLike,
    maturity: ArrayLike,
    /,
    *,
    convention: SABRConvention = "shifted_lognormal",
    fixed_beta: float | None = 0.5,
    shift: float = 0.0,
    weights: ArrayLike | None = None,
    initial_model: SABRModel | None = None,
    maximum_steps: int = 150,
    tolerance: float = 1.0e-10,
    initial_damping: float = 1.0e-3,
    fail_on_arbitrage: bool = True,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> ParametricCalibrationResult[SABRModel]:
    """Calibrate shifted-lognormal or normal SABR smile via Levenberg-Marquardt."""
    convention_ = parse(convention, SABRConvention, "convention")
    max_steps, tol_, damping_ = _validate_optimizer_controls(
        maximum_steps, tolerance, initial_damping
    )
    if not isinstance(fail_on_arbitrage, bool):
        raise TypeError("fail_on_arbitrage must be boolean.")
    if fixed_beta is not None:
        beta_host = float(fixed_beta)
        if not isfinite(beta_host) or not 0.0 <= beta_host <= 1.0:
            raise ValueError("fixed_beta must lie in [0, 1] or be None.")
        fixed_beta = beta_host
    shift_ = _scalar_float(shift, "shift")
    forward_ = _scalar_float(forward, "forward")
    maturity_ = _scalar_float(maturity, "maturity", positive=True)
    strikes_ = jnp.asarray(strikes, dtype=jnp.float64)
    vols_ = jnp.asarray(implied_volatilities, dtype=jnp.float64)
    param_count = 3 if fixed_beta is not None else 4
    if strikes_.ndim != 1 or vols_.shape != strikes_.shape or strikes_.size < param_count:
        raise ValueError(
            f"SABR calibration requires aligned 1D arrays with at least {param_count} quotes."
        )
    weights_ = (
        jnp.ones_like(strikes_)
        if weights is None
        else jnp.asarray(weights, dtype=jnp.float64)
    )
    if weights_.shape != strikes_.shape:
        raise ValueError("weights must align with strikes.")
    strikes_ = eqx.error_if(
        strikes_,
        jnp.any(~jnp.isfinite(strikes_))
        | jnp.any(~jnp.isfinite(vols_))
        | jnp.any(vols_ <= 0.0)
        | jnp.any(~jnp.isfinite(weights_))
        | jnp.any(weights_ <= 0.0),
        "SABR strike/volatility/weight observations are invalid.",
    )
    call_prices = _sabr_call_prices(
        forward_, strikes_, maturity_, vols_, shift_, convention_
    )
    s_min, s_max, b_min, cs_ok, bf_ok, s_fin = _single_slice_arbitrage(
        strikes_, call_prices, jnp.asarray(1.0, dtype=jnp.float64)
    )
    arbitrage = ObservationArbitrageEvidence(
        s_min,
        s_max,
        b_min,
        jnp.asarray(jnp.inf, dtype=jnp.float64),
        cs_ok,
        bf_ok,
        jnp.asarray(True, dtype=jnp.bool_),
        s_fin,
        s_fin & cs_ok & bf_ok,
    )
    if fail_on_arbitrage:
        strikes_ = eqx.error_if(
            strikes_,
            ~arbitrage.valid,
            "SABR smile observations violate static call-spread or butterfly arbitrage.",
        )

    if initial_model is not None:
        seed_model = initial_model
    else:
        atm_idx = jnp.argmin(jnp.abs(strikes_ - forward_))
        atm_vol = vols_[atm_idx]
        beta_seed = (
            jnp.asarray(fixed_beta, dtype=jnp.float64)
            if fixed_beta is not None
            else jnp.asarray(0.5, dtype=jnp.float64)
        )
        match convention_:
            case "shifted_lognormal":
                alpha_seed = atm_vol * ((forward_ + shift_) ** (1.0 - beta_seed))
            case "normal":
                scale = (
                    jnp.asarray(1.0, dtype=jnp.float64)
                    if beta_seed == 0.0
                    else (forward_ + shift_) ** beta_seed
                )
                alpha_seed = atm_vol / scale
            case _:
                assert_never(convention_)
        seed_model = SABRModel(alpha_seed, beta_seed, 0.3, -0.2, shift=shift_)
    initial_raw = _sabr_to_raw(seed_model, fixed_beta)
    sqrt_w = jnp.sqrt(weights_)

    def residual_fn(raw: Array) -> Array:
        model = _sabr_from_raw(raw, fixed_beta, shift_)
        predicted = _sabr_implied_vol(model, forward_, strikes_, maturity_, convention_)
        return sqrt_w * (predicted - vols_)

    optimizer = least_squares(
        lambda parameters, _: residual_fn(parameters),
        initial_raw,
        method=LevenbergMarquardt(initial_damping=damping_),
        termination=OptimizationTermination(
            absolute_optimality=tol_,
            relative_optimality=tol_,
            absolute_step=tol_,
            relative_step=tol_,
            maximum_steps=max_steps,
        ),
    )
    raw = optimizer.parameters
    singular_values, nonsingular = _svd_jacobian_diagnostics(
        residual_fn, raw, strikes_.size, param_count
    )
    fitted_model = _sabr_from_raw(raw, fixed_beta, shift_)
    fitted_vols = _sabr_implied_vol(
        fitted_model, forward_, strikes_, maturity_, convention_
    )
    fitted_prices = _sabr_call_prices(
        forward_, strikes_, maturity_, fitted_vols, shift_, convention_
    )
    final_residuals = residual_fn(raw)
    finite = (
        jnp.all(jnp.isfinite(raw))
        & jnp.all(jnp.isfinite(fitted_vols))
        & jnp.all(jnp.isfinite(final_residuals))
    )
    converged = optimizer.successful
    status = _resolve_status(finite, converged, nonsingular, arbitrage.valid)
    evidence = CalibrationEvidence(
        finite,
        converged,
        nonsingular,
        arbitrage.valid,
        evidence_binding,
        status,
    )
    plan_id = canonical_fingerprint(
        {
            "kind": "sabr-calibration-plan",
            "convention": convention_,
            "fixed_beta": fixed_beta,
            "shift": float(shift),
            "quote_count": strikes_.size,
            "maximum_steps": max_steps,
            "tolerance": tol_,
            "initial_damping": damping_,
            "fail_on_arbitrage": fail_on_arbitrage,
        }
    )
    return ParametricCalibrationResult(
        fitted_model,
        raw,
        fitted_vols,
        fitted_prices,
        final_residuals,
        singular_values,
        optimizer.objective,
        optimizer.diagnostics.iterations,
        optimizer.status,
        arbitrage,
        evidence,
        plan_id,
    )


@checked
def replay_sabr_calibration(
    expected: ParametricCalibrationResult[SABRModel],
    strikes: ArrayLike,
    forward: ArrayLike,
    maturity: ArrayLike,
    /,
    *,
    convention: SABRConvention = "shifted_lognormal",
    tolerance: ArrayLike = 1.0e-10,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> CalibrationReplay:
    """Deterministically replay a SABR calibration result."""
    convention_ = parse(convention, SABRConvention, "convention")
    forward_ = _scalar_float(forward, "forward")
    maturity_ = _scalar_float(maturity, "maturity", positive=True)
    tol_ = _scalar_float(tolerance, "tolerance")
    tol_ = eqx.error_if(tol_, tol_ < 0.0, "replay tolerance must be non-negative.")
    strikes_ = jnp.asarray(strikes, dtype=jnp.float64)
    replayed = _sabr_implied_vol(
        expected.model, forward_, strikes_, maturity_, convention_
    )
    difference = jnp.max(jnp.abs(replayed - expected.fitted_implied_volatilities))
    matches = jnp.isfinite(difference) & (difference <= tol_)
    return CalibrationReplay(
        expected.fitted_implied_volatilities,
        replayed,
        difference,
        tol_,
        matches,
        evidence_binding,
        expected.plan_id,
    )


@checked
def extract_dupire_local_volatility(
    surface: DupireSurface,
    expiries: ArrayLike,
    log_moneyness: ArrayLike,
    /,
    *,
    fail_on_arbitrage: bool = True,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> DupireExtractionResult:
    """Extract Dupire local-variance surface via exact JAX autodiff of SVI/eSSVI."""
    if not isinstance(fail_on_arbitrage, bool):
        raise TypeError("fail_on_arbitrage must be boolean.")
    if surface.expiries.size < 2:
        raise ValueError(
            "Dupire local-volatility extraction requires a surface with at least two expiries."
        )
    expiries_ = _ordered_grid(expiries, "expiries", positive=True)
    k_grid = _ordered_grid(log_moneyness, "log_moneyness")
    expiries_ = eqx.error_if(
        expiries_,
        (expiries_[0] < surface.expiries[0]) | (expiries_[-1] > surface.expiries[-1]),
        "extraction expiries must lie within the calibrated surface expiry support.",
    )
    arbitrage = evaluate_surface_arbitrage(surface, log_moneyness_grid=k_grid)

    def w_scalar(t: Array, k: Array) -> Array:
        return surface.total_variance(t, k)

    dw_dt_fn = jax.grad(w_scalar, argnums=0)
    dw_dk_fn = jax.grad(w_scalar, argnums=1)
    d2w_dk2_fn = jax.grad(dw_dk_fn, argnums=1)

    def eval_point(t: Array, k: Array) -> tuple[Array, Array, Array, Array]:
        w = w_scalar(t, k)
        wt = dw_dt_fn(t, k)
        wk = dw_dk_fn(t, k)
        wkk = d2w_dk2_fn(t, k)
        safe_w = jnp.maximum(w, jnp.finfo(jnp.float64).eps)
        g = (
            (1.0 - k * wk / (2.0 * safe_w)) ** 2
            - 0.25 * (wk**2) * (1.0 / safe_w + 0.25)
            + 0.5 * wkk
        )
        local_var = wt / jnp.where(g > 0.0, g, jnp.nan)
        return local_var, wt, g, w

    local_var, dw_dt, density, _ = jax.vmap(
        lambda t: jax.vmap(lambda k: eval_point(t, k))(k_grid)
    )(expiries_)
    min_dt = jnp.min(dw_dt)
    min_density = jnp.min(density)
    min_lv = jnp.min(jnp.where(jnp.isfinite(local_var), local_var, -jnp.inf))
    finite = (
        jnp.all(jnp.isfinite(local_var))
        & jnp.all(jnp.isfinite(dw_dt))
        & jnp.all(jnp.isfinite(density))
    )
    positive = (min_dt > 0.0) & (min_density > 0.0) & (min_lv > 0.0)
    valid = arbitrage.valid & finite & positive
    if fail_on_arbitrage:
        local_var = eqx.error_if(
            local_var,
            ~valid,
            "Dupire extraction failed: surface violates static arbitrage or positivity.",
        )
    status = _resolve_status(
        finite,
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.asarray(True, dtype=jnp.bool_),
        arbitrage.valid & positive,
    )
    can_construct = True if isinstance(valid, jax.core.Tracer) else bool(valid)
    model: LocalVolatilityModel | None = (
        LocalVolatilityModel(expiries_, k_grid, local_var) if can_construct else None
    )
    return DupireExtractionResult(
        model,
        expiries_,
        k_grid,
        local_var,
        dw_dt,
        density,
        min_dt,
        min_density,
        min_lv,
        arbitrage,
        finite,
        positive,
        evidence_binding,
        status,
    )


def _nadaraya_watson_variance(
    log_spot: Array,
    variance: Array,
    k_grid: Array,
    bandwidth_scale: float,
) -> tuple[Array, Array]:
    """Grid-based Gaussian Nadaraya-Watson E[v_t | X_t = k_g] with wing shrinkage."""
    num_particles = log_spot.shape[0]
    spread = jnp.std(log_spot)
    bandwidth = jnp.maximum(
        bandwidth_scale * jnp.maximum(spread, 1.0e-3) * (num_particles ** (-0.2)),
        1.0e-3,
    )
    diff = (log_spot[:, None] - k_grid[None, :]) / bandwidth
    weights = jnp.exp(-0.5 * diff**2)
    weight_sum = jnp.sum(weights, axis=0)
    unconditional_mean = jnp.maximum(jnp.mean(variance), 1.0e-8)
    prior_weight = jnp.asarray(1.0e-2, dtype=jnp.float64)
    cond_var = (weights.T @ variance + prior_weight * unconditional_mean) / (
        weight_sum + prior_weight
    )
    return jnp.maximum(cond_var, 1.0e-8), weight_sum


def _validate_lsv_controls(
    num_particles: int,
    substeps_per_expiry: int,
    bandwidth_scale: float,
    leverage_bounds: tuple[float, float],
) -> tuple[int, int, float, float, float]:
    if (
        isinstance(num_particles, bool)
        or not isinstance(num_particles, int)
        or num_particles < 64
        or num_particles % 2 != 0
    ):
        raise ValueError("num_particles must be an even integer at least 64.")
    if (
        isinstance(substeps_per_expiry, bool)
        or not isinstance(substeps_per_expiry, int)
        or substeps_per_expiry < 1
    ):
        raise ValueError("substeps_per_expiry must be a positive integer.")
    bw = float(bandwidth_scale)
    if not isfinite(bw) or bw <= 0.0:
        raise ValueError("bandwidth_scale must be finite and strictly positive.")
    low_b, high_b = float(leverage_bounds[0]), float(leverage_bounds[1])
    if not (isfinite(low_b) and isfinite(high_b)) or low_b <= 0.0 or high_b <= low_b:
        raise ValueError(
            "leverage_bounds must be finite, positive, and strictly ordered."
        )
    return num_particles, substeps_per_expiry, bw, low_b, high_b


def _simulate_lsv_particle_sweep(
    variance_model: HestonModel,
    local_volatility: LocalVolatilityModel,
    expiries: Array,
    k_grid: Array,
    key: PRNGKey,
    *,
    num_particles: int,
    substeps_per_expiry: int,
    bandwidth_scale: float,
    low_sq: float,
    high_sq: float,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Run antithetic Guyon-Henry-Labordère Gyöngy particle sweep across expiries."""
    n_expiries = expiries.size
    half_p = num_particles // 2
    kappa = variance_model.mean_reversion
    theta = variance_model.long_run_variance
    xi = variance_model.volatility_of_variance
    rho = variance_model.correlation
    rho_orth = jnp.sqrt(1.0 - rho**2)

    key1, key2 = jax.random.split(key)
    z1_half = jax.random.normal(
        key1, (n_expiries, substeps_per_expiry, half_p), dtype=jnp.float64
    )
    z_ind_half = jax.random.normal(
        key2, (n_expiries, substeps_per_expiry, half_p), dtype=jnp.float64
    )
    z1_all = jnp.concatenate((z1_half, -z1_half), axis=-1)
    z_ind_all = jnp.concatenate((z_ind_half, -z_ind_half), axis=-1)
    z2_all = rho * z1_all + rho_orth * z_ind_all

    t_edges = jnp.concatenate((jnp.zeros((1,), dtype=jnp.float64), expiries))
    dt_per_expiry = jnp.diff(t_edges) / substeps_per_expiry
    k_eval = jnp.linspace(
        jnp.maximum(k_grid[0], -0.25), jnp.minimum(k_grid[-1], 0.25), 5, dtype=jnp.float64
    )
    k_eval_strikes = jnp.exp(k_eval)

    def expiry_body(
        carry: _LSVExpiryCarry,
        inputs: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[_LSVExpiryCarry, tuple[Array, Array, Array, Array, Array, Array]]:
        x_lsv, v_lsv, x_lv = carry
        t_start, t_end, dt, z1_seq, z2_seq = inputs

        def substep_body(
            sub_carry: _LSVSubstepCarry,
            sub_inputs: tuple[Array, Array, Array],
        ) -> tuple[_LSVSubstepCarry, None]:
            x_cur, v_cur, x_lv_cur = sub_carry
            step_idx, z1, z2 = sub_inputs
            t_mid = t_start + (step_idx + 0.5) * dt
            v_pos = jnp.maximum(v_cur, 0.0)
            v_active = (v_cur > 0.0).astype(jnp.float64)
            cond_var, _ = _nadaraya_watson_variance(x_cur, v_pos, k_grid, bandwidth_scale)
            lv_grid = local_volatility.variance(t_mid, k_grid)
            ell_sq_grid = jnp.clip(lv_grid / cond_var, low_sq, high_sq)
            ell_sq_p = linear_interpolate(k_grid, ell_sq_grid, x_cur).values
            sqrt_v_dt = jnp.sqrt(v_pos * dt)
            x_raw = (
                x_cur - 0.5 * ell_sq_p * v_pos * dt + jnp.sqrt(ell_sq_p) * sqrt_v_dt * z1
            )
            x_next = x_raw - jnp.log(jnp.mean(jnp.exp(x_raw)))
            v_next = (
                v_cur
                + kappa * (theta - v_pos) * dt
                + xi * sqrt_v_dt * z2
                + 0.25 * (xi**2) * dt * (z2**2 - 1.0) * v_active
            )
            lv_p = local_volatility.variance(t_mid, x_lv_cur)
            x_lv_raw = x_lv_cur - 0.5 * lv_p * dt + jnp.sqrt(lv_p * dt) * z1
            x_lv_next = x_lv_raw - jnp.log(jnp.mean(jnp.exp(x_lv_raw)))
            return (x_next, v_next, x_lv_next), None

        step_indices = jnp.arange(substeps_per_expiry, dtype=jnp.float64)
        (x_end, v_end, x_lv_end), _ = jax.lax.scan(
            substep_body, (x_lsv, v_lsv, x_lv), (step_indices, z1_seq, z2_seq)
        )
        v_end_pos = jnp.maximum(v_end, 0.0)
        cond_var_end, weight_sum_end = _nadaraya_watson_variance(
            x_end, v_end_pos, k_grid, bandwidth_scale
        )
        lv_end = local_volatility.variance(t_end, k_grid)
        ell_sq_end = jnp.clip(lv_end / cond_var_end, low_sq, high_sq)
        gyongy_res = jnp.max(
            jnp.where(
                weight_sum_end >= 1.0, jnp.abs(ell_sq_end * cond_var_end - lv_end), 0.0
            )
        )
        c_lsv = jnp.mean(
            jnp.maximum(jnp.exp(x_end[:, None]) - k_eval_strikes[None, :], 0.0), axis=0
        )
        c_lv = jnp.mean(
            jnp.maximum(jnp.exp(x_lv_end[:, None]) - k_eval_strikes[None, :], 0.0), axis=0
        )
        intrinsic = jnp.maximum(1.0 - k_eval_strikes, 0.0)
        iv_lsv = invert_black76_implied_volatility(
            jnp.maximum(c_lsv, intrinsic + 1.0e-10),
            1.0,
            k_eval_strikes,
            t_end,
            1.0,
        ).volatility
        iv_lv = invert_black76_implied_volatility(
            jnp.maximum(c_lv, intrinsic + 1.0e-10),
            1.0,
            k_eval_strikes,
            t_end,
            1.0,
        ).volatility
        price_diff = jnp.max(jnp.abs(c_lsv - c_lv))
        iv_diff = jnp.max(jnp.abs(iv_lsv - iv_lv))
        martingale_err = jnp.abs(jnp.mean(jnp.exp(x_end)) - 1.0)
        return (x_end, v_end, x_lv_end), (
            ell_sq_end,
            cond_var_end,
            gyongy_res,
            price_diff,
            iv_diff,
            martingale_err,
        )

    init_x = jnp.zeros((num_particles,), dtype=jnp.float64)
    init_v = jnp.full(
        (num_particles,), variance_model.initial_variance, dtype=jnp.float64
    )
    _, outputs = jax.lax.scan(
        expiry_body,
        (init_x, init_v, init_x),
        (t_edges[:-1], expiries, dt_per_expiry, z1_all, z2_all),
    )
    return outputs


@checked
def calibrate_gyongy_lsv_leverage(
    variance_model: HestonModel,
    local_volatility: LocalVolatilityModel,
    spot: ArrayLike,
    rate: ArrayLike,
    expiries: ArrayLike,
    log_moneyness: ArrayLike,
    key: PRNGKey,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    num_particles: int = 4096,
    substeps_per_expiry: int = 8,
    bandwidth_scale: float = 1.5,
    leverage_bounds: tuple[float, float] = (0.1, 5.0),
    reference_variance: ArrayLike | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> LSVCalibrationResult:
    """Calibrate LSV leverage surface via Guyon-Henry-Labordère Gyöngy particle method."""
    n_particles, n_substeps, bw, lev_low, lev_high = _validate_lsv_controls(
        num_particles, substeps_per_expiry, bandwidth_scale, leverage_bounds
    )
    spot_ = _scalar_float(spot, "spot", positive=True)
    rate_ = _scalar_float(rate, "rate")
    dividend_ = _scalar_float(dividend_yield, "dividend_yield")
    del spot_, rate_, dividend_
    expiries_ = _ordered_grid(expiries, "expiries", positive=True)
    k_grid = _ordered_grid(log_moneyness, "log_moneyness")
    v_ref = (
        variance_model.long_run_variance
        if reference_variance is None
        else _scalar_float(reference_variance, "reference_variance", positive=True)
    )
    ell_sq_rows, cond_var_rows, gyongy_rows, price_diffs, iv_diffs, mart_errs = (
        _simulate_lsv_particle_sweep(
            variance_model,
            local_volatility,
            expiries_,
            k_grid,
            key,
            num_particles=n_particles,
            substeps_per_expiry=n_substeps,
            bandwidth_scale=bw,
            low_sq=lev_low**2,
            high_sq=lev_high**2,
        )
    )
    leverage_variance = v_ref * ell_sq_rows
    leverage_surface = LocalVolatilityModel(expiries_, k_grid, leverage_variance)
    lsv_model = LocalStochasticVolatilityModel(
        variance_model, leverage_surface, reference_variance=v_ref
    )
    max_price_diff = jnp.max(price_diffs)
    max_iv_err = jnp.max(iv_diffs)
    max_gyongy = jnp.max(gyongy_rows)
    max_mart = jnp.max(mart_errs)
    lev_sqrt = jnp.sqrt(ell_sq_rows)
    lev_min = jnp.min(lev_sqrt)
    lev_max = jnp.max(lev_sqrt)
    finite = (
        jnp.all(jnp.isfinite(leverage_variance))
        & jnp.all(jnp.isfinite(cond_var_rows))
        & jnp.isfinite(max_price_diff)
        & jnp.isfinite(max_iv_err)
        & jnp.isfinite(max_gyongy)
    )
    marginal_valid = (
        finite
        & jnp.all(leverage_variance > 0.0)
        & (max_mart < 1.0e-8)
        & (max_price_diff <= 2.5e-2)
        & (max_iv_err <= 5.0e-2)
        & (max_gyongy <= 1.0e-3)
    )
    marginal_evidence = LSVMarginalEvidence(
        max_price_diff,
        max_iv_err,
        max_gyongy,
        max_mart,
        lev_min,
        lev_max,
        finite,
        marginal_valid,
    )
    status = _resolve_status(
        finite,
        marginal_valid,
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.asarray(True, dtype=jnp.bool_),
    )
    evidence = CalibrationEvidence(
        finite,
        marginal_valid,
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.asarray(True, dtype=jnp.bool_),
        evidence_binding,
        status,
    )
    plan_id = canonical_fingerprint(
        {
            "kind": "gyongy-lsv-leverage-calibration",
            "expiry_count": expiries_.size,
            "strike_count": k_grid.size,
            "num_particles": n_particles,
            "substeps_per_expiry": n_substeps,
            "bandwidth_scale": bw,
            "leverage_bounds": [lev_low, lev_high],
        }
    )
    return LSVCalibrationResult(
        lsv_model,
        leverage_variance,
        cond_var_rows,
        marginal_evidence,
        evidence,
        plan_id,
    )


__all__ = [
    "CalibrationEvidence",
    "CalibrationFamily",
    "CalibrationObjective",
    "CalibrationPlan",
    "CalibrationReplay",
    "CalibrationResult",
    "CalibrationStatus",
    "CharacteristicPricingPlan",
    "DupireExtractionResult",
    "DupireSurface",
    "LSVCalibrationResult",
    "LSVMarginalEvidence",
    "ObservationArbitrageEvidence",
    "ParametricCalibrationResult",
    "PreparedCalibration",
    "SABRConvention",
    "calibrate_bates",
    "calibrate_gyongy_lsv_leverage",
    "calibrate_heston",
    "calibrate_sabr",
    "compile_calibration",
    "evaluate_calibration",
    "evaluate_observation_arbitrage",
    "extract_dupire_local_volatility",
    "prepare_calibration",
    "replay_calibration",
    "replay_characteristic_calibration",
    "replay_sabr_calibration",
    "sabr_normal_implied_volatility",
]
