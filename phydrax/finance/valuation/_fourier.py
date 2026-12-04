#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Characteristic-function Fourier and COS valuation routes."""

from __future__ import annotations

from math import isfinite
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import Array
from jax.typing import ArrayLike

from ..._strict import StrictModule
from ...ein import contract
from ...typing import checked, parse
from ..contracts._options import OptionType
from ..core._currency import Currency
from ..core._evidence import FinanceEvidenceBinding
from ..core._laws import PricingLaw
from ..models._diffusion import HestonModel
from ..models._jump import (
    BatesModel,
    CGMYModel,
    KouJumpDiffusionModel,
    MertonJumpDiffusionModel,
    NormalInverseGaussianModel,
    VarianceGammaModel,
)
from ._types import ValuationEvidence, ValuationResult


type CharacteristicModel = (
    HestonModel
    | BatesModel
    | MertonJumpDiffusionModel
    | KouJumpDiffusionModel
    | VarianceGammaModel
    | NormalInverseGaussianModel
    | CGMYModel
)

_FOURIER_STRIKE_BATCH_SIZE = 32


def _kind(value: OptionType | str) -> OptionType:
    if isinstance(value, OptionType):
        return parse(value, OptionType, "option_type")
    if isinstance(value, str):
        try:
            return parse(OptionType(value), OptionType, "option_type")
        except ValueError as exc:
            raise ValueError("option_type must be call or put.") from exc
    raise TypeError("option_type must be OptionType or a valid option-type string.")


def _positive_integer(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}.")
    return value


def _validate_fourier_plan_args(
    damping: float, upper_frequency: float, num_nodes: int
) -> tuple[float, float, int]:
    damping_ = float(damping)
    upper = float(upper_frequency)
    if not isfinite(damping_) or damping_ <= 0.0:
        raise ValueError("Fourier damping must be finite and strictly positive.")
    if not isfinite(upper) or upper <= 0.0:
        raise ValueError("upper_frequency must be finite and strictly positive.")
    return damping_, upper, _positive_integer(num_nodes, "num_nodes", 32)


def _validate_cos_plan_args(num_terms: int, truncation_width: float) -> tuple[int, float]:
    width = float(truncation_width)
    if not isfinite(width) or width <= 2.0:
        raise ValueError("truncation_width must be finite and greater than two.")
    return _positive_integer(num_terms, "num_terms", 16), width


@final
class CharacteristicFourierPlan(StrictModule):
    """Carr-Madan damped Fourier quadrature plan for characteristic models."""

    damping: float = eqx.field(static=True)
    upper_frequency: float = eqx.field(static=True)
    num_nodes: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        damping: float = 1.5,
        upper_frequency: float = 150.0,
        num_nodes: int = 4096,
    ) -> None:
        self.damping, self.upper_frequency, self.num_nodes = _validate_fourier_plan_args(
            damping, upper_frequency, num_nodes
        )


@final
class CharacteristicCOSPlan(StrictModule):
    """Fang-Oosterlee COS expansion plan on a cumulant-scaled log-price interval."""

    num_terms: int = eqx.field(static=True)
    truncation_width: float = eqx.field(static=True)

    def __init__(self, *, num_terms: int = 256, truncation_width: float = 12.0) -> None:
        self.num_terms, self.truncation_width = _validate_cos_plan_args(
            num_terms, truncation_width
        )


@final
class HestonFourierPlan(StrictModule):
    """Carr-Madan quadrature with an explicit admissible damping moment."""

    damping: float = eqx.field(static=True)
    upper_frequency: float = eqx.field(static=True)
    num_nodes: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        damping: float = 1.5,
        upper_frequency: float = 150.0,
        num_nodes: int = 4096,
    ) -> None:
        self.damping, self.upper_frequency, self.num_nodes = _validate_fourier_plan_args(
            damping, upper_frequency, num_nodes
        )


@final
class HestonCOSPlan(StrictModule):
    """COS density expansion on a cumulant-scaled log-price interval."""

    num_terms: int = eqx.field(static=True)
    truncation_width: float = eqx.field(static=True)

    def __init__(self, *, num_terms: int = 256, truncation_width: float = 12.0) -> None:
        self.num_terms, self.truncation_width = _validate_cos_plan_args(
            num_terms, truncation_width
        )


def _model_route_prefix(model: CharacteristicModel) -> str:
    if isinstance(model, HestonModel):
        return "heston"
    if isinstance(model, BatesModel):
        return "bates"
    if isinstance(model, MertonJumpDiffusionModel):
        return "merton"
    if isinstance(model, KouJumpDiffusionModel):
        return "kou"
    if isinstance(model, VarianceGammaModel):
        return "variance-gamma"
    if isinstance(model, NormalInverseGaussianModel):
        return "nig"
    return "cgmy"


def _heston_log_characteristic_exponent(
    model: HestonModel, frequency: Array, maturity: Array
) -> Array:
    """Albrecher little-trap Heston log-CF exponent excluding risk-neutral carry."""
    kappa = model.mean_reversion
    theta = model.long_run_variance
    xi = model.volatility_of_variance
    rho = model.correlation
    iu = 1j * frequency
    beta = kappa - rho * xi * iu
    discriminant = jnp.sqrt(beta**2 + xi**2 * (frequency**2 + iu))
    ratio = (beta - discriminant) / (beta + discriminant)
    decay = jnp.exp(-discriminant * maturity)
    denominator = 1.0 - ratio * decay
    c_term = (kappa * theta / xi**2) * (
        (beta - discriminant) * maturity - 2.0 * jnp.log(denominator / (1.0 - ratio))
    )
    d_term = ((beta - discriminant) / xi**2) * (1.0 - decay) / denominator
    return c_term + d_term * model.initial_variance


def _validate_moment_strip(model: CharacteristicModel, frequency: Array) -> Array:
    """Ensure complex contour Im(u) stays inside the model's analyticity strip."""
    imag = jnp.imag(frequency)
    if isinstance(model, KouJumpDiffusionModel):
        invalid = jnp.any(model.upward_rate + imag <= 0.0) | jnp.any(
            model.downward_rate - imag <= 0.0
        )
        return eqx.error_if(
            frequency,
            invalid,
            "Kou characteristic-function frequency lies outside its exponential moment strip.",
        )
    if isinstance(model, CGMYModel):
        invalid = jnp.any(model.right_rate + imag <= 0.0) | jnp.any(
            model.left_rate - imag <= 0.0
        )
        return eqx.error_if(
            frequency,
            invalid,
            "CGMY characteristic-function frequency lies outside its exponential moment strip.",
        )
    if isinstance(model, NormalInverseGaussianModel):
        invalid = jnp.any(jnp.abs(model.skew - imag) >= model.tail)
        return eqx.error_if(
            frequency,
            invalid,
            "NIG characteristic-function frequency lies outside its exponential moment strip.",
        )
    if isinstance(model, VarianceGammaModel):
        argument = (
            1.0
            + model.skew * model.variance_rate * imag
            - 0.5 * model.volatility**2 * model.variance_rate * imag**2
        )
        return eqx.error_if(
            frequency,
            jnp.any(argument <= 0.0),
            "Variance-gamma characteristic-function frequency lies outside its moment strip.",
        )
    return frequency


def _characteristic_exponent(
    model: CharacteristicModel, frequency: Array, maturity: Array
) -> Array:
    if isinstance(model, HestonModel):
        return _heston_log_characteristic_exponent(model, frequency, maturity)
    if isinstance(model, BatesModel):
        return _heston_log_characteristic_exponent(
            model.heston, frequency, maturity
        ) + maturity * model.jump_characteristic_exponent(frequency)
    return maturity * model.characteristic_exponent(frequency)


@checked
def log_price_characteristic_function(
    model: CharacteristicModel,
    frequency: ArrayLike,
    spot: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
    /,
) -> Array:
    """Characteristic function of log spot under supplied risk-neutral carry."""
    u = jnp.asarray(frequency, dtype=jnp.complex128)
    spot_ = jnp.asarray(spot, dtype=jnp.float64)
    maturity_ = jnp.asarray(maturity, dtype=jnp.float64)
    rate_ = jnp.asarray(rate, dtype=jnp.float64)
    dividend = jnp.asarray(dividend_yield, dtype=jnp.float64)
    spot_ = eqx.error_if(
        spot_,
        jnp.any(~jnp.isfinite(spot_))
        | jnp.any(spot_ <= 0.0)
        | jnp.any(~jnp.isfinite(maturity_))
        | jnp.any(maturity_ < 0.0)
        | jnp.any(~jnp.isfinite(rate_))
        | jnp.any(~jnp.isfinite(dividend))
        | jnp.any(~jnp.isfinite(u)),
        "Characteristic-function market inputs are invalid.",
    )
    u = _validate_moment_strip(model, u)
    drift = 1j * u * (jnp.log(spot_) + (rate_ - dividend) * maturity_)
    exponent = drift + _characteristic_exponent(model, u, maturity_)
    value = jnp.exp(exponent)
    return eqx.error_if(
        value,
        jnp.any(~jnp.isfinite(value)),
        "Characteristic function is non-finite; requested complex moment is not admissible.",
    )


@checked
def heston_log_price_characteristic_function(
    model: HestonModel,
    frequency: ArrayLike,
    spot: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
    /,
) -> Array:
    """Stable little-trap Heston characteristic function under supplied Q carry."""
    return log_price_characteristic_function(
        model, frequency, spot, maturity, rate, dividend_yield
    )


def _heston_cumulants(model: HestonModel, maturity: Array) -> tuple[Array, Array, Array]:
    """Exact first and second cumulants of Heston log-return (corrected Fang-Oosterlee)."""
    kappa = model.mean_reversion
    theta = model.long_run_variance
    xi = model.volatility_of_variance
    rho = model.correlation
    v0 = model.initial_variance
    ek = jnp.exp(-kappa * maturity)
    e2k = jnp.exp(-2.0 * kappa * maturity)
    c1 = (1.0 - ek) * (theta - v0) / (2.0 * kappa) - 0.5 * theta * maturity
    c2 = (1.0 / (8.0 * kappa**3)) * (
        xi * maturity * kappa * ek * (v0 - theta) * (8.0 * kappa * rho - 4.0 * xi)
        + kappa * rho * xi * (1.0 - ek) * (16.0 * theta - 8.0 * v0)
        + 2.0
        * theta
        * kappa
        * maturity
        * (-4.0 * kappa * rho * xi + xi**2 + 4.0 * kappa**2)
        + xi**2 * ((theta - 2.0 * v0) * e2k + theta * (4.0 * ek - 5.0) + 2.0 * v0)
        + 8.0 * kappa**2 * (v0 - theta) * (1.0 - ek)
    )
    c4 = jnp.asarray(0.0, dtype=maturity.dtype)
    return c1, jnp.maximum(c2, 0.0), c4


def _levy_cumulants(
    model: (
        MertonJumpDiffusionModel
        | KouJumpDiffusionModel
        | VarianceGammaModel
        | NormalInverseGaussianModel
        | CGMYModel
    ),
    maturity: Array,
) -> tuple[Array, Array, Array]:
    """Exact first, second, and fourth cumulants of Lévy log-return."""
    if isinstance(model, MertonJumpDiffusionModel):
        lam = model.jump_intensity
        mu_j = model.jump_mean
        sig_j = model.jump_volatility
        c1 = maturity * (
            -0.5 * model.diffusion_volatility**2
            - model.exponential_compensator
            + lam * mu_j
        )
        c2 = maturity * (model.diffusion_volatility**2 + lam * (mu_j**2 + sig_j**2))
        c4 = maturity * lam * (mu_j**4 + 6.0 * mu_j**2 * sig_j**2 + 3.0 * sig_j**4)
        return c1, c2, c4
    if isinstance(model, KouJumpDiffusionModel):
        lam = model.jump_intensity
        p = model.upward_probability
        q = 1.0 - p
        e1 = model.upward_rate
        e2 = model.downward_rate
        c1 = maturity * (
            -0.5 * model.diffusion_volatility**2
            - model.exponential_compensator
            + lam * (p / e1 - q / e2)
        )
        c2 = maturity * (
            model.diffusion_volatility**2 + 2.0 * lam * (p / e1**2 + q / e2**2)
        )
        c4 = 24.0 * maturity * lam * (p / e1**4 + q / e2**4)
        return c1, c2, c4
    if isinstance(model, VarianceGammaModel):
        sigma = model.volatility
        skew = model.skew
        nu = model.variance_rate
        c1 = maturity * (skew + model.exponential_compensator)
        c2 = maturity * (sigma**2 + nu * skew**2)
        c4 = (
            3.0
            * maturity
            * (sigma**4 * nu + 2.0 * skew**4 * nu**3 + 4.0 * sigma**2 * skew**2 * nu**2)
        )
        return c1, c2, c4
    if isinstance(model, NormalInverseGaussianModel):
        alpha = model.tail
        beta = model.skew
        delta = model.scale
        gamma_sq = alpha**2 - beta**2
        gamma = jnp.sqrt(gamma_sq)
        c1 = maturity * (delta * beta / gamma - model.exponential_compensator)
        c2 = maturity * delta * alpha**2 / (gamma_sq * gamma)
        c4 = (
            3.0
            * maturity
            * delta
            * alpha**2
            * (alpha**2 + 4.0 * beta**2)
            / (gamma_sq**3 * gamma)
        )
        return c1, c2, c4
    scale = model.scale
    left = model.left_rate
    right = model.right_rate
    activity = model.activity
    c1 = maturity * (
        scale
        * jsp.special.gamma(1.0 - activity)
        * (right ** (activity - 1.0) - left ** (activity - 1.0))
        - model.exponential_compensator
    )
    c2 = (
        maturity
        * scale
        * jsp.special.gamma(2.0 - activity)
        * (right ** (activity - 2.0) + left ** (activity - 2.0))
    )
    c4 = (
        maturity
        * scale
        * jsp.special.gamma(4.0 - activity)
        * (right ** (activity - 4.0) + left ** (activity - 4.0))
    )
    return c1, c2, c4


def _log_price_cumulants(
    model: CharacteristicModel,
    spot: Array,
    maturity: Array,
    rate: Array,
    dividend: Array,
) -> tuple[Array, Array, Array]:
    drift = jnp.log(spot) + (rate - dividend) * maturity
    if isinstance(model, HestonModel):
        c1, c2, c4 = _heston_cumulants(model, maturity)
        return drift + c1, c2, c4
    if isinstance(model, BatesModel):
        c1_h, c2_h, c4_h = _heston_cumulants(model.heston, maturity)
        lam = model.jump_intensity
        mu_j = model.jump_mean
        sig_j = model.jump_volatility
        c1_j = maturity * (lam * mu_j - model.exponential_compensator)
        c2_j = maturity * lam * (mu_j**2 + sig_j**2)
        c4_j = maturity * lam * (mu_j**4 + 6.0 * mu_j**2 * sig_j**2 + 3.0 * sig_j**4)
        return drift + c1_h + c1_j, c2_h + c2_j, c4_h + c4_j
    c1, c2, c4 = _levy_cumulants(model, maturity)
    return drift + c1, c2, c4


def _batched_market_inputs(
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    dividend_yield: ArrayLike,
    notional: ArrayLike,
    *,
    allow_batched_strikes: bool,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    spot_ = jnp.asarray(spot, dtype=jnp.float64)
    strike_ = jnp.asarray(strike, dtype=jnp.float64)
    maturity_ = jnp.asarray(maturity, dtype=jnp.float64)
    rate_ = jnp.asarray(rate, dtype=jnp.float64)
    dividend = jnp.asarray(dividend_yield, dtype=jnp.float64)
    notional_ = jnp.asarray(notional, dtype=jnp.float64)
    if any(value.shape != () for value in (spot_, maturity_, rate_, dividend)):
        raise ValueError(
            "transform valuation requires scalar spot, maturity, rate, and dividend_yield."
        )
    if allow_batched_strikes:
        if strike_.ndim > 1 or strike_.size < 1:
            raise ValueError("strike must be a scalar or non-empty 1D array.")
        if notional_.shape not in ((), strike_.shape):
            raise ValueError("notional must be scalar or match strike shape.")
    else:
        if strike_.shape != ():
            raise ValueError(
                "transform valuation currently requires scalar market inputs."
            )
        if notional_.shape != ():
            raise ValueError("notional must be scalar.")
    invalid = (
        ~jnp.isfinite(spot_)
        | jnp.any(~jnp.isfinite(strike_))
        | ~jnp.isfinite(maturity_)
        | ~jnp.isfinite(rate_)
        | ~jnp.isfinite(dividend)
        | jnp.any(~jnp.isfinite(notional_))
        | (spot_ <= 0.0)
        | jnp.any(strike_ <= 0.0)
        | (maturity_ <= 0.0)
        | jnp.any(notional_ <= 0.0)
    )
    spot_ = eqx.error_if(
        spot_,
        invalid,
        "transform valuation requires positive spot/strike/maturity/notional and finite carry.",
    )
    return spot_, strike_, maturity_, rate_, dividend, notional_


def _bounds(
    spot: Array,
    strike: Array,
    maturity: Array,
    rate: Array,
    dividend: Array,
    kind: OptionType,
) -> tuple[Array, Array]:
    discount = jnp.exp(-rate * maturity)
    carry = jnp.exp(-dividend * maturity)
    spot_pv = jnp.broadcast_to(spot * carry, strike.shape)
    strike_pv = strike * discount
    if kind is OptionType.CALL:
        return jnp.maximum(spot_pv - strike_pv, 0.0), spot_pv
    return jnp.maximum(strike_pv - spot_pv, 0.0), strike_pv


def _fourier_call_quadrature(
    frequencies: Array,
    transform: Array,
    weights: Array,
    spacing: Array,
    alpha: Array,
    log_strike: Array,
) -> tuple[Array, Array]:
    weighted_transform = weights * transform
    tail_frequencies = frequencies[-8:]
    tail_transform = transform[-8:]

    def one_strike(k: Array) -> tuple[Array, Array]:
        integral = jnp.real(jnp.sum(jnp.exp(-1j * frequencies * k) * weighted_transform))
        call = jnp.exp(-alpha * k) * spacing * integral / jnp.pi
        tail_integrand = jnp.real(jnp.exp(-1j * tail_frequencies * k) * tail_transform)
        tail = spacing * jnp.sum(jnp.abs(tail_integrand)) * jnp.exp(-alpha * k) / jnp.pi
        return call, tail

    if log_strike.ndim == 0:
        return one_strike(log_strike)
    return jax.lax.map(one_strike, log_strike, batch_size=_FOURIER_STRIKE_BATCH_SIZE)


def _evaluate_fourier_core(
    model: CharacteristicModel,
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    damping: float,
    upper_frequency: float,
    num_nodes: int,
    *,
    dividend_yield: ArrayLike,
    option_type: OptionType | str,
    notional: ArrayLike,
    currency: Currency | None,
    evidence_binding: FinanceEvidenceBinding | None,
    pricing_law: PricingLaw | None,
    route: str,
    allow_batched_strikes: bool,
) -> ValuationResult:
    kind = _kind(option_type)
    spot_, strike_, maturity_, rate_, dividend, notional_ = _batched_market_inputs(
        spot,
        strike,
        maturity,
        rate,
        dividend_yield,
        notional,
        allow_batched_strikes=allow_batched_strikes,
    )
    frequencies = jnp.linspace(0.0, upper_frequency, num_nodes, dtype=jnp.float64)
    alpha = jnp.asarray(damping, dtype=jnp.float64)
    shifted = frequencies - 1j * (alpha + 1.0)
    characteristic = log_price_characteristic_function(
        model, shifted, spot_, maturity_, rate_, dividend
    )
    denominator = (
        alpha**2 + alpha - frequencies**2 + 1j * (2.0 * alpha + 1.0) * frequencies
    )
    transform = jnp.exp(-rate_ * maturity_) * characteristic / denominator
    transform = eqx.error_if(
        transform,
        jnp.any(~jnp.isfinite(transform)),
        "Fourier damping requests a non-finite characteristic moment.",
    )
    spacing = frequencies[1] - frequencies[0]
    weights = jnp.ones_like(frequencies).at[0].set(0.5).at[-1].set(0.5)
    log_strike = jnp.log(strike_)
    call, tail = _fourier_call_quadrature(
        frequencies, transform, weights, spacing, alpha, log_strike
    )
    parity = spot_ * jnp.exp(-dividend * maturity_) - strike_ * jnp.exp(
        -rate_ * maturity_
    )
    value = notional_ * (call if kind is OptionType.CALL else call - parity)
    lower, upper = _bounds(spot_, strike_, maturity_, rate_, dividend, kind)
    evidence = ValuationEvidence(
        route=route,
        finite=jnp.all(jnp.isfinite(value)),
        error_estimate=notional_ * tail,
        binding=evidence_binding,
        pricing_law=pricing_law,
    )
    return ValuationResult(
        value,
        evidence,
        lower_bound=notional_ * lower,
        upper_bound=notional_ * upper,
        currency=currency,
        diagnostics={"tail_bound": tail, "frequency_spacing": spacing},
    )


def _cos_put_payoff_coefficients(
    frequencies: Array, lower: Array, upper: Array, log_strike: Array
) -> Array:
    """Fang-Oosterlee put payoff coefficients on [lower, log_strike] (avoids exp(upper))."""
    omega = frequencies
    delta = log_strike[..., None] - lower
    angle = omega * delta
    chi = (
        jnp.exp(log_strike[..., None]) * (jnp.cos(angle) + omega * jnp.sin(angle))
        - jnp.exp(lower)
    ) / (1.0 + omega**2)
    safe_omega = jnp.where(omega == 0.0, 1.0, omega)
    psi = jnp.where(omega == 0.0, delta, jnp.sin(angle) / safe_omega)
    return (2.0 / (upper - lower)) * (jnp.exp(log_strike[..., None]) * psi - chi)


def _evaluate_cos_core(
    model: CharacteristicModel,
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    num_terms: int,
    truncation_width: float,
    *,
    dividend_yield: ArrayLike,
    option_type: OptionType | str,
    notional: ArrayLike,
    currency: Currency | None,
    evidence_binding: FinanceEvidenceBinding | None,
    pricing_law: PricingLaw | None,
    route: str,
    allow_batched_strikes: bool,
) -> ValuationResult:
    kind = _kind(option_type)
    spot_, strike_, maturity_, rate_, dividend, notional_ = _batched_market_inputs(
        spot,
        strike,
        maturity,
        rate,
        dividend_yield,
        notional,
        allow_batched_strikes=allow_batched_strikes,
    )
    c1, c2, c4 = _log_price_cumulants(model, spot_, maturity_, rate_, dividend)
    scale = jnp.sqrt(
        jnp.maximum(c2 + jnp.sqrt(jnp.maximum(c4, 0.0)), jnp.finfo(jnp.float64).eps)
    )
    lower = c1 - truncation_width * scale
    upper = c1 + truncation_width * scale
    log_strike = jnp.log(strike_)
    spot_ = eqx.error_if(
        spot_,
        jnp.any((log_strike <= lower) | (log_strike >= upper)),
        "COS truncation interval does not contain log strike; increase truncation_width.",
    )
    indices = jnp.arange(num_terms, dtype=jnp.float64)
    frequencies = indices * jnp.pi / (upper - lower)
    characteristic = log_price_characteristic_function(
        model, frequencies, spot_, maturity_, rate_, dividend
    )
    density_terms = jnp.real(characteristic * jnp.exp(-1j * frequencies * lower))
    density_terms = density_terms.at[0].multiply(0.5)
    payoff_coefficients = _cos_put_payoff_coefficients(
        frequencies, lower, upper, log_strike
    )
    discount = jnp.exp(-rate_ * maturity_)
    if log_strike.ndim == 0:
        put = discount * contract("n,n->", payoff_coefficients, density_terms)
    else:
        put = discount * contract("mn,n->m", payoff_coefficients, density_terms)
    parity = spot_ * jnp.exp(-dividend * maturity_) - strike_ * discount
    value = notional_ * (put + parity if kind is OptionType.CALL else put)
    no_arb_lower, no_arb_upper = _bounds(spot_, strike_, maturity_, rate_, dividend, kind)
    tail = discount * jnp.sum(
        jnp.abs(payoff_coefficients[..., -8:] * density_terms[-8:]), axis=-1
    )
    evidence = ValuationEvidence(
        route=route,
        finite=jnp.all(jnp.isfinite(value)),
        error_estimate=notional_ * tail,
        binding=evidence_binding,
        pricing_law=pricing_law,
    )
    return ValuationResult(
        value,
        evidence,
        lower_bound=notional_ * no_arb_lower,
        upper_bound=notional_ * no_arb_upper,
        currency=currency,
        diagnostics={
            "truncation_lower": lower,
            "truncation_upper": upper,
            "tail_bound": tail,
        },
    )


@checked
def evaluate_characteristic_fourier(
    model: CharacteristicModel,
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    plan: CharacteristicFourierPlan,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    option_type: OptionType | str = OptionType.CALL,
    notional: ArrayLike = 1.0,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> ValuationResult:
    """Carr-Madan damped Fourier valuation supporting scalar or 1D batched strikes."""
    return _evaluate_fourier_core(
        model,
        spot,
        strike,
        maturity,
        rate,
        plan.damping,
        plan.upper_frequency,
        plan.num_nodes,
        dividend_yield=dividend_yield,
        option_type=option_type,
        notional=notional,
        currency=currency,
        evidence_binding=evidence_binding,
        pricing_law=pricing_law,
        route=f"{_model_route_prefix(model)}-carr-madan-fourier",
        allow_batched_strikes=True,
    )


@checked
def evaluate_characteristic_cos(
    model: CharacteristicModel,
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    plan: CharacteristicCOSPlan,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    option_type: OptionType | str = OptionType.CALL,
    notional: ArrayLike = 1.0,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> ValuationResult:
    """Fang-Oosterlee COS valuation supporting scalar or 1D batched strikes."""
    return _evaluate_cos_core(
        model,
        spot,
        strike,
        maturity,
        rate,
        plan.num_terms,
        plan.truncation_width,
        dividend_yield=dividend_yield,
        option_type=option_type,
        notional=notional,
        currency=currency,
        evidence_binding=evidence_binding,
        pricing_law=pricing_law,
        route=f"{_model_route_prefix(model)}-cos",
        allow_batched_strikes=True,
    )


@checked
def evaluate_heston_fourier(
    model: HestonModel,
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    plan: HestonFourierPlan,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    option_type: OptionType | str = OptionType.CALL,
    notional: ArrayLike = 1.0,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> ValuationResult:
    """Carr-Madan damped Fourier integral for a Heston European."""
    return _evaluate_fourier_core(
        model,
        spot,
        strike,
        maturity,
        rate,
        plan.damping,
        plan.upper_frequency,
        plan.num_nodes,
        dividend_yield=dividend_yield,
        option_type=option_type,
        notional=notional,
        currency=currency,
        evidence_binding=evidence_binding,
        pricing_law=pricing_law,
        route="heston-carr-madan-fourier",
        allow_batched_strikes=False,
    )


@checked
def evaluate_heston_cos(
    model: HestonModel,
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    plan: HestonCOSPlan,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    option_type: OptionType | str = OptionType.CALL,
    notional: ArrayLike = 1.0,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> ValuationResult:
    """Fang-Oosterlee COS expansion for a Heston European payoff."""
    return _evaluate_cos_core(
        model,
        spot,
        strike,
        maturity,
        rate,
        plan.num_terms,
        plan.truncation_width,
        dividend_yield=dividend_yield,
        option_type=option_type,
        notional=notional,
        currency=currency,
        evidence_binding=evidence_binding,
        pricing_law=pricing_law,
        route="heston-cos",
        allow_batched_strikes=False,
    )


__all__ = [
    "CharacteristicCOSPlan",
    "CharacteristicFourierPlan",
    "CharacteristicModel",
    "HestonCOSPlan",
    "HestonFourierPlan",
    "evaluate_characteristic_cos",
    "evaluate_characteristic_fourier",
    "evaluate_heston_cos",
    "evaluate_heston_fourier",
    "heston_log_price_characteristic_function",
    "log_price_characteristic_function",
]
