#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Closed-form European and digital valuation routes."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import Array
from jax.typing import ArrayLike

from ...typing import checked, parse
from ..contracts._options import OptionType
from ..core._currency import Currency
from ..core._evidence import FinanceEvidenceBinding
from ..core._laws import PricingLaw
from ..models._diffusion import BachelierModel, Black76Model, BlackScholesModel
from ._types import ImpliedVolatilityResult, ValuationEvidence, ValuationResult


type _HalleyCarry = tuple[Array, Array, Array, Array, Array, Array, Array]


def _option_type(value: OptionType | str) -> OptionType:
    if isinstance(value, OptionType):
        return parse(value, OptionType, "option_type")
    if isinstance(value, str):
        try:
            return parse(OptionType(value), OptionType, "option_type")
        except ValueError as exc:
            raise ValueError(
                "option_type must be OptionType.CALL or OptionType.PUT."
            ) from exc
    raise TypeError("option_type must be OptionType or a valid option-type string.")


def _validate_solver_controls(tolerance: float, maximum_steps: int) -> tuple[float, int]:
    tol = float(tolerance)
    if not isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be finite and strictly positive.")
    if (
        isinstance(maximum_steps, bool)
        or not isinstance(maximum_steps, int)
        or maximum_steps < 1
    ):
        raise ValueError("maximum_steps must be a positive integer.")
    return tol, maximum_steps


def _inputs(
    underlying: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    volatility: ArrayLike,
    /,
    *,
    positive_underlying: bool,
) -> tuple[Array, Array, Array, Array, Array]:
    underlying_, strike_, maturity_, rate_, volatility_ = jnp.broadcast_arrays(
        jnp.asarray(underlying, dtype=jnp.float64),
        jnp.asarray(strike, dtype=jnp.float64),
        jnp.asarray(maturity, dtype=jnp.float64),
        jnp.asarray(rate, dtype=jnp.float64),
        jnp.asarray(volatility, dtype=jnp.float64),
    )
    invalid = (
        ~jnp.isfinite(underlying_)
        | ~jnp.isfinite(strike_)
        | ~jnp.isfinite(maturity_)
        | ~jnp.isfinite(rate_)
        | ~jnp.isfinite(volatility_)
        | (maturity_ < 0.0)
        | (volatility_ <= 0.0)
    )
    if positive_underlying:
        invalid = invalid | (underlying_ <= 0.0) | (strike_ <= 0.0)
    underlying_ = eqx.error_if(
        underlying_,
        jnp.any(invalid),
        "analytic valuation inputs are outside their admissible domain.",
    )
    return underlying_, strike_, maturity_, rate_, volatility_


def _normal_pdf(value: Array) -> Array:
    return jnp.exp(-0.5 * value**2) / jnp.sqrt(2.0 * jnp.pi)


def _black_price(
    forward: Array,
    strike: Array,
    maturity: Array,
    volatility: Array,
    discount: Array,
    option_type: OptionType,
) -> Array:
    root_time = jnp.sqrt(jnp.maximum(maturity, jnp.finfo(forward.dtype).tiny))
    total = volatility * root_time
    d1 = (jnp.log(forward / strike) + 0.5 * total**2) / total
    d2 = d1 - total
    sign = 1.0 if option_type is OptionType.CALL else -1.0
    regular = (
        discount
        * sign
        * (forward * jsp.special.ndtr(sign * d1) - strike * jsp.special.ndtr(sign * d2))
    )
    intrinsic = discount * jnp.maximum(sign * (forward - strike), 0.0)
    return jnp.where(maturity == 0.0, intrinsic, regular)


def _bachelier_price(
    forward: Array,
    strike: Array,
    maturity: Array,
    volatility: Array,
    discount: Array,
    option_type: OptionType,
) -> Array:
    root_time = jnp.sqrt(jnp.maximum(maturity, jnp.finfo(forward.dtype).tiny))
    scale = volatility * root_time
    d = (forward - strike) / scale
    sign = 1.0 if option_type is OptionType.CALL else -1.0
    regular = discount * (
        sign * (forward - strike) * jsp.special.ndtr(sign * d) + scale * _normal_pdf(d)
    )
    intrinsic = discount * jnp.maximum(sign * (forward - strike), 0.0)
    return jnp.where(maturity == 0.0, intrinsic, regular)


def _result(
    value: Array,
    lower: Array,
    upper: Array,
    route: str,
    /,
    *,
    currency: Currency | None,
    evidence_binding: FinanceEvidenceBinding | None,
    pricing_law: PricingLaw | None,
) -> ValuationResult:
    evidence = ValuationEvidence(
        route=route,
        finite=jnp.all(jnp.isfinite(value)),
        binding=evidence_binding,
        pricing_law=pricing_law,
    )
    return ValuationResult(
        value, evidence, lower_bound=lower, upper_bound=upper, currency=currency
    )


@checked
def evaluate_black_scholes_european(
    model: BlackScholesModel,
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    option_type: OptionType | str = OptionType.CALL,
    notional: ArrayLike = 1.0,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> ValuationResult:
    """Value a cash-settled European under constant lognormal diffusion."""
    kind = _option_type(option_type)
    spot_, strike_, maturity_, rate_, volatility = _inputs(
        spot, strike, maturity, rate, model.volatility, positive_underlying=True
    )
    dividend = jnp.broadcast_to(
        jnp.asarray(dividend_yield, dtype=jnp.float64), spot_.shape
    )
    notional_ = jnp.broadcast_to(jnp.asarray(notional, dtype=jnp.float64), spot_.shape)
    spot_ = eqx.error_if(
        spot_,
        jnp.any(~jnp.isfinite(dividend))
        | jnp.any(~jnp.isfinite(notional_))
        | jnp.any(notional_ <= 0.0),
        "dividend_yield must be finite and notional finite and positive.",
    )
    discount = jnp.exp(-rate_ * maturity_)
    carry_discount = jnp.exp(-dividend * maturity_)
    forward = spot_ * jnp.exp((rate_ - dividend) * maturity_)
    value = notional_ * _black_price(
        forward, strike_, maturity_, volatility, discount, kind
    )
    call_lower = jnp.maximum(spot_ * carry_discount - strike_ * discount, 0.0)
    put_lower = jnp.maximum(strike_ * discount - spot_ * carry_discount, 0.0)
    lower = notional_ * (call_lower if kind is OptionType.CALL else put_lower)
    upper = notional_ * (
        spot_ * carry_discount if kind is OptionType.CALL else strike_ * discount
    )
    return _result(
        value,
        lower,
        upper,
        "black-scholes-analytic",
        currency=currency,
        evidence_binding=evidence_binding,
        pricing_law=pricing_law,
    )


@checked
def evaluate_black76_european(
    model: Black76Model,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount_factor: ArrayLike,
    /,
    *,
    option_type: OptionType | str = OptionType.CALL,
    notional: ArrayLike = 1.0,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> ValuationResult:
    """Value a Black-76 European option; supports discount_factor > 0 (including negative rates)."""
    kind = _option_type(option_type)
    forward_, strike_, maturity_, _, volatility = _inputs(
        forward, strike, maturity, 0.0, model.volatility, positive_underlying=True
    )
    forward_, strike_, maturity_, volatility, discount, notional_ = jnp.broadcast_arrays(
        forward_,
        strike_,
        maturity_,
        volatility,
        jnp.asarray(discount_factor, dtype=jnp.float64),
        jnp.asarray(notional, dtype=jnp.float64),
    )
    forward_ = eqx.error_if(
        forward_,
        jnp.any(~jnp.isfinite(discount))
        | jnp.any(discount <= 0.0)
        | jnp.any(~jnp.isfinite(notional_))
        | jnp.any(notional_ <= 0.0),
        "discount_factor must be finite and strictly positive and notional must be positive.",
    )
    value = notional_ * _black_price(
        forward_, strike_, maturity_, volatility, discount, kind
    )
    sign = 1.0 if kind is OptionType.CALL else -1.0
    lower = notional_ * discount * jnp.maximum(sign * (forward_ - strike_), 0.0)
    upper = notional_ * discount * (forward_ if kind is OptionType.CALL else strike_)
    return _result(
        value,
        lower,
        upper,
        "black76-analytic",
        currency=currency,
        evidence_binding=evidence_binding,
        pricing_law=pricing_law,
    )


@checked
def evaluate_bachelier_european(
    model: BachelierModel,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount_factor: ArrayLike,
    /,
    *,
    option_type: OptionType | str = OptionType.CALL,
    notional: ArrayLike = 1.0,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> ValuationResult:
    """Value a Bachelier European option; supports negative forwards, strikes, and rates."""
    kind = _option_type(option_type)
    forward_, strike_, maturity_, _, volatility = _inputs(
        forward, strike, maturity, 0.0, model.volatility, positive_underlying=False
    )
    forward_, strike_, maturity_, volatility, discount, notional_ = jnp.broadcast_arrays(
        forward_,
        strike_,
        maturity_,
        volatility,
        jnp.asarray(discount_factor, dtype=jnp.float64),
        jnp.asarray(notional, dtype=jnp.float64),
    )
    forward_ = eqx.error_if(
        forward_,
        jnp.any(~jnp.isfinite(discount))
        | jnp.any(discount <= 0.0)
        | jnp.any(~jnp.isfinite(notional_))
        | jnp.any(notional_ <= 0.0),
        "discount_factor must be finite and strictly positive and notional must be positive.",
    )
    value = notional_ * _bachelier_price(
        forward_, strike_, maturity_, volatility, discount, kind
    )
    sign = 1.0 if kind is OptionType.CALL else -1.0
    lower = notional_ * discount * jnp.maximum(sign * (forward_ - strike_), 0.0)
    evidence = ValuationEvidence(
        route="bachelier-analytic",
        finite=jnp.all(jnp.isfinite(value)),
        binding=evidence_binding,
        pricing_law=pricing_law,
    )
    return ValuationResult(
        value, evidence, currency=currency, diagnostics={"intrinsic_lower_bound": lower}
    )


@checked
def evaluate_black_scholes_digital(
    model: BlackScholesModel,
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    option_type: OptionType | str = OptionType.CALL,
    cash_amount: ArrayLike = 1.0,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> ValuationResult:
    kind = _option_type(option_type)
    spot_, strike_, maturity_, rate_, volatility = _inputs(
        spot, strike, maturity, rate, model.volatility, positive_underlying=True
    )
    dividend = jnp.broadcast_to(
        jnp.asarray(dividend_yield, dtype=jnp.float64), spot_.shape
    )
    cash = jnp.broadcast_to(jnp.asarray(cash_amount, dtype=jnp.float64), spot_.shape)
    spot_ = eqx.error_if(
        spot_,
        jnp.any(~jnp.isfinite(dividend))
        | jnp.any(~jnp.isfinite(cash))
        | jnp.any(cash < 0.0),
        "digital carry and cash amount must be finite; cash must be non-negative.",
    )
    root_time = jnp.sqrt(jnp.maximum(maturity_, jnp.finfo(spot_.dtype).tiny))
    d2 = (
        jnp.log(spot_ / strike_) + (rate_ - dividend - 0.5 * volatility**2) * maturity_
    ) / (volatility * root_time)
    sign = 1.0 if kind is OptionType.CALL else -1.0
    terminal = jnp.where(sign * (spot_ - strike_) > 0.0, cash, 0.0)
    value = jnp.where(
        maturity_ == 0.0,
        terminal,
        cash * jnp.exp(-rate_ * maturity_) * jsp.special.ndtr(sign * d2),
    )
    lower = jnp.zeros_like(value)
    upper = cash * jnp.exp(-rate_ * maturity_)
    return _result(
        value,
        lower,
        upper,
        "black-scholes-digital-analytic",
        currency=currency,
        evidence_binding=evidence_binding,
        pricing_law=pricing_law,
    )


@checked
def evaluate_black76_digital(
    model: Black76Model,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount_factor: ArrayLike,
    /,
    *,
    option_type: OptionType | str = OptionType.CALL,
    cash_amount: ArrayLike = 1.0,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> ValuationResult:
    kind = _option_type(option_type)
    forward_, strike_, maturity_, _, volatility = _inputs(
        forward, strike, maturity, 0.0, model.volatility, positive_underlying=True
    )
    discount = jnp.asarray(discount_factor, dtype=jnp.float64)
    cash = jnp.asarray(cash_amount, dtype=jnp.float64)
    forward_, strike_, maturity_, volatility, discount, cash = jnp.broadcast_arrays(
        forward_, strike_, maturity_, volatility, discount, cash
    )
    forward_ = eqx.error_if(
        forward_,
        jnp.any(~jnp.isfinite(discount))
        | jnp.any(discount <= 0.0)
        | jnp.any(~jnp.isfinite(cash))
        | jnp.any(cash < 0.0),
        "digital discount/cash inputs are invalid.",
    )
    root_time = jnp.sqrt(jnp.maximum(maturity_, jnp.finfo(forward_.dtype).tiny))
    d2 = (jnp.log(forward_ / strike_) - 0.5 * volatility**2 * maturity_) / (
        volatility * root_time
    )
    sign = 1.0 if kind is OptionType.CALL else -1.0
    value = jnp.where(
        maturity_ == 0.0,
        cash * (sign * (forward_ - strike_) > 0.0),
        cash * discount * jsp.special.ndtr(sign * d2),
    )
    return _result(
        value,
        jnp.zeros_like(value),
        cash * discount,
        "black76-digital-analytic",
        currency=currency,
        evidence_binding=evidence_binding,
        pricing_law=pricing_law,
    )


@checked
def evaluate_bachelier_digital(
    model: BachelierModel,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount_factor: ArrayLike,
    /,
    *,
    option_type: OptionType | str = OptionType.CALL,
    cash_amount: ArrayLike = 1.0,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> ValuationResult:
    kind = _option_type(option_type)
    forward_, strike_, maturity_, _, volatility = _inputs(
        forward, strike, maturity, 0.0, model.volatility, positive_underlying=False
    )
    discount = jnp.asarray(discount_factor, dtype=jnp.float64)
    cash = jnp.asarray(cash_amount, dtype=jnp.float64)
    forward_, strike_, maturity_, volatility, discount, cash = jnp.broadcast_arrays(
        forward_, strike_, maturity_, volatility, discount, cash
    )
    forward_ = eqx.error_if(
        forward_,
        jnp.any(~jnp.isfinite(discount))
        | jnp.any(discount <= 0.0)
        | jnp.any(~jnp.isfinite(cash))
        | jnp.any(cash < 0.0),
        "digital discount/cash inputs are invalid.",
    )
    root_time = jnp.sqrt(jnp.maximum(maturity_, jnp.finfo(forward_.dtype).tiny))
    d = (forward_ - strike_) / (volatility * root_time)
    sign = 1.0 if kind is OptionType.CALL else -1.0
    value = jnp.where(
        maturity_ == 0.0,
        cash * (sign * (forward_ - strike_) > 0.0),
        cash * discount * jsp.special.ndtr(sign * d),
    )
    return _result(
        value,
        jnp.zeros_like(value),
        cash * discount,
        "bachelier-digital-analytic",
        currency=currency,
        evidence_binding=evidence_binding,
        pricing_law=pricing_law,
    )


def _black_otm_eval(
    forward: Array,
    strike: Array,
    maturity: Array,
    volatility: Array,
    discount: Array,
) -> tuple[Array, Array, Array]:
    """Return OTM Black-76 price, vega, and vomma/vega ratio for vectorized Halley."""
    root_time = jnp.sqrt(maturity)
    total = volatility * root_time
    log_fk = jnp.log(forward / strike)
    d1 = log_fk / total + 0.5 * total
    d2 = d1 - total
    is_otm_call = forward < strike
    otm_call = discount * (forward * jsp.special.ndtr(d1) - strike * jsp.special.ndtr(d2))
    otm_put = discount * (
        strike * jsp.special.ndtr(-d2) - forward * jsp.special.ndtr(-d1)
    )
    price = jnp.where(is_otm_call, otm_call, otm_put)
    vega = (
        discount
        * jnp.sqrt(forward * strike)
        * root_time
        * jnp.exp(-0.5 * ((log_fk / total) ** 2 + 0.25 * total**2))
        / jnp.sqrt(2.0 * jnp.pi)
    )
    second_over_first = (d1 * d2) / volatility
    return price, vega, second_over_first


def _bachelier_otm_eval(
    forward: Array,
    strike: Array,
    maturity: Array,
    volatility: Array,
    discount: Array,
) -> tuple[Array, Array, Array]:
    """Return OTM Bachelier price, normal vega, and d^2/sigma ratio for vectorized Halley."""
    root_time = jnp.sqrt(maturity)
    scale = volatility * root_time
    abs_diff = jnp.abs(forward - strike)
    d_neg = -abs_diff / scale
    pdf = _normal_pdf(d_neg)
    price = discount * (scale * pdf - abs_diff * jsp.special.ndtr(d_neg))
    vega = discount * root_time * pdf
    second_over_first = (d_neg**2) / volatility
    return price, vega, second_over_first


def _bracketed_halley_invert(
    target: Array,
    lower_price: Array,
    upper_price: Array | None,
    otm_target: Array,
    initial_guess: Array,
    initial_upper: Array,
    eval_fn: Callable[[Array], tuple[Array, Array, Array]],
    model_name: str,
    /,
    *,
    tolerance: float,
    maximum_steps: int,
) -> ImpliedVolatilityResult:
    """Pure-JAX vectorized bracketed Newton-Halley solver with bisection safeguard."""
    tol, max_steps = _validate_solver_controls(tolerance, maximum_steps)
    invalid = ~jnp.isfinite(target) | (target < lower_price)
    if upper_price is not None:
        invalid = invalid | (target > upper_price)
    target = eqx.error_if(
        target,
        jnp.any(invalid),
        "option price violates model-free no-arbitrage bounds.",
    )
    low_init = jnp.full_like(target, 1.0e-12)
    high_init = jnp.maximum(initial_upper, 2.0 * low_init)

    def expand_upper(_: Array, current_high: Array) -> Array:
        high_price, _, _ = eval_fn(current_high)
        return jnp.where(high_price < otm_target, 2.0 * current_high, current_high)

    high_bracket = jax.lax.fori_loop(0, 12, expand_upper, high_init)
    high_price, _, _ = eval_fn(high_bracket)
    bracketed = jnp.isfinite(high_price) & (high_price >= otm_target)

    sigma_init = jnp.clip(
        initial_guess,
        low_init + 1.0e-6 * (high_bracket - low_init),
        high_bracket - 1.0e-6 * (high_bracket - low_init),
    )
    sigma_init = jnp.where(otm_target <= 0.0, low_init, sigma_init)
    init_price, _, _ = eval_fn(sigma_init)
    init_residual = init_price - otm_target
    res_tol = tol * jnp.minimum(1.0, jnp.maximum(otm_target, 1.0e-12))
    init_done = (otm_target <= 0.0) & (jnp.abs(init_residual) <= tol)
    init_iterations = jnp.zeros(target.shape, dtype=jnp.int32)
    init_carry: _HalleyCarry = (
        sigma_init,
        low_init,
        high_bracket,
        init_residual,
        init_iterations,
        init_done,
        jnp.abs(high_bracket - low_init),
    )

    def step_body(_: Array, carry: _HalleyCarry) -> _HalleyCarry:
        sigma, low, high, residual, iterations, done, _prev_span = carry
        price_val, vega, ratio = eval_fn(sigma)
        res = price_val - otm_target
        new_low = jnp.where(res < 0.0, jnp.maximum(low, sigma), low)
        new_high = jnp.where(res > 0.0, jnp.minimum(high, sigma), high)

        safe_vega = jnp.where(vega > 1.0e-300, vega, 1.0)
        newton_delta = -res / safe_vega
        halley_denom = 1.0 + 0.5 * newton_delta * ratio
        use_halley = (
            (vega > 1.0e-300) & jnp.isfinite(halley_denom) & (halley_denom > 0.25)
        )
        halley_delta = newton_delta / jnp.where(use_halley, halley_denom, 1.0)
        cand_delta = jnp.where(use_halley, halley_delta, newton_delta)
        cand_sigma = sigma + cand_delta

        # Safeguard: stay strictly inside the monotone bracket or bisect.
        in_bracket = (
            (vega > 1.0e-300)
            & jnp.isfinite(cand_sigma)
            & (cand_sigma > new_low)
            & (cand_sigma < new_high)
        )
        midpoint = 0.5 * (new_low + new_high)
        next_sigma = jnp.where(in_bracket, cand_sigma, midpoint)
        step_size = jnp.abs(next_sigma - sigma)
        step_tol = tol * jnp.maximum(1.0, sigma)
        converged_now = (
            ((jnp.abs(res) <= res_tol) & (step_size <= step_tol))
            | ((new_high - new_low) <= step_tol)
            | (jnp.abs(res) == 0.0)
        )
        active = ~done
        updated_sigma = jnp.where(
            active, jnp.where(converged_now, sigma, next_sigma), sigma
        )
        updated_low = jnp.where(active, new_low, low)
        updated_high = jnp.where(active, new_high, high)
        updated_res = jnp.where(active, res, residual)
        updated_iters = jnp.where(active, iterations + 1, iterations)
        updated_done = done | converged_now
        return (
            updated_sigma,
            updated_low,
            updated_high,
            updated_res,
            updated_iters,
            updated_done,
            new_high - new_low,
        )

    sigma, low, high, _, iterations, done, _ = jax.lax.fori_loop(
        0, max_steps, step_body, init_carry
    )
    final_price, _, _ = eval_fn(sigma)
    final_residual = final_price - otm_target
    converged = (
        bracketed
        & jnp.isfinite(sigma)
        & (
            done
            | (jnp.abs(final_residual) <= res_tol)
            | ((high - low) <= tol * jnp.maximum(1.0, sigma))
        )
    )
    sigma = eqx.error_if(
        sigma,
        jnp.any(~converged),
        "implied-volatility root solve did not converge inside its admissible bracket.",
    )
    return ImpliedVolatilityResult(
        sigma,
        final_residual,
        low,
        high,
        iterations,
        converged,
        model_name,
    )


def invert_black_scholes_implied_volatility(
    price: ArrayLike,
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    /,
    *,
    dividend_yield: ArrayLike = 0.0,
    option_type: OptionType | str = OptionType.CALL,
    tolerance: float = 1.0e-10,
    maximum_steps: int = 100,
) -> ImpliedVolatilityResult:
    """Invert Black-Scholes implied volatility for scalar or batched inputs."""
    kind = _option_type(option_type)
    spot_, strike_, maturity_, rate_, _ = _inputs(
        spot, strike, maturity, rate, 1.0, positive_underlying=True
    )
    target, spot_, strike_, maturity_, rate_, dividend = jnp.broadcast_arrays(
        jnp.asarray(price, dtype=jnp.float64),
        spot_,
        strike_,
        maturity_,
        rate_,
        jnp.asarray(dividend_yield, dtype=jnp.float64),
    )
    maturity_ = eqx.error_if(
        maturity_,
        jnp.any(maturity_ <= 0.0) | jnp.any(~jnp.isfinite(dividend)),
        "implied volatility requires strictly positive maturity and finite dividend yield.",
    )
    discount = jnp.exp(-rate_ * maturity_)
    carry = jnp.exp(-dividend * maturity_)
    forward = spot_ * jnp.exp((rate_ - dividend) * maturity_)
    sign = 1.0 if kind is OptionType.CALL else -1.0
    lower = discount * jnp.maximum(sign * (forward - strike_), 0.0)
    upper = spot_ * carry if kind is OptionType.CALL else strike_ * discount
    otm_target = jnp.maximum(target - lower, 0.0)
    log_fk = jnp.abs(jnp.log(forward / strike_))
    mk_guess = jnp.sqrt(2.0 * log_fk / maturity_)
    bs_guess = (
        otm_target
        * jnp.sqrt(2.0 * jnp.pi)
        / (discount * jnp.sqrt(forward * strike_ * maturity_))
    )
    initial_guess = jnp.maximum(mk_guess, jnp.maximum(bs_guess, 0.1))
    initial_upper = jnp.maximum(jnp.full_like(target, 10.0), 2.0 * initial_guess)
    return _bracketed_halley_invert(
        target,
        lower,
        upper,
        otm_target,
        initial_guess,
        initial_upper,
        lambda volatility: _black_otm_eval(
            forward, strike_, maturity_, volatility, discount
        ),
        "black-scholes",
        tolerance=tolerance,
        maximum_steps=maximum_steps,
    )


def invert_black76_implied_volatility(
    price: ArrayLike,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount_factor: ArrayLike,
    /,
    *,
    option_type: OptionType | str = OptionType.CALL,
    tolerance: float = 1.0e-10,
    maximum_steps: int = 100,
) -> ImpliedVolatilityResult:
    """Invert Black-76 implied volatility for scalar or batched inputs (discount_factor > 0)."""
    kind = _option_type(option_type)
    forward_, strike_, maturity_, _, _ = _inputs(
        forward, strike, maturity, 0.0, 1.0, positive_underlying=True
    )
    target, forward_, strike_, maturity_, discount = jnp.broadcast_arrays(
        jnp.asarray(price, dtype=jnp.float64),
        forward_,
        strike_,
        maturity_,
        jnp.asarray(discount_factor, dtype=jnp.float64),
    )
    maturity_ = eqx.error_if(
        maturity_,
        jnp.any(maturity_ <= 0.0),
        "implied volatility is undefined at zero maturity.",
    )
    discount = eqx.error_if(
        discount,
        jnp.any(~jnp.isfinite(discount)) | jnp.any(discount <= 0.0),
        "discount_factor must be finite and strictly positive.",
    )
    sign = 1.0 if kind is OptionType.CALL else -1.0
    lower = discount * jnp.maximum(sign * (forward_ - strike_), 0.0)
    upper = discount * (forward_ if kind is OptionType.CALL else strike_)
    otm_target = jnp.maximum(target - lower, 0.0)
    log_fk = jnp.abs(jnp.log(forward_ / strike_))
    mk_guess = jnp.sqrt(2.0 * log_fk / maturity_)
    bs_guess = (
        otm_target
        * jnp.sqrt(2.0 * jnp.pi)
        / (discount * jnp.sqrt(forward_ * strike_ * maturity_))
    )
    initial_guess = jnp.maximum(mk_guess, jnp.maximum(bs_guess, 0.1))
    initial_upper = jnp.maximum(jnp.full_like(target, 10.0), 2.0 * initial_guess)
    return _bracketed_halley_invert(
        target,
        lower,
        upper,
        otm_target,
        initial_guess,
        initial_upper,
        lambda volatility: _black_otm_eval(
            forward_, strike_, maturity_, volatility, discount
        ),
        "black76",
        tolerance=tolerance,
        maximum_steps=maximum_steps,
    )


def invert_bachelier_implied_volatility(
    price: ArrayLike,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount_factor: ArrayLike,
    /,
    *,
    option_type: OptionType | str = OptionType.CALL,
    tolerance: float = 1.0e-10,
    maximum_steps: int = 100,
) -> ImpliedVolatilityResult:
    """Invert Bachelier normal implied volatility for scalar or batched inputs."""
    kind = _option_type(option_type)
    forward_, strike_, maturity_, _, _ = _inputs(
        forward, strike, maturity, 0.0, 1.0, positive_underlying=False
    )
    target, forward_, strike_, maturity_, discount = jnp.broadcast_arrays(
        jnp.asarray(price, dtype=jnp.float64),
        forward_,
        strike_,
        maturity_,
        jnp.asarray(discount_factor, dtype=jnp.float64),
    )
    maturity_ = eqx.error_if(
        maturity_,
        jnp.any(maturity_ <= 0.0),
        "implied volatility is undefined at zero maturity.",
    )
    discount = eqx.error_if(
        discount,
        jnp.any(~jnp.isfinite(discount)) | jnp.any(discount <= 0.0),
        "discount_factor must be finite and strictly positive.",
    )
    sign = 1.0 if kind is OptionType.CALL else -1.0
    lower = discount * jnp.maximum(sign * (forward_ - strike_), 0.0)
    otm_target = jnp.maximum(target - lower, 0.0)
    root_time = jnp.sqrt(maturity_)
    atm_guess = otm_target * jnp.sqrt(2.0 * jnp.pi) / (discount * root_time)
    distance_guess = jnp.abs(forward_ - strike_) / root_time
    initial_guess = jnp.maximum(atm_guess, jnp.maximum(distance_guess, 1.0e-4))
    upper_volatility = (
        16.0
        * (jnp.abs(forward_) + jnp.abs(strike_) + jnp.abs(target / discount) + 1.0)
        / root_time
    )
    return _bracketed_halley_invert(
        target,
        lower,
        None,
        otm_target,
        initial_guess,
        jnp.maximum(upper_volatility, 2.0 * initial_guess),
        lambda volatility: _bachelier_otm_eval(
            forward_, strike_, maturity_, volatility, discount
        ),
        "bachelier",
        tolerance=tolerance,
        maximum_steps=maximum_steps,
    )


__all__ = [
    "evaluate_bachelier_digital",
    "evaluate_bachelier_european",
    "evaluate_black76_digital",
    "evaluate_black76_european",
    "evaluate_black_scholes_digital",
    "evaluate_black_scholes_european",
    "invert_bachelier_implied_volatility",
    "invert_black76_implied_volatility",
    "invert_black_scholes_implied_volatility",
]
