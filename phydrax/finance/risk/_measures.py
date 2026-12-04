#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite, log1p, pi
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import ndtri
from jax.typing import ArrayLike

from ..._strict import StrictModule
from ..core import PhysicalLaw


def _validate_confidence(value: float, name: str = "confidence", /) -> float:
    result = float(value)
    if not isfinite(result) or not 0.0 < result < 1.0:
        raise ValueError(f"{name} must lie in (0, 1).")
    return result


def _validate_nonnegative(value: float, name: str, /) -> float:
    result = float(value)
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return result


def _validate_positive(value: float, name: str, /) -> float:
    result = float(value)
    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return result


def _loss_probability(
    losses: ArrayLike, probabilities: ArrayLike, /
) -> tuple[Array, Array]:
    loss = jnp.asarray(losses)
    probability = jnp.asarray(probabilities)
    if loss.ndim != 1 or loss.shape[0] == 0:
        raise ValueError("losses must be a non-empty vector.")
    if probability.shape != loss.shape:
        raise ValueError("probabilities must have the same shape as losses.")
    if (
        jnp.issubdtype(loss.dtype, jnp.complexfloating)
        or jnp.issubdtype(probability.dtype, jnp.complexfloating)
        or loss.dtype == jnp.dtype(jnp.bool_)
        or probability.dtype == jnp.dtype(jnp.bool_)
    ):
        raise TypeError("losses and probabilities must be real-valued numeric arrays.")
    dtype = jnp.result_type(loss.dtype, probability.dtype, jnp.float32)
    loss = loss.astype(dtype)
    probability = probability.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    loss = eqx.error_if(
        loss,
        ~jnp.all(jnp.isfinite(loss)),
        "Losses and probabilities must be finite.",
    )
    probability = eqx.error_if(
        probability,
        ~jnp.all(jnp.isfinite(probability)),
        "Losses and probabilities must be finite.",
    )
    probability = eqx.error_if(
        probability,
        jnp.any(probability < zero) | ~jnp.any(probability > zero),
        "Probabilities must be non-negative with positive mass.",
    )
    tolerance = jnp.asarray(128.0 * jnp.finfo(dtype).eps, dtype=dtype)
    probability = eqx.error_if(
        probability,
        jnp.abs(jnp.sum(probability) - one) > tolerance,
        "Probabilities must sum to one.",
    )
    return loss, probability


def _sorted_loss_distribution(
    loss: Array, probability: Array, /
) -> tuple[Array, Array, Array, Array, Array]:
    order = jnp.argsort(loss, stable=True)
    sorted_loss = loss[order]
    sorted_probability = probability[order]
    cumulative = jnp.cumsum(sorted_probability)
    previous = jnp.concatenate((jnp.zeros((1,), dtype=loss.dtype), cumulative[:-1]))
    return order, sorted_loss, sorted_probability, cumulative, previous


def _tail_weights_for_level(
    sorted_loss: Array,
    cumulative: Array,
    previous: Array,
    level: Array,
    /,
) -> tuple[Array, Array, Array]:
    dtype = sorted_loss.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    total = cumulative[-1]
    norm_cumulative = cumulative / total
    norm_previous = previous / total
    mass = jnp.maximum(
        jnp.minimum(norm_cumulative, one) - jnp.maximum(norm_previous, level), zero
    )
    sorted_tail_weight = mass / (one - level)
    quantile_index = jnp.minimum(
        jnp.searchsorted(norm_cumulative, level, side="left"),
        sorted_loss.shape[0] - 1,
    )
    value_at_risk = sorted_loss[quantile_index]
    expected_shortfall = jnp.sum(sorted_tail_weight * sorted_loss)
    return sorted_tail_weight, value_at_risk, expected_shortfall


def _entropic_risk_from_radius(
    loss: Array,
    probability: Array,
    radius: float,
    /,
) -> tuple[Array, Array]:
    """Compute finite-law KL-dual entropic risk via monotone log-bisection."""

    radius_ = _validate_positive(radius, "relative_entropy_radius")
    dtype = loss.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    radius_scalar = jnp.asarray(radius_, dtype=dtype)
    pos = probability > zero
    active_max = jnp.max(jnp.where(pos, loss, -jnp.inf))
    active_min = jnp.min(jnp.where(pos, loss, jnp.inf))
    spread = active_max - active_min
    degenerate = spread <= zero
    at_max = pos & (loss == active_max)
    p_max = jnp.sum(jnp.where(at_max, probability, zero))
    safe_p_max = jnp.where(p_max > zero, p_max, one)
    # Boundary regime: radius >= -log(p_max) (equivalently 1 - confidence <= p_max).
    saturated = (~degenerate) & (radius_scalar >= -jnp.log(safe_p_max))

    def _solve_temperature(loss_sg: Array, prob_sg: Array) -> Array:
        pos_sg = prob_sg > zero
        max_sg = jnp.max(jnp.where(pos_sg, loss_sg, -jnp.inf))
        min_sg = jnp.min(jnp.where(pos_sg, loss_sg, jnp.inf))
        span = max_sg - min_sg
        safe_span = jnp.where(span > zero, span, one)
        eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
        tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
        below_max = pos_sg & (loss_sg < max_sg)
        min_gap = jnp.min(jnp.where(below_max, max_sg - loss_sg, safe_span))
        log_prob = jnp.where(pos_sg, jnp.log(jnp.where(pos_sg, prob_sg, one)), -jnp.inf)
        shifted_loss_sg = jnp.where(pos_sg, loss_sg - max_sg, zero)
        lower_init = jnp.maximum(
            jnp.minimum(eps * safe_span, min_gap * jnp.asarray(1.0e-4, dtype=dtype)),
            tiny,
        )
        upper_init = safe_span * jnp.maximum(
            jnp.asarray(1.0e8, dtype=dtype),
            one / jnp.sqrt(jnp.maximum(radius_scalar, tiny)),
        )

        def _bisect_step(_: Array, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
            lo, hi = bounds
            temp = jnp.exp(half * (jnp.log(lo) + jnp.log(hi)))
            logits = shifted_loss_sg / temp + log_prob
            maximum = jnp.max(jnp.where(pos_sg, logits, -jnp.inf))
            unnormalized = jnp.where(
                pos_sg, jnp.exp(jnp.where(pos_sg, logits - maximum, zero)), zero
            )
            tilted = unnormalized / jnp.sum(unnormalized)
            pos_tilted = tilted > zero
            safe_tilted = jnp.where(pos_tilted, tilted, one)
            safe_log_prob = jnp.where(pos_tilted, log_prob, zero)
            divergence = jnp.sum(
                jnp.where(
                    pos_tilted,
                    tilted * (jnp.log(safe_tilted) - safe_log_prob),
                    zero,
                )
            )
            too_high = divergence > radius_scalar
            return jnp.where(too_high, temp, lo), jnp.where(too_high, hi, temp)

        _, hi_final = jax.lax.fori_loop(0, 96, _bisect_step, (lower_init, upper_init))
        return hi_final

    temperature = jax.lax.stop_gradient(
        _solve_temperature(
            jax.lax.stop_gradient(loss),
            jax.lax.stop_gradient(probability),
        )
    )
    anchor = jax.lax.stop_gradient(active_max)
    scaled = (loss - anchor) / temperature
    shifted_exp = jnp.where(pos, jnp.exp(jnp.where(pos, scaled, zero)), zero)
    weighted_sum = jnp.sum(probability * shifted_exp)
    raw_value = anchor + temperature * (radius_scalar + jnp.log(weighted_sum))
    constant_value = jnp.sum(probability * loss)
    boundary_weights = jax.lax.stop_gradient(
        jnp.where(at_max, probability, zero) / safe_p_max
    )
    boundary_value = jnp.sum(boundary_weights * loss)
    value = jnp.where(
        degenerate,
        constant_value,
        jnp.where(saturated, boundary_value, raw_value),
    )
    optimal_temperature = jnp.where(
        degenerate,
        jnp.asarray(jnp.inf, dtype=dtype),
        jnp.where(saturated, zero, temperature),
    )
    return value, optimal_temperature


@final
class CVaRAtoms(StrictModule):
    """Exact finite-distribution upper-tail atom weights in source order."""

    losses: Array
    probabilities: Array
    tail_weights: Array
    value_at_risk: Array
    expected_shortfall: Array
    confidence: float = eqx.field(static=True)


@final
class TailRiskEstimate(StrictModule):
    """P-law loss-tail estimate; not a pricing or stress-law result."""

    value_at_risk: Array
    expected_shortfall: Array
    confidence: float = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)
    method: str = eqx.field(static=True)


@final
class EntropicRiskEstimate(StrictModule):
    value: Array
    optimal_temperature: Array
    relative_entropy_radius: float = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)


@final
class KellyRisk(StrictModule):
    expected_log_growth: Array
    gross_returns: Array
    bankrupt: Array
    bankruptcy_probability: Array
    floor: float = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)


@final
class DrawdownRisk(StrictModule):
    wealth: Array
    running_peak: Array
    drawdown: Array
    maximum_drawdown: Array
    maximum_duration: Array


def cvar_atoms(
    losses: ArrayLike,
    probabilities: ArrayLike,
    confidence: float,
    /,
) -> CVaRAtoms:
    """Resolve fractional VaR atoms exactly for one finite loss distribution."""

    loss, probability = _loss_probability(losses, probabilities)
    level = _validate_confidence(confidence)
    order, sorted_loss, _, cumulative, previous = _sorted_loss_distribution(
        loss, probability
    )
    sorted_tail_weight, var_value, es_value = _tail_weights_for_level(
        sorted_loss,
        cumulative,
        previous,
        jnp.asarray(level, dtype=loss.dtype),
    )
    tail_weight = jnp.zeros_like(probability).at[order].set(sorted_tail_weight)
    return CVaRAtoms(
        losses=loss,
        probabilities=probability,
        tail_weights=tail_weight,
        value_at_risk=var_value,
        expected_shortfall=es_value,
        confidence=level,
    )


def value_at_risk(
    losses: ArrayLike,
    probabilities: ArrayLike,
    confidence: float,
    /,
) -> Array:
    """Return the lower finite quantile for an explicit discrete loss law."""

    return cvar_atoms(losses, probabilities, confidence).value_at_risk


def expected_shortfall(
    losses: ArrayLike,
    probabilities: ArrayLike,
    confidence: float,
    /,
) -> Array:
    """Return upper-tail expected loss, including a fractional VaR atom."""

    return cvar_atoms(losses, probabilities, confidence).expected_shortfall


def historical_var_es(
    losses: ArrayLike,
    probabilities: ArrayLike,
    confidence: float,
    law: PhysicalLaw,
    /,
) -> TailRiskEstimate:
    if not isinstance(law, PhysicalLaw):
        raise TypeError("Historical VaR/ES requires a PhysicalLaw.")
    atoms = cvar_atoms(losses, probabilities, confidence)
    return TailRiskEstimate(
        value_at_risk=atoms.value_at_risk,
        expected_shortfall=atoms.expected_shortfall,
        confidence=atoms.confidence,
        law=law,
        method="weighted-historical",
    )


def gaussian_var_es(
    mean_loss: ArrayLike,
    standard_deviation: ArrayLike,
    confidence: float,
    law: PhysicalLaw,
    /,
) -> TailRiskEstimate:
    """Analytic Gaussian loss VaR and ES under an explicit physical law."""

    if not isinstance(law, PhysicalLaw):
        raise TypeError("Gaussian VaR/ES requires a PhysicalLaw.")
    mean = jnp.asarray(mean_loss)
    deviation = jnp.asarray(standard_deviation)
    if jnp.issubdtype(mean.dtype, jnp.complexfloating) or jnp.issubdtype(
        deviation.dtype, jnp.complexfloating
    ):
        raise TypeError("Gaussian loss moments must be real-valued.")
    if mean.shape != () or deviation.shape != ():
        raise ValueError("mean_loss and standard_deviation must be scalars.")
    dtype = jnp.result_type(mean.dtype, deviation.dtype, jnp.float32)
    mean = mean.astype(dtype)
    deviation = deviation.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    mean = eqx.error_if(
        mean,
        ~jnp.isfinite(mean),
        "Gaussian loss moments must be finite with non-negative deviation.",
    )
    deviation = eqx.error_if(
        deviation,
        ~jnp.isfinite(deviation) | (deviation < zero),
        "Gaussian loss moments must be finite with non-negative deviation.",
    )
    level = _validate_confidence(confidence)
    level_scalar = jnp.asarray(level, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    z = ndtri(level_scalar)
    density = jnp.exp(jnp.asarray(-0.5, dtype=dtype) * z * z) / jnp.sqrt(
        jnp.asarray(2.0 * pi, dtype=dtype)
    )
    return TailRiskEstimate(
        value_at_risk=mean + deviation * z,
        expected_shortfall=mean + deviation * density / (one - level_scalar),
        confidence=level,
        law=law,
        method="gaussian",
    )


def entropic_value_at_risk(
    losses: ArrayLike,
    probabilities: ArrayLike,
    confidence: float,
    law: PhysicalLaw,
    /,
) -> EntropicRiskEstimate:
    """Compute finite-law EVaR by monotone KL-temperature bisection."""

    if not isinstance(law, PhysicalLaw):
        raise TypeError("EVaR requires a PhysicalLaw.")
    loss, probability = _loss_probability(losses, probabilities)
    level = _validate_confidence(confidence)
    radius = -log1p(-level)
    value, optimal_temperature = _entropic_risk_from_radius(loss, probability, radius)
    return EntropicRiskEstimate(
        value=value,
        optimal_temperature=optimal_temperature,
        relative_entropy_radius=radius,
        law=law,
    )


def spectral_risk(
    losses: ArrayLike,
    probabilities: ArrayLike,
    confidences: ArrayLike,
    weights: ArrayLike,
    /,
) -> Array:
    """Evaluate a normalized positive mixture of finite-law ES atoms."""

    loss, probability = _loss_probability(losses, probabilities)
    levels = jnp.asarray(confidences)
    masses = jnp.asarray(weights)
    if jnp.issubdtype(levels.dtype, jnp.complexfloating) or jnp.issubdtype(
        masses.dtype, jnp.complexfloating
    ):
        raise TypeError("confidences and weights must be real-valued.")
    if levels.ndim != 1 or masses.shape != levels.shape or levels.shape[0] == 0:
        raise ValueError("confidences and weights must be same-sized non-empty vectors.")
    dtype = loss.dtype
    levels = levels.astype(dtype)
    masses = masses.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    levels = eqx.error_if(
        levels,
        jnp.any(~jnp.isfinite(levels)) | jnp.any((levels <= zero) | (levels >= one)),
        "Spectral confidence levels must lie in (0, 1).",
    )
    masses = eqx.error_if(
        masses,
        jnp.any(~jnp.isfinite(masses)) | jnp.any(masses < zero),
        "Spectral weights must be finite and non-negative.",
    )
    tolerance = jnp.asarray(128.0 * jnp.finfo(dtype).eps, dtype=dtype)
    masses = eqx.error_if(
        masses,
        jnp.abs(jnp.sum(masses) - one) > tolerance,
        "Spectral weights must sum to one.",
    )
    _, sorted_loss, _, cumulative, previous = _sorted_loss_distribution(loss, probability)
    _, _, es_values = jax.vmap(
        lambda level: _tail_weights_for_level(sorted_loss, cumulative, previous, level)
    )(levels)
    return jnp.sum(masses * es_values)


def kelly_risk(
    simple_returns: ArrayLike,
    probabilities: ArrayLike,
    law: PhysicalLaw,
    /,
    *,
    floor: float = 0.0,
) -> KellyRisk:
    """Expose bankruptcy explicitly instead of clipping invalid logarithmic wealth."""

    if not isinstance(law, PhysicalLaw):
        raise TypeError("Kelly risk requires a PhysicalLaw.")
    returns, probability = _loss_probability(simple_returns, probabilities)
    floor_ = _validate_nonnegative(floor, "floor")
    dtype = returns.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    gross = one + returns
    bankrupt = gross <= jnp.asarray(floor_, dtype=dtype)
    safe = jnp.where(bankrupt, one, gross)
    expected = jnp.where(
        jnp.any(bankrupt & (probability > zero)),
        jnp.asarray(-jnp.inf, dtype=dtype),
        jnp.sum(probability * jnp.log(safe)),
    )
    return KellyRisk(
        expected_log_growth=expected,
        gross_returns=gross,
        bankrupt=bankrupt,
        bankruptcy_probability=jnp.sum(jnp.where(bankrupt, probability, zero)),
        floor=floor_,
        law=law,
    )


def drawdown_risk(wealth: ArrayLike, /) -> DrawdownRisk:
    """Return pathwise relative drawdown and longest underwater duration."""

    value = jnp.asarray(wealth)
    if value.ndim not in (1, 2) or value.shape[-1] == 0:
        raise ValueError("wealth must be a non-empty path or batch of paths.")
    if jnp.issubdtype(value.dtype, jnp.complexfloating):
        raise TypeError("wealth must be real-valued.")
    dtype = jnp.result_type(value.dtype, jnp.float32)
    value = value.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    value = eqx.error_if(
        value,
        ~jnp.all(jnp.isfinite(value)) | jnp.any(value <= zero),
        "wealth must be finite and strictly positive.",
    )
    peak = jnp.maximum.accumulate(value, axis=-1)
    drawdown = (peak - value) / peak
    maximum = jnp.max(drawdown, axis=-1)
    underwater = jnp.moveaxis(drawdown > zero, -1, 0)
    zero_counts = jnp.zeros(value.shape[:-1], dtype=jnp.int32)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)

    def _duration_step(
        carry: tuple[Array, Array], active: Array
    ) -> tuple[tuple[Array, Array], None]:
        current, longest = carry
        next_current = jnp.where(active, current + one_i32, zero_i32)
        next_longest = jnp.maximum(longest, next_current)
        return (next_current, next_longest), None

    (_, duration), _ = jax.lax.scan(
        _duration_step, (zero_counts, zero_counts), underwater
    )
    return DrawdownRisk(
        wealth=value,
        running_peak=peak,
        drawdown=drawdown,
        maximum_drawdown=maximum,
        maximum_duration=duration,
    )


__all__ = [
    "CVaRAtoms",
    "DrawdownRisk",
    "EntropicRiskEstimate",
    "KellyRisk",
    "TailRiskEstimate",
    "cvar_atoms",
    "expected_shortfall",
    "drawdown_risk",
    "entropic_value_at_risk",
    "gaussian_var_es",
    "historical_var_es",
    "kelly_risk",
    "spectral_risk",
    "value_at_risk",
]
