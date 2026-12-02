#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isqrt
from operator import index
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import Array
from jax.typing import ArrayLike

from .._likelihoods import AbstractLikelihood
from .._strict import StrictModule


Reduction = Literal["mean", "sum", "none"]


def negative_log_likelihood(
    likelihood: AbstractLikelihood,
    location: ArrayLike,
    target: ArrayLike,
    /,
    *,
    reduction: Reduction = "mean",
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    **parameters: Any,
) -> Array:
    values = -likelihood.log_prob(location, target, **parameters)
    return _reduce(values, reduction=reduction, mask=mask, weights=weights)


def gaussian_crps(location: ArrayLike, scale: ArrayLike, target: ArrayLike, /) -> Array:
    """Closed-form CRPS for a Gaussian predictive distribution."""
    location_array = jnp.asarray(location, dtype=jnp.float64)
    scale_array = jnp.asarray(scale, dtype=jnp.float64)
    target_array = jnp.asarray(target, dtype=jnp.float64)
    z = (target_array - location_array) / scale_array
    phi = jnp.exp(-0.5 * z**2) / jnp.sqrt(2.0 * jnp.pi)
    cdf = jsp.special.ndtr(z)
    score = scale_array * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / jnp.sqrt(jnp.pi))
    return jnp.where(scale_array > 0.0, score, jnp.nan)


def student_t_crps(
    location: ArrayLike,
    scale: ArrayLike,
    df: ArrayLike,
    target: ArrayLike,
    /,
) -> Array:
    """Closed-form CRPS for Student-t predictions with ``df > 1``."""
    location_array = jnp.asarray(location, dtype=jnp.float64)
    scale_array = jnp.asarray(scale, dtype=jnp.float64)
    df_array = jnp.asarray(df, dtype=jnp.float64)
    target_array = jnp.asarray(target, dtype=jnp.float64)
    z = (target_array - location_array) / scale_array
    x = df_array / (df_array + z**2)
    beta_tail = jsp.special.betainc(df_array / 2.0, 0.5, x)
    cdf = 0.5 + 0.5 * jnp.sign(z) * (1.0 - beta_tail)
    log_pdf = (
        jsp.special.gammaln((df_array + 1.0) / 2.0)
        - jsp.special.gammaln(df_array / 2.0)
        - 0.5 * jnp.log(df_array * jnp.pi)
        - 0.5 * (df_array + 1.0) * jnp.log1p(z**2 / df_array)
    )
    log_beta_num = jsp.special.betaln(0.5, df_array - 0.5)
    log_beta_den = jsp.special.betaln(0.5, df_array / 2.0)
    constant = (
        2.0
        * jnp.sqrt(df_array)
        / (df_array - 1.0)
        * jnp.exp(log_beta_num - 2.0 * log_beta_den)
    )
    standardized_score = (
        z * (2.0 * cdf - 1.0)
        + 2.0 * jnp.exp(log_pdf) * (df_array + z**2) / (df_array - 1.0)
        - constant
    )
    valid = (df_array > 1.0) & (scale_array > 0.0)
    return jnp.where(valid, scale_array * standardized_score, jnp.nan)


def ensemble_crps(
    samples: ArrayLike,
    target: ArrayLike,
    /,
    *,
    sample_axis: int = 0,
) -> Array:
    """Univariate empirical CRPS in ``O(M log M)`` time and ``O(M)`` memory."""
    sample_array = jnp.moveaxis(jnp.asarray(samples, dtype=jnp.float64), sample_axis, 0)
    count = sample_array.shape[0]
    if count <= 0:
        raise ValueError("samples must contain at least one ensemble member.")
    target_array = jnp.asarray(target, dtype=jnp.float64)
    first = jnp.mean(jnp.abs(sample_array - target_array), axis=0)
    ordered = jnp.sort(sample_array, axis=0)
    coefficients = (2 * jnp.arange(count) - count + 1).reshape(
        (count,) + (1,) * (ordered.ndim - 1)
    )
    pair_term = jnp.sum(coefficients * ordered, axis=0) / float(count**2)
    return first - pair_term


def _powered_euclidean_norm(difference: Array, exponent: float, /) -> Array:
    squared = jnp.sum(jnp.asarray(difference) ** 2, axis=-1)
    if exponent == 2.0:
        return squared
    zero = squared == 0.0
    return jnp.where(zero, 0.0, jnp.where(zero, 1.0, squared) ** (0.5 * exponent))


def _energy_tile(event_size: int, item_bytes: int, chunk_size: int | None, /) -> int:
    if chunk_size is None:
        # Bound the largest default difference tile to one MiB (or one event).
        return max(1, min(128, isqrt((1 << 20) // max(1, event_size * item_bytes))))
    side = index(chunk_size)
    if side <= 0:
        raise ValueError("chunk_size must be positive.")
    return side


def _pair_mean(first: Array, second: Array, exponent: float, side: int, /) -> Array:
    height, width = min(side, first.shape[0]), min(side, second.shape[0])
    rows, last_rows = divmod(first.shape[0], height)
    columns, last_columns = divmod(second.shape[0], width)

    def row(left: Array, total: Array) -> Array:
        def tile_sum(right: Array) -> Array:
            return jnp.sum(
                _powered_euclidean_norm(left[:, None, :] - right[None, :, :], exponent)
            )

        def column(j: int, subtotal: Array) -> Array:
            return subtotal + tile_sum(
                jax.lax.dynamic_slice_in_dim(second, j * width, width)
            )

        total = jax.lax.fori_loop(0, columns, column, total)
        return total + tile_sum(second[-last_columns:]) if last_columns else total

    def complete_row(i: int, total: Array) -> Array:
        return row(jax.lax.dynamic_slice_in_dim(first, i * height, height), total)

    total = jax.lax.fori_loop(0, rows, complete_row, jnp.zeros((), dtype=first.dtype))
    if last_rows:
        total = row(first[-last_rows:], total)
    return total / (first.shape[0] * second.shape[0])


def energy_score(
    samples: ArrayLike,
    target: ArrayLike,
    /,
    *,
    sample_axis: int = 0,
    beta: float = 1.0,
    chunk_size: int | None = None,
) -> Array:
    """Multivariate energy score without materializing the full pairwise matrix."""
    exponent = float(beta)
    if not 0.0 < exponent <= 2.0:
        raise ValueError("beta must satisfy 0 < beta <= 2.")
    sample_array = jnp.moveaxis(jnp.asarray(samples, dtype=jnp.float64), sample_axis, 0)
    count = sample_array.shape[0]
    if count <= 0:
        raise ValueError("samples must contain at least one ensemble member.")
    flat = sample_array.reshape((count, -1))
    target_flat = jnp.asarray(target, dtype=jnp.float64).reshape((-1,))
    if target_flat.shape[0] != flat.shape[1]:
        raise ValueError("target shape must match one sample's event shape.")
    first = jnp.mean(_powered_euclidean_norm(flat - target_flat[None, :], exponent))
    side = _energy_tile(flat.shape[1], flat.dtype.itemsize, chunk_size)
    return first - 0.5 * _pair_mean(flat, flat, exponent, side)


def energy_distance(
    left_samples: ArrayLike,
    right_samples: ArrayLike,
    /,
    *,
    sample_axis: int = 0,
    beta: float = 1.0,
    chunk_size: int | None = None,
) -> Array:
    """Empirical multivariate energy distance between two sample ensembles."""
    exponent = float(beta)
    if not 0.0 < exponent <= 2.0:
        raise ValueError("beta must satisfy 0 < beta <= 2.")
    left = jnp.moveaxis(jnp.asarray(left_samples, dtype=jnp.float64), sample_axis, 0)
    right = jnp.moveaxis(jnp.asarray(right_samples, dtype=jnp.float64), sample_axis, 0)
    if left.shape[1:] != right.shape[1:]:
        raise ValueError("Energy-distance ensembles must have equal event shapes.")
    left_count, right_count = left.shape[0], right.shape[0]
    if left_count <= 0 or right_count <= 0:
        raise ValueError("Energy-distance ensembles must be non-empty.")
    left_flat = left.reshape((left_count, -1))
    right_flat = right.reshape((right_count, -1))
    side = _energy_tile(left_flat.shape[1], left_flat.dtype.itemsize, chunk_size)
    cross = _pair_mean(left_flat, right_flat, exponent, side)
    within_left = _pair_mean(left_flat, left_flat, exponent, side)
    within_right = _pair_mean(right_flat, right_flat, exponent, side)
    return 2.0 * cross - within_left - within_right


def pinball_loss(prediction: ArrayLike, target: ArrayLike, quantile: float, /) -> Array:
    level = float(quantile)
    if not 0.0 < level < 1.0:
        raise ValueError("quantile must lie strictly between zero and one.")
    error = jnp.asarray(target, dtype=jnp.float64) - jnp.asarray(
        prediction, dtype=jnp.float64
    )
    return jnp.maximum(level * error, (level - 1.0) * error)


def interval_coverage(
    lower: ArrayLike,
    upper: ArrayLike,
    target: ArrayLike,
    /,
    *,
    reduction: Reduction = "mean",
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> Array:
    target_array = jnp.asarray(target, dtype=jnp.float64)
    covered = (target_array >= jnp.asarray(lower)) & (target_array <= jnp.asarray(upper))
    return _reduce(
        covered.astype("float64"), reduction=reduction, mask=mask, weights=weights
    )


def interval_width(
    lower: ArrayLike,
    upper: ArrayLike,
    /,
    *,
    reduction: Reduction = "mean",
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> Array:
    width = jnp.asarray(upper, dtype=jnp.float64) - jnp.asarray(lower, dtype=jnp.float64)
    return _reduce(width, reduction=reduction, mask=mask, weights=weights)


def calibration_error(nominal: ArrayLike, empirical: ArrayLike, /) -> Array:
    nominal_array = jnp.asarray(nominal, dtype=jnp.float64)
    empirical_array = jnp.asarray(empirical, dtype=jnp.float64)
    return jnp.mean(jnp.abs(empirical_array - nominal_array))


class IntervalCalibrationDiagnostics(StrictModule):
    """Weighted empirical diagnostics for scalar prediction intervals."""

    nominal_coverage: float = eqx.field(static=True)
    empirical_coverage: Array
    signed_coverage_gap: Array
    absolute_coverage_gap: Array
    mean_width: Array
    effective_weight: Array
    valid: Array


def interval_calibration_diagnostics(
    lower: ArrayLike,
    upper: ArrayLike,
    target: ArrayLike,
    /,
    *,
    nominal_coverage: float,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> IntervalCalibrationDiagnostics:
    """Summarize scalar-interval coverage and width over independent cases."""

    level = _validate_nominal_coverage(nominal_coverage)
    lower_array = _as_real_vector(lower, name="lower")
    upper_array = _as_real_vector(upper, name="upper")
    target_array = _as_real_vector(target, name="target")
    if lower_array.shape != upper_array.shape or lower_array.shape != target_array.shape:
        raise ValueError(
            "lower, upper, and target must be aligned one-dimensional arrays."
        )

    active = jnp.ones(target_array.shape, dtype=jnp.bool_)
    if mask is not None:
        active = jnp.broadcast_to(jnp.asarray(mask, dtype=jnp.bool_), target_array.shape)
    finite_values = (
        jnp.isfinite(lower_array) & jnp.isfinite(upper_array) & jnp.isfinite(target_array)
    )
    if bool(jnp.any(active & ~finite_values)):
        raise ValueError("Active interval bounds and targets must be finite.")
    if bool(jnp.any(active & (lower_array > upper_array))):
        raise ValueError("Active interval bounds must be ordered lower <= upper.")

    weight_array = None
    if weights is not None:
        raw_weights = jnp.asarray(weights)
        if not _is_real_dtype(raw_weights):
            raise ValueError("weights must contain real values.")
        weight_array = jnp.broadcast_to(
            raw_weights.astype("float64"),
            target_array.shape,
        )
        if bool(jnp.any(active & ((~jnp.isfinite(weight_array)) | (weight_array < 0.0)))):
            raise ValueError("weights must be finite and non-negative.")
        weight_array = jnp.where(active, weight_array, 0.0)

    empirical = interval_coverage(
        lower_array,
        upper_array,
        target_array,
        mask=active,
        weights=weight_array,
    )
    mean_width = interval_width(
        lower_array,
        upper_array,
        mask=active,
        weights=weight_array,
    )
    effective_weight = _reduce(
        jnp.ones_like(target_array),
        reduction="sum",
        mask=active,
        weights=weight_array,
    )
    valid = (
        (effective_weight > 0.0)
        & jnp.isfinite(effective_weight)
        & jnp.isfinite(empirical)
        & jnp.isfinite(mean_width)
    )
    signed_gap = empirical - level
    return IntervalCalibrationDiagnostics(
        nominal_coverage=level,
        empirical_coverage=empirical,
        signed_coverage_gap=signed_gap,
        absolute_coverage_gap=calibration_error(level, empirical),
        mean_width=mean_width,
        effective_weight=effective_weight,
        valid=valid,
    )


class GaussianScaleCalibrator(StrictModule):
    """Closed-form held-out Gaussian scale-multiplier calibration."""

    scale_multiplier: Array

    def __init__(self, scale_multiplier: ArrayLike) -> None:
        multiplier = jnp.asarray(scale_multiplier, dtype=jnp.float64).reshape(())
        if not bool(jnp.isfinite(multiplier)) or not bool(multiplier > 0.0):
            raise ValueError("scale_multiplier must be finite and positive.")
        self.scale_multiplier = multiplier

    @classmethod
    def fit(
        cls,
        location: ArrayLike,
        scale: ArrayLike,
        target: ArrayLike,
        /,
        *,
        mask: ArrayLike | None = None,
        weights: ArrayLike | None = None,
    ) -> "GaussianScaleCalibrator":
        scale_array = jnp.asarray(scale, dtype=jnp.float64)
        if bool(jnp.any(~jnp.isfinite(scale_array))) or bool(jnp.any(scale_array <= 0.0)):
            raise ValueError("scale must be finite and strictly positive.")
        standardized_squared = (
            (
                jnp.asarray(target, dtype=jnp.float64)
                - jnp.asarray(location, dtype=jnp.float64)
            )
            / scale_array
        ) ** 2
        mean_square = _reduce(
            standardized_squared,
            reduction="mean",
            mask=mask,
            weights=weights,
        )
        multiplier = jnp.sqrt(mean_square)
        if not bool(jnp.isfinite(multiplier)) or not bool(multiplier > 0.0):
            raise ValueError("Calibration data imply a non-positive or non-finite scale.")
        return cls(multiplier)

    def transform(self, scale: ArrayLike, /) -> Array:
        return self.scale_multiplier * jnp.asarray(scale, dtype=jnp.float64)

    def __call__(self, scale: ArrayLike, /) -> Array:
        return self.transform(scale)


def _is_real_dtype(array: Array, /) -> bool:
    return bool(
        jnp.issubdtype(array.dtype, jnp.integer)
        or jnp.issubdtype(array.dtype, jnp.floating)
    )


def _as_real_vector(value: ArrayLike, /, *, name: str) -> Array:
    array = jnp.asarray(value)
    if array.ndim != 1 or not _is_real_dtype(array):
        raise ValueError(f"{name} must be a one-dimensional real array.")
    return array.astype("float64")


def _validate_nominal_coverage(value: float, /) -> float:
    array = jnp.asarray(value)
    if array.ndim != 0 or not _is_real_dtype(array):
        raise ValueError(
            "nominal_coverage must be a real scalar strictly between zero and one."
        )
    level = float(array)
    if not 0.0 < level < 1.0:
        raise ValueError("nominal_coverage must lie strictly between zero and one.")
    return level


def _reduce(
    values: ArrayLike,
    /,
    *,
    reduction: Reduction,
    mask: ArrayLike | None,
    weights: ArrayLike | None,
) -> Array:
    value_array = jnp.asarray(values, dtype=jnp.float64)
    if reduction == "none":
        if mask is not None or weights is not None:
            raise ValueError("mask and weights require a scalar reduction.")
        return value_array
    effective_weight = jnp.ones_like(value_array, dtype=jnp.float64)
    if mask is not None:
        effective_weight = effective_weight * jnp.asarray(mask, dtype=jnp.bool_)
    if weights is not None:
        weight_array = jnp.asarray(weights, dtype=jnp.float64)
        if bool(jnp.any(~jnp.isfinite(weight_array))) or bool(
            jnp.any(weight_array < 0.0)
        ):
            raise ValueError("weights must be finite and non-negative.")
        effective_weight = effective_weight * weight_array
    weighted = jnp.where(effective_weight > 0.0, value_array * effective_weight, 0.0)
    if reduction == "sum":
        return jnp.sum(weighted)
    if reduction != "mean":
        raise ValueError("reduction must be 'mean', 'sum', or 'none'.")
    denominator = jnp.sum(effective_weight)
    return jnp.where(denominator > 0.0, jnp.sum(weighted) / denominator, jnp.nan)


__all__ = [
    "IntervalCalibrationDiagnostics",
    "GaussianScaleCalibrator",
    "calibration_error",
    "energy_score",
    "energy_distance",
    "ensemble_crps",
    "gaussian_crps",
    "interval_coverage",
    "interval_calibration_diagnostics",
    "interval_width",
    "negative_log_likelihood",
    "pinball_loss",
    "student_t_crps",
]
