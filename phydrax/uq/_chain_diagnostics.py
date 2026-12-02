#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# Portions adapted and modified from BlackJAX 1.7.1, Apache License 2.0.
# Copyright 2020- The Blackjax Authors.
#

"""Native JAX rank-normalized MCMC chain diagnostics (Vehtari et al. 2021)."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike
from scipy.fft import next_fast_len


def _real_dtype(array: Array, /) -> jnp.dtype[Any]:
    """Select an explicit floating dtype for diagnostic arithmetic."""
    if jnp.issubdtype(array.dtype, jnp.floating):
        return jnp.promote_types(array.dtype, jnp.float32)
    return jnp.dtype(jnp.float64)


def _to_standard_axes(samples: ArrayLike, chain_axis: int, sample_axis: int) -> Array:
    """Move chain and sample axes to positions 0 and 1."""
    array = jnp.asarray(samples)
    ndim = array.ndim
    if ndim < 2:
        raise ValueError("MCMC diagnostics require at least chain and draw axes.")
    if not -ndim <= chain_axis < ndim or not -ndim <= sample_axis < ndim:
        raise ValueError("chain_axis and sample_axis must be in range.")
    if jnp.iscomplexobj(array):
        raise TypeError("MCMC diagnostics require real draws.")
    c = chain_axis % ndim
    s = sample_axis % ndim
    if c == s:
        raise ValueError("chain_axis and sample_axis must refer to distinct axes.")
    trailing = [axis for axis in range(ndim) if axis != c and axis != s]
    return jnp.transpose(array, (c, s, *trailing))


def _split_chains(x: Array, /) -> Array:
    """Split each chain in half, dropping the middle draw for odd lengths."""
    half = x.shape[1] // 2
    return jnp.concatenate((x[:, :half], x[:, -half:]), axis=0)


def _average_ranks(x_flat: Array, real_dtype: jnp.dtype[Any], /) -> Array:
    """Compute 1-indexed midranks along axis 0, assigning NaN to contaminated slices."""
    count = x_flat.shape[0]
    extra_shape = x_flat.shape[1:]

    order = jnp.argsort(x_flat, axis=0)
    x_sorted = jnp.take_along_axis(x_flat, order, axis=0)

    same_as_prev = x_sorted[1:] == x_sorted[:-1]
    true_row = jnp.ones((1, *extra_shape), dtype=jnp.bool_)
    is_first = jnp.concatenate((true_row, ~same_as_prev), axis=0)
    is_last = jnp.concatenate((~same_as_prev, true_row), axis=0)

    positions = jnp.broadcast_to(
        jnp.arange(count, dtype=jnp.int32).reshape((count, *(1,) * len(extra_shape))),
        x_flat.shape,
    )
    zero = jnp.asarray(0, dtype=jnp.int32)
    last_idx = jnp.asarray(count - 1, dtype=jnp.int32)
    group_start = jax.lax.cummax(jnp.where(is_first, positions, zero), axis=0)
    group_end = jax.lax.cummin(
        jnp.where(is_last, positions, last_idx), axis=0, reverse=True
    )

    avg_rank_sorted = 0.5 * (group_start + group_end).astype(real_dtype) + jnp.asarray(
        1.0, dtype=real_dtype
    )
    inverse = jnp.argsort(order, axis=0)
    ranks = jnp.take_along_axis(avg_rank_sorted, inverse, axis=0)

    contaminated = jnp.any(~jnp.isfinite(x_flat), axis=0, keepdims=True)
    return jnp.where(contaminated, jnp.asarray(jnp.nan, dtype=real_dtype), ranks)


def _rank_normalize(x: Array, real_dtype: jnp.dtype[Any], /) -> Array:
    """Blom rank-normalization over pooled chains and draws (Vehtari et al. 2021)."""
    num_chains, num_draws = x.shape[0], x.shape[1]
    extra_shape = x.shape[2:]
    total = num_chains * num_draws

    x_flat = x.reshape((total, *extra_shape))
    ranks = _average_ranks(x_flat, real_dtype)
    scaled = (ranks - jnp.asarray(3.0 / 8.0, dtype=real_dtype)) / jnp.asarray(
        total + 1.0 / 4.0, dtype=real_dtype
    )
    z_scores = jax.scipy.special.ndtri(scaled)
    return z_scores.reshape((num_chains, num_draws, *extra_shape))


def _center_chains(x: Array, dtype: jnp.dtype[Any], /) -> tuple[Array, Array]:
    """Return centered draws and chain means relative to a common origin."""
    values = x.astype(dtype)
    origin = values[:, :1]
    shifted = values - origin
    offset = jnp.mean(shifted, axis=1, keepdims=True)
    return shifted - offset, (origin - origin[:1]) + offset


def potential_scale_reduction(
    samples: ArrayLike, chain_axis: int = 0, sample_axis: int = 1
) -> Array:
    """Compute Gelman-Rubin potential scale reduction factor along chain/sample axes."""
    x = _to_standard_axes(samples, chain_axis, sample_axis)
    num_chains, num_draws = x.shape[0], x.shape[1]
    if num_chains < 2:
        raise ValueError("potential_scale_reduction requires at least two chains.")
    if num_draws < 2:
        raise ValueError("potential_scale_reduction requires at least two draws.")

    centered, per_chain_mean = _center_chains(x, _real_dtype(x))
    per_chain_var = jnp.sum(centered**2, axis=1, keepdims=True) / (num_draws - 1)
    between_var = num_draws * jnp.var(per_chain_mean, axis=0, ddof=1, keepdims=True)
    within_var = jnp.mean(per_chain_var, axis=0, keepdims=True)
    ratio = (between_var / within_var + (num_draws - 1.0)) / num_draws
    return jnp.squeeze(jnp.sqrt(ratio), axis=(0, 1))


def rhat(samples: ArrayLike, chain_axis: int = 0, sample_axis: int = 1) -> Array:
    """Compute Vehtari et al. (2021) rank-normalized split R-hat."""
    x = _to_standard_axes(samples, chain_axis, sample_axis)
    if x.shape[0] < 2 or x.shape[1] < 4:
        raise ValueError("rhat requires at least two chains and four draws.")

    real_dtype = _real_dtype(x)
    x_split = _split_chains(x)

    bulk_rhat = potential_scale_reduction(
        _rank_normalize(x_split, real_dtype), chain_axis=0, sample_axis=1
    )

    num_split_chains, num_split_draws = x_split.shape[0], x_split.shape[1]
    extra_shape = x_split.shape[2:]
    x_real = x_split.astype(real_dtype)
    pooled = x_real.reshape((num_split_chains * num_split_draws, *extra_shape))
    folded = jnp.abs(x_real - jnp.median(pooled, axis=0))
    tail_rhat = potential_scale_reduction(
        _rank_normalize(folded, real_dtype), chain_axis=0, sample_axis=1
    )
    # One diagnostic can be undefined (e.g. a constant folded trace) while
    # the other identifies nonconvergence. Nonfinite input is always invalid.
    return jnp.where(
        jnp.all(jnp.isfinite(x), axis=(0, 1)),
        jnp.fmax(bulk_rhat, tail_rhat),
        jnp.nan,
    )


def effective_sample_size(
    samples: ArrayLike, chain_axis: int = 0, sample_axis: int = 1
) -> Array:
    """Compute multi-chain ESS using FFT autocovariance and Geyer's IMS criterion."""
    x = _to_standard_axes(samples, chain_axis, sample_axis)
    num_chains, num_draws = x.shape[0], x.shape[1]
    if num_chains < 1:
        raise ValueError("effective_sample_size requires at least one chain.")
    if num_draws < 2:
        raise ValueError("effective_sample_size requires at least two draws.")

    real_dtype = _real_dtype(x)
    centered, chain_means = _center_chains(x, real_dtype)
    fft_size = next_fast_len(2 * num_draws)
    spectrum = jnp.fft.rfft(centered, n=fft_size, axis=1)
    autocov = jnp.fft.irfft(spectrum * jnp.conjugate(spectrum), n=fft_size, axis=1)
    autocov = autocov[:, :num_draws] / jnp.asarray(num_draws, dtype=real_dtype)

    mean_autocov = jnp.mean(autocov, axis=0, keepdims=True)
    mean_var0 = mean_autocov[:, 0:1] * jnp.asarray(
        num_draws / (num_draws - 1.0), dtype=real_dtype
    )

    weighted_var = mean_var0 * jnp.asarray(
        (num_draws - 1.0) / num_draws, dtype=real_dtype
    )
    if num_chains > 1:
        weighted_var = weighted_var + jnp.var(chain_means, axis=0, ddof=1, keepdims=True)
    is_degenerate = weighted_var <= 0.0
    safe_var = jnp.where(is_degenerate, jnp.ones_like(weighted_var), weighted_var)

    rho_tail = 1.0 - (mean_var0 - mean_autocov[:, 1:]) / safe_var
    rho_hat = jnp.concatenate((jnp.ones_like(mean_var0), rho_tail), axis=1)
    rho_lags = jnp.squeeze(rho_hat, axis=0)
    num_pairs = num_draws // 2
    rho_even = rho_lags[0::2]
    pair_sums = rho_even[:num_pairs] + rho_lags[1::2]

    # Geyer's initial positive sequence: contiguous prefix with pair_sums > 0.
    positive_pairs = pair_sums > 0.0
    pos_mask = jax.lax.associative_scan(jnp.logical_and, positive_pairs, axis=0)
    positive_count = jnp.sum(pos_mask.astype(jnp.int32), axis=0)

    # Geyer's initial monotone sequence: non-increasing prefix minimum on active pairs.
    monotone_sums = jax.lax.associative_scan(jnp.minimum, pair_sums, axis=0)
    active_pair_total = jnp.sum(
        jnp.where(pos_mask, monotone_sums, jnp.zeros_like(monotone_sums)),
        axis=0,
    )

    # Include the following even lag when it remains positive (Vehtari et al. 2021).
    safe_next = jnp.minimum(positive_count, rho_even.shape[0] - 1)
    safe_prev = jnp.maximum(positive_count - 1, 0)
    next_even = jnp.take_along_axis(rho_even, safe_next[None, ...], axis=0)[0]
    prev_sum = jnp.take_along_axis(monotone_sums, safe_prev[None, ...], axis=0)[0]
    bounded_extra = jnp.where(
        positive_count > 0, jnp.minimum(next_even, prev_sum), next_even
    )
    extra_even = jnp.where(
        (positive_count < rho_even.shape[0]) & (next_even > 0.0),
        bounded_extra,
        jnp.zeros_like(next_even),
    )

    ess_raw = num_chains * num_draws
    tau_floor = jnp.asarray(1.0 / math.log10(ess_raw), dtype=real_dtype)
    tau_hat = (
        jnp.asarray(-1.0, dtype=real_dtype)
        + jnp.asarray(2.0, dtype=real_dtype) * active_pair_total
        + extra_even
    )
    tau_hat = jnp.maximum(tau_hat, tau_floor)
    ess = jnp.asarray(ess_raw, dtype=real_dtype) / tau_hat

    degenerate_mask = jnp.squeeze(is_degenerate, axis=(0, 1))
    ess = jnp.where(degenerate_mask, jnp.zeros_like(ess), ess)
    usable = jnp.all(jnp.isfinite(x), axis=(0, 1)) & jnp.squeeze(
        jnp.isfinite(weighted_var), axis=(0, 1)
    )
    return jnp.where(usable, ess, jnp.asarray(jnp.nan, dtype=real_dtype))


def ess_bulk(samples: ArrayLike, chain_axis: int = 0, sample_axis: int = 1) -> Array:
    """Compute Vehtari et al. (2021) rank-normalized split-chain bulk ESS."""
    x = _to_standard_axes(samples, chain_axis, sample_axis)
    if x.shape[0] < 2 or x.shape[1] < 4:
        raise ValueError("ess_bulk requires at least two chains and four draws.")

    real_dtype = _real_dtype(x)
    z_scores = _rank_normalize(_split_chains(x), real_dtype)
    ess = effective_sample_size(z_scores, chain_axis=0, sample_axis=1)
    return jnp.where(jnp.all(jnp.isfinite(x), axis=(0, 1)), ess, jnp.nan)


def ess_tail(
    samples: ArrayLike,
    chain_axis: int = 0,
    sample_axis: int = 1,
    prob: float = 0.90,
) -> Array:
    """Compute Vehtari et al. (2021) split-chain tail ESS at central probability ``prob``."""
    probability = float(prob)
    if not math.isfinite(probability) or not 0.0 < probability < 1.0:
        raise ValueError("prob must lie strictly between zero and one.")

    x = _to_standard_axes(samples, chain_axis, sample_axis)
    if x.shape[0] < 2 or x.shape[1] < 4:
        raise ValueError("ess_tail requires at least two chains and four draws.")

    real_dtype = _real_dtype(x)
    x_split = _split_chains(x.astype(real_dtype))
    num_split_chains, num_split_draws = x_split.shape[0], x_split.shape[1]
    extra_shape = x_split.shape[2:]

    q_low = (1.0 - probability) / 2.0
    q_high = (1.0 + probability) / 2.0
    pooled = x_split.reshape((num_split_chains * num_split_draws, *extra_shape))
    lower_bound = jnp.quantile(pooled, q_low, axis=0)
    upper_bound = jnp.quantile(pooled, q_high, axis=0)

    lower_indicator = (x_split <= lower_bound[None, None]).astype(real_dtype)
    upper_indicator = (x_split <= upper_bound[None, None]).astype(real_dtype)
    lower_ess = effective_sample_size(lower_indicator, chain_axis=0, sample_axis=1)
    upper_ess = effective_sample_size(upper_indicator, chain_axis=0, sample_axis=1)

    contaminated = jnp.any(~jnp.isfinite(x), axis=(0, 1))
    return jnp.where(
        contaminated,
        jnp.asarray(jnp.nan, dtype=real_dtype),
        jnp.minimum(lower_ess, upper_ess),
    )


__all__ = [
    "effective_sample_size",
    "ess_bulk",
    "ess_tail",
    "potential_scale_reduction",
    "rhat",
]
