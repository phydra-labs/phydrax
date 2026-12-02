#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from typing import assert_never, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..typing import parse
from ._axis import _positive_int


type WindowNormalization = Literal["none", "coherent-gain", "noise-power", "unit-energy"]


def _floating_dtype(dtype: DTypeLike | None, /) -> jnp.dtype:
    resolved = jnp.asarray(0.0).dtype if dtype is None else jnp.dtype(dtype)
    if not jnp.issubdtype(resolved, jnp.floating):
        raise TypeError("Signal windows require a real floating dtype.")
    return resolved


def _window_coordinate(
    length: int,
    periodic: bool,
    dtype: jnp.dtype,
    /,
) -> Array:
    size = _positive_int(length, "length")
    if not isinstance(periodic, bool):
        raise TypeError("periodic must be a bool.")
    if size == 1:
        return jnp.zeros((1,), dtype=dtype)
    denominator = size if periodic else size - 1
    return jnp.arange(size, dtype=dtype) / jnp.asarray(denominator, dtype=dtype)


def _real_scalar(value: ArrayLike, name: str, dtype: jnp.dtype, /) -> Array:
    raw = jnp.asarray(value)
    if raw.ndim != 0 or jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must be a real scalar.")
    if raw.dtype == jnp.dtype(jnp.bool_):
        raise TypeError(f"{name} must be a real scalar, not bool.")
    return jnp.asarray(raw, dtype=dtype)


def _validate_window_vector(window: ArrayLike, /) -> Array:
    values = jnp.asarray(window)
    if values.ndim != 1 or values.shape[0] == 0:
        raise ValueError("window must be a nonempty one-dimensional array.")
    if not jnp.issubdtype(values.dtype, jnp.inexact):
        values = values.astype(jnp.asarray(0.0).dtype)
    return values


def window_enbw(window: ArrayLike, /) -> Array:
    """Return the equivalent noise bandwidth (ENBW) in DFT bins.

    Defined as ``N * sum(|w|^2) / |sum(w)|^2`` for a length-``N`` window.
    ENBW is invariant under positive scalar normalization of ``window``.
    """
    values = _validate_window_vector(window)
    real_dtype = values.real.dtype
    length = jnp.asarray(float(values.shape[0]), dtype=real_dtype)
    energy = jnp.sum(jnp.real(values * jnp.conj(values))).astype(real_dtype)
    coherent = jnp.abs(jnp.sum(values)).astype(real_dtype)
    denom = coherent * coherent
    zero = jnp.asarray(0.0, dtype=real_dtype)
    one = jnp.asarray(1.0, dtype=real_dtype)
    positive = denom > zero
    safe_denom = jnp.where(positive, denom, one)
    return jnp.where(
        positive,
        length * energy / safe_denom,
        jnp.asarray(math.inf, dtype=real_dtype),
    )


def normalize_window(
    window: ArrayLike,
    mode: WindowNormalization = "none",
    /,
) -> Array:
    """Normalize a 1D window according to an explicit gain/energy convention.

    - ``"none"``: return ``window`` unchanged.
    - ``"coherent-gain"``: scale so ``mean(w) == 1`` (preserves sinusoid DFT peak
      amplitude; leaves the rectangular window unchanged).
    - ``"noise-power"``: scale so ``mean(|w|^2) == 1`` (preserves white-noise
      variance per sample; leaves the rectangular window unchanged).
    - ``"unit-energy"``: scale so ``sum(|w|^2) == 1`` (unit L2 norm).
    """
    values = _validate_window_vector(window)
    resolved_mode = parse(mode, WindowNormalization, "mode")
    real_dtype = values.real.dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    length = jnp.asarray(float(values.shape[0]), dtype=real_dtype)

    match resolved_mode:
        case "none":
            return values
        case "coherent-gain":
            gain = jnp.sum(values) / length.astype(values.dtype)
            scale = eqx.error_if(
                gain,
                jnp.abs(gain) <= zero,
                "Cannot apply coherent-gain normalization to a zero-mean window.",
            )
            return values / scale
        case "noise-power":
            mean_power = (
                jnp.sum(jnp.real(values * jnp.conj(values))).astype(real_dtype) / length
            )
            mean_power = eqx.error_if(
                mean_power,
                mean_power <= zero,
                "Cannot apply noise-power normalization to a zero-energy window.",
            )
            return values / jnp.sqrt(mean_power).astype(values.dtype)
        case "unit-energy":
            energy = jnp.sum(jnp.real(values * jnp.conj(values))).astype(real_dtype)
            energy = eqx.error_if(
                energy,
                energy <= zero,
                "Cannot apply unit-energy normalization to a zero-energy window.",
            )
            return values / jnp.sqrt(energy).astype(values.dtype)
        case _:
            assert_never(resolved_mode)


def hann_window(
    length: int,
    /,
    *,
    periodic: bool = True,
    normalization: WindowNormalization = "none",
    dtype: DTypeLike | None = None,
) -> Array:
    """Return a periodic or symmetric Hann window."""
    resolved_dtype = _floating_dtype(dtype)
    coordinate = _window_coordinate(length, periodic, resolved_dtype)
    if length == 1:
        raw = jnp.ones((1,), dtype=resolved_dtype)
    else:
        half = jnp.asarray(0.5, dtype=resolved_dtype)
        two_pi = jnp.asarray(2.0 * math.pi, dtype=resolved_dtype)
        raw = half - half * jnp.cos(two_pi * coordinate)
    return normalize_window(raw, normalization)


def hamming_window(
    length: int,
    /,
    *,
    periodic: bool = True,
    normalization: WindowNormalization = "none",
    dtype: DTypeLike | None = None,
) -> Array:
    """Return a periodic or symmetric Hamming window."""
    resolved_dtype = _floating_dtype(dtype)
    coordinate = _window_coordinate(length, periodic, resolved_dtype)
    if length == 1:
        raw = jnp.ones((1,), dtype=resolved_dtype)
    else:
        a0 = jnp.asarray(0.54, dtype=resolved_dtype)
        a1 = jnp.asarray(0.46, dtype=resolved_dtype)
        two_pi = jnp.asarray(2.0 * math.pi, dtype=resolved_dtype)
        raw = a0 - a1 * jnp.cos(two_pi * coordinate)
    return normalize_window(raw, normalization)


def blackman_window(
    length: int,
    /,
    *,
    periodic: bool = True,
    normalization: WindowNormalization = "none",
    dtype: DTypeLike | None = None,
) -> Array:
    """Return a periodic or symmetric Blackman window."""
    resolved_dtype = _floating_dtype(dtype)
    coordinate = _window_coordinate(length, periodic, resolved_dtype)
    if length == 1:
        raw = jnp.ones((1,), dtype=resolved_dtype)
    else:
        two_pi = jnp.asarray(2.0 * math.pi, dtype=resolved_dtype)
        two = jnp.asarray(2.0, dtype=resolved_dtype)
        angle = two_pi * coordinate
        raw = (
            jnp.asarray(0.42, dtype=resolved_dtype)
            - jnp.asarray(0.5, dtype=resolved_dtype) * jnp.cos(angle)
            + jnp.asarray(0.08, dtype=resolved_dtype) * jnp.cos(two * angle)
        )
    return normalize_window(raw, normalization)


def blackman_harris_window(
    length: int,
    /,
    *,
    periodic: bool = True,
    normalization: WindowNormalization = "none",
    dtype: DTypeLike | None = None,
) -> Array:
    """Return a minimum 4-term Blackman–Harris window (-92 dB peak sidelobes)."""
    resolved_dtype = _floating_dtype(dtype)
    coordinate = _window_coordinate(length, periodic, resolved_dtype)
    if length == 1:
        raw = jnp.ones((1,), dtype=resolved_dtype)
    else:
        two_pi = jnp.asarray(2.0 * math.pi, dtype=resolved_dtype)
        two = jnp.asarray(2.0, dtype=resolved_dtype)
        three = jnp.asarray(3.0, dtype=resolved_dtype)
        angle = two_pi * coordinate
        raw = (
            jnp.asarray(0.35875, dtype=resolved_dtype)
            - jnp.asarray(0.48829, dtype=resolved_dtype) * jnp.cos(angle)
            + jnp.asarray(0.14128, dtype=resolved_dtype) * jnp.cos(two * angle)
            - jnp.asarray(0.01168, dtype=resolved_dtype) * jnp.cos(three * angle)
        )
    return normalize_window(raw, normalization)


def _chebyshev_poly(order: int, x: Array, /) -> Array:
    """Evaluate Chebyshev polynomial ``T_order(x)`` smoothly for ``|x| <= 1`` and ``|x| > 1``."""
    dtype = x.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    p = jnp.asarray(float(order), dtype=dtype)
    abs_x = jnp.abs(x)
    inside = abs_x <= one
    # Clamp inactive branches strictly inside their differentiable domains.
    safe_inside = jnp.where(inside, x, jnp.zeros_like(x))
    safe_outside = jnp.where(inside, jnp.asarray(2.0, dtype=dtype), abs_x)
    trig = jnp.cos(p * jnp.arccos(safe_inside))
    hyper = jnp.cosh(p * jnp.arccosh(safe_outside))
    sign_neg = jnp.asarray(-1.0 if (order % 2) == 1 else 1.0, dtype=dtype)
    outside = jnp.where(x >= jnp.asarray(0.0, dtype=dtype), hyper, sign_neg * hyper)
    return jnp.where(inside, trig, outside)


def dolph_chebyshev_window(
    length: int,
    sidelobe_db: ArrayLike,
    /,
    *,
    periodic: bool = True,
    normalization: WindowNormalization = "none",
    dtype: DTypeLike | None = None,
) -> Array:
    """Return a differentiable Dolph–Chebyshev window with equiripple sidelobes.

    ``sidelobe_db`` is the positive sidelobe attenuation in decibels (for example
    ``60.0`` for ``-60 dB`` sidelobes).
    """
    size = _positive_int(length, "length")
    if not isinstance(periodic, bool):
        raise TypeError("periodic must be a bool.")
    resolved_dtype = _floating_dtype(dtype)
    atten = _real_scalar(sidelobe_db, "sidelobe_db", resolved_dtype)
    atten = eqx.error_if(
        atten,
        ~jnp.isfinite(atten) | (atten <= jnp.asarray(0.0, dtype=resolved_dtype)),
        "sidelobe_db must be finite and positive.",
    )
    if size == 1:
        return normalize_window(jnp.ones((1,), dtype=resolved_dtype), normalization)

    sym_length = size + 1 if periodic else size
    order = sym_length - 1
    ten = jnp.asarray(10.0, dtype=resolved_dtype)
    twenty = jnp.asarray(20.0, dtype=resolved_dtype)
    one = jnp.asarray(1.0, dtype=resolved_dtype)
    two = jnp.asarray(2.0, dtype=resolved_dtype)
    pi = jnp.asarray(math.pi, dtype=resolved_dtype)
    order_f = jnp.asarray(float(order), dtype=resolved_dtype)
    sym_f = jnp.asarray(float(sym_length), dtype=resolved_dtype)

    ratio = jnp.power(ten, atten / twenty)
    beta = jnp.cosh(jnp.arccosh(jnp.maximum(ratio, one)) / order_f)

    half_k = (sym_length + 1) // 2
    k = jnp.arange(half_k, dtype=resolved_dtype)
    spectrum = _chebyshev_poly(order, beta * jnp.cos(pi * k / sym_f))
    n = jnp.arange(sym_length, dtype=resolved_dtype) - jnp.asarray(
        0.5 * (sym_length - 1), dtype=resolved_dtype
    )
    if half_k > 1:
        k_pos = k[1:]
        cos_mat = jnp.cos((two * pi / sym_f) * (k_pos[:, None] * n[None, :]))
        raw_sym = spectrum[0] + two * (spectrum[1:] @ cos_mat)
    else:
        raw_sym = jnp.full((sym_length,), spectrum[0], dtype=resolved_dtype)
    raw_sym = raw_sym / jnp.max(raw_sym)
    return normalize_window(raw_sym[:size], normalization)


def taylor_window(
    length: int,
    /,
    *,
    nbar: int = 4,
    sidelobe_db: ArrayLike = 30.0,
    periodic: bool = True,
    normalization: WindowNormalization = "none",
    dtype: DTypeLike | None = None,
) -> Array:
    """Return a differentiable Taylor ``nbar`` window with controlled near-in sidelobes.

    ``sidelobe_db`` is the positive sidelobe attenuation in decibels (default
    ``30.0`` for ``-30 dB`` sidelobes).
    """
    size = _positive_int(length, "length")
    nbar_ = _positive_int(nbar, "nbar")
    if not isinstance(periodic, bool):
        raise TypeError("periodic must be a bool.")
    resolved_dtype = _floating_dtype(dtype)
    atten = _real_scalar(sidelobe_db, "sidelobe_db", resolved_dtype)
    atten = eqx.error_if(
        atten,
        ~jnp.isfinite(atten) | (atten <= jnp.asarray(0.0, dtype=resolved_dtype)),
        "sidelobe_db must be finite and positive.",
    )
    if size == 1 or nbar_ == 1:
        return normalize_window(jnp.ones((size,), dtype=resolved_dtype), normalization)

    sym_length = size + 1 if periodic else size
    one = jnp.asarray(1.0, dtype=resolved_dtype)
    two = jnp.asarray(2.0, dtype=resolved_dtype)
    half = jnp.asarray(0.5, dtype=resolved_dtype)
    pi = jnp.asarray(math.pi, dtype=resolved_dtype)
    ten = jnp.asarray(10.0, dtype=resolved_dtype)
    twenty = jnp.asarray(20.0, dtype=resolved_dtype)
    sym_f = jnp.asarray(float(sym_length), dtype=resolved_dtype)
    nbar_f = jnp.asarray(float(nbar_), dtype=resolved_dtype)

    ratio = jnp.power(ten, atten / twenty)
    a_param = jnp.arccosh(jnp.maximum(ratio, one)) / pi
    sigma2 = (nbar_f * nbar_f) / (a_param * a_param + (nbar_f - half) ** 2)

    m = jnp.arange(1, nbar_, dtype=resolved_dtype)
    m2 = m * m
    signs = jnp.where((jnp.arange(nbar_ - 1, dtype=jnp.int32) % 2) == 0, one, -one)
    numer_matrix = one - (m2[:, None] / sigma2) / (
        a_param * a_param + (m[None, :] - half) ** 2
    )
    numer = signs * jnp.prod(numer_matrix, axis=1)

    idx = jnp.arange(nbar_ - 1, dtype=jnp.int32)
    diag_mask = idx[:, None] == idx[None, :]
    denom_matrix = jnp.where(diag_mask, one, one - m2[:, None] / m2[None, :])
    denom = two * jnp.prod(denom_matrix, axis=1)
    coefficients = numer / denom

    n = jnp.arange(sym_length, dtype=resolved_dtype) - jnp.asarray(
        0.5 * (sym_length - 1), dtype=resolved_dtype
    )
    cos_mat = jnp.cos((two * pi / sym_f) * (m[:, None] * n[None, :]))
    raw_sym = one + two * (coefficients @ cos_mat)
    # Normalize by continuous midpoint value W((M-1)/2) = 1 + 2 * sum(F_m).
    midpoint = one + two * jnp.sum(coefficients)
    raw_sym = raw_sym / midpoint
    return normalize_window(raw_sym[:size], normalization)


def kaiser_window(
    length: int,
    beta: ArrayLike,
    /,
    *,
    periodic: bool = True,
    normalization: WindowNormalization = "none",
    dtype: DTypeLike | None = None,
) -> Array:
    """Return a periodic or symmetric differentiable Kaiser window."""
    resolved_dtype = _floating_dtype(dtype)
    beta_value = _real_scalar(beta, "beta", resolved_dtype)
    beta_value = eqx.error_if(
        beta_value,
        ~jnp.isfinite(beta_value) | (beta_value < jnp.asarray(0.0, dtype=resolved_dtype)),
        "beta must be finite and nonnegative.",
    )
    coordinate = _window_coordinate(length, periodic, resolved_dtype)
    if length == 1:
        raw = jnp.ones((1,), dtype=resolved_dtype)
    else:
        zero = jnp.asarray(0.0, dtype=resolved_dtype)
        one = jnp.asarray(1.0, dtype=resolved_dtype)
        two = jnp.asarray(2.0, dtype=resolved_dtype)
        radial = two * coordinate - one
        argument = beta_value * jnp.sqrt(jnp.maximum(zero, one - radial * radial))
        raw = (
            jax.lax.bessel_i0e(argument)
            / jax.lax.bessel_i0e(beta_value)
            * jnp.exp(argument - beta_value)
        )
    return normalize_window(raw, normalization)


def tukey_window(
    length: int,
    alpha: ArrayLike = 0.5,
    /,
    *,
    periodic: bool = True,
    normalization: WindowNormalization = "none",
    dtype: DTypeLike | None = None,
) -> Array:
    """Return a periodic or symmetric differentiable Tukey window."""
    resolved_dtype = _floating_dtype(dtype)
    alpha_value = _real_scalar(alpha, "alpha", resolved_dtype)
    zero = jnp.asarray(0.0, dtype=resolved_dtype)
    one = jnp.asarray(1.0, dtype=resolved_dtype)
    half = jnp.asarray(0.5, dtype=resolved_dtype)
    two = jnp.asarray(2.0, dtype=resolved_dtype)
    pi = jnp.asarray(math.pi, dtype=resolved_dtype)
    alpha_value = eqx.error_if(
        alpha_value,
        ~jnp.isfinite(alpha_value) | (alpha_value < zero) | (alpha_value > one),
        "alpha must be finite and lie in [0, 1].",
    )
    coordinate = _window_coordinate(length, periodic, resolved_dtype)
    if length == 1:
        raw = jnp.ones((1,), dtype=resolved_dtype)
    else:
        safe_alpha = jnp.where(alpha_value == zero, one, alpha_value)
        rising = half * (one + jnp.cos(pi * (two * coordinate / safe_alpha - one)))
        falling = half * (
            one + jnp.cos(pi * (two * coordinate / safe_alpha - two / safe_alpha + one))
        )
        tapered = jnp.where(
            coordinate < alpha_value * half,
            rising,
            jnp.where(coordinate > one - alpha_value * half, falling, one),
        )
        raw = jnp.where(
            alpha_value <= zero,
            jnp.ones_like(tapered),
            jnp.where(
                alpha_value >= one,
                hann_window(length, periodic=periodic, dtype=resolved_dtype),
                tapered,
            ),
        )
    return normalize_window(raw, normalization)


__all__ = [
    "WindowNormalization",
    "blackman_harris_window",
    "blackman_window",
    "dolph_chebyshev_window",
    "hamming_window",
    "hann_window",
    "kaiser_window",
    "normalize_window",
    "taylor_window",
    "tukey_window",
    "window_enbw",
]
