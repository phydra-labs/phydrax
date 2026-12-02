#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Ogita–Rump–Oishi error-free transformations and compensated carrier-phase math."""

from __future__ import annotations

import math
from numbers import Integral
from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


type PhasorSign = Literal[-1, 1]


def _normalize_axis(axis: int, ndim: int, /) -> int:
    if isinstance(axis, bool) or not isinstance(axis, Integral):
        raise TypeError("axis must be an integer.")
    if ndim <= 0:
        raise ValueError("Input array must have positive rank.")
    resolved = int(axis)
    if resolved < -ndim or resolved >= ndim:
        raise ValueError(f"axis {resolved} is out of bounds for rank {ndim}.")
    return resolved % ndim


def _validate_phasor_sign(sign: PhasorSign, /) -> PhasorSign:
    if isinstance(sign, bool) or not isinstance(sign, Integral):
        raise TypeError("sign must be -1 or 1.")
    resolved = int(sign)
    if resolved == -1:
        return -1
    if resolved == 1:
        return 1
    raise ValueError(f"sign must be -1 or 1; got {sign!r}.")


def _promote_real_floating(*values: ArrayLike) -> tuple[Array, ...]:
    raw_values: list[ArrayLike] = []
    arrays: list[Array] = []
    for value in values:
        if isinstance(value, bool):
            raise TypeError(
                "Error-free real transformations require numeric inputs, not bool."
            )
        if isinstance(value, complex):
            raise TypeError("Error-free real transformations require real-valued inputs.")
        if isinstance(value, (int, float)):
            raw_values.append(value)
            arrays.append(jnp.asarray(value))
            continue
        array = jnp.asarray(value)
        if jnp.issubdtype(array.dtype, jnp.complexfloating):
            raise TypeError("Error-free real transformations require real-valued inputs.")
        if array.dtype == jnp.dtype(jnp.bool_):
            raise TypeError(
                "Error-free real transformations require numeric inputs, not bool."
            )
        raw_values.append(array)
        arrays.append(array)
    dtype = jnp.result_type(*raw_values)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.asarray(0.0).dtype
    return tuple(array.astype(dtype) for array in arrays)


def _veltkamp_parameters(dtype: jnp.dtype, /) -> tuple[float, float, float, float, float]:
    """Return ``(splitter, hi_threshold, lo_threshold, scale_down, scale_up)``."""
    info = jnp.finfo(dtype)
    precision_bits = int(info.nmant) + 1
    split_bits = (precision_bits + 1) // 2
    splitter = float((1 << split_bits) + 1)
    max_exp = int(info.maxexp)
    min_exp = int(info.minexp)
    # Power-of-two scaling prevents overflow of `splitter * x` and underflow of `x_lo`.
    shift_bits = split_bits + 1
    hi_threshold = math.ldexp(1.0, max_exp - shift_bits - 2)
    lo_threshold = math.ldexp(1.0, min_exp + shift_bits + 2)
    scale_down = math.ldexp(1.0, -shift_bits)
    scale_up = math.ldexp(1.0, shift_bits)
    return splitter, hi_threshold, lo_threshold, scale_down, scale_up


def _veltkamp_split(value: Array, splitter: Array, /) -> tuple[Array, Array]:
    scaled = jax.lax.optimization_barrier(splitter * value)
    diff = jax.lax.optimization_barrier(scaled - value)
    high = jax.lax.optimization_barrier(scaled - diff)
    low = value - high
    return high, low


def two_sum(a: ArrayLike, b: ArrayLike, /) -> tuple[Array, Array]:
    """Knuth error-free floating-point sum returning ``(s, e)`` with ``s + e == a + b``.

    Uses explicit optimization barriers so XLA never elides the roundoff recovery
    terms ``(s - a)`` and ``(s - b_virtual)``.
    """
    left, right = _promote_real_floating(a, b)
    total = jax.lax.optimization_barrier(left + right)
    right_virtual = jax.lax.optimization_barrier(total - left)
    left_virtual = jax.lax.optimization_barrier(total - right_virtual)
    right_roundoff = right - right_virtual
    left_roundoff = left - left_virtual
    error = left_roundoff + right_roundoff
    return total, error


def _scaling_pair(
    value: Array,
    hi_threshold: Array,
    lo_threshold: Array,
    scale_down: Array,
    scale_up: Array,
    /,
) -> tuple[Array, Array]:
    zero = jnp.asarray(0.0, dtype=value.dtype)
    one = jnp.asarray(1.0, dtype=value.dtype)
    abs_value = jnp.abs(value)
    finite = jnp.isfinite(value)
    too_large = finite & (abs_value > hi_threshold)
    too_small = finite & (abs_value > zero) & (abs_value < lo_threshold)
    scale = jnp.where(too_large, scale_down, jnp.where(too_small, scale_up, one))
    inv_scale = jnp.where(too_large, scale_up, jnp.where(too_small, scale_down, one))
    return scale, inv_scale


def two_product_fma(a: ArrayLike, b: ArrayLike, /) -> tuple[Array, Array]:
    """Error-free floating-point product returning ``(p, e)`` with ``p + e == a * b``.

    Uses scaled Veltkamp–Dekker splitting and optimization barriers to preserve
    the separate rounding steps. Exactness requires no intermediate overflow
    or underflow and a representable residual.
    """
    left, right = _promote_real_floating(a, b)
    dtype = left.dtype
    splitter_val, hi_val, lo_val, down_val, up_val = _veltkamp_parameters(dtype)
    splitter = jnp.asarray(splitter_val, dtype=dtype)
    hi_threshold = jnp.asarray(hi_val, dtype=dtype)
    lo_threshold = jnp.asarray(lo_val, dtype=dtype)
    scale_down = jnp.asarray(down_val, dtype=dtype)
    scale_up = jnp.asarray(up_val, dtype=dtype)

    scale_left, inv_left = _scaling_pair(
        left, hi_threshold, lo_threshold, scale_down, scale_up
    )
    scale_right, inv_right = _scaling_pair(
        right, hi_threshold, lo_threshold, scale_down, scale_up
    )

    left_scaled = left * scale_left
    right_scaled = right * scale_right
    product_scaled = jax.lax.optimization_barrier(left_scaled * right_scaled)

    a_hi, a_lo = _veltkamp_split(left_scaled, splitter)
    b_hi, b_lo = _veltkamp_split(right_scaled, splitter)

    err1 = jax.lax.optimization_barrier(
        product_scaled - jax.lax.optimization_barrier(a_hi * b_hi)
    )
    err2 = jax.lax.optimization_barrier(err1 - jax.lax.optimization_barrier(a_hi * b_lo))
    err3 = jax.lax.optimization_barrier(err2 - jax.lax.optimization_barrier(a_lo * b_hi))
    error_scaled = jax.lax.optimization_barrier(a_lo * b_lo) - err3

    product = jax.lax.optimization_barrier(left * right)
    error = (error_scaled * inv_left) * inv_right
    return product, error


def _wrap_half_open_cycles(first: Array, second: Array, /) -> Array:
    """Wrap ``first + second`` (both in ``[-0.5, 0.5]``) accurately into ``[-0.5, 0.5)``."""
    dtype = first.dtype
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    sum_hi, sum_lo = two_sum(first, second)
    shift_pos = (sum_hi > half) | ((sum_hi == half) & (sum_lo >= zero))
    shift_neg = (sum_hi < -half) | ((sum_hi == -half) & (sum_lo < zero))
    shift = jnp.where(shift_pos, one, jnp.where(shift_neg, -one, zero))
    reduced = (sum_hi - shift) + sum_lo
    # If an in-range value just below +0.5 rounds up, keep the same side of the cut.
    upper = jnp.nextafter(half, zero)
    correction = jnp.where(reduced == half, upper - half, zero)
    reduced = reduced + jax.lax.stop_gradient(correction)
    return reduced


@jax.custom_jvp
def _reduced_product_cycles_core(frequency_hz: Array, delay_s: Array) -> Array:
    product, error = two_product_fma(frequency_hz, delay_s)
    product_frac = product - jnp.round(product)
    error_frac = error - jnp.round(error)
    reduced = _wrap_half_open_cycles(product_frac, error_frac)
    valid = jnp.isfinite(frequency_hz) & jnp.isfinite(delay_s)
    nan = jnp.asarray(jnp.nan, dtype=frequency_hz.dtype)
    return jnp.where(valid, reduced, nan)


@_reduced_product_cycles_core.defjvp
def _reduced_product_cycles_jvp(
    primals: tuple[Array, Array],
    tangents: tuple[Array, Array],
) -> tuple[Array, Array]:
    frequency_hz, delay_s = primals
    df, dtau = tangents
    primal_out = _reduced_product_cycles_core(frequency_hz, delay_s)
    tangent_out = delay_s * df + frequency_hz * dtau
    return primal_out, tangent_out


def reduced_product_cycles(frequency_hz: ArrayLike, delay_s: ArrayLike, /) -> Array:
    """Return compensated fractional cycles ``frac(f * tau)`` in ``[-0.5, 0.5)``.

    Avoids catastrophic phase cancellation at high carrier frequencies and long
    propagation delays (e.g. ``f = 300 GHz``, ``tau = 1e-2 s``). Preserves exact
    analytical sensitivities ``d/df = delay_s`` and ``d/dtau = frequency_hz``
    under both forward-mode (JVP) and reverse-mode (VJP) differentiation.
    """
    freq, delay = _promote_real_floating(frequency_hz, delay_s)
    freq_b, delay_b = jnp.broadcast_arrays(freq, delay)
    return _reduced_product_cycles_core(freq_b, delay_b)


def compensated_phasor(
    frequency_hz: ArrayLike,
    delay_s: ArrayLike,
    /,
    *,
    sign: PhasorSign = -1,
    reference_delay_s: ArrayLike = 0.0,
) -> Array:
    """Evaluate ``exp(sign * i * 2 * pi * frequency_hz * (delay_s - reference_delay_s))``.

    Uses error-free delay subtraction and cycle reduction before trigonometric
    evaluation to retain phase when a rounded carrier-delay product would lose it.
    """
    resolved_sign = _validate_phasor_sign(sign)
    freq, delay, ref_delay = _promote_real_floating(
        frequency_hz, delay_s, reference_delay_s
    )
    dtype = freq.dtype
    if dtype in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
        dtype = jnp.dtype(jnp.float32)
        freq, delay, ref_delay = (
            value.astype(dtype) for value in (freq, delay, ref_delay)
        )
    delay_b, ref_b = jnp.broadcast_arrays(delay, ref_delay)
    dt_hi, dt_lo = two_sum(delay_b, -ref_b)
    freq_b, dt_hi_b, dt_lo_b = jnp.broadcast_arrays(freq, dt_hi, dt_lo)
    cycles_hi = _reduced_product_cycles_core(freq_b, dt_hi_b)
    cycles_lo = _reduced_product_cycles_core(freq_b, dt_lo_b)
    cycles = _wrap_half_open_cycles(cycles_hi, cycles_lo)
    valid = jnp.isfinite(freq_b) & jnp.isfinite(dt_hi_b) & jnp.isfinite(dt_lo_b)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    cycles = jnp.where(valid, cycles, nan)
    two_pi_sign = jnp.asarray(2.0 * math.pi * resolved_sign, dtype=dtype)
    angle = two_pi_sign * cycles
    return jax.lax.complex(jnp.cos(angle), jnp.sin(angle))


@jax.custom_jvp
def _kahan_sum_leading_real(values: Array) -> Array:
    zero = jnp.zeros(values.shape[1:], dtype=values.dtype)

    def _step(
        carry: tuple[Array, Array], item: Array
    ) -> tuple[tuple[Array, Array], None]:
        total, compensation = carry
        candidate = jax.lax.optimization_barrier(total + item)
        delta = jnp.where(
            jnp.abs(total) >= jnp.abs(item),
            jax.lax.optimization_barrier(total - candidate) + item,
            jax.lax.optimization_barrier(item - candidate) + total,
        )
        return (candidate, compensation + delta), None

    (total, compensation), _ = jax.lax.scan(_step, (zero, zero), values)
    return total + compensation


@_kahan_sum_leading_real.defjvp
def _kahan_sum_leading_real_jvp(
    primals: tuple[Array],
    tangents: tuple[Array],
) -> tuple[Array, Array]:
    (values,) = primals
    (dvalues,) = tangents
    return _kahan_sum_leading_real(values), jnp.sum(dvalues, axis=0)


def kahan_sum(
    values: ArrayLike,
    /,
    *,
    axis: int = -1,
    keepdims: bool = False,
) -> Array:
    """Fixed-order Kahan–Babuška–Neumaier compensated summation along ``axis``."""
    if not isinstance(keepdims, bool):
        raise TypeError("keepdims must be a bool.")
    array = jnp.asarray(values)
    if array.dtype == jnp.dtype(jnp.bool_):
        raise TypeError("kahan_sum requires numeric values, not bool.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(jnp.asarray(0.0).dtype)
    resolved_axis = _normalize_axis(axis, array.ndim)
    moved = jnp.moveaxis(array, resolved_axis, 0)
    if jnp.issubdtype(moved.dtype, jnp.complexfloating):
        summed = jax.lax.complex(
            _kahan_sum_leading_real(jnp.real(moved)),
            _kahan_sum_leading_real(jnp.imag(moved)),
        )
    else:
        summed = _kahan_sum_leading_real(moved)
    if keepdims:
        return jnp.expand_dims(summed, axis=resolved_axis)
    return summed


__all__ = [
    "PhasorSign",
    "compensated_phasor",
    "kahan_sum",
    "reduced_product_cycles",
    "two_product_fma",
    "two_sum",
]
