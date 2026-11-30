#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable Langevin function, derivative, and inverse."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import Array
from jax.custom_derivatives import SymbolicZero
from jax.typing import ArrayLike

from ._dtype import promote_real


# Crossover between the exact Bernoulli Maclaurin series and the overflow-safe
# exponential representation. At |x| = 0.7, the 15-term series and direct form
# both reach full float64 precision for L, L', L'', and L''' without float32
# cancellation near zero.
_SERIES_THRESHOLD = 0.7

# Exact Maclaurin coefficients c_n = 2^(2n) B_{2n} / (2n)! for L(x) = sum c_n x^(2n-1).
_LANGEVIN_SERIES_COEFFS: tuple[float, ...] = (
    0.3333333333333333,  # x^1  (1/3)
    -0.022222222222222223,  # x^3  (-1/45)
    0.0021164021164021165,  # x^5  (2/945)
    -0.00021164021164021165,  # x^7  (-1/4725)
    2.1377799155576935e-05,  # x^9  (2/93555)
    -2.1644042808063972e-06,  # x^11 (-1382/638512875)
    2.1925947851873778e-07,  # x^13 (4/18243225)
    -2.2214608789979678e-08,  # x^15
    2.2507846516808994e-09,  # x^17
    -2.2805151204592183e-10,  # x^19
    2.3106432599002624e-11,  # x^21
    -2.3411706819824882e-12,  # x^23
    2.3721017400233653e-13,  # x^25
    -2.4034415333307705e-14,  # x^27
    2.4351954029183367e-15,  # x^29
)

# Exact Maclaurin coefficients for L'(x) = sum (2n - 1) c_n x^(2n-2).
_LANGEVIN_DERIVATIVE_SERIES_COEFFS: tuple[float, ...] = (
    0.3333333333333333,  # x^0  (1/3)
    -0.06666666666666667,  # x^2  (-1/15)
    0.010582010582010581,  # x^4  (2/189)
    -0.0014814814814814814,  # x^6  (-1/675)
    0.0001924001924001924,  # x^8  (2/10395)
    -2.380844708887037e-05,  # x^10
    2.8503732207435913e-06,  # x^12
    -3.332191318496952e-07,  # x^14
    3.8263339078575285e-08,  # x^16
    -4.332978728872515e-09,  # x^18
    4.852350845790551e-10,  # x^20
    -5.3846925685597234e-11,  # x^22
    5.930254350058414e-12,  # x^24
    -6.489292139993081e-13,  # x^26
    7.062066668463177e-14,  # x^28
)

# Exact Maclaurin coefficients for L''(x) = sum (2n - 1)(2n - 2) c_n x^(2n-3), n >= 2.
_LANGEVIN_SECOND_DERIVATIVE_SERIES_COEFFS: tuple[float, ...] = (
    -0.13333333333333333,  # x^1  (-2/15)
    0.042328042328042326,  # x^3  (8/189)
    -0.008888888888888889,  # x^5  (-2/225)
    0.0015392015392015391,  # x^7  (16/10395)
    -0.0002380844708887037,  # x^9
    3.4204478648923095e-05,  # x^11
    -4.665067845895733e-06,  # x^13
    6.122134252572046e-07,  # x^15
    -7.799361711970527e-08,  # x^17
    9.704701691581102e-09,  # x^19
    -1.184632365083139e-09,  # x^21
    1.4232610440140192e-10,  # x^23
    -1.687215956398201e-11,  # x^25
    1.9773786671696897e-12,  # x^27
    -2.294652988201003e-13,  # x^29
)


def _horner(coefficients: tuple[float, ...], argument: Array) -> Array:
    dtype = argument.dtype
    value = jnp.full_like(argument, coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        value = value * argument + jnp.asarray(coefficient, dtype=dtype)
    return value


def _apply_tangent(derivative: Array, tangent: Array | SymbolicZero) -> Array:
    if isinstance(tangent, SymbolicZero):
        return jnp.zeros_like(derivative)
    return derivative * tangent


def _langevin_primal(x: Array) -> Array:
    dtype = x.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    abs_x = jnp.abs(x)
    small = abs_x < jnp.asarray(_SERIES_THRESHOLD, dtype=dtype)
    large_finite = (~small) & jnp.isfinite(x)

    safe_small_x = jnp.where(small, x, jnp.zeros_like(x))
    series = safe_small_x * _horner(_LANGEVIN_SERIES_COEFFS, safe_small_x * safe_small_x)

    safe_large_abs_x = jnp.where(large_finite, abs_x, jnp.ones_like(abs_x))
    neg_two_x = jnp.asarray(-2.0, dtype=dtype) * safe_large_abs_x
    exp_neg2x = jnp.exp(neg_two_x)
    one_minus_exp = -jnp.expm1(neg_two_x)
    sign_x = jnp.where(
        x < jnp.asarray(0.0, dtype=dtype), -jnp.ones_like(x), jnp.ones_like(x)
    )
    large = sign_x * ((one + exp_neg2x) / one_minus_exp - one / safe_large_abs_x)

    value = jnp.where(small, series, large)
    value = jnp.where(jnp.isinf(x), sign_x, value)
    return jnp.where(jnp.isnan(x), jnp.full_like(x, jnp.nan), value)


def _langevin_derivative_primal(x: Array) -> Array:
    dtype = x.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    abs_x = jnp.abs(x)
    small = abs_x < jnp.asarray(_SERIES_THRESHOLD, dtype=dtype)
    large_finite = (~small) & jnp.isfinite(x)

    safe_small_x = jnp.where(small, x, jnp.zeros_like(x))
    series = _horner(_LANGEVIN_DERIVATIVE_SERIES_COEFFS, safe_small_x * safe_small_x)

    safe_large_abs_x = jnp.where(large_finite, abs_x, jnp.ones_like(abs_x))
    neg_two_x = jnp.asarray(-2.0, dtype=dtype) * safe_large_abs_x
    exp_neg2x = jnp.exp(neg_two_x)
    one_minus_exp = -jnp.expm1(neg_two_x)
    inv_x = one / safe_large_abs_x
    large = inv_x * inv_x - jnp.asarray(4.0, dtype=dtype) * exp_neg2x / (
        one_minus_exp * one_minus_exp
    )

    value = jnp.where(small, series, large)
    value = jnp.where(jnp.isinf(x), jnp.zeros_like(x), value)
    return jnp.where(jnp.isnan(x), jnp.full_like(x, jnp.nan), value)


def _langevin_second_derivative(x: Array) -> Array:
    """Evaluate ``L''(x) = 2 coth(x) csch^2(x) - 2 / x^3`` safely for AD."""
    dtype = x.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    abs_x = jnp.abs(x)
    small = abs_x < jnp.asarray(_SERIES_THRESHOLD, dtype=dtype)
    large_finite = (~small) & jnp.isfinite(x)

    safe_small_x = jnp.where(small, x, jnp.zeros_like(x))
    series = safe_small_x * _horner(
        _LANGEVIN_SECOND_DERIVATIVE_SERIES_COEFFS, safe_small_x * safe_small_x
    )

    safe_large_abs_x = jnp.where(large_finite, abs_x, jnp.ones_like(abs_x))
    neg_two_x = jnp.asarray(-2.0, dtype=dtype) * safe_large_abs_x
    exp_neg2x = jnp.exp(neg_two_x)
    inv_u = one / (-jnp.expm1(neg_two_x))
    inv_x = one / safe_large_abs_x
    sign_x = jnp.where(
        x < jnp.asarray(0.0, dtype=dtype), -jnp.ones_like(x), jnp.ones_like(x)
    )
    large_pos = jnp.asarray(8.0, dtype=dtype) * exp_neg2x * (one + exp_neg2x) * (
        inv_u * inv_u * inv_u
    ) - jnp.asarray(2.0, dtype=dtype) * (inv_x * inv_x * inv_x)
    large = sign_x * large_pos

    value = jnp.where(small, series, large)
    value = jnp.where(jnp.isinf(x), jnp.zeros_like(x), value)
    return jnp.where(jnp.isnan(x), jnp.full_like(x, jnp.nan), value)


@jax.custom_jvp
def _langevin_array(x: Array) -> Array:
    return _langevin_primal(x)


@jax.custom_jvp
def _langevin_derivative_array(x: Array) -> Array:
    return _langevin_derivative_primal(x)


def _langevin_jvp(
    primals: tuple[Array],
    tangents: tuple[Array | SymbolicZero],
) -> tuple[Array, Array]:
    (x,) = primals
    (x_tangent,) = tangents
    value = _langevin_array(x)
    if isinstance(x_tangent, SymbolicZero):
        return value, jnp.zeros_like(value)
    return value, _apply_tangent(_langevin_derivative_array(x), x_tangent)


def _langevin_derivative_jvp(
    primals: tuple[Array],
    tangents: tuple[Array | SymbolicZero],
) -> tuple[Array, Array]:
    (x,) = primals
    (x_tangent,) = tangents
    value = _langevin_derivative_array(x)
    if isinstance(x_tangent, SymbolicZero):
        return value, jnp.zeros_like(value)
    return value, _apply_tangent(_langevin_second_derivative(x), x_tangent)


_langevin_array.defjvp(_langevin_jvp, symbolic_zeros=True)
_langevin_derivative_array.defjvp(_langevin_derivative_jvp, symbolic_zeros=True)


def _langevin_residual_positive(x: Array, y: Array) -> Array:
    """Evaluate ``L(x) - y`` for ``x >= 0, y in [0, 1)`` without cancellation near 1."""
    dtype = x.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    small = x < jnp.asarray(_SERIES_THRESHOLD, dtype=dtype)

    safe_small_x = jnp.where(small, x, jnp.zeros_like(x))
    series = safe_small_x * _horner(_LANGEVIN_SERIES_COEFFS, safe_small_x * safe_small_x)

    safe_large_x = jnp.where(small, jnp.ones_like(x), x)
    neg_two_x = jnp.asarray(-2.0, dtype=dtype) * safe_large_x
    exp_neg2x = jnp.exp(neg_two_x)
    one_minus_exp = -jnp.expm1(neg_two_x)
    inv_x = one / safe_large_x
    large = (one + exp_neg2x) / one_minus_exp - inv_x

    value = jnp.where(small, series, large)
    # Near y = 1, avoid subtracting 1 from coth(x) = 1 + 2 e^(-2x)/(1 - e^(-2x)).
    near_one = (jnp.asarray(2.0, dtype=dtype) * exp_neg2x / one_minus_exp - inv_x) + (
        one - y
    )
    return jnp.where(y >= jnp.asarray(0.5, dtype=dtype), near_one, value - y)


def _inverse_langevin_primal(y: Array, iterations: int) -> Array:
    dtype = y.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)

    abs_y = jnp.abs(y)
    valid = abs_y < one
    safe_y = jnp.where(valid, abs_y, jnp.zeros_like(y))
    one_minus_y = one - safe_y

    # Strict concavity of L on (0, inf) gives 3*y <= L^{-1}(y) <= 1/(1 - y) for
    # every y in [0, 1). Pad both endpoints slightly so 1-ULP rounding of 3*y or
    # 1/(1 - y) never excludes the IEEE-754 root from the initial bracket.
    lo = jnp.asarray(3.0 * (1.0 - 1e-4), dtype=dtype) * safe_y
    hi = jnp.asarray(1.0 + 1e-4, dtype=dtype) / one_minus_y

    # Odd-symmetric Kroger [7/2] Pade-type seed matching 3y + (9/5)y^3 at 0
    # and the exact 1/(1 - y) pole as y -> 1-, with max relative error ~2.7e-3.
    y2 = safe_y * safe_y
    seed_num = safe_y * (
        jnp.asarray(3.0, dtype=dtype)
        - jnp.asarray(0.2, dtype=dtype)
        * y2
        * (
            jnp.asarray(6.0, dtype=dtype)
            + y2 * (one - jnp.asarray(2.0, dtype=dtype) * y2)
        )
    )
    seed_den = one_minus_y * (one + safe_y)
    x0 = jnp.clip(seed_num / seed_den, lo, hi)

    def step(_: int, state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        x, lower, upper = state
        residual = _langevin_residual_positive(x, safe_y)
        deriv = _langevin_derivative_primal(x)
        lower_next = jnp.where(residual < zero, jnp.maximum(lower, x), lower)
        upper_next = jnp.where(residual > zero, jnp.minimum(upper, x), upper)
        safe_deriv = jnp.where(deriv > zero, deriv, jnp.ones_like(deriv))
        candidate = x - residual / safe_deriv
        in_bracket = (
            (candidate >= lower_next)
            & (candidate <= upper_next)
            & jnp.isfinite(candidate)
        )
        x_next = jnp.where(in_bracket, candidate, half * (lower_next + upper_next))
        return x_next, lower_next, upper_next

    x_abs, _, _ = jax.lax.fori_loop(0, iterations, step, (x0, lo, hi))
    signed = jnp.copysign(x_abs, y)
    return jnp.where(valid, signed, jnp.full_like(y, jnp.nan))


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _inverse_langevin_array(y: Array, iterations: int) -> Array:
    return _inverse_langevin_primal(y, iterations)


def _inverse_langevin_jvp(
    iterations: int,
    primals: tuple[Array],
    tangents: tuple[Array | SymbolicZero],
) -> tuple[Array, Array]:
    (y,) = primals
    (y_tangent,) = tangents
    value = _inverse_langevin_array(y, iterations)
    if isinstance(y_tangent, SymbolicZero):
        return value, jnp.zeros_like(value)
    dtype = y.dtype
    valid = jnp.abs(y) < jnp.asarray(1.0, dtype=dtype)
    safe_value = jnp.where(valid, value, jnp.zeros_like(value))
    deriv = _langevin_derivative_array(safe_value)
    slope = jnp.where(
        valid,
        jnp.ones_like(deriv) / deriv,
        jnp.full_like(deriv, jnp.nan),
    )
    return value, _apply_tangent(slope, y_tangent)


_inverse_langevin_array.defjvp(_inverse_langevin_jvp, symbolic_zeros=True)


def langevin(x: ArrayLike) -> Array:
    """Evaluate the Langevin function ``L(x) = coth(x) - 1 / x`` for real ``x``.

    Supports arbitrary real array shapes in float32 and float64 (widening
    float16/bfloat16 to float32 and integer inputs to JAX's default floating
    dtype). Rejects complex inputs with ``TypeError``. Limits at ``0`` and
    ``±inf`` evaluate to ``0`` and ``±1`` with finite analytic derivatives.
    """
    (value,) = promote_real("langevin", x)
    return _langevin_array(value)


def langevin_derivative(x: ArrayLike) -> Array:
    """Evaluate the Langevin derivative ``L'(x) = 1 / x^2 - csch^2(x)`` for real ``x``.

    Evaluates to ``1 / 3`` at ``x = 0`` and ``0`` at ``x = ±inf`` without
    overflow for large ``|x|``, with analytic higher-order derivatives.
    """
    (value,) = promote_real("langevin_derivative", x)
    return _langevin_derivative_array(value)


def inverse_langevin(y: ArrayLike, /, *, iterations: int = 4) -> Array:
    """Evaluate the inverse Langevin function ``L^{-1}(y)`` for ``y`` in ``(-1, 1)``.

    Returns ``NaN`` for ``|y| >= 1`` or ``NaN`` inputs. Uses an odd-symmetric
    Padé seed refined by ``iterations`` safeguarded Newton steps inside the
    analytic concavity bracket ``[3|y|, 1/(1 - |y|)]`` and differentiates via
    the exact implicit derivative ``d(L^{-1})/dy = 1 / L'(L^{-1}(y))``.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise TypeError(
            f"iterations must be a positive integer; received {type(iterations).__name__}"
        )
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1; received {iterations}")
    (value,) = promote_real("inverse_langevin", y)
    return _inverse_langevin_array(value, iterations)


__all__ = ["inverse_langevin", "langevin", "langevin_derivative"]
