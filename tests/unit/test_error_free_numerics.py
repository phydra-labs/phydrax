#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._numerics import (
    compensated_phasor,
    kahan_sum,
    reduced_product_cycles,
    two_product_fma,
    two_sum,
)


def _exact_reduced_cycles(frequency_hz: float, delay_s: float) -> float:
    product = Fraction(frequency_hz) * Fraction(delay_s)
    # Round to nearest integer using exact rational arithmetic into [-1/2, 1/2).
    half = Fraction(1, 2)
    floored = math.floor(product + half)
    residual = product - floored
    if residual >= half:
        residual -= 1
    return float(residual)


@pytest.mark.strict_jax
def test_two_sum_and_two_product_are_bit_exact_against_rationals() -> None:
    a_values = np.asarray(
        [1.0, 1.0e16, 300.0e9, -2.5e12, 1.0e-150, 1.0e305], dtype=np.float64
    )
    b_values = np.asarray(
        [1.0e-16, 3.141592653589793, 1.0e-2 + 1.23456789e-13, 7.0e-9, 3.0e-50, 1.0e-300],
        dtype=np.float64,
    )

    s_sum, e_sum = jax.jit(two_sum)(jnp.asarray(a_values), jnp.asarray(b_values))
    s_prod, e_prod = jax.jit(two_product_fma)(
        jnp.asarray(a_values), jnp.asarray(b_values)
    )

    for a_val, b_val, s_val, e_val in zip(
        a_values, b_values, np.asarray(s_sum), np.asarray(e_sum), strict=True
    ):
        exact = Fraction(float(a_val)) + Fraction(float(b_val))
        assert Fraction(float(s_val)) + Fraction(float(e_val)) == exact

    for a_val, b_val, p_val, e_val in zip(
        a_values, b_values, np.asarray(s_prod), np.asarray(e_prod), strict=True
    ):
        exact = Fraction(float(a_val)) * Fraction(float(b_val))
        assert Fraction(float(p_val)) + Fraction(float(e_val)) == exact

    # Subnormal inputs remain finite and bounded without NaN/Inf.
    p_sub, e_sub = two_product_fma(
        jnp.asarray(1.0e-315, dtype=jnp.float64),
        jnp.asarray(3.0e-5, dtype=jnp.float64),
    )
    assert bool(jnp.isfinite(p_sub) & jnp.isfinite(e_sub))


@pytest.mark.strict_jax
def test_reduced_product_cycles_matches_exact_fraction_at_thz_delays() -> None:
    frequencies = np.asarray(
        [300.0e9, 300.0e9, 77.0e9, 28.0e9, 300.0e9, 0.0, 1.0e12],
        dtype=np.float64,
    )
    delays = np.asarray(
        [
            1.0e-2,
            1.0e-2 + 1.37e-12,
            -4.2e-3,
            1.0e-315,
            0.0,
            1.0e-2,
            1.0e-1 + 5.0e-13,
        ],
        dtype=np.float64,
    )

    actual = np.asarray(
        jax.jit(reduced_product_cycles)(jnp.asarray(frequencies), jnp.asarray(delays))
    )
    expected = np.asarray(
        [
            _exact_reduced_cycles(float(f), float(t))
            for f, t in zip(frequencies, delays, strict=True)
        ],
        dtype=np.float64,
    )
    assert np.all(actual >= -0.5)
    assert np.all(actual < 0.5)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-14)

    # Confirm naive f * tau - round(f * tau) actually suffers catastrophic error here.
    naive = frequencies[1] * delays[1] - np.round(frequencies[1] * delays[1])
    assert abs(naive - expected[1]) > 1.0e-8


@pytest.mark.strict_jax
def test_reduced_cycles_preserve_the_side_of_the_half_open_cut() -> None:
    # The exact product is 0.5 - 2**-105, although its rounded high part is 0.5.
    a = jnp.asarray(1.0 + 2.0**-52, dtype=jnp.float64)
    b = jnp.asarray(0.5 - 2.0**-53, dtype=jnp.float64)
    actual = jax.jit(reduced_product_cycles)(a, b)
    np.testing.assert_equal(float(actual), np.nextafter(0.5, 0.0))
    np.testing.assert_equal(float(reduced_product_cycles(1.0, 0.5)), -0.5)


@pytest.mark.strict_jax
def test_reduced_product_cycles_handles_nonfinite_and_exact_jvp_vjp() -> None:
    nonfinite = reduced_product_cycles(
        jnp.asarray([300.0e9, jnp.nan, jnp.inf, 0.0], dtype=jnp.float64),
        jnp.asarray([jnp.inf, 1.0e-3, 1.0e-3, jnp.inf], dtype=jnp.float64),
    )
    assert bool(jnp.all(jnp.isnan(nonfinite)))

    freq = jnp.asarray(300.0e9, dtype=jnp.float64)
    delay = jnp.asarray(1.0e-2 + 7.5e-13, dtype=jnp.float64)
    primal, tangent = jax.jvp(
        reduced_product_cycles,
        (freq, delay),
        (jnp.asarray(2.0, dtype=jnp.float64), jnp.asarray(-3.0, dtype=jnp.float64)),
    )
    np.testing.assert_allclose(
        primal, _exact_reduced_cycles(float(freq), float(delay)), atol=1.0e-14
    )
    np.testing.assert_allclose(
        tangent, 2.0 * delay - 3.0 * freq, rtol=1.0e-15, atol=1.0e-15
    )

    df, dtau = jax.grad(reduced_product_cycles, argnums=(0, 1))(freq, delay)
    np.testing.assert_allclose(df, delay, rtol=1.0e-15, atol=0.0)
    np.testing.assert_allclose(dtau, freq, rtol=1.0e-15, atol=0.0)


@pytest.mark.strict_jax
def test_compensated_phasor_preserves_precision_reference_delay_and_dtypes() -> None:
    freq_val = 300.0e9
    ref_val = 1.0e-2
    delay_val = 1.0e-2 + 0.25 / 300.0e9
    freq = jnp.asarray(freq_val, dtype=jnp.float64)
    ref_delay = jnp.asarray(ref_val, dtype=jnp.float64)
    delay = jnp.asarray(delay_val, dtype=jnp.float64)

    exact_cycles = Fraction(freq_val) * (Fraction(delay_val) - Fraction(ref_val))
    exact_frac = float(exact_cycles - math.floor(exact_cycles + Fraction(1, 2)))
    expected_neg = complex(
        math.cos(-2.0 * math.pi * exact_frac),
        math.sin(-2.0 * math.pi * exact_frac),
    )

    phasor_neg = jax.jit(
        lambda f, t, r: compensated_phasor(f, t, sign=-1, reference_delay_s=r)
    )(freq, delay, ref_delay)
    phasor_pos = compensated_phasor(freq, delay, sign=1, reference_delay_s=ref_delay)
    assert phasor_neg.dtype == jnp.dtype(jnp.complex128)
    np.testing.assert_allclose(phasor_neg, expected_neg, rtol=0.0, atol=1.0e-14)
    np.testing.assert_allclose(phasor_pos, np.conj(expected_neg), rtol=0.0, atol=1.0e-14)

    # Exact power-of-two quarter-cycle difference produces exact -1j.
    exact_q = compensated_phasor(
        jnp.asarray(float(1 << 38), dtype=jnp.float64),
        jnp.asarray(math.ldexp(1.0, -7) + math.ldexp(1.0, -40), dtype=jnp.float64),
        sign=-1,
        reference_delay_s=jnp.asarray(math.ldexp(1.0, -7), dtype=jnp.float64),
    )
    np.testing.assert_allclose(exact_q, -1.0j, rtol=0.0, atol=1.0e-15)

    # Float32 inputs must stay complex64 under strict dtype promotion.
    phasor_f32 = compensated_phasor(
        jnp.asarray(1.0e6, dtype=jnp.float32),
        jnp.asarray(2.5e-7, dtype=jnp.float32),
    )
    assert phasor_f32.dtype == jnp.dtype(jnp.complex64)
    np.testing.assert_allclose(phasor_f32, -1.0j, atol=1.0e-6)

    low_precision = compensated_phasor(
        jnp.asarray(1.0, dtype=jnp.float16), jnp.asarray(0.25, dtype=jnp.float16)
    )
    assert low_precision.dtype == jnp.dtype(jnp.complex64)
    np.testing.assert_allclose(low_precision, -1.0j, atol=1.0e-6)

    # Differentiability wrt delay_s.
    def real_part(t: jax.Array) -> jax.Array:
        return jnp.real(compensated_phasor(freq, t, sign=-1, reference_delay_s=ref_delay))

    grad_t = jax.grad(real_part)(delay)
    expected_grad = 2.0 * math.pi * freq_val * math.sin(-2.0 * math.pi * exact_frac)
    np.testing.assert_allclose(grad_t, expected_grad, rtol=1.0e-12)


@pytest.mark.strict_jax
def test_kahan_sum_eliminates_cancellation_and_supports_complex_and_ad() -> None:
    terms = jnp.asarray([1.0e16, 1.0, -1.0e16, 1.0, 2.5], dtype=jnp.float64)
    compensated = jax.jit(kahan_sum)(terms)
    np.testing.assert_allclose(compensated, 4.5, rtol=0.0, atol=1.0e-15)

    complex_terms = jax.lax.complex(
        terms, jnp.asarray([1.0e16, -2.0, -1.0e16, 0.5, 0.25], dtype=jnp.float64)
    )
    complex_sum = kahan_sum(complex_terms, axis=0, keepdims=True)
    assert complex_sum.shape == (1,)
    np.testing.assert_allclose(complex_sum[0], 4.5 - 1.25j, rtol=0.0, atol=1.0e-15)

    grad_terms = jax.grad(lambda x: kahan_sum(x, axis=-1))(terms)
    np.testing.assert_allclose(grad_terms, np.ones_like(terms), rtol=0.0, atol=0.0)


@pytest.mark.strict_jax
def test_error_free_numerics_reject_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="real-valued"):
        two_sum(jnp.asarray(1.0 + 1.0j, dtype=jnp.complex128), jnp.asarray(1.0))
    with pytest.raises(TypeError, match="not bool"):
        two_product_fma(True, 1.0)
    with pytest.raises(ValueError, match="sign"):
        # ty: ignore[invalid-argument-type]
        compensated_phasor(1.0, 1.0, sign=0)
    with pytest.raises(TypeError, match="sign"):
        # ty: ignore[invalid-argument-type]
        compensated_phasor(1.0, 1.0, sign=True)
    with pytest.raises(ValueError, match="out of bounds"):
        kahan_sum(jnp.ones((4,), dtype=jnp.float64), axis=2)
