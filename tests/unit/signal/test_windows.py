#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import windows as scipy_windows

from phydrax.signal import (
    blackman_harris_window,
    blackman_window,
    dolph_chebyshev_window,
    hamming_window,
    hann_window,
    kaiser_window,
    normalize_window,
    taylor_window,
    tukey_window,
    window_enbw,
)


def test_signal_windows_match_scipy_scalar_and_periodic_conventions() -> None:
    for length in (1, 2, 7, 8):
        for periodic in (False, True):
            symmetric = not periodic
            cases = (
                (hann_window, scipy_windows.hann, ()),
                (hamming_window, scipy_windows.hamming, ()),
                (blackman_window, scipy_windows.blackman, ()),
                (blackman_harris_window, scipy_windows.blackmanharris, ()),
                (kaiser_window, scipy_windows.kaiser, (5.0,)),
                (tukey_window, scipy_windows.tukey, (0.35,)),
            )
            for actual_fn, expected_fn, parameters in cases:
                # ty: ignore[missing-argument, too-many-positional-arguments]
                actual = actual_fn(
                    length, *parameters, periodic=periodic, dtype=jnp.float64
                )
                # ty: ignore[no-matching-overload]
                expected = expected_fn(length, *parameters, sym=symmetric)
                assert np.allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.strict_jax
def test_dolph_chebyshev_and_taylor_windows_match_scipy_and_differentiate() -> None:
    for length in (1, 7, 8, 15, 32):
        for periodic in (False, True):
            symmetric = not periodic
            cheb = dolph_chebyshev_window(
                length, 60.0, periodic=periodic, dtype=jnp.float64
            )
            expected_cheb = scipy_windows.chebwin(length, at=60.0, sym=symmetric)
            np.testing.assert_allclose(cheb, expected_cheb, rtol=1.0e-12, atol=1.0e-12)

            tay = taylor_window(
                length, nbar=4, sidelobe_db=35.0, periodic=periodic, dtype=jnp.float64
            )
            expected_tay = scipy_windows.taylor(
                length, nbar=4, sll=35, norm=True, sym=symmetric
            )
            np.testing.assert_allclose(tay, expected_tay, rtol=1.0e-12, atol=1.0e-12)

    # Verify sidelobe attenuation and ENBW of 64-point windows.
    cheb64 = dolph_chebyshev_window(64, 60.0, periodic=False, dtype=jnp.float64)
    bh64 = blackman_harris_window(64, periodic=True, dtype=jnp.float64)
    np.testing.assert_allclose(
        window_enbw(jnp.ones((64,), dtype=jnp.float64)), 1.0, atol=1e-14
    )
    np.testing.assert_allclose(
        window_enbw(hann_window(64, periodic=True, dtype=jnp.float64)), 1.5, atol=1e-12
    )
    np.testing.assert_allclose(window_enbw(bh64), 2.0043529, rtol=1.0e-5)

    # Check peak sidelobe of Dolph-Chebyshev (-60 dB).
    spectrum = np.abs(np.fft.fft(np.asarray(cheb64), n=4096))
    spectrum_db = 20.0 * np.log10(spectrum / np.max(spectrum) + 1.0e-16)
    # Exclude main lobe around DC (first ~120 bins out of 4096).
    sidelobe_peak_db = float(np.max(spectrum_db[200:2048]))
    np.testing.assert_allclose(sidelobe_peak_db, -60.0, atol=0.5)

    # Differentiability wrt sidelobe_db.
    cheb_grad = jax.jit(
        jax.grad(
            lambda sll: jnp.sum(
                dolph_chebyshev_window(16, sll, periodic=False, dtype=jnp.float64) ** 2
            )
        )
    )(jnp.asarray(50.0, dtype=jnp.float64))
    tay_grad = jax.jit(
        jax.grad(
            lambda sll: jnp.sum(
                taylor_window(
                    16, nbar=4, sidelobe_db=sll, periodic=False, dtype=jnp.float64
                )
                ** 2
            )
        )
    )(jnp.asarray(35.0, dtype=jnp.float64))
    assert bool(jnp.isfinite(cheb_grad) & jnp.isfinite(tay_grad))


@pytest.mark.strict_jax
def test_kaiser_window_is_stable_at_high_beta_in_float32() -> None:
    def energy(beta: jax.Array) -> jax.Array:
        return jnp.sum(kaiser_window(17, beta, periodic=False, dtype=jnp.float32) ** 2)

    beta = jnp.asarray(100.0, dtype=jnp.float32)
    actual = jax.jit(lambda b: kaiser_window(17, b, periodic=False, dtype=jnp.float32))(
        beta
    )
    expected = scipy_windows.kaiser(17, 100.0, sym=True)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-5, atol=1.0e-7)
    eps = 0.01
    above = scipy_windows.kaiser(17, 100.0 + eps, sym=True)
    below = scipy_windows.kaiser(17, 100.0 - eps, sym=True)
    expected_grad = np.sum(above**2 - below**2) / (2.0 * eps)
    np.testing.assert_allclose(jax.grad(energy)(beta), expected_grad, rtol=1.0e-4)


@pytest.mark.strict_jax
def test_window_normalizations_preserve_enbw_and_enforce_gain_contracts() -> None:
    raw = taylor_window(32, nbar=4, sidelobe_db=30.0, periodic=True, dtype=jnp.float64)
    base_enbw = window_enbw(raw)

    w_cg = normalize_window(raw, "coherent-gain")
    w_np = normalize_window(raw, "noise-power")
    w_ue = normalize_window(raw, "unit-energy")

    np.testing.assert_allclose(jnp.mean(w_cg), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(jnp.mean(w_np * w_np), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(jnp.sum(w_ue * w_ue), 1.0, atol=1.0e-14)
    for normalized in (w_cg, w_np, w_ue):
        np.testing.assert_allclose(window_enbw(normalized), base_enbw, rtol=1.0e-13)


def test_signal_window_edge_sizes_preserve_finite_output() -> None:
    kaiser_energy = jax.jit(lambda beta: jnp.sum(kaiser_window(9, beta) ** 2))
    tukey_energy = jax.jit(lambda alpha: jnp.sum(tukey_window(9, alpha) ** 2))

    assert jnp.isfinite(jax.grad(kaiser_energy)(jnp.asarray(4.0)))
    assert jnp.isfinite(jax.grad(tukey_energy)(jnp.asarray(0.4)))
    with pytest.raises(ValueError, match="length"):
        hann_window(0)
    with pytest.raises(TypeError, match="floating dtype"):
        hann_window(4, dtype=jnp.int32)
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="beta"):
        kaiser_window(4, -1.0)
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="alpha"):
        tukey_window(4, -0.1)
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="alpha"):
        tukey_window(4, 1.1)
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="sidelobe_db"):
        dolph_chebyshev_window(8, 0.0)
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="sidelobe_db"):
        taylor_window(8, sidelobe_db=-5.0)
    with pytest.raises(ValueError, match="mode"):
        # ty: ignore[invalid-argument-type]
        normalize_window(jnp.ones((4,), dtype=jnp.float64), "unknown")
