import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.signal import WelchSpectrumPlan


def test_welch_contracts() -> None:
    sample_interval = 0.01
    time = jnp.arange(1000) * sample_interval
    signal = jnp.sin(2.0 * jnp.pi * 10.0 * time)
    result = WelchSpectrumPlan(sample_interval, 200).evaluate(signal)
    peak = result.frequencies[jnp.argmax(result.power_spectral_density)]
    frequency_step = result.frequencies[1] - result.frequencies[0]
    variance = jnp.sum(result.power_spectral_density) * frequency_step

    np.testing.assert_allclose(peak, 10.0, atol=0.5)
    np.testing.assert_allclose(variance, 0.5, rtol=2.0e-3)
    assert result.segment_count == 9
    sample_interval = 0.02
    time = jnp.arange(256) * sample_interval
    signals = jnp.stack(
        (
            jnp.sin(2.0 * jnp.pi * 5.0 * time),
            jnp.sin(2.0 * jnp.pi * 10.0 * time),
        )
    )
    result = WelchSpectrumPlan(sample_interval, 128, overlap=64).evaluate(signals)
    peaks = result.frequencies[jnp.argmax(result.power_spectral_density, axis=-1)]

    np.testing.assert_allclose(peaks, (5.078125, 10.15625), atol=0.4)
    assert result.power_spectral_density.shape == (2, 65)
    plan = WelchSpectrumPlan(0.1, 4)
    values = jnp.ones((2, 8))

    with pytest.raises(ValueError, match="out of bounds"):
        plan.evaluate(values, axis=2)
    with pytest.raises(TypeError, match="integer"):
        # ty: ignore[invalid-argument-type]
        plan.evaluate(values, axis=1.5)
    with pytest.raises(TypeError, match="integer"):
        # ty: ignore[invalid-argument-type]
        WelchSpectrumPlan(0.1, 4.5)
    with pytest.raises(TypeError, match="integer"):
        # ty: ignore[invalid-argument-type]
        WelchSpectrumPlan(0.1, 4, overlap=1.5)
    sample_interval = 0.01
    time = jnp.arange(1200) * sample_interval
    signal = jnp.sin(2.0 * jnp.pi * 8.0 * time)
    result = WelchSpectrumPlan(
        sample_interval,
        200,
        overlap=100,
        window="tukey",
        tukey_alpha=0.2,
        average="median",
    ).evaluate(signal)
    frequency_step = result.frequencies[1] - result.frequencies[0]
    pairs = 2.0 * np.arange(1, (result.segment_count - 1) // 2 + 1)
    median_bias = 1.0 + np.sum(1.0 / (pairs + 1.0) - 1.0 / pairs)
    np.testing.assert_allclose(
        jnp.sum(result.power_spectral_density) * frequency_step,
        0.5 / median_bias,
        rtol=5.0e-2,
    )
    assert result.segment_count == 11


@pytest.mark.strict_jax
def test_welch_complex_two_sided_parseval_and_negative_frequency_tone() -> None:
    sample_interval = 0.01
    time = jnp.arange(1000, dtype=jnp.float64) * sample_interval
    amplitude = 2.0
    # Pure negative-frequency complex exponential at -15 Hz (variance = |A|^2 = 4.0).
    signal = amplitude * jnp.exp(
        jnp.asarray(-2.0j * np.pi * 15.0, dtype=jnp.complex128)
        * time.astype(jnp.complex128)
    )
    plan = WelchSpectrumPlan(
        sample_interval, 200, window="blackman-harris", detrend="none"
    )
    result = plan.evaluate(signal)

    assert result.frequencies.shape == (200,)
    assert result.power_spectral_density.shape == (200,)
    peak = result.frequencies[jnp.argmax(result.power_spectral_density)]
    df = result.frequencies[1] - result.frequencies[0]
    total_power = jnp.sum(result.power_spectral_density) * df
    np.testing.assert_allclose(peak, -15.0, atol=0.5)
    np.testing.assert_allclose(total_power, amplitude**2, rtol=5.0e-3)

    real_only = WelchSpectrumPlan(sample_interval, 200, complex_input=False)
    with pytest.raises(TypeError, match="real inexact"):
        real_only.evaluate(signal)


@pytest.mark.strict_jax
def test_welch_low_precision_signal_uses_float32_spectral_arithmetic() -> None:
    plan = WelchSpectrumPlan(0.25, 8)
    signal = jnp.asarray([0, 1, 0, -1, 0, 1, 0, -1], dtype=jnp.float16)
    expected = plan.evaluate(signal.astype(jnp.float32))
    result = plan.evaluate(signal)
    assert result.power_spectral_density.dtype == jnp.float32
    np.testing.assert_allclose(
        result.power_spectral_density, expected.power_spectral_density
    )
