#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def test_sos_filter_matches_scipy_design_response_and_streaming_state() -> None:
    plan = phx.signal.design_iir_sos("butterworth", 4, 0.2)
    impulse = jnp.zeros((128,)).at[0].set(1.0)

    full = plan.apply(impulse)
    first = plan.apply(impulse[:64])
    second = plan.apply(impulse[64:], state=first.state)

    assert bool(full.finite)
    np.testing.assert_allclose(
        jnp.concatenate((first.values, second.values)), full.values, atol=1.0e-12
    )
    assert jnp.max(jnp.abs(full.values[80:])) < 1.0e-4


def test_stft_inverse_uses_overlap_normalization() -> None:
    signal = jnp.sin(0.1 * jnp.arange(128))
    plan = phx.signal.STFTPlan(jnp.hanning(32), 8, fft_size=32)

    spectrum = plan.transform(signal)
    restored = plan.inverse(spectrum, length=signal.size)

    np.testing.assert_allclose(restored[1:-1], signal[1:-1], atol=2.0e-6)


def test_streaming_fft_convolution_matches_direct_causal_filtering() -> None:
    kernel = jnp.asarray((0.25, 0.5, 0.25))
    values = jnp.arange(16.0)
    plan = phx.signal.StreamingFFTConvolutionPlan(kernel, 8)

    first, state = plan.apply(values[:8], plan.initial_state())
    second, _ = plan.apply(values[8:], state)
    expected = jnp.convolve(values, kernel, mode="full")[: values.size]

    np.testing.assert_allclose(jnp.concatenate((first, second)), expected, atol=1.0e-12)


def test_length_one_streaming_kernel_keeps_empty_history_across_blocks() -> None:
    plan = phx.signal.StreamingFFTConvolutionPlan(jnp.asarray([2.0]), 4)
    first_values = jnp.arange(4.0)
    second_values = jnp.arange(4.0, 8.0)

    first, state = plan.apply(first_values, plan.initial_state())
    second, state = plan.apply(second_values, state)

    assert state.history.shape == (0,)
    np.testing.assert_allclose(first, 2.0 * first_values)
    np.testing.assert_allclose(second, 2.0 * second_values)


def test_streaming_filter_states_reject_same_shaped_foreign_plans() -> None:
    convolution = phx.signal.StreamingFFTConvolutionPlan(jnp.asarray([1.0, 0.0]), 4)
    other_convolution = phx.signal.StreamingFFTConvolutionPlan(jnp.asarray([0.0, 1.0]), 4)
    with pytest.raises(ValueError, match="different plan"):
        convolution.apply(jnp.ones((4,)), other_convolution.initial_state())

    sos = phx.signal.design_iir_sos("butterworth", 2, 0.2)
    other_sos = phx.signal.design_iir_sos("butterworth", 2, 0.3)
    with pytest.raises(ValueError, match="different filter plan"):
        sos.apply(jnp.ones((4,)), state=other_sos.initial_state())


def test_multitaper_cross_spectrum_and_coherence_detect_shared_tone() -> None:
    samples = jnp.arange(256)
    left = jnp.sin(2.0 * jnp.pi * 0.125 * samples)
    right = 2.0 * left

    result = phx.signal.multitaper_spectrum(left)
    frequencies, cross, coherence = phx.signal.cross_spectrum_and_coherence(left, right)
    peak = int(jnp.argmax(result.spectrum))

    assert jnp.isclose(result.frequencies[peak], 0.125)
    assert jnp.isclose(frequencies[peak], 0.125)
    assert jnp.abs(cross[peak]) > 0.0
    assert coherence[peak] > 0.999


def test_nonuniform_resampling_preserves_affine_vector_fields() -> None:
    source = jnp.asarray((0.0, 0.1, 0.4, 1.0))
    target = jnp.linspace(0.0, 1.0, 11)
    values = jnp.stack((2.0 * source + 1.0, -3.0 * source + 2.0), axis=-1)

    result = phx.signal.resample_nonuniform(source, values, target)

    expected = jnp.stack((2.0 * target + 1.0, -3.0 * target + 2.0), axis=-1)
    np.testing.assert_allclose(result, expected, atol=1.0e-12)


def test_nonuniform_resampling_is_jittable_and_differentiable_in_source_times() -> None:
    source = jnp.asarray((0.0, 0.4, 1.0))
    values = jnp.asarray((1.0, 2.0, -1.0))
    targets = jnp.asarray((0.2, 0.7))

    def total(source_times: Any) -> Any:
        return jnp.sum(phx.signal.resample_nonuniform(source_times, values, targets))

    assert jnp.isfinite(jax.jit(total)(source))
    assert jnp.all(jnp.isfinite(jax.jit(jax.grad(total))(source)))


@pytest.mark.parametrize(
    "call",
    (
        # ty: ignore[invalid-argument-type]
        lambda: phx.signal.design_iir_sos("butterworth", 2.5, 0.2),
        # ty: ignore[invalid-argument-type]
        lambda: phx.signal.design_fir(4.5, 0.2),
        # ty: ignore[invalid-argument-type]
        lambda: phx.signal.STFTPlan(jnp.ones((4,)), 1.5),
        # ty: ignore[invalid-argument-type]
        lambda: phx.signal.StreamingFFTConvolutionPlan(jnp.ones((2,)), 4.5),
    ),
    ids=("iir", "fir", "stft", "streaming-convolution"),
)
def test_signal_topology_sizes_require_exact_integers(call: Any) -> None:
    with pytest.raises(TypeError, match="integer"):
        call()


@pytest.mark.parametrize(
    "keywords",
    (
        {"sample_spacing": 0.0},
        {"time_bandwidth": 4.0},
        {"time_bandwidth": float("nan")},
        {"taper_count": 0},
        {"taper_count": 9},
    ),
)
def test_multitaper_rejects_invalid_parameter_domains(keywords: Any) -> None:
    with pytest.raises(ValueError):
        phx.signal.multitaper_spectrum(jnp.ones((8,)), **keywords)


def test_complex_stft_roundtrip_non_power_of_two_and_single_frame() -> None:
    # Non-power-of-two complex I/Q chirp signal with negative & positive frequencies.
    n = jnp.arange(95, dtype=jnp.float64)
    signal = jnp.exp(1.0j * 2.0 * jnp.pi * (-0.17 * n + 0.001 * n * n))
    plan = phx.signal.STFTPlan(jnp.hanning(25), 5, fft_size=30)

    spectrum = jax.jit(plan.transform)(signal)
    assert spectrum.shape == (15, 30)
    restored = jax.jit(lambda s: plan.inverse(s, length=95))(spectrum)
    assert jnp.iscomplexobj(restored)
    np.testing.assert_allclose(restored[1:-1], signal[1:-1], atol=1.0e-11)

    # Single-frame exact reconstruction when length == window size.
    short = signal[:25]
    single_plan = phx.signal.STFTPlan(
        jnp.ones((25,), dtype=jnp.float64), 25, complex_input=True
    )
    single_spec = single_plan.transform(short)
    assert single_spec.shape == (1, 25)
    np.testing.assert_allclose(single_plan.inverse(single_spec), short, atol=1.0e-12)

    # complex_input=False refuses complex signals explicitly.
    real_only = phx.signal.STFTPlan(jnp.hanning(16), 8, complex_input=False)
    with pytest.raises(TypeError, match="real-valued"):
        real_only.transform(signal[:32])


@pytest.mark.strict_jax
def test_stft_inverse_preserves_small_but_nonzero_window_weights() -> None:
    signal = jnp.asarray([1.0, -2.0, 3.0, -4.0], dtype=jnp.float32)
    plan = phx.signal.STFTPlan(np.full(4, 1.0e-4, dtype=np.float64), 4)
    np.testing.assert_allclose(plan.inverse(plan.transform(signal)), signal, rtol=1.0e-6)


@pytest.mark.strict_jax
def test_short_complex_stft_requires_explicit_spectrum_kind() -> None:
    signal = jnp.asarray([1.0 + 2.0j, -3.0 + 4.0j], dtype=jnp.complex128)
    with pytest.raises(ValueError, match="complex_input=True"):
        phx.signal.STFTPlan(np.ones(2), 2).transform(signal)
    plan = phx.signal.STFTPlan(np.ones(2), 2, complex_input=True)
    np.testing.assert_allclose(plan.inverse(plan.transform(signal)), signal)


def test_complex_cross_spectrum_analytic_signal_and_nco_mix() -> None:
    # Complex two-sided cross-spectrum identifies negative-frequency tone.
    n = jnp.arange(128, dtype=jnp.float64)
    left = jnp.exp(-1.0j * 2.0 * jnp.pi * 0.2 * n)
    right = (1.5j) * left
    freqs, cross, coherence = phx.signal.cross_spectrum_and_coherence(left, right)
    assert freqs.shape == (128,)
    peak = int(jnp.argmax(jnp.abs(cross)))
    np.testing.assert_allclose(freqs[peak], -0.2, atol=1.0 / 128)
    assert float(coherence[peak]) > 0.999

    # Analytic signal matches scipy.signal.hilbert for odd and even lengths.
    from scipy.signal import hilbert

    for length in (16, 17):
        t = np.arange(length, dtype=np.float64)
        x = np.cos(2.0 * np.pi * 0.15 * t) + 0.4 * np.sin(2.0 * np.pi * 0.31 * t)
        actual = phx.signal.analytic_signal(jnp.asarray(x))
        expected = hilbert(x)
        np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-12)

    with pytest.raises(TypeError, match="real-valued"):
        phx.signal.analytic_signal(left)

    # NCO mix down-converts a complex tone to DC and is differentiable wrt frequency.
    fs = 1.0e6
    f_tone = 1.25e5
    tone = jnp.exp(
        1.0j * 2.0 * jnp.pi * f_tone * (jnp.arange(64, dtype=jnp.float64) / fs)
    )
    baseband = jax.jit(lambda x: phx.signal.nco_mix(x, f_tone, fs, sign=-1))(tone)
    np.testing.assert_allclose(baseband, np.ones(64, dtype=np.complex128), atol=1.0e-12)

    grad_f = jax.grad(
        lambda f: jnp.real(jnp.sum(phx.signal.nco_mix(tone, f, fs, sign=-1)))
    )(jnp.asarray(f_tone, dtype=jnp.float64))
    assert bool(jnp.isfinite(grad_f))


@pytest.mark.strict_jax
def test_nco_compensates_phase_increment_before_multiplying_by_sample_index() -> None:
    signal = jnp.ones((128,), dtype=jnp.float32)
    fs = 1.0e6
    frequency = jnp.asarray(32_768_002_048.0, dtype=jnp.float32)

    def mix(f: jax.Array) -> jax.Array:
        return phx.signal.nco_mix(signal, f, fs)

    result, derivative = jax.jit(lambda f: jax.jvp(mix, (f,), (jnp.ones_like(f),)))(
        frequency
    )
    t = np.arange(128, dtype=np.float64) / fs
    expected = np.exp(-2.0j * np.pi * (float(frequency) - 32_768 * fs) * t)
    np.testing.assert_allclose(result, expected, atol=5.0e-7)
    np.testing.assert_allclose(derivative, -2.0j * np.pi * t * expected, atol=5.0e-10)


def test_sample_covariance_matrix_mask_spatial_smoothing_and_fb_averaging() -> None:
    # Two coherent ULA sources produce rank-1 SCM; spatial smoothing + FB restores rank 2.
    n_ant = 6
    n_snap = 12
    idx = np.arange(n_ant, dtype=np.float64)
    a1 = np.exp(-1.0j * np.pi * idx * np.sin(0.2))
    a2 = np.exp(-1.0j * np.pi * idx * np.sin(-0.35))
    rng = np.random.default_rng(7)
    s = rng.standard_normal(n_snap) + 1.0j * rng.standard_normal(n_snap)
    snapshots = (a1[:, None] + 0.8 * a2[:, None]) * s[None, :]

    mask = np.ones(n_snap, dtype=bool)
    mask[-2:] = False
    scm_masked = phx.signal.sample_covariance_matrix(jnp.asarray(snapshots), mask=mask)
    expected_masked = (snapshots[:, :-2] @ snapshots[:, :-2].conj().T) / (n_snap - 2)
    np.testing.assert_allclose(scm_masked, expected_masked, rtol=1.0e-12, atol=1.0e-12)

    scm_fb_ss = phx.signal.sample_covariance_matrix(
        jnp.asarray(snapshots),
        subarray_size=4,
        forward_backward=True,
    )
    assert scm_fb_ss.shape == (4, 4)
    # Hermitian and centrosymmetric J R* J == R.
    np.testing.assert_allclose(scm_fb_ss, jnp.conj(scm_fb_ss.T), atol=1.0e-13)
    np.testing.assert_allclose(scm_fb_ss, jnp.conj(scm_fb_ss[::-1, ::-1]), atol=1.0e-13)
    eigs = np.linalg.eigvalsh(np.asarray(scm_fb_ss))
    # Two largest eigenvalues are strictly positive (decorrelated coherent sources).
    assert eigs[-2] > 1.0e-3 * eigs[-1]


@pytest.mark.strict_jax
@pytest.mark.parametrize("center", (False, True), ids=("raw", "centered"))
def test_sample_covariance_excludes_missing_snapshots(center: bool) -> None:
    data = jnp.asarray([[1.0, 2.0, np.nan], [3.0, 5.0, np.nan]], dtype=jnp.float64)
    mask = jnp.asarray([True, True, False])
    actual = jax.jit(
        lambda x: phx.signal.sample_covariance_matrix(x, mask=mask, center=center)
    )(data)
    expected = np.asarray([[2.5, 6.5], [6.5, 17.0]])
    if center:
        expected = np.asarray([[0.25, 0.5], [0.5, 1.0]])
    np.testing.assert_allclose(actual, expected, atol=1.0e-14)


@pytest.mark.strict_jax
def test_sample_covariance_has_finite_weight_derivative_at_zero() -> None:
    data = jnp.asarray([[1.0, 3.0]], dtype=jnp.float64)

    def covariance(weight: jax.Array) -> jax.Array:
        weights = jnp.stack((jnp.ones_like(weight), weight))
        return phx.signal.sample_covariance_matrix(data, mask=weights)[0, 0]

    np.testing.assert_allclose(jax.grad(covariance)(jnp.asarray(0.0)), 8.0)
